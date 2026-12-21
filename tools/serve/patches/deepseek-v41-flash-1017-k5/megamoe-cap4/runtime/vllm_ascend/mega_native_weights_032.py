"""Alias post-load ModelSlim W4A8 banks for the 910C native-layout MegaMoE."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import ctypes
import hashlib
import json
import math
from pathlib import Path
import struct


EXPERTS = 48
# Packed INT32 shapes and unmodified per-channel ModelSlim parameters.
FIELDS = (
    ("w1", "w13_weight", (EXPERTS, 5120, 576), "int32", 29),
    ("w2", "w2_weight", (EXPERTS, 2304, 640), "int32", 29),
    ("w1_scale", "w13_weight_scale", (EXPERTS, 4608), "int64", 2),
    ("w2_scale", "w2_weight_scale", (EXPERTS, 1, 5120), "int64", 2),
    ("w1_scale_bias", "w13_scale_bias", (EXPERTS, 4608), "float32", 2),
    ("w2_scale_bias", "w2_scale_bias", (EXPERTS, 5120), "float32", 2),
)


@dataclass(frozen=True)
class NativeMegaWeights:
    w1: list
    w2: list
    w1_scale: list
    w2_scale: list
    w1_scale_bias: list
    w2_scale_bias: list


def _storage_key(tensor):
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr()


def _bind(owner, torch, get_format, *, device_types):
    supplied = [getattr(owner, name, None) for _, name, *_ in FIELDS]
    if not all(isinstance(tensor, torch.Tensor) for tensor in supplied):
        raise ValueError("Missing native ModelSlim W4A8 parameter")
    device = supplied[0].device
    if device.type not in device_types or any(tensor.device != device for tensor in supplied):
        raise ValueError("W4A8 bank parameters must reside together on the target device")
    payload = {}
    details = {}
    native_keys = set()
    for (field, source, shape, dtype, expected_format), tensor in zip(FIELDS, supplied):
        size = tensor.numel() * tensor.element_size()
        storage = tensor.untyped_storage()
        if (tuple(tensor.shape) != shape or tensor.dtype != getattr(torch, dtype)
                or not tensor.is_contiguous() or tensor.storage_offset() != 0
                or storage.nbytes() != size or tensor.data_ptr() != storage.data_ptr()
                or storage.data_ptr() <= 0 or get_format(tensor) != expected_format):
            raise ValueError(f"Native W4A8 {source} has incompatible shape, format or storage")
        key = _storage_key(tensor)
        if key in native_keys:
            raise ValueError(f"Native W4A8 {source} overlaps another parameter")
        native_keys.add(key)
        # Preserve the original NZ tensor. The SDK shim creates one descriptor
        # per expert using an offset into this exact allocation. In particular,
        # unbinding or dtype-viewing NZ tensors is unnecessary.
        if expected_format == 29:
            pieces = [tensor]
            matrix_bytes = size // EXPERTS
        else:
            pieces = [value.reshape(-1) for value in tensor.unbind(dim=0)]
            matrix_bytes = size // EXPERTS
            if any(not piece.is_contiguous() or get_format(piece) != expected_format
                   or _storage_key(piece) != key or piece.dtype != tensor.dtype
                   or piece.data_ptr() != tensor.data_ptr() + expert * matrix_bytes
                   or piece.numel() * piece.element_size() != matrix_bytes
                   for expert, piece in enumerate(pieces)):
                raise ValueError(f"Native W4A8 {source} expert views did not alias the original bytes")
        payload[field] = pieces
        details[source] = {
            "shape": list(shape), "dtype": dtype, "format": expected_format,
            "bytes": size, "expert_bytes": matrix_bytes, "expert_count": EXPERTS,
            "python_tensors": len(pieces), "acl_descriptors": EXPERTS,
            "aliases_native_storage": True,
        }
    weight_bytes = details["w13_weight"]["bytes"] + details["w2_weight"]["bytes"]
    alias_bytes = sum(detail["bytes"] for detail in details.values())
    receipt = {
        "fields": details,
        "native_alias_bytes": alias_bytes,
        "shared_weight_bytes": weight_bytes,
        "shared_scale_bias_bytes": alias_bytes - weight_bytes,
        "additional_weight_bytes": 0,
        "native_fallback_preserved": True,
    }
    return NativeMegaWeights(**payload), receipt


def _read_device_bytes(pointer, size):
    if pointer <= 0 or size <= 0:
        raise ValueError("Invalid W4A8 probe span")
    acl = ctypes.CDLL("libascendcl.so")
    copy = acl.aclrtMemcpy
    copy.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int)
    copy.restype = ctypes.c_int
    target = ctypes.create_string_buffer(size)
    # ACL_MEMCPY_DEVICE_TO_HOST: copy only a bounded diagnostic span.
    result = copy(ctypes.addressof(target), size, pointer, size, 2)
    if result:
        raise RuntimeError(f"W4A8 device byte probe aclrtMemcpy returned {result}")
    return target.raw


@lru_cache(maxsize=1)
def _checkpoint_map(root):
    return json.loads((Path(root) / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]


def _probe(owner, weights, rank, layer_id, root="/m"):
    """Compare small raw GM spans to checkpoint slices; no full tensor reload."""
    from safetensors import safe_open

    mapping = _checkpoint_map(root)
    count = 0
    scale_count = bias_count = 0
    max_bias_error = max_bias_bound = 0.0
    digest = hashlib.sha256()
    with ExitStack() as stack:
        handles = {}

        def sliced(expert, projection, suffix, selection):
            key = f"layers.{layer_id}.ffn.experts.{rank * EXPERTS + expert}.{projection}.{suffix}"
            filename = mapping[key]
            if filename not in handles:
                handles[filename] = stack.enter_context(safe_open(str(Path(root) / filename), framework="pt"))
            return handles[filename].get_slice(key)[selection].contiguous()

        # First, adjacent and distant experts check 3D expert stride; both sides
        # of the fused w1/w3 boundary check the output-channel packing.
        for expert in (0, 1, EXPERTS - 1):
            for weight, field, scales, biases, k, n, projections in (
                (owner.w13_weight, "w13_weight", weights.w1_scale, weights.w1_scale_bias,
                 5120, 4608, ("w1", "w3")),
                (owner.w2_weight, "w2_weight", weights.w2_scale, weights.w2_scale_bias,
                 2304, 5120, ("w2",)),
            ):
                chunk_n = n // len(projections)
                bank_bytes = k * n // 2
                for projection_idx, projection in enumerate(projections):
                    for panel in (0, chunk_n // 64 - 1):
                        global_panel = projection_idx * chunk_n // 64 + panel
                        for row in (0, 63, k - 1):
                            # Standard native NZ: [E, N/64, K/16, 16, 32 bytes].
                            offset = expert * bank_bytes + global_panel * k * 32 + row * 32
                            raw = _read_device_bytes(weight.data_ptr() + offset, 32)
                            reference = sliced(expert, projection, "weight",
                                               (slice(panel * 32, panel * 32 + 32),
                                                slice(row, row + 1))).numpy().tobytes()
                            if raw != reference:
                                raise ValueError(f"Native {field} NZ bytes differ at layer {layer_id}, "
                                                 f"expert {expert}, panel {global_panel}, K {row}")
                            digest.update(raw)
                            count += 1

                    for channel in (0, chunk_n - 1):
                        global_channel = projection_idx * chunk_n + channel
                        scale = sliced(expert, projection, "weight_scale",
                                       (slice(channel, channel + 1), slice(None)))
                        if scale.numel() != 1 or scale.element_size() != 4:
                            raise ValueError("Expected ModelSlim FP32 per-channel scale")
                        reference = struct.pack("<Q", struct.unpack("<I", scale.numpy().tobytes())[0])
                        raw = _read_device_bytes(scales[expert].data_ptr() + global_channel * 8, 8)
                        if raw != reference:
                            raise ValueError(f"ModelSlim scale bit-pattern changed at layer {layer_id}")
                        digest.update(raw)
                        scale_count += 1

                        bias = sliced(expert, projection, "scale_bias",
                                      (slice(channel, channel + 1), slice(None)))
                        values = bias.flatten().tolist()
                        if not 1 <= len(values) <= 16 or not all(map(math.isfinite, values)):
                            raise ValueError("Unexpected ModelSlim scale_bias partitions")
                        expected = math.fsum(values)
                        raw = _read_device_bytes(biases[expert].data_ptr() + global_channel * 4, 4)
                        actual = struct.unpack("<f", raw)[0]
                        # ModelSlim post-load sums FP32 partials. Compare against
                        # exact host summation with the conservative FP32
                        # rounding bound for at most 16 additions.
                        u = 2 ** -24
                        bound = (len(values) * u / (1 - len(values) * u)) * math.fsum(map(abs, values))
                        error = abs(actual - expected)
                        if not math.isfinite(actual) or error > bound:
                            raise ValueError(f"ModelSlim scale_bias sum changed at layer {layer_id}")
                        max_bias_error = max(max_bias_error, error)
                        max_bias_bound = max(max_bias_bound, bound)
                        digest.update(raw)
                        bias_count += 1
    return {
        "weight_32byte_spans": count, "weight_span_bytes": count * 32,
        "scale_words": scale_count, "bias_words": bias_count,
        "max_bias_abs_error": max_bias_error, "max_bias_rounding_bound": max_bias_bound,
        "tested_local_experts": [0, 1, EXPERTS - 1], "sha256": digest.hexdigest(),
    }


def bind_native_weights(owner, *, rank, layer_id):
    import torch
    import torch_npu

    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    weights, receipt = _bind(owner, torch, torch_npu.get_npu_format,
                             device_types=("npu", "privateuseone"))
    torch.npu.synchronize()
    after = torch.npu.memory_allocated()
    if after != before:
        raise ValueError(f"Native W4A8 alias binding changed allocated device memory by {after - before} bytes")
    receipt.update(memory_allocated_before=before, memory_allocated_after=after,
                   actual_allocation_delta_bytes=after - before)
    receipt["native_byte_probe"] = _probe(owner, weights, rank, layer_id)
    return weights, receipt


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unrecognized native MegaMoE carrier: {old[:100]}")
    return source.replace(old, new, 1)


def render_sdk(source):
    """Expand one 3D packed INT32 NZ bank into independent 2D INT4 descriptors."""
    anchor = "        auto shape = tensor.sizes().vec();\n        shape.back() *= INT4_PER_INT32;\n"
    expansion = """        if (tensor.dim() == 3) {
            TORCH_CHECK(weights.tensors.size() == 1 && tensor.storage_offset() == 0,
                        "A native MegaMoE weight bank must be one complete allocation.");
            const auto experts = tensor.size(0);
            const auto k = tensor.size(1);
            const auto packedN = tensor.size(2);
            TORCH_CHECK(experts > 0 && k > 0 && k % 16 == 0 &&
                        packedN > 0 && packedN % 8 == 0,
                        "Native packed INT4 expert shapes must be fully NZ-aligned.");
            const int64_t n = packedN * INT4_PER_INT32;
            const int64_t expertBytes = k * packedN * sizeof(int32_t);
            TORCH_CHECK(tensor.storage().nbytes() == experts * expertBytes,
                        "Native packed INT4 expert planes must occupy exact consecutive spans.");
            int64_t shape[2] = {k, n};
            int64_t strides[2] = {n, 1};
            auto* base = static_cast<char*>(const_cast<void*>(tensor.storage().data()));
            tensors.reserve(experts);
            for (int64_t expert = 0; expert < experts; ++expert) {
                auto* desc = aclCreateTensor(shape, 2, ACL_INT4, strides, 0,
                                             ACL_FORMAT_FRACTAL_NZ, shape, 2,
                                             base + expert * expertBytes);
                TORCH_CHECK(desc != nullptr, "Failed to create native INT4 expert descriptor.");
                tensors.push_back(desc);
            }
            continue;
        }
"""
    return _replace(source, anchor, expansion + anchor)


def render_planes(source):
    """Make the current PlaneWeights use the already-loaded parameter owner."""
    source = _replace(source, "    def __init__(self, layer_id, last_layer):\n",
                      "    def __init__(self, layer_id, last_layer, native_owner):\n")
    begin = source.index("        self._record('pack_layer_weights')\n")
    end = source.index("        _STATES[self.layer_id] = self\n", begin)
    old = source[begin:end]
    if "load_mega_weights(" not in old or "repack_weights(" not in old:
        raise ValueError("Unrecognized old checkpoint-backed weight construction")
    return _replace(source, old, """        self._record('bind_native_layer_weights')
        from vllm_ascend.mega_native_weights_032 import bind_native_weights
        self.weights, self.weight_receipt = bind_native_weights(
            native_owner, rank=self.rank, layer_id=layer_id)
""")


def render_attach(source):
    """Bind every contract-compliant layer without a duplicate-bank budget."""
    source = _replace(source,
        "        selected = select(found, budget, requested)\n",
        """        if requested is not None:
            raise ValueError("Native-bank MegaMoE requires every eligible layer; remove the layer selection")
        selected = tuple(sorted(found))
        if not selected or budget < 0:
            raise ValueError("No eligible W4A8 layers or invalid additional-weight budget")
""")
    source = _replace(source, "            state = PlaneWeights(layer, selected[-1])\n",
                      "            state = PlaneWeights(layer, selected[-1], found[layer][0])\n")
    begin = source.index("            bank = bank_storage(state.weights)\n")
    end = source.index('            status = ("ready", layer)\n', begin)
    source = _replace(source, source[begin:end], """            from vllm_ascend.mega_native_weights_032 import FIELDS as native_fields
            native = {
                (str(getattr(found[layer][0], name).device),
                 getattr(found[layer][0], name).untyped_storage().data_ptr()):
                getattr(found[layer][0], name).untyped_storage().nbytes()
                for _, name, *_ in native_fields
            }
            for owner in found[layer]:
                for _, name, *_ in native_fields:
                    if getattr(owner, name) is not getattr(found[layer][0], name):
                        raise ValueError("The model reports incompatible shared parameter owners")
            receipt = state.weight_receipt
            if set(native) & resident.keys() or len(native) != len(native_fields):
                raise ValueError("Two native expert banks overlap")
            if (receipt["native_alias_bytes"] != sum(native.values())
                    or receipt["additional_weight_bytes"] != 0
                    or receipt["actual_allocation_delta_bytes"] != 0):
                raise ValueError("Candidate expert bank does not exactly alias native parameters")
            bank = native
""")
    source = _replace(source,
        """        state._record("resident_bank", bank_bytes=sum(bank.values()),
                      resident_budget_bytes=budget, native_fallback=True)
""",
        """        state._record("resident_bank", bank_bytes=sum(bank.values()),
                      resident_budget_bytes=budget, native_fallback=True,
                      **state.weight_receipt)
""")
    return source
