"""Opt-in physical dense GEMM dispatch at the existing Ascend linear node.

No weight copies: the ACL kernels consume the original local BF16 weight
storage on the caller's current stream. Names are receipt labels, never
eligibility predicates.
"""
import os
import math
from functools import wraps

import torch
import torch_npu

from vllm_ascend.ops.ttr_wo_b_dispatch import accepts_weight, accepts
from vllm_ascend.ops.ttr_dense_nd_client import DirectKernel as NDKernel


MODE = os.getenv("TTR_032_DENSE_MODE", "off")
if MODE not in ("off", "production", "ablation"):
    raise ValueError("Invalid dense GEMM mode")
ENABLE_ND = os.getenv("TTR_032_DENSE_ND", "0") == "1"
ENABLE_ND_TAIL = os.getenv("TTR_032_DENSE_ND_TAIL", "0") == "1"
if ENABLE_ND_TAIL and not ENABLE_ND:
    raise ValueError("ND physical tail requires the ND dense route")
_kernels = {}
_owners = {}
_roster = []
_witness = None
_fallback = None
_reference = None
ENABLE_WO_A_M1_NARROW = os.getenv("TTR_032_DENSE_WO_A_M1_NARROW", "0") == "1"
if ENABLE_WO_A_M1_NARROW and not ENABLE_ND_TAIL:
    raise ValueError("WO-A narrow single-row specialization requires the original ND-tail route")
_WO_A_NARROW_PATH = "nd_tail_wo_a_m1_narrow"
_wo_a_m1_narrow_weights = set()
_wo_a_m1_narrow_seen = set()


def enabled():
    return MODE != "off"


def selected():
    if MODE == "production":
        return True
    if MODE == "ablation":
        from vllm_ascend import speed_ablation_probe as probe
        return probe.enabled("dense")
    return False


def _route_witnessing():
    if MODE=="ablation":
        return True
    if MODE=="production":
        from vllm_ascend import speed_ablation_probe as probe
        return probe.witness_enabled()
    return False


def _nd_weight(w):
    if w.ndim != 2 or w.device.type != "npu" or w.dtype != torch.bfloat16:
        return False
    n, k = w.shape
    return (0 < n <= 65535 and n % 16 == 0 and 0 < k <= 65535
            and k % (16 if ENABLE_ND_TAIL else 256) == 0
            and w.storage_offset() == 0 and w.is_contiguous()
            and torch_npu.get_npu_format(w) in (0, 2)
            and w.untyped_storage().nbytes() == n * k * 2)


def weight_path(w):
    if accepts_weight(w, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format,
                      variable_tiles=True):
        return "nz"
    if ENABLE_ND and _nd_weight(w):
        return "nd"
    return None


def call_path(x, w, bias):
    if bias is not None:
        return None  # Existing device kernels do NOT implement bias semantics.
    if accepts(x, w, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format,
               full_row_tiles=True):
        return "nz_full"
    if accepts(x, w, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format,
               variable_tiles=True):
        return "nz_tail"
    if (ENABLE_ND and _nd_weight(w) and x.ndim == 2
            and x.device == w.device and x.dtype == torch.bfloat16
            and x.shape[1] == w.shape[1] and 0 < x.shape[0] <= 65535
            and x.is_contiguous() and not x.storage_offset()
            and torch_npu.get_npu_format(x) in (0, 2)
            and x.untyped_storage().nbytes() >= x.numel() * 2):
        if x.shape[0] % 128 == 0 and w.shape[1] % 256 == 0:
            return "nd"
        if ENABLE_ND_TAIL:
            return "nd_tail"
    return None


def _key(w):
    return w.device, w.data_ptr()


def _specialize_wo_a_m1(path, flat, w):
    if (ENABLE_WO_A_M1_NARROW and path == "nd_tail" and flat.shape[0] == 1
            and _key(w) in _wo_a_m1_narrow_weights):
        return _WO_A_NARROW_PATH
    # Every other contract-admitted call still uses its previous migrated
    # kernel, including wider WO-A, all other dense owners and LM head.
    return path


def _record_wo_a_m1_narrow_capture(owner, flat, w):
    # A separate startup-only route receipt after the exact ACL launch. Do
    # not alter original Dense owner counts or perform a native compute/event.
    # Graph replay never executes this Python; production witnesses can be off.
    from pathlib import Path
    from vllm_ascend import speed_ablation_probe as probe
    if owner is None or not owner["incumbent_wo_a_nk"] or owner["weight_path"] != "nd":
        raise RuntimeError("Narrow WO-A capture lacks true loaded NK owner")
    key=(owner["id"], flat.shape[0])
    if key in _wo_a_m1_narrow_seen:
        return
    _wo_a_m1_narrow_seen.add(key)
    rank=probe._rank()
    probe._owned_write(Path("/tmp/p") / f"speed-wo-a-narrow-rank{rank}.jsonl",
                       {"rank":rank,"owner_id":owner["id"],"owner_names":owner["names"],
                        "path":_WO_A_NARROW_PATH,"capturing":True,"physical_entry":"bf16_cube_dense_nd_m1_mk128",
                        "shape_mnk":[flat.shape[0],w.shape[0],flat.shape[1]],
                        "binary_sha256":os.environ["TTR_DENSE_WO_A_M1_NARROW_SHA256"],
                        "same_original_weight_owner":True,"additional_weight_bytes":0},append=True)


def _preload(device):
    if device in _kernels:
        return
    from vllm_ascend.ops import ttr_wo_b_postload as wob
    tail = wob.tail_binary_config()
    if tail is None:
        raise RuntimeError("Dense GEMM requires the checked 0.32 physical NZ tail")
    wob.preload(device, tail)
    kernels = {"nz_full": wob._kernels[device], "nz_tail": wob._tail_kernels[device]}
    if ENABLE_ND:
        kernels["nd"] = NDKernel(os.environ["TTR_DENSE_ND_BINARY"],
                                os.environ["TTR_DENSE_ND_SHA256"], device,
                                wide_tile=True, block_k=256)
    if ENABLE_ND_TAIL:
        from vllm_ascend.ops.ttr_dense_nd_tail_client import DirectKernel as NDTailKernel
        kernels["nd_tail"] = NDTailKernel(os.environ["TTR_DENSE_ND_TAIL_BINARY"],
                                         os.environ["TTR_DENSE_ND_TAIL_SHA256"], device,
                                         wide_tile=True, block_k=256, variable_tiles=True)
    if ENABLE_WO_A_M1_NARROW:
        # Same checked ND-tail host ABI; only the ELF's internal BN/MK differ.
        # This preloads executable code, never copies or packs any weight.
        from vllm_ascend.ops.ttr_dense_nd_tail_unique_client import DirectKernel as UniqueNDTailKernel
        kernels[_WO_A_NARROW_PATH] = UniqueNDTailKernel(os.environ["TTR_DENSE_WO_A_M1_NARROW_BINARY"],
                                                 os.environ["TTR_DENSE_WO_A_M1_NARROW_SHA256"], device,
                                                 wide_tile=True, block_k=256, variable_tiles=True)
    _kernels[device] = kernels


def _attach_plain_linear(module):
    # Preserve any existing custom forward (quantized, fused, patched or
    # subclassed). Ordinary torch.nn.Linear has exactly F.linear semantics.
    if getattr(module, "_ttr_dense_plain_linear", False):
        return
    native = module.forward
    if getattr(native, "__func__", None) is not torch.nn.Linear.forward:
        return
    @wraps(native)
    def forwarded(input):
        return torch.ops.vllm.unquantized_gemm(input, module.weight, module.bias)
    module.forward = forwarded
    module._ttr_dense_plain_linear = True


def prepare(runner):
    """Preload once after weight load, before graph capture, on each worker.

    Only actual unquantized linear owner semantics qualify. Tied weights are
    grouped by physical storage address, with all owner aliases reported.
    """
    if not enabled():
        return {"mode": MODE, "owners": [], "additional_weight_bytes": 0}
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    exact_methods = (AscendUnquantizedLinearMethod, UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
    roots = [("target", runner.get_model()),
             ("draft", getattr(getattr(runner, "speculator", None), "model", None))]
    rows = {}
    devices = set()
    for root_name, root in roots:
        if root is None:
            continue
        for name, module in root.named_modules(remove_duplicate=False):
            plain = (type(module) is torch.nn.Linear
                     and (getattr(module, "_ttr_dense_plain_linear", False)
                          or getattr(module.forward, "__func__", None) is torch.nn.Linear.forward))
            if type(getattr(module, "quant_method", None)) not in exact_methods and not plain:
                continue
            weights = [("weight", getattr(module, "weight", None))]
            # The established WO-A single-local-group native path already
            # owns a contiguous NK cache before graph preparation. Reuse
            # that exact physical owner and do not derive a second copy.
            incumbent = getattr(module, "_r7_wo_a_nk", None)
            if incumbent is not None:
                weights.append(("_r7_wo_a_nk", incumbent))
            for attr, w in weights:
                path = weight_path(w) if w is not None else None
                if path is None:
                    continue
                # No references/copies of weights held by dispatch. Actual physical
                # pointer may change at runtime; eligibility is still checked then.
                devices.add(w.device)
                row = rows.setdefault(_key(w), {"names": [], "weight_shape": list(w.shape),
                                               "weight_path": path, "dtype": str(w.dtype),
                                               "incumbent_wo_a_nk": False})
                row["incumbent_wo_a_nk"] |= (attr == "_r7_wo_a_nk")
                row["direct_nn_linear"] = row.get("direct_nn_linear", False) or plain
                if plain and attr == "weight":
                    _attach_plain_linear(module)
                label = root_name + "." + name
                if attr != "weight":
                    label += ":" + attr
                row["names"].append(label)
    for device in devices:
        _preload(device)
    _owners.clear()
    _roster.clear()
    _wo_a_m1_narrow_weights.clear()
    _wo_a_m1_narrow_seen.clear()
    for i, (key, row) in enumerate(sorted(rows.items(), key=lambda item: sorted(item[1]["names"])), 1):
        row["id"] = i
        row["names"] = sorted(set(row["names"]))
        _owners[key] = row
        # Existing owner discovery labels true physical native NK caches;
        # no specific model dimension or layer enters the specialization.
        row["wo_a_m1_narrow_available"] = bool(ENABLE_WO_A_M1_NARROW and row["incumbent_wo_a_nk"]
                                             and row["weight_path"] == "nd")
        if row["wo_a_m1_narrow_available"]:
            _wo_a_m1_narrow_weights.add(key)
        _roster.append(row)
    if _route_witnessing():
        from vllm_ascend import speed_ablation_probe as probe
        probe.register_loaded("dense", list(_roster))
    return {"mode": MODE, "nd": ENABLE_ND, "nd_tail": ENABLE_ND_TAIL, "owners": list(_roster),
            "additional_weight_bytes": 0}


def reset_witness():
    global _witness, _fallback
    _witness, _fallback = [], []


def finish_witness():
    global _witness, _fallback
    if _witness is None:
        raise RuntimeError("No dense witness was started")
    rows, fallback, _witness, _fallback = _witness, _fallback, None, None
    out = []
    for entry, metrics in rows:
        ss_err, ss_ref, max_abs, finite, difference_count = [value.item() for value in metrics]
        entry.update(relative_l2=(ss_err / max(ss_ref, 1e-30)) ** .5,
                     max_abs=max_abs, finite=bool(finite),
                     differences=difference_count)
        out.append(entry)
    return {"calls": out, "owners": list(_roster), "physical_count": len(out),
            "native_fallback": fallback}


def clear_witness():
    global _witness, _fallback
    _witness, _fallback = None, None


def begin_reference_inventory():
    global _reference
    _reference = []


def finish_reference_inventory():
    global _reference
    if _reference is None:
        raise RuntimeError("No dense reference inventory was started")
    rows, _reference = _reference, None
    return rows


def clear_reference_inventory():
    global _reference
    _reference = None


def dispatch(x, w, bias=None):
    active = selected()
    if not active and _reference is None:
        return None
    original_shape = tuple(x.shape)
    # F.linear permits arbitrary leading dimensions; a contiguous ND view
    # needs no copies and every leading row denotes one independent GEMM row.
    if (x.ndim != 2 and x.ndim >= 1 and x.shape[-1] > 0
            and x.device.type == "npu" and x.is_contiguous()
            and not x.storage_offset() and torch_npu.get_npu_format(x) in (0, 2)):
        flat = x.view(math.prod(original_shape[:-1]), original_shape[-1])
    else:
        flat = x
    path = _specialize_wo_a_m1(call_path(flat, w, bias), flat, w)
    owner = None
    measure_arm = None
    route_witness = _route_witnessing()
    if route_witness:
        from vllm_ascend import speed_ablation_probe as probe
        measure_arm = "dense"
        # A separate WO-A-only *measurement arm* isolates the cost of the
        # already-existing NK cache. This is not a deployment gate: dense
        # mode and production always obey only the actual tensor contract.
        if measure_arm == "wo_a" or _reference is not None or probe._hits is not None:
            owner = (_owners.get(_key(w)) if w.device.type == "npu" else None) or {
                "id": -1, "names": ["unregistered"], "incumbent_wo_a_nk": False}
        if measure_arm == "wo_a" and not owner["incumbent_wo_a_nk"]:
            return None
    if not active:
        if path is not None:
            _reference.append({"owner": owner["id"], "names": owner["names"],
                               "path": path, "shape_mnk": [flat.shape[0], w.shape[0], flat.shape[1]],
                               "logical_input_shape": list(original_shape),
                               "incumbent_wo_a_nk": owner["incumbent_wo_a_nk"],
                               "direct_nn_linear": owner.get("direct_nn_linear", False)})
        return None
    if path is None:
        if _witness is not None:
            # Record all genuine backend calls in the witness, including
            # native fallback, so absence of candidate hits is not passed off
            # as success. Unsupported contracts still execute normally.
            owner = _owners.get(_key(w)) if w.device.type == "npu" else None
            _fallback.append({"owner": owner["id"] if owner else -1,
                              "names": owner["names"] if owner else ["unregistered"],
                              "activation_shape": list(x.shape), "weight_shape": list(w.shape),
                              "activation_dtype": str(x.dtype), "weight_dtype": str(w.dtype),
                              "bias": bias is not None,
                              "weight_format": torch_npu.get_npu_format(w) if w.device.type == "npu" else None})
        return None
    if x.device not in _kernels:
        raise RuntimeError("Dense GEMM must be preloaded before any eligible call")
    # Actual call contract and owner before physical launch, not a weight-only roster.
    capturing = probe.expect("dense", owner["id"], flat.shape[0]) if route_witness else None
    result = _kernels[x.device][path](flat, w)
    if path == _WO_A_NARROW_PATH and capturing is True:
        _record_wo_a_m1_narrow_capture(owner, flat, w)
    if x.ndim != 2:
        result = result.view(*original_shape[:-1], w.shape[0])
    if route_witness:
        if probe._hits is not None:
            probe.hit("dense", owner["id"], flat.shape[0], capture=capturing)
            if _witness is not None:
                # Exact same local operands, only in an UNTIMED witness
                # (after the real candidate). Timed/production graph routes
                # perform no extra native computation or synchronization.
                native = torch.nn.functional.linear(x, w)
                diff = result.float() - native.float()
                ref = native.float()
                metrics = ((diff*diff).sum(), (ref*ref).sum(), diff.abs().max(),
                           torch.isfinite(result).all() & torch.isfinite(native).all(),
                           (result != native).sum())
                _witness.append(({"owner": owner["id"], "names": owner["names"],
                                  "path": path, "shape_mnk": [flat.shape[0], w.shape[0], flat.shape[1]],
                                  "logical_input_shape": list(original_shape),
                                  "incumbent_wo_a_nk": owner["incumbent_wo_a_nk"],
                                  "direct_nn_linear": owner.get("direct_nn_linear", False)},
                                 metrics))
    return result
