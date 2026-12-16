"""One geometry-aware 910C WQ-B candidate for all loaded compatible projections."""

import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu


ENTRY = "wqb_dynamic_910c"
DEFAULT_HEAD_WIDTH = 512
DEFAULT_ROPE_WIDTH = 64
HEADS_PER_TILE = 8
MAX_ROW_GROUP = 64
MAX_BLOCKS = 48
MAX_DIMENSION = (1 << 32) - 1


def valid_geometry(heads, head_width, rope_width):
    return (all(isinstance(n, int) and 0 < n <= MAX_DIMENSION for n in (heads, head_width, rope_width))
            and rope_width <= head_width and rope_width % 2 == 0)


def launch_blocks(rows, heads, head_width=DEFAULT_HEAD_WIDTH, rope_width=DEFAULT_ROPE_WIDTH):
    if not (0 < rows <= MAX_DIMENSION and valid_geometry(heads,head_width,rope_width)):
        raise ValueError("invalid WQ-B launch dimensions")
    if head_width > 512 or head_width % 16 or rope_width != 64:
        return min(rows, MAX_BLOCKS) if heads*head_width % 16 == 0 else 1
    row_group = min((rows + MAX_BLOCKS - 1) // MAX_BLOCKS, MAX_ROW_GROUP)
    row_tiles = (rows + row_group - 1) // row_group
    head_tiles = (heads + HEADS_PER_TILE - 1) // HEADS_PER_TILE
    return min(row_tiles * head_tiles, MAX_BLOCKS)


class Arguments(ct.Structure):
    _fields_ = [
        ("acc", ct.c_void_p), ("column", ct.c_void_p), ("token", ct.c_void_p),
        ("cos", ct.c_void_p), ("sin", ct.c_void_p), ("out", ct.c_void_p),
        ("rows", ct.c_uint32), ("heads", ct.c_uint32),
        ("head_width", ct.c_uint32), ("rope_width", ct.c_uint32),
    ]


def dense(tensor, dtype, shape, device, *, alignment=32):
    return (isinstance(tensor, torch.Tensor) and tensor.dtype == dtype and tensor.device == device
            and tensor.shape == shape and tensor.is_contiguous() and tensor.data_ptr() % alignment == 0
            and torch_npu.get_npu_format(tensor) in (0, 2))


def angles_match(tensor, rows, device, rope_width):
    return (isinstance(tensor, torch.Tensor) and tensor.ndim >= 2
            and tensor.shape == (rows, *((1,) * (tensor.ndim - 2)), rope_width)
            and dense(tensor, torch.float32, tensor.shape, device))


class Kernel:
    def __init__(self, build, device, expected_sha=None):
        build = Path(build)
        info = json.loads((build / "build.json").read_bytes())
        path = build / "dynamic.elf"
        digest = sha256(path.read_bytes()).hexdigest()
        if (info["arch"] != "dav-2201" or info["file"] != path.name or info["entry"] != ENTRY
                or info["sha256"] != digest or (expected_sha is not None and digest != expected_sha)):
            raise ValueError("WQ-B build manifest or device binary differs")
        if ct.sizeof(Arguments) != 64 or Arguments.rows.offset != 48 or Arguments.head_width.offset!=56:
            raise ValueError("unexpected WQ-B host argument ABI")
        self.device = device
        self.acl = ct.CDLL("libascendcl.so")
        p = ct.c_void_p
        for name, args in {
            "aclrtBinaryLoadFromFile": [ct.c_char_p, p, ct.POINTER(p)],
            "aclrtBinaryGetFunction": [p, ct.c_char_p, ct.POINTER(p)],
            "aclrtLaunchKernelWithHostArgs": [p, ct.c_uint32, p, p, p, ct.c_size_t, p, ct.c_size_t],
            "aclrtBinaryUnLoad": [p],
        }.items():
            fn = getattr(self.acl, name)
            fn.argtypes, fn.restype = args, ct.c_int
        self.module, self.entry = p(), p()
        with torch.npu.device(device):
            torch.npu.current_stream(device)
            self.call("aclrtBinaryLoadFromFile", bytes(path.resolve()), None, ct.byref(self.module))
            try:
                self.call("aclrtBinaryGetFunction", self.module, ENTRY.encode(), ct.byref(self.entry))
            except RuntimeError:
                self.call("aclrtBinaryUnLoad", self.module)
                raise

    def call(self, name, *args):
        error = getattr(self.acl, name)(*args)
        if error:
            raise RuntimeError(f"{name} returned {error}")

    def submit(self, raw, column, token, cosine, sine, head_width=DEFAULT_HEAD_WIDTH, rope_width=DEFAULT_ROPE_WIDTH):
        rows, cols = raw.shape
        if (not dense(column, torch.bfloat16, (cols,), self.device)
                or not dense(token, torch.float32, (rows,), self.device, alignment=4)
                or not angles_match(cosine, rows, self.device,rope_width)
                or not angles_match(sine, rows, self.device,rope_width)):
            raise ValueError("WQ-B epilogue operands violate its layout")
        return self._submit(raw, column, token, cosine, sine, rows, cols, head_width, rope_width)

    def _submit(self, raw, column, token, cosine, sine, rows, cols, head_width, rope_width):
        # The attached path already qualified the loaded scale and the exact
        # token and angle tensors that travel with the projection.
        if (head_width<=0 or cols % head_width or not valid_geometry(cols//head_width,head_width,rope_width)
                or not dense(raw, torch.int32, (rows, cols), self.device)) :
            raise ValueError("WQ-B epilogue accumulator is not ND INT32")
        heads = cols // head_width
        blocks = launch_blocks(rows, heads, head_width, rope_width)
        output = raw.new_empty((rows, heads, head_width), dtype=torch.bfloat16)
        if not dense(output, torch.bfloat16, (rows, heads, head_width), self.device):
            raise ValueError("WQ-B epilogue destination is not ND BF16")
        tensors = (raw, column, token, cosine, sine, output)
        args = Arguments(*(t.data_ptr() for t in tensors), rows, heads, head_width, rope_width)
        stream = torch.npu.current_stream(self.device)
        self.call("aclrtLaunchKernelWithHostArgs", self.entry, blocks, stream.npu_stream, None,
                  ct.byref(args), ct.sizeof(args), None, 0)
        for tensor in tensors:
            tensor.record_stream(stream)
        return output

    def close(self):
        with torch.npu.device(self.device):
            torch.npu.synchronize(self.device)
            self.call("aclrtBinaryUnLoad", self.module)


class Owner:
    def __init__(self, wrapper, kernel, enabled, heads, head_width, rope_width):
        self.wrapper = wrapper
        self.kernel = kernel
        self.weight = wrapper.linear.weight
        self.scale = wrapper.linear.weight_scale
        self.bound_ptrs = (self.weight.data_ptr(), self.scale.data_ptr())
        self.input_width, self.output_width = self.weight.shape
        self.heads,self.head_width,self.rope_width = heads,head_width,rope_width
        if self.output_width!=heads*head_width or not valid_geometry(heads,head_width,rope_width):
            raise ValueError("Inconsistent bound WQ-B geometry")
        self.unit = torch.ones_like(self.scale)
        self.enabled = enabled
        self.launches = 0

    def _accepts(self, value, cosine, sine):
        if not (self.enabled and value.ndim == 2 and 0 < value.shape[0] <= MAX_DIMENSION
                and value.dtype == torch.bfloat16 and value.shape[1] == self.input_width
                and value.device == self.weight.device):
            return False
        return angles_match(cosine, value.shape[0], value.device,self.rope_width) and angles_match(sine, value.shape[0], value.device,self.rope_width)

    def stage(self, value, cosine, sine, *, quantized=None):
        if not self._accepts(value, cosine, sine):
            return None
        if quantized is None:
            wrapper = self.wrapper
            quant, token = wrapper.quantize(value)
            bias = wrapper.linear.bias
        else:
            wrapper, quant, token, bias = quantized
        rows = value.shape[0]
        if not (wrapper is self.wrapper and wrapper.linear.weight is self.weight
                and wrapper.linear.weight_scale is self.scale and bias is None
                and (self.weight.data_ptr(), self.scale.data_ptr()) == self.bound_ptrs
                and not wrapper._has_communication and wrapper._is_w8a8_dynamic
                and dense(quant, torch.int8, (rows, self.input_width), self.weight.device)
                and dense(token, torch.float32, (rows,), self.weight.device, alignment=4)):
            return None
        raw = torch_npu.npu_quant_matmul(quant, self.weight, self.unit, pertoken_scale=None,
                                        bias=None, output_dtype=torch.int32)
        return raw, token, cosine, sine

    def finish(self, ticket):
        raw, token, cosine, sine = ticket
        output = self.kernel._submit(raw, self.scale, token, cosine, sine, token.shape[0], self.output_width, self.head_width,self.rope_width)
        self.launches += 1
        return output


def compatible(linear, wrapper, heads, head_width, rope_width):
    """Geometry, dtype, quantization and sharding—not layer/role identities."""
    if not (wrapper.linear is linear and not wrapper._has_communication
            and wrapper._is_w8a8_dynamic and not getattr(wrapper, "_is_mxfp8_dynamic", False)
            and linear.bias is None and valid_geometry(heads,head_width,rope_width)):
        return False
    weight, scale = linear.weight, getattr(linear, "weight_scale", None)
    if not (weight.ndim == 2 and weight.device.type == "npu"
            and weight.dtype == torch.int8 and weight.is_contiguous() and weight.data_ptr() % 32 == 0
            and torch_npu.get_npu_format(weight) == 29):
        return False
    cols = heads * head_width
    return (weight.shape[0] > 0 and weight.shape[1] == cols
            and dense(scale, torch.bfloat16, (cols,), weight.device))


def attach(model, static_forward_context, build, *, enabled=True, expected_sha=None):
    """Bind every actual WQ-B producer consumed by forward interleaved suffix RoPE.

    Parent modules supply the true consumer geometry. Attention and replicated
    indexer use the *same* admission predicate and kernel. An unobserved layer,
    head count, or row count never changes that predicate.
    """
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
    from vllm_ascend.ops.cv_linear import CVLinearWrapper

    owners, kernels, seen = [], {}, set()
    def bind(target, linear, wrapper, heads, width, rope):
        if not isinstance(wrapper,CVLinearWrapper) or not compatible(linear,wrapper,heads,width,rope):
            return None
        if id(target) in seen or getattr(target, "_ttr_dynamic_wqb", None) is not None:
            raise ValueError("WQ-B projection already owns a device backend")
        device = linear.weight.device
        if device not in kernels:
            kernels[device] = Kernel(build, device, expected_sha)
        owner = Owner(wrapper,kernels[device],enabled,heads,width,rope)
        target._ttr_dynamic_wqb=owner
        seen.add(id(target)); owners.append(owner)
        return owner

    for attn in model.modules():
        if not isinstance(getattr(attn,"v41_impl",None),AscendDSAV41Impl):
            continue
        if static_forward_context.get(attn.v41_layer_name) is not attn:
            continue
        wrapper=attn.dsa_attn.dsa_attn.impl.cv_wq_b
        bind(attn,attn.wq_b,wrapper,int(attn.n_local_heads),int(attn.head_dim),
             int(attn.head_dim-attn.nope_head_dim))
        indexer=getattr(attn,"indexer",None)
        if indexer is not None and getattr(indexer,"wq_b",None) is not None:
            # The ordinary replicated Indexer WQ-B has no collective. Use
            # native CVLinearWrapper's actual quant/communication checks and
            # existing post-load format-29 weight; don't repack/duplicate it.
            bind(indexer,indexer.wq_b,CVLinearWrapper(indexer.wq_b),int(indexer.n_heads),
                 int(indexer.width),int(indexer.rope_width))
    return owners
