import json,importlib,importlib.machinery,importlib.util,sys,ctypes
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
MODEL=Path('/m')
LOCAL_EXPERTS=48
def load_cann_operator():
    # The installed ops package eagerly discovers every unrelated extension.
    # Point only the package namespace at its original sources for this test.
    root = "cann_ops_transformer"
    name = root + ".ops"
    if name not in sys.modules:
        sdk_spec = importlib.util.find_spec(root)
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(Path(sdk_spec.origin).parent / "ops")]
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        sdk = importlib.import_module(root)
        sdk.ops = package
    return importlib.import_module(name + ".mc2.mega_moe.mega_moe")
def load_mega_weights(rank, w4, method, config, intermediate, layer_id):
    from safetensors import safe_open
    from vllm.forward_context import create_forward_context, override_forward_context
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    mapping = json.loads((MODEL / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
    prefixes = [f"layers.{layer_id}.ffn.experts.{i}." for i in range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)]
    requested = {}
    suffixes = ("weight", "weight_scale", "scale_bias")
    for prefix in prefixes:
        for projection in ("w1", "w3", "w2"):
            for suffix in suffixes:
                key = f"{prefix}{projection}.{suffix}"
                requested.setdefault(mapping[key], []).append(key)
    values = {}
    for filename, keys in requested.items():
        with safe_open(str(MODEL / filename), framework="pt") as shard:
            values.update({key: shard.get_tensor(key) for key in keys})
    assert intermediate == 2304
    padded = values
    layer = torch.nn.Module()
    for suffix in suffixes:
        gate_up = [torch.cat([padded[f"{prefix}{p}.{suffix}"] for p in ("w1", "w3")]) for prefix in prefixes]
        down = [padded[f"{prefix}w2.{suffix}"] for prefix in prefixes]
        for name, tensors in (("w13", gate_up), ("w2", down)):
            layer.register_parameter(
                f"{name}_{suffix}", torch.nn.Parameter(torch.stack(tensors).npu(), requires_grad=False)
            )
    original = w4.use_cann_megamoe
    w4.use_cann_megamoe = lambda _: True
    try:
        method.process_weights_after_loading(layer)
    finally:
        w4.use_cann_megamoe = original
    with override_forward_context(create_forward_context(None, config)):
        previous = _EXTRA_CTX.use_mega_moe
        _EXTRA_CTX.use_mega_moe = True
        try:
            weights = method.get_fused_mc2_weights(layer)
        finally:
            _EXTRA_CTX.use_mega_moe = previous
    assert len(weights.w1) == len(weights.w2) == LOCAL_EXPERTS
    for tensors, shape in ((weights.w1, (5120, intermediate)), (weights.w2, (intermediate, 2560))):
        assert all(t.shape == shape and t.dtype == torch.int8 and torch_npu.get_npu_format(t) == 29 for t in tensors)
    assert all(t.dtype == torch.int64 for t in weights.w1_scale + weights.w2_scale)
    assert all(t.dtype == torch.float32 for t in weights.w1_scale_bias + weights.w2_scale_bias)
    return weights
def transposed_fractals(packed):
    """Map logical K x (N/2) byte pairs to nZ order, with pairs along K."""
    k, half_n = packed.shape
    assert k % 64 == 0 and half_n % 8 == 0
    pairs = packed.view(torch.uint8).reshape(k // 64, 32, 2, half_n)
    even_k = pairs[:, :, 0, :].transpose(1, 2)
    odd_k = pairs[:, :, 1, :].transpose(1, 2)
    # nZ linear order is [K//64, N, K%64]. Two K rows occupy each byte.
    even_n = (even_k & 15) | ((odd_k & 15) << 4)
    odd_n = ((even_k >> 4) & 15) | (odd_k & 240)
    fractals = torch.stack((even_n, odd_n), dim=2)
    tiles = fractals.reshape(k // 64, half_n // 128, 256, 32)
    return tiles.permute(1, 0, 2, 3).contiguous().view(torch.int8).reshape_as(packed)

def repack_weights(weights):
    acl = ctypes.CDLL("libascendcl.so")
    copy = acl.aclrtMemcpyAsync
    copy.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                     ctypes.c_int, ctypes.c_void_p)
    copy.restype = ctypes.c_int
    stream = torch.npu.current_stream().npu_stream
    for dest in (*weights.w1, *weights.w2):
        assert torch_npu.get_npu_format(dest) == 29 and dest.storage_offset() == 0
        source = torch_npu.npu_format_cast(dest, 2).cpu().contiguous()
        raw = transposed_fractals(source).npu()
        assert dest.untyped_storage().nbytes() == raw.numel() == dest.numel()
        result = copy(dest.data_ptr(), raw.numel(), raw.data_ptr(), raw.numel(), 3, stream)
        assert result == 0, f"aclrtMemcpyAsync returned {result}"
        torch.npu.synchronize()
def exchange(planes, group):
    """Send [consumer TP, source rows, hidden] and receive [source TP, source rows, hidden]."""
    if planes.ndim != 3 or planes.shape[0] != dist.get_world_size(group) or not planes.is_contiguous():
        raise ValueError("Expected one contiguous plane per destination in TP group order")
    received = torch.empty_like(planes)
    dist.all_to_all_single(received, planes, group=group)
    return received.flatten(0, 1)