"""Component-only single-pass HC schedule; not installed into a model.

Reuse the original full native v3 for statistics and its fourth output.
Only provided-premix input mixing is duplicated on the main stream.
The existing weighted kernel preserves the native ordered FP32 reduction.
"""
import torch
from runtime_deepseek_hc_vector import _weighted, _project, _mix


def native(x, weight, scale, base, premix):
    return torch.ops._C_ascend.npu_hc_pre_v3(x, weight, scale, base, premix,
        hc_mult=4, hc_sinkhorn_iters=20, norm_eps=1e-20, hc_eps=1e-6)


def premix_only(x, premix):
    assert x.ndim == 3 and tuple(x.shape[1:]) == (4, 5120)
    assert x.shape[0] in (1, 5, 6) and x.dtype == torch.bfloat16
    assert premix.shape == (x.shape[0], 4) and premix.dtype == torch.float32
    assert x.is_contiguous() and premix.is_contiguous() and x.device == premix.device
    y = torch.empty((x.shape[0], 5120), dtype=x.dtype, device=x.device)
    _weighted[(x.shape[0], 5)](x, premix, y, 5120, 1024,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y


def serial(values, work):
    y, post, comb, next_pre = native(*values)
    output = work(y)
    return output, y, post, comb, next_pre


def overlap(values, work, aux):
    if values[-1] is None:
        return serial(values, work)
    main = torch.npu.current_stream()
    y = premix_only(values[0], values[-1])
    # Both branches consume immutable input; no subsequent layer can begin
    # until the join. Every invocation has its own native output allocations.
    aux.wait_stream(main)
    for tensor in values:
        tensor.record_stream(aux)
    with torch.npu.stream(aux):
        statistics = native(*values)
    output = work(y)
    main.wait_stream(aux)
    for tensor in statistics:
        tensor.record_stream(main)
    return output, y, *statistics[1:]


def vector_statistics(x, weight, scale, base):
    """Reuse the existing fixed B4096 vector projection and 20-round mix."""
    m = x.shape[0]
    mix = torch.empty((m, 24), dtype=torch.float32, device=x.device)
    square = torch.empty((m,), dtype=torch.float32, device=x.device)
    pre = torch.empty((m, 4), dtype=torch.float32, device=x.device)
    post = torch.empty_like(pre)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=x.device)
    _project[(m, 24)](x, weight, mix, square, 20480, 4096,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    _mix[(m,)](mix, square, scale, base, pre, post, comb, 20480, 1e-6, 1e-20,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return post, comb, pre


def split(values, prepare, compute, aux, vector=False):
    if values[-1] is None:
        return serial(values, lambda y: compute(prepare(y)))
    main = torch.npu.current_stream()
    y = premix_only(values[0], values[-1])
    prepared = prepare(y)
    aux.wait_stream(main)
    for tensor in values:
        tensor.record_stream(aux)
    with torch.npu.stream(aux):
        statistics = vector_statistics(*values[:4]) if vector else native(*values)
    output = compute(prepared)
    main.wait_stream(aux)
    for tensor in statistics:
        tensor.record_stream(main)
    return output, y, *(statistics if vector else statistics[1:])
