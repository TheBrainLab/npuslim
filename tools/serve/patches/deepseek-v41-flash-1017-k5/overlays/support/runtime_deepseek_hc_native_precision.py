"""FFN-only AIV projection matching the measured native HF32 input rounding.

The deployed A3 HcPre source enables HF32 with TransMode1. Three isolated
sparse-basis probes identify 11 explicit fraction bits, nearest ties away.
Weights remain FP32; this models the native operation's input conversion.
"""
import torch
import triton
import triton.language as tl

from runtime_deepseek_hc_vector import _mix


@triton.jit
def _project_native_hf32(X, W, Mix, Square, K: tl.constexpr, BK: tl.constexpr):
    row, channel = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, BK)
    accum = tl.full((BK,), 0., tl.float32)
    squares = tl.full((BK,), 0., tl.float32)
    for block in range(tl.cdiv(K, BK)):
        offset = block * BK + k
        x = tl.load(X + row * K + offset, offset < K, 0).to(tl.float32)
        w = tl.load(W + channel * K + offset, offset < K, 0)
        raw = w.to(tl.uint32, bitcast=True)
        finite = (raw & tl.full((), 0x7f800000, tl.uint32)) != tl.full((), 0x7f800000, tl.uint32)
        rounded = ((raw + tl.full((), 0x800, tl.uint32)) &
                   tl.full((), 0xfffff000, tl.uint32)).to(tl.float32, bitcast=True)
        w = tl.where(finite, rounded, w)
        # BF16 residuals already fit within the native input precision.
        accum = accum + x * w
        if channel == 0:
            squares = squares + x * x
    tl.store(Mix + row * 24 + channel, tl.sum(accum, 0))
    if channel == 0:
        tl.store(Square + row, tl.sum(squares, 0))


def statistics(x, weight, scale, base):
    m = x.shape[0]
    mix = torch.empty((m, 24), dtype=torch.float32, device=x.device)
    square = torch.empty((m,), dtype=torch.float32, device=x.device)
    pre = torch.empty((m, 4), dtype=torch.float32, device=x.device)
    post = torch.empty_like(pre)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=x.device)
    _project_native_hf32[(m, 24)](x, weight, mix, square, 20480, 4096,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    _mix[(m,)](mix, square, scale, base, pre, post, comb, 20480, 1e-6, 1e-20,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return post, comb, pre
