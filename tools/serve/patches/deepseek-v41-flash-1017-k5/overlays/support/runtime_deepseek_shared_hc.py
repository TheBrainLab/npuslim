"""Fuse the shared+routed BF16 add with DeepSeek's HC post contraction.

Formula reference: deepseek-ai/TileKernels, tile_kernels/torch/mhc.py.
The add is explicitly rounded to BF16 before the FP32 HC contraction.
Only a private source-pinned single-stream candidate may defer the add.
"""
from typing import NamedTuple

import torch
import torch_npu
import triton
import triton.language as tl

from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter
from vllm.utils.torch_utils import direct_register_custom_op


class DeferredSharedAdd(NamedTuple):
    shared: torch.Tensor
    routed: torch.Tensor


_selected_rows = set()


def pair_eligible(left, right):
    return (left.device.type == 'npu' and left.device == right.device
            and left.dtype == right.dtype == torch.bfloat16
            and left.ndim == right.ndim == 2 and left.shape == right.shape
            and left.shape[0] in (5, 6) and left.shape[1] == 5120
            and left.is_contiguous() and right.is_contiguous())


def can_defer(owner, left, right, trunc_size, output_is_reduced):
    if (left is None
            or output_is_reduced is not True or trunc_size is not None
            or owner.moe_config.is_sequence_parallel
            or owner.moe_config.skip_final_all_reduce
            or isinstance(owner.router, ZeroExpertRouter)):
        return False
    return pair_eligible(left, right)


def defer(owner, shared, routed, trunc_size, output_is_reduced):
    if can_defer(owner, shared, routed, trunc_size, output_is_reduced):
        rows = shared.shape[0]
        if not torch.compiler.is_compiling() and rows not in _selected_rows:
            _selected_rows.add(rows)
            print('Native deferred shared HC: ' + str(dict(rows=rows, hidden=5120,
                  already_reduced=True, truncation=False, sequence_parallel=False)), flush=True)
        return DeferredSharedAdd(shared, routed)
    return None


def native(shared, routed, residual, post, comb):
    x = torch.add(shared, routed)  # Preserve the original BF16 rounding point.
    return torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(0), residual.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0)).squeeze(0)


def eligible(shared, routed, residual, post, comb):
    return (pair_eligible(shared, routed)
            and shared.device == residual.device == post.device == comb.device
            and residual.dtype == torch.bfloat16
            and post.dtype == comb.dtype == torch.float32
            and tuple(residual.shape) == (shared.shape[0], 4, 5120)
            and tuple(post.shape) == (shared.shape[0], 4)
            and tuple(comb.shape) == (shared.shape[0], 4, 4)
            and all(t.is_contiguous() for t in (residual, post, comb)))


@triton.jit
def _shared_post(L, X, R, P, C, Y, H: tl.constexpr, B: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    h = tile * B + tl.arange(0, B)
    mask = h < H
    left = tl.load(L + row * H + h, mask, 0).to(tl.float32)
    right = tl.load(X + row * H + h, mask, 0).to(tl.float32)
    # FP32-only addition is observably different under cancellation.
    x = (left + right).to(tl.bfloat16).to(tl.float32)
    r0 = tl.load(R + (row * 4 + 0) * H + h, mask, 0).to(tl.float32)
    r1 = tl.load(R + (row * 4 + 1) * H + h, mask, 0).to(tl.float32)
    r2 = tl.load(R + (row * 4 + 2) * H + h, mask, 0).to(tl.float32)
    r3 = tl.load(R + (row * 4 + 3) * H + h, mask, 0).to(tl.float32)
    for output in tl.static_range(4):
        value = x * tl.load(P + row * 4 + output)
        value = tl.fma(r0, tl.load(C + row * 16 + output), value)
        value = tl.fma(r1, tl.load(C + row * 16 + 4 + output), value)
        value = tl.fma(r2, tl.load(C + row * 16 + 8 + output), value)
        value = tl.fma(r3, tl.load(C + row * 16 + 12 + output), value)
        tl.store(Y + (row * 4 + output) * H + h, value, mask)


def _impl(shared: torch.Tensor, routed: torch.Tensor, residual: torch.Tensor,
          post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    if not eligible(shared, routed, residual, post, comb) or not all(
            torch_npu.get_npu_format(t) in (0, 2) for t in (shared, routed, residual, post, comb)):
        return native(shared, routed, residual, post, comb)
    output = torch.empty_like(residual, memory_format=torch.contiguous_format)
    _shared_post[(shared.shape[0], triton.cdiv(5120, 512))](
        shared, routed, residual, post, comb, output, 5120, 512)
    return output


def _fake(shared: torch.Tensor, routed: torch.Tensor, residual: torch.Tensor,
          post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(residual, memory_format=torch.contiguous_format)


direct_register_custom_op(op_name='ascend_shared_hc_post', op_func=_impl,
    mutates_args=[], fake_impl=_fake, dispatch_key='PrivateUse1')


def call(value, residual, post, comb):
    assert isinstance(value, DeferredSharedAdd)
    return torch.ops.vllm.ascend_shared_hc_post(value.shared, value.routed, residual, post, comb)
