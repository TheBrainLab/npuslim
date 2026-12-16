"""Opt-in attention-only HC statistics overlap, with an explicit post join.

No FFN, router FP32 normalization, shared expert, collective or KV changes.
This module is installed only in a private source-pinned candidate view.
"""
import torch
import torch_npu
import hashlib
from pathlib import Path
from vllm.utils.torch_utils import direct_register_custom_op
from runtime_deepseek_hc_overlap import native, premix_only, vector_statistics

_aux = None
_reported = set()
_source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def eligible(layer, x, pre):
    norm = layer.input_layernorm
    return (pre is not None and not getattr(layer, 'use_sequence_parallel', False)
        and layer.hc_mult == 4 and layer.hc_sinkhorn_iters == 20
        and layer.norm_eps == 1e-20 and layer.hc_eps == 1e-6
        and not getattr(norm, 'bias_loaded', False)
        and getattr(norm, 'variance_epsilon', None) == 1e-20
        and getattr(norm, 'variance_size_override', None) is None
        and x.device.type in ('npu', 'privateuseone') and x.dtype == torch.bfloat16
        and x.ndim == 3 and x.shape[0] in (1, 5, 6) and tuple(x.shape[1:]) == (4, 5120)
        and x.is_contiguous() and tuple(pre.shape) == (x.shape[0], 4)
        and pre.dtype == torch.float32 and pre.device == x.device and pre.is_contiguous()
        and norm.weight.dtype == torch.bfloat16 and tuple(norm.weight.shape) == (5120,))


def _statistics_for_schedule(x, weight, scale, base, pre):
    if x.shape[0] == 1:
        # Single-source-token schedule. Actual same registered native V2
        # ABI still computes all statistics; only its event placement changes.
        _, post, comb, next_pre = native(x, weight, scale, base, pre)
        return post, comb, next_pre
    # Preserve the inherited 5/6-row vector-overlap implementation verbatim.
    return vector_statistics(x, weight, scale, base)


def _begin(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
           base: torch.Tensor, pre: torch.Tensor, gamma: torch.Tensor
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    global _aux
    values = (x, weight, scale, base, pre)
    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (*values, gamma)):
        y, post, comb, next_pre = native(*values)
        return torch_npu.npu_rms_norm(y, gamma, 1e-20)[0], post, comb, next_pre
    main = torch.npu.current_stream()
    if _aux is None:
        _aux = torch.npu.Stream()
    if x.shape[0] not in _reported:
        _reported.add(x.shape[0])
        print('Native attention statistics pipeline: ' + str(dict(rows=x.shape[0],
            hidden=5120, statistics='registered_HcPre_v2' if x.shape[0] == 1 else 'AIV', join='before_attention_post',
            source_sha256=_source_sha)), flush=True)
    y = premix_only(x, pre)
    normalized = torch_npu.npu_rms_norm(y, gamma, 1e-20)[0]
    _aux.wait_stream(main)
    for tensor in values:
        tensor.record_stream(_aux)
    with torch.npu.stream(_aux):
        post, comb, next_pre = _statistics_for_schedule(x, weight, scale, base, pre)
    for tensor in (post, comb, next_pre):
        tensor.record_stream(main)
    return normalized, post, comb, next_pre


def _begin_fake(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                base: torch.Tensor, pre: torch.Tensor, gamma: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    return (torch.empty((m, 5120), device=x.device, dtype=x.dtype),
            torch.empty((m, 4), device=x.device, dtype=torch.float32),
            torch.empty((m, 4, 4), device=x.device, dtype=torch.float32),
            torch.empty((m, 4), device=x.device, dtype=torch.float32))


def _post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
          comb: torch.Tensor) -> torch.Tensor:
    if _aux is not None:
        torch.npu.current_stream().wait_stream(_aux)
    return torch.ops._C_ascend.npu_hc_post(x.unsqueeze(0), residual.unsqueeze(0),
        post.unsqueeze(0), comb.unsqueeze(0)).squeeze(0)


def _post_fake(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
               comb: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(residual, memory_format=torch.contiguous_format)


direct_register_custom_op(op_name='r7_attention_hc_begin', op_func=_begin,
    mutates_args=[], fake_impl=_begin_fake, dispatch_key='PrivateUse1')
direct_register_custom_op(op_name='r7_attention_hc_post', op_func=_post,
    mutates_args=[], fake_impl=_post_fake, dispatch_key='PrivateUse1')


def begin(layer, x, pre):
    return torch.ops.vllm.r7_attention_hc_begin(x, layer.hc_attn_fn,
        layer.hc_attn_scale, layer.hc_attn_base, pre, layer.input_layernorm.weight)


def post(x, residual, scale, comb):
    return torch.ops.vllm.r7_attention_hc_post(x, residual, scale, comb)
