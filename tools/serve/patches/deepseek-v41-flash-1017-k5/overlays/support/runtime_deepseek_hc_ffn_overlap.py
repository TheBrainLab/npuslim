"""Private FFN statistics scheduling; original normalization and MoE stay outside.

The FP32 router input comes from the unchanged layer.rms_norm_cast.  Shared
post-mix calls the existing registered fused operation, including BF16 add.
"""
import hashlib
from pathlib import Path

import torch
import torch_npu
from vllm.utils.torch_utils import direct_register_custom_op

from runtime_deepseek_hc_overlap import native, premix_only
from runtime_deepseek_hc_native_precision import statistics as vector_statistics

_aux = None
_reported = set()
_source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def eligible(layer, x, pre):
    norm = layer.post_attention_layernorm
    return (pre is not None and not getattr(layer, 'use_sequence_parallel', False)
        and layer.hc_mult == 4 and layer.hc_sinkhorn_iters == 20
        and layer.norm_eps == 1e-20 and layer.hc_eps == 1e-6
        and not getattr(norm, 'bias_loaded', False)
        and getattr(norm, 'variance_epsilon', None) == 1e-20
        and getattr(norm, 'variance_size_override', None) is None
        and norm.weight.dtype == torch.bfloat16 and tuple(norm.weight.shape) == (5120,)
        and x.device.type in ('npu', 'privateuseone') and x.dtype == torch.bfloat16
        and x.ndim == 3 and x.shape[0] in (1, 5, 6) and tuple(x.shape[1:]) == (4, 5120)
        and x.is_contiguous() and tuple(pre.shape) == (x.shape[0], 4)
        and pre.dtype == torch.float32 and pre.device == x.device and pre.is_contiguous())


def _nd(values):
    return all(torch_npu.get_npu_format(t) in (0, 2) for t in values)


def _premix(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
            base: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    if not _nd((x, weight, scale, base, pre)):
        return native(x, weight, scale, base, pre)[0]
    return premix_only(x, pre)


def _premix_fake(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                 base: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], 5120), device=x.device, dtype=x.dtype)


def _statistics(anchor: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
                scale: torch.Tensor, base: torch.Tensor, pre: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # anchor is the exact FP32 normalization output.  Its opaque-op input edge
    # keeps statistics after the unchanged normalization in the exported graph.
    global _aux
    values = (x, weight, scale, base, pre)
    if not _nd(values):
        return native(*values)[1:]
    main = torch.npu.current_stream()
    if _aux is None:
        _aux = torch.npu.Stream()
    _aux.wait_stream(main)
    for t in values:
        t.record_stream(_aux)
    with torch.npu.stream(_aux):
        if x.shape[0] == 1:
            # Keep the real registered native V2 candidate; only aux stream
            # placement, duplicated ordered premix and join are new here.
            _, post, comb, next_pre = native(*values)
        else:
            post, comb, next_pre = vector_statistics(x, weight, scale, base)
    for t in (post, comb, next_pre):
        t.record_stream(main)
    if x.shape[0] not in _reported:
        _reported.add(x.shape[0])
        print('Native FFN statistics pipeline: ' + str(dict(rows=x.shape[0],
            statistics='registered_HcPre_v2' if x.shape[0] == 1 else 'AIV', start='after_original_rms_norm_cast',
            join='before_original_HC_post', source_sha256=_source_sha)), flush=True)
    return post, comb, next_pre


def _statistics_fake(anchor: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
                     scale: torch.Tensor, base: torch.Tensor, pre: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    return (torch.empty((m, 4), device=x.device, dtype=torch.float32),
            torch.empty((m, 4, 4), device=x.device, dtype=torch.float32),
            torch.empty((m, 4), device=x.device, dtype=torch.float32))


def _join():
    if _aux is not None:
        torch.npu.current_stream().wait_stream(_aux)


def _post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
          comb: torch.Tensor) -> torch.Tensor:
    _join()
    return torch.ops._C_ascend.npu_hc_post(x.unsqueeze(0), residual.unsqueeze(0),
        post.unsqueeze(0), comb.unsqueeze(0)).squeeze(0)


def _post_fake(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
               comb: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(residual, memory_format=torch.contiguous_format)


def _shared_post(shared: torch.Tensor, routed: torch.Tensor, residual: torch.Tensor,
                 post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    _join()
    return torch.ops.vllm.ascend_shared_hc_post(shared, routed, residual, post, comb)


def _shared_post_fake(shared: torch.Tensor, routed: torch.Tensor, residual: torch.Tensor,
                      post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(residual, memory_format=torch.contiguous_format)


for name, impl, fake in [
    ('r7_ffn_hc_premix', _premix, _premix_fake),
    ('r7_ffn_hc_statistics', _statistics, _statistics_fake),
    ('r7_ffn_hc_post', _post, _post_fake),
    ('r7_ffn_hc_shared_post', _shared_post, _shared_post_fake),
]:
    direct_register_custom_op(op_name=name, op_func=impl, mutates_args=[],
        fake_impl=fake, dispatch_key='PrivateUse1')


def premix(layer, x, pre):
    return torch.ops.vllm.r7_ffn_hc_premix(x, layer.hc_ffn_fn,
        layer.hc_ffn_scale, layer.hc_ffn_base, pre)


def statistics(layer, anchor, residual, pre):
    return torch.ops.vllm.r7_ffn_hc_statistics(anchor, residual, layer.hc_ffn_fn,
        layer.hc_ffn_scale, layer.hc_ffn_base, pre)


def post(x, residual, scale, comb):
    return torch.ops.vllm.r7_ffn_hc_post(x, residual, scale, comb)


def shared_post(shared, routed, residual, scale, comb):
    return torch.ops.vllm.r7_ffn_hc_shared_post(shared, routed, residual, scale, comb)
