"""Private, default-off normalization/quantization dataflow experiment.

Quantized tensors are explicit inputs to each opaque attention/MoE operation.
A lexical, one-use handoff exists only while that operation executes in Python;
it never retains data between calls, requests, warmup, or graph captures.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os

import torch

ENABLED = os.environ.get('R7_NATIVE_NORM_QUANT', '0') == '1'
_active = ContextVar('native_norm_quant_call', default=None)
_native = None
_installed = False
_mlps = {}
_reported = set()


def _version(x):
    try:
        return x._version
    except RuntimeError:  # Inference tensors have no version counter.
        return None


@dataclass
class Handoff:
    source: torch.Tensor
    quantized: torch.Tensor
    scale: torch.Tensor
    version: int | None
    used: int = 0


@contextmanager
def handoff(source, quantized, scale, *, required=True):
    assert source.ndim == 2 and quantized.shape == source.shape
    assert source.dtype == torch.bfloat16 and quantized.dtype == torch.int8
    assert scale.shape == (source.shape[0],) and scale.dtype == torch.float32
    assert source.device == quantized.device == scale.device
    assert all(x.is_contiguous() for x in (source, quantized, scale))
    value = Handoff(source, quantized, scale, _version(source))
    token = _active.set(value)
    try:
        yield value
    except BaseException:
        raise
    else:
        if required:
            assert value.used == 1, 'Prepared quantization was not consumed once'
    finally:
        _active.reset(token)


def take(x):
    """Accept an unchanged leading-row view of this call's exact BF16 output."""
    value = _active.get()
    if value is None or value.used:
        return None
    source = value.source
    if (x.device != source.device or x.dtype != source.dtype or x.ndim != 2
            or x.shape[1] != source.shape[1] or not 0 < x.shape[0] <= source.shape[0]
            or not x.is_contiguous() or x.stride() != source.stride()
            or x.data_ptr() != source.data_ptr() or _version(source) != value.version):
        return None
    value.used += 1
    q, scale = value.quantized[:x.shape[0]], value.scale[:x.shape[0]]
    if x.device.type in ('npu', 'privateuseone'):
        stream = torch.npu.current_stream()
        # The original consumer's milestone still orders production. Retain
        # the newly introduced q/scale storage on its actual consumer stream.
        q.record_stream(stream)
        scale.record_stream(stream)
    return q, scale


def cv_quantize(original, wrapper, x):
    if not wrapper._has_communication and wrapper._is_w8a8_dynamic:
        prepared = take(x)
        if prepared is not None:
            return prepared
    return original(wrapper, x)


def shared_prepare(original, shared, x, int_path):
    if shared._select_mlp_path() is int_path:
        prepared = take(x)
        if prepared is not None:
            return prepared
    return original(shared, x)


def initialize():
    """Load the already-qualified objects before any graph capture, once/rank."""
    global _native, _installed
    assert ENABLED
    if _installed:
        return
    import deepseek_native_norm_quant as native
    from vllm_ascend.ops.cv_linear import CVLinearWrapper
    from vllm_ascend.ops.fused_moe.shared_experts import (
        AscendSharedExperts, SharedExpertMLPPath,
    )
    with open(os.environ['R7_NORM_QUANT_CONFIG']) as f:
        config = json.load(f)
    native.configure(config['native_binaries'])
    _native = native
    original_cv = CVLinearWrapper.quantize
    original_shared = AscendSharedExperts._prepare_gate_up_input
    CVLinearWrapper.quantize = lambda self, x: cv_quantize(original_cv, self, x)
    AscendSharedExperts._prepare_gate_up_input = lambda self, x: shared_prepare(
        original_shared, self, x, SharedExpertMLPPath.A8_INT_FUSED)
    _installed = True


def register_mlp(name, mlp):
    assert name not in _mlps or _mlps[name] is mlp
    _mlps[name] = mlp


def eligible(layer, x):
    return (ENABLED and not getattr(layer, 'use_sequence_parallel', False)
            and not getattr(layer, 'use_sequence_parallel_moe', False)
            and layer.norm_eps == 1e-20
            and x.device.type in ('npu', 'privateuseone')
            and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[0] in (1, 5, 6) and x.shape[1] == 5120
            and x.is_contiguous())


def attention_allowed(layer):
    wrapper = layer.self_attn.dsa_attn.dsa_attn.impl.cv_wq_a
    norm_layer = layer.input_layernorm
    return (not getattr(layer, 'use_sequence_parallel', False)
            and not wrapper._has_communication and wrapper._is_w8a8_dynamic
            and not getattr(norm_layer, 'bias_loaded', False)
            and norm_layer.variance_epsilon == 1e-20
            and getattr(norm_layer, 'variance_size_override', None) is None
            and norm_layer.weight.shape == (5120,)
            and norm_layer.weight.dtype == torch.bfloat16
            and norm_layer.weight.is_contiguous())


def _witness(kind, rows):
    key = kind, rows
    if key not in _reported:
        _reported.add(key)
        print('Native normalization quantization handoff: ' + str(dict(
            path=kind, rows=rows, consumption='one_per_opaque_call')), flush=True)


@torch.library.custom_op('r7nq::norm', mutates_args=())
def norm(x: torch.Tensor, gamma: torch.Tensor, with_fp32: bool
         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert _native is not None
    return _native.fused(x, gamma, with_fp32)


@norm.register_fake
def _norm_fake(x, gamma, with_fp32):
    return (torch.empty_like(x), torch.empty_like(x, dtype=torch.int8),
            x.new_empty((x.shape[0],), dtype=torch.float32),
            torch.empty_like(x, dtype=torch.float32) if with_fp32
            else x.new_empty((0,), dtype=torch.float32))


@torch.library.custom_op('r7nq::attention', mutates_args=('output',))
def attention(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor,
              output: torch.Tensor, layer_name: str) -> None:
    from vllm.forward_context import get_forward_context
    context = get_forward_context()
    required = context.attn_metadata is not None
    with handoff(x, q, scale, required=required) as value:
        torch.ops.vllm.dsa_v41_forward(x, output, layer_name)
    if value.used:
        _witness('attention', x.shape[0])


@attention.register_fake
def _attention_fake(x, q, scale, output, layer_name):
    return None


@torch.library.custom_op('r7nq::moe', mutates_args=())
def moe(x: torch.Tensor, x_fp32: torch.Tensor, q: torch.Tensor,
        scale: torch.Tensor, input_ids: torch.Tensor | None,
        layer_name: str) -> torch.Tensor:
    with handoff(x, q, scale):
        output = _mlps[layer_name](x, input_ids=input_ids,
            hidden_states_fp32=x_fp32, already_sequence_parallel=False)
    assert isinstance(output, torch.Tensor), 'Deferred shared output is unsupported'
    _witness('shared_expert', x.shape[0])
    return output


@moe.register_fake
def _moe_fake(x, x_fp32, q, scale, input_ids, layer_name):
    return torch.empty_like(x)


@torch.library.custom_op('r7nq::moe_deferred', mutates_args=())
def moe_deferred(x: torch.Tensor, x_fp32: torch.Tensor, q: torch.Tensor,
                 scale: torch.Tensor, input_ids: torch.Tensor | None,
                 layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    from runtime_deepseek_shared_hc import DeferredSharedAdd
    with handoff(x, q, scale):
        output = _mlps[layer_name](x, input_ids=input_ids,
            hidden_states_fp32=x_fp32, already_sequence_parallel=False)
    assert isinstance(output, DeferredSharedAdd), 'Expected original deferred shared output'
    _witness('shared_expert_deferred', x.shape[0])
    return output.shared, output.routed


@moe_deferred.register_fake
def _moe_deferred_fake(x, x_fp32, q, scale, input_ids, layer_name):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op('r7nq::attention_begin', mutates_args=())
def attention_begin(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                    base: torch.Tensor, pre: torch.Tensor, gamma: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                               torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu
    import runtime_deepseek_hc_attention_overlap as hc
    values = x, weight, scale, base, pre
    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (*values, gamma)):
        y, post, comb, next_pre = hc.native(*values)
        y, q, q_scale, _ = _native.fused(y, gamma, False)
        return y, post, comb, next_pre, q, q_scale
    main = torch.npu.current_stream()
    if hc._aux is None:
        hc._aux = torch.npu.Stream()
    y = hc.premix_only(x, pre)
    normalized, q, q_scale, _ = _native.fused(y, gamma, False)
    hc._aux.wait_stream(main)
    for tensor in values:
        tensor.record_stream(hc._aux)
    with torch.npu.stream(hc._aux):
        post, comb, next_pre = hc._statistics_for_schedule(x, weight, scale, base, pre)
    for tensor in (post, comb, next_pre):
        tensor.record_stream(main)
    return normalized, post, comb, next_pre, q, q_scale


@attention_begin.register_fake
def _begin_fake(x, weight, scale, base, pre, gamma):
    m = x.shape[0]
    return (x.new_empty((m, 5120)), x.new_empty((m, 4), dtype=torch.float32),
            x.new_empty((m, 4, 4), dtype=torch.float32),
            x.new_empty((m, 4), dtype=torch.float32),
            x.new_empty((m, 5120), dtype=torch.int8),
            x.new_empty((m,), dtype=torch.float32))


def begin(layer, x, pre):
    return attention_begin(x, layer.hc_attn_fn, layer.hc_attn_scale,
                           layer.hc_attn_base, pre, layer.input_layernorm.weight)
