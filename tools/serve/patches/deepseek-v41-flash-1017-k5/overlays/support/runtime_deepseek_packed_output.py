"""Private non-SP MC2 output fusion; imported only by an opt-in runner view.

The scope is host control during an opaque MoE call, never model/KV state.
The opaque call still returns two full, non-aliasing tensors to its original
fake implementation and downstream transforms.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

import torch
from vllm.forward_context import is_forward_context_available
from vllm_ascend.ascend_forward_context import _EXTRA_CTX

_active = ContextVar('packed_moe_finalize', default=None)
_kernel = None
_selected = set()


def groups():
    from vllm.distributed import get_tp_group, get_dp_group, get_ep_group
    tp = get_tp_group()
    return tp.world_size, tp.rank_in_group, get_dp_group().world_size, get_ep_group().world_size


def tensor_metadata(tensor, rows):
    return (tensor is not None and tensor.device.type == 'npu'
            and tensor.dtype == torch.bfloat16 and tensor.ndim == 2
            and tuple(tensor.shape) == (rows, 5120) and tensor.is_contiguous())


def bridge_owner(owner):
    """Layers where the original shared reduction can run inside the MoE op."""
    config = owner.moe_config
    return (not config.is_sequence_parallel and not config.skip_final_all_reduce
            and config.hidden_dim_unpadded == 5120 and owner.ascend_shared_experts is not None
            and getattr(owner, 'routed_input_transform', None) is None
            and getattr(owner, 'routed_output_transform', None) is None
            and not getattr(owner._quant_method, 'has_unpadded_output', False)
            and not owner._should_reduce_routed_before_combine()
            and owner._get_shared_expert_parallel_mode().name == 'TENSOR_PARALLEL')


def policy(owner, tensor):
    if (tensor is None or tensor.ndim != 2 or tensor.shape[0] not in (5, 6)
            or not tensor_metadata(tensor, tensor.shape[0]) or not bridge_owner(owner)
            or getattr(owner, 'lora_context', None) is not None):
        return False
    tp, rank, dp, ep = groups()
    return tp == 8 and dp == 1 and ep == 8 and 0 <= rank < 8


@contextmanager
def _scope(owner, tensor, rank):
    if _active.get() is not None:
        raise RuntimeError('Nested packed MoE scopes are unsupported')
    if rank is None:
        yield None
        return
    state = SimpleNamespace(owner=owner, rows=tensor.shape[0], rank=rank, finalizers=0,
                            native_finalize=None)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)


def scope(owner, tensor):
    return _scope(owner, tensor, groups()[1] if policy(owner, tensor) else None)


def scope_032(owner, tensor):
    # The routed expert can select its own communication method. Open a
    # candidate scope here, then inspect the actual method in its finalizer.
    rank = None
    # Keep original full-capture-only optimization boundary. Eager
    # forwarding uses the original communication and no CPU MIN vote.
    # This is an execution-geometry condition: at most one physical row
    # per TP owner, with real MC2 finalizer and group-wide output vote.
    if (is_forward_context_available() and _EXTRA_CTX.capturing
            and bridge_owner(owner) and tensor is not None and tensor.ndim == 2):
        tp, tp_rank, dp, ep = groups()
        if tp == 8 and dp == 1 and ep == 8 and 0 <= tp_rank < tp and 0 < tensor.shape[0] <= tp:
            rank = tp_rank
    return _scope(owner, tensor, rank)


def defer_finalize(finalizer, hidden, padded_shape):
    state = _active.get()
    if state is None:
        return False
    assert finalizer.tp_size == 8 and finalizer.tp_rank == state.rank
    assert not finalizer.replace_allreduce and finalizer.num_tokens == state.rows
    assert tuple(padded_shape) == (8, 5120)
    assert tensor_metadata(hidden, 1)
    assert state.finalizers == 0, 'More than one routed finalizer in one MoE call'
    state.finalizers += 1
    return True


def defer_finalize_032(finalizer, padded_shape, context, mc2, native_finalize):
    state = _active.get()
    if state is None:
        return False
    assert state.finalizers == 0, 'More than one routed finalizer in one MoE call'
    if (context.moe_comm_type is not mc2
            or getattr(context.moe_comm_method, 'prepare_finalize', None) is not finalizer
            or finalizer.replace_allreduce or finalizer.tp_size != 8
            or context.padded_num_tokens != finalizer.tp_size
            or padded_shape is None or tuple(padded_shape) != (finalizer.tp_size, 5120)):
        return False
    state.finalizers += 1
    state.native_finalize = native_finalize
    state.finalizer_matches = finalizer.tp_rank == state.rank and finalizer.num_tokens == state.rows
    return True


def skip_shared_reduce(owner, shared):
    # Only metadata: safe for the outer model's FakeTensor tracing. Runtime
    # format queries and communication stay inside the opaque forward call.
    return policy(owner, shared)


def build_kernel():
    global triton, tl
    import triton
    import triton.language as tl

    @triton.jit
    def pack_rows(shared,routed,output,M:tl.constexpr,H:tl.constexpr,
                  RANK:tl.constexpr,BLOCK:tl.constexpr):
        row=tl.program_id(0)
        col=tl.arange(0,BLOCK)
        valid=col<H
        s=tl.load(shared+row*H+col,valid,other=0)
        r=tl.load(routed+col,valid&(row==RANK),other=0)
        tl.store(output+row*H+col,s,valid)
        tl.store(output+M*H+row*H+col,r,valid)
    return pack_rows


def pack_reduce(shared, routed, rank):
    import torch_npu
    from vllm.distributed import tensor_model_parallel_all_reduce
    assert tensor_metadata(shared, shared.shape[0]) and tensor_metadata(routed, 1)
    assert shared.device == routed.device
    assert all(torch_npu.get_npu_format(t) in (0, 2) for t in (shared, routed))
    global _kernel
    if _kernel is None:
        _kernel = build_kernel()
    rows = shared.shape[0]
    packed = torch.empty((2, rows, 5120), dtype=shared.dtype, device=shared.device)
    _kernel[(rows,)](shared, routed, packed, rows, 5120, rank, 8192)
    reduced = tensor_model_parallel_all_reduce(packed)
    assert tuple(reduced.shape) == (2, rows, 5120) and reduced.dtype == torch.bfloat16
    return split_result(reduced)


def split_result(reduced):
    # The original opaque operator promises independent outputs. One clone
    # prevents the two planes from aliasing, without changing either value.
    return reduced[0].clone(), reduced[1]


def packable_outputs(shared, routed, rows):
    import torch_npu
    return (tensor_metadata(shared, rows) and tensor_metadata(routed, 1)
            and shared.device == routed.device
            and all(torch_npu.get_npu_format(t) in (0, 2) for t in (shared, routed)))


def agree_packable(local_ok):
    from vllm.distributed import get_tp_group

    # The private MC2 geometry is shared across TP ranks, but physical output
    # format need not be. A CPU vote fixes one collective schedule for the
    # entire rank group before graph capture records the device collectives.
    vote = torch.tensor(int(local_ok), dtype=torch.int32, device='cpu')
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN,
                                 group=get_tp_group().cpu_group)
    return bool(vote.item())


def finish_032(owner, pair, state):
    """Return the same two outputs after either the native or packed reduction."""
    from_native = owner._maybe_reduce_shared_expert_output
    if state is None or state.finalizers == 0:
        shared, routed = pair
        return from_native(shared, owner._fused_output_is_reduced), routed
    assert state.owner is owner and _active.get() is state
    assert state.finalizers == 1 and state.native_finalize is not None
    shared, routed = pair
    eligible = (state.finalizer_matches and owner._fused_output_is_reduced
                and getattr(owner, 'lora_context', None) is None
                and getattr(owner.routed_experts, '_ascend_moe_lora_context', None) is None
                and packable_outputs(shared, routed, state.rows))
    if agree_packable(eligible):
        return finish(owner, pair, state)
    # The actual MC2 finalizer deferred its routed gather. Restore that exact
    # gather before calling the original shared reduction.
    routed = state.native_finalize()
    return from_native(shared, owner._fused_output_is_reduced), routed


def finish(owner, pair, state):
    if state is None:
        return pair
    assert state.owner is owner and _active.get() is state
    assert state.finalizers == 1, 'Eligible MoE did not use the expected MC2 finalizer'
    assert owner._fused_output_is_reduced is True
    assert isinstance(pair, tuple) and len(pair) == 2
    shared, routed = pair
    assert tensor_metadata(shared, state.rows) and tensor_metadata(routed, 1)
    output = pack_reduce(shared, routed, state.rank)
    assert all(tensor_metadata(t, state.rows) for t in output)
    if (state.rows, state.rank) not in _selected:
        _selected.add((state.rows, state.rank))
        print('Packed MoE output selected: '+str(dict(rows=state.rows, rank=state.rank,
              routed_finalizers=1, output_channels=2, shared_reduce_skipped=True)), flush=True)
    return output
