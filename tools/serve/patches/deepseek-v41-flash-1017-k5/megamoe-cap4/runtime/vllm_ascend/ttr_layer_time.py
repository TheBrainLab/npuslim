"""Discover W4A8 routed experts for the isolated 0.32 MegaMoE service."""

import os
import re
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm_ascend.ttr_mega_topology_032 import Topology


BANK_MIB = 832
BANK_BYTES = BANK_MIB * 1024 * 1024
FIELDS = ("w1", "w2", "w1_scale", "w2_scale", "w1_scale_bias", "w2_scale_bias")
PARAMETERS = (("w13_weight", (48, 5120, 576)), ("w2_weight", (48, 2304, 640)))
_ATTACHED = False


def select(found, budget, requested):
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a nonnegative MegaMoE resident byte budget")
    if requested is not None:
        if len(requested) != len(set(requested)) or any(layer not in found for layer in requested):
            raise ValueError("An explicitly requested Megamoe layer lacks the validated contract")
        if len(requested) * BANK_BYTES > budget:
            raise ValueError("The requested weight banks exceed the resident budget")
        return tuple(sorted(requested))
    return tuple(sorted(found)[:budget // BANK_BYTES])


def inspect(model, rank):
    start, end = rank * 48, (rank + 1) * 48
    expected_map = torch.full((384,), -1, dtype=torch.int32)
    expected_map[start:end] = torch.arange(48, dtype=torch.int32)
    found = {}
    for name, decoder in model.named_modules():
        match = re.fullmatch(r"(?:\w+\.)*layers\.(\d+)", name)
        if not match or type(decoder).__name__ != "DeepseekV41DecoderLayer":
            continue
        layer = int(match[1])
        target = decoder.mlp
        if (getattr(target, "layer_idx", None), getattr(target, "ep_rank", None),
                getattr(target, "n_physical_experts", None), getattr(target, "n_local_physical_experts", None),
                getattr(target, "physical_expert_start", None), getattr(target, "physical_expert_end", None),
                getattr(target, "n_shared_experts", None), getattr(target, "enable_eplb", None),
                getattr(target, "hash", None)) != (layer, rank, 384, 48, start, end, 1, False, False):
            continue
        owners = []
        for owner in target.modules():
            weights = [getattr(owner, attr, None) for attr, _ in PARAMETERS]
            # These tensors identify model ownership. The SDK consumes a
            # separate checkpoint-backed bank, whose packing is checked at load.
            if all(isinstance(weight, torch.Tensor) and weight.dtype == torch.int32
                   and tuple(weight.shape) == shape and weight.device.type in ("npu", "privateuseone")
                   for weight, (_, shape) in zip(weights, PARAMETERS)):
                owners.append(owner)
        if not owners:
            continue
        if any(any(getattr(owner, attr) is not getattr(owners[0], attr) for attr, _ in PARAMETERS) for owner in owners):
            raise ValueError(f"MegaMoE layer {layer} has multiple native weight banks")
        maps = [owner.ascend_expert_map for owner in owners if getattr(owner, "ascend_expert_map", None) is not None]
        if not maps or any(t.ndim != 1 or t.numel() < 384 or not torch.equal(t[:384].cpu(), expected_map) for t in maps):
            continue
        if layer in found:
            raise ValueError(f"Duplicate main-model layer {layer}")
        found[layer] = owners
    return found


def bank_storage(weights):
    storages = {}
    for name in FIELDS:
        pieces = getattr(weights, name)
        if len(pieces) != 48:
            raise ValueError(f"Packed field {name} does not cover all local experts")
        for tensor in pieces:
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr())
            size = storage.nbytes()
            if key[1] <= 0 or not size:
                raise ValueError(f"Missing packed storage in {name}")
            storages[key] = size
    return storages


def agree(ep, status):
    """Finish the CPU vote before any rank takes a different startup branch."""
    reports = [None] * ep.world_size
    dist.all_gather_object(reports, (ep.rank_in_group, status), group=ep.cpu_group)
    if reports != [(i, status) for i in range(ep.world_size)] or status[0] != "ready":
        raise ValueError(f"MegaMoE startup contract differs across ranks: {reports}")


class ReturnStream:
    def __init__(self, active, states):
        self.states = states
        self.audit_phase = None
        self.audit_steps = 0
        self._init_stream(active)

    def audit(self, point, scheduler_tokens):
        if not self.states:
            return
        marker = Path('/loader-init/auto-runtime-phase')
        if not marker.is_file():
            return
        phase = marker.read_text().strip()
        if point == 'before':
            if phase == self.audit_phase:
                return
            self.audit_phase = phase
            self.audit_steps = 0
        elif self.audit_steps >= 4:
            return
        if point == 'after':
            self.audit_steps += 1
        # Synchronization is strictly limited to the acceptance witness.
        # Record both compiler-side route executions and captured device replay.
        torch.npu.synchronize()
        for state in self.states:
            state._record('acceptance_runtime', request_phase=phase, point=point,
                          step=self.audit_steps, local_scheduled_tokens=scheduler_tokens,
                          eager_executions=int(state.route_uses[0].cpu().item()),
                          graph_executions=int(state.route_uses[1].cpu().item()))

    def _init_stream(self, active):
        self.last_stream = None
        self.finished = torch.npu.Event(enable_timing=False) if active else None

    def enter(self):
        if self.finished is None:
            return None
        stream = torch.npu.current_stream()
        if self.last_stream is not None and self.last_stream != stream.npu_stream:
            stream.wait_event(self.finished)
        return stream

    def leave(self, stream):
        if stream is not None:
            self.finished.record(stream)
            self.last_stream = stream.npu_stream


def attach(model):
    from vllm_ascend.ttr_candidate_planes import PlaneWeights, register_layers

    global _ATTACHED
    if _ATTACHED:
        raise ValueError("Duplicate MegaMoE attachment")
    budget = int(os.environ["TTR_032_MEGAMOE_RESIDENT_BYTES"])
    selection = os.environ.get("TTR_032_MEGAMOE_LAYERS")
    requested = tuple(map(int, selection.split(","))) if selection else None
    ep = get_ep_group()
    tp = get_tp_group()
    rank = ep.rank_in_group
    # Establish a common contract roster before any EP collective or weight bank is created.
    try:
        topology = Topology.from_groups(ep, tp, get_dp_group(), dist.get_world_size(), dist.get_rank())
        found = inspect(model, rank)
        if requested is not None:
            raise ValueError("Native-bank MegaMoE requires every eligible layer; remove the layer selection")
        selected = tuple(sorted(found))
        if not selected or budget < 0:
            raise ValueError("No eligible W4A8 layers or invalid additional-weight budget")
        status = ("ready", tuple(sorted(found)), budget, requested, selected, topology.tp, topology.dp)
    except ValueError as exc:
        status = ("invalid", str(exc))
    agree(ep, status)
    # Prime the incumbent native communication groups before creating
    # any extra symmetric-buffer MegaMoE group. One startup collective
    # uses the exact native list AllGatherV family, not a warmup bypass.
    from vllm_ascend.mega_native_mc2_032 import prime_original_native_groups
    native_device=getattr(found[selected[0]][0],PARAMETERS[0][0]).device
    from vllm_ascend.distributed.parallel_state import get_mc2_group
    primed=prime_original_native_groups(ep,tp,get_mc2_group(),native_device)
    receipt=Path('/loader-init')/f'native-group-prime-rank{rank}.json'
    with receipt.open('x') as output:
        __import__('json').dump({'rank':rank,**primed},output,indent=2)
    if os.geteuid() == 0:
        owner = receipt.parent.stat()
        os.chown(receipt, owner.st_uid, owner.st_gid)
    resident = {}
    states = []
    for layer in selected:
        try:
            state = PlaneWeights(layer, selected[-1], found[layer][0])
            state.route_uses = tuple(torch.zeros((1,), dtype=torch.int32,
                device=getattr(found[layer][0], PARAMETERS[0][0]).device) for _ in range(2))
            state.route_increment = torch.ones_like(state.route_uses[0])
            from vllm_ascend.mega_native_weights_032 import FIELDS as native_fields
            native = {
                (str(getattr(found[layer][0], name).device),
                 getattr(found[layer][0], name).untyped_storage().data_ptr()):
                getattr(found[layer][0], name).untyped_storage().nbytes()
                for _, name, *_ in native_fields
            }
            for owner in found[layer]:
                for _, name, *_ in native_fields:
                    if getattr(owner, name) is not getattr(found[layer][0], name):
                        raise ValueError("The model reports incompatible shared parameter owners")
            receipt = state.weight_receipt
            if set(native) & resident.keys() or len(native) != len(native_fields):
                raise ValueError("Two native expert banks overlap")
            if (receipt["native_alias_bytes"] != sum(native.values())
                    or receipt["additional_weight_bytes"] != 0
                    or receipt["actual_allocation_delta_bytes"] != 0):
                raise ValueError("Candidate expert bank does not exactly alias native parameters")
            bank = native
            status = ("ready", layer)
        except Exception as exc:
            # The model is still loading. No private EP group can be waiting on this rank yet.
            status = ("invalid", layer, type(exc).__name__, str(exc))
        agree(ep, status)
        resident.update(bank)
        states.append(state)
        state._record("resident_bank", bank_bytes=sum(bank.values()),
                      resident_budget_bytes=budget, native_fallback=True,
                      **state.weight_receipt)
    register_layers(selected)
    for position, state in enumerate(states):
        state.bind_workspace(states[0] if position else None)
        state.graph_call = getattr(torch.ops.ttr_model_fourplane, f"route_{state.layer_id}")
        for owner in found[state.layer_id]:
            owner._ttr_live_four_plane = state
        named_owners = {name: type(owner).__name__ for name, owner in model.named_modules(
            remove_duplicate=False) if any(owner is x for x in found[state.layer_id])}
        state._record('auto_owner_bound', eligible_layers=sorted(found),
                      selected_layers=list(selected), owner_modules=named_owners,
                      actual_graph_entry=f"route_{state.layer_id}", requested_layers=None)
    from vllm_ascend import speed_ablation_probe as probe
    if len(selected) != 40:
        raise ValueError("Incomplete target 40-layer owner roster")
    probe.register_eligible("mega_moe",selected)
    _ATTACHED = True
    return ReturnStream(active=bool(states), states=tuple(states))
