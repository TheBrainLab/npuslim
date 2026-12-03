"""Attach only the nominated physical projection before fastest-config graph capture."""

from copy import copy
import os


def _attach_kind(model, static_forward_context, kind):
    from vllm_ascend import speed_ablation_probe as probe
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41SWAAttention

    owners = [module for module in model.modules() if isinstance(module, DeepseekV41SWAAttention)]
    qualified = []
    if kind == "wo_b":
        from vllm_ascend.ops import ttr_wo_b_postload as candidate
        candidate.prepare(model)
        for owner in owners:
            projection = owner.wo_b
            if not getattr(projection, "_ttr_wob_target", False):
                continue
            original = projection.quant_method
            method = copy(original)
            method.apply = _wo_b_route(original.apply, projection, candidate, probe, owner.layer_idx)
            projection.quant_method = method
            qualified.append(owner.layer_idx)
    elif kind == "wq_b":
        from vllm_ascend.ttr_wqb_dynamic import attach as attach_wqb
        attach_wqb(model, static_forward_context, "/dynamic-build",
                   expected_sha=os.environ["TTR_STEP032_WQB_SHA256"])
        for owner in owners:
            # Both native producers are attached by the identical operator
            # contract. Role names are evidence identities, not admission gates.
            producers = (("attention", owner), ("indexer", getattr(owner,"indexer",None)))
            for role, target in producers:
                route = getattr(target, "_ttr_dynamic_wqb", None)
                if route is not None:
                    target._ttr_dynamic_wqb = _QueryRoute(route, probe, owner.layer_idx, role)
                    qualified.append((owner.layer_idx,role))
    else:
        raise ValueError(f"Unknown fastest-config projection: {probe.arm}")
    if not qualified or len(set(qualified)) != len(qualified):
        raise ValueError(f"Missing or ambiguous eligible projection roster: {qualified}")
    probe.register_eligible(kind, qualified)
    return sorted(qualified)


def _wo_b_route(native, projection, candidate, probe, layer_idx):
    def apply(layer, x, bias=None):
        if layer is projection and bias is None:
            value = candidate.run_candidate(x, layer.weight)
            if value is not None:
                probe.hit("wo_b", layer_idx, x.shape[0])
                return value
        return native(layer, x, bias)
    return apply


class _QueryRoute:
    def __init__(self, owner, probe, layer_idx, role):
        self.owner = owner
        self.probe = probe
        self.layer_idx = layer_idx
        self.role = role

    def stage(self, *args, **kwargs):
        return self.owner.stage(*args, **kwargs)

    def finish(self, ticket):
        value = self.owner.finish(ticket)
        self.probe.hit("wq_b", self.layer_idx, ticket[1].shape[0], self.role)
        return value


def attach(model, static_forward_context):
    from vllm_ascend import speed_ablation_probe as probe
    result = {}
    for kind in ("wo_b", "wq_b"):
        if probe.enabled(kind):
            result[kind] = _attach_kind(model, static_forward_context, kind)
    if not result:
        raise ValueError("No projection candidate selected")
    return result
