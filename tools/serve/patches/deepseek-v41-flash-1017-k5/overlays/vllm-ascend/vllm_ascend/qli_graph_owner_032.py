"""Original FULL graph plus guarded QLI sibling; no per-replay device sync."""
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
import os
import time
import logging

from vllm_ascend import qli_graph_runtime_032 as runtime
from vllm_ascend.qli_graph_guard_032 import descriptor_ok,schedule_upper

LOG=logging.getLogger(__name__)
ENGRAM=("_engram_graph_events","_engram_prepare_stream","_engram_capture_stream","_engram_capture_events")
_STATE=None
_PENDING=None
# Deployment can set "off" for no unbounded per-request guard ledger.
# Qualification retains only actual executed guard decisions, not NPU Events.
_ROUTE_DIAGNOSTICS=os.getenv("TTR_032_QLI_ROUTE_DIAGNOSTICS","off")
if _ROUTE_DIAGNOSTICS not in ("off","guard"):
    raise ValueError("Unknown production QLI guard observer mode")


class Sibling:
    """Same proven 0.32 native graph registry isolation."""
    def __init__(self,params_module,engram,key):
        self.key=key
        self.graphs={}
        self.abi=params_module
        if params_module.get_graph_params() is None:
            raise ValueError("Missing original native GraphParams")
        rows=key.num_tokens
        self.params=params_module.GraphParams({rows:[]},{rows:None},{rows:[]},{rows:[]})
        self.engram=engram
        self.engram_fields={field: {} if field=="_engram_graph_events" else None for field in ENGRAM}
        self.in_scope=False

    @contextmanager
    def use(self,manager):
        if self.in_scope:
            raise RuntimeError("Nested QLI sibling graph use")
        self.in_scope=True
        original=(manager.graphs,self.abi.get_graph_params(),
                  {k:getattr(self.engram,k) for k in ENGRAM})
        try:
            manager.graphs=self.graphs
            self.abi._graph_params=self.params
            for k,val in self.engram_fields.items():
                setattr(self.engram,k,val)
            yield
        finally:
            self.graphs=manager.graphs
            self.params=self.abi.get_graph_params()
            self.engram_fields={k:getattr(self.engram,k) for k in ENGRAM}
            manager.graphs,self.abi._graph_params,old_engram=original
            for k,val in old_engram.items():
                setattr(self.engram,k,val)
            self.in_scope=False


def capture_one(manager,model,native_capture,make_forward,progress,params,engram,key):
    sibling=Sibling(params,engram,key)
    def private_forward(desc,warmup):
        if desc!=key:
            raise ValueError("Candidate capture selected another graph descriptor")
        forward=make_forward(desc,warmup=warmup)
        def run(mode):
            # Native capture invokes the model once for warmup and once inside
            # the actual graph. Both execute exactly the same QLI route.
            with runtime.capture_scope(model,desc):
                return forward(mode)
        return run
    previous=manager._capture_descs
    from torch import npu
    prior={"allocated":npu.memory_allocated(),"reserved":npu.memory_reserved()}
    try:
        with sibling.use(manager):
            manager._capture_descs={key.cg_mode:[key]}
            native_capture(private_forward,progress)
    finally:
        manager._capture_descs=previous
    if set(sibling.graphs)!={key} or sibling.graphs[key] is manager.graphs[key]:
        raise RuntimeError("Candidate graph does not own a distinct executable")
    sibling.memory={"allocated_delta":npu.memory_allocated()-prior["allocated"],
                    "reserved_delta":npu.memory_reserved()-prior["reserved"]}
    return sibling


def capture(manager,model,native_capture,make_forward,progress):
    global _STATE
    native_capture(make_forward,progress)
    route=os.getenv("TTR_032_QLI_GRAPH_ROUTE","off")
    if route=="off":
        return
    # This graph carrier is ordinary non-speculative DP1; native graph
    # semantics outside this scope stay unchanged.
    cfg=manager.vllm_config.parallel_config
    if (type(manager).__name__!="ModelAclGraphManager" or getattr(model,"is_draft_model",True)
            or getattr(model,"is_draft_model_prefill",True)
            or manager._max_full_descs_to_capture is not None
            or manager._capture_mem_samples is not None):
        return
    if (cfg.data_parallel_size!=1 or cfg.pipeline_parallel_size!=1
            or cfg.prefill_context_parallel_size!=1 or cfg.decode_context_parallel_size!=1
            or manager.vllm_config.kv_transfer_config is not None):
        raise ValueError("This no-extra-collective graph carrier requires one replicated TP group")
    if _STATE is not None:
        raise RuntimeError("Unexpected second target graph manager")
    keys=[d for d in manager.graphs if descriptor_ok(d)]
    if not keys:
        raise ValueError("No stock FULL decode descriptor matches the actual candidate graph contract")
    binding=runtime.bind(model,route)
    engrams=[m for m in model.modules() if all(k in vars(m) for k in ENGRAM)]
    if len(engrams)!=1:
        raise RuntimeError("Cannot identify the original target Engram graph registry")
    from vllm_ascend.compilation import acl_graph
    siblings={key:capture_one(manager,model,native_capture,make_forward,progress,acl_graph,engrams[0],key)
              for key in keys}
    # The startup-only rank agreement is outside all real requests. A
    # replicated TP scheduler subsequently supplies the SAME CPU lengths to
    # every rank; no extra communication or device read occurs during replay.
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    tp=get_tp_group()
    facts=runtime.facts()
    normalized=tuple(sorted((d.num_tokens,d.num_reqs,d.uniform_token_count) for d in siblings))
    owner_routes=tuple(sorted(binding["owners"].values()))
    report=(normalized,owner_routes,binding["bound"],route)
    if tp.world_size>1:
        reports=[None]*tp.world_size
        dist.all_gather_object(reports,report,group=tp.cpu_group)
        if reports != [report]*tp.world_size:
            raise RuntimeError("TP ranks did not capture identical QLI ownership and keys")
    _STATE=SimpleNamespace(manager=manager,siblings=siblings,bound=binding["bound"],route=route,
                           mode=os.getenv("TTR_032_QLI_GRAPH_DEFAULT","native"),capture=facts,rank=tp.rank_in_group,
                           eligible_owners=owner_routes,routes=Counter(),timings=[],current=None,min_upper=None,max_upper=None)
    LOG.info("QLI FULL graph siblings rank=%d route=%s bound=%d desc=%s physical=%s",
             _STATE.rank,route,_STATE.bound,normalized,owner_routes)


@contextmanager
def select(runner,manager,desc,batch,scheduler,dummy,profile,active_loras,skip_compiled):
    s=_STATE
    if s is None or s.manager is not manager:
        yield
        return
    eligible=(not dummy and not profile and active_loras==0 and not skip_compiled
              and runner.dp_size==1 and runner.pcp_manager is None
              and runner.adaptive_verification is None and runner.dcp_size==1
              and desc in s.siblings)
    upper=(schedule_upper(desc,batch,scheduler,runner.req_states.num_computed_tokens_np,s.bound)
           if eligible else None)
    if upper is None:
        if _ROUTE_DIAGNOSTICS=="guard" and not dummy and not profile and desc.cg_mode.name=="FULL":
            s.routes["native_outside_guard"]+=1
        yield
        return
    if s.current is not None:
        raise RuntimeError("Nested live graph selection")
    name=s.mode
    if _ROUTE_DIAGNOSTICS=="guard":
        s.routes[name]+=1
        s.min_upper=upper if s.min_upper is None else min(s.min_upper,upper)
        s.max_upper=upper if s.max_upper is None else max(s.max_upper,upper)
    s.current={"arm":name,"upper":upper,"rows":desc.num_tokens}
    try:
        if name=="candidate":
            with s.siblings[desc].use(manager):
                yield
        else:
            yield
    finally:
        s.current=None


def start_clock():
    """Record one real target FULL replay; no synchronization."""
    global _PENDING
    s=_STATE
    if _ROUTE_DIAGNOSTICS!="guard" or s is None or s.current is None:
        return
    if _PENDING is not None:
        raise RuntimeError("Previous ordinary decode step did not reach logits")
    _PENDING=dict(s.current)


def end_clock():
    global _PENDING
    if _PENDING is None:
        return
    s=_STATE
    # Executed only after the actual model logits boundary.
    s.timings.append(_PENDING)
    _PENDING=None


def set_mode(worker,mode):
    s=_STATE
    if s is None or mode not in ("native","candidate") or _PENDING is not None:
        raise ValueError("No ready QLI graph owner or an invalid arm")
    # Only change the CPU selector between drained requests, not during a graph.
    if worker.model_runner.req_states.req_id_to_index:
        raise RuntimeError("Cannot switch graph arm before the request drains")
    s.mode=mode
    s.routes.clear()
    s.timings.clear()
    s.min_upper=s.max_upper=None
    return {"rank":s.rank,"mode":mode,"route":s.route}


def status(worker):
    s=_STATE
    if s is None or _PENDING is not None or worker.model_runner.req_states.req_id_to_index:
        raise RuntimeError("Graph timing receipt requires a drained service")
    rows=list(s.timings)
    return {"rank":s.rank,"mode":s.mode,"route":s.route,"bound":s.bound,
            "physical_capture":s.capture,"eligible_owners":[{"layer":l,"mode":m,"ratio":c} for l,m,c in s.eligible_owners],
            "routes":dict(s.routes),
            "min_scheduler_upper":s.min_upper,"max_scheduler_upper":s.max_upper,
            "steps":rows,"timing_enabled":False,"private_graphs":[{"rows":key.num_tokens,"requests":key.num_reqs,
                                      "memory":value.memory} for key,value in s.siblings.items()]}
