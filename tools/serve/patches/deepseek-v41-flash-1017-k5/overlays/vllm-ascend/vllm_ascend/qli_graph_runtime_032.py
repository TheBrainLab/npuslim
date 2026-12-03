"""Graph-stable candidate routes, selected ONLY during independent capture."""
from contextlib import contextmanager
from collections import Counter
import torch

from vllm_ascend import qli_graph_frame_032 as eager
from vllm_ascend import qli_long_kernels_032 as kernels
from vllm_ascend import qli_aiv_sort_runtime_032 as exact_short
from vllm_ascend.qli_aiv_native_sort_client_032 import DirectSort
from vllm_ascend.qli_graph_blocks_032 import write_blocks


_BINDING=None
_ACTIVE=None
_CAPTURE_FACTS=[]


def bind(model,route):
    global _BINDING
    if _BINDING is not None or route not in ("covered","score","all"):
        raise ValueError("Invalid or repeated graph QLI model binding")
    # The actual target decoder owns all source/consumer topology. No layer
    # ID, tested row count, or deployment shape defines a kernel contract.
    core=getattr(model,"model",model)
    layers=list(getattr(core,"layers",()))
    if not layers:
        # Some runner wrappers expose the target decoder through modules()
        # instead of the public core property; bind actual decoder objects.
        layers=[m for m in model.modules() if type(m).__name__=="DeepseekV41DecoderLayer"
                and hasattr(m,"self_attn") and hasattr(m,"layer_idx")]
    if not layers or len({layer.layer_idx for layer in layers})!=len(layers):
        raise ValueError("Cannot identify the one real target decoder topology")
    owners={}
    topology=None
    all_group=[]
    group_owners={}
    for layer in layers:
        attn=layer.self_attn
        role=attn.role
        if not role.is_index_source:
            continue
        idx=attn.indexer
        if topology is None:
            topology=attn.topology
        elif attn.topology!=topology:
            raise ValueError("Different target topology between participating indexers")
        mode=eager.role_mode(role)
        if mode in (1,2):
            all_group.append(role)
            group_owners[role.layer_idx]=idx
        wanted=(route in ("covered","all") and mode in (1,2)) or (route in ("score","all") and mode==3)
        if not wanted:
            continue
        if (idx is None or idx.packed_cache_ops is not None
                or getattr(attn,"uses_a5_packed_cache",False)
                or role.compress_ratio not in (1,2)
                or (mode in (1,2) and role.compress_ratio!=1)):
            raise ValueError("Graph candidate cannot silently replace another physical QLI backend")
        key=id(attn.indexer)
        if key in owners:
            raise ValueError("Duplicate physical graph indexer owner")
        owners[key]=(role.layer_idx,mode,role.compress_ratio)
    if not owners or topology is None:
        raise ValueError("No eligible target graph QLI owners")
    source=[r for r in all_group if r.is_candidate_source]
    declared={r.layer_idx for r in topology.layers if r.is_index_source
              and (r.is_candidate_source or r.uses_candidate_filter)}
    if route in ("covered","all"):
        if (len(source)!=1 or {r.layer_idx for r in all_group}!=declared
                or {l for l,m,c in owners.values() if m in (1,2)}!=declared):
            raise ValueError("The full-coverage graph needs the source and every actual consumer")
        source_role=source[0]
        if (not source_role.is_kv_source or not group_owners[source_role.layer_idx].owns_k
                or any(r.kv_source_layer!=source_role.layer_idx or group_owners[r.layer_idx].owns_k
                       for r in all_group if r.layer_idx!=source_role.layer_idx)):
            raise ValueError("Actual producer/consumer K ownership differs from the native shared-source topology")
    bound=topology.candidate_topk_blocks*topology.candidate_block_size
    if bound<=0:
        raise ValueError("Invalid native candidate capacity")
    # Actual compiled standalone vector sort, created outside private capture.
    sort=(DirectSort('/qli-short-aiv-priority/a.out','0177faf1520d150eae6eaf33c398a5d9d7189c8397a437cbb52254278c028f23',torch.device("npu",torch.npu.current_device()))
          if any(mode==3 for _,mode,_ in owners.values()) else None)
    _BINDING={"model":model,"owners":owners,"bound":bound,"route":route,"sort":sort}
    return _BINDING


def active():
    return _ACTIVE is not None


@contextmanager
def capture_scope(model,desc):
    global _ACTIVE
    if _BINDING is None or _BINDING["model"] is not model or _ACTIVE is not None:
        raise RuntimeError("Unexpected private QLI capture lifecycle")
    _ACTIVE={"visits":Counter(),"routes":[],"descriptor":desc}
    try:
        yield
        expected=set(_BINDING["owners"])
        if set(_ACTIVE["visits"])!=expected or any(x!=1 for x in _ACTIVE["visits"].values()):
            raise RuntimeError(f"Candidate graph did not physically submit every expected owner: {_ACTIVE}")
        _CAPTURE_FACTS.append({"descriptor":{"rows":desc.num_tokens,"requests":desc.num_reqs,
                                            "query_len":desc.uniform_token_count},
                               "routes":list(_ACTIVE["routes"])})
    finally:
        _ACTIVE=None


def select(impl,attn,cache,positions,source_cache,query,weights,qscale,shared,rows,wait,stage):
    if _ACTIVE is None:
        return None
    owner=id(attn.indexer)
    fact=_BINDING["owners"].get(owner)
    if fact is None:
        return None
    layer,mode,ratio=fact
    bound=_BINDING["bound"]//ratio
    # Use the capture descriptor's stable operand/layout only. Do not use
    # its capture-time sequence lengths as a future replay upper bound.
    frame,reason=eager._layout(impl,attn,cache,positions,source_cache,query,weights,qscale,shared,rows,
                               static_upper=bound)
    if frame is None or frame["mode"]!=mode:
        raise ValueError(f"Graph candidate ABI mismatched for {fact}: {reason}")
    if frame["table"].shape[1]*frame["page"]<bound:
        raise ValueError("Capture uses a page-table capacity smaller than the guarded runtime bound")
    wait(stage,id(cache.qli_metadata))
    w=weights.to(torch.float16)
    blocks=None
    if mode in (1,2):
        raw,_=eager._native(frame,query,w,qscale,cache,3)
        path="full_scan_source" if mode==1 else "full_scan_consumer"
        if mode==1:
            # This is a physical device writer into the same stable source
            # candidate storage. Returning None prevents a redundant self-copy.
            write_blocks(frame["offsets"],frame["lengths"],positions,
                         frame["blocks"],frame["slots"],frame["width"])
        else:
            blocks=frame["blocks"]
    else:
        seq,valid=kernels.geometry(frame["offsets"],frame["lengths"],frame["residual"],positions,ratio)
        sort=_BINDING["sort"]
        if sort is None:
            raise RuntimeError("Mode3 candidate did not bind a sorter")
        raw=exact_short.scores_topk(sort,query,frame["key"],w,qscale,frame["scale"],frame["table"],
                seq,valid,bound,frame["topk"],frame["page"],cache.qli_metadata,frame["offsets"])
        path="paged_integer_mode3"
    output=eager._stable(frame,raw,frame["indices"],frame["counts"])
    _ACTIVE["visits"][owner]+=1
    _ACTIVE["routes"].append({"layer":layer,"mode":mode,"ratio":ratio,"path":path,
                             "rows":rows,"static_covered_keys":bound,
                             **({"selector":'aiv_native_priority_sort_a3',"selector_binary_sha256":'0177faf1520d150eae6eaf33c398a5d9d7189c8397a437cbb52254278c028f23'} if mode==3 else {})})
    return output,blocks


def facts():
    return list(_CAPTURE_FACTS)
