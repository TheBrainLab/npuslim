"""Common EP source-window schedule for native AlltoAll/MC2 prepared inputs.

The installed 910C Mega kernel computes its physical peer-slot stride and
number of cross-rank chunk barriers from the launch's bs. A native AlltoAll
split may have unequal actual rows, so each EP participant MUST use the same
launch shape and schedule. This is a transport adapter, not a decode whitelist.
"""
PHYSICAL_ROWS=768


def common_source_rows(transport, *, num_source_tokens, local_rows, tp_size, dp_size,
                       max_tokens_across_dp, padded_num_tokens):
    """Derive the rank-global physical rows from existing scheduler state."""
    if (transport not in ("MC2CommImpl","AlltoAllCommImpl")
            or type(tp_size) is not int or tp_size<=0
            or type(dp_size) is not int or dp_size<=0 or tp_size*dp_size!=8
            or type(num_source_tokens) is not int or num_source_tokens<0
            or type(local_rows) is not int or local_rows<0):
        raise ValueError("Unsupported native source topology/scheduler metadata")
    if transport=="MC2CommImpl":
        # MC2 has already uniformly padded the actual source shard. Preserve
        # that exact size and the original native mask, including at capture.
        if (type(padded_num_tokens) is not int or padded_num_tokens<0
                or padded_num_tokens%tp_size or local_rows!=padded_num_tokens//tp_size):
            raise ValueError("Native MC2 prepared shard violates scheduler pad geometry")
        return local_rows
    # AllToAll's native tensor_split can differ by one row within TP and by
    # a full source window across different DP replicas. The existing DP
    # scheduler supplies a globally consistent maximum, so no new collective
    # or runtime token/role whitelist is needed.
    if dp_size==1:
        global_rows=max(num_source_tokens,max_tokens_across_dp or 0)
    else:
        if type(max_tokens_across_dp) is not int or max_tokens_across_dp<num_source_tokens:
            raise ValueError("Missing agreed EP-wide source count before physical candidate selection")
        global_rows=max_tokens_across_dp
    # Native AlltoAll prepare pads sub-TP input to one row per rank; otherwise
    # native tensor_split may be unequal. Use its existing prepared output
    # length for each rank and crop back after every physical launch.
    common=max(1,(global_rows+tp_size-1)//tp_size)
    if local_rows>common:
        raise ValueError("Native AlltoAll prepared source exceeds agreed EP window")
    return common


def chunk_schedule(local_rows, common_rows):
    if (type(local_rows) is not int or type(common_rows) is not int
            or not 0<=local_rows<=common_rows):
        raise ValueError("Invalid agreed collective source-row geometry")
    for start in range(0,common_rows,PHYSICAL_ROWS):
        physical=min(PHYSICAL_ROWS,common_rows-start)
        actual=min(physical,max(0,local_rows-start))
        yield start,physical,actual


def source_rows(x, ids, gains, active, launch, *, rank, common_rows, explicit_mask):
    """Execute all common EP windows; mask synthetic rows and restore native length."""
    import torch

    if (x.ndim!=2 or x.shape[1]!=5120 or x.dtype!=torch.bfloat16
            or ids.shape!=(x.shape[0],6) or ids.dtype!=torch.int32
            or gains.shape!=ids.shape or gains.dtype!=torch.float32
            or (active is not None and (active.numel()!=x.shape[0] or active.dtype not in (torch.bool,torch.int8)))
            or type(explicit_mask) is not bool or type(rank) is not int or not 0<=rank<8):
        raise ValueError("Unexpected native transport operands")
    if not explicit_mask and common_rows!=x.shape[0]:
        raise ValueError("A synthetic source window must have explicit masks on ALL EP ranks")
    results=[]
    for start,physical,count in chunk_schedule(x.shape[0],common_rows):
        # A rank with no real tokens in this common window must still fully
        # participate in the private SDK barriers. The valid expert ID zero
        # and zero scale placeholders are never read as routes (mask=false).
        end=min(start,x.shape[0])
        hidden=x.narrow(0,end,count).contiguous()
        experts=ids.narrow(0,end,count).contiguous()
        weights=gains.narrow(0,end,count).contiguous()
        if active is None:
            mask=torch.ones((count,),dtype=torch.int8,device=x.device) if explicit_mask else None
        else:
            mask=active.reshape(-1).narrow(0,end,count).to(torch.int8).contiguous()
        pad=physical-count
        if pad:
            if mask is None:
                raise ValueError("Padding without globally compatible active-mask ABI")
            hidden=torch.cat((hidden,hidden.new_zeros((pad,x.shape[1]))),dim=0)
            experts=torch.cat((experts,experts.new_zeros((pad,ids.shape[1]))),dim=0)
            weights=torch.cat((weights,weights.new_zeros((pad,gains.shape[1]))),dim=0)
            mask=torch.cat((mask,mask.new_zeros((pad,))),dim=0)
        values=launch(hidden,experts,weights,mask)
        if values.shape!=(physical,x.shape[1]) or values.dtype!=x.dtype:
            raise ValueError("Unexpected collective combined source result")
        if count:
            results.append(values.narrow(0,0,count))
    if not results:
        return x.new_empty(x.shape)
    result=results[0] if len(results)==1 else torch.cat(results,dim=0)
    if result.shape!=x.shape:
        raise ValueError("Source adapter must return original native local row geometry")
    return result


def prime_original_native_groups(ep,tp,mc2,device):
    """One untimed startup use of the original native group, not the private SDK.

    Original AlltoAll/variable TP finalize may otherwise first initialize its
    HcclAllGatherV peer communicator after graph capture/private SDK startup.
    Prime group names and exercise the same native uneven all_gather once
    before the private group is created. Do not touch the kernel path or model
    tensors. No synchronization or collective is added to hot routed calls.
    """
    import torch
    import torch.distributed as dist
    initialized=set()
    for group in (ep,tp,mc2):
        pg=group.device_group
        if id(pg) in initialized:
            continue
        # Exact original dispatcher API, including the real group-local rank.
        group_rank=dist.get_rank(group=pg)
        if group_rank!=group.rank_in_group:
            raise RuntimeError("Native original process-group rank mismatch")
        backend=pg._get_backend(torch.device("npu"))
        if not backend.get_hccl_comm_name(group_rank,init_comm=True):
            raise RuntimeError("Original native HCCL communicator did not initialize")
        initialized.add(id(pg))
    counts=[2]*(tp.world_size-1)+[1]
    if tp.world_size>1:
        rank=tp.rank_in_group
        local=torch.full((counts[rank],5120),float(rank),dtype=torch.bfloat16,device=device)
        parts=[torch.empty((n,5120),dtype=torch.bfloat16,device=device) for n in counts]
        # Exact same torch.distributed list all_gather family used by the
        # incumbent PrepareAndFinalizeWithAll2All.finalize.
        dist.all_gather(parts,local,tp.device_group)
        torch.npu.synchronize()
        if any(not bool((part==i).all().item()) for i,part in enumerate(parts)):
            raise RuntimeError("Original TP uneven HcclAllGatherV startup check returned wrong values")
    return {"native_ep_group_initialized":True,"native_tp_group_initialized":True,
            "native_mc2_group_initialized":True,"native_mc2_group_size":mc2.world_size,
            "unique_original_device_groups":len(initialized),
            "native_tp_uneven_all_gather_verified":True,"tp_world_size":tp.world_size,
            "startup_fixture_rows":counts,
            "scope":"original group only, tiny synthetic startup collective before private Mega group; no model execution"}
