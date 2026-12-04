"""Pure host scheduler guard for a bounded QLI FULL sibling.

No NPU reads, captured metadata values or previous decode witnesses.
"""
def descriptor_ok(desc):
    q=desc.uniform_token_count
    return (desc.cg_mode.name=="FULL" and isinstance(q,int) and q>0
            and type(desc.num_reqs) is int and desc.num_reqs>0 and desc.num_tokens==desc.num_reqs*q
            and desc.max_query_len in (None,q) and desc.num_ubatches==1
            and desc.num_active_loras==0)


def schedule_upper(desc,batch,scheduler,computed,bound):
    if (not descriptor_ok(desc) or batch is None or batch.has_prefill
            or not batch.decode_graph_eligible or bound<=0):
        return None
    ids=list(batch.req_ids)
    widths=list(batch.num_scheduled_tokens)
    indexes=list(batch.idx_mapping_np)
    if (not ids or len(ids)!=len(widths) or len(ids)!=len(indexes)
            or len(set(ids))!=len(ids) or len(set(indexes))!=len(indexes)
            or len(ids)>desc.num_reqs
            or any(int(x)!=desc.uniform_token_count for x in widths)
            or int(batch.num_tokens)!=sum(int(x) for x in widths)
            or batch.num_tokens>desc.num_tokens
            or scheduler.total_num_scheduled_tokens!=batch.num_tokens
            or set(scheduler.num_scheduled_tokens)!=set(ids)
            or any(int(scheduler.num_scheduled_tokens[i])!=int(q) for i,q in zip(ids,widths))):
        return None
    if any(not 0<=int(idx)<len(computed) or idx!=int(idx) for idx in indexes):
        return None
    before=[int(computed[int(idx)]) for idx in indexes]
    if any(x<0 for x in before):
        return None
    upper=max(x+int(q) for x,q in zip(before,widths))
    return upper if 0<upper<=bound else None
