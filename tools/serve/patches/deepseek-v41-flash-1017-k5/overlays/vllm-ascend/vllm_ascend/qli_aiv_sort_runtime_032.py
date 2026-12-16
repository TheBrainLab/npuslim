"""Use exactly the prior mode3 scorer, followed by standalone A3 AIV sort."""
import torch
import triton
from vllm_ascend.qli_long_upstream_032 import integer_paged_logits,integer_paged_logits_generic

def scores_topk(sort,query,key,weights,qscale,kscale,table,seq,valid,max_keys,topk,page_size,metadata,offsets,
                *,observe_scores=False):
    rows=query.shape[0];size=max(topk,max_keys)
    chunk=max(1,min(128,4*1024*1024//size))
    if page_size<=0:raise ValueError('Invalid native page shape')
    scorer=integer_paged_logits if page_size%64==0 else integer_paged_logits_generic
    block=64 if page_size%64==0 else 32
    pieces=[];observed=[]
    for start in range(0,rows,chunk):
        end=min(rows,start+chunk)
        score=torch.empty((end-start,size),dtype=torch.float32,device=query.device)
        scorer[(end-start,triton.cdiv(size,block))](query[start:end],key,weights[start:end],qscale[start:end],
            kscale,table,seq[start:end],valid[start:end],score,size,page_size,key.stride(0),kscale.stride(0),
            table.shape[1],block,num_stages=1)
        # Actual metadata/offsets/seq/visibility remain full frame. The device
        # sorter uses absolute rowStart only for metadata, not score addresses.
        pieces.append(sort(score,metadata,offsets,seq,valid,topk,row_start=start))
        if observe_scores:observed.append(score)
    raw=torch.cat(pieces,0) if len(pieces)>1 else pieces[0]
    if observe_scores:return raw,torch.cat(observed,0) if len(observed)>1 else observed[0]
    return raw
