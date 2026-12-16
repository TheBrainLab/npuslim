"""Device row metadata plus the already tested paged-integer MQA score."""
import torch
import triton
import triton.language as tl

from vllm_ascend.qli_long_upstream_032 import integer_paged_logits, integer_paged_logits_generic


@triton.jit
def _row_geometry(Qstart,Used,Residual,Positions,Sequence,Visible,
                  ROWS:tl.constexpr, REQUESTS:tl.constexpr, RATIO:tl.constexpr,
                  STEPS:tl.constexpr,TILE:tl.constexpr):
    r=tl.program_id(0)*TILE+tl.arange(0,TILE)
    live=r<ROWS
    lo=tl.full((TILE,),0,tl.int32)
    hi=tl.full((TILE,),REQUESTS,tl.int32)
    for _ in tl.static_range(STEPS):
        mid=(lo+hi)//2
        edge=tl.load(Qstart+mid+1, live & (mid<REQUESTS), 0)
        right=(mid<REQUESTS)&(r>=edge)
        lo=tl.where(right,mid+1,lo)
        hi=tl.where(right,hi,mid)
    active=live&(lo<REQUESTS)
    end=tl.load(Qstart+lo+1,active,0)
    used=tl.load(Used+lo,active,0)
    original=used*RATIO
    if RATIO==2:
        original+=tl.load(Residual+lo,active,0)
    pos=tl.load(Positions+r,live,-1).to(tl.int32)
    n=tl.maximum(0,tl.minimum(used,tl.minimum((original-(end-r-1))//RATIO,(pos+1)//RATIO)))
    tl.store(Sequence+r,tl.where(active,lo,0),live)
    tl.store(Visible+r,tl.where(active,n,0),live)


def geometry(offsets,lengths,residual,positions,ratio):
    rows=positions.numel()
    requests=lengths.numel()
    seq=torch.empty((rows,),dtype=torch.int32,device=positions.device)
    valid=torch.empty_like(seq)
    _row_geometry[(triton.cdiv(rows,16),)](
        offsets,lengths, residual if residual is not None else lengths,positions,
        seq,valid,rows,requests,ratio,requests.bit_length()+1,16,num_stages=1)
    return seq,valid


def canonical_blocks(valid, slots, width):
    block=torch.arange(slots,dtype=torch.int32,device=valid.device)
    return torch.where(block[None,:]*width<valid[:,None],block[None,:],-1).reshape(-1,1,slots)


def scores_topk(query,key,weights,qscale,kscale,table,seq,valid,max_keys,topk,page_size):
    """Physically read paged K and score the CURRENT consumer's Q.

    Cap only the temporary score-buffer size by processing chunks; this does
    not restrict the accepted row count or the logical input length.
    """
    rows=query.shape[0]
    size=max(topk,max_keys)
    chunk=max(1,min(128,4*1024*1024//size))
    # BN64 page-local fast path is component-qualified on true page64/128.
    # Other physical pages use the previous generic paged candidate, never
    # substitute native computation or redefine the upstream score semantics.
    tiled=page_size>0 and page_size%64==0
    if page_size<=0:raise ValueError("Invalid QLI storage page geometry")
    scorer=integer_paged_logits if tiled else integer_paged_logits_generic
    block=64 if tiled else 32
    pieces=[]
    for start in range(0,rows,chunk):
        end=min(rows,start+chunk)
        score=torch.empty((end-start,size),dtype=torch.float32,device=query.device)
        scorer[(end-start,triton.cdiv(size,block))](
            query[start:end], key, weights[start:end], qscale[start:end],
            kscale,table,seq[start:end],valid[start:end],score,size,
            page_size,key.stride(0),kscale.stride(0),table.shape[1],block,num_stages=1)
        values,indices=score.topk(topk,dim=1)
        selected=torch.where((indices<valid[start:end,None]) & torch.isfinite(values),indices,-1)
        pieces.append(selected.to(torch.int32))
    return torch.cat(pieces,dim=0) if len(pieces)>1 else pieces[0]
