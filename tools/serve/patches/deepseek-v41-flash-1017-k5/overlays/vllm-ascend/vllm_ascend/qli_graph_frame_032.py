import torch
from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices

def role_mode(role):
    return 1 if role.is_candidate_source else 2 if role.uses_candidate_filter else 3

def _layout(impl,attn,cache,positions,source_cache,query,weights,qscale,shared,rows,*,static_upper=None):
    role=impl.role
    indexer=attn.indexer
    ratio=role.compress_ratio
    if (not role.is_index_source or ratio not in (1,2)
            or indexer.compress_ratio!=ratio
            or indexer.packed_cache_ops is not None
            or getattr(attn,"uses_a5_packed_cache",False)
            or len(source_cache)!=2 or rows<=0
            or cache.cache_kind!="index_k" or cache.qli_metadata is None):
        return None,"not native 910C paged-INT8 indexer"
    key,scale=source_cache
    mode=role_mode(role)
    topk=indexer.index_topk
    slots=impl.topology.candidate_topk_blocks
    width=impl.topology.candidate_block_size
    page=128//ratio
    offsets,lengths,table=cache.query_start_loc,cache.cache_seq_lens,cache.block_table
    residual=cache.cmp_residual
    blocks=shared.candidates[:rows]
    indices=shared.topk_indices[:rows]
    counts=shared.topk_lengths[:rows] if shared.topk_lengths is not None else None
    # These are the actual 910C v3 scoring and page layout, not tested row,
    # layer, rank or deployment configuration names.
    if (topk!=512 or cache.storage_block_size!=page
            or query is None or query.dtype!=torch.int8 or tuple(query.shape)!=(rows,32,128)
            or not query.is_contiguous()
            or weights is None or weights.numel()!=rows*32 or not weights.is_contiguous()
            or qscale is None or qscale.numel()!=rows*32 or not qscale.is_contiguous()
            or qscale.dtype not in (torch.float16,torch.float32)
            or key.dtype!=torch.int8 or key.ndim!=4 or tuple(key.shape[1:])!=(page,1,128)
            or key.stride(1)!=128 or key.stride(3)!=1
            or scale.dtype!=torch.float16 or scale.ndim<2 or scale.shape[0]!=key.shape[0]
            or scale.shape[1]!=page or scale.stride(1)!=1
            or offsets.dtype!=torch.int32 or offsets.numel()!=lengths.numel()+1
            or lengths.dtype!=torch.int32 or lengths.ndim!=1
            or table.dtype!=torch.int32 or table.ndim!=2 or table.shape[0]!=lengths.numel()
            or positions.dtype!=torch.int64 or positions.numel()!=rows
            or counts is None or counts.numel()!=rows or counts.dtype!=torch.int32
            or indices.dtype!=torch.int32 or tuple(indices.shape)!=(rows,topk)
            or (residual is None)!=(ratio==1)
            or (residual is not None and (residual.dtype!=torch.int32 or residual.numel()!=lengths.numel()))
            or not all(x.is_contiguous() for x in (offsets,lengths,table,positions,indices,counts))
            or (residual is not None and not residual.is_contiguous())):
        return None,"physical page/operand ABI differs"
    if mode in (1,2) and (ratio!=1 or slots<=0 or width<=0
                           or blocks.dtype!=torch.int32
                           or tuple(blocks.shape)!=(rows,1,slots) or not blocks.is_contiguous()):
        return None,"source/consumer candidate-block ABI differs"
    maximum=int(cache.max_cache_seq_len) if static_upper is None else int(static_upper)
    if maximum<=0:
        return None,"empty visible cache"
    binding=(id(cache),id(cache.qli_metadata),
             tuple(t.data_ptr() for t in (positions,offsets,lengths,table,key,scale,blocks,indices,counts)),
             None if residual is None else residual.data_ptr())
    return dict(layer=role.layer_idx,mode=mode,ratio=ratio,rows=rows,topk=topk,
                slots=slots,width=width,page=page,offsets=offsets,lengths=lengths,
                table=table,residual=residual,blocks=blocks,indices=indices,counts=counts,
                key=key,scale=scale.squeeze(-1),positions=positions,
                maximum=maximum,group=id(shared),binding=binding,
                expected=tuple(item.layer_idx for item in impl.topology.layers
                               if item.is_index_source and (item.is_candidate_source or item.uses_candidate_filter))),None

def _native(frame,q,w,qs,metadata,mode):
    common=dict(cu_seqlens_q=frame["offsets"],seqused_k=frame["lengths"],
                cmp_residual_k=frame["residual"],max_seqlen_q=metadata.max_query_len,
                layout_q="TND",layout_k="PA_BBND",mask_mode=3,cmp_ratio=frame["ratio"])
    out,_,blocks=torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        q,frame["key"],w,qs,frame["scale"],frame["topk"],2,
        block_table=frame["table"],metadata=metadata.qli_metadata,
        candidate_topk_index=frame["blocks"] if mode==2 else None,
        candidate_mode=mode,candidate_topk_blocks=frame["slots"],
        candidate_block_size=frame["width"],**common)
    return out.squeeze(1),blocks

def _stable(frame,raw,indices,counts):
    return prepare_indexer_indices(raw,frame["positions"],frame["ratio"],
                                   indices_output=indices,lengths_output=counts)
