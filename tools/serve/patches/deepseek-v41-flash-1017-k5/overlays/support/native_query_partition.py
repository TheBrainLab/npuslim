"""Opt-in native-v3 mode-3 query partition; no candidate/decode change.

Only the observed single-request 8188-row, compression-2 prefill is eligible.
The original KV origin/page strides stay intact. Each local causal end is
recomputed, and the existing TP group's INT32 gather restores query order.
"""
import os
import torch

_group = None
_modules = []
_candidate_audit_source = None


def prepare(model):
    global _group, _modules, _candidate_audit_source
    from vllm.distributed import get_tp_group
    _group = get_tp_group()
    assert _group.world_size == 8
    # Prewarm the actual shape before native indexer metadata can be in flight.
    x = torch.full((1024, 1, 512), _group.rank_in_group,
                   dtype=torch.int32, device='npu')
    y = _group.all_gather(x, dim=0)
    torch.npu.synchronize()
    assert y.shape == (8192, 1, 512)
    assert y[::1024, 0, 0].cpu().tolist() == list(range(8))
    if os.environ.get('R7_NATIVE_CANDIDATE_PARTITION','0')=='1':
        wide=torch.full((1024,1,2560),_group.rank_in_group,dtype=torch.int32,device='npu')
        received=_group.all_gather(wide,dim=0)
        torch.npu.synchronize()
        assert received.shape==(8192,1,2560)
        assert received[::1024,0,0].cpu().tolist()==list(range(8))
    _candidate_audit_source = None
    _modules = []
    for name, module in model.named_modules():
        if module.__class__.__name__ == 'DeepseekV41Indexer':
            module._r7_native_partition_name = name
            module._r7_native_partition_calls = 0
            module._r7_native_replication_audit = None
            module._r7_native_candidate_calls = 0
            module._r7_native_candidate_audit = None
            _modules.append(module)
    assert len(_modules) == 8
    return dict(rank=_group.rank_in_group, modules=8,
                prewarm_before_metadata=True, native_api='v3', mode=3)


def state():
    return dict(rank=None if _group is None else _group.rank_in_group,
                modules=[dict(name=m._r7_native_partition_name,
                              calls=m._r7_native_partition_calls+m._r7_native_candidate_calls,
                              mode3_calls=m._r7_native_partition_calls,
                              candidate_calls=m._r7_native_candidate_calls,
                              replication_audit=(m._r7_native_replication_audit or m._r7_native_candidate_audit)) for m in _modules])


def geometry(rows, rank, length, ratio):
    assert 8186 <= rows <= 8192 and 0 <= rank < 8 and ratio == 2 and length >= rows
    width = (rows + 7) // 8
    start, end = rank * width, min((rank + 1) * width, rows)
    local_end = length - rows + end
    return dict(start=start, end=end, width=width, count=end-start,
                used_k=local_end // ratio, residual=local_end % ratio)


def select(owner, query, key, weights, query_scale, key_scale, source_metadata,
           candidate_topk_blocks, candidate_block_size):
    rows = query.shape[0]
    if (not 8186 <= rows <= 8192 or owner.compress_ratio != 2
            or source_metadata.query_start_loc.numel() != 2
            or source_metadata.max_query_len != rows):
        return None
    assert _group is not None and _group.world_size == 8
    assert owner.n_heads == 32 and owner.width == 128 and owner.index_topk == 512
    # Called after native wait_for_device_metadata. A synchronous readback is
    # intentional in this first bridge; metadata/gather overhead is measured.
    used = source_metadata.cache_seq_lens.cpu().tolist()
    residual = source_metadata.cmp_residual.cpu().tolist()
    assert len(used) == len(residual) == 1 and residual[0] in (0, 1)
    length = used[0] * 2 + residual[0]
    if length < 32768:
        return None
    audit = (os.environ.get('R7_NATIVE_PARTITION_AUDIT', '0') == '1'
             and length >= 1030000 and getattr(owner, '_r7_native_replication_audit', None) is None)
    original = None
    if audit:
        full_common = dict(cu_seqlens_q=source_metadata.query_start_loc,
            seqused_k=source_metadata.cache_seq_lens, cmp_residual_k=source_metadata.cmp_residual,
            max_seqlen_q=source_metadata.max_query_len, layout_q='TND', layout_k='PA_BBND',
            mask_mode=3, cmp_ratio=2)
        original = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            query, key, weights, query_scale, key_scale, 512, 2,
            block_table=source_metadata.block_table, metadata=source_metadata.qli_metadata,
            candidate_topk_index=None, candidate_mode=3,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size, **full_common)[0]
    part = geometry(rows, _group.rank_in_group, length, 2)
    common = dict(
        cu_seqlens_q=torch.tensor([0, part['count']], dtype=torch.int32, device=query.device),
        seqused_k=torch.tensor([part['used_k']], dtype=torch.int32, device=query.device),
        cmp_residual_k=torch.tensor([part['residual']], dtype=torch.int32, device=query.device),
        max_seqlen_q=part['count'], layout_q='TND', layout_k='PA_BBND',
        mask_mode=3, cmp_ratio=2)
    plan = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        32, 1, 128, 512, 2, batch_size=1, max_seqlen_k=length // 2, **common)
    a, b = part['start'], part['end']
    selected, _, _ = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        query[a:b], key, weights[a:b], query_scale[a:b], key_scale, 512, 2,
        block_table=source_metadata.block_table, metadata=plan,
        candidate_topk_index=None, candidate_mode=3,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size, **common)
    send = torch.full((part['width'], 1, 512), -1,
                      dtype=torch.int32, device=query.device)
    send[:part['count']].copy_(selected)
    result = _group.all_gather(send, dim=0)[:rows]
    owner._r7_native_partition_calls += 1
    if audit:
        from indexer_replication_audit import observe
        owner._r7_native_replication_audit = observe(query, key, weights, query_scale,
            key_scale, source_metadata, length, original, result)
    return result


def select_candidates(owner, query, key, weights, query_scale, key_scale,
                      source_metadata, mode, candidates, candidate_topk_blocks=2048,
                      candidate_block_size=8):
    """Opt-in extension; retained mode3 model uses its original source snapshot.

    Mode1 reconstructs both token indices and candidate block IDs; mode2
    slices the existing per-query candidate list. No candidate budget change.
    The caller must prewarm both real gather shapes before metadata creation.
    """
    global _candidate_audit_source
    rows = query.shape[0]
    if (not 8186 <= rows <= 8192 or mode not in (1, 2) or owner.compress_ratio != 1
            or source_metadata.query_start_loc.numel() != 2
            or source_metadata.max_query_len != rows):
        return None
    assert _group is not None and _group.world_size == 8
    assert (owner.n_heads, owner.width, owner.index_topk) == (32, 128, 512)
    assert candidate_topk_blocks == 2048 and candidate_block_size == 8
    assert source_metadata.cmp_residual is None
    used = source_metadata.cache_seq_lens.cpu().tolist()
    assert len(used) == 1
    length = used[0]
    if length < 32768:
        return None
    audit=(os.environ.get('R7_NATIVE_PARTITION_AUDIT','0')=='1' and length>=1030000
        and getattr(owner,'_r7_native_candidate_audit',None) is None)
    original=None;original_candidates=None
    if audit:
        full_common=dict(cu_seqlens_q=source_metadata.query_start_loc,
            seqused_k=source_metadata.cache_seq_lens,cmp_residual_k=None,
            max_seqlen_q=source_metadata.max_query_len,layout_q='TND',layout_k='PA_BBND',mask_mode=3,cmp_ratio=1)
        reference_input=None
        if mode==2:
            assert _candidate_audit_source is not None and _candidate_audit_source[0]==length, 'Missing same-step original source candidates'
            reference_input=_candidate_audit_source[1]
        original,_,original_candidates=torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            query,key,weights,query_scale,key_scale,512,2,
            block_table=source_metadata.block_table,metadata=source_metadata.qli_metadata,
            candidate_topk_index=reference_input,candidate_mode=mode,
            candidate_topk_blocks=2048,candidate_block_size=8,**full_common)
        if mode==1:
            _candidate_audit_source=(length,original_candidates)
    width = (rows+7)//8
    a, b = _group.rank_in_group*width, min((_group.rank_in_group+1)*width, rows)
    count = b-a; local_end = length-rows+b
    common = dict(cu_seqlens_q=torch.tensor([0, count], dtype=torch.int32, device=query.device),
        seqused_k=torch.tensor([local_end], dtype=torch.int32, device=query.device),
        cmp_residual_k=None, max_seqlen_q=count,
        layout_q='TND', layout_k='PA_BBND', mask_mode=3, cmp_ratio=1)
    plan = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        32, 1, 128, 512, 2, batch_size=1, max_seqlen_k=length, **common)
    if mode == 2:
        assert candidates.shape == (rows, 1, 2048) and candidates.dtype == torch.int32
    selected, _, candidate_out = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        query[a:b], key, weights[a:b], query_scale[a:b], key_scale, 512, 2,
        block_table=source_metadata.block_table, metadata=plan,
        candidate_topk_index=candidates[a:b] if mode == 2 else None,
        candidate_mode=mode, candidate_topk_blocks=2048, candidate_block_size=8, **common)
    if mode == 1:
        assert candidate_out.shape == (count, 1, 2048) and candidate_out.dtype == torch.int32
        payload = torch.cat((selected, candidate_out), dim=-1)
    else:
        payload = selected
    send = torch.full((width, 1, payload.shape[-1]), -1,
                      dtype=torch.int32, device=query.device)
    send[:count].copy_(payload)
    result = _group.all_gather(send, dim=0)[:rows]
    # Restore each native output's dense row layout after packed communication.
    selected=result[..., :512].contiguous()
    candidate_out=result[..., 512:].contiguous() if mode==1 else None
    owner._r7_native_candidate_calls=getattr(owner,'_r7_native_candidate_calls',0)+1
    if audit:
        from indexer_replication_audit import observe
        owner._r7_native_candidate_audit=observe(query,key,weights,query_scale,key_scale,
            source_metadata,length,original,selected,compression=1,mode=mode,
            input_candidates=candidates if mode==2 else None,
            reference_candidates=reference_input,
            original_candidate_output=original_candidates if mode==1 else None,
            gathered_candidate_output=candidate_out)
    return selected,candidate_out
