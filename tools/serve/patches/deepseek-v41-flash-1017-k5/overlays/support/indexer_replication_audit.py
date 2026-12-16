"""Bounded full-prefix observation, never part of scored request timing.

Hash logical KV after resolving the real page table, not unused physical pages.
Compare original full-query versus gathered native-v3 selected sets on each rank.
"""
import hashlib
import torch


def digest(tensor):
    value = tensor.detach().contiguous().cpu()
    raw = value.view(torch.uint8).numpy().tobytes()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(raw).hexdigest())


def observe(query, key, weights, query_scale, key_scale, metadata, length,
            original, gathered, *, compression=2, mode=3, input_candidates=None,
            reference_candidates=None, original_candidate_output=None,
            gathered_candidate_output=None):
    rows, ratio = query.shape[0], compression
    assert ratio in (1,2)
    used = length//ratio
    block = key.shape[1]
    count = (used+block-1)//block
    table = metadata.block_table[0, :count].detach().to(torch.int64)
    assert int(table.min().item()) >= 0 and int(table.max().item()) < key.shape[0]
    logical_key = key.index_select(0, table).flatten(0, 1)[:used]
    logical_scale = key_scale.index_select(0, table).flatten(0, 1)[:used]
    hashes = {name:digest(value) for name,value in (
        ('query',query),('weights',weights),('query_scale',query_scale),
        ('logical_key',logical_key),('logical_key_scale',logical_scale))}
    if input_candidates is not None:
        hashes['input_candidate_sets']=digest(torch.sort(input_candidates,dim=-1).values)
        assert reference_candidates is not None
        hashes['reference_candidate_sets']=digest(torch.sort(reference_candidates,dim=-1).values)
    a = original.detach().cpu(); b = gathered.detach().cpu()
    assert a.shape == b.shape == (rows,1,512)
    a = torch.sort(a, dim=-1).values; b = torch.sort(b, dim=-1).values
    valid = ((length-rows+torch.arange(rows)+1)//ratio)[:,None,None]
    def valid_set(x):
        return bool((x >= 0).all() and (x < valid).all()
                    and (x[...,1:] > x[...,:-1]).all())
    different = (a != b).any(dim=-1).flatten().nonzero().flatten()
    result=dict(rows=rows, length=length, compression=ratio,mode=mode,hashes=hashes,
                source_key_shape=list(key.shape), source_key_stride=list(key.stride()),
                source_scale_stride=list(key_scale.stride()),
                physical_block_table=digest(metadata.block_table[:, :count]),
                original_selected_sets=digest(a), gathered_selected_sets=digest(b),
                differing_rows=different.numel(), first_differing_rows=different[:16].tolist(),
                original_valid_unique_causal=valid_set(a), gathered_valid_unique_causal=valid_set(b),
                selected_sets_identical=not bool(different.numel()),
                performance_sample=False)
    if mode==1:
        assert original_candidate_output is not None and gathered_candidate_output is not None
        original_c=torch.sort(original_candidate_output,dim=-1).values
        gathered_c=torch.sort(gathered_candidate_output,dim=-1).values
        result.update(candidate_sets_identical=bool(torch.equal(original_c,gathered_c)),
            candidate_order_identical=bool(torch.equal(original_candidate_output,gathered_candidate_output)),
            original_candidate_sets=digest(original_c),gathered_candidate_sets=digest(gathered_c))
    if mode==2:
        result['same_step_original_candidates_used']=True
        result['reference_and_new_candidate_sets_identical']=(hashes['input_candidate_sets']==hashes['reference_candidate_sets'])
    return result


def cpu_check():
    from types import SimpleNamespace as NS
    torch.manual_seed(1103)
    pages, block, rows, length = 10,64,4,1152
    q = torch.randint(-64,65,(rows,32,128),dtype=torch.int8)
    k = torch.randint(-64,65,(pages,block,1,128),dtype=torch.int8)
    w = torch.randn(rows,32).half(); qs = torch.rand(rows,32).half()
    ks = torch.rand(pages,block,1).half()
    table = torch.arange(pages,dtype=torch.int32)[None]
    meta = NS(block_table=table)
    selected = torch.arange(512,dtype=torch.int32)[None,None].expand(rows,1,-1).clone()
    initial = [v.clone() for v in (q,k,w,qs,ks,table)]
    a = observe(q,k,w,qs,ks,meta,length,selected,selected)
    perm = torch.randperm(pages)
    inverse = torch.argsort(perm).to(torch.int32)[None]
    b = observe(q,k[perm],w,qs,ks[perm],NS(block_table=inverse),length,selected,selected)
    assert a['hashes'] == b['hashes']
    assert a['physical_block_table'] != b['physical_block_table']
    assert a['selected_sets_identical'] and a['original_valid_unique_causal'] and a['gathered_valid_unique_causal']
    changed = q.clone(); changed[0,0,0] += 1
    c = observe(changed,k,w,qs,ks,meta,length,selected,selected)
    assert a['hashes']['query'] != c['hashes']['query']
    wrong = selected.clone(); wrong[0,0,-1] = 512
    d = observe(q,k,w,qs,ks,meta,length,selected,wrong)
    assert not d['selected_sets_identical'] and d['gathered_valid_unique_causal']
    wrong[0,0,-1] = -1
    d = observe(q,k,w,qs,ks,meta,length,selected,wrong)
    assert not d['gathered_valid_unique_causal']
    assert all(torch.equal(a,b) for a,b in zip(initial,(q,k,w,qs,ks,table)))
    c=torch.arange(64,dtype=torch.int32)[None,None].expand(rows,1,-1)
    source=observe(q,k,w,qs,ks,meta,576,selected,selected,compression=1,mode=1,
        original_candidate_output=c,gathered_candidate_output=c.flip(-1))
    assert source['candidate_sets_identical'] and not source['candidate_order_identical']
    consumer=observe(q,k,w,qs,ks,meta,576,selected,selected,compression=1,mode=2,
        input_candidates=c.flip(-1),reference_candidates=c)
    assert consumer['same_step_original_candidates_used'] and consumer['reference_and_new_candidate_sets_identical']
    return dict(completed=True, CPU_only=True, canonical_KV_physical_remap_invariant=True,
                changed_query_detected=True, valid_but_different_sets_rejected=True,
                invalid_indices_rejected=True, inputs_unchanged=True,
                ratio1_candidate_order_permutation_supported=True,NPU_calls=0)
