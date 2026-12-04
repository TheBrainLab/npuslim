"""Small-row FP32 vector HC component, without a model binding.

Formula follows pinned CANN HcPre ProcessPre/ProcessPost/SoftmaxFP32Perf.
Keep all 20 Sinkhorn rounds and both epsilons. Reduction order differs; device
comparison must precede timing or any decision to use this in a model.
"""
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Mix, Square, K: tl.constexpr, BK: tl.constexpr):
    row, channel = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, BK)
    accum = tl.full((BK,), 0., tl.float32)
    squares = tl.full((BK,), 0., tl.float32)
    for block in range(tl.cdiv(K, BK)):
        offset = block * BK + k
        x = tl.load(X + row * K + offset, offset < K, 0).to(tl.float32)
        w = tl.load(W + channel * K + offset, offset < K, 0)
        accum = accum + x * w
        if channel == 0:
            squares = squares + x * x
    tl.store(Mix + row * 24 + channel, tl.sum(accum, 0))
    if channel == 0:
        tl.store(Square + row, tl.sum(squares, 0))


@triton.jit
def _project_pair(X, W, Mix, Square, M: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    # Reuse one FP32 weight tile for two rows; the odd final row is masked.
    group, channel = tl.program_id(0), tl.program_id(1)
    row = group * 2 + tl.arange(0, 2)
    k = tl.arange(0, BK)
    accum = tl.full((2, BK), 0., tl.float32)
    squares = tl.full((2, BK), 0., tl.float32)
    for block in range(tl.cdiv(K, BK)):
        offset = block * BK + k
        x = tl.load(X + row[:, None] * K + offset[None, :],
                    (row[:, None] < M) & (offset[None, :] < K), 0).to(tl.float32)
        w = tl.load(W + channel * K + offset, offset < K, 0)
        accum = accum + x * w[None, :]
        if channel == 0:
            squares = squares + x * x
    tl.store(Mix + row * 24 + channel, tl.sum(accum, 1), row < M)
    if channel == 0:
        tl.store(Square + row, tl.sum(squares, 1), row < M)


@triton.jit
def _mix_values(Mix, Square, Scale, Base, row, K: tl.constexpr,
                EPS: tl.constexpr, NORM_EPS: tl.constexpr):
    i = tl.arange(0, 4)
    inv = tl.rsqrt(tl.load(Square + row) / K + NORM_EPS)
    s0, s1, s2 = tl.load(Scale), tl.load(Scale + 1), tl.load(Scale + 2)
    pre = tl.sigmoid(tl.load(Mix + row * 24 + i) * inv * s0 + tl.load(Base + i)) + EPS
    post = 2. * tl.sigmoid(tl.load(Mix + row * 24 + 4 + i) * inv * s1 + tl.load(Base + 4 + i))
    j = i[:, None] * 4 + i[None, :]
    z = tl.load(Mix + row * 24 + 8 + j) * inv * s2 + tl.load(Base + 8 + j)
    z = tl.exp(z - tl.max(z, 1)[:, None])
    z = z / tl.sum(z, 1)[:, None] + EPS
    z = z / (tl.sum(z, 0)[None, :] + EPS)
    for _ in range(19):
        z = z / (tl.sum(z, 1)[:, None] + EPS)
        z = z / (tl.sum(z, 0)[None, :] + EPS)
    return pre, post, z


@triton.jit
def _mix(Mix, Square, Scale, Base, Pre, Post, Comb, K: tl.constexpr,
         EPS: tl.constexpr, NORM_EPS: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 4)
    j = i[:, None] * 4 + i[None, :]
    pre, post, z = _mix_values(Mix, Square, Scale, Base, row, K, EPS, NORM_EPS)
    tl.store(Pre + row * 4 + i, pre)
    tl.store(Post + row * 4 + i, post)
    tl.store(Comb + row * 16 + j, z)


@triton.jit
def _mix_weighted(X, Mix, Square, Scale, Base, PreMix, Pre, Post, Comb, Y,
                  HAS_MIX: tl.constexpr, BD: tl.constexpr,
                  EPS: tl.constexpr, NORM_EPS: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 4)
    pre, post, z = _mix_values(Mix, Square, Scale, Base, row, 20480, EPS, NORM_EPS)
    if tile == 0:
        j = i[:, None] * 4 + i[None, :]
        tl.store(Pre + row * 4 + i, pre)
        tl.store(Post + row * 4 + i, post)
        tl.store(Comb + row * 16 + j, z)
    if HAS_MIX:
        p = tl.load(PreMix + row * 4 + i)
    else:
        p = pre
    p0 = tl.sum(tl.where(i == 0, p, 0.), 0)
    p1 = tl.sum(tl.where(i == 1, p, 0.), 0)
    p2 = tl.sum(tl.where(i == 2, p, 0.), 0)
    p3 = tl.sum(tl.where(i == 3, p, 0.), 0)
    d = tile * BD + tl.arange(0, BD)
    a = tl.load(X + (row * 4) * 5120 + d, d < 5120, 0).to(tl.float32) * p0
    b = tl.load(X + (row * 4 + 1) * 5120 + d, d < 5120, 0).to(tl.float32) * p1
    c = tl.load(X + (row * 4 + 2) * 5120 + d, d < 5120, 0).to(tl.float32) * p2
    e = tl.load(X + (row * 4 + 3) * 5120 + d, d < 5120, 0).to(tl.float32) * p3
    tl.store(Y + row * 5120 + d, ((a + b) + c) + e, d < 5120)


@triton.jit
def _weighted(X, Pre, Y, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    a = tl.load(X + (row * 4) * D + d, d < D, 0).to(tl.float32) * tl.load(Pre + row * 4)
    b = tl.load(X + (row * 4 + 1) * D + d, d < D, 0).to(tl.float32) * tl.load(Pre + row * 4 + 1)
    c = tl.load(X + (row * 4 + 2) * D + d, d < D, 0).to(tl.float32) * tl.load(Pre + row * 4 + 2)
    e = tl.load(X + (row * 4 + 3) * D + d, d < D, 0).to(tl.float32) * tl.load(Pre + row * 4 + 3)
    tl.store(Y + row * D + d, ((a + b) + c) + e, d < D)


def call(x, weight, scale, base, pre_mix=None, block=2048, fused_mix=False,
         norm_eps=1e-6, hc_eps=1e-6, project_rows=1):
    assert x.ndim == 3 and tuple(x.shape[1:]) == (4, 5120) and x.shape[0] in (1, 5, 6)
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    assert weight.shape == (24, 20480) and weight.dtype == torch.float32 and weight.is_contiguous()
    assert scale.shape == (3,) and base.shape == (24,) and scale.dtype == base.dtype == torch.float32
    assert scale.is_contiguous() and base.is_contiguous()
    assert all(t.device == x.device for t in (weight, scale, base))
    if pre_mix is not None:
        assert pre_mix.shape == (x.shape[0], 4) and pre_mix.dtype == torch.float32
        assert pre_mix.is_contiguous() and pre_mix.device == x.device
    assert x.device.type in ('npu', 'privateuseone') and block in (1024, 2048, 4096)
    assert float(norm_eps) in (1e-6, 1e-20) and float(hc_eps) == 1e-6
    assert project_rows in (1, 2)
    m = x.shape[0]
    mix = torch.empty((m, 24), dtype=torch.float32, device=x.device)
    square = torch.empty((m,), dtype=torch.float32, device=x.device)
    pre = torch.empty((m, 4), dtype=torch.float32, device=x.device)
    post = torch.empty_like(pre)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=x.device)
    y = torch.empty((m, 5120), dtype=torch.bfloat16, device=x.device)
    if project_rows == 2:
        _project_pair[(triton.cdiv(m, 2), 24)](x, weight, mix, square, m, 20480, block,
                                           num_warps=4, num_stages=1, enable_fp_fusion=False)
    else:
        _project[(m, 24)](x, weight, mix, square, 20480, block,
                         num_warps=4, num_stages=1, enable_fp_fusion=False)
    if fused_mix:
        _mix_weighted[(m, 5)](x, mix, square, scale, base,
            pre if pre_mix is None else pre_mix, pre, post, comb, y,
            pre_mix is not None, 1024, float(hc_eps), float(norm_eps),
            num_warps=4, num_stages=1, enable_fp_fusion=False)
    else:
        _mix[(m,)](mix, square, scale, base, pre, post, comb, 20480, float(hc_eps), float(norm_eps),
                   num_warps=4, num_stages=1, enable_fp_fusion=False)
        _weighted[(m, 5)](x, pre if pre_mix is None else pre_mix, y, 5120, 1024,
                          num_warps=4, num_stages=1, enable_fp_fusion=False)
    return y, post, comb, pre


def _native_hc(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps):
    return torch.ops._C_ascend.npu_hc_pre_v2(x, weight, scale, base, pre_mix,
        hc_mult=hc_mult, hc_sinkhorn_iters=hc_sinkhorn_iters, norm_eps=norm_eps, hc_eps=hc_eps)


_format = torch_npu.get_npu_format
_reported_contracts = set()


def eligibility(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps):
    tensors = [x, weight, scale, base] + ([] if pre_mix is None else [pre_mix])
    device_ok = x.device.type in ('npu', 'privateuseone') and all(t.device == x.device for t in tensors)
    return dict(
        attributes=hc_mult == 4 and hc_sinkhorn_iters == 20 and norm_eps == 1e-20 and hc_eps == 1e-6,
        x_shape=x.ndim == 3 and tuple(x.shape[1:]) == (4, 5120) and x.shape[0] in (1, 5, 6),
        parameter_shapes=tuple(weight.shape) == (24, 20480) and tuple(scale.shape) == (3,) and tuple(base.shape) == (24,),
        premix_shape=pre_mix is None or tuple(pre_mix.shape) == (x.shape[0], 4),
        dtypes=x.dtype == torch.bfloat16 and weight.dtype == scale.dtype == base.dtype == torch.float32
            and (pre_mix is None or pre_mix.dtype == torch.float32),
        device=device_ok,
        contiguous=all(t.is_contiguous() for t in tensors),
        base_layout=device_ok and all(_format(t) in (0, 2) for t in tensors),
    )


def _observe(x, weight, scale, base, pre_mix, norm_eps, checks):
    # Only startup-sized/capture-sized contracts; no first-request63-row log.
    # This executes inside the opaque implementation, outside Dynamo tracing.
    import os
    import json
    filename = os.environ.get('R7_HC_VECTOR_REPORT_FILE')
    if not filename or not (x.shape[0] in (1, 5, 6) or x.shape[0] >= 1024):
        return
    tensors = dict(x=x, weight=weight, scale=scale, base=base)
    if pre_mix is not None: tensors['pre_mix'] = pre_mix
    row = dict(pid=os.getpid(), rows=x.shape[0], norm_eps=norm_eps, checks=checks,
        path='vector' if all(checks.values()) else 'native',
        tensors={name:dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype),
            format=_format(t)) for name, t in tensors.items()})
    line = json.dumps(row, sort_keys=True)
    if line in _reported_contracts: return
    _reported_contracts.add(line)
    fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try: os.write(fd, (line+'\n').encode())
    finally: os.close(fd)


def _dispatch_hc(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                 base: torch.Tensor, pre_mix: torch.Tensor | None,
                 hc_mult: int, hc_sinkhorn_iters: int, norm_eps: float, hc_eps: float
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    checks = eligibility(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps)
    _observe(x, weight, scale, base, pre_mix, norm_eps, checks)
    if all(checks.values()):
        return call(x, weight, scale, base, pre_mix, block=4096, fused_mix=False,
                    norm_eps=norm_eps, hc_eps=hc_eps)
    return _native_hc(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps)


def _fake_hc(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps):
    # Reuse the installed native operator's fake contract, including4D input.
    return _native_hc(x, weight, scale, base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps)


from vllm.utils.torch_utils import direct_register_custom_op

direct_register_custom_op(op_name='r7_hc_pre', op_func=_dispatch_hc,
                          mutates_args=[], fake_impl=_fake_hc)


def opaque_call(x, weight, scale, base, pre_mix=None, *, hc_mult=4,
                hc_sinkhorn_iters=20, norm_eps=1e-20, hc_eps=1e-6):
    return torch.ops.vllm.r7_hc_pre(x, weight, scale, base, pre_mix,
        hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps)
