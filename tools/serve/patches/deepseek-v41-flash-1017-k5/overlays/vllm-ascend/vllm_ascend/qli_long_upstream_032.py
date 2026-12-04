"""Experimental 910C kernels for the HC projection and paged MQA score only."""
import triton
import triton.language as tl


@triton.jit
def hc_partial(X, Wh, Wl, Part, M: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr):
    # Reuse X for both weight components and its rowwise squared norm.
    split = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 32)
    acc = tl.full((BM, 32), 0, tl.float32)
    lo = tl.full((BM, 32), 0, tl.float32)
    norm = tl.full((BM,), 0, tl.float32)
    for step in range(STEPS):
        k = (split * STEPS + step) * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0)
        w = k[:, None] + n[None, :] * K
        hi_w = tl.load(Wh + w, n[None, :] < 24, 0)
        lo_w = tl.load(Wl + w, n[None, :] < 24, 0)
        acc += tl.dot(x, hi_w, out_dtype=tl.float32)
        lo += tl.dot(x, lo_w, out_dtype=tl.float32)
        xf = x.to(tl.float32)
        norm += tl.sum(xf * xf, 1)
    part = Part + (split * M + m[:, None]) * 32 + n[None, :]
    val = tl.where(n[None, :] == 24, norm[:, None], acc + lo)
    tl.store(part, val, m[:, None] < M)


@triton.jit
def hc_packed_partial(X, Weight, Part, M: tl.constexpr, BM: tl.constexpr,
                      BK: tl.constexpr, STEPS: tl.constexpr):
    split = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 64)
    acc = tl.full((BM, 64), 0, tl.float32)
    norm = tl.full((BM,), 0, tl.float32)
    for step in range(STEPS):
        k = (split * STEPS + step) * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * 20480 + k[None, :], m[:, None] < M, 0)
        b = tl.load(Weight + k[:, None] * 64 + n[None, :])
        acc += tl.dot(x, b, out_dtype=tl.float32)
        xf = x.to(tl.float32)
        norm += tl.sum(xf * xf, 1)
    hi, lo = tl.split(tl.reshape(acc, (BM, 32, 2)))
    out_n = tl.arange(0, 32)
    result = tl.where(out_n[None, :] == 24, norm[:, None], hi + lo)
    tl.store(Part + (split * M + m[:, None]) * 32 + out_n[None, :], result, m[:, None] < M)


@triton.jit
def hc_reduce(Part, Y, Norm, M: tl.constexpr, SPLITS: tl.constexpr,
              PAD: tl.constexpr):
    m = tl.program_id(0)
    n = tl.arange(0, 32)
    s = tl.arange(0, PAD)
    rows = tl.load(Part + (s[:, None] * M + m) * 32 + n[None, :],
                   s[:, None] < SPLITS, 0)
    total = tl.sum(rows, 0)
    tl.store(Y + m * 24 + n, total, n < 24)
    tl.store(Norm + m, tl.sum(tl.where(n == 24, total, 0), 0))


@triton.jit(do_not_specialize=['M'])
def hc_mix_rows(Proj, Norm, Scale, Base, Pre, Post, Comb, M, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    i = tl.arange(0, 4)
    live = r < M
    inv = tl.rsqrt(tl.load(Norm + r, live, 0) / 20480. + 1e-20)
    a = tl.load(Proj + r[:, None] * 24 + i[None, :], live[:, None], 0)
    b = tl.load(Proj + r[:, None] * 24 + 4 + i[None, :], live[:, None], 0)
    p = tl.sigmoid(a * inv[:, None] * tl.load(Scale) + tl.load(Base + i)[None, :]) + 1e-6
    q = 2. * tl.sigmoid(b * inv[:, None] * tl.load(Scale + 1) + tl.load(Base + 4 + i)[None, :])
    tl.store(Pre + r[:, None] * 4 + i[None, :], p, live[:, None])
    tl.store(Post + r[:, None] * 4 + i[None, :], q, live[:, None])
    ij = i[:, None] * 4 + i[None, :]
    c = tl.load(Proj + r[:, None, None] * 24 + 8 + ij[None, :, :], live[:, None, None], 0)
    z = c * inv[:, None, None] * tl.load(Scale + 2) + tl.load(Base + 8 + ij)[None, :, :]
    z = tl.exp(z - tl.max(z, 2)[:, :, None])
    z = z / tl.sum(z, 2)[:, :, None] + 1e-6
    z = z / (tl.sum(z, 1)[:, None, :] + 1e-6)
    for _ in range(19):
        z = z / (tl.sum(z, 2)[:, :, None] + 1e-6)
        z = z / (tl.sum(z, 1)[:, None, :] + 1e-6)
    tl.store(Comb + r[:, None, None] * 16 + ij[None, :, :], z, live[:, None, None])


@triton.jit(do_not_specialize=['M'])
def hc_weight_rows(X, Pre, Y, M, BR: tl.constexpr, BD: tl.constexpr):
    r = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    live = (r[:, None] < M) & (d[None, :] < 5120)
    out = tl.full((BR, BD), 0, tl.float32)
    for lane in tl.static_range(4):
        w = tl.load(Pre + r * 4 + lane, r < M, 0)
        x = tl.load(X + (r[:, None] * 4 + lane) * 5120 + d[None, :], live, 0)
        out = out + x.to(tl.float32) * w[:, None]
    tl.store(Y + r[:, None] * 5120 + d[None, :], out, live)


@triton.jit
def _round_to_fp16(x):
    # Preserve CANN-independent IEEE nearest-even for the finite, bounded
    # activation and weight*scale intermediates. Keep the result in FP32
    # to preserve representable FP16 subnormals in the later accumulation.
    positive = tl.abs(x)
    bits = positive.to(tl.int32, bitcast=True)
    nearest = ((bits + 4095 + ((bits >> 13) & 1)) & -8192).to(tl.float32, bitcast=True)
    scaled = positive * 16777216.
    floor = tl.minimum(scaled, 1024.).to(tl.int32)
    frac = scaled - floor.to(tl.float32)
    up = (frac > .5) | ((frac == .5) & ((floor & 1) != 0))
    sub = (floor + up.to(tl.int32)).to(tl.float32) * 0.000000059604644775390625
    rounded = tl.where(positive < 0.00006103515625, sub, nearest)
    return tl.where(x < 0., -rounded, rounded)


@triton.jit
def integer_paged_logits(Q, K, W, QS, KS, PageTable, Seq, Valid, Out,
                         KEYS: tl.constexpr, PAGE: tl.constexpr,
                         KEY_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
                         TABLE_COLUMNS: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, 32)
    d = tl.arange(0, 128)
    valid = tl.load(Valid + m)
    live = n < valid
    if tl.program_id(1) * BN < valid:
        tl.static_assert(PAGE % BN == 0)
        tile_start = tl.program_id(1) * BN
        page = tl.load(PageTable + tl.load(Seq + m).to(tl.int64) * TABLE_COLUMNS + tile_start // PAGE).to(tl.int64)
        page_row = tile_start % PAGE
        base = page * KEY_PAGE_STRIDE + page_row * 128
        offset = tl.arange(0, BN) * 128
        key = tl.load(K + base + offset[None, :] + d[:, None], live[None, :], 0)
        q = tl.load(Q + (m * 32 + h[:, None]) * 128 + d[None, :])
        # 1017 integer QLI's FP16 boundaries are part of its scoring contract.
        score = tl.dot(q, key, out_dtype=tl.int32)
        # Nonzero integer activations are at least 2^-10 and hence normal in FP16.
        act_bits = (tl.maximum(score, 0).to(tl.float32) * 0.0009765625).to(tl.int32, bitcast=True)
        act = ((act_bits + 4095 + ((act_bits >> 13) & 1)) & -8192).to(tl.float32, bitcast=True)
        w = tl.load(W + m * 32 + h).to(tl.float32)
        qs = tl.load(QS + m * 32 + h).to(tl.float32)
        wq = _round_to_fp16(w * qs)
        ks = tl.load(KS + page * SCALE_PAGE_STRIDE + page_row + tl.arange(0, BN), live, 0)
        combined = tl.sum(act * wq[:, None], 0)
        result = tl.where(live, combined * ks.to(tl.float32), -float("inf"))
    else:
        result = tl.full((BN,), -float("inf"), tl.float32)
    tl.store(Out + m * KEYS + n, result, n < KEYS)


@triton.jit
def integer_paged_logits_generic(Q, K, W, QS, KS, PageTable, Seq, Valid, Out,
                         KEYS: tl.constexpr, PAGE: tl.constexpr,
                         KEY_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
                         TABLE_COLUMNS: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, 32)
    d = tl.arange(0, 128)
    valid = tl.load(Valid + m)
    live = n < valid
    if tl.program_id(1) * BN < valid:
        page = tl.load(PageTable + tl.load(Seq + m).to(tl.int64) * TABLE_COLUMNS + n // PAGE, live, 0).to(tl.int64)
        key_offset = (page * KEY_PAGE_STRIDE + n % PAGE * 128)
        key = tl.load(K + key_offset[None, :] + d[:, None], live[None, :], 0)
        q = tl.load(Q + (m * 32 + h[:, None]) * 128 + d[None, :])
        # 1017 integer QLI's FP16 boundaries are part of its scoring contract.
        score = tl.dot(q, key, out_dtype=tl.int32)
        # Nonzero integer activations are at least 2^-10 and hence normal in FP16.
        act_bits = (tl.maximum(score, 0).to(tl.float32) * 0.0009765625).to(tl.int32, bitcast=True)
        act = ((act_bits + 4095 + ((act_bits >> 13) & 1)) & -8192).to(tl.float32, bitcast=True)
        w = tl.load(W + m * 32 + h).to(tl.float32)
        qs = tl.load(QS + m * 32 + h).to(tl.float32)
        wq = _round_to_fp16(w * qs)
        ks = tl.load(KS + page * SCALE_PAGE_STRIDE + n % PAGE, live, 0)
        combined = tl.sum(act * wq[:, None], 0)
        result = tl.where(live, combined * ks.to(tl.float32), -float("inf"))
    else:
        result = tl.full((BN,), -float("inf"), tl.float32)
    tl.store(Out + m * KEYS + n, result, n < KEYS)
