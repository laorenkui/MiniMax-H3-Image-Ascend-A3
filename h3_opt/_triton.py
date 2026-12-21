"""Triton-Ascend kernels imported on first eligible launch."""

from vllm.triton_utils import tl, triton

try:
    import triton.language.extra.cann.extension as _dl
except (ImportError, AttributeError):
    _dl = None

_CAN_DL_SLICE = _dl is not None and hasattr(_dl, "extract_slice") and hasattr(_dl, "insert_slice")


@triton.jit
def affine(
    X,
    Y,
    OTHER,
    A,
    B,
    W,
    INV,
    IND,
    ROWS,
    H: tl.constexpr,
    SX,
    SY,
    SO,
    SA,
    SB,
    SI,
    PROGRAMS: tl.constexpr,
    TILE: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    start, end = pid * ROWS // PROGRAMS, (pid + 1) * ROWS // PROGRAMS
    for part in range(tl.cdiv(H, TILE)):
        col = part * TILE + tl.arange(0, TILE)
        valid = col < H
        if MODE == 2:
            weight = tl.load(W + col, valid, 0)
        prev = tl.full((), -1, tl.int64)
        a = tl.full((TILE,), 0, tl.bfloat16)
        b = tl.full((TILE,), 0, tl.bfloat16)
        for row in range(start, end):
            idx = tl.load(IND + row * SI).to(tl.int64)
            if idx != prev:
                a = tl.load(A + idx * SA + col, valid, 0)
                if MODE != 0:
                    b = tl.load(B + idx * SB + col, valid, 0)
            prev = idx
            value = tl.load(X + row * SX + col, valid, 0).to(tl.float32)
            if MODE == 0:
                branch = tl.load(OTHER + row * SO + col, valid, 0).to(tl.float32)
                value = (value + a.to(tl.float32) * branch).to(tl.bfloat16)
            else:
                if MODE == 2:
                    value = value * tl.load(INV + row) * weight.to(tl.float32)
                value = value * (1.0 + b.to(tl.float32)) + a.to(tl.float32)
            tl.store(Y + row * SY + col, value, valid)


@triton.jit
def stats(X, INV, ROWS, H: tl.constexpr, SX, EPS: tl.constexpr, PROGRAMS: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    for row in range(pid * ROWS // PROGRAMS, (pid + 1) * ROWS // PROGRAMS):
        acc = tl.full((), 0, tl.float32)
        for part in range(tl.cdiv(H, TILE)):
            col = part * TILE + tl.arange(0, TILE)
            value = tl.load(X + row * SX + col, col < H, 0).to(tl.float32)
            acc += tl.sum(value * value, 0)
        tl.store(INV + row, tl.rsqrt(acc / H + EPS))


@triton.jit
def heads(X, Y, W, R, token, group, HS: tl.constexpr, SX, SH, SR, EPS: tl.constexpr, LANES: tl.constexpr):
    h = group * LANES + tl.arange(0, LANES)
    d = tl.arange(0, 128)
    offsets = token * SX + h[:, None] * SH + d[None, :]
    x = tl.load(X + offsets, h[:, None] < HS, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + EPS)
    w = tl.load(W + d).to(tl.float32)
    # npu_rms_norm returns BF16 before npu_rotary_mul consumes its result.
    n = (x * inv[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
    partner = tl.where(d < 48, d + 48, tl.where(d < 96, d - 48, d))
    gather_at = tl.broadcast_to(partner[None, :], (LANES, 128))
    rotated = tl.gather(n, gather_at, 1) * tl.where(d < 48, -1.0, 1.0)[None, :]
    c = tl.load(R + token * SR + d % 48).to(tl.float32)
    s = tl.load(R + token * SR + 48 + d % 48).to(tl.float32)
    y = tl.where(d[None, :] < 96, n * c[None, :] + rotated * s[None, :], n)
    tl.store(Y + (token * HS + h[:, None]) * 128 + d[None, :], y, h[:, None] < HS)


@triton.jit
def qk(
    Q,
    K,
    OQ,
    OK,
    WQ,
    WK,
    R,
    TOKENS,
    QH: tl.constexpr,
    KH: tl.constexpr,
    QS,
    QHS,
    KS,
    KHS,
    RS,
    EPS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    LANES: tl.constexpr,
):
    pid = tl.program_id(0)
    for token in range(pid * TOKENS // PROGRAMS, (pid + 1) * TOKENS // PROGRAMS):
        for group in range(tl.cdiv(QH, LANES)):
            heads(Q, OQ, WQ, R, token, group, QH, QS, QHS, RS, EPS, LANES)
        for group in range(tl.cdiv(KH, LANES)):
            heads(K, OK, WK, R, token, group, KH, KS, KHS, RS, EPS, LANES)


@triton.jit
def _vae_rmsnorm_1024_p40(
    OUT,
    X,
    W,
    M,
    EPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV FP32-accumulated RMSNorm for VAE ViT decoder (dim=1024)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, 1024)
    w = tl.load(W + cols).to(tl.float32)
    nt = tl.cdiv(M, BLOCK_M)
    lo = pid * nt // PROGS
    hi = (pid + 1) * nt // PROGS
    for ti in range(lo, hi):
        m = ti * BLOCK_M + tl.arange(0, BLOCK_M)
        ok = m[:, None] < M
        off = m[:, None] * 1024 + cols[None, :]
        x = tl.load(X + off, mask=ok, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 1024.0) + EPS)
        tl.store(OUT + off, (x * inv[:, None] * w[None, :]).to(tl.bfloat16), mask=ok)


@triton.jit
def _vae_scale_res_rmsnorm_1024_p40(
    RES_OUT,
    NORM_OUT,
    X,
    Y,
    SCALE,
    W,
    M,
    EPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV fused VAE LayerScale residual (exact BF16 rounding) + FP32 RMSNorm (dim=1024)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, 1024)
    sc = tl.load(SCALE + cols).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    nt = tl.cdiv(M, BLOCK_M)
    lo = pid * nt // PROGS
    hi = (pid + 1) * nt // PROGS
    for ti in range(lo, hi):
        m = ti * BLOCK_M + tl.arange(0, BLOCK_M)
        ok = m[:, None] < M
        off = m[:, None] * 1024 + cols[None, :]
        x = tl.load(X + off, mask=ok, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=ok, other=0.0).to(tl.float32)
        prod = (y * sc[None, :]).to(tl.bfloat16).to(tl.float32)
        upd_bf = (x + prod).to(tl.bfloat16)
        tl.store(RES_OUT + off, upd_bf, mask=ok)
        uf = upd_bf.to(tl.float32)
        inv = tl.rsqrt(tl.sum(uf * uf, axis=1) * (1.0 / 1024.0) + EPS)
        tl.store(NORM_OUT + off, (uf * inv[:, None] * w[None, :]).to(tl.bfloat16), mask=ok)


@triton.jit
def _vae_scale_res_1024_p40(
    RES_OUT,
    X,
    Y,
    SCALE,
    M,
    BLOCK_M: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV fused VAE LayerScale residual tail (exact BF16 rounding, dim=1024)."""
    pid = tl.program_id(0)
    cols = tl.arange(0, 1024)
    sc = tl.load(SCALE + cols).to(tl.float32)
    nt = tl.cdiv(M, BLOCK_M)
    lo = pid * nt // PROGS
    hi = (pid + 1) * nt // PROGS
    for ti in range(lo, hi):
        m = ti * BLOCK_M + tl.arange(0, BLOCK_M)
        ok = m[:, None] < M
        off = m[:, None] * 1024 + cols[None, :]
        x = tl.load(X + off, mask=ok, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=ok, other=0.0).to(tl.float32)
        prod = (y * sc[None, :]).to(tl.bfloat16).to(tl.float32)
        tl.store(RES_OUT + off, (x + prod).to(tl.bfloat16), mask=ok)


@triton.jit
def _vae_qkv_std_bsnd_p40(
    QKV,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    B,
    S,
    EPS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV pure-Triton VAE QKV [B,S,16,192] -> Q/K (FP32 RMSNorm + Partial-32 RoPE) & V as contiguous BSND."""
    pid = tl.program_id(0)
    d16 = tl.arange(0, 16)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    s_tiles = tl.cdiv(S, BLOCK_S)
    total = B * s_tiles
    lo = pid * total // PROGS
    hi = (pid + 1) * total // PROGS
    for ti in range(lo, hi):
        b = ti // s_tiles
        st = ti - b * s_tiles
        s = st * BLOCK_S + tl.arange(0, BLOCK_S)
        ok = s[:, None] < S
        r_off = s[:, None] * 32 + d16[None, :]
        c = tl.load(COS + r_off, mask=ok, other=0.0).to(tl.bfloat16).to(tl.float32)
        sn = tl.load(SIN + r_off, mask=ok, other=0.0).to(tl.bfloat16).to(tl.float32)
        row_base = b * S + s
        for h in range(16):
            src_h = (row_base * 16 + h) * 192
            dst_h = (row_base * 16 + h) * 64
            q0 = tl.load(QKV + src_h[:, None] + d16[None, :], mask=ok, other=0.0).to(tl.float32)
            q1 = tl.load(QKV + src_h[:, None] + 16 + d16[None, :], mask=ok, other=0.0).to(tl.float32)
            q2 = tl.load(QKV + src_h[:, None] + 32 + d32[None, :], mask=ok, other=0.0).to(tl.float32)
            qss = tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)
            qinv = tl.rsqrt(qss * (1.0 / 64.0) + EPS)
            qn0 = (q0 * qinv[:, None]).to(tl.bfloat16).to(tl.float32)
            qn1 = (q1 * qinv[:, None]).to(tl.bfloat16).to(tl.float32)
            qn2 = (q2 * qinv[:, None]).to(tl.bfloat16)
            tl.store(Q_OUT + dst_h[:, None] + d16[None, :], (qn0 * c - qn1 * sn).to(tl.bfloat16), mask=ok)
            tl.store(Q_OUT + dst_h[:, None] + 16 + d16[None, :], (qn1 * c + qn0 * sn).to(tl.bfloat16), mask=ok)
            tl.store(Q_OUT + dst_h[:, None] + 32 + d32[None, :], qn2, mask=ok)
            k0 = tl.load(QKV + src_h[:, None] + 64 + d16[None, :], mask=ok, other=0.0).to(tl.float32)
            k1 = tl.load(QKV + src_h[:, None] + 80 + d16[None, :], mask=ok, other=0.0).to(tl.float32)
            k2 = tl.load(QKV + src_h[:, None] + 96 + d32[None, :], mask=ok, other=0.0).to(tl.float32)
            kss = tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)
            kinv = tl.rsqrt(kss * (1.0 / 64.0) + EPS)
            kn0 = (k0 * kinv[:, None]).to(tl.bfloat16).to(tl.float32)
            kn1 = (k1 * kinv[:, None]).to(tl.bfloat16).to(tl.float32)
            kn2 = (k2 * kinv[:, None]).to(tl.bfloat16)
            tl.store(K_OUT + dst_h[:, None] + d16[None, :], (kn0 * c - kn1 * sn).to(tl.bfloat16), mask=ok)
            tl.store(K_OUT + dst_h[:, None] + 16 + d16[None, :], (kn1 * c + kn0 * sn).to(tl.bfloat16), mask=ok)
            tl.store(K_OUT + dst_h[:, None] + 32 + d32[None, :], kn2, mask=ok)
            v = tl.load(QKV + src_h[:, None] + 128 + d64[None, :], mask=ok, other=0.0)
            tl.store(V_OUT + dst_h[:, None] + d64[None, :], v, mask=ok)


@triton.jit
def _vae_qkv_dl_bsnd_p40(
    QKV,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    B,
    S,
    EPS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV coalesced 192->64 VAE QKV -> Q/K (FP32 RMSNorm + Partial-32 RoPE) & V BSND via CANN slice ops."""
    pid = tl.program_id(0)
    d16 = tl.arange(0, 16)
    d64 = tl.arange(0, 64)
    d192 = tl.arange(0, 192)
    s_tiles = tl.cdiv(S, BLOCK_S)
    total = B * s_tiles
    lo = pid * total // PROGS
    hi = (pid + 1) * total // PROGS
    for ti in range(lo, hi):
        b = ti // s_tiles
        st = ti - b * s_tiles
        s = st * BLOCK_S + tl.arange(0, BLOCK_S)
        ok = s[:, None] < S
        r_off = s[:, None] * 32 + d16[None, :]
        c = tl.load(COS + r_off, mask=ok, other=0.0).to(tl.bfloat16).to(tl.float32)
        sn = tl.load(SIN + r_off, mask=ok, other=0.0).to(tl.bfloat16).to(tl.float32)
        row_base = b * S + s
        for h in range(16):
            src_h = (row_base * 16 + h) * 192
            dst_h = (row_base * 16 + h) * 64
            raw = tl.load(QKV + src_h[:, None] + d192[None, :], mask=ok, other=0.0)
            q = _dl.extract_slice(raw, [0, 0], [BLOCK_S, 64], [1, 1]).to(tl.float32)
            k = _dl.extract_slice(raw, [0, 64], [BLOCK_S, 64], [1, 1]).to(tl.float32)
            v = _dl.extract_slice(raw, [0, 128], [BLOCK_S, 64], [1, 1])
            qinv = tl.rsqrt(tl.sum(q * q, axis=1) * (1.0 / 64.0) + EPS)
            qn = (q * qinv[:, None]).to(tl.bfloat16)
            q0 = _dl.extract_slice(qn, [0, 0], [BLOCK_S, 16], [1, 1]).to(tl.float32)
            q1 = _dl.extract_slice(qn, [0, 16], [BLOCK_S, 16], [1, 1]).to(tl.float32)
            qo = _dl.insert_slice(qn, (q0 * c - q1 * sn).to(tl.bfloat16), [0, 0], [BLOCK_S, 16], [1, 1])
            qo = _dl.insert_slice(qo, (q1 * c + q0 * sn).to(tl.bfloat16), [0, 16], [BLOCK_S, 16], [1, 1])
            tl.store(Q_OUT + dst_h[:, None] + d64[None, :], qo, mask=ok)
            kinv = tl.rsqrt(tl.sum(k * k, axis=1) * (1.0 / 64.0) + EPS)
            kn = (k * kinv[:, None]).to(tl.bfloat16)
            k0 = _dl.extract_slice(kn, [0, 0], [BLOCK_S, 16], [1, 1]).to(tl.float32)
            k1 = _dl.extract_slice(kn, [0, 16], [BLOCK_S, 16], [1, 1]).to(tl.float32)
            ko = _dl.insert_slice(kn, (k0 * c - k1 * sn).to(tl.bfloat16), [0, 0], [BLOCK_S, 16], [1, 1])
            ko = _dl.insert_slice(ko, (k1 * c + k0 * sn).to(tl.bfloat16), [0, 16], [BLOCK_S, 16], [1, 1])
            tl.store(K_OUT + dst_h[:, None] + d64[None, :], ko, mask=ok)
            tl.store(V_OUT + dst_h[:, None] + d64[None, :], v, mask=ok)


@triton.jit
def _nchw_f32_to_nchw_u8_p40(
    SRC,
    DST,
    N,
    BLOCK: tl.constexpr,
    PROGS: tl.constexpr,
):
    """40-AIV single-pass bit-exact (x * 255).clamp(0, 255).to(uint8) quantizer."""
    pid = tl.program_id(0)
    nt = tl.cdiv(N, BLOCK)
    lo = pid * nt // PROGS
    hi = (pid + 1) * nt // PROGS
    for ti in range(lo, hi):
        i = ti * BLOCK + tl.arange(0, BLOCK)
        ok = i < N
        x = tl.load(SRC + i, mask=ok, other=0.0)
        u = tl.minimum(tl.maximum(x * 255.0, 0.0), 255.0).to(tl.uint8)
        tl.store(DST + i, u, mask=ok)
