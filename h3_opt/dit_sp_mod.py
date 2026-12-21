"""100% Pure-BF16 + FP32 DiT execution (Hybrid-DP B=4, SuperPipe B=2..5, TP2 B=1) with FA4-BF16.

Strict zero-quantization, zero-FP16 precision contract:
- All DiT GEMMs execute in native BF16 on lossless FRACTAL_NZ (format=29) weights with FP32 Cube accumulation.
- Attention executes in native BF16 Q/K/V/P/O with FP32 QK/PV accumulation and exact FP32 OnlineSoftmax/RescaleO
  via FA4-BF16 (T016_W512, 28H for TP2 and 56H for Hybrid-DP).
- All RMSNorm, RoPE, AdaLN modulation, and SwiGLU ops execute in native BF16 I/O with FP32 internal math.
"""

import ctypes
import gc
import math
import os
import time
import weakref
from functools import lru_cache

from . import config
from ._aiv_loader import get_aiv
from ._sage_loader import get_sage
from .dit_bf16_nz import _TP2_NZ_SHAPES, is_packed_linear
from .dit_sync_and_refiner import _cpu_group, _vote
from .runtime import scratch_tensor

_SP3_RUNNERS = {}
_DP_RUNNERS = {}
_SHARED_SP3_DP_POOLS = weakref.WeakValueDictionary()
_MAX_SP3_RUNNERS = 1
_Q_SCALE_128 = float(128**-0.5)


def _safe_log(msg: str) -> None:
    try:
        log_fn = getattr(config, "log", None)
        if callable(log_fn):
            log_fn(msg)
    except Exception:  # noqa: BLE001
        pass

# Local TP2 transposed BF16 FRACTAL_NZ weight shapes [K, N] per layer (total 385.35 MiB/layer).
_LOCAL_NZ_T_SHAPES = (
    (5376, 10752),
    (3584, 5376),
    (5376, 14336),
    (7168, 5376),
)
_FULL_NZ_T_SHAPES = (
    (5376, 21504),
    (7168, 5376),
    (5376, 28672),
    (14336, 5376),
)
_LOCAL_NZ_BYTES = sum(k * n * 2 for k, n in _LOCAL_NZ_T_SHAPES)



_R110_GATE_CACHE: dict[type, bool] = {}


def _r110_plan_supports_gate(plan) -> bool:
    import sys as _sys

    native = plan
    for _ in range(8):
        inner = getattr(native, "_inner", None)
        if inner is None or inner is native:
            break
        native = inner
    cls = type(native)
    cached = _R110_GATE_CACHE.get(cls)
    if cached is not None:
        return cached
    ok = False
    try:
        mod = _sys.modules.get(getattr(cls, "__module__", ""))
        flag = getattr(mod, "r110_runtime_gate_enabled", None) if mod is not None else None
        if flag is not None:
            ok = bool(flag)
        else:
            doc = getattr(native.run, "__doc__", "") or ""
            ok = ("r110_mode" in doc)
    except Exception:
        ok = False
    _R110_GATE_CACHE[cls] = ok
    return ok


_R110_QK_ROUND_FACTOR = 1.04  # Strictly exceeds worst-case (1+2^-8)^7*(1+1e-3)^2*(1+1e-4) = 1.02983
_R110_V_ROUND_FACTOR = 1.015  # Strictly exceeds worst-case (1+2^-8)^2*(1+1e-3)*(1+1e-4) = 1.00894
_R110_PV_LOG_CAP = 87.0       # exp(87.0) = 6.076e37 < 0.179 * FLT_MAX (5.6x FP32 atomic-add headroom)
_R110_EXP_UNDERFLOW_CAP = 85.0  # exp(-85.0) = 1.21e-37 > 10 * FLT_MIN (0 underflow / 0 FTZ NaN)
_R110_P_BF16_LOG = math.log(1.0 + 1.0 / 256.0)

# [V48_R118_PY_HELPERS]
def _r118_cfg(fa4_mod, plan):
    """Return (enabled, cert_all_layers, cs_m1, force_m0) for runtime per-head R118 certificate."""
    if os.environ.get("H3_R118_CERT", "0").strip() == "0":
        return False, False, 75.0, False
    if fa4_mod is None or not bool(getattr(fa4_mod, "r118_cert_enabled", False)):
        return False, False, 75.0, False
    if not hasattr(fa4_mod, "R118Cert") or not callable(getattr(plan, "run_certified", None)):
        return False, False, 75.0, False
    mode_env = os.environ.get("H3_R110_MODE", "auto").strip().lower()
    force_m0 = (mode_env == "0")
    try:
        cs_m1 = float(os.environ.get("H3_R110_CS_M1", "75.0"))
    except ValueError:
        return False, False, 75.0, True
    if not (math.isfinite(cs_m1) and cs_m1 > 0.0):
        return False, False, 75.0, True
    cert_mode = os.environ.get("H3_R118_CERT_MODE", "m0_only").strip().lower()
    cert_all = (cert_mode == "all")
    return True, cert_all, cs_m1, force_m0



class _R110Entry(tuple):
    """(mode, exec_shift_f32) tuple carrying exact integer milli-shift shift_q (zero double-ceil drift)."""

    def __new__(cls, mode: int, shift_f32: float, shift_q: int = 0):
        obj = super().__new__(cls, (int(mode), float(shift_f32)))
        obj.shift_q = int(shift_q)
        return obj


def _tensor_ver(t):
    if t is None:
        return None
    try:
        return None if t.is_inference() else int(t._version)
    except Exception:
        return None


def _get_positive_eps(mod) -> float | None:
    if mod is None:
        return None
    raw = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _r110_static_block_bounds(blocks) -> list[tuple[float, float, float, bool]]:
    """Cache static per-layer (cs_upper, w_v_l2_max, w_v_abs_max, bias_free_ok) keyed across ALL layers."""
    import torch as _t

    if not blocks:
        return []
    b0 = blocks[0]
    sig_parts = []
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        qn = getattr(attn, "q_norm", None)
        kn = getattr(attn, "k_norm", None)
        qw = getattr(qn, "weight", None)
        kw = getattr(kn, "weight", None)
        qkv = getattr(attn, "qkv_proj", None)
        qkvw = getattr(qkv, "weight", None)
        sig_parts.append(
            (
                id(blk),
                id(qw),
                _tensor_ver(qw),
                _get_positive_eps(qn),
                id(kw),
                _tensor_ver(kw),
                _get_positive_eps(kn),
                int(getattr(attn, "rot_dim", 96)),
                id(qkv),
                getattr(qkv, "bias", None) is None,
                getattr(qkv, "_h3_v_row_l2_max", None),
                getattr(qkv, "_h3_v_abs_max", None),
                getattr(qkv, "_h3_row_l2_max", None),
                getattr(qkv, "_h3_abs_max", None),
                id(qkvw),
                _tensor_ver(qkvw),
            )
        )
    sig = tuple(sig_parts)
    if getattr(b0, "_h3_r110_static_sig", None) == sig:
        return b0._h3_r110_static_bounds
    sqrt_d = 128.0 ** 0.5
    res: list[tuple[float, float, float, bool]] = []
    for blk in blocks:
        cs_upper = float("inf")
        try:
            qn = blk.attn.q_norm
            kn = blk.attn.k_norm
            q_eps = _get_positive_eps(qn)
            k_eps = _get_positive_eps(kn)
            wq = qn.weight.detach().float()
            wk = kn.weight.detach().float()
            if (
                q_eps is not None
                and k_eps is not None
                and bool(_t.isfinite(wq).all().item())
                and bool(_t.isfinite(wk).all().item())
            ):
                rot_dim = int(getattr(blk.attn, "rot_dim", 96))
                half_rot = rot_dim // 2
                if wq.ndim == 1 and wk.shape == wq.shape and 0 < rot_dim <= int(wq.numel()) and (rot_dim % 2) == 0:
                    wq_pair = _t.maximum(wq[:half_rot].abs(), wq[half_rot:rot_dim].abs())
                    wk_pair = _t.maximum(wk[:half_rot].abs(), wk[half_rot:rot_dim].abs())
                    spec_max = float((wq_pair * wk_pair).max().item())
                    if rot_dim < int(wq.numel()):
                        tail_max = float((wq[rot_dim:] * wk[rot_dim:]).abs().max().item())
                        if not (math.isfinite(spec_max) and math.isfinite(tail_max)):
                            spec_max = float("inf")
                        else:
                            spec_max = max(spec_max, tail_max)
                else:
                    spec_max = float((wq.abs().max() * wk.abs().max()).item())
                cand = _R110_QK_ROUND_FACTOR * sqrt_d * spec_max
                if math.isfinite(cand) and cand >= 0.0:
                    cs_upper = cand
        except Exception:
            cs_upper = float("inf")

        w_l2 = float("inf")
        w_abs = float("inf")
        bias_free_ok = False
        try:
            qkv = blk.attn.qkv_proj
            if getattr(qkv, "bias", None) is None:
                vl2 = getattr(qkv, "_h3_v_row_l2_max", None)
                vabs = getattr(qkv, "_h3_v_abs_max", None)
                if vl2 is None or vabs is None:
                    vl2 = getattr(qkv, "_h3_row_l2_max", None)
                    vabs = getattr(qkv, "_h3_abs_max", None)
                if vl2 is None or vabs is None:
                    w = getattr(qkv, "weight", None)
                    if w is not None and w.ndim == 2 and w.numel() > 0:
                        wf = w.detach().float()
                        if bool(_t.isfinite(wf).all().item()):
                            vl2 = float(wf.norm(dim=1).max().item())
                            vabs = float(wf.abs().max().item())
                if (
                    vl2 is not None
                    and vabs is not None
                    and math.isfinite(vl2)
                    and math.isfinite(vabs)
                    and vl2 >= 0.0
                    and vabs >= 0.0
                ):
                    w_l2 = float(vl2)
                    w_abs = float(vabs)
                    bias_free_ok = True
        except Exception:
            pass
        res.append((cs_upper, w_l2, w_abs, bias_free_ok))
    b0._h3_r110_static_bounds = res
    b0._h3_r110_static_sig = sig
    return res


def _alloc_tracked_adaln_buf(shape, dtype, device):
    """Allocate a version-tracked adaln_buf even when runner construction runs under torch.inference_mode()."""
    import torch as _t

    with _t.inference_mode(False), _t.no_grad():
        return _t.zeros(shape, dtype=dtype, device=device)


def _r110_adaln_immutable_key(adaln_src, copied_buf=None):
    """Return a version-verified immutable cache key for a cached AdaLN stack (never keyed on data_ptr)."""
    if os.environ.get("H3_V50_R110_STATS_CACHE", "1") == "0" or adaln_src is None:
        return None
    sk = getattr(adaln_src, "_h3_adaln_stack_key", None)
    if sk is None:
        return None
    base_v = getattr(adaln_src, "_h3_adaln_base_ver", None)
    cur_src_v = _tensor_ver(adaln_src)
    if base_v is None or cur_src_v is None or cur_src_v != base_v:
        return None
    target = copied_buf if copied_buf is not None else adaln_src
    tgt_v = _tensor_ver(target)
    if tgt_v is None:
        return None
    return (sk, base_v, id(target), tgt_v)


def _r110_adaln_xmod_stats(blocks, adaln_stack, *, stats_key=None) -> list[tuple[float, float, float, float]] | None:
    """Vectorized single-transfer per-layer (w_eff_inf, w_eff_l2, shift_l2, shift_l1) with immutable-stack cache."""
    import torch as _t

    if adaln_stack is None or not blocks:
        return None
    if not isinstance(adaln_stack, _t.Tensor) or adaln_stack.ndim != 4:
        return None
    n = len(blocks)
    if int(adaln_stack.shape[0]) != n or int(adaln_stack.shape[1]) < 2:
        return None
    h_dim = int(adaln_stack.shape[-1])
    dev = adaln_stack.device
    try:
        b0 = blocks[0]
        weights = tuple(getattr(blk.norm1, "weight", None) for blk in blocks)
        if any(not isinstance(w, _t.Tensor) for w in weights):
            return None
        versions = tuple(_tensor_ver(w) for w in weights)
        tracked = None not in versions
        nsig = (
            n,
            h_dim,
            dev,
            tuple(
                (
                    id(w),
                    w,
                    ver,
                    w.device,
                    w.dtype,
                    tuple(w.shape),
                    _get_positive_eps(blk.norm1),
                )
                for blk, w, ver in zip(blocks, weights, versions, strict=True)
            ),
        )
        cache_on = tracked and os.environ.get("H3_V50_R110_STATS_CACHE", "1") != "0"
        cache_key = None
        if cache_on:
            eff_key = stats_key if stats_key is not None else _r110_adaln_immutable_key(adaln_stack)
            if eff_key is not None:
                sk, base_v, tgt_id, tgt_v = eff_key
                if tgt_id == id(adaln_stack) and _tensor_ver(adaln_stack) == tgt_v:
                    cache_key = (sk, base_v, nsig, adaln_stack.dtype, tuple(adaln_stack.shape))
        if cache_key is not None:
            xmod_cache = getattr(b0, "_h3_r110_xmod_cache", None)
            if isinstance(xmod_cache, dict):
                hit = xmod_cache.get(cache_key)
                if hit is not None:
                    return hit
        if (not tracked) or getattr(b0, "_h3_r110_norm1_sig", None) != nsig:
            w_list = []
            for blk, w_raw in zip(blocks, weights, strict=True):
                if _get_positive_eps(blk.norm1) is None:
                    return None
                wn = w_raw.detach().float()
                if wn.ndim != 1 or int(wn.numel()) != h_dim or not bool(_t.isfinite(wn).all().item()):
                    return None
                w_list.append(wn.to(dev))
            b0._h3_r110_norm1_stack = _t.stack(w_list, dim=0)
            b0._h3_r110_norm1_sig = nsig if tracked else None
            old_xc = getattr(b0, "_h3_r110_xmod_cache", None)
            if isinstance(old_xc, dict):
                old_xc.clear()
        w_n1 = b0._h3_r110_norm1_stack  # [L, H]
        scale1 = adaln_stack[:, 1].detach().float()  # [L, K, H]
        shift1 = adaln_stack[:, 0].detach().float()  # [L, K, H]
        fin_ok = (_t.isfinite(scale1).all(dim=(1, 2)) & _t.isfinite(shift1).all(dim=(1, 2))).to(_t.float32)
        w_eff = (1.0 + scale1) * w_n1.unsqueeze(1)
        w_eff_inf = w_eff.abs().amax(dim=(1, 2))
        w_eff_l2 = w_eff.norm(dim=-1).amax(dim=1)
        shift_l2 = shift1.norm(dim=-1).amax(dim=1)
        shift_l1 = shift1.abs().sum(dim=-1).amax(dim=1)
        rows = _t.stack((w_eff_inf, w_eff_l2, shift_l2, shift_l1, fin_ok), dim=1).cpu().tolist()
        if len(rows) != n or any((not math.isfinite(r[4])) or r[4] < 0.5 for r in rows):
            return None
        out_stats = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rows]
        if cache_key is not None and all(math.isfinite(x) for row in out_stats for x in row):
            xmod_cache = getattr(b0, "_h3_r110_xmod_cache", None)
            if not isinstance(xmod_cache, dict):
                xmod_cache = {}
                b0._h3_r110_xmod_cache = xmod_cache
            if len(xmod_cache) >= 64:
                xmod_cache.pop(next(iter(xmod_cache)), None)
            xmod_cache[cache_key] = out_stats
        return out_stats
    except Exception:
        return None


def _compute_r110_layer_policy(
    blocks,
    *,
    adaln_stack=None,
    adaln_stats_key=None,
    seq_len: int = 16640,
    cross_rank_synced: bool = True,
) -> list[tuple[int, float]]:
    """Per-layer Cauchy-Schwarz/Holder R110/R116 classifier covering QK logits, RowSum, and FP32 P*V.

    Preconditions:
      - Finite FP32 intermediate RMSNorm reductions (sum(r^2)/H finite) with positive finite variance_epsilon > 0.
      - RoPE (cos, sin) tables and BF16/FP32 Cube/AIV rounding remain within declared (1.04, 1.015) factors.
      - seq_len equals global max actual sequence length across all TP2 ranks so every (N_r, V_s) pair is covered.

    Safety guarantees:
      - Mode 0 (H3_R110_MODE=0) is an unconditional safe kill-switch.
      - Mode 1/2 (including forced H3_R110_MODE=1 or =2) NEVER bypass safety verification; unprovable layers
        or invalid/non-finite env parameters deterministically fall back to Mode 0.
      - Mode 2 defaults OFF (H3_R110_CS_M2=0.0). When enabled, shift_q = ceil(req*1000) is quantized ONCE and
        both upper (<0.179*FLT_MAX) and lower (>=exp(-85) > 10*FLT_MIN) bounds are re-verified on the exact FP32 value.
    """
    import torch as _t

    n = len(blocks)
    mode_env = os.environ.get("H3_R110_MODE", "auto").strip().lower()
    if mode_env == "0" or mode_env not in ("auto", "1", "2"):
        return [_R110Entry(0, 0.0, 0)] * n
    try:
        cs_m1 = float(os.environ.get("H3_R110_CS_M1", "75.0"))
        cs_m2 = float(os.environ.get("H3_R110_CS_M2", "0.0"))
    except ValueError:
        return [_R110Entry(0, 0.0, 0)] * n
    if not (math.isfinite(cs_m1) and math.isfinite(cs_m2) and cs_m1 >= 0.0 and cs_m2 >= 0.0):
        return [_R110Entry(0, 0.0, 0)] * n
    # Contract-1 FIX: Any explicit invalid/non-finite/out-of-range M2 shift returns M0 upfront.
    m2_shift_raw = os.environ.get("H3_R110_M2_SHIFT", "auto").strip().lower()
    m2_shift_auto = m2_shift_raw in ("", "auto", "cs")
    m2_shift_cfg: float | None = None
    if not m2_shift_auto:
        try:
            cand_s = float(m2_shift_raw)
        except ValueError:
            return [_R110Entry(0, 0.0, 0)] * n
        if not (math.isfinite(cand_s) and 0.0 <= cand_s <= 1000.0):
            return [_R110Entry(0, 0.0, 0)] * n
        m2_shift_cfg = cand_s

    static_bounds = _r110_static_block_bounds(blocks)
    xmod_stats = _r110_adaln_xmod_stats(blocks, adaln_stack, stats_key=adaln_stats_key)
    h_dim = int(adaln_stack.shape[-1]) if (xmod_stats is not None) else 0
    sqrt_h = h_dim ** 0.5 if h_dim > 0 else 0.0
    log_n = math.log(max(1, int(seq_len)))

    out: list[tuple[int, float]] = []
    for idx_b, blk in enumerate(blocks):
        cs_upper, w_l2, w_abs, bias_free_ok = static_bounds[idx_b]
        tp_sz = int(getattr(getattr(getattr(blk, "attn", None), "qkv_proj", None), "tp_size", 1) or 1)
        if (
            xmod_stats is None
            or not bias_free_ok
            or (tp_sz > 1 and not cross_rank_synced)
            or not math.isfinite(cs_upper)
        ):
            out.append(_R110Entry(0, 0.0, 0))
            continue
        w_eff_inf, w_eff_l2, shift_l2, shift_l1 = xmod_stats[idx_b]
        if not (
            math.isfinite(w_eff_inf)
            and math.isfinite(w_eff_l2)
            and math.isfinite(shift_l2)
            and math.isfinite(shift_l1)
        ):
            out.append(_R110Entry(0, 0.0, 0))
            continue
        term_norm = min(sqrt_h * w_eff_inf * w_l2, sqrt_h * w_eff_l2 * w_abs)
        term_shift = min(shift_l2 * w_l2, shift_l1 * w_abs)
        v_upper = _R110_V_ROUND_FACTOR * (term_norm + term_shift)
        if not (math.isfinite(v_upper) and v_upper >= 0.0):
            out.append(_R110Entry(0, 0.0, 0))
            continue
        log_v = math.log(max(1.0, v_upper))
        pv_log_total = cs_upper + log_n + log_v + _R110_P_BF16_LOG
        safe_m1 = (
            cs_upper <= cs_m1
            and cs_upper <= _R110_EXP_UNDERFLOW_CAP
            and pv_log_total <= _R110_PV_LOG_CAP
        )

        def _try_safe_m2() -> _R110Entry | None:
            if not (cs_m2 > 0.0 and cs_upper <= cs_m2):
                return None
            if m2_shift_auto:
                raw_shift = max(0.0, cs_upper - cs_m1, pv_log_total - _R110_PV_LOG_CAP)
            else:
                if m2_shift_cfg is None:
                    return None
                raw_shift = m2_shift_cfg
            if not (math.isfinite(raw_shift) and 0.0 <= raw_shift <= 1000.0):
                return None
            shift_q = int(math.ceil(raw_shift * 1000.0))
            if not (0 <= shift_q <= 1000000):
                return None
            # P0-02-B FIX: Re-verify BOTH bounds on the exact FP32 shift executed by AscendC (single quantization!).
            exec_shift_f32 = float(_t.tensor(shift_q / 1000.0, dtype=_t.float32).item())
            if (
                math.isfinite(exec_shift_f32)
                and exec_shift_f32 >= 0.0
                and (pv_log_total - exec_shift_f32) <= _R110_PV_LOG_CAP
                and (cs_upper + exec_shift_f32) <= _R110_EXP_UNDERFLOW_CAP
            ):
                return _R110Entry(2, exec_shift_f32, shift_q)
            return None

        if mode_env == "1":
            out.append(_R110Entry(1, 0.0, 0) if safe_m1 else _R110Entry(0, 0.0, 0))
        elif mode_env == "2":
            m2_ent = _try_safe_m2()
            out.append(m2_ent if m2_ent is not None else _R110Entry(0, 0.0, 0))
        else:
            if safe_m1:
                out.append(_R110Entry(1, 0.0, 0))
            elif cs_m2 > cs_m1:
                m2_ent = _try_safe_m2()
                out.append(m2_ent if m2_ent is not None else _R110Entry(0, 0.0, 0))
            else:
                out.append(_R110Entry(0, 0.0, 0))
    return out


def _r110_encode_vote_vec(policy: list[tuple[int, float]]) -> tuple[int, list[int]]:
    """Encode per-layer (mode, trusted integer shift_q) into a consensus vote vector (zero second ceil)."""
    n = len(policy)
    modes: list[int] = []
    shifts_q: list[int] = []
    for entry in policy:
        m = int(entry[0])
        if isinstance(entry, _R110Entry):
            sq = int(entry.shift_q)
        elif m in (0, 1) and float(entry[1]) == 0.0:
            sq = 0
        else:
            m = 0
            sq = 0
        if m not in (0, 1, 2) or not (0 <= sq <= 1000000) or (m in (0, 1) and sq != 0):
            m = 0
            sq = 0
        modes.append(m)
        shifts_q.append(sq)
    return n, modes + [-m for m in modes] + shifts_q + [-sq for sq in shifts_q]


def _r110_decode_synced_vec(n: int, v: list[int]) -> list[tuple[int, float]]:
    """Materialize synced _R110Entry list and FP32 execution shifts from voted integer vector."""
    import torch as _t

    synced: list[tuple[int, float]] = []
    for i in range(n):
        m_min = v[i]
        m_max = -v[n + i]
        s_min = v[2 * n + i]
        s_max = -v[3 * n + i]
        if m_min == m_max and s_min == s_max and m_min in (0, 1, 2):
            exec_f32 = 0.0 if s_min == 0 else float(_t.tensor(s_min / 1000.0, dtype=_t.float32).item())
            synced.append(_R110Entry(m_min, exec_f32, s_min))
        else:
            synced.append(_R110Entry(0, 0.0, 0))
    return synced


def _sync_r110_layer_policy(policy: list[tuple[int, float]], cpu_group) -> list[tuple[int, float]]:
    """Cross-rank deterministic consensus on per-layer (mode, shift); uses integer shift_q (zero double-ceil)."""
    import torch as _t

    if not policy:
        return policy
    # Contract-2 FIX: Require trusted _R110Entry.shift_q for Mode 2 (zero second math.ceil).
    if cpu_group is None:
        safe_local: list[tuple[int, float]] = []
        for entry in policy:
            m = int(entry[0])
            if isinstance(entry, _R110Entry):
                sq = int(entry.shift_q)
                if m in (0, 1, 2) and 0 <= sq <= 1000000 and (m == 2 or sq == 0):
                    exec_f32 = 0.0 if sq == 0 else float(_t.tensor(sq / 1000.0, dtype=_t.float32).item())
                    safe_local.append(_R110Entry(m, exec_f32, sq))
                else:
                    safe_local.append(_R110Entry(0, 0.0, 0))
            elif m in (0, 1) and float(entry[1]) == 0.0:
                safe_local.append(_R110Entry(m, 0.0, 0))
            else:
                safe_local.append(_R110Entry(0, 0.0, 0))
        return safe_local
    n, vec = _r110_encode_vote_vec(policy)
    v = _vote(vec, cpu_group)
    return _r110_decode_synced_vec(n, v)

def _share_sp3_dp_pool_enabled():
    return os.environ.get("H3_SHARE_SP3_DP_POOL", "1") != "0"


def _trim_host_memory():
    gc.collect()
    if os.name == "posix":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def release_sp3_runners():
    """Release cached DiT runners and shared buffer pools."""
    _SP3_RUNNERS.clear()
    _DP_RUNNERS.clear()
    _SHARED_SP3_DP_POOLS.clear()
    _trim_host_memory()


def _resolve_adaln_stack(blocks, t_emb, k_adaln, device):
    import torch

    scratch = config.scope.get()
    cached = scratch.get("adaln_stack_cached") if scratch is not None else None
    want_shape = (len(blocks), 6, int(k_adaln), 5376)
    if (
        isinstance(cached, torch.Tensor)
        and cached.shape == want_shape
        and cached.dtype == torch.bfloat16
        and cached.device == device
    ):
        return cached
    return torch.stack([torch.stack(b.adaln_proj(t_emb), dim=0) for b in blocks], dim=0)


class _SharedSp3DpBF16Pool:
    """Non-concurrent Pure-BF16 activation & FA4 buffer pool shared by _SuperPipeB3BF16Runner & _HybridDpBF16Runner."""

    def __init__(self, hr, k_adaln, n_blocks, device, ops):
        import torch

        h = 5376
        self.hr = int(hr)
        self.k_adaln = int(k_adaln)
        self.n_blocks = int(n_blocks)
        self.device = device
        self.res_b_slab = ops.npu_format_cast(torch.zeros((2, self.hr, h), dtype=torch.bfloat16, device=device), 2)
        self.res_b = [self.res_b_slab[0], self.res_b_slab[1]]
        self.res_alt = [torch.empty((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(2)]
        self.adaln_buf = _alloc_tracked_adaln_buf((self.n_blocks, 6, self.k_adaln, h), torch.bfloat16, device)
        # 3 full-width BF16 activation buffers: [0..1] used by DP (2 imgs/Die), [0..2] used by SuperPipe B=3.
        self.h_bf16 = [torch.empty((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(3)]

        def _nd(t):
            return ops.npu_format_cast(t, 2)

        # Contiguous 2x 56H BNSD slab: fa_q and fa_k are zero-copy contiguous views of halves 0 and 1,
        # allowing Hybrid-DP mlp0 [cur_hr, 14336] to alias fa_qk_slab during Slots 8..10 with 0 extra HBM.
        # SuperPipe TP2 (28H) aliases [:, :28] / [:, 28:] as two 28H double-buffers with 0 extra HBM.
        # Contiguous 4x 56H BNSD slab: fa_q/fa_k/fa_v/fa_o are zero-copy strictly disjoint views during DiT,
        # and allow VAE ARM_E_QKV_FUSION (non-concurrent with DiT) to alias q/k/v and sw_full with 0 extra HBM!
        n_q = 56 * self.hr * 128
        self.fa_slab = _nd(torch.empty((4 * n_q,), dtype=torch.bfloat16, device=device))
        self.fa_qk_slab = self.fa_slab[: 2 * n_q]
        self.fa_q = self.fa_slab[:n_q].view(1, 56, self.hr, 128)
        self.fa_k = self.fa_slab[n_q : 2 * n_q].view(1, 56, self.hr, 128)
        self.fa_v = self.fa_slab[2 * n_q : 3 * n_q].view(1, 56, self.hr, 128)
        self.fa_o = self.fa_slab[3 * n_q : 4 * n_q].view(1, self.hr, 56, 128)
        self.fa_o.zero_()
        self.fa_workspace = None


def _detect_aiv_nblk(device) -> int:
    try:
        import torch

        vcores = int(getattr(torch.npu.get_device_properties(device), "vector_core_num", 40) or 40)
        return vcores if 1 <= vcores <= 64 else 40
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 40


def get_vae_alias_buffers(device, m_pad: int, batch: int, seq: int, dim: int, sw_half: int):
    """Borrow dead DiT shared-pool slabs for single-stream VAE ARM_E_QKV_FUSION (-1.72 GiB VAE peak HBM)."""
    if os.environ.get("H3_VAE_ALIAS_DIT_POOL", "0").strip() == "0":
        return None
    dev_idx = device.index if getattr(device, "index", None) is not None else 0
    best = None
    for (p_dev, p_hr), pool in _SHARED_SP3_DP_POOLS.items():
        if p_dev != dev_idx:
            continue
        fa_slab = getattr(pool, "fa_slab", None)
        res_b_slab = getattr(pool, "res_b_slab", None)
        if fa_slab is None or res_b_slab is None:
            continue
        if best is None or p_hr > best[0]:
            best = (p_hr, pool)
    if best is None:
        return None
    pool = best[1]
    need_h = int(m_pad) * int(dim)
    qkv_elems = int(batch) * int(seq) * 16 * 64
    need_fa = max(int(m_pad) * int(sw_half), 3 * qkv_elems)
    if int(pool.res_b_slab.numel()) < need_h or int(pool.fa_slab.numel()) < need_fa:
        return None
    h_full = pool.res_b_slab.view(-1)[:need_h].view(int(m_pad), int(dim))
    fa_flat = pool.fa_slab.view(-1)
    q_buf = fa_flat[0:qkv_elems].view(int(batch), int(seq), 16, 64)
    k_buf = fa_flat[qkv_elems : 2 * qkv_elems].view(int(batch), int(seq), 16, 64)
    v_buf = fa_flat[2 * qkv_elems : 3 * qkv_elems].view(int(batch), int(seq), 16, 64)
    sw_full = fa_flat[0 : int(m_pad) * int(sw_half)].view(int(m_pad), int(sw_half))
    return (pool, h_full, q_buf, k_buf, v_buf, sw_full)


def _prune_unused_shared_pools() -> None:
    live_keys = set()
    for runner in (*_DP_RUNNERS.values(), *_SP3_RUNNERS.values()):
        pool = getattr(runner, "_shared_pool", None)
        if pool is not None:
            dev_idx = pool.device.index if pool.device.index is not None else 0
            live_keys.add((dev_idx, int(pool.hr)))
    for k in tuple(_SHARED_SP3_DP_POOLS.keys()):
        if k not in live_keys:
            _SHARED_SP3_DP_POOLS.pop(k, None)


def _get_or_create_shared_pool(hr, k_adaln, n_blocks, device, ops, *, create=True):
    if not _share_sp3_dp_pool_enabled():
        return None
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, int(hr))
    pool = _SHARED_SP3_DP_POOLS.get(key)
    if pool is not None:
        return pool
    if not create:
        return None
    pool = _SharedSp3DpBF16Pool(hr, k_adaln, n_blocks, device, ops)
    _SHARED_SP3_DP_POOLS[key] = pool
    return pool


def _dp_capable(aiv):
    return (
        aiv is not None
        and hasattr(aiv, "mod_5376")
        and hasattr(aiv, "qkv_bnsd_bf16_scaled")
        and hasattr(aiv, "swiglu_bf16")
        and hasattr(aiv, "bf16_nz_interleave_n")
        and hasattr(aiv, "bf16_nz_cat_k")
    )


def has_adapter(module):
    return (
        hasattr(module, "lora_a_stacked")
        or hasattr(module, "lora_b_stacked")
        or bool(getattr(module, "_diffusion_lora_active_slices", ()))
    )


def model_vote(model, kw):
    """Agree before replacing the block iterator. ControlNet consumes every individual block index."""
    import torch
    import torch.distributed as dist
    from torch.nn.modules import module as hooks

    if not dist.is_initialized():
        return None
    supported, group = _cpu_group()
    if not supported or group is None or dist.get_world_size(group) != 2:
        return None
    cfg = config.current()
    pc = model.parallel_config
    safe = (
        cfg.sp_mod
        and cfg.dit_bf16_nz
        and not cfg.dit_w8a8
        and not cfg.dit_w8a8_skip_layers
        and cfg.fa_mode == "fa4_bf16"
        and config.scope.get() is not None
        and len(model.blocks) == 50
        and not torch.is_grad_enabled()
        and pc.tensor_parallel_size == 2
        and pc.sequence_parallel_size == pc.data_parallel_size == 1
        and not pc.use_hsdp
        and not model.arch.audio_enabled
        and model.controlnet is None
        and kw.get("control_rows") is None
        and kw.get("reference_kv_state") is None
        and getattr(model, "vdn_config", None) is None
        and not hooks._global_forward_hooks
        and not hooks._global_forward_pre_hooks
        and not any(m._forward_hooks or m._forward_pre_hooks or has_adapter(m) for m in model.modules())
    )
    return group if _vote([int(safe)], group)[0] else None


def _packed(block):
    for linear, row in (
        (block.attn.qkv_proj, False),
        (block.attn.out_proj, True),
        (block.mlp.fc1, False),
        (block.mlp.fc2, True),
    ):
        if (
            not is_packed_linear(linear)
            or linear.tp_size != 2
            or linear._h3_row_parallel != row
            or (row and not linear.reduce_results)
        ):
            return False
    return True


def _fa4_block_compatible(block, device):
    import torch

    attn = block.attn
    return (
        _packed(block)
        and attn.num_heads == 28
        and attn.num_kv_heads == 28
        and attn.head_dim == 128
        and attn.rot_dim == 96
        and abs(attn.softmax_scale - 128**-0.5) < 1e-6
        and attn.q_norm.variance_epsilon == attn.k_norm.variance_epsilon
        and all(
            w.shape == (128,) and w.is_contiguous() and w.device == device and w.dtype == torch.bfloat16
            for w in (attn.q_norm.weight, attn.k_norm.weight)
        )
    )


def _sp3_blocks_compatible(blocks, device):
    return len(blocks) == 50 and all(
        _fa4_block_compatible(b, device)
        and b.attn.vdn is None
        and b.attn.to_gate_compress is None
        and type(b.mlp.act_fn).__name__ == "SiluAndMul"
        and b.mlp.fc1._h3_out_features == 14336
        and b.mlp.fc2._h3_in_features == 7168
        and b.norm1.weight.device == device
        and b.norm2.weight.device == device
        for b in blocks
    )


def _dp_blocks_compatible(blocks, device):
    import torch

    if not _sp3_blocks_compatible(blocks, device):
        return False
    for b in blocks:
        linears = (b.attn.qkv_proj, b.attn.out_proj, b.mlp.fc1, b.mlp.fc2)
        for lin, (n_e, k_e), (kt_e, nt_e) in zip(linears, _TP2_NZ_SHAPES, _LOCAL_NZ_T_SHAPES, strict=True):
            w_nz = getattr(lin, "_h3_w_bf16_nz", None)
            if (
                w_nz is None
                or w_nz.device != device
                or w_nz.dtype != torch.bfloat16
                or tuple(w_nz.shape) != (kt_e, nt_e)
                or lin._h3_out_features != n_e
                or lin._h3_in_features != k_e
            ):
                return False
    return True


def _sp3_weight_signature(blocks):
    ptrs = []
    for b in blocks:
        ptrs.extend(
            (
                b.attn.qkv_proj._h3_w_bf16_nz.data_ptr(),
                b.attn.out_proj._h3_w_bf16_nz.data_ptr(),
                b.mlp.fc1._h3_w_bf16_nz.data_ptr(),
                b.mlp.fc2._h3_w_bf16_nz.data_ptr(),
                b.attn.q_norm.weight.data_ptr(),
                b.attn.k_norm.weight.data_ptr(),
                b.norm1.weight.data_ptr(),
                b.norm2.weight.data_ptr(),
            )
        )
    return tuple(ptrs)


def _aligned_rows(rows):
    return rows > 0 and rows % 2 == 0 and (rows // 2) % 16 == 0


@lru_cache(maxsize=8)
def _hcom_name(tp_group, tp_rank):
    """ProcessGroup objects hash by identity. Keep the group alive with its cached name."""
    import torch

    try:
        name = tp_group._get_backend(torch.device("npu")).get_hccl_comm_name(tp_rank)
    except (AttributeError, TypeError, RuntimeError, ValueError):
        return None
    return name if isinstance(name, str) and name.strip() else None


def _mc2_reduce_scatter_bf16(
    x_bf16, w_nz, ops, group, hcom, *, comm_turn=1, pre_exc: BaseException | None = None
):
    """Pure-BF16 matmul + ReduceScatter (hardware-fused MC2 when available, else matmul + RS)."""
    import torch
    import torch.distributed as dist

    if (
        pre_exc is None
        and x_bf16 is not None
        and False  # [V48_P0_7_STRICT_FP32_REDUCE] BF16 MC2 collective downgrade permanently disabled
        and config.current().mc2_rs
        and isinstance(hcom, str)
        and hcom
        and callable(getattr(ops, "npu_mm_reduce_scatter_base", None))
        and _aligned_rows(x_bf16.shape[0])
    ):
        return ops.npu_mm_reduce_scatter_base(
            x_bf16,
            w_nz,
            hcom,
            2,
            reduce_op="sum",
            comm_mode="aiv",
            comm_turn=comm_turn,
        )
    # P0-R4 / P0-3 FIX: Resolve gloo_grp FIRST and guard pre_exc + BF16 matmul + FP32 scratch + BF16 output BEFORE vote.
    gloo_grp = None
    try:
        ok_g, cg = _cpu_group()
        if ok_g and cg is not None:
            gloo_grp = cg
    except Exception:
        pass
    if gloo_grp is None:
        try:
            if group is not None and dist.get_backend(group) == "gloo":
                gloo_grp = group
        except Exception:
            pass
    full = None
    full_f32 = None
    half_f32 = None
    out_bf16 = None
    out_dtype = x_bf16.dtype if x_bf16 is not None else torch.bfloat16
    rs_ok = 1
    rs_exc: BaseException | None = None
    try:
        if pre_exc is not None:
            raise pre_exc
        full = torch.matmul(x_bf16, w_nz)
        out_dtype = full.dtype
        half_shape = (full.shape[0] // 2, full.shape[1])
        out_bf16 = full.new_empty(half_shape, dtype=out_dtype)
        if config.scope.get() is not None:
            full_f32 = scratch_tensor("rs_full_f32", full, tuple(full.shape), torch.float32)
            full_f32.copy_(full)
            half_f32 = scratch_tensor("rs_half_f32", full, half_shape, torch.float32)
        else:
            full_f32 = full.float()
            half_f32 = full_f32.new_empty(half_shape)
    except BaseException as exc:  # noqa: BLE001
        rs_ok = 0
        rs_exc = exc
        full = full_f32 = half_f32 = out_bf16 = None
    if gloo_grp is not None:
        if not bool(_vote([int(rs_ok)], gloo_grp)[0]):
            del full, full_f32, half_f32, out_bf16
            if rs_exc is not None:
                raise rs_exc
            raise RuntimeError("TP peer failed during BF16 matmul, FP32 scratch, or BF16 output prep")
    elif rs_exc is not None:
        del full, full_f32, half_f32, out_bf16
        raise rs_exc
    dist.reduce_scatter_tensor(half_f32, full_f32, group=group)
    del full
    post_ok = 1
    post_exc: BaseException | None = None
    try:
        out_bf16.copy_(half_f32)
    except BaseException as exc:  # noqa: BLE001
        post_ok = 0
        post_exc = exc
        out_bf16 = None
    if gloo_grp is not None:
        if not bool(_vote([int(post_ok)], gloo_grp)[0]):
            del out_bf16
            if post_exc is not None:
                raise post_exc
            raise RuntimeError("TP peer failed during post-ReduceScatter BF16 output copy")
    elif post_exc is not None:
        del out_bf16
        raise post_exc
    return out_bf16


def _alloc_temp_dp_bf16_nz(ops, device):
    """Allocate transient 770.7 MiB full-width BF16 FRACTAL_NZ workspace (freed before VAE)."""
    import torch

    torch.npu.config.allow_internal_format = True
    return tuple(
        ops.npu_format_cast(torch.empty((k, n), dtype=torch.bfloat16, device=device), 29)
        for k, n in _FULL_NZ_T_SHAPES
    )


def _alloc_dp_wave_ws(hr, ops, device, *, need_full_weights=True, need_mlp1=True, slab_cols=28672):
    """Allocate wave-level Hybrid-DP activation slabs (+ optional full-width NZ weights & mlp1)."""
    import torch

    if need_full_weights:
        wq_nz, wo_nz, wf1_nz, wf2_nz = _alloc_temp_dp_bf16_nz(ops, device)
    else:
        wq_nz = wo_nz = wf1_nz = wf2_nz = None
    slab_a = torch.empty((hr * slab_cols,), dtype=torch.bfloat16, device=device)
    slab_b = torch.empty((hr * slab_cols,), dtype=torch.bfloat16, device=device)
    mlp1 = torch.empty((hr, 14336), dtype=torch.bfloat16, device=device) if need_mlp1 else None
    return (wq_nz, wo_nz, wf1_nz, wf2_nz, slab_a, slab_b, mlp1)


def _alloc_sp3_wave_ws(hr, bsz, has_pool, device):
    """Allocate wave-level SuperPipe static out= activation slabs (freed before VAE)."""
    import torch

    slab0 = torch.empty((hr * 14336,), dtype=torch.bfloat16, device=device)
    slab1 = torch.empty((hr * 14336,), dtype=torch.bfloat16, device=device)
    extra_qkv = tuple(torch.empty((hr * 10752,), dtype=torch.bfloat16, device=device) for _ in range(max(0, bsz - 2)))
    extra_mlp_cnt = max(0, bsz - 3) if has_pool else bsz
    extra_mlp = tuple(torch.empty((hr, 7168), dtype=torch.bfloat16, device=device) for _ in range(extra_mlp_cnt))
    return (slab0, slab1, extra_qkv, extra_mlp)


def release_temp_workspaces(scratch=None):
    """Release wave-level DiT temporary workspaces so VAE sees full free HBM."""
    if scratch is None:
        scratch = config.scope.get()
    if scratch is not None:
        scratch.pop("dp_wave_ws", None)
        scratch.pop("sp3_wave_ws", None)


def _run_stack_bf16(blocks, hidden, t_emb, indices, rope, used, group, rank, hcom, fa4, aiv):
    """Pure-BF16 B=1 TP2 50L stack using lossless BF16-NZ GEMMs, 28H FA4-BF16, and BF16 MC2."""
    import torch
    import torch.distributed as dist
    import torch_npu as ops

    dev = hidden.device
    rows, width = hidden.shape
    pad = (-rows) % 32
    rows_pad = rows + pad
    half_rows = rows_pad // 2
    start, stop = rank * half_rows, (rank + 1) * half_rows
    real_start, real_stop = min(start, rows), min(stop, rows)
    take = real_stop - real_start

    # Resolve B1 Gloo consensus group upfront so EVERY allocation (init, R110, QKV/FA, FC1/SwiGLU,
    # mod_5376, and final 170.625 MiB output) terminates symmetrically before any collective.
    b1_gloo_grp = None
    try:
        ok_g, cg = _cpu_group()
        if ok_g and cg is not None:
            b1_gloo_grp = cg
    except Exception:
        pass
    if b1_gloo_grp is None:
        try:
            if group is not None and dist.get_backend(group) == "gloo":
                b1_gloo_grp = group
        except Exception:
            pass

    def _b1_sync_or_raise(ok_flag: int, exc_obj: BaseException | None, msg: str) -> None:
        if b1_gloo_grp is not None:
            if not bool(_vote([int(ok_flag)], b1_gloo_grp)[0]):
                if exc_obj is not None:
                    raise exc_obj
                raise RuntimeError(msg)
        elif exc_obj is not None:
            raise exc_obj

    def _nd(t):
        return ops.npu_format_cast(t, 2)

    residual = idx = bq = bk = bv = fa_o = plan = None
    b1_r110_ok = False
    b1_r72_qkv = False
    init_ok = 1
    init_exc: BaseException | None = None
    try:
        if take == half_rows:
            residual = hidden[start:stop].clone()
            idx = indices[start:stop].contiguous()
        else:
            residual = hidden.new_zeros((half_rows, width))
            idx = indices.new_zeros((half_rows,))
            if take > 0:
                residual[:take].copy_(hidden[real_start:real_stop])
                idx[:take].copy_(indices[real_start:real_stop])
        if pad and rope is not None:
            rope_pad = scratch_tensor("sp_rope", rope, (rows_pad, rope.shape[1]), rope.dtype)
            rope_pad[:rows].copy_(rope)
            rope_pad[rows:].zero_()
            rope = rope_pad

        bq = _nd(torch.empty((1, 28, rows_pad, 128), dtype=torch.bfloat16, device=dev))
        bk = _nd(torch.empty((1, 28, rows_pad, 128), dtype=torch.bfloat16, device=dev))
        bv = _nd(torch.empty((1, 28, rows_pad, 128), dtype=torch.bfloat16, device=dev))
        fa_o = _nd(torch.zeros((1, rows_pad, 28, 128), dtype=torch.bfloat16, device=dev))
        plan = fa4.Plan(bq, False)
        if used < rows_pad:
            plan.set_actual_seqlen(int(used))
        b1_r110_ok = (
            os.environ.get("H3_B1_R110_GATE", "1") != "0"
            and _r110_plan_supports_gate(plan)
        )
        b1_r72_qkv = (
            os.environ.get("H3_B1_R72_QKV", "1") != "0"
            and callable(getattr(plan, "run_with_gemm_qkv_post", None))
            and (256 <= rows_pad <= 32768)
            and (rows_pad % 16) == 0
            and (0 < int(used) <= rows_pad)
        )
        b1_r110_n = 0
        b1_r110_vec = None
        if b1_r110_ok:
            _, b1_cpu_grp = _cpu_group()
            b1_k = int(t_emb.shape[0]) if (t_emb is not None and t_emb.ndim >= 2) else 1
            b1_adaln = _resolve_adaln_stack(blocks, t_emb, b1_k, dev) if t_emb is not None else None
            b1_raw = _compute_r110_layer_policy(
                blocks, adaln_stack=b1_adaln, seq_len=int(used), cross_rank_synced=(b1_cpu_grp is not None)
            )
            if b1_raw and b1_cpu_grp is not None:
                b1_r110_n, b1_r110_vec = _r110_encode_vote_vec(b1_raw)
        else:
            b1_cpu_grp = None
            b1_raw = None
    except BaseException as exc:  # noqa: BLE001
        init_ok = 0
        init_exc = exc
        b1_cpu_grp = None
        b1_raw = None
        b1_r110_n = 0
        b1_r110_vec = None
    if b1_gloo_grp is not None:
        v_init = _vote([int(init_ok), int(b1_r110_vec is not None and b1_cpu_grp is not None)], b1_gloo_grp)
        if not v_init[0]:
            if init_exc is not None:
                raise init_exc
            raise RuntimeError("B1 TP peer failed during initial FA/buffer/R110 setup")
        run_b1_r110_vote = bool(v_init[1])
    else:
        if init_exc is not None:
            raise init_exc
        run_b1_r110_vote = False

    try:
        # P0-2 FIX: Perform ONLY the R110 collective vote outside p0_ok; materialize _R110Entry / FP32 shift
        # list INSIDE p0_ok so post-vote allocation/construction failure aborts both ranks symmetrically!
        b1_r110_voted = _vote(b1_r110_vec, b1_cpu_grp) if run_b1_r110_vote else None

        p0_ok = 1
        p0_exc: BaseException | None = None
        b1_r110_policy = None
        idx_i64 = res_alt = h_sh = ag_bf16 = None
        b1_r118_on, b1_r118_all, b1_r118_cs, b1_r118_fm0 = (False, False, 75.0, False)
        b1_cert = None
        try:
            if b1_r72_qkv:
                b1_r118_on, b1_r118_all, b1_r118_cs, b1_r118_fm0 = _r118_cfg(fa4, plan)
                if b1_r118_on:
                    b1_cert = fa4.R118Cert(bq)
            if b1_r110_ok and b1_raw is not None:
                if b1_r110_voted is not None:
                    b1_r110_policy = _r110_decode_synced_vec(b1_r110_n, b1_r110_voted)
                elif b1_cpu_grp is None:
                    b1_r110_policy = _sync_r110_layer_policy(b1_raw, None)
            idx_i64 = idx if idx.dtype == torch.int64 else idx.to(torch.int64)
            res_alt = scratch_tensor("sp_res_alt", residual, (half_rows, width), torch.bfloat16)
            h_sh = scratch_tensor("sp_h_sh", residual, (half_rows, width), torch.bfloat16)
            ag_bf16 = scratch_tensor("ag_bf16", hidden, (rows_pad, width), torch.bfloat16)
            shift1, scale1, gate1, shift2, scale2, gate2 = blocks[0].adaln_proj(t_emb)
            norm0 = blocks[0].norm1
            aiv.mod_5376(
                res_alt, h_sh, residual, gate1, residual, norm0.weight, shift1, scale1, idx_i64,
                float(norm0.variance_epsilon), 1,
            )
        except BaseException as exc:  # noqa: BLE001
            p0_ok = 0
            p0_exc = exc
        _b1_sync_or_raise(p0_ok, p0_exc, "B1 TP peer failed before initial AllGather")
        dist.all_gather_into_tensor(ag_bf16, h_sh, group=group)

        for i, block in enumerate(blocks):
            attn = block.attn
            attn_pre_exc: BaseException | None = None
            fa_o_2d = None
            try:
                b1_m, b1_s = b1_r110_policy[i] if b1_r110_policy is not None else (0, 0.0)
                use_b1_cert = b1_r118_on and (not b1_r118_fm0) and (b1_r118_all or b1_m == 0)
                if b1_r72_qkv:
                    if use_b1_cert:
                        plan.run_with_gemm_qkv_post(
                            bq, bk, bv, ag_bf16, attn.qkv_proj._h3_w_bf16_nz, attn.qkv_proj._h3_w_bf16_nz,
                            rope, attn.q_norm.weight, attn.k_norm.weight,
                            int(used), rows_pad, float(attn.q_norm.variance_epsilon), _Q_SCALE_128,
                            0, 0, True, b1_cert,
                        )
                    else:
                        plan.run_with_gemm_qkv_post(
                            bq, bk, bv, ag_bf16, attn.qkv_proj._h3_w_bf16_nz, attn.qkv_proj._h3_w_bf16_nz,
                            rope, attn.q_norm.weight, attn.k_norm.weight,
                            int(used), rows_pad, float(attn.q_norm.variance_epsilon), _Q_SCALE_128,
                            0, 0, True,
                        )
                else:
                    qkv = torch.matmul(ag_bf16, attn.qkv_proj._h3_w_bf16_nz)
                    aiv.qkv_bnsd_bf16_scaled(
                        qkv, rope, attn.q_norm.weight, attn.k_norm.weight, bq, bk, bv,
                        int(used), rows_pad, float(attn.q_norm.variance_epsilon), _Q_SCALE_128,
                    )
                    del qkv
                if use_b1_cert:
                    plan.run_certified(bq, bk, bv, fa_o, 1.0, b1_cert, b1_r118_cs, b1_r118_fm0)
                elif b1_r110_policy is not None:
                    plan.run(bq, bk, bv, fa_o, 1.0, b1_m, b1_s)
                else:
                    plan.run(bq, bk, bv, fa_o, 1.0)
                fa_o_2d = fa_o.view(rows_pad, 3584)
            except BaseException as exc:  # noqa: BLE001
                attn_pre_exc = exc
                fa_o_2d = None
            attn_half = _mc2_reduce_scatter_bf16(
                fa_o_2d, attn.out_proj._h3_w_bf16_nz, ops, group, hcom, comm_turn=1, pre_exc=attn_pre_exc
            )
            ag1_ok = 1
            ag1_exc: BaseException | None = None
            try:
                aiv.mod_5376(
                    res_alt, h_sh, residual, gate1, attn_half, block.norm2.weight, shift2, scale2, idx_i64,
                    float(block.norm2.variance_epsilon), 0,
                )
                residual, res_alt = res_alt, residual
            except BaseException as exc:  # noqa: BLE001
                ag1_ok = 0
                ag1_exc = exc
            del attn_half
            _b1_sync_or_raise(ag1_ok, ag1_exc, "B1 TP peer failed before MLP AllGather")
            dist.all_gather_into_tensor(ag_bf16, h_sh, group=group)

            mlp_pre_exc: BaseException | None = None
            act = None
            try:
                fc1_out = torch.matmul(ag_bf16, block.mlp.fc1._h3_w_bf16_nz)
                act = ops.npu_swiglu(fc1_out, dim=-1)
                del fc1_out
            except BaseException as exc:  # noqa: BLE001
                mlp_pre_exc = exc
                act = None
            mlp_half = _mc2_reduce_scatter_bf16(
                act, block.mlp.fc2._h3_w_bf16_nz, ops, group, hcom, comm_turn=1, pre_exc=mlp_pre_exc
            )
            del act

            if i + 1 < len(blocks):
                ag2_ok = 1
                ag2_exc: BaseException | None = None
                try:
                    nxt = blocks[i + 1]
                    prev_gate = gate2
                    shift1, scale1, gate1, shift2, scale2, gate2 = nxt.adaln_proj(t_emb)
                    aiv.mod_5376(
                        res_alt, h_sh, residual, prev_gate, mlp_half, nxt.norm1.weight, shift1, scale1, idx_i64,
                        float(nxt.norm1.variance_epsilon), 0,
                    )
                    residual, res_alt = res_alt, residual
                except BaseException as exc:  # noqa: BLE001
                    ag2_ok = 0
                    ag2_exc = exc
                del mlp_half
                _b1_sync_or_raise(ag2_ok, ag2_exc, "B1 TP peer failed before next-layer AllGather")
                dist.all_gather_into_tensor(ag_bf16, h_sh, group=group)
            else:
                fin_ok = 1
                fin_exc: BaseException | None = None
                out = None
                res_c = None
                try:
                    aiv.mod_5376(
                        res_alt, res_alt, residual, gate2, mlp_half, residual, gate2, gate2, idx_i64, 1e-6, 2
                    )
                    residual, res_alt = res_alt, residual
                    out = hidden.new_empty((rows_pad, width))
                    res_c = residual.contiguous()
                except BaseException as exc:  # noqa: BLE001
                    fin_ok = 0
                    fin_exc = exc
                    out = res_c = None
                del mlp_half
                _b1_sync_or_raise(fin_ok, fin_exc, "B1 TP peer failed before final AllGather")
                dist.all_gather_into_tensor(out, res_c, group=group)
                del res_c
                return out[:rows] if pad else out

        # Empty-blocks fallback (defensive): guard final AllGather allocation symmetrically too.
        fin_ok = 1
        fin_exc = None
        out = None
        res_c = None
        try:
            out = hidden.new_empty((rows_pad, width))
            res_c = residual.contiguous()
        except BaseException as exc:  # noqa: BLE001
            fin_ok = 0
            fin_exc = exc
            out = res_c = None
        _b1_sync_or_raise(fin_ok, fin_exc, "B1 TP peer failed before final AllGather")
        dist.all_gather_into_tensor(out, res_c, group=group)
        del res_c
        return out[:rows] if pad else out
    finally:
        del plan, bq, bk, bv, fa_o


class _SuperPipeB3BF16Runner:
    """Unified 50-layer Pure-BF16 B=2..5 TP2 SuperPipe with lossless BF16-NZ GEMMs, 28H FA4-BF16 & BF16 MC2.

    Each image is row-sharded [cur_hr/2, 5376] per Die (exact parity with B=1), reusing one shared
    buffer pool across B=2..max_bsz and dynamic active row counts cur_hr <= hr with zero extra weight HBM.
    Direct-write P2P AllGather overlaps behind Pure-Cube qkv/fc1 GEMMs and never overlaps MC2 ReduceScatter.
    """

    def __init__(
        self, blocks, hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv, *, max_bsz=3, use_shared_pool=False
    ):
        import torch
        import torch_npu as ops

        self.blocks = blocks
        self.hr = int(hr)
        self.half_hr = self.hr // 2
        self.max_bsz = max(3, min(5, int(max_bsz)))
        self.k_adaln = int(k_adaln)
        self.device = device
        self.tp_group = tp_group
        self.cpu_group = cpu_group
        self.rank = int(rank)
        self.peer = 1 - self.rank
        self.hcom = None
        self.fa4 = fa4
        self.aiv = aiv
        self._full_aiv_nblk = 40
        self.weight_sig = None
        self._last_used = [self.hr] * self.max_bsz
        self._last_rope_sig = None
        self._last_rope_ref = None
        self._last_idx_sig = None
        self._last_idx_ref = None
        self._shared_pool = None
        self._use_shared_pool = bool(use_shared_pool)
        self.plans = []
        pool = None
        pool_ws_set = False
        t0 = time.monotonic()
        init_ok = 1
        init_exc: BaseException | None = None
        # P0-C FIX: Guard ALL SP3 runner initialization (hcom, streams, events, shared pool, buffers,
        # FA4 plans, sync, active HR bind) under a single symmetric consensus vote BEFORE returning!
        try:
            self.hcom = _hcom_name(tp_group, self.rank)
            self._full_aiv_nblk = _detect_aiv_nblk(device)
            self.weight_sig = _sp3_weight_signature(blocks)
            torch.npu.config.allow_internal_format = True
            h = 5376
            hh = self.half_hr
            mb = self.max_bsz
            self.work_s = torch.npu.Stream(device=device)
            self.q_s = torch.npu.Stream(device=device)
            self.c_s = torch.npu.Stream(device=device)
            self.evs = {
                "in": torch.npu.Event(enable_timing=False),
                "out": torch.npu.Event(enable_timing=False),
                "o0": torch.npu.Event(enable_timing=False),
                "q": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
                "a": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
                "c": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
                "ag": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
                "f": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
                "sw": [torch.npu.Event(enable_timing=False) for _ in range(mb)],
            }

            pool = _get_or_create_shared_pool(self.hr, self.k_adaln, len(blocks), device, ops, create=use_shared_pool)
            self._shared_pool = pool
            self.idx_b = [torch.zeros((hh,), dtype=torch.int64, device=device) for _ in range(mb)]
            self.rope = [torch.zeros((self.hr, 96), dtype=torch.bfloat16, device=device) for _ in range(mb)]

            def _nd(t):
                return ops.npu_format_cast(t, 2)

            if pool is not None:
                res_b_pool = [pool.res_b[0][:hh], pool.res_b[0][hh:], pool.res_b[1][:hh], pool.res_b[1][hh:]]
                res_alt_pool = [pool.res_alt[0][:hh], pool.res_alt[0][hh:], pool.res_alt[1][:hh], pool.res_alt[1][hh:]]
                self.res_b = [
                    res_b_pool[j] if j < 4 else torch.zeros((hh, h), dtype=torch.bfloat16, device=device)
                    for j in range(mb)
                ]
                self.res_alt = [
                    res_alt_pool[j] if j < 4 else torch.empty((hh, h), dtype=torch.bfloat16, device=device)
                    for j in range(mb)
                ]
                self.adaln_buf = (
                    pool.adaln_buf
                    if (pool.k_adaln == self.k_adaln and pool.n_blocks == len(blocks))
                    else _alloc_tracked_adaln_buf((len(blocks), 6, self.k_adaln, h), torch.bfloat16, device)
                )
                self.h_bf16 = [
                    pool.h_bf16[j] if j < 3 else torch.empty((self.hr, h), dtype=torch.bfloat16, device=device)
                    for j in range(mb)
                ]
                # Two 28H BNSD/BSND slots aliased cleanly inside the 56H shared pool (0 extra HBM).
                self.fa_slots = (
                    (
                        pool.fa_q[:, :28],
                        pool.fa_k[:, :28],
                        pool.fa_v[:, :28],
                        pool.fa_o.view(-1)[: self.hr * 3584].view(1, self.hr, 28, 128),
                    ),
                    (
                        pool.fa_q[:, 28:],
                        pool.fa_k[:, 28:],
                        pool.fa_v[:, 28:],
                        pool.fa_o.view(-1)[self.hr * 3584 :].view(1, self.hr, 28, 128),
                    ),
                )
            else:
                self.res_b = [torch.zeros((hh, h), dtype=torch.bfloat16, device=device) for _ in range(mb)]
                self.res_alt = [torch.empty((hh, h), dtype=torch.bfloat16, device=device) for _ in range(mb)]
                self.adaln_buf = _alloc_tracked_adaln_buf((len(blocks), 6, self.k_adaln, h), torch.bfloat16, device)
                self.h_bf16 = [torch.empty((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(mb)]
                self.fa_slots = tuple(
                    (
                        _nd(torch.empty((1, 28, self.hr, 128), dtype=torch.bfloat16, device=device)),
                        _nd(torch.empty((1, 28, self.hr, 128), dtype=torch.bfloat16, device=device)),
                        _nd(torch.empty((1, 28, self.hr, 128), dtype=torch.bfloat16, device=device)),
                        _nd(torch.zeros((1, self.hr, 28, 128), dtype=torch.bfloat16, device=device)),
                    )
                    for _ in range(2)
                )

            t0 = time.monotonic()
            with torch.npu.stream(self.work_s):
                q_ref = self.fa_slots[0][0]
                if pool is not None and pool.fa_workspace is not None:
                    p0 = fa4.Plan(q_ref, False, pool.fa_workspace)
                else:
                    p0 = fa4.Plan(q_ref, False)
                self.plans = [p0, *[fa4.Plan(q_ref, False, p0.workspace) for _ in range(mb - 1)]]
            self.work_s.synchronize()
            if pool is not None and pool.fa_workspace is None:
                pool.fa_workspace = p0.workspace
                pool_ws_set = True
            self._bind_active_hr(self.hr)
        except BaseException as exc:  # noqa: BLE001
            init_ok = 0
            init_exc = exc
        if cpu_group is not None:
            v_init = _vote([int(init_ok), int(self.hcom is not None)], cpu_group)
            if not v_init[0]:
                if pool_ws_set and pool is not None:
                    pool.fa_workspace = None
                self._shared_pool = None
                self.res_b = self.res_alt = self.h_bf16 = self.fa_slots = None
                self.adaln_buf = None
                self.plans = []
                _prune_unused_shared_pools()
                if init_exc is not None:
                    raise init_exc
                raise RuntimeError("SuperPipe-MC2 peer failed during __init__")
            if not v_init[1]:
                self.hcom = None
        elif init_exc is not None:
            if pool_ws_set and pool is not None:
                pool.fa_workspace = None
            self._shared_pool = None
            self.res_b = self.res_alt = self.h_bf16 = self.fa_slots = None
            self.adaln_buf = None
            self.plans = []
            _prune_unused_shared_pools()
            raise init_exc
        _trim_host_memory()
        _safe_log(
            f"rank={self.rank} Initialized 50L Pure-BF16 SuperPipe-MC2 (max_bsz={self.max_bsz}, HR={self.hr}, "
            f"K={self.k_adaln}, shared_pool={int(pool is not None)}) in {time.monotonic() - t0:.2f}s"
        )

    def _bind_active_hr(self, cur_hr):
        cur_hr = int(cur_hr)
        cur_hh = cur_hr // 2
        self._cur_hr = cur_hr
        self._cur_hh = cur_hh
        r0, r1 = self.rank * cur_hh, (self.rank + 1) * cur_hh
        p0, p1 = self.peer * cur_hh, (self.peer + 1) * cur_hh
        self._res_b_cur = [self.res_b[j][:cur_hh] for j in range(self.max_bsz)]
        self._res_alt_cur = [self.res_alt[j][:cur_hh] for j in range(self.max_bsz)]
        self._idx_b_cur = [self.idx_b[j][:cur_hh] for j in range(self.max_bsz)]
        self._rope_cur = [self.rope[j][:cur_hr] for j in range(self.max_bsz)]
        self._h_cur = [self.h_bf16[j][:cur_hr] for j in range(self.max_bsz)]
        self._h_local = [self.h_bf16[j][r0:r1] for j in range(self.max_bsz)]
        self._h_peer = [self.h_bf16[j][p0:p1] for j in range(self.max_bsz)]

    def _p2p_ag(self, j):
        import torch.distributed as dist

        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, self._h_local[j], self.peer, group=self.tp_group),
                dist.P2POp(dist.irecv, self._h_peer[j], self.peer, group=self.tp_group),
            ]
        )
        for req in reqs:
            req.wait()

    def _run_body(self, bsz, used_vals, sp3_ws):
        import torch
        import torch_npu as ops

        aiv = self.aiv
        blocks = self.blocks
        n_layers = len(blocks)
        work_s, q_s, c_s = self.work_s, self.q_s, self.c_s
        ev = self.evs
        adaln = self.adaln_buf
        cur_hr = self._cur_hr
        r_cur = [self._res_b_cur[j] for j in range(bsz)]
        r_alt = [self._res_alt_cur[j] for j in range(bsz)]
        idx_b = self._idx_b_cur
        rope_cur = self._rope_cur
        h_cur = self._h_cur
        h_loc = self._h_local
        s0_q, s0_k, s0_v, s0_o = self.fa_slots[0]
        s1_q, s1_k, s1_v, s1_o = self.fa_slots[1]
        s0_o_2d = s0_o[:, :cur_hr].view(cur_hr, 3584)
        s1_o_2d = s1_o[:, :cur_hr].view(cur_hr, 3584)
        slab0, slab1, extra_qkv, extra_mlp = sp3_ws
        qkv_bufs = [
            slab0[: cur_hr * 10752].view(cur_hr, 10752),
            slab1[: cur_hr * 10752].view(cur_hr, 10752),
            *(t[: cur_hr * 10752].view(cur_hr, 10752) for t in extra_qkv),
        ]
        fc1_bufs = (
            slab0[: cur_hr * 14336].view(cur_hr, 14336),
            slab1[: cur_hr * 14336].view(cur_hr, 14336),
        )
        if self._shared_pool is not None:
            pool = self._shared_pool
            mlp_pool = (
                pool.fa_q.view(-1)[: cur_hr * 7168].view(cur_hr, 7168),
                pool.fa_k.view(-1)[: cur_hr * 7168].view(cur_hr, 7168),
                pool.fa_v.view(-1)[: cur_hr * 7168].view(cur_hr, 7168),
            )
            mlp_bufs = [*mlp_pool[: min(bsz, 3)], *(t[:cur_hr] for t in extra_mlp[: max(0, bsz - 3)])]
        else:
            mlp_bufs = [t[:cur_hr] for t in extra_mlp[:bsz]]

        # Layer 0 prologue: mod1(mode=1), kicking P2P AG(0) on c_s right after mod(0) behind mod(1..bsz-1).
        b0 = blocks[0]
        eps0 = float(b0.norm1.variance_epsilon)
        for j in range(bsz):
            aiv.mod_5376(
                r_alt[j], h_loc[j], r_cur[j], adaln[0, 2], r_cur[j],
                b0.norm1.weight, adaln[0, 0], adaln[0, 1], idx_b[j], eps0, 1,
            )
            ev["c"][j].record(work_s)
            if j == 0:
                c_s.wait_event(ev["c"][0])
                with torch.npu.stream(c_s):
                    self._p2p_ag(0)
                    ev["ag"][0].record(c_s)

        use_cosched = (
            callable(getattr(self.plans[0], "run_with_gemm", None))
            and os.environ.get("H3_FA4_COSCHED", "1") != "0"
            and cur_hr >= 12288
            and (self.hr <= 32768)
            and (cur_hr % 16) == 0
        )
        use_gemm2 = (
            callable(getattr(self.plans[0], "run_with_gemm", None))
            and os.environ.get("H3_CATLASS_GEMM", "1") != "0"
            and (self.hr <= 32768)
            and (cur_hr % 16) == 0
        )
        cur_hh = self._cur_hh
        b3_fc1_req = int(os.environ.get("H3_B3_FC1_ROWS", "7168"))
        m_b3_fc1 = min(cur_hh, max(128, (b3_fc1_req // 128) * 128))
        do_b3_fc1 = (
            use_cosched
            and bsz >= 3
            and os.environ.get("H3_B3_FC1_COSCHED", "1") != "0"
            and cur_hh >= 1024
            and (cur_hr - m_b3_fc1) >= 128
            and ((cur_hr - m_b3_fc1) % 16) == 0
        )

        def _mm28(a, b, out):
            if use_gemm2 and a.shape[0] >= 16 and (a.shape[0] % 16) == 0:
                self.plans[0].run_with_gemm(s0_q, s0_k, s0_v, s0_o, 1.0, a, b, out, 2)
            else:
                torch.mm(a, b, out=out)

        for i in range(n_layers):
            blk = blocks[i]
            attn = blk.attn
            eps_qk = float(attn.q_norm.variance_epsilon)
            eps_n2 = float(blk.norm2.variance_epsilon)
            wq_nz = attn.qkv_proj._h3_w_bf16_nz
            wo_nz = attn.out_proj._h3_w_bf16_nz
            wf1_nz = blk.mlp.fc1._h3_w_bf16_nz
            wf2_nz = blk.mlp.fc2._h3_w_bf16_nz

            if use_cosched and bsz >= 2:
                # Stage A (co-sched): run qkv[0] via CATLASS mode=2 while P2P AG(1..bsz-1) overlap on c_s,
                # then co-schedule qkv[j+1] directly inside 28H FA4(j) in Stage B (0 extra HBM!).
                for j_ag in range(1, bsz):
                    c_s.wait_event(ev["c"][j_ag])
                    with torch.npu.stream(c_s):
                        self._p2p_ag(j_ag)
                        ev["ag"][j_ag].record(c_s)
                work_s.wait_event(ev["ag"][0])
                _mm28(h_cur[0], wq_nz, qkv_bufs[0])
                ev["q"][0].record(work_s)
                q_s.wait_event(ev["q"][0])
                with torch.npu.stream(q_s):
                    aiv.qkv_bnsd_bf16_scaled(
                        qkv_bufs[0], rope_cur[0], attn.q_norm.weight, attn.k_norm.weight,
                        s0_q, s0_k, s0_v, used_vals[0], self.hr, eps_qk, _Q_SCALE_128,
                    )
                    ev["a"][0].record(q_s)

                # Stage B (co-sched): 28H FA4(j) + qkv[j+1] in one CV kernel, followed by out_proj(j) MC2 RS
                # overlapping qkv_bnsd(j+1 -> slot((j+1)&1)) on q_s. When do_b3_fc1 is active (bsz>=3), compute
                # image 0's local mod2 on q_s behind Out1 MC2 RS and co-schedule its local FC1 slice into the
                # final 28H FA4(bsz-1) with zero extra HBM and 0-ULP bit-identical results on both ranks.
                attn_half = [None] * bsz
                for j in range(bsz):
                    sq, sk, sv, so = self.fa_slots[j & 1]
                    so_2d = s0_o_2d if (j & 1) == 0 else s1_o_2d
                    work_s.wait_event(ev["a"][j])
                    if j + 1 < bsz:
                        work_s.wait_event(ev["ag"][j + 1])
                        self.plans[j].run_with_gemm(
                            sq, sk, sv, so, 1.0, h_cur[j + 1], wq_nz, qkv_bufs[j + 1], 1,
                        )
                        ev["q"][j + 1].record(work_s)
                        q_s.wait_event(ev["q"][j + 1])
                        nq, nk, nv, _ = self.fa_slots[(j + 1) & 1]
                        with torch.npu.stream(q_s):
                            aiv.qkv_bnsd_bf16_scaled(
                                qkv_bufs[j + 1], rope_cur[j + 1], attn.q_norm.weight, attn.k_norm.weight,
                                nq, nk, nv, used_vals[j + 1], self.hr, eps_qk, _Q_SCALE_128,
                            )
                            ev["a"][j + 1].record(q_s)
                            if do_b3_fc1 and j == bsz - 2:
                                q_s.wait_event(ev["o0"])
                                aiv.mod_5376(
                                    r_alt[0], h_loc[0], r_cur[0], adaln[i, 2], attn_half[0],
                                    blk.norm2.weight, adaln[i, 3], adaln[i, 4], idx_b[0], eps_n2, 0,
                                )
                                ev["c"][0].record(q_s)
                        if do_b3_fc1 and j == bsz - 2:
                            r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    elif do_b3_fc1:
                        work_s.wait_event(ev["c"][0])
                        attn_half[0] = None
                        if self.rank == 0:
                            h_co = h_cur[0][:m_b3_fc1]
                            fc1_co = fc1_bufs[0][:m_b3_fc1]
                        else:
                            h_co = h_cur[0][cur_hr - m_b3_fc1 :]
                            fc1_co = fc1_bufs[0][cur_hr - m_b3_fc1 :]
                        self.plans[j].run_with_gemm(sq, sk, sv, so, 1.0, h_co, wf1_nz, fc1_co, 1)
                    else:
                        self.plans[j].run(sq, sk, sv, so, 1.0)
                    attn_half[j] = _mc2_reduce_scatter_bf16(so_2d, wo_nz, ops, self.tp_group, self.hcom, comm_turn=1)
                    if do_b3_fc1 and j == 0:
                        ev["o0"].record(work_s)
            else:
                # Stage A: Back-to-back static out= QKV BF16-NZ GEMMs (HOT L2 wq_nz) overlapping P2P AG(1..bsz-1)
                # on c_s and qkv_bnsd(0 -> slot0, 1 -> slot1) on q_s.
                for j in range(bsz):
                    if j + 1 < bsz:
                        c_s.wait_event(ev["c"][j + 1])
                        with torch.npu.stream(c_s):
                            self._p2p_ag(j + 1)
                            ev["ag"][j + 1].record(c_s)
                    work_s.wait_event(ev["ag"][j])
                    _mm28(h_cur[j], wq_nz, qkv_bufs[j])
                    if j < 2:
                        ev["q"][j].record(work_s)
                        q_s.wait_event(ev["q"][j])
                        sq, sk, sv = (s0_q, s0_k, s0_v) if j == 0 else (s1_q, s1_k, s1_v)
                        with torch.npu.stream(q_s):
                            aiv.qkv_bnsd_bf16_scaled(
                                qkv_bufs[j], rope_cur[j], attn.q_norm.weight, attn.k_norm.weight,
                                sq, sk, sv, used_vals[j], self.hr, eps_qk, _Q_SCALE_128,
                            )
                            ev["a"][j].record(q_s)

                # Stage B: 28H FA4-BF16 + out_proj BF16 MC2 RS, overlapping qkv_bnsd(j+2) -> slot(j&1) on q_s
                # immediately after FA4(j) finishes reading that slot (0 stall for B>=3).
                attn_half = [None] * bsz
                for j in range(bsz):
                    sq, sk, sv, so = self.fa_slots[j & 1]
                    so_2d = s0_o_2d if (j & 1) == 0 else s1_o_2d
                    work_s.wait_event(ev["a"][j])
                    self.plans[j].run(sq, sk, sv, so, 1.0)
                    if j + 2 < bsz:
                        ev["q"][j + 2].record(work_s)
                        q_s.wait_event(ev["q"][j + 2])
                        with torch.npu.stream(q_s):
                            aiv.qkv_bnsd_bf16_scaled(
                                qkv_bufs[j + 2], rope_cur[j + 2], attn.q_norm.weight, attn.k_norm.weight,
                                sq, sk, sv, used_vals[j + 2], self.hr, eps_qk, _Q_SCALE_128,
                            )
                            ev["a"][j + 2].record(q_s)
                    attn_half[j] = _mc2_reduce_scatter_bf16(so_2d, wo_nz, ops, self.tp_group, self.hcom, comm_turn=1)

            # Stage C: mod2 (kick P2P AG(0) right after mod(0)) + back-to-back static out= FC1 BF16-NZ GEMMs
            # overlapped with zero-alloc aiv.swiglu_bf16 on q_s (zero recordStream leaks).
            if do_b3_fc1:
                # Serialize c_s P2P AG(0) strictly AFTER Out(bsz-1) MC2 RS on work_s (same tp_group HCCL comm!).
                ev["o0"].record(work_s)
                c_s.wait_event(ev["o0"])
                c_s.wait_event(ev["c"][0])
                with torch.npu.stream(c_s):
                    self._p2p_ag(0)
                    ev["ag"][0].record(c_s)
            for j in range(1 if do_b3_fc1 else 0, bsz):
                aiv.mod_5376(
                    r_alt[j], h_loc[j], r_cur[j], adaln[i, 2], attn_half[j],
                    blk.norm2.weight, adaln[i, 3], adaln[i, 4], idx_b[j], eps_n2, 0,
                )
                r_cur[j], r_alt[j] = r_alt[j], r_cur[j]
                attn_half[j] = None
                ev["c"][j].record(work_s)
                if j == 0:
                    c_s.wait_event(ev["c"][0])
                    with torch.npu.stream(c_s):
                        self._p2p_ag(0)
                        ev["ag"][0].record(c_s)

            for j in range(bsz):
                if j + 1 < bsz:
                    c_s.wait_event(ev["c"][j + 1])
                    with torch.npu.stream(c_s):
                        self._p2p_ag(j + 1)
                        ev["ag"][j + 1].record(c_s)
                if j >= 2:
                    work_s.wait_event(ev["sw"][j - 2])
                work_s.wait_event(ev["ag"][j])
                fc1_j = fc1_bufs[j & 1]
                if j == 0 and do_b3_fc1:
                    if self.rank == 0:
                        _mm28(h_cur[0][m_b3_fc1:], wf1_nz, fc1_j[m_b3_fc1:])
                    else:
                        _mm28(h_cur[0][: cur_hr - m_b3_fc1], wf1_nz, fc1_j[: cur_hr - m_b3_fc1])
                else:
                    _mm28(h_cur[j], wf1_nz, fc1_j)
                ev["f"][j].record(work_s)
                q_s.wait_event(ev["f"][j])
                with torch.npu.stream(q_s):
                    aiv.swiglu_bf16(fc1_j, mlp_bufs[j])
                    ev["sw"][j].record(q_s)

            # Stage D: Back-to-back FC2 BF16 MC2 ReduceScatter (HOT L2 wf2_nz, zero c_s contention).
            mlp_half = [None] * bsz
            for j in range(bsz):
                work_s.wait_event(ev["sw"][j])
                mlp_half[j] = _mc2_reduce_scatter_bf16(mlp_bufs[j], wf2_nz, ops, self.tp_group, self.hcom, comm_turn=1)

            # Stage E: mod1 for next layer (kick P2P AG(0) right after mod(0)), or final residual add mode=2.
            if i + 1 < n_layers:
                nxt = blocks[i + 1]
                eps_n1 = float(nxt.norm1.variance_epsilon)
                for j in range(bsz):
                    aiv.mod_5376(
                        r_alt[j], h_loc[j], r_cur[j], adaln[i, 5], mlp_half[j],
                        nxt.norm1.weight, adaln[i + 1, 0], adaln[i + 1, 1], idx_b[j], eps_n1, 0,
                    )
                    r_cur[j], r_alt[j] = r_alt[j], r_cur[j]
                    mlp_half[j] = None
                    ev["c"][j].record(work_s)
                    if j == 0:
                        c_s.wait_event(ev["c"][0])
                        with torch.npu.stream(c_s):
                            self._p2p_ag(0)
                            ev["ag"][0].record(c_s)
            else:
                for j in range(bsz):
                    aiv.mod_5376(
                        r_alt[j], r_alt[j], r_cur[j], adaln[i, 5], mlp_half[j],
                        r_cur[j], adaln[i, 5], adaln[i, 5], idx_b[j], 1e-6, 2,
                    )
                    r_cur[j], r_alt[j] = r_alt[j], r_cur[j]
                    mlp_half[j] = None

        work_s.wait_stream(q_s)
        work_s.wait_stream(c_s)
        return r_cur

    def run(self, hidden, t_emb, indices, rope, used_tuple, *, sharded_final_id=None):
        import torch
        import torch.distributed as dist

        u_t = tuple(int(u) for u in used_tuple)
        bsz = len(u_t)
        cur_hr = int(hidden.shape[0]) // bsz
        cur_hh = cur_hr // 2
        adaln_stack = _resolve_adaln_stack(self.blocks, t_emb, self.k_adaln, self.device)

        rope_ver = None if rope.is_inference() else rope._version
        rope_sig = (rope.data_ptr(), rope_ver, bsz, cur_hr) if rope_ver is not None else None
        rope_same = (
            rope_sig is not None
            and self._last_rope_ref is not None
            and self._last_rope_ref() is rope
            and self._last_rope_sig == rope_sig
        )
        idx_ver = None if indices.is_inference() else indices._version
        idx_sig = (indices.data_ptr(), idx_ver, bsz, cur_hr) if idx_ver is not None else None
        idx_same = (
            idx_sig is not None
            and self._last_idx_ref is not None
            and self._last_idx_ref() is indices
            and self._last_idx_sig == idx_sig
        )

        self._bind_active_hr(cur_hr)
        scratch = config.scope.get()
        ws_key = (self.hr, bsz, self._shared_pool is not None, self.device)
        ws_cached = scratch.get("sp3_wave_ws") if scratch is not None else None
        ws_newly_allocated = False
        if ws_cached is not None and ws_cached[0] == ws_key:
            sp3_ws = ws_cached[1]
        else:
            sp3_ws = _alloc_sp3_wave_ws(self.hr, bsz, self._shared_pool is not None, self.device)
            ws_newly_allocated = True
            if scratch is not None:
                scratch["sp3_wave_ws"] = (ws_key, sp3_ws)
        main_s = torch.npu.current_stream(self.device)
        self.evs["in"].record(main_s)
        self.work_s.wait_event(self.evs["in"])
        _body_failed = False
        with torch.npu.stream(self.work_s):
            for j in range(bsz):
                u = u_t[j]
                if self._last_used[j] != u:
                    self.plans[j].set_actual_seqlen(u)
                    self._last_used[j] = u
                if not rope_same:
                    self._rope_cur[j].copy_(rope[j * cur_hr : (j + 1) * cur_hr])
                s_j = slice(j * cur_hr + self.rank * cur_hh, j * cur_hr + (self.rank + 1) * cur_hh)
                self._res_b_cur[j].copy_(hidden[s_j])
                if not idx_same:
                    idx_j = indices[s_j]
                    self._idx_b_cur[j].copy_(idx_j.to(torch.int64) if idx_j.dtype != torch.int64 else idx_j)
            self._last_rope_sig = rope_sig
            self._last_rope_ref = weakref.ref(rope) if rope_sig is not None else None
            self._last_idx_sig = idx_sig
            self._last_idx_ref = weakref.ref(indices) if idx_sig is not None else None
            self._adaln_buf_stats_key = None
            self.adaln_buf.copy_(adaln_stack)
            self._adaln_buf_stats_key = _r110_adaln_immutable_key(adaln_stack, self.adaln_buf)
            try:
                out_list = self._run_body(bsz, u_t, sp3_ws)
            except BaseException:
                _body_failed = True
                if ws_newly_allocated and scratch is not None:
                    scratch.pop("sp3_wave_ws", None)
                self._last_rope_sig = self._last_rope_ref = None
                self._last_idx_sig = self._last_idx_ref = None
                self._last_used = [None] * self.max_bsz
                raise
            finally:
                _cleanup_err: BaseException | None = None
                for _hs in (self.q_s, self.c_s):
                    try:
                        self.work_s.wait_stream(_hs)
                    except BaseException as _ce:  # noqa: BLE001
                        _cleanup_err = _cleanup_err or _ce
                try:
                    self.evs["out"].record(self.work_s)
                    main_s.wait_event(self.evs["out"])
                except BaseException as _ce:  # noqa: BLE001
                    _cleanup_err = _cleanup_err or _ce
                if _cleanup_err is not None:
                    if _body_failed:
                        _safe_log(f"rank={self.rank} SP3 finally cleanup error after body failure: {_cleanup_err!r}")
                    else:
                        if ws_newly_allocated and scratch is not None:
                            scratch.pop("sp3_wave_ws", None)
                        self._last_rope_sig = self._last_rope_ref = None
                        self._last_idx_sig = self._last_idx_ref = None
                        self._last_used = [None] * self.max_bsz
                        raise _cleanup_err
        del sp3_ws
        if sharded_final_id is not None:
            scratch = config.scope.get()
            if scratch is not None:
                sentinel = hidden.new_empty((0, 5376))
                scratch["sharded_final_handoff"] = (
                    sentinel,
                    sharded_final_id,
                    out_list,
                    cur_hr,
                    cur_hh,
                    self.rank,
                    self.tp_group,
                )
                return sentinel
        out = hidden.new_empty((bsz * cur_hr, 5376))
        for j in range(bsz):
            dist.all_gather_into_tensor(out[j * cur_hr : (j + 1) * cur_hr], out_list[j].contiguous(), group=self.tp_group)
        return out


class _HybridDpBF16Runner:
    """50-layer Pure-BF16 B=4 Zero-Stall Hybrid-DP (2 imgs/Die) with L2-Hot B2B schedule & 56H FA4-BF16.

    - Zero quantization, zero FP16: all weights are native BF16 FRACTAL_NZ (format=29).
    - Dynamic resident peer layers K budgeted from live free HBM; remaining layers FSDP-swapped via
      native format-29 HCCL P2P (5.4 ms/layer, 100% hidden behind 15.9 ms qkv1 Cube GEMM with ZERO FA4 overlap!).
    - Full-width BF16 FRACTAL_NZ weights assembled in 1.25 ms/layer via bit-exact bf16_nz_interleave_n /
      bf16_nz_cat_k, 100% hidden on q_s behind Pure-Cube BF16 GEMMs.
    - Single 56H FA4-BF16 pass per local image (0 copy into out_proj), 0 q_s/c_s contention during FA4.
    """

    def __init__(self, blocks, hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv):
        import torch
        import torch.distributed as dist
        import torch_npu as ops

        self.blocks = blocks
        self.hr = int(hr)
        self.k_adaln = int(k_adaln)
        self.device = device
        self.tp_group = tp_group
        self.cpu_group = cpu_group
        self.rank = int(rank)
        self.peer = 1 - self.rank
        self.fa4 = fa4
        self.aiv = aiv
        self._full_aiv_nblk = 40
        self.weight_sig = None
        self._last_used = [self.hr, self.hr]
        self._last_rope_sig = None
        self._last_rope_ref = None
        self._last_idx_sig = None
        self._last_idx_ref = None

        torch.npu.config.allow_internal_format = True
        h = 5376
        pre_ok = 1
        pre_exc: BaseException | None = None
        req_slots = 2
        try:
            self._full_aiv_nblk = _detect_aiv_nblk(device)
            self.weight_sig = _sp3_weight_signature(blocks)
            req_slots = max(2, int(os.environ.get("H3_DP_PEER_SLOTS", "2")))
        except BaseException as exc:  # noqa: BLE001
            pre_ok = 0
            pre_exc = exc
        if cpu_group is not None:
            v_pre = _vote([int(pre_ok), int(req_slots)], cpu_group)
            if not bool(v_pre[0]):
                if pre_exc is not None:
                    raise pre_exc
                raise RuntimeError("Hybrid-DP peer failed during pre-slot initialization")
            self.peer_slots = int(v_pre[1])
        else:
            if pre_exc is not None:
                raise pre_exc
            self.peer_slots = req_slots

        # Transient per-forward full-width BF16 FRACTAL_NZ weights (770.7 MiB, allocated in run(), freed in finally).
        self.wq_nz = self.wo_nz = self.wf1_nz = self.wf2_nz = None
        self.peer_bufs = []
        self.local_p2p = []
        self.peer_p2p = []
        self.plans = []
        self._shared_pool = None
        pool = None
        pool_ws_set = False
        _raw_view = getattr(aiv, "raw_nd_u8_view", None)
        t0 = time.monotonic()
        base_ok = 1
        base_exc: BaseException | None = None
        k_local = 0
        # P0-R3-B FIX: Guard ALL base ring, _raw_view(), plan, and k_local init inside ONE consensus vote.
        try:
            self.work_s = torch.npu.Stream(device=device)
            self.q_s = torch.npu.Stream(device=device)
            self.c_s = torch.npu.Stream(device=device)
            self.pb_ev = [torch.npu.Event(enable_timing=False) for _ in range(self.peer_slots)]
            self.sw_go_ev = [torch.npu.Event(enable_timing=False) for _ in range(self.peer_slots)]
            self.evs = {
                k: torch.npu.Event(enable_timing=False)
                for k in (
                    "in", "out", "wq", "wo", "wf1", "wf2",
                    "q0", "q1", "a0", "a1", "o0", "o0h", "o1", "f0", "f1",
                    "sw0", "sw1", "m0", "c0", "c0h", "c1", "m2", "sw_go",
                )
            }
            self.evs["pb0"] = self.pb_ev[0]
            self.evs["pb1"] = self.pb_ev[1]

            pool = _get_or_create_shared_pool(self.hr, self.k_adaln, len(blocks), device, ops, create=True)
            self._shared_pool = pool
            self.idx_b = [torch.zeros((self.hr,), dtype=torch.int64, device=device) for _ in range(2)]
            self.rope = [torch.zeros((self.hr, 96), dtype=torch.bfloat16, device=device) for _ in range(2)]

            def _nd(t):
                return ops.npu_format_cast(t, 2)

            if pool is not None:
                self.res_b = pool.res_b
                self.res_alt = pool.res_alt
                self.adaln_buf = (
                    pool.adaln_buf
                    if (pool.k_adaln == self.k_adaln and pool.n_blocks == len(blocks))
                    else _alloc_tracked_adaln_buf((len(blocks), 6, self.k_adaln, h), torch.bfloat16, device)
                )
                self.h_bf16 = pool.h_bf16[:2]
                self.fa_qk_slab = pool.fa_qk_slab
                self.fa_q, self.fa_k, self.fa_v, self.fa_o = pool.fa_q, pool.fa_k, pool.fa_v, pool.fa_o
            else:
                self.res_b = [torch.zeros((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(2)]
                self.res_alt = [torch.empty((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(2)]
                self.adaln_buf = _alloc_tracked_adaln_buf((len(blocks), 6, self.k_adaln, h), torch.bfloat16, device)
                self.h_bf16 = [torch.empty((self.hr, h), dtype=torch.bfloat16, device=device) for _ in range(2)]
                n_q = 56 * self.hr * 128
                self.fa_qk_slab = _nd(torch.empty((2 * n_q,), dtype=torch.bfloat16, device=device))
                self.fa_q = self.fa_qk_slab[:n_q].view(1, 56, self.hr, 128)
                self.fa_k = self.fa_qk_slab[n_q:].view(1, 56, self.hr, 128)
                self.fa_v = _nd(torch.empty((1, 56, self.hr, 128), dtype=torch.bfloat16, device=device))
                self.fa_o = _nd(torch.zeros((1, self.hr, 56, 128), dtype=torch.bfloat16, device=device))

            self.local_nz = [
                (
                    b.attn.qkv_proj._h3_w_bf16_nz,
                    b.attn.out_proj._h3_w_bf16_nz,
                    b.mlp.fc1._h3_w_bf16_nz,
                    b.mlp.fc2._h3_w_bf16_nz,
                )
                for b in blocks
            ]
            # K-slot ring of 4 format-29 BF16 peer tensors (385.35 MiB/slot) for FSDP layers [res_layers..50).
            self.peer_bufs = [
                tuple(
                    ops.npu_format_cast(torch.empty((k, n), dtype=torch.bfloat16, device=device), 29)
                    for k, n in _LOCAL_NZ_T_SHAPES
                )
                for _ in range(self.peer_slots)
            ]
            # Zero-copy format-2 (ND) raw byte aliases of the exact same format-29 FRACTAL_NZ storages so HCCL
            # batch_isend_irecv transfers raw NZ bytes directly with 0 TransData casts and 0 temporary HBM allocs.
            if callable(_raw_view):
                self.local_p2p = [tuple(_raw_view(t) for t in lay) for lay in self.local_nz]
                self.peer_p2p = [tuple(_raw_view(t) for t in buf) for buf in self.peer_bufs]
            else:
                self.local_p2p = self.local_nz
                self.peer_p2p = self.peer_bufs

            t0 = time.monotonic()
            with torch.npu.stream(self.work_s):
                if pool is not None and pool.fa_workspace is not None:
                    p0 = fa4.Plan(self.fa_q, False, pool.fa_workspace)
                else:
                    p0 = fa4.Plan(self.fa_q, False)
                self.plans = [p0, fa4.Plan(self.fa_q, False, p0.workspace)]
            self.work_s.synchronize()
            if pool is not None and pool.fa_workspace is None:
                pool.fa_workspace = p0.workspace
                pool_ws_set = True
            self._bind_active_hr(self.hr)

            # Dynamically budget resident BF16-NZ peer layers K. Because 5.4 ms async HCCL P2P is 100% hidden
            # behind ~220 ms of per-layer Pure-BF16 compute (Slot 7 fc1_0 23 ms window), keeping at most 1 resident
            # peer layer (385.35 MiB) achieves 0 ms exposed P2P across all 50 layers while preserving extra HBM headroom.
            gc.collect()
            torch.npu.empty_cache()
            env_k = os.environ.get("H3_DP_RES_LAYERS", "").strip()
            if env_k:
                k_local = max(0, min(len(blocks), int(env_k)))
            else:
                default_res = "5.4" if (_SP3_RUNNERS or pool is not None) else "7.0"
                reserve_gb = float(os.environ.get("H3_DP_HBM_RESERVE_GB", default_res))
                max_res = max(0, min(len(blocks), int(os.environ.get("H3_DP_MAX_RES_LAYERS", "16"))))
                try:
                    free_bytes, _ = torch.npu.mem_get_info(device)
                    avail = max(0, int(free_bytes) - int(reserve_gb * (1024**3)))
                    k_local = max(0, min(max_res, avail // _LOCAL_NZ_BYTES))
                except (RuntimeError, AttributeError):
                    k_local = 0
        except BaseException as exc:  # noqa: BLE001
            base_ok = 0
            base_exc = exc
            k_local = 0
            self.peer_bufs = []
            self.local_p2p = []
            self.peer_p2p = []
            self.plans = []

        if cpu_group is not None:
            v_base = _vote([int(base_ok), int(k_local)], cpu_group)
            if not bool(v_base[0]):
                if pool_ws_set and pool is not None:
                    pool.fa_workspace = None
                self._shared_pool = None
                _prune_unused_shared_pools()
                if base_exc is not None:
                    raise base_exc
                raise RuntimeError("Hybrid-DP peer failed during base ring/view/plan initialization")
            target_res = int(v_base[1])
        else:
            if base_exc is not None:
                if pool_ws_set and pool is not None:
                    pool.fa_workspace = None
                self._shared_pool = None
                _prune_unused_shared_pools()
                raise base_exc
            target_res = int(k_local)
        # P0-06A FIX: Pre-allocate ALL resident peer NZ buffers BEFORE consensus vote and BEFORE P2P,
        # so single-sided OOM cleanly lowers res_layers on BOTH ranks without hanging peer in P2P.
        alloc_sets = []
        if target_res > 0:
            try:
                for _ in range(target_res):
                    p_set = tuple(
                        ops.npu_format_cast(torch.empty((k, n), dtype=torch.bfloat16, device=device), 29)
                        for k, n in _LOCAL_NZ_T_SHAPES
                    )
                    p_views = tuple(_raw_view(t) for t in p_set) if callable(_raw_view) else p_set
                    alloc_sets.append((p_set, p_views))
            except (RuntimeError, MemoryError):
                pass
        agreed_res = int(_vote([len(alloc_sets)], cpu_group)[0]) if cpu_group is not None else len(alloc_sets)
        trim_ok = 1
        trim_exc: BaseException | None = None
        res_p2p_lists: list[tuple[Any, list[Any]]] = []
        try:
            if len(alloc_sets) > agreed_res:
                del alloc_sets[agreed_res:]
                torch.npu.empty_cache()
            self.res_layers = agreed_res
            self.res_peer_nz = []
            for i in range(self.res_layers):
                p_set, p_views = alloc_sets[i]
                p2p_ops = []
                for l_t, p_t in zip(self.local_p2p[i], p_views, strict=True):
                    p2p_ops.append(dist.P2POp(dist.isend, l_t, self.peer, group=self.tp_group))
                    p2p_ops.append(dist.P2POp(dist.irecv, p_t, self.peer, group=self.tp_group))
                res_p2p_lists.append((p_set, p2p_ops))
        except BaseException as exc:  # noqa: BLE001
            trim_ok = 0
            trim_exc = exc
            res_p2p_lists = []
            self.res_layers = 0
            self.res_peer_nz = []
        if cpu_group is not None:
            if not bool(_vote([int(trim_ok)], cpu_group)[0]):
                del alloc_sets, res_p2p_lists
                if pool_ws_set and pool is not None:
                    pool.fa_workspace = None
                self._shared_pool = None
                _prune_unused_shared_pools()
                if trim_exc is not None:
                    raise trim_exc
                raise RuntimeError("Hybrid-DP peer failed during post-vote resident trim/P2P prep")
        elif trim_exc is not None:
            del alloc_sets, res_p2p_lists
            if pool_ws_set and pool is not None:
                pool.fa_workspace = None
            self._shared_pool = None
            _prune_unused_shared_pools()
            raise trim_exc
        if self.res_layers > 0:
            with torch.npu.stream(self.work_s):
                for p_set, p2p_ops in res_p2p_lists:
                    reqs = dist.batch_isend_irecv(p2p_ops)
                    for req in reqs:
                        req.wait()
                    self.res_peer_nz.append(p_set)
            self.work_s.synchronize()
        del alloc_sets, res_p2p_lists

        try:
            _trim_host_memory()
        except Exception:  # noqa: BLE001
            pass
        free_after_gb = -1.0
        try:
            free_after_gb = torch.npu.mem_get_info(device)[0] / (1024**3)
        except Exception:  # noqa: BLE001
            pass
        _safe_log(
            f"rank={self.rank} Initialized 50L Pure-BF16 Hybrid-DP B=4 (2/Die) "
            f"(HR={self.hr}, K={self.k_adaln}, res_layers={self.res_layers}/50, peer_slots={self.peer_slots}, "
            f"shared_pool={int(pool is not None)}, free_hbm={free_after_gb:.2f}GiB) "
            f"in {time.monotonic() - t0:.2f}s"
        )

    def _bind_active_hr(self, cur_hr):
        cur_hr = int(cur_hr)
        self._cur_hr = cur_hr
        self._res_b_cur = [self.res_b[j][:cur_hr] for j in range(2)]
        self._res_alt_cur = [self.res_alt[j][:cur_hr] for j in range(2)]
        self._idx_b_cur = [self.idx_b[j][:cur_hr] for j in range(2)]
        self._rope_cur = [self.rope[j][:cur_hr] for j in range(2)]
        self._h_cur = [self.h_bf16[j][:cur_hr] for j in range(2)]
        self._fa_o_2d = self.fa_o[:, :cur_hr].view(cur_hr, 7168)

    def _swap_peer(self, layer_idx, slot):
        import torch.distributed as dist

        cache = getattr(self, "_step_swap_p2p_ops", None)
        p2p_ops = cache.pop((layer_idx, slot), None) if cache is not None else None
        if p2p_ops is None:
            p2p_ops = []
            for l_t, p_t in zip(self.local_p2p[layer_idx], self.peer_p2p[slot], strict=True):
                p2p_ops.append(dist.P2POp(dist.isend, l_t, self.peer, group=self.tp_group))
                p2p_ops.append(dist.P2POp(dist.irecv, p_t, self.peer, group=self.tp_group))
        reqs = dist.batch_isend_irecv(p2p_ops)
        for req in reqs:
            req.wait()

    def _pair(self, layer_idx, part_idx):
        """Return canonical (shard0, shard1) format-29 BF16 pair so Rank 0 & Rank 1 are bit-identical."""
        lv = self.local_nz[layer_idx][part_idx]
        pv = (
            self.res_peer_nz[layer_idx][part_idx]
            if layer_idx < self.res_layers
            else self.peer_bufs[layer_idx % self.peer_slots][part_idx]
        )
        return (lv, pv) if self.rank == 0 else (pv, lv)

    def _use_dual_nz(self, cur_hr):
        return (
            callable(getattr(self.plans[0], "run_with_gemm_dual", None))
            and os.environ.get("H3_DP_DUAL_NZ", "1") != "0"
            and os.environ.get("H3_CATLASS_GEMM", "1") != "0"
            and (self.hr <= 32768)
            and (int(cur_hr) % 16) == 0
        )

    def _run_body(self, u0, u1, slab_a, slab_b, mlp1_full, global_seq_len: int | None = None):
        """Zero-alloc L2-Hot B2B 10-slot Pure-BF16 schedule: zero-copy dual-NZ GEMMs, aiv.swiglu_bf16, Slot-7 swap."""
        import torch

        aiv = self.aiv
        has_nblk = callable(getattr(aiv, "set_aiv_nblk", None))
        nb_full = self._full_aiv_nblk
        nb_qs = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_QS_NBLK", "14"))))
        nb_qs_s2 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_QS_S2_NBLK", str(max(nb_qs, 40))))))
        nb_qs_s4 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_QS_S4_NBLK", str(max(nb_qs, 24))))))
        nb_qs_mod_mlp = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_MOD_MLP_NBLK", str(nb_qs)))))
        nb_qs_mod_t = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_MOD_TAIL_NBLK", str(nb_qs)))))
        nb_qs_mod1 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_MOD1_NBLK", str(nb_qs)))))
        nb_qs_sw0 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_SW0_NBLK", str(nb_qs)))))
        nb_qs_sw1 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_SW1_NBLK", str(nb_qs)))))
        swap_slot = os.environ.get("H3_DP_SWAP_SLOT", "fa").strip().lower()
        if swap_slot not in ("fc1", "cube", "fa"):
            swap_slot = "fa"
        blocks = self.blocks
        n_layers = len(blocks)
        work_s, q_s, c_s = self.work_s, self.q_s, self.c_s
        ev = self.evs
        n_slots = self.peer_slots
        pb_ev = self.pb_ev
        sw_go_ev = self.sw_go_ev
        adaln = self.adaln_buf
        r_cur = [self._res_b_cur[0], self._res_b_cur[1]]
        r_alt = [self._res_alt_cur[0], self._res_alt_cur[1]]
        idx_b = self._idx_b_cur
        rope_cur = self._rope_cur
        h_cur = self._h_cur
        fa_q, fa_k, fa_v, fa_o = self.fa_q, self.fa_k, self.fa_v, self.fa_o
        fa_o_2d = self._fa_o_2d
        hr_alloc = self.hr
        cur_hr = self._cur_hr

        has_cosched = callable(getattr(self.plans[0], "run_with_gemm", None)) and (self.hr <= 32768)
        use_dual = self._use_dual_nz(cur_hr) and self.wq_nz is None
        use_gemm2 = has_cosched and os.environ.get("H3_CATLASS_GEMM", "1") != "0" and (cur_hr % 16) == 0
        do_cosched = (
            has_cosched
            and os.environ.get("H3_FA4_COSCHED", "1") != "0"
            and cur_hr >= 12288
            and (cur_hr % 16) == 0
        )
        antiphase = (
            use_dual
            and do_cosched
            and n_layers >= 2
            and os.environ.get("H3_DP_ANTIPHASE", "0") != "0"
        )
        if antiphase:
            ap_lead = min(n_slots - 2, self.res_layers) if (n_slots >= 4 and self.res_layers >= 2) else 1
            swap_slot = "fa" if ap_lead >= 2 else "antiphase"
            peer_lead = ap_lead
        else:
            ap_lead = 1
            if not use_dual:
                peer_lead = 1
            else:
                env_lead = os.environ.get("H3_DP_PEER_LEAD", "").strip()
                raw_lead = (
                    int(env_lead)
                    if env_lead
                    else (min(n_slots - 1, self.res_layers) if (n_slots > 2 and self.res_layers > 0) else 1)
                )
                peer_lead = max(1, min(n_slots - 1, max(1, self.res_layers), raw_lead))
        qkv_tail_req = int(os.environ.get("H3_COSCHED_QKV_TAIL", "14336"))
        fc1_head_req = int(os.environ.get("H3_COSCHED_FC1_HEAD", "13312"))
        m_qkv_tail = min(cur_hr, max(128, (qkv_tail_req // 128) * 128))
        m_qkv_head = cur_hr - m_qkv_tail
        m_fc1_head = min(cur_hr - 128, max(128, (fc1_head_req // 128) * 128))

        def _mm(a, b, out):
            if use_gemm2 and a.shape[0] >= 16 and (a.shape[0] % 16) == 0:
                self.plans[0].run_with_gemm(fa_q, fa_k, fa_v, fa_o, 1.0, a, b, out, 2)
            else:
                torch.mm(a, b, out=out)

        layer_pairs = None
        layer_meta = None

        def _mm_part(a, layer_idx, part_idx, split_mode, out, fallback_full):
            if use_dual:
                b0, b1 = layer_pairs[layer_idx][part_idx]
                self.plans[0].run_with_gemm_dual(fa_q, fa_k, fa_v, fa_o, 1.0, a, b0, b1, out, 2, split_mode)
            else:
                _mm(a, fallback_full, out)

        # Static zero-alloc activation views (0 dynamic HBM allocs & 0 recordStream across all 50 layers).
        alias_mlp1 = (mlp1_full is None) and do_cosched and use_dual and not antiphase
        use_r72_fc1 = (
            do_cosched
            and use_dual
            and (not antiphase)
            and (256 <= self.hr <= 32768)
            and callable(getattr(self.plans[0], "run_with_gemm_fc1_post", None))
            and os.environ.get("H3_B4_R72_FC1", "1") != "0"
            and cur_hr >= 128
            and (cur_hr % 16) == 0
        )
        r72_fc1_bn = max(1, min(63, int(os.environ.get("H3_B4_R72_FC1_BN", "14")))) if use_r72_fc1 else 14
        r72_fc1_gm = max(1, min(63, int(os.environ.get("H3_B4_R72_FC1_GM", "5")))) if use_r72_fc1 else 5
        use_r72_qkv0 = (
            use_r72_fc1
            and callable(getattr(self.plans[0], "run_with_gemm_qkv_post", None))
            and os.environ.get("H3_B4_R72_QKV0", "1") != "0"
            and (m_qkv_head > 0)
            and (u0 > 0)
            and (u0 <= cur_hr)
            and (cur_hr <= hr_alloc)
        )
        # P0-D FIX: 3-phase R110 consensus for B4 Hybrid-DP (encode/prep -> single policy vote -> decode/setup -> post vote before P2P).
        r110_prep_ok = 1
        r110_prep_exc: BaseException | None = None
        r110_gate_ok = False
        raw_pol = None
        r110_n = 0
        r110_vec = None
        try:
            r110_gate_ok = _r110_plan_supports_gate(self.plans[0])
            if r110_gate_ok:
                b4_global_n = max(int(u0), int(u1), int(global_seq_len or 0))
                raw_pol = _compute_r110_layer_policy(
                    blocks,
                    adaln_stack=adaln,
                    adaln_stats_key=getattr(self, "_adaln_buf_stats_key", None),
                    seq_len=b4_global_n,
                    cross_rank_synced=(self.cpu_group is not None),
                )
                if raw_pol and self.cpu_group is not None:
                    r110_n, r110_vec = _r110_encode_vote_vec(raw_pol)
        except BaseException as exc:  # noqa: BLE001
            r110_prep_ok = 0
            r110_prep_exc = exc
            r110_gate_ok = False
            raw_pol = None
            r110_n = 0
            r110_vec = None
        if self.cpu_group is not None:
            v_r110_pre = _vote([int(r110_prep_ok), int(r110_vec is not None)], self.cpu_group)
            if not v_r110_pre[0]:
                if r110_prep_exc is not None:
                    raise r110_prep_exc
                raise RuntimeError("B4 Hybrid-DP peer failed during R110 policy prep")
            run_r110_vote = bool(v_r110_pre[1])
        else:
            if r110_prep_exc is not None:
                raise r110_prep_exc
            run_r110_vote = False

        r110_voted = _vote(r110_vec, self.cpu_group) if run_r110_vote else None

        r110_post_ok = 1
        r110_post_exc: BaseException | None = None
        b4_r118_on, b4_r118_all, b4_r118_cs, b4_r118_fm0 = (False, False, 75.0, False)
        b4_diag_all = False
        r110_policy = None
        use_decoupled_r72 = False
        r113_fc2_pair = False
        r113_reclaim = False
        r113_bn = 14
        r113_gm = 5
        b4_dec_ap = 0
        b4_swap_slot = "fa"
        qkv0 = ao0 = fc1_0 = m0 = qkv1 = ao1 = fc1_1 = m1 = mlp0 = mlp1 = None
        d_ao0 = d_m0 = d_ao1 = d_m1 = d_mlp0 = d_mlp1 = None
        try:
            if r110_gate_ok and raw_pol is not None:
                if r110_voted is not None:
                    r110_policy = _r110_decode_synced_vec(r110_n, r110_voted)
                elif self.cpu_group is None:
                    r110_policy = _sync_r110_layer_policy(raw_pol, None)
                else:
                    r110_policy = [(0, 0.0)] * n_layers
            else:
                r110_policy = [(0, 0.0)] * n_layers
            self._r110_policy = r110_policy
            self._r110_gate_ok = r110_gate_ok
            _b4_hist = (
                sum(1 for _m, _ in r110_policy if _m == 0),
                sum(1 for _m, _ in r110_policy if _m == 1),
                sum(1 for _m, _ in r110_policy if _m == 2),
            )
            r110_policy_key = (
                os.environ.get("H3_R110_MODE", "auto"),
                os.environ.get("H3_R110_CS_M1", "75.0"),
                os.environ.get("H3_R110_CS_M2", "0.0"),
                os.environ.get("H3_R110_M2_SHIFT", "auto"),
                n_layers,
                r110_gate_ok,
                _b4_hist,
            )
            if getattr(self, "_r110_policy_key", None) != r110_policy_key:
                self._r110_policy_key = r110_policy_key
                _safe_log(f"rank={self.rank} B4 R110_POLICY synced={int(self.cpu_group is not None)} gate_ok={r110_gate_ok} mode={os.environ.get('H3_R110_MODE', 'auto')} hist=(M0={_b4_hist[0]},M1={_b4_hist[1]},M2={_b4_hist[2]}) decoupled={os.environ.get('H3_DECOUPLED_R72', '0')} reclaim={os.environ.get('H3_R113_SLAB_RECLAIM', '0')}")
            use_decoupled_r72 = (
                os.environ.get("H3_DECOUPLED_R72", "0") != "0"
                and use_dual
                and (not antiphase)
                and (256 <= self.hr <= 32768)
                and callable(getattr(self.plans[0], "run_with_gemm_qkv_post", None))
                and callable(getattr(self.plans[0], "run_with_gemm_fc1_post", None))
                and cur_hr >= 128
                and (cur_hr % 16) == 0
                and (u0 > 0) and (u1 > 0)
                and (u0 <= cur_hr) and (u1 <= cur_hr)
                and (cur_hr <= hr_alloc)
            )
            r113_fc2_pair = os.environ.get("H3_R113_FC2_PAIR", "0") != "0"
            r113_reclaim = (
                os.environ.get("H3_R113_SLAB_RECLAIM", "0") != "0"
                and use_decoupled_r72
                and (not r113_fc2_pair)
            )
            r113_bn = max(1, min(63, int(os.environ.get("H3_B4_R72_FC1_BN", "14"))))
            r113_gm = max(1, min(63, int(os.environ.get("H3_B4_R72_FC1_GM", "5"))))
            b4_dec_ap_req = int(os.environ.get("H3_B4_DECOUPLED_AP", "0").strip() or "0")
            if b4_dec_ap_req not in (0, 1, 2):
                raise ValueError(f"Invalid H3_B4_DECOUPLED_AP={b4_dec_ap_req!r}; expected 0, 1, or 2")
            b4_dec_ap = (
                b4_dec_ap_req
                if (
                    use_decoupled_r72
                    and (not r113_fc2_pair)
                    and (n_layers >= 2)
                    and (b4_dec_ap_req != 2 or self.res_layers >= n_layers or n_slots >= 2)
                )
                else 0
            )
            b4_swap_slot_raw = os.environ.get("H3_B4_SWAP_SLOT", "auto").strip().lower() or "auto"
            if b4_swap_slot_raw == "auto":
                b4_swap_slot = "ao" if b4_dec_ap == 2 else "fa"
            elif b4_swap_slot_raw in ("fa", "ao", "fc2"):
                b4_swap_slot = b4_swap_slot_raw
            else:
                raise ValueError(f"Invalid H3_B4_SWAP_SLOT={b4_swap_slot_raw!r}; expected auto, fa, ao, or fc2")
            _b4_ap_key = (b4_dec_ap, b4_swap_slot, self.res_layers, n_slots)
            if getattr(self, "_b4_ap_log_key", None) != _b4_ap_key:
                self._b4_ap_log_key = _b4_ap_key
                if b4_dec_ap != 0 or b4_swap_slot != "fa":
                    _safe_log(
                        f"rank={self.rank} B4 DECOUPLED_AP={b4_dec_ap} swap_slot={b4_swap_slot} "
                        f"res_layers={self.res_layers}/{n_layers} peer_slots={n_slots}"
                    )
            # P0-E FIX: Build BOTH decoupled R72 views AND non-decoupled views strictly INSIDE r110_post_ok before P2P!
            if use_decoupled_r72:
                d_ao0 = slab_a[: cur_hr * 5376].view(cur_hr, 5376)
                d_m0 = d_ao0
                d_ao1 = slab_b[: cur_hr * 5376].view(cur_hr, 5376)
                d_m1 = d_ao1
                if r113_reclaim:
                    # 100% disjoint lifetime on work_s: FA1 -> FC1_0 -> FC2_0 -> FC1_1 -> FC2_1 -> next QKV0!
                    d_mlp_shared = self.fa_qk_slab[: cur_hr * 14336].view(cur_hr, 14336)
                    d_mlp0 = d_mlp_shared
                    d_mlp1 = d_mlp_shared
                else:
                    d_mlp0 = slab_a[cur_hr * 5376 : cur_hr * 19712].view(cur_hr, 14336)
                    d_mlp1 = slab_b[cur_hr * 5376 : cur_hr * 19712].view(cur_hr, 14336)
            else:
                qkv0 = slab_a[: cur_hr * 21504].view(cur_hr, 21504)
                # Under Dual-NZ co-sched (non-AP), ao0 aliases slab_b tail [21504M, 26880M).
                # With R72 Slot-8 Fused FC1_1+SW0, fc1_1 is never materialized so mlp1 moves cleanly into
                # slab_b [5376M, 19712M) (100% disjoint from fc1_0/m0 in slab_a, m1 in slab_b[:5376M), and ao0!).
                if alias_mlp1:
                    ao0 = slab_b[cur_hr * 21504 : cur_hr * 26880].view(cur_hr, 5376)
                    if use_r72_fc1:
                        mlp1 = slab_b[cur_hr * 5376 : cur_hr * 19712].view(cur_hr, 14336)
                    else:
                        mlp1 = slab_a[cur_hr * 5376 : cur_hr * 19712].view(cur_hr, 14336)
                else:
                    ao0 = (
                        mlp1_full.view(-1)[: cur_hr * 5376].view(cur_hr, 5376)
                        if do_cosched
                        else slab_a[: cur_hr * 5376].view(cur_hr, 5376)
                    )
                    mlp1 = mlp1_full[:cur_hr]
                fc1_0 = slab_a[: cur_hr * 28672].view(cur_hr, 28672)
                m0 = slab_a[: cur_hr * 5376].view(cur_hr, 5376)
                qkv1 = slab_b[: cur_hr * 21504].view(cur_hr, 21504)
                ao1 = slab_b[: cur_hr * 5376].view(cur_hr, 5376)
                fc1_1 = slab_b[: cur_hr * 28672].view(cur_hr, 28672)
                m1 = slab_b[: cur_hr * 5376].view(cur_hr, 5376)
                # mlp0 aliases fa_qk_slab (100% disjoint lifetime after Slot 5 FA4(1) before next layer Slot 2 qkv_bnsd(0)).
                mlp0 = self.fa_qk_slab[: cur_hr * 14336].view(cur_hr, 14336)
            # P0-A + P0-B FIX: Pre-slice ALL n_layers x 6 AdaLN views, pre-build ALL n_layers block metadata
            # tuples AND ALL n_layers x 4 canonical weight pairs (0 post-vote _pair() / float(eps) / adaln calls
            # across decoupled, non-decoupled & Anti-Phase for res_layers=0..50!), AND pre-build ALL _swap_peer
            # dist.P2POp descriptor lists strictly INSIDE r110_post_ok BEFORE the completion vote!
            class _AdaLNTable:
                __slots__ = ("_rows",)

                def __init__(self_t, adaln_tensor, n_l):
                    self_t._rows = tuple(tuple(adaln_tensor[li, k] for k in range(6)) for li in range(n_l))

                def __getitem__(self_t, key):
                    return self_t._rows[key[0]][key[1]]

            adaln = _AdaLNTable(adaln, n_layers)
            layer_meta = tuple(
                (
                    float(_blk.norm1.variance_epsilon),
                    float(_blk.norm2.variance_epsilon),
                    float(_blk.attn.q_norm.variance_epsilon),
                    _blk.norm1.weight,
                    _blk.norm2.weight,
                    _blk.attn.q_norm.weight,
                    _blk.attn.k_norm.weight,
                )
                for _blk in blocks
            )
            layer_pairs = tuple(tuple(self._pair(_li, _wi) for _wi in range(4)) for _li in range(n_layers))
            eps0, b0_eps_n2, b0_eps_qk, b0_n1_w, b0_n2_w, b0_q_w, b0_k_w = layer_meta[0]
            b0_a0 = adaln[0, 0]
            b0_a1 = adaln[0, 1]
            b0_a2 = adaln[0, 2]
            wq0_pair = layer_pairs[0][0]
            if (
                self.tp_group is not None
                and hasattr(self, "local_p2p")
                and hasattr(self, "peer_p2p")
                and self.local_p2p is not None
                and self.peer_p2p is not None
            ):
                import torch.distributed as _dist_p2p

                _step_sw = {}
                for _li in range(int(self.res_layers), n_layers):
                    _sl = _li % n_slots
                    _ops = []
                    for _lt, _pt in zip(self.local_p2p[_li], self.peer_p2p[_sl], strict=True):
                        _ops.append(_dist_p2p.P2POp(_dist_p2p.isend, _lt, self.peer, group=self.tp_group))
                        _ops.append(_dist_p2p.P2POp(_dist_p2p.irecv, _pt, self.peer, group=self.tp_group))
                    _step_sw[(_li, _sl)] = _ops
                self._step_swap_p2p_ops = _step_sw
            else:
                self._step_swap_p2p_ops = None
            if use_decoupled_r72:
                b4_r118_on, b4_r118_all, b4_r118_cs, b4_r118_fm0 = _r118_cfg(self.fa4, self.plans[0])
                b4_diag_all = b4_r118_on and (os.environ.get("H3_R118_DIAG_ALL_LAYERS", "0").strip() != "0")
                if b4_r118_on:
                    if b4_diag_all:
                        if getattr(self, "_r118_diag_certs", None) is None or len(self._r118_diag_certs) != n_layers:
                            self._r118_diag_certs = [(self.fa4.R118Cert(fa_q), self.fa4.R118Cert(fa_q)) for _ in range(n_layers)]
                    elif getattr(self, "_r118_cert_slots", None) is None:
                        self._r118_cert_slots = (self.fa4.R118Cert(fa_q), self.fa4.R118Cert(fa_q))
        except BaseException as exc:  # noqa: BLE001
            self._step_swap_p2p_ops = None
            r110_post_ok = 0
            r110_post_exc = exc
        if self.cpu_group is not None:
            if not bool(_vote([int(r110_post_ok)], self.cpu_group)[0]):
                self._step_swap_p2p_ops = None
                if r110_post_exc is not None:
                    raise r110_post_exc
                raise RuntimeError("B4 Hybrid-DP peer failed during R110 post-vote setup before P2P")
        elif r110_post_exc is not None:
            self._step_swap_p2p_ops = None
            raise r110_post_exc

        # Layer 0 prologue: mod1(mode=1) for both local images; swap peer(0) if res_layers == 0; assemble wq(0) if non-dual.
        if antiphase and self.rank == 1:
            return self._run_body_antiphase_r1(
                u0, u1, r_cur, r_alt, idx_b, rope_cur, h_cur, adaln,
                qkv0, ao0, fc1_0, m0, qkv1, ao1, fc1_1, m1, mlp0, mlp1,
                m_qkv_head, m_fc1_head, nb_full, nb_qs, nb_qs_s2, nb_qs_s4, has_nblk, _mm_part,
                layer_pairs, layer_meta,
            )
        if has_nblk:
            aiv.set_aiv_nblk(nb_full)
        if self.res_layers == 0:
            ev["sw_go"].record(work_s)
            c_s.wait_event(ev["sw_go"])
            with torch.npu.stream(c_s):
                self._swap_peer(0, 0)
                pb_ev[0].record(c_s)

        for j in range(2):
            aiv.mod_5376(
                r_alt[j], h_cur[j], r_cur[j], b0_a2, r_cur[j],
                b0_n1_w, b0_a0, b0_a1, idx_b[j], eps0, 1,
            )
        if self.res_layers == 0:
            work_s.wait_event(pb_ev[0])
        if not use_dual:
            wq0_a, wq0_b = wq0_pair
            aiv.bf16_nz_interleave_n(wq0_a, wq0_b, self.wq_nz, 3, 224 * 336)
        ev["m2"].record(work_s)
        if use_decoupled_r72:
            # #13 R113_DECOUPLED_R72 (img0-FIRST, img1-SECOND -> exact 0-ULP parity with v44 even when u0 != u1!):
            # 100% fused R72 (QKV0, QKV1, FC1_0, FC1_1) + unsplit AO0/AO1 + standalone FA4(0)/FA4(1)
            # with ZERO Mode-1 AuxGemm L2 thrashing and ZERO AIV overlap on FA4/R72!
            # Views d_ao0/d_ao1/d_mlp0/d_mlp1, layer_meta, and layer_pairs were all pre-built inside r110_post_ok above.
            def _dec_fire_swap(k_sw: int):
                sl = k_sw % n_slots
                sw_go_ev[sl].record(work_s)
                c_s.wait_event(sw_go_ev[sl])
                with torch.npu.stream(c_s):
                    self._swap_peer(k_sw, sl)
                    pb_ev[sl].record(c_s)

            if b4_dec_ap == 2 and self.rank == 1:
                # TRUE Half-Layer Anti-Phase Rank-1 Decoupled R72 (~82 ms phase shift -> cuts lockstep FA+FA
                # overlap from 66 ms/L to ~6 ms/L, 0 exposed mod_5376, 0 extra HBM, 0-ULP bit-identical!):
                #   Prologue: img0 solo through Layer 0 (swaps k=1 if res_layers <= 1).
                #   Steady-state iter i=0..n_layers-2: A = img1@L_i, B = img0@L_{i+1}
                #     Slot 1..2: QKV(img1, L_i) -> FA(img1, L_i)
                #     Slot 3:    AO(img1, L_i) -> d_ao1 || mod_mlp(img0, L_i->L_{i+1}) reading d_m0
                #     Slot 4..5: QKV(img0, L_{i+1}) -> FA(img0, L_{i+1})
                #     Slot 6:    AO(img0, L_{i+1}) -> d_ao0 || mod_attn(img1, L_i) reading d_ao1
                #     Slot 7:    FC1(img1, L_i) -> d_mlp1
                #     Slot 8:    FC2(img1, L_i) -> d_m1 [LAST USE L_i] || mod_attn(img0, L_{i+1}) reading d_ao0
                #     Swap k=i+2 on c_s (paired 1-to-1 with Rank 0 Layer i+1 Slot 3 AO0!)
                #     Slot 9:    FC1(img0, L_{i+1}) -> d_mlp0
                #     Slot 10:   FC2(img0, L_{i+1}) -> d_m0 || mod_mlp(img1, L_i->L_{i+1}) reading d_m1
                #   Epilogue: img1 solo Layer last_i + img0 final residual (mode=2) during AO(img1, last_i).
                eps0_n1, eps0_n2, eps0_qk, w0_n1, w0_n2, w0_qn, w0_kn = layer_meta[0]
                r110_m0, r110_s0 = r110_policy[0]
                use_cert_0 = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_m0 == 0)
                cert0_0 = (self._r118_diag_certs[0][0] if b4_diag_all else self._r118_cert_slots[0]) if use_cert_0 else None
                wq0_a, wq0_b = layer_pairs[0][0]
                if use_cert_0:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[0], wq0_a, wq0_b, rope_cur[0],
                        w0_qn, w0_kn, u0, hr_alloc, eps0_qk, _Q_SCALE_128,
                        3, 0, True, cert0_0,
                    )
                    self.plans[0].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert0_0, b4_r118_cs, b4_r118_fm0)
                else:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[0], wq0_a, wq0_b, rope_cur[0],
                        w0_qn, w0_kn, u0, hr_alloc, eps0_qk, _Q_SCALE_128,
                        3, 0, True,
                    )
                    if r110_gate_ok:
                        self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m0, r110_s0)
                    else:
                        self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)
                _mm_part(fa_o_2d, 0, 1, 1, d_ao0, self.wo_nz)
                if has_nblk:
                    aiv.set_aiv_nblk(nb_full)
                aiv.mod_5376(
                    r_alt[0], h_cur[0], r_cur[0], adaln[0, 2], d_ao0,
                    w0_n2, adaln[0, 3], adaln[0, 4], idx_b[0], eps0_n2, 0,
                )
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                wf10_a, wf10_b = layer_pairs[0][2]
                self.plans[0].run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_cur[0], wf10_a, wf10_b,
                    d_mlp0, 2, r113_bn, r113_gm,
                )
                if 1 >= self.res_layers:
                    _dec_fire_swap(1)
                _mm_part(d_mlp0, 0, 3, 1, d_m0, self.wf2_nz)
                ev["m2"].record(work_s)

                for i in range(n_layers - 1):
                    j_next = i + 1
                    _, eps_n2_a, eps_qk_a, _, w_n2_a, w_qn_a, w_kn_a = layer_meta[i]
                    eps_n1_b, eps_n2_b, eps_qk_b, w_n1_b, w_n2_b, w_qn_b, w_kn_b = layer_meta[j_next]
                    r110_ma, r110_sa = r110_policy[i]
                    r110_mb, r110_sb = r110_policy[j_next]
                    use_cert_a = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_ma == 0)
                    use_cert_b = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_mb == 0)
                    cert_a = (self._r118_diag_certs[i][1] if b4_diag_all else self._r118_cert_slots[1]) if use_cert_a else None
                    cert_b = (self._r118_diag_certs[j_next][0] if b4_diag_all else self._r118_cert_slots[0]) if use_cert_b else None

                    if i > 0:
                        work_s.wait_event(ev["c1"])

                    # Slot 1..2: R72 QKV(img1, L_i) -> FA4(img1, L_i)
                    wqa_a, wqa_b = layer_pairs[i][0]
                    if use_cert_a:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[1], wqa_a, wqa_b, rope_cur[1],
                            w_qn_a, w_kn_a, u1, hr_alloc, eps_qk_a, _Q_SCALE_128,
                            3, 0, True, cert_a,
                        )
                        self.plans[1].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert_a, b4_r118_cs, b4_r118_fm0)
                    else:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[1], wqa_a, wqa_b, rope_cur[1],
                            w_qn_a, w_kn_a, u1, hr_alloc, eps_qk_a, _Q_SCALE_128,
                            3, 0, True,
                        )
                        if r110_gate_ok:
                            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_ma, r110_sa)
                        else:
                            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)

                    # Slot 3: AO(img1, L_i) -> d_ao1 (slab_b) || mod_mlp(img0, L_i->L_{i+1}) reading d_m0 (slab_a)
                    ev["q1"].record(work_s)
                    _mm_part(fa_o_2d, i, 1, 1, d_ao1, self.wo_nz)
                    q_s.wait_event(ev["q1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        aiv.mod_5376(
                            r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], d_m0,
                            w_n1_b, adaln[j_next, 0], adaln[j_next, 1], idx_b[0], eps_n1_b, 0,
                        )
                        ev["c0"].record(q_s)
                    r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    work_s.wait_event(ev["c0"])
                    if j_next >= self.res_layers:
                        work_s.wait_event(pb_ev[j_next % n_slots])

                    # Slot 4..5: R72 QKV(img0, L_{i+1}) -> FA4(img0, L_{i+1})
                    wqb_a, wqb_b = layer_pairs[j_next][0]
                    if use_cert_b:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[0], wqb_a, wqb_b, rope_cur[0],
                            w_qn_b, w_kn_b, u0, hr_alloc, eps_qk_b, _Q_SCALE_128,
                            3, 0, True, cert_b,
                        )
                        self.plans[0].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert_b, b4_r118_cs, b4_r118_fm0)
                    else:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[0], wqb_a, wqb_b, rope_cur[0],
                            w_qn_b, w_kn_b, u0, hr_alloc, eps_qk_b, _Q_SCALE_128,
                            3, 0, True,
                        )
                        if r110_gate_ok:
                            self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_mb, r110_sb)
                        else:
                            self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)

                    # Slot 6: AO(img0, L_{i+1}) -> d_ao0 (slab_a) || mod_attn(img1, L_i) reading d_ao1 (slab_b)
                    ev["o1"].record(work_s)
                    _mm_part(fa_o_2d, j_next, 1, 1, d_ao0, self.wo_nz)
                    q_s.wait_event(ev["o1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod1)
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], d_ao1,
                            w_n2_a, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2_a, 0,
                        )
                        ev["c1"].record(q_s)
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                    work_s.wait_event(ev["c1"])

                    # Slot 7: R72 FC1(img1, L_i) -> d_mlp1
                    wf1a_a, wf1a_b = layer_pairs[i][2]
                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[1], wf1a_a, wf1a_b,
                        d_mlp1, 2, r113_bn, r113_gm,
                    )

                    # Slot 8: FC2(img1, L_i) -> d_m1 (slab_b) [LAST USE L_i] || mod_attn(img0, L_{i+1}) reading d_ao0 (slab_a)
                    ev["o0"].record(work_s)
                    _mm_part(d_mlp1, i, 3, 1, d_m1, self.wf2_nz)
                    ev["m0"].record(work_s)
                    q_s.wait_event(ev["o0"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_t)
                        aiv.mod_5376(
                            r_alt[0], h_cur[0], r_cur[0], adaln[j_next, 2], d_ao0,
                            w_n2_b, adaln[j_next, 3], adaln[j_next, 4], idx_b[0], eps_n2_b, 0,
                        )
                        ev["c0"].record(q_s)
                    r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    k_swap = i + 2
                    if k_swap < n_layers and k_swap >= self.res_layers:
                        _dec_fire_swap(k_swap)
                    work_s.wait_event(ev["c0"])

                    # Slot 9: R72 FC1(img0, L_{i+1}) -> d_mlp0
                    wf1b_a, wf1b_b = layer_pairs[j_next][2]
                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[0], wf1b_a, wf1b_b,
                        d_mlp0, 2, r113_bn, r113_gm,
                    )

                    # Slot 10: FC2(img0, L_{i+1}) -> d_m0 (slab_a) || mod_mlp(img1, L_i->L_{i+1}) reading d_m1 (slab_b)
                    ev["f0"].record(work_s)
                    _mm_part(d_mlp0, j_next, 3, 1, d_m0, self.wf2_nz)
                    ev["m2"].record(work_s)
                    q_s.wait_event(ev["f0"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i, 5], d_m1,
                            w_n1_b, adaln[j_next, 0], adaln[j_next, 1], idx_b[1], eps_n1_b, 0,
                        )
                        ev["c1"].record(q_s)
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]

                # Epilogue: img1 solo Layer last_i + img0 final residual (mode=2) overlapped with AO(img1, last_i).
                last_i = n_layers - 1
                _, eps_l_n2, eps_l_qk, wl_n1, wl_n2, wl_qn, wl_kn = layer_meta[last_i]
                r110_ml, r110_sl = r110_policy[last_i]
                use_cert_l = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_ml == 0)
                cert_l = (self._r118_diag_certs[last_i][1] if b4_diag_all else self._r118_cert_slots[1]) if use_cert_l else None
                work_s.wait_event(ev["c1"])
                wql_a, wql_b = layer_pairs[last_i][0]
                if use_cert_l:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[1], wql_a, wql_b, rope_cur[1],
                        wl_qn, wl_kn, u1, hr_alloc, eps_l_qk, _Q_SCALE_128,
                        3, 0, True, cert_l,
                    )
                    self.plans[1].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert_l, b4_r118_cs, b4_r118_fm0)
                else:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[1], wql_a, wql_b, rope_cur[1],
                        wl_qn, wl_kn, u1, hr_alloc, eps_l_qk, _Q_SCALE_128,
                        3, 0, True,
                    )
                    if r110_gate_ok:
                        self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_ml, r110_sl)
                    else:
                        self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)
                ev["q1"].record(work_s)
                _mm_part(fa_o_2d, last_i, 1, 1, d_ao1, self.wo_nz)
                q_s.wait_event(ev["q1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod_mlp)
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[last_i, 5], d_m0,
                        wl_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[0], 1e-6, 2,
                    )
                    ev["c0"].record(q_s)
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                work_s.wait_event(ev["c0"])
                if has_nblk:
                    aiv.set_aiv_nblk(nb_full)
                aiv.mod_5376(
                    r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 2], d_ao1,
                    wl_n2, adaln[last_i, 3], adaln[last_i, 4], idx_b[1], eps_l_n2, 0,
                )
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                wf1l_a, wf1l_b = layer_pairs[last_i][2]
                self.plans[0].run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_cur[1], wf1l_a, wf1l_b,
                    d_mlp1, 2, r113_bn, r113_gm,
                )
                _mm_part(d_mlp1, last_i, 3, 1, d_m1, self.wf2_nz)
                aiv.mod_5376(
                    r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 5], d_m1,
                    wl_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[1], 1e-6, 2,
                )
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                return r_cur

            if b4_dec_ap == 1 and self.rank == 1:
                # Within-layer Img0-Full -> Img1-Full Rank-1 Decoupled R72 (0 prologue, 0 extra HBM, 0-ULP).
                for i in range(n_layers):
                    eps_n1, eps_n2, eps_qk, w_n1, w_n2, w_qn, w_kn = layer_meta[i]
                    swap_tgt = i + peer_lead
                    need_swap_nxt = (swap_tgt < n_layers) and (swap_tgt >= self.res_layers)
                    r110_m, r110_s = r110_policy[i]
                    use_b4_cert = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_m == 0)
                    cert0, cert1 = (self._r118_diag_certs[i] if b4_diag_all else self._r118_cert_slots) if use_b4_cert else (None, None)

                    if i > 0:
                        if i >= self.res_layers:
                            work_s.wait_event(pb_ev[i % n_slots])
                        work_s.wait_event(ev["c0"])

                    wq_a, wq_b = layer_pairs[i][0]
                    wf1_a, wf1_b = layer_pairs[i][2]
                    if use_b4_cert:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[0], wq_a, wq_b, rope_cur[0],
                            w_qn, w_kn, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                            3, 0, True, cert0,
                        )
                    else:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[0], wq_a, wq_b, rope_cur[0],
                            w_qn, w_kn, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                            3, 0, True,
                        )
                    if need_swap_nxt and b4_swap_slot == "fa":
                        _dec_fire_swap(swap_tgt)
                    if use_b4_cert:
                        self.plans[0].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert0, b4_r118_cs, b4_r118_fm0)
                    elif r110_gate_ok:
                        self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                    else:
                        self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)
                    if need_swap_nxt and b4_swap_slot == "ao":
                        _dec_fire_swap(swap_tgt)
                    if i > 0:
                        ev["q1"].record(work_s)
                    _mm_part(fa_o_2d, i, 1, 1, d_ao0, self.wo_nz)
                    if i > 0:
                        q_s.wait_event(ev["q1"])
                        with torch.npu.stream(q_s):
                            if has_nblk:
                                aiv.set_aiv_nblk(nb_qs_mod_mlp)
                            aiv.mod_5376(
                                r_alt[1], h_cur[1], r_cur[1], adaln[i - 1, 5], d_m1,
                                w_n1, adaln[i, 0], adaln[i, 1], idx_b[1], eps_n1, 0,
                            )
                            ev["c1"].record(q_s)
                        r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                        work_s.wait_event(ev["c1"])
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_full)
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[i, 2], d_ao0,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[0], eps_n2, 0,
                    )
                    r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[0], wf1_a, wf1_b,
                        d_mlp0, 2, r113_bn, r113_gm,
                    )
                    _mm_part(d_mlp0, i, 3, 1, d_m0, self.wf2_nz)
                    ev["m0"].record(work_s)

                    if use_b4_cert:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[1], wq_a, wq_b, rope_cur[1],
                            w_qn, w_kn, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                            3, 0, True, cert1,
                        )
                        self.plans[1].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert1, b4_r118_cs, b4_r118_fm0)
                    else:
                        self.plans[0].run_with_gemm_qkv_post(
                            fa_q, fa_k, fa_v, h_cur[1], wq_a, wq_b, rope_cur[1],
                            w_qn, w_kn, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                            3, 0, True,
                        )
                        if r110_gate_ok:
                            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                        else:
                            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)
                    ev["o1"].record(work_s)
                    _mm_part(fa_o_2d, i, 1, 1, d_ao1, self.wo_nz)
                    q_s.wait_event(ev["o1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        if i + 1 < n_layers:
                            nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = layer_meta[i + 1]
                            aiv.mod_5376(
                                r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], d_m0,
                                nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_b[0],
                                nxt_eps_n1, 0,
                            )
                        else:
                            aiv.mod_5376(
                                r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], d_m0,
                                w_n1, adaln[i, 0], adaln[i, 1], idx_b[0], 1e-6, 2,
                            )
                        ev["c0"].record(q_s)
                    r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    work_s.wait_event(ev["c0"])
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_full)
                    aiv.mod_5376(
                        r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], d_ao1,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2, 0,
                    )
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[1], wf1_a, wf1_b,
                        d_mlp1, 2, r113_bn, r113_gm,
                    )
                    if need_swap_nxt and b4_swap_slot == "fc2":
                        _dec_fire_swap(swap_tgt)
                    _mm_part(d_mlp1, i, 3, 1, d_m1, self.wf2_nz)
                    ev["m2"].record(work_s)

                last_i = n_layers - 1
                _, _, _, last_w_n1, _, _, _ = layer_meta[last_i]
                if has_nblk:
                    aiv.set_aiv_nblk(nb_full)
                aiv.mod_5376(
                    r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 5], d_m1,
                    last_w_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[1], 1e-6, 2,
                )
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                return r_cur

            dec_peer_lead = 1 if b4_dec_ap == 2 else peer_lead
            for i in range(n_layers):
                eps_n1, eps_n2, eps_qk, w_n1, w_n2, w_qn, w_kn = layer_meta[i]
                swap_tgt = i + dec_peer_lead
                need_swap_nxt = (swap_tgt < n_layers) and (swap_tgt >= self.res_layers)
                r110_m, r110_s = r110_policy[i]
                use_b4_cert = b4_r118_on and (not b4_r118_fm0) and (b4_r118_all or r110_m == 0)
                cert0, cert1 = (self._r118_diag_certs[i] if b4_diag_all else self._r118_cert_slots) if use_b4_cert else (None, None)

                if i > 0:
                    if i >= self.res_layers:
                        work_s.wait_event(pb_ev[i % n_slots])
                    work_s.wait_event(ev["c0"])

                # Slot 1: R72 QKV0 (q_s 100% idle!) -> writes directly into fa_q/fa_k/fa_v
                wq_a, wq_b = layer_pairs[i][0]
                if use_b4_cert:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[0], wq_a, wq_b, rope_cur[0],
                        w_qn, w_kn, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                        3, 0, True, cert0,
                    )
                else:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[0], wq_a, wq_b, rope_cur[0],
                        w_qn, w_kn, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                        3, 0, True,
                    )

                # Slot 2: Standalone FA4(img0) [|| peer swap when b4_swap_slot == "fa"]
                if need_swap_nxt and b4_swap_slot == "fa":
                    _dec_fire_swap(swap_tgt)
                if use_b4_cert:
                    self.plans[0].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert0, b4_r118_cs, b4_r118_fm0)
                elif r110_gate_ok:
                    self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                else:
                    self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)

                # Slot 3: AO0 (unsplit!) || mod_mlp(1, i-1) on q_s [|| peer swap when b4_swap_slot == "ao"]
                if need_swap_nxt and b4_swap_slot == "ao":
                    _dec_fire_swap(swap_tgt)
                if i > 0:
                    ev["q1"].record(work_s)
                _mm_part(fa_o_2d, i, 1, 1, d_ao0, self.wo_nz)
                if i > 0:
                    q_s.wait_event(ev["q1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i - 1, 5], d_m1,
                            w_n1, adaln[i, 0], adaln[i, 1], idx_b[1], eps_n1, 0,
                        )
                        ev["c1"].record(q_s)
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                    work_s.wait_event(ev["c1"])

                # Slot 4: R72 QKV1 (q_s 100% idle!) -> writes directly into fa_q/fa_k/fa_v
                if use_b4_cert:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[1], wq_a, wq_b, rope_cur[1],
                        w_qn, w_kn, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                        3, 0, True, cert1,
                    )
                else:
                    self.plans[0].run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_cur[1], wq_a, wq_b, rope_cur[1],
                        w_qn, w_kn, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                        3, 0, True,
                    )

                # Slot 5: Standalone FA4(img1) (explicit cert1 handed across plans[0] -> plans[1]!)
                if use_b4_cert:
                    self.plans[1].run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, cert1, b4_r118_cs, b4_r118_fm0)
                elif r110_gate_ok:
                    self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                else:
                    self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)

                # Slot 6: AO1 (unsplit!) || mod_attn(0, i) on q_s
                ev["o1"].record(work_s)
                _mm_part(fa_o_2d, i, 1, 1, d_ao1, self.wo_nz)
                q_s.wait_event(ev["o1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod1)
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[i, 2], d_ao0,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[0], eps_n2, 0,
                    )
                    ev["c0"].record(q_s)
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                work_s.wait_event(ev["c0"])

                # Slot 7: R72 FC1_0 -> SwiGLU (solo, q_s 100% idle!)
                wf1_a, wf1_b = layer_pairs[i][2]
                self.plans[0].run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_cur[0], wf1_a, wf1_b,
                    d_mlp0, 2, r113_bn, r113_gm,
                )

                if r113_fc2_pair:
                    # Pair FC1_1 right after FC1_0 and FC2_0 right before FC2_1 (preserves W_FC2 154 MiB L2 warmth!)
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_full)
                    aiv.mod_5376(
                        r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], d_ao1,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2, 0,
                    )
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[1], wf1_a, wf1_b,
                        d_mlp1, 2, r113_bn, r113_gm,
                    )
                    if need_swap_nxt and b4_swap_slot == "fc2":
                        _dec_fire_swap(swap_tgt)
                    _mm_part(d_mlp0, i, 3, 1, d_m0, self.wf2_nz)
                    ev["m0"].record(work_s)
                    _mm_part(d_mlp1, i, 3, 1, d_m1, self.wf2_nz)
                    ev["m2"].record(work_s)
                else:
                    # Zero exposed AIV: Slot 8 FC2_0 || mod_attn(1, i) -> Slot 9 R72 FC1_1 -> Slot 10 FC2_1 || mod_mlp(0, i)
                    if need_swap_nxt and b4_swap_slot == "fc2":
                        _dec_fire_swap(swap_tgt)
                    ev["o0"].record(work_s)
                    _mm_part(d_mlp0, i, 3, 1, d_m0, self.wf2_nz)
                    ev["m0"].record(work_s)
                    q_s.wait_event(ev["o0"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_t)
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], d_ao1,
                            w_n2, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2, 0,
                        )
                        ev["c1"].record(q_s)
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                    work_s.wait_event(ev["c1"])

                    self.plans[0].run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, h_cur[1], wf1_a, wf1_b,
                        d_mlp1, 2, r113_bn, r113_gm,
                    )
                    ev["f0"].record(work_s)
                    _mm_part(d_mlp1, i, 3, 1, d_m1, self.wf2_nz)
                    ev["m2"].record(work_s)

                q_s.wait_event(ev["m0"] if r113_fc2_pair else ev["f0"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod_mlp)
                    if i + 1 < n_layers:
                        nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = layer_meta[i + 1]
                        aiv.mod_5376(
                            r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], d_m0,
                            nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_b[0],
                            nxt_eps_n1, 0,
                        )
                    else:
                        aiv.mod_5376(
                            r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], d_m0,
                            w_n1, adaln[i, 0], adaln[i, 1], idx_b[0], 1e-6, 2,
                        )
                    ev["c0"].record(q_s)
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]

            last_i = n_layers - 1
            _, _, _, last_w_n1, _, _, _ = layer_meta[last_i]
            if has_nblk:
                aiv.set_aiv_nblk(nb_full)
            aiv.mod_5376(
                r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 5], d_m1,
                last_w_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[1], 1e-6, 2,
            )
            r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
            work_s.wait_event(ev["c0"])
            if b4_diag_all and (not b4_r118_fm0) and self.rank == 0 and not getattr(self, "_r118_diag_dumped", False):
                work_s.synchronize()
                _r118_rows = []
                for _li in range(n_layers):
                    _rm, _ = r110_policy[_li]
                    if b4_r118_all or _rm == 0:
                        _d0 = self._r118_diag_certs[_li][0].read_diag()
                        _d1 = self._r118_diag_certs[_li][1].read_diag()
                        _mc0 = max(((float(q) * float(k)) ** 0.5 for q, k in zip(_d0["head_q2_max"], _d0["head_k2_max"])), default=0.0)
                        _mc1 = max(((float(q) * float(k)) ** 0.5 for q, k in zip(_d1["head_q2_max"], _d1["head_k2_max"])), default=0.0)
                        _r118_rows.append(
                            f"L{_li:02d}(u={_d0['unsafe_count']}/{_d1['unsafe_count']},cs={max(_mc0,_mc1):.1f})"
                        )
                _safe_log(f"rank=0 B4 R118_DIAG n={len(_r118_rows)}: " + " ".join(_r118_rows))
                self._r118_diag_dumped = True
            return r_cur

        for i in range(n_layers):
            eps_n1, eps_n2, eps_qk, w_n1, w_n2, w_qn, w_kn = layer_meta[i]
            swap_tgt = i + peer_lead
            nxt_slot = swap_tgt % n_slots
            need_swap_nxt = (swap_tgt < n_layers) and (swap_tgt >= self.res_layers)

            if use_r72_qkv0:
                # Zero-collision R72 QKV0->QKRoPE:
                #   Slot 1: qkv1[:m_qkv_head] [Pure Cube] || mod_mlp(0, i-1) on q_s (reading m0 -> h_cur[0])
                #   Slot 2: wait ev["c0"] (q_s 100% idle!) -> R72 QKV0->QKRoPE directly into fa_q/fa_k/fa_v!
                if i > 0:
                    if i >= self.res_layers:
                        work_s.wait_event(pb_ev[i % n_slots])
                    work_s.wait_event(ev["c1"])
                if need_swap_nxt and swap_slot == "cube":
                    sw_go_ev[nxt_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[nxt_slot])
                    with torch.npu.stream(c_s):
                        self._swap_peer(swap_tgt, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)
                _mm_part(h_cur[1][:m_qkv_head], i, 0, 3, qkv1[:m_qkv_head], self.wq_nz)
                if i > 0:
                    q_s.wait_event(ev["m0"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        aiv.mod_5376(
                            r_alt[0], h_cur[0], r_cur[0], adaln[i - 1, 5], m0,
                            w_n1, adaln[i, 0], adaln[i, 1], idx_b[0], eps_n1, 0,
                        )
                        ev["c0"].record(q_s)
                    r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                    work_s.wait_event(ev["c0"])
                wq_a, wq_b = layer_pairs[i][0]
                self.plans[0].run_with_gemm_qkv_post(
                    fa_q, fa_k, fa_v, h_cur[0], wq_a, wq_b, rope_cur[0],
                    w_qn, w_kn, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                    3, 0, True,
                )
            else:
                # Slot 1: qkv0(i) [Pure Cube, dual-NZ or assembled] || mod_mlp(1, i-1) [+ wo/wf1 assembly if non-dual] on q_s
                if i > 0:
                    if use_dual:
                        if i >= self.res_layers:
                            work_s.wait_event(pb_ev[i % n_slots])
                    else:
                        work_s.wait_event(ev["wq"])
                    work_s.wait_event(ev["c0"])
                _mm_part(h_cur[0], i, 0, 3, qkv0, self.wq_nz)
                if (not use_dual) or i > 0:
                    q_s.wait_event(ev["m2"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_mod_mlp)
                        if i > 0:
                            aiv.mod_5376(
                                r_alt[1], h_cur[1], r_cur[1], adaln[i - 1, 5], m1,
                                w_n1, adaln[i, 0], adaln[i, 1], idx_b[1], eps_n1, 0,
                            )
                            ev["c1"].record(q_s)
                        if not use_dual:
                            wo_a, wo_b = layer_pairs[i][1]
                            wf1_a, wf1_b = layer_pairs[i][2]
                            aiv.bf16_nz_cat_k(wo_a, wo_b, self.wo_nz, 336, 224)
                            ev["wo"].record(q_s)
                            aiv.bf16_nz_interleave_n(wf1_a, wf1_b, self.wf1_nz, 2, 448 * 336)
                            ev["wf1"].record(q_s)
                if i > 0:
                    r_cur[1], r_alt[1] = r_alt[1], r_cur[1]

                # Slot 2: qkv1(i) [full or head slice] || qkv_bnsd(0, i) [+ wf2(i) if non-dual] on q_s
                ev["q0"].record(work_s)
                if i > 0:
                    work_s.wait_event(ev["c1"])
                if need_swap_nxt and swap_slot == "cube":
                    sw_go_ev[nxt_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[nxt_slot])
                    with torch.npu.stream(c_s):
                        self._swap_peer(swap_tgt, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)
                if do_cosched:
                    if m_qkv_head > 0:
                        _mm_part(h_cur[1][:m_qkv_head], i, 0, 3, qkv1[:m_qkv_head], self.wq_nz)
                else:
                    _mm_part(h_cur[1], i, 0, 3, qkv1, self.wq_nz)
                q_s.wait_event(ev["q0"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s2)
                    aiv.qkv_bnsd_bf16_scaled(
                        qkv0, rope_cur[0], w_qn, w_kn,
                        fa_q, fa_k, fa_v, u0, hr_alloc, eps_qk, _Q_SCALE_128,
                    )
                    ev["a0"].record(q_s)
                    if not use_dual:
                        wf2_a, wf2_b = layer_pairs[i][3]
                        aiv.bf16_nz_cat_k(wf2_a, wf2_b, self.wf2_nz, 336, 448)
                        ev["wf2"].record(q_s)
                work_s.wait_event(ev["a0"])

            # Slot 3: 56H FA4-BF16(img0) [+ co-scheduled qkv1 tail when do_cosched]
            if need_swap_nxt and swap_slot == "fa":
                sw_go_ev[nxt_slot].record(work_s)
                c_s.wait_event(sw_go_ev[nxt_slot])
                with torch.npu.stream(c_s):
                    self._swap_peer(swap_tgt, nxt_slot)
                    pb_ev[nxt_slot].record(c_s)
            r110_m, r110_s = r110_policy[i]
            if do_cosched:
                if use_dual:
                    wq_a, wq_b = layer_pairs[i][0]
                    if r110_gate_ok:
                        self.plans[0].run_with_gemm_dual(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[1][m_qkv_head:], wq_a, wq_b, qkv1[m_qkv_head:], 1, 3,
                            0, 0, r110_m, r110_s,
                        )
                    else:
                        self.plans[0].run_with_gemm_dual(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[1][m_qkv_head:], wq_a, wq_b, qkv1[m_qkv_head:], 1, 3,
                        )
                else:
                    if r110_gate_ok:
                        self.plans[0].run_with_gemm(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[1][m_qkv_head:], self.wq_nz, qkv1[m_qkv_head:], 1,
                            0, 0, r110_m, r110_s,
                        )
                    else:
                        self.plans[0].run_with_gemm(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[1][m_qkv_head:], self.wq_nz, qkv1[m_qkv_head:], 1,
                        )
            else:
                if r110_gate_ok:
                    self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                else:
                    self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)

            # Slot 4 + Slot 5 + Slot 6 + Slot 7
            if not use_dual:
                work_s.wait_event(ev["wo"])
            ev["q1"].record(work_s)
            if do_cosched:
                if need_swap_nxt and swap_slot == "antiphase":
                    sw_go_ev[nxt_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[nxt_slot])
                    with torch.npu.stream(c_s):
                        self._swap_peer(swap_tgt, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)
                # Slot 4a: ao0[:m_fc1_head] (into mlp1_full, 0 extra HBM) || qkv_bnsd(1) on q_s
                _mm_part(fa_o_2d[:m_fc1_head], i, 1, 1, ao0[:m_fc1_head], self.wo_nz)
                ev["o0h"].record(work_s)
                q_s.wait_event(ev["q1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s4)
                    aiv.qkv_bnsd_bf16_scaled(
                        qkv1, rope_cur[1], w_qn, w_kn,
                        fa_q, fa_k, fa_v, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                    )
                    ev["a1"].record(q_s)
                    q_s.wait_event(ev["o0h"])
                    aiv.mod_5376(
                        r_alt[0][:m_fc1_head], h_cur[0][:m_fc1_head], r_cur[0][:m_fc1_head],
                        adaln[i, 2], ao0[:m_fc1_head], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_b[0][:m_fc1_head], eps_n2, 0,
                    )
                    ev["c0h"].record(q_s)
                # Slot 4b: ao0[m_fc1_head:] hides mod_5376(0, head) with 0 ms exposed latency
                _mm_part(fa_o_2d[m_fc1_head:], i, 1, 1, ao0[m_fc1_head:], self.wo_nz)
                work_s.wait_event(ev["a1"])
                work_s.wait_event(ev["c0h"])
                if not use_dual:
                    work_s.wait_event(ev["wf1"])

                # Slot 5: 56H FA4-BF16(img1) + co-scheduled fc1_0[:m_fc1_head]
                if use_dual:
                    wf1_a, wf1_b = layer_pairs[i][2]
                    if r110_gate_ok:
                        self.plans[1].run_with_gemm_dual(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[0][:m_fc1_head], wf1_a, wf1_b, fc1_0[:m_fc1_head], 1, 2,
                            0, 0, r110_m, r110_s,
                        )
                    else:
                        self.plans[1].run_with_gemm_dual(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[0][:m_fc1_head], wf1_a, wf1_b, fc1_0[:m_fc1_head], 1, 2,
                        )
                else:
                    if r110_gate_ok:
                        self.plans[1].run_with_gemm(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[0][:m_fc1_head], self.wf1_nz, fc1_0[:m_fc1_head], 1,
                            0, 0, r110_m, r110_s,
                        )
                    else:
                        self.plans[1].run_with_gemm(
                            fa_q, fa_k, fa_v, fa_o, 1.0,
                            h_cur[0][:m_fc1_head], self.wf1_nz, fc1_0[:m_fc1_head], 1,
                        )

                # Slot 6: ao1(i) [Pure Cube, dual-NZ or assembled] || mod_attn(0, tail) on q_s
                ev["o0"].record(work_s)
                _mm_part(fa_o_2d, i, 1, 1, ao1, self.wo_nz)
                q_s.wait_event(ev["o0"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod_t)
                    aiv.mod_5376(
                        r_alt[0][m_fc1_head:], h_cur[0][m_fc1_head:], r_cur[0][m_fc1_head:],
                        adaln[i, 2], ao0[m_fc1_head:], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_b[0][m_fc1_head:], eps_n2, 0,
                    )
                    ev["c0"].record(q_s)
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                work_s.wait_event(ev["c0"])

                # Slot 7: fc1_0[m_fc1_head:] [Pure Cube] || mod_attn(1, i) on q_s || swap on c_s
                ev["o1"].record(work_s)
                if need_swap_nxt and swap_slot == "fc1":
                    sw_go_ev[nxt_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[nxt_slot])
                    if not use_dual:
                        c_s.wait_event(ev["wf2"])
                    with torch.npu.stream(c_s):
                        self._swap_peer(swap_tgt, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)
                _mm_part(h_cur[0][m_fc1_head:], i, 2, 2, fc1_0[m_fc1_head:], self.wf1_nz)
                q_s.wait_event(ev["o1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod1)
                    aiv.mod_5376(
                        r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], ao1,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2, 0,
                    )
                    ev["c1"].record(q_s)
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                work_s.wait_event(ev["c1"])
            else:
                # Slot 4: ao0(i) [Pure Cube, 0-copy from fa_o] || qkv_bnsd(1, i) on q_s
                _mm_part(fa_o_2d, i, 1, 1, ao0, self.wo_nz)
                q_s.wait_event(ev["q1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s4)
                    aiv.qkv_bnsd_bf16_scaled(
                        qkv1, rope_cur[1], w_qn, w_kn,
                        fa_q, fa_k, fa_v, u1, hr_alloc, eps_qk, _Q_SCALE_128,
                    )
                    ev["a1"].record(q_s)
                work_s.wait_event(ev["a1"])

                # Slot 5: Clean 56H FA4-BF16(img1)
                if r110_gate_ok:
                    self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m, r110_s)
                else:
                    self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)

                # Slot 6: ao1(i) [Pure Cube, HOT L2 wo] || mod_attn(0, i) on q_s
                ev["o0"].record(work_s)
                _mm_part(fa_o_2d, i, 1, 1, ao1, self.wo_nz)
                q_s.wait_event(ev["o0"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs)
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[i, 2], ao0,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[0], eps_n2, 0,
                    )
                    ev["c0"].record(q_s)
                r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
                work_s.wait_event(ev["c0"])

                # Slot 7: fc1_0(i) [Pure Cube] || mod_attn(1, i) on q_s || swap(i+1) on c_s
                if not use_dual:
                    work_s.wait_event(ev["wf1"])
                ev["o1"].record(work_s)
                if need_swap_nxt and swap_slot == "fc1":
                    sw_go_ev[nxt_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[nxt_slot])
                    if not use_dual:
                        c_s.wait_event(ev["wf2"])
                    with torch.npu.stream(c_s):
                        self._swap_peer(swap_tgt, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)
                _mm_part(h_cur[0], i, 2, 2, fc1_0, self.wf1_nz)
                q_s.wait_event(ev["o1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs)
                    aiv.mod_5376(
                        r_alt[1], h_cur[1], r_cur[1], adaln[i, 2], ao1,
                        w_n2, adaln[i, 3], adaln[i, 4], idx_b[1], eps_n2, 0,
                    )
                    ev["c1"].record(q_s)
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                work_s.wait_event(ev["c1"])

            # Slot 8 & Slot 9: R72 Mode-3 Fused FC1_1->SwiGLU + Companion SW0 (0-ULP, eliminates 3.79 GB/L fc1_1!)
            if use_r72_qkv0:
                self.plans[0].run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_cur[1], wf1_a, wf1_b,
                    mlp1, 2, r72_fc1_bn, r72_fc1_gm, fc1_0, mlp0,
                )
                # Run FC2_1 first (m1 = slab_b[:5376M] disjoint from mlp1 = slab_b[5376M:19712M]),
                # then FC2_0 || mod_mlp(1) on q_s -> mod_mlp(0) overlaps next layer's QKV1_head!
                _mm_part(mlp1, i, 3, 1, m1, self.wf2_nz)
                ev["m2"].record(work_s)
                _mm_part(mlp0, i, 3, 1, m0, self.wf2_nz)
                ev["m0"].record(work_s)
                q_s.wait_event(ev["m2"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_mod_mlp)
                    if i + 1 < n_layers:
                        nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = layer_meta[i + 1]
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i, 5], m1,
                            nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_b[1],
                            nxt_eps_n1, 0,
                        )
                    else:
                        aiv.mod_5376(
                            r_alt[1], h_cur[1], r_cur[1], adaln[i, 5], m1,
                            w_n1, adaln[i, 0], adaln[i, 1], idx_b[1], 1e-6, 2,
                        )
                    ev["c1"].record(q_s)
                r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
                continue
            elif use_r72_fc1:
                self.plans[0].run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_cur[1], wf1_a, wf1_b,
                    mlp1, 2, r72_fc1_bn, r72_fc1_gm, fc1_0, mlp0,
                )
                _mm_part(mlp0, i, 3, 1, m0, self.wf2_nz)
            else:
                # Slot 8: fc1_1(i) [Pure Cube] || swiglu_bf16(0) on q_s
                ev["f0"].record(work_s)
                _mm_part(h_cur[1], i, 2, 2, fc1_1, self.wf1_nz)
                q_s.wait_event(ev["f0"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_sw0)
                    aiv.swiglu_bf16(fc1_0, mlp0)
                    ev["sw0"].record(q_s)
                    if (not use_dual) and i + 1 < n_layers:
                        if need_swap_nxt:
                            q_s.wait_event(pb_ev[nxt_slot])
                        wqn_a, wqn_b = layer_pairs[i + 1][0]
                        aiv.bf16_nz_interleave_n(wqn_a, wqn_b, self.wq_nz, 3, 224 * 336)
                        ev["wq"].record(q_s)
                work_s.wait_event(ev["sw0"])

                # Slot 9: fc2_0(i) [Pure Cube] || swiglu_bf16(1) on q_s
                ev["f1"].record(work_s)
                if not use_dual:
                    work_s.wait_event(ev["wf2"])
                _mm_part(mlp0, i, 3, 1, m0, self.wf2_nz)
                q_s.wait_event(ev["f1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_sw1)
                    aiv.swiglu_bf16(fc1_1, mlp1)
                    ev["sw1"].record(q_s)
                work_s.wait_event(ev["sw1"])

            # Slot 10: fc2_1(i) [Pure Cube] || mod_mlp(0, i) on q_s
            ev["m0"].record(work_s)
            _mm_part(mlp1, i, 3, 1, m1, self.wf2_nz)
            if i + 1 < n_layers:
                ev["m2"].record(work_s)
            q_s.wait_event(ev["m0"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs_mod_mlp)
                if i + 1 < n_layers:
                    nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = layer_meta[i + 1]
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], m0,
                        nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_b[0],
                        nxt_eps_n1, 0,
                    )
                else:
                    aiv.mod_5376(
                        r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], m0,
                        w_n1, adaln[i, 0], adaln[i, 1], idx_b[0], 1e-6, 2,
                    )
                ev["c0"].record(q_s)
            r_cur[0], r_alt[0] = r_alt[0], r_cur[0]

        # Epilogue: finish the pending image's last residual update, then drain helper streams.
        last_i = n_layers - 1
        _, _, _, last_w_n1, _, _, _ = layer_meta[last_i]
        if has_nblk:
            aiv.set_aiv_nblk(nb_full)
        if use_r72_qkv0:
            aiv.mod_5376(
                r_alt[0], h_cur[0], r_cur[0], adaln[last_i, 5], m0,
                last_w_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[0], 1e-6, 2,
            )
            r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
            work_s.wait_event(ev["c1"])
        else:
            aiv.mod_5376(
                r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 5], m1,
                last_w_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[1], 1e-6, 2,
            )
            r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
            work_s.wait_event(ev["c0"])
        return r_cur

    def _run_body_antiphase_r1(
        self, u0, u1, r_cur, r_alt, idx_b, rope_cur, h_cur, adaln,
        qkv0, ao0, fc1_0, m0, qkv1, ao1, fc1_1, m1, mlp0, mlp1,
        m_qkv_head, m_fc1_head, nb_full, nb_qs, nb_qs_s2, nb_qs_s4, has_nblk, _mm_part,
        layer_pairs=None, layer_meta=None,
    ):
        """Rank-1 0-idle-tail half-layer Anti-Phase B4 schedule (staggers FA+Aux vs Rank-0 Pure-GEMM under 750W TDP).

        Prologue runs img0 solo through Layer 0 (into m1); steady-state iter i=0..48 pairs A=img1@L_i with B=img0@L_{i+1};
        epilogue runs img0 final residual + img1 solo through Layer 49.
        P2P swap k=res_layers..49 fires at iter (k-2) Slot 10 (after fc2A frees peer_bufs[k&1]), paired 1-to-1 with
        Rank-0's Layer (k-1) Slot 4. Exact 0-ULP bit-for-bit parity with in-phase schedule and 0 extra HBM.
        """
        import torch

        aiv = self.aiv
        blocks = self.blocks
        n_layers = len(blocks)
        work_s, q_s, c_s = self.work_s, self.q_s, self.c_s
        ev = self.evs
        n_slots = self.peer_slots
        pb_ev = self.pb_ev
        sw_go_ev = self.sw_go_ev
        ap_lead = min(n_slots - 2, self.res_layers) if (n_slots >= 4 and self.res_layers >= 2) else 1
        fa_q, fa_k, fa_v, fa_o = self.fa_q, self.fa_k, self.fa_v, self.fa_o
        fa_o_2d = self._fa_o_2d
        hr_alloc = self.hr
        if layer_meta is None:
            layer_meta = tuple(
                (
                    float(_blk.norm1.variance_epsilon),
                    float(_blk.norm2.variance_epsilon),
                    float(_blk.attn.q_norm.variance_epsilon),
                    _blk.norm1.weight,
                    _blk.norm2.weight,
                    _blk.attn.q_norm.weight,
                    _blk.attn.k_norm.weight,
                )
                for _blk in blocks
            )
        if layer_pairs is None:
            layer_pairs = tuple(tuple(self._pair(_li, _wi) for _wi in range(4)) for _li in range(n_layers))

        if has_nblk:
            aiv.set_aiv_nblk(nb_full)
        if self.res_layers == 0:
            ev["sw_go"].record(work_s)
            c_s.wait_event(ev["sw_go"])
            with torch.npu.stream(c_s):
                self._swap_peer(0, 0)
                pb_ev[0].record(c_s)

        eps0_n1, eps0_n2, eps0_qk, w0_n1, w0_n2, w0_qn, w0_kn = layer_meta[0]
        for j in range(2):
            aiv.mod_5376(
                r_alt[j], h_cur[j], r_cur[j], adaln[0, 2], r_cur[j],
                w0_n1, adaln[0, 0], adaln[0, 1], idx_b[j], eps0_n1, 1,
            )
        if self.res_layers == 0:
            work_s.wait_event(pb_ev[0])

        ap_r110_ok = bool(getattr(self, "_r110_gate_ok", False))
        ap_r110_policy = getattr(self, "_r110_policy", None) or [(0, 0.0)] * n_layers
        # Prologue: img0 (loc=0) full Layer 0 solo -> fc2 into m1 (consumed by iter 0 Slot 1 mod_mlp!)
        _mm_part(h_cur[0], 0, 0, 3, qkv0, None)
        aiv.qkv_bnsd_bf16_scaled(
            qkv0, rope_cur[0], w0_qn, w0_kn,
            fa_q, fa_k, fa_v, u0, hr_alloc, eps0_qk, _Q_SCALE_128,
        )
        if ap_r110_ok:
            r110_m0, r110_s0 = ap_r110_policy[0]
            self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_m0, r110_s0)
        else:
            self.plans[0].run(fa_q, fa_k, fa_v, fa_o, 1.0)
        _mm_part(fa_o_2d, 0, 1, 1, ao0, None)
        aiv.mod_5376(
            r_alt[0], h_cur[0], r_cur[0], adaln[0, 2], ao0,
            w0_n2, adaln[0, 3], adaln[0, 4], idx_b[0], eps0_n2, 0,
        )
        r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
        _mm_part(h_cur[0], 0, 2, 2, fc1_0, None)
        aiv.swiglu_bf16(fc1_0, mlp0)
        if self.res_layers <= 1:
            ev["sw_go"].record(work_s)
            c_s.wait_event(ev["sw_go"])
            with torch.npu.stream(c_s):
                self._swap_peer(1, 1)
                pb_ev[1].record(c_s)
        _mm_part(mlp0, 0, 3, 1, m1, None)
        ev["m2"].record(work_s)

        # Steady-state: iter i = 0..n_layers-2 pairs A=img1 (loc=1, Layer i) with B=img0 (loc=0, Layer i+1).
        for i in range(n_layers - 1):
            j_next = i + 1
            _, eps_n2_a, eps_qk_a, _, w_n2_a, w_qn_a, w_kn_a = layer_meta[i]
            eps_n1_b, eps_n2_b, eps_qk_b, w_n1_b, w_n2_b, w_qn_b, w_kn_b = layer_meta[j_next]

            # Slot 1: qkvA(img1, L_i) || mod_mlp(img0, from L_i m1 -> L_{i+1} norm1) on q_s
            if i > 0:
                work_s.wait_event(ev["c0"])
            _mm_part(h_cur[1], i, 0, 3, qkv0, None)
            q_s.wait_event(ev["m2"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.mod_5376(
                    r_alt[0], h_cur[0], r_cur[0], adaln[i, 5], m1,
                    w_n1_b, adaln[j_next, 0], adaln[j_next, 1], idx_b[0], eps_n1_b, 0,
                )
                ev["c1"].record(q_s)
            r_cur[0], r_alt[0] = r_alt[0], r_cur[0]

            # Slot 2: qkvB_head(img0, L_{i+1}) || qkv_bnsd(img1, L_i) on q_s
            ev["q0"].record(work_s)
            work_s.wait_event(ev["c1"])
            if j_next >= self.res_layers:
                work_s.wait_event(pb_ev[j_next % n_slots])
            if m_qkv_head > 0:
                _mm_part(h_cur[0][:m_qkv_head], j_next, 0, 3, qkv1[:m_qkv_head], None)
            q_s.wait_event(ev["q0"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs_s2)
                aiv.qkv_bnsd_bf16_scaled(
                    qkv0, rope_cur[1], w_qn_a, w_kn_a,
                    fa_q, fa_k, fa_v, u1, hr_alloc, eps_qk_a, _Q_SCALE_128,
                )
                ev["a0"].record(q_s)
            work_s.wait_event(ev["a0"])

            # Slot 3: FA56(img1, L_i) + co-scheduled qkvB_tail(img0, L_{i+1}) [+ FA-window swap when ap_lead >= 2]
            if ap_lead >= 2:
                k_swap = i + ap_lead
                if k_swap < n_layers and k_swap >= self.res_layers:
                    ks_slot = k_swap % n_slots
                    sw_go_ev[ks_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[ks_slot])
                    with torch.npu.stream(c_s):
                        self._swap_peer(k_swap, ks_slot)
                        pb_ev[ks_slot].record(c_s)
            wqb_a, wqb_b = layer_pairs[j_next][0]
            if ap_r110_ok:
                r110_ma, r110_sa = ap_r110_policy[i]
                self.plans[1].run_with_gemm_dual(
                    fa_q, fa_k, fa_v, fa_o, 1.0,
                    h_cur[0][m_qkv_head:], wqb_a, wqb_b, qkv1[m_qkv_head:], 1, 3,
                    0, 0, r110_ma, r110_sa,
                )
            else:
                self.plans[1].run_with_gemm_dual(
                    fa_q, fa_k, fa_v, fa_o, 1.0,
                    h_cur[0][m_qkv_head:], wqb_a, wqb_b, qkv1[m_qkv_head:], 1, 3,
                )

            # Slot 4a: aoA_head(img1, L_i) || qkv_bnsd(img0, L_{i+1}) + mod_attn(img1, L_i, head) on q_s
            ev["q1"].record(work_s)
            _mm_part(fa_o_2d[:m_fc1_head], i, 1, 1, ao0[:m_fc1_head], None)
            ev["o0h"].record(work_s)
            q_s.wait_event(ev["q1"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs_s4)
                aiv.qkv_bnsd_bf16_scaled(
                    qkv1, rope_cur[0], w_qn_b, w_kn_b,
                    fa_q, fa_k, fa_v, u0, hr_alloc, eps_qk_b, _Q_SCALE_128,
                )
                ev["a1"].record(q_s)
                q_s.wait_event(ev["o0h"])
                aiv.mod_5376(
                    r_alt[1][:m_fc1_head], h_cur[1][:m_fc1_head], r_cur[1][:m_fc1_head],
                    adaln[i, 2], ao0[:m_fc1_head], w_n2_a, adaln[i, 3], adaln[i, 4],
                    idx_b[1][:m_fc1_head], eps_n2_a, 0,
                )
                ev["c0h"].record(q_s)

            # Slot 4b: aoA_tail(img1, L_i)
            _mm_part(fa_o_2d[m_fc1_head:], i, 1, 1, ao0[m_fc1_head:], None)
            work_s.wait_event(ev["a1"])
            work_s.wait_event(ev["c0h"])

            # Slot 5: FA56(img0, L_{i+1}) + co-scheduled fc1A_head(img1, L_i)
            wf1a_a, wf1a_b = layer_pairs[i][2]
            if ap_r110_ok:
                r110_mb, r110_sb = ap_r110_policy[j_next]
                self.plans[0].run_with_gemm_dual(
                    fa_q, fa_k, fa_v, fa_o, 1.0,
                    h_cur[1][:m_fc1_head], wf1a_a, wf1a_b, fc1_0[:m_fc1_head], 1, 2,
                    0, 0, r110_mb, r110_sb,
                )
            else:
                self.plans[0].run_with_gemm_dual(
                    fa_q, fa_k, fa_v, fa_o, 1.0,
                    h_cur[1][:m_fc1_head], wf1a_a, wf1a_b, fc1_0[:m_fc1_head], 1, 2,
                )

            # Slot 6: aoB(img0, L_{i+1}) || mod_attn(img1, L_i, tail) on q_s
            ev["o0"].record(work_s)
            _mm_part(fa_o_2d, j_next, 1, 1, ao1, None)
            q_s.wait_event(ev["o0"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.mod_5376(
                    r_alt[1][m_fc1_head:], h_cur[1][m_fc1_head:], r_cur[1][m_fc1_head:],
                    adaln[i, 2], ao0[m_fc1_head:], w_n2_a, adaln[i, 3], adaln[i, 4],
                    idx_b[1][m_fc1_head:], eps_n2_a, 0,
                )
                ev["c0"].record(q_s)
            r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
            work_s.wait_event(ev["c0"])

            # Slot 7: fc1A_tail(img1, L_i) [Pure Cube] || mod_attn(img0, L_{i+1}) on q_s
            ev["o1"].record(work_s)
            _mm_part(h_cur[1][m_fc1_head:], i, 2, 2, fc1_0[m_fc1_head:], None)
            q_s.wait_event(ev["o1"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.mod_5376(
                    r_alt[0], h_cur[0], r_cur[0], adaln[j_next, 2], ao1,
                    w_n2_b, adaln[j_next, 3], adaln[j_next, 4], idx_b[0], eps_n2_b, 0,
                )
                ev["c1"].record(q_s)
            r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
            work_s.wait_event(ev["c1"])

            # Slot 8: fc1B(img0, L_{i+1}) || swiglu(img1, L_i) on q_s
            ev["f0"].record(work_s)
            _mm_part(h_cur[0], j_next, 2, 2, fc1_1, None)
            q_s.wait_event(ev["f0"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.swiglu_bf16(fc1_0, mlp0)
                ev["sw0"].record(q_s)
            work_s.wait_event(ev["sw0"])

            # Slot 9: fc2A(img1, L_i) [LAST USE of peer_bufs[i&1]!] || swiglu(img0, L_{i+1}) on q_s
            ev["f1"].record(work_s)
            _mm_part(mlp0, i, 3, 1, m0, None)
            q_s.wait_event(ev["f1"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.swiglu_bf16(fc1_1, mlp1)
                ev["sw1"].record(q_s)
                work_s.wait_event(ev["sw1"])

            # Slot 10: swap peer(i+2) into freed peer_bufs[i%K] on c_s (legacy K<4) || fc2B(img0, L_{i+1}) || mod_mlp
            ev["m0"].record(work_s)
            if ap_lead == 1:
                k_swap = i + 2
                if k_swap < n_layers and k_swap >= self.res_layers:
                    ks_slot = k_swap % n_slots
                    sw_go_ev[ks_slot].record(work_s)
                    c_s.wait_event(sw_go_ev[ks_slot])
                    with torch.npu.stream(c_s):
                        self._swap_peer(k_swap, ks_slot)
                        pb_ev[ks_slot].record(c_s)
            _mm_part(mlp1, j_next, 3, 1, m1, None)
            ev["m2"].record(work_s)
            q_s.wait_event(ev["m0"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.mod_5376(
                    r_alt[1], h_cur[1], r_cur[1], adaln[i, 5], m0,
                    w_n1_b, adaln[j_next, 0], adaln[j_next, 1], idx_b[1], eps_n1_b, 0,
                )
                ev["c0"].record(q_s)
            r_cur[1], r_alt[1] = r_alt[1], r_cur[1]

        # Epilogue: img0 final residual (mode=2 on q_s overlapped with img1 L49 qkv) + img1 solo Layer 49!
        last_i = n_layers - 1
        _, eps_l_n2, eps_l_qk, wl_n1, wl_n2, wl_qn, wl_kn = layer_meta[last_i]
        work_s.wait_event(ev["c0"])
        _mm_part(h_cur[1], last_i, 0, 3, qkv0, None)
        q_s.wait_event(ev["m2"])
        with torch.npu.stream(q_s):
            if has_nblk:
                aiv.set_aiv_nblk(nb_qs)
            aiv.mod_5376(
                r_alt[0], h_cur[0], r_cur[0], adaln[last_i, 5], m1,
                wl_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[0], 1e-6, 2,
            )
            ev["c1"].record(q_s)
        r_cur[0], r_alt[0] = r_alt[0], r_cur[0]
        if has_nblk:
            aiv.set_aiv_nblk(nb_full)
        aiv.qkv_bnsd_bf16_scaled(
            qkv0, rope_cur[1], wl_qn, wl_kn,
            fa_q, fa_k, fa_v, u1, hr_alloc, eps_l_qk, _Q_SCALE_128,
        )
        if ap_r110_ok:
            r110_ml, r110_sl = ap_r110_policy[last_i]
            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0, r110_ml, r110_sl)
        else:
            self.plans[1].run(fa_q, fa_k, fa_v, fa_o, 1.0)
        _mm_part(fa_o_2d, last_i, 1, 1, ao0, None)
        aiv.mod_5376(
            r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 2], ao0,
            wl_n2, adaln[last_i, 3], adaln[last_i, 4], idx_b[1], eps_l_n2, 0,
        )
        r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
        _mm_part(h_cur[1], last_i, 2, 2, fc1_0, None)
        aiv.swiglu_bf16(fc1_0, mlp0)
        _mm_part(mlp0, last_i, 3, 1, m0, None)
        aiv.mod_5376(
            r_alt[1], h_cur[1], r_cur[1], adaln[last_i, 5], m0,
            wl_n1, adaln[last_i, 0], adaln[last_i, 1], idx_b[1], 1e-6, 2,
        )
        r_cur[1], r_alt[1] = r_alt[1], r_cur[1]
        work_s.wait_event(ev["c1"])
        work_s.wait_stream(q_s)
        work_s.wait_stream(c_s)
        return r_cur

    def run(self, hidden, t_emb, indices, rope, used_tuple, *, dp_final_id=None):
        import torch
        import torch.distributed as dist
        import torch_npu as ops

        u_t = tuple(int(u) for u in used_tuple)
        scratch = config.scope.get()
        loc_h = scratch.get("dp_local_hidden") if scratch is not None else None
        is_local_in = (
            loc_h is not None
            and loc_h[0] is hidden
            and loc_h[1] == self.rank
            and int(hidden.shape[0]) == 2 * int(loc_h[2])
        )
        cur_hr = int(loc_h[2]) if is_local_in else (int(hidden.shape[0]) // 4)
        mb = getattr(self, "_mixed_b3_runner", None)
        if mb is not None:
            mb._last_rope_sig = mb._last_rope_ref = None
            mb._last_idx_sig = mb._last_idx_ref = None
            mb._last_used = [None, None]
        # P0-D FIX: Guard B4 wave workspace allocation, _resolve_adaln_stack, _bind_active_hr, and input copies
        # with symmetric consensus BEFORE entering _run_body() (rolls back newly-cached dp_wave_ws on peer failure!).
        b4_ws_ok = 1
        b4_ws_exc: BaseException | None = None
        ws_newly_allocated = False
        dp_ws = None
        main_s = None
        u0 = u1 = 0
        scratch = config.scope.get()
        try:
            adaln_stack = _resolve_adaln_stack(self.blocks, t_emb, self.k_adaln, self.device)

            rope_ver = None if rope.is_inference() else rope._version
            rope_sig = (rope.data_ptr(), rope_ver, 4, cur_hr) if rope_ver is not None else None
            rope_same = (
                rope_sig is not None
                and self._last_rope_ref is not None
                and self._last_rope_ref() is rope
                and self._last_rope_sig == rope_sig
            )
            idx_ver = None if indices.is_inference() else indices._version
            idx_sig = (indices.data_ptr(), idx_ver, 4, cur_hr) if idx_ver is not None else None
            idx_same = (
                idx_sig is not None
                and self._last_idx_ref is not None
                and self._last_idx_ref() is indices
                and self._last_idx_sig == idx_sig
            )

            self._bind_active_hr(cur_hr)
            u0 = u_t[2 * self.rank]
            u1 = u_t[2 * self.rank + 1]
            need_full_weights = not self._use_dual_nz(cur_hr)
            has_cosched = callable(getattr(self.plans[0], "run_with_gemm", None)) and (self.hr <= 32768)
            do_cosched = (
                has_cosched
                and os.environ.get("H3_FA4_COSCHED", "1") != "0"
                and cur_hr >= 12288
                and (cur_hr % 16) == 0
            )
            antiphase = (
                (not need_full_weights)
                and do_cosched
                and len(self.blocks) >= 2
                and os.environ.get("H3_DP_ANTIPHASE", "0") != "0"
            )
            need_mlp1 = not (
                (not need_full_weights)
                and do_cosched
                and not antiphase
                and os.environ.get("H3_DP_ALIAS_MLP1", "1") != "0"
            )
            r113_reclaim_ws = (
                os.environ.get("H3_R113_SLAB_RECLAIM", "0") != "0"
                and os.environ.get("H3_DECOUPLED_R72", "0") != "0"
                and os.environ.get("H3_R113_FC2_PAIR", "0") == "0"
                and (not need_full_weights)
                and (not antiphase)
                and (256 <= self.hr <= 32768)
                and callable(getattr(self.plans[0], "run_with_gemm_qkv_post", None))
                and callable(getattr(self.plans[0], "run_with_gemm_fc1_post", None))
                and cur_hr >= 128
                and (cur_hr % 16) == 0
                and (u0 > 0) and (u1 > 0)
                and (u0 <= cur_hr) and (u1 <= cur_hr)
                and (cur_hr <= self.hr)
            )
            slab_cols = 5376 if r113_reclaim_ws else 28672
            if r113_reclaim_ws:
                need_mlp1 = False
            ws_key = (self.hr, self.device, need_full_weights, need_mlp1, slab_cols)
            ws_cached = scratch.get("dp_wave_ws") if scratch is not None else None
            if ws_cached is not None and ws_cached[0] == ws_key:
                dp_ws = ws_cached[1]
            else:
                if scratch is not None and ws_cached is not None:
                    scratch.pop("dp_wave_ws", None)
                    del ws_cached
                dp_ws = _alloc_dp_wave_ws(
                    self.hr, ops, self.device, need_full_weights=need_full_weights, need_mlp1=need_mlp1,
                    slab_cols=slab_cols,
                )
                ws_newly_allocated = True
                if scratch is not None:
                    scratch["dp_wave_ws"] = (ws_key, dp_ws)
            main_s = torch.npu.current_stream(self.device)
            self.evs["in"].record(main_s)
            self.work_s.wait_event(self.evs["in"])
            with torch.npu.stream(self.work_s):
                for loc, u in enumerate((u0, u1)):
                    g_j = 2 * self.rank + loc
                    if self._last_used[loc] != u:
                        self.plans[loc].set_actual_seqlen(u)
                        self._last_used[loc] = u
                    slc = slice(g_j * cur_hr, (g_j + 1) * cur_hr)
                    h_slc = slice(loc * cur_hr, (loc + 1) * cur_hr) if is_local_in else slc
                    if not rope_same:
                        self._rope_cur[loc].copy_(rope[slc])
                    self._res_b_cur[loc].copy_(hidden[h_slc])
                    if not idx_same:
                        idx_j = indices[slc]
                        self._idx_b_cur[loc].copy_(idx_j.to(torch.int64) if idx_j.dtype != torch.int64 else idx_j)
                self._last_rope_sig = rope_sig
                self._last_rope_ref = weakref.ref(rope) if rope_sig is not None else None
                self._last_idx_sig = idx_sig
                self._last_idx_ref = weakref.ref(indices) if idx_sig is not None else None
                self._adaln_buf_stats_key = None
                self.adaln_buf.copy_(adaln_stack)
                self._adaln_buf_stats_key = _r110_adaln_immutable_key(adaln_stack, self.adaln_buf)
        except BaseException as exc:  # noqa: BLE001
            b4_ws_ok = 0
            b4_ws_exc = exc

        if self.cpu_group is not None:
            if not bool(_vote([int(b4_ws_ok)], self.cpu_group)[0]):
                if ws_newly_allocated and scratch is not None:
                    scratch.pop("dp_wave_ws", None)
                self._last_rope_sig = self._last_rope_ref = None
                self._last_idx_sig = self._last_idx_ref = None
                self._last_used = [None, None]
                dp_ws = None
                if b4_ws_exc is not None:
                    raise b4_ws_exc
                raise RuntimeError("B4 Hybrid-DP peer failed during wave workspace/input prep")
        elif b4_ws_exc is not None:
            if ws_newly_allocated and scratch is not None:
                scratch.pop("dp_wave_ws", None)
            self._last_rope_sig = self._last_rope_ref = None
            self._last_idx_sig = self._last_idx_ref = None
            self._last_used = [None, None]
            dp_ws = None
            raise b4_ws_exc

        _body_failed = False
        with torch.npu.stream(self.work_s):
            self.wq_nz, self.wo_nz, self.wf1_nz, self.wf2_nz, slab_a, slab_b, mlp1_full = dp_ws
            try:
                out_list = self._run_body(
                    u0, u1, slab_a, slab_b, mlp1_full, global_seq_len=max(int(u) for u in u_t)
                )
            except BaseException:
                _body_failed = True
                # P1-C FIX: Immediately roll back runner-newly-allocated wave workspace & cache sigs on _run_body failure.
                if ws_newly_allocated and scratch is not None:
                    scratch.pop("dp_wave_ws", None)
                self._last_rope_sig = self._last_rope_ref = None
                self._last_idx_sig = self._last_idx_ref = None
                self._last_used = [None, None]
                raise
            finally:
                # P1-A FIX: Unconditionally release all pure-Python transient refs & P2P descriptor caches FIRST,
                # then run AIV/stream/event cleanup independently so secondary errors never skip cache release or
                # mask an original _run_body exception!
                self.wq_nz = self.wo_nz = self.wf1_nz = self.wf2_nz = None
                self._step_swap_p2p_ops = None
                _cleanup_err: BaseException | None = None
                if callable(getattr(self.aiv, "set_aiv_nblk", None)):
                    try:
                        self.aiv.set_aiv_nblk(self._full_aiv_nblk)
                    except BaseException as _ce:  # noqa: BLE001
                        _cleanup_err = _cleanup_err or _ce
                for _hs in (self.q_s, self.c_s):
                    try:
                        self.work_s.wait_stream(_hs)
                    except BaseException as _ce:  # noqa: BLE001
                        _cleanup_err = _cleanup_err or _ce
                try:
                    self.evs["out"].record(self.work_s)
                    main_s.wait_event(self.evs["out"])
                except BaseException as _ce:  # noqa: BLE001
                    _cleanup_err = _cleanup_err or _ce
                if _cleanup_err is not None:
                    if _body_failed:
                        _safe_log(f"rank={self.rank} B4 finally cleanup error after body failure: {_cleanup_err!r}")
                    else:
                        if ws_newly_allocated and scratch is not None:
                            scratch.pop("dp_wave_ws", None)
                        self._last_rope_sig = self._last_rope_ref = None
                        self._last_idx_sig = self._last_idx_ref = None
                        self._last_used = [None, None]
                        raise _cleanup_err
        del slab_a, slab_b, mlp1_full, dp_ws
        if dp_final_id is not None:
            scratch = config.scope.get()
            if scratch is not None:
                sentinel = hidden.new_empty((0, 5376))
                scratch["dp_final_handoff"] = (
                    sentinel,
                    dp_final_id,
                    [out_list[0], out_list[1]],
                    cur_hr,
                    self.rank,
                    self.tp_group,
                )
                return sentinel
        b4_out_ok = 1
        b4_out_exc: BaseException | None = None
        out = local_cat = None
        try:
            out = hidden.new_empty((4 * cur_hr, 5376))
            local_cat = torch.cat((out_list[0], out_list[1]), dim=0).contiguous()
        except BaseException as exc:  # noqa: BLE001
            b4_out_ok = 0
            b4_out_exc = exc
            out = local_cat = None
        if self.cpu_group is not None:
            if not bool(_vote([int(b4_out_ok)], self.cpu_group)[0]):
                del out, local_cat
                if ws_newly_allocated and scratch is not None:
                    scratch.pop("dp_wave_ws", None)
                self._last_rope_sig = self._last_rope_ref = None
                self._last_idx_sig = self._last_idx_ref = None
                self._last_used = [None, None]
                if b4_out_exc is not None:
                    raise b4_out_exc
                raise RuntimeError("B4 Hybrid-DP peer failed allocating final AllGather output")
        elif b4_out_exc is not None:
            del out, local_cat
            if ws_newly_allocated and scratch is not None:
                scratch.pop("dp_wave_ws", None)
            self._last_rope_sig = self._last_rope_ref = None
            self._last_idx_sig = self._last_idx_ref = None
            self._last_used = [None, None]
            raise b4_out_exc
        dist.all_gather_into_tensor(out, local_cat, group=self.tp_group)
        return out


class _MixedB3BF16Runner:
    """Zero-extra-HBM 10-slot B=3 Mixed DP(0,1)+TP2(2) runner reusing _HybridDpBF16Runner weights & shared pool.

    Rank 0 owns Image 0 (full 56H DP via dual-NZ) + Image 2 half (28H TP2 via local-NZ + MC2).
    Rank 1 owns Image 1 (full 56H DP via dual-NZ) + Image 2 half (28H TP2 via local-NZ + MC2).
    Hands off via one 84.7 MiB P2P half-exchange directly into existing sharded_final_handoff.
    """

    def __init__(self, dp_runner):
        import torch

        self.dp = dp_runner
        self.hr = dp_runner.hr
        self.device = dp_runner.device
        self.tp_group = dp_runner.tp_group
        self.rank = dp_runner.rank
        self.peer = dp_runner.peer
        self.hcom = None
        # P0-C FIX: Guard ALL W4 constructor prep (hcom, views, plan28, sync, pb_ev, sw_go_ev, evs) with a single
        # symmetric consensus vote BEFORE returning so single-rank init OOM aborts both ranks with 0 cache divergence!
        init_ok = 1
        init_exc: BaseException | None = None
        try:
            self.hcom = _hcom_name(self.tp_group, self.rank)
            self.aiv = dp_runner.aiv
            self.fa4 = dp_runner.fa4
            self.work_s = dp_runner.work_s
            self.q_s = dp_runner.q_s
            self.c_s = dp_runner.c_s
            self.q28 = dp_runner.fa_q[:, :28]
            self.k28 = dp_runner.fa_k[:, :28]
            self.v28 = dp_runner.fa_v[:, :28]
            self.o28 = dp_runner.fa_o.view(-1)[: self.hr * 3584].view(1, self.hr, 28, 128)
            with torch.npu.stream(self.work_s):
                self.plan56 = dp_runner.plans[0]
                self.plan28 = self.fa4.Plan(self.q28, False, self.plan56.workspace)
            self.work_s.synchronize()
            self.pb_ev = [torch.npu.Event(enable_timing=False) for _ in range(dp_runner.peer_slots)]
            self.sw_go_ev = [torch.npu.Event(enable_timing=False) for _ in range(dp_runner.peer_slots)]
            self.evs = {
                k: torch.npu.Event(enable_timing=False)
                for k in (
                    "in", "out", "sw_go", "d_q", "d_a", "t_ag", "t_q",
                    "d_oh", "d_oh2", "t_a", "d_ch", "d_ch2", "d_ot", "fa28", "d_ct", "d_swh",
                    "t_o", "t_c2", "t_ffn_ag", "d_f1", "d_swt", "t_f1", "t_sw",
                    "d_m", "t_m", "d_c", "t_c",
                )
            }
            self.evs["pb0"] = self.pb_ev[0]
            self.evs["pb1"] = self.pb_ev[1]
            self._last_used = [None, None]
            self._last_rope_sig = None
            self._last_rope_ref = None
            self._last_idx_sig = None
            self._last_idx_ref = None
        except BaseException as exc:  # noqa: BLE001
            init_ok = 0
            init_exc = exc
        if dp_runner.cpu_group is not None:
            v_init = _vote([int(init_ok), int(self.hcom is not None)], dp_runner.cpu_group)
            if not v_init[0]:
                if init_exc is not None:
                    raise init_exc
                raise RuntimeError("W4 Mixed runner peer failed during __init__")
            if not v_init[1]:
                self.hcom = None
        elif init_exc is not None:
            raise init_exc

    def _p2p_ag_t(self, h_loc, h_peer):
        import torch.distributed as dist

        cache = getattr(self, "_step_ag_t_p2p_ops", None)
        p2p_ops = cache.pop() if cache else None
        if p2p_ops is None:
            p2p_ops = [
                dist.P2POp(dist.isend, h_loc, self.peer, group=self.tp_group),
                dist.P2POp(dist.irecv, h_peer, self.peer, group=self.tp_group),
            ]
        reqs = dist.batch_isend_irecv(p2p_ops)
        for req in reqs:
            req.wait()

    def _resolve_w4_mode(self, cur_hr, u_d, u_t):
        """Hoisted W4 eligibility & ONE single consensus vote (called BEFORE slab allocation; 0 dual-slab peak)."""
        dp = self.dp
        cur_hh = cur_hr // 2
        local_swap_in_fa = os.environ.get("H3_MIXED_B3_SWAP_IN_FA", "0") != "0"
        min_df = ((cur_hr * 3584 + 28672 - 1) // 28672 + 127) // 128 * 128
        q_split = (
            os.environ.get("H3_MIXED_B3_Q_SPLIT", "1") != "0"
            and cur_hr >= 12288
            and u_d >= 8192
        )
        if q_split:
            q_pairs = max(10, min((u_d // 256) - 10, int(os.environ.get("H3_MIXED_B3_Q_PAIRS", "30"))))
            q_cut = q_pairs * 256
            m_a = min(q_cut - 128, max(128, (int(os.environ.get("H3_MIXED_B3_DF_A", "5760")) // 128) * 128))
            m_b = min(cur_hr - m_a - 128, max(128, (int(os.environ.get("H3_MIXED_B3_DF_B", "7040")) // 128) * 128))
            m_ab = m_a + m_b
            m_sw_pre = min(m_ab, max(min_df, 2560))
            if not (0 < m_a < q_cut < m_ab < cur_hr and m_ab >= min_df and m_sw_pre * 28672 >= cur_hr * 3584):
                q_split = False
                q_pairs = q_cut = m_a = m_b = m_ab = m_sw_pre = 0
        else:
            q_pairs = q_cut = m_a = m_b = m_ab = m_sw_pre = 0

        t_qkv_elems = cur_hr * 10752
        rs_o_parts = int(os.environ.get("H3_MB3_RS_O_PARTS", os.environ.get("H3_MB3_RS_PARTS", "1")))
        rs_fc2_parts = int(os.environ.get("H3_MB3_RS_FC2_PARTS", os.environ.get("H3_MB3_RS_PARTS", "1")))
        ao_a2a_req = int(os.environ.get("H3_W4_AO_ALLTOALL", "0"))
        can_ao_a2a = (
            ao_a2a_req in (1, 2)
            and (cur_hh % 16) == 0
            and dp._use_dual_nz(cur_hr)
            and cur_hh * 16128 <= t_qkv_elems
        )
        m_pad = ((cur_hh + 63) // 64) * 64
        # P1-01 FIX: Vote swap_in_fa jointly with all W4 eligibility flags in ONE single _vote (len=13).
        local_w4n1_base = (
            q_split
            and os.environ.get("H3_MIXED_B3_W4N1", "1") != "0"
            and (cur_hh % 16) == 0
            and m_pad * 14336 <= dp.fa_v.numel()
            and m_pad * 28672 <= cur_hr * 10752 + m_sw_pre * 28672
            and m_pad * 5376 <= t_qkv_elems
        )
        req_r72_w4 = int(os.environ.get("H3_W4N1_R72_TFC1", "1"))
        can_r72_w4 = (
            local_w4n1_base
            and (256 <= dp.hr <= 32768)
            and callable(getattr(self.plan56, "run_with_gemm_fc1_post", None))
        )
        local_w4_r72_comp = can_r72_w4 and (req_r72_w4 == 1) and (0 <= (cur_hr - m_pad) <= m_ab)
        local_w4_r72_solo = can_r72_w4 and (req_r72_w4 == 2)
        ao_a2a_parts = ao_a2a_req if can_ao_a2a else 0
        local_w4_decoupled = (
            os.environ.get("H3_DECOUPLED_R72_W4", "0") != "0"
            and local_w4n1_base
            and (256 <= dp.hr <= 32768)
            and callable(getattr(self.plan56, "run_with_gemm_qkv_post", None))
            and callable(getattr(self.plan56, "run_with_gemm_fc1_post", None))
            and (cur_hr % 16) == 0
            and (u_d > 0) and (u_d <= cur_hr) and (u_t > 0) and (u_t <= cur_hr) and (cur_hr <= self.hr)
        )
        local_w4_r72_tqkv = (
            local_w4_decoupled
            and os.environ.get("H3_W4_R72_TQKV", "1") != "0"
            and callable(getattr(self.plan28, "run_with_gemm_qkv_post", None))
        )
        local_w4_reclaim = (
            local_w4_decoupled
            and os.environ.get("H3_R113_SLAB_RECLAIM", "0") != "0"
            and cur_hr >= 12288
        )
        local_dao_hide = (
            os.environ.get("H3_W4_DAO_HIDE_A2A", "0").strip() == "1"
            and local_w4_decoupled
            and local_w4_r72_tqkv
            and ao_a2a_parts > 0
            and self.tp_group is not None
        )
        local_align64 = os.environ.get("H3_W4_ALIGN64_SPLIT", "0").strip() == "1"
        if dp.cpu_group is not None:
            v_rs = _vote(
                [
                    int(local_swap_in_fa),
                    rs_o_parts, -rs_o_parts, rs_fc2_parts, -rs_fc2_parts,
                    int(local_w4n1_base), int(local_w4_r72_comp), int(local_w4_r72_solo),
                    ao_a2a_parts, -ao_a2a_parts,
                    int(local_w4_decoupled), int(local_w4_r72_tqkv), int(local_w4_reclaim),
                    int(local_dao_hide), int(local_align64),
                ],
                dp.cpu_group,
            )
            swap_in_fa = bool(v_rs[0])
            rs_o_parts = v_rs[1] if v_rs[1] == -v_rs[2] else 0
            rs_fc2_parts = v_rs[3] if v_rs[3] == -v_rs[4] else 0
            use_w4n1 = bool(v_rs[5]) and (not swap_in_fa)
            w4n1_r72_mode = (1 if v_rs[6] else (2 if v_rs[7] else 0)) if use_w4n1 else 0
            ao_a2a_parts = v_rs[8] if v_rs[8] == -v_rs[9] else 0
            use_w4_decoupled = bool(v_rs[10]) and use_w4n1
            use_w4_r72_tqkv = bool(v_rs[11]) and use_w4_decoupled
            w4_reclaim_ws = bool(v_rs[12]) and use_w4_decoupled
            w4_dao_hide_a2a = bool(v_rs[13]) and use_w4_r72_tqkv and ao_a2a_parts > 0 and self.tp_group is not None
            w4_align64_split = bool(v_rs[14])
        else:
            swap_in_fa = local_swap_in_fa
            use_w4n1 = False
            w4n1_r72_mode = 0
            ao_a2a_parts = 0
            use_w4_decoupled = False
            use_w4_r72_tqkv = False
            w4_reclaim_ws = False
            w4_dao_hide_a2a = False
            w4_align64_split = False
        if ao_a2a_parts == 2 and (cur_hh % 32) != 0:
            ao_a2a_parts = 1
        return {
            "swap_in_fa": swap_in_fa,
            "min_df": min_df,
            "q_split": q_split,
            "q_pairs": q_pairs,
            "q_cut": q_cut,
            "m_a": m_a,
            "m_b": m_b,
            "m_ab": m_ab,
            "m_sw_pre": m_sw_pre,
            "m_pad": m_pad,
            "rs_o_parts": rs_o_parts,
            "rs_fc2_parts": rs_fc2_parts,
            "use_w4n1": use_w4n1,
            "w4n1_r72_mode": w4n1_r72_mode,
            "ao_a2a_parts": ao_a2a_parts,
            "use_w4_decoupled": use_w4_decoupled,
            "use_w4_r72_tqkv": use_w4_r72_tqkv,
            "w4_reclaim_ws": w4_reclaim_ws,
            "w4_dao_hide_a2a": w4_dao_hide_a2a,
            "w4_align64_split": w4_align64_split,
        }

    def _run_body(self, cur_hr, u_d, u_t, rd_c, rd_a, rt_c, rt_a, idx_d, idx_t, rope_d, rope_t, slab, w4_mode=None, global_seq_len: int | None = None, *, prebuild_final_p2p: bool = False):
        import torch
        import torch_npu as ops

        dp = self.dp
        aiv = self.aiv
        blocks = dp.blocks
        n_layers = len(blocks)
        work_s, q_s, c_s = self.work_s, self.q_s, self.c_s
        ev = self.evs
        n_slots = dp.peer_slots
        pb_ev = self.pb_ev
        sw_go_ev = self.sw_go_ev
        adaln = dp.adaln_buf
        cur_hh = cur_hr // 2
        r0, r1 = self.rank * cur_hh, (self.rank + 1) * cur_hh
        p0, p1 = self.peer * cur_hh, (self.peer + 1) * cur_hh

        has_nblk = callable(getattr(aiv, "set_aiv_nblk", None))
        nb_full = dp._full_aiv_nblk
        nb_qs = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_QS_NBLK", "14"))))
        nb_qs_s2_b3 = max(1, min(nb_full, int(os.environ.get("H3_MIXED_B3_QS_S2_NBLK", str(nb_full)))))
        nb_qs_s4 = max(1, min(nb_full, int(os.environ.get("H3_DP_BF16_QS_S4_NBLK", str(max(nb_qs, 24))))))
        nb_w4_t_attn = max(1, min(nb_full, int(os.environ.get("H3_W4_T_ATTN_NBLK", str(nb_qs)))))
        nb_w4_t_mlp = max(1, min(nb_full, int(os.environ.get("H3_W4_T_MLP_NBLK", str(nb_qs)))))
        if w4_mode is None:
            w4_mode = self._resolve_w4_mode(cur_hr, u_d, u_t)
        # P0-F FIX: Hoist ALL local views, dynamic h_t_pad, events, FP32 RS scratch, AND 3-phase R110 consensus
        # STRICTLY BEFORE the VERY FIRST P2P (_swap_peer(0, 0) and _p2p_ag_t) so ANY failure exits with 0 P2P!
        w4_pre_ok = 1
        w4_pre_exc: BaseException | None = None
        w4_r110_gate_ok = False
        raw_w4_pol = None
        w4_r110_n = 0
        w4_r110_vec = None
        m_tq_head = m_df_head = m_a = m_b = m_ab = m_sw_pre = m_pad = 0
        q_split = False
        q_pairs = q_cut = 0
        swap_in_fa = False
        rs_o_parts = rs_fc2_parts = ao_a2a_parts = 0
        use_w4n1 = use_w4_decoupled = use_w4_r72_tqkv = False
        w4_dao_hide_a2a = w4_align64_split = False
        o28_ded_new = None
        w4n1_r72_mode = 0
        w4_r72_bn = 14
        w4_r72_gm = 5
        h_d = h_t = h_t_loc = h_t_peer = d_branch = None
        w4_slab_full = False
        t_qkv = d_qkv = d_fc1 = t_fc1 = d_sw = t_sw = None
        fa_q = fa_k = fa_v = fa_o = fa_o_2d = None
        q28 = k28 = v28 = o28 = o28_2d = None
        h_t_pad = t_fc1_loc = t_sw_loc = t_m_buf = None
        ht_pad_new = False
        rs_ready = a2a_done_ev = None
        rs_f32_full = rs_f32_half = None
        try:
            tq_req = int(os.environ.get("H3_MIXED_B3_TQ_HEAD", "3072"))
            df_req = int(os.environ.get("H3_MIXED_B3_DF_HEAD", "7168"))
            swap_in_fa = w4_mode["swap_in_fa"]
            min_df = w4_mode["min_df"]
            m_tq_head = 0 if tq_req <= 0 else min(cur_hr - 128, max(128, (tq_req // 128) * 128))
            m_df_head = min(cur_hr - 128, max(min_df, (df_req // 128) * 128))
            q_split = w4_mode["q_split"]
            q_pairs = w4_mode["q_pairs"]
            q_cut = w4_mode["q_cut"]
            m_a = w4_mode["m_a"]
            m_b = w4_mode["m_b"]
            m_ab = w4_mode["m_ab"]
            m_sw_pre = w4_mode["m_sw_pre"]
            m_pad = w4_mode["m_pad"]
            rs_o_parts = w4_mode["rs_o_parts"]
            rs_fc2_parts = w4_mode["rs_fc2_parts"]
            use_w4n1 = w4_mode["use_w4n1"]
            w4n1_r72_mode = w4_mode["w4n1_r72_mode"]
            ao_a2a_parts = w4_mode["ao_a2a_parts"]
            use_w4_decoupled = w4_mode["use_w4_decoupled"]
            use_w4_r72_tqkv = w4_mode["use_w4_r72_tqkv"]
            w4_dao_hide_a2a = bool(w4_mode.get("w4_dao_hide_a2a", False))
            w4_align64_split = bool(w4_mode.get("w4_align64_split", False))

            pool = dp._shared_pool
            h_d = dp.h_bf16[0][:cur_hr]
            h_t = dp.h_bf16[1][:cur_hr]
            h_t_loc = h_t[r0:r1]
            h_t_peer = h_t[p0:p1]
            d_branch = pool.h_bf16[2][:cur_hr]

            cut = cur_hr * 10752
            w4_slab_full = slab.numel() >= cur_hr * 39424
            t_qkv = slab[:cut].view(cur_hr, 10752)
            if w4_slab_full:
                d_qkv = slab[cut : cut + cur_hr * 21504].view(cur_hr, 21504)
                d_fc1 = slab[cut : cut + cur_hr * 28672].view(cur_hr, 28672)
                t_fc1 = slab[: cur_hr * 14336].view(cur_hr, 14336)
            else:
                d_qkv = d_fc1 = t_fc1 = None
            d_sw = dp.fa_qk_slab[: cur_hr * 14336].view(cur_hr, 14336)
            t_sw = dp.fa_v.view(-1)[: cur_hr * 7168].view(cur_hr, 7168)

            fa_q, fa_k, fa_v, fa_o = dp.fa_q, dp.fa_k, dp.fa_v, dp.fa_o
            fa_o_2d = fa_o[:, :cur_hr].view(cur_hr, 7168)
            q28, k28, v28, o28 = self.q28, self.k28, self.v28, self.o28
            o28_2d = o28[:, :cur_hr].view(cur_hr, 3584)

            w4_r72_bn = max(1, min(63, int(os.environ.get("H3_W4N1_R72_BN", "14")))) if w4n1_r72_mode else 14
            w4_r72_gm = max(1, min(63, int(os.environ.get("H3_W4N1_R72_GM", "5")))) if w4n1_r72_mode else 5
            if use_w4n1:
                if m_pad > cur_hh:
                    h_t_pad = getattr(self, "_w4n1_ht_pad", None)
                    if h_t_pad is None or h_t_pad.shape[0] != m_pad:
                        h_t_pad = torch.zeros((m_pad, 5376), dtype=h_t.dtype, device=self.device)
                        self._w4n1_ht_pad = h_t_pad
                        ht_pad_new = True
                    else:
                        h_t_pad[cur_hh:].zero_()
                else:
                    h_t_pad = None
                t_fc1_loc = slab[: m_pad * 28672].view(m_pad, 28672) if w4_slab_full else None
                t_sw_loc = dp.fa_v.view(-1)[: m_pad * 14336].view(m_pad, 14336)
                t_m_buf = t_qkv.view(-1)[: m_pad * 5376].view(m_pad, 5376)
            else:
                m_pad = cur_hh
                h_t_pad = None
            if rs_o_parts not in (0, 1, 2, 4) or (cur_hh % 16) != 0:
                rs_o_parts = 0
            if rs_fc2_parts not in (0, 1, 2, 4) or (cur_hh % 16) != 0:
                rs_fc2_parts = 0
            max_rs_p = max(rs_o_parts, rs_fc2_parts, ao_a2a_parts)
            rs_ready = [torch.npu.Event(enable_timing=False) for _ in range(max_rs_p)]
            a2a_done_ev = [torch.npu.Event(enable_timing=False) for _ in range(max(1, ao_a2a_parts))]
            need_rs_f32 = ((ao_a2a_parts == 0) and (rs_o_parts > 0)) or ((not use_w4n1) and (rs_fc2_parts > 0))
            if need_rs_f32:
                rs_f32_full = torch.empty((cur_hr, 5376), dtype=torch.float32, device=self.device)
                rs_f32_half = torch.empty((cur_hh, 5376), dtype=torch.float32, device=self.device)

            w4_r110_gate_ok = _r110_plan_supports_gate(self.plan56)
            if w4_r110_gate_ok:
                w4_global_n = max(int(u_d), int(u_t), int(global_seq_len or 0))
                raw_w4_pol = _compute_r110_layer_policy(
                    blocks,
                    adaln_stack=adaln,
                    adaln_stats_key=getattr(dp, "_adaln_buf_stats_key", None),
                    seq_len=w4_global_n,
                    cross_rank_synced=(dp.cpu_group is not None),
                )
                if raw_w4_pol and dp.cpu_group is not None:
                    w4_r110_n, w4_r110_vec = _r110_encode_vote_vec(raw_w4_pol)
            if (not use_w4_decoupled) and (not w4_slab_full):
                raise RuntimeError("W4 slab invariant violated: reclaimed slab passed to non-decoupled path")
        except BaseException as exc:  # noqa: BLE001
            w4_pre_ok = 0
            w4_pre_exc = exc
            w4_r110_gate_ok = False
            raw_w4_pol = None
            w4_r110_n = 0
            w4_r110_vec = None
            rs_f32_full = rs_f32_half = None

        if dp.cpu_group is not None:
            v_w4_pre = _vote([int(w4_pre_ok), int(w4_r110_vec is not None)], dp.cpu_group)
            if not v_w4_pre[0]:
                if ht_pad_new:
                    self._w4n1_ht_pad = None
                del rs_f32_full, rs_f32_half
                if w4_pre_exc is not None:
                    raise w4_pre_exc
                raise RuntimeError("W4 Mixed runner peer failed during pre-P2P buffer/pad/R110 prep")
            run_w4_r110_vote = bool(v_w4_pre[1])
        else:
            if w4_pre_exc is not None:
                if ht_pad_new:
                    self._w4n1_ht_pad = None
                del rs_f32_full, rs_f32_half
                raise w4_pre_exc
            run_w4_r110_vote = False

        w4_r110_voted = _vote(w4_r110_vec, dp.cpu_group) if run_w4_r110_vote else None

        w4_r110_post_ok = 1
        w4_r110_post_exc: BaseException | None = None
        w4_r118_on, w4_r118_all, w4_r118_cs, w4_r118_fm0 = (False, False, 75.0, False)
        w4_diag_all = False
        w4_r110_policy = None
        try:
            if w4_r110_gate_ok and raw_w4_pol is not None:
                if w4_r110_voted is not None:
                    w4_r110_policy = _r110_decode_synced_vec(w4_r110_n, w4_r110_voted)
                elif dp.cpu_group is None:
                    w4_r110_policy = _sync_r110_layer_policy(raw_w4_pol, None)
                else:
                    w4_r110_policy = [(0, 0.0)] * n_layers
            else:
                w4_r110_policy = [(0, 0.0)] * n_layers
            self._w4_r110_policy = w4_r110_policy
            _w4_hist = (
                sum(1 for _m, _ in w4_r110_policy if _m == 0),
                sum(1 for _m, _ in w4_r110_policy if _m == 1),
                sum(1 for _m, _ in w4_r110_policy if _m == 2),
            )
            w4_r110_key = (
                os.environ.get("H3_R110_MODE", "auto"),
                os.environ.get("H3_R110_CS_M1", "75.0"),
                os.environ.get("H3_R110_CS_M2", "0.0"),
                os.environ.get("H3_R110_M2_SHIFT", "auto"),
                n_layers,
                w4_r110_gate_ok,
                _w4_hist,
            )
            if getattr(self, "_w4_r110_key", None) != w4_r110_key:
                self._w4_r110_key = w4_r110_key
                _rk = getattr(dp, 'rank', getattr(self, 'rank', -1))
                _safe_log(f"rank={_rk} W4 R110_POLICY synced={int(dp.cpu_group is not None)} gate_ok={w4_r110_gate_ok} mode={os.environ.get('H3_R110_MODE', 'auto')} hist=(M0={_w4_hist[0]},M1={_w4_hist[1]},M2={_w4_hist[2]}) decoupled_w4={int(use_w4_decoupled)} tqkv={int(use_w4_r72_tqkv)}")
            # P0-A + P0-B FIX: Pre-slice ALL n_layers x 6 AdaLN views, pre-build ALL n_layers block metadata,
            # canonical weight pairs & local_nz tuples, AND pre-build ALL _swap_peer, _p2p_ag_t, _project_ao_alltoall,
            # and non-Local-Final fallback half-exchange dist.P2POp descriptor lists strictly INSIDE w4_r110_post_ok
            # BEFORE completion vote and BEFORE first _swap_peer(0, 0) / _p2p_ag_t()!
            class _W4AdaLNTable:
                __slots__ = ("_rows",)

                def __init__(self_t, adaln_tensor, n_l):
                    self_t._rows = tuple(tuple(adaln_tensor[li, k] for k in range(6)) for li in range(n_l))

                def __getitem__(self_t, key):
                    return self_t._rows[key[0]][key[1]]

            adaln = _W4AdaLNTable(adaln, n_layers)
            w4_layer_meta = tuple(
                (
                    float(_blk.norm1.variance_epsilon),
                    float(_blk.norm2.variance_epsilon),
                    float(_blk.attn.q_norm.variance_epsilon),
                    _blk.norm1.weight,
                    _blk.norm2.weight,
                    _blk.attn.q_norm.weight,
                    _blk.attn.k_norm.weight,
                )
                for _blk in blocks
            )
            w4_layer_pairs = tuple(tuple(dp._pair(_li, _wi) for _wi in range(4)) for _li in range(n_layers))
            w4_layer_local = tuple(tuple(dp.local_nz[_li]) for _li in range(n_layers))
            eps0, _, _, b0_n1_w, _, _, _ = w4_layer_meta[0]
            b0_a0 = adaln[0, 0]
            b0_a1 = adaln[0, 1]
            b0_a2 = adaln[0, 2]
            import torch.distributed as _dist_p2p

            if (
                dp.tp_group is not None
                and hasattr(dp, "local_p2p")
                and hasattr(dp, "peer_p2p")
                and dp.local_p2p is not None
                and dp.peer_p2p is not None
            ):
                _dp_sw = {}
                for _li in range(int(dp.res_layers), n_layers):
                    _sl = _li % n_slots
                    _ops = []
                    for _lt, _pt in zip(dp.local_p2p[_li], dp.peer_p2p[_sl], strict=True):
                        _ops.append(_dist_p2p.P2POp(_dist_p2p.isend, _lt, dp.peer, group=dp.tp_group))
                        _ops.append(_dist_p2p.P2POp(_dist_p2p.irecv, _pt, dp.peer, group=dp.tp_group))
                    _dp_sw[(_li, _sl)] = _ops
                dp._step_swap_p2p_ops = _dp_sw
            else:
                dp._step_swap_p2p_ops = None

            if self.tp_group is not None:
                _ag_t_count = n_layers if use_w4n1 else (2 * n_layers)
                self._step_ag_t_p2p_ops = [
                    [
                        _dist_p2p.P2POp(_dist_p2p.isend, h_t_loc, self.peer, group=self.tp_group),
                        _dist_p2p.P2POp(_dist_p2p.irecv, h_t_peer, self.peer, group=self.tp_group),
                    ]
                    for _ in range(_ag_t_count)
                ]
            else:
                self._step_ag_t_p2p_ops = None

            if w4_dao_hide_a2a:
                _ded = getattr(self, "_w4_o28_ded", None)
                if _ded is None or tuple(_ded.shape) != (1, self.hr, 28, 128) or _ded.device != dp.device:
                    _ded = ops.npu_format_cast(
                        torch.empty((1, self.hr, 28, 128), dtype=torch.bfloat16, device=dp.device), 2
                    )
                    o28_ded_new = _ded
                o28 = _ded
                o28_2d = o28[:, :cur_hr].view(cur_hr, 3584)
            ao_a2a_pre = None
            if ao_a2a_parts > 0 and self.tp_group is not None:
                _buf = t_qkv.view(-1)
                _sz_r = cur_hh * 3584
                _sz_c = cur_hh * 7168
                _recv_v = _buf[:_sz_r].view(cur_hh, 3584)
                _cat_v = _buf[_sz_r : _sz_r + _sz_c].view(cur_hh, 7168)
                _half_v = _buf[_sz_r + _sz_c : _sz_r + _sz_c + cur_hh * 5376].view(cur_hh, 5376)
                if w4_dao_hide_a2a:
                    _slices = [(0, cur_hh)]
                elif (
                    w4_align64_split
                    and ao_a2a_parts == 2
                    and cur_hh >= 128
                    and (cur_hh % 64) == 0
                ):
                    _cut = max(64, min(cur_hh - 64, ((cur_hh // 2) // 64) * 64))
                    _slices = [(0, _cut), (_cut, cur_hh)]
                else:
                    _units = cur_hh // 16
                    _slices = [
                        (16 * (_units * _jp // ao_a2a_parts), 16 * (_units * (_jp + 1) // ao_a2a_parts))
                        for _jp in range(ao_a2a_parts)
                    ]
                _loc_vs = tuple(o28_2d[r0 + _sp : r0 + _ep] for _sp, _ep in _slices)
                _rem_vs = tuple(_recv_v[_sp:_ep] for _sp, _ep in _slices)
                _cat_vs = tuple(_cat_v[_sp:_ep] for _sp, _ep in _slices)
                _half_vs = tuple(_half_v[_sp:_ep] for _sp, _ep in _slices)
                _ops_by_layer = [
                    [
                        [
                            _dist_p2p.P2POp(_dist_p2p.isend, o28_2d[p0 + _sp : p0 + _ep], self.peer, group=self.tp_group),
                            _dist_p2p.P2POp(_dist_p2p.irecv, _rem_vs[_jp], self.peer, group=self.tp_group),
                        ]
                        for _jp, (_sp, _ep) in enumerate(_slices)
                    ]
                    for _ in range(n_layers)
                ]
                ao_a2a_pre = (_recv_v, _cat_v, _half_v, _slices, _ops_by_layer, _loc_vs, _rem_vs, _cat_vs, _half_vs)

            if prebuild_final_p2p and self.tp_group is not None:
                _fin_own = rd_c[r0:r1]
                _fin_send = rd_c[p0:p1]
                _fin_recv = rd_a[:cur_hh]
                _fin_ops = [
                    _dist_p2p.P2POp(_dist_p2p.isend, _fin_send, self.peer, group=self.tp_group),
                    _dist_p2p.P2POp(_dist_p2p.irecv, _fin_recv, self.peer, group=self.tp_group),
                ]
                self._step_final_p2p_ops = (rd_c, rd_a, _fin_own, _fin_recv, _fin_ops)
            else:
                self._step_final_p2p_ops = None
            h_t_pad_head = h_t_pad[:cur_hh] if h_t_pad is not None else None
            t_m_half_pre = t_m_buf[:cur_hh] if t_m_buf is not None else None
            t_fc1_loc_head = t_fc1_loc[:cur_hh] if t_fc1_loc is not None else None
            t_sw_loc_head = t_sw_loc[:cur_hh] if t_sw_loc is not None else None
            t_sw_loc_tail = t_sw_loc[cur_hh:] if (t_sw_loc is not None and m_pad > cur_hh) else None
            if use_w4_decoupled:
                w4_r118_on, w4_r118_all, w4_r118_cs, w4_r118_fm0 = _r118_cfg(self.fa4, self.plan56)
                w4_diag_all = w4_r118_on and (os.environ.get("H3_R118_DIAG_ALL_LAYERS", "0").strip() != "0")
                if w4_r118_on:
                    if w4_diag_all:
                        if getattr(self, "_r118_w4_diag_certs", None) is None or len(self._r118_w4_diag_certs) != n_layers:
                            self._r118_w4_diag_certs = [(self.fa4.R118Cert(fa_q), self.fa4.R118Cert(q28)) for _ in range(n_layers)]
                    elif getattr(self, "_r118_w4_certs", None) is None:
                        self._r118_w4_certs = (self.fa4.R118Cert(fa_q), self.fa4.R118Cert(q28))
        except BaseException as exc:  # noqa: BLE001
            dp._step_swap_p2p_ops = None
            self._step_ag_t_p2p_ops = None
            self._step_final_p2p_ops = None
            ao_a2a_pre = None
            w4_r110_post_ok = 0
            w4_r110_post_exc = exc
        if dp.cpu_group is not None:
            if not bool(_vote([int(w4_r110_post_ok)], dp.cpu_group)[0]):
                dp._step_swap_p2p_ops = None
                self._step_ag_t_p2p_ops = None
                self._step_final_p2p_ops = None
                ao_a2a_pre = None
                o28_ded_new = None
                if ht_pad_new:
                    self._w4n1_ht_pad = None
                del rs_f32_full, rs_f32_half
                if w4_r110_post_exc is not None:
                    raise w4_r110_post_exc
                raise RuntimeError("W4 Mixed runner peer failed during R110 post-vote setup before first P2P")
        elif w4_r110_post_exc is not None:
            dp._step_swap_p2p_ops = None
            self._step_ag_t_p2p_ops = None
            self._step_final_p2p_ops = None
            ao_a2a_pre = None
            o28_ded_new = None
            if ht_pad_new:
                self._w4n1_ht_pad = None
            del rs_f32_full, rs_f32_half
            raise w4_r110_post_exc
        if o28_ded_new is not None:
            self._w4_o28_ded = o28_ded_new
        if w4_dao_hide_a2a:
            if u_t < cur_hr:
                o28[:, u_t:cur_hr].zero_()
            if not getattr(self, "_w4_dao_hide_logged", False):
                self._w4_dao_hide_logged = True
                _safe_log(f"rank={self.rank} W4 DAO_HIDE_A2A=1 (cur_hh={cur_hh}, 1-part A2A hidden under D_AO + back-to-back L2-hot T_AO)")

        def _mm_dual(a, layer_idx, part_idx, split_mode, out):
            b0, b1 = w4_layer_pairs[layer_idx][part_idx]
            self.plan56.run_with_gemm_dual(fa_q, fa_k, fa_v, fa_o, 1.0, a, b0, b1, out, 2, split_mode)

        def _mm_local(a, b, out):
            self.plan56.run_with_gemm(fa_q, fa_k, fa_v, fa_o, 1.0, a, b, out, 2)

        def _project_rs(a, w, done_key, parts):
            if parts == 0:
                out = _mc2_reduce_scatter_bf16(a, w, ops, self.tp_group, self.hcom, comm_turn=1)
                ev[done_key].record(work_s)
                return out
            import torch.distributed as dist
            buf = t_qkv.view(-1)
            sz_full = cur_hr * 5376
            full_v = buf[:sz_full].view(cur_hr, 5376)
            half_v = buf[sz_full : sz_full + cur_hh * 5376].view(cur_hh, 5376)
            units = cur_hh // 16
            handles = []
            for j_p in range(parts):
                s_p = 16 * (units * j_p // parts)
                e_p = 16 * (units * (j_p + 1) // parts)
                tile_v = full_v[2 * s_p : 2 * e_p]
                if parts == 1:
                    _mm_local(a, w, tile_v)
                else:
                    cnt_p = e_p - s_p
                    _mm_local(a[s_p:e_p], w, tile_v[:cnt_p])
                    _mm_local(a[cur_hh + s_p : cur_hh + e_p], w, tile_v[cnt_p:])
                rs_ready[j_p].record(work_s)
                with torch.npu.stream(c_s):
                    c_s.wait_event(rs_ready[j_p])
                    if rs_f32_full is not None and rs_f32_half is not None:
                        tile_f32 = rs_f32_full[2 * s_p : 2 * e_p]
                        tile_f32.copy_(tile_v)
                        half_f32 = rs_f32_half[s_p:e_p]
                    else:
                        tile_f32 = tile_v.float()
                        half_f32 = tile_f32.new_empty((e_p - s_p, 5376))
                    handles.append(
                        (
                            dist.reduce_scatter_tensor(
                                half_f32, tile_f32, op=dist.ReduceOp.SUM, group=self.tp_group, async_op=True
                            ),
                            s_p,
                            e_p,
                            half_f32,
                        )
                    )
            with torch.npu.stream(c_s):
                for h_rs, s_p, e_p, half_f32 in handles:
                    h_rs.wait()
                    half_v[s_p:e_p].copy_(half_f32)
                ev[done_key].record(c_s)
            return half_v

        def _project_ao_alltoall(o28_mat, layer_idx, done_key, parts):
            import torch.distributed as dist

            use_pre = ao_a2a_pre is not None and o28_mat is o28_2d and parts == ao_a2a_parts
            if use_pre:
                recv_v, cat_v, half_v, slices, ops_by_layer, loc_vs, rem_vs, cat_vs, half_vs = ao_a2a_pre
            else:
                buf = t_qkv.view(-1)
                sz_r = cur_hh * 3584
                sz_c = cur_hh * 7168
                recv_v = buf[:sz_r].view(cur_hh, 3584)
                cat_v = buf[sz_r : sz_r + sz_c].view(cur_hh, 7168)
                half_v = buf[sz_r + sz_c : sz_r + sz_c + cur_hh * 5376].view(cur_hh, 5376)
                if (
                    w4_align64_split
                    and parts == 2
                    and cur_hh >= 128
                    and (cur_hh % 64) == 0
                ):
                    _cut = max(64, min(cur_hh - 64, ((cur_hh // 2) // 64) * 64))
                    slices = [(0, _cut), (_cut, cur_hh)]
                else:
                    units = cur_hh // 16
                    slices = []
                    for j_p in range(parts):
                        s_p = 16 * (units * j_p // parts)
                        e_p = 16 * (units * (j_p + 1) // parts)
                        slices.append((s_p, e_p))
                ops_by_layer = loc_vs = rem_vs = cat_vs = half_vs = None

            rs_ready[0].record(work_s)
            c_s.wait_event(rs_ready[0])
            with torch.npu.stream(c_s):
                for j_p, (s_p, e_p) in enumerate(slices):
                    if ops_by_layer is not None:
                        p2p_ops = ops_by_layer[layer_idx][j_p]
                    else:
                        send_s = o28_mat[p0 + s_p : p0 + e_p]
                        recv_s = recv_v[s_p:e_p]
                        p2p_ops = [
                            dist.P2POp(dist.isend, send_s, self.peer, group=self.tp_group),
                            dist.P2POp(dist.irecv, recv_s, self.peer, group=self.tp_group),
                        ]
                    reqs = dist.batch_isend_irecv(p2p_ops)
                    for req in reqs:
                        req.wait()
                    a2a_done_ev[j_p].record(c_s)
            _use_dual_ab = (
                os.environ.get("H3_W4_AO_DUAL_A", "0") == "1"
                and callable(getattr(self.plan56, "run_with_gemm_dual_ab", None))
            )
            _wo0, _wo1 = w4_layer_pairs[layer_idx][1]
            for j_p, (s_p, e_p) in enumerate(slices):
                work_s.wait_event(a2a_done_ev[j_p])
                loc_s = loc_vs[j_p] if loc_vs is not None else o28_mat[r0 + s_p : r0 + e_p]
                rem_s = rem_vs[j_p] if rem_vs is not None else recv_v[s_p:e_p]
                half_s = half_vs[j_p] if half_vs is not None else half_v[s_p:e_p]
                if _use_dual_ab:
                    if self.rank == 0:
                        self.plan56.run_with_gemm_dual_ab(fa_q, fa_k, fa_v, fa_o, 1.0, loc_s, rem_s, _wo0, _wo1, half_s)
                    else:
                        self.plan56.run_with_gemm_dual_ab(fa_q, fa_k, fa_v, fa_o, 1.0, rem_s, loc_s, _wo0, _wo1, half_s)
                else:
                    cat_s = cat_vs[j_p] if cat_vs is not None else cat_v[s_p:e_p]
                    if self.rank == 0:
                        torch.cat((loc_s, rem_s), dim=1, out=cat_s)
                    else:
                        torch.cat((rem_s, loc_s), dim=1, out=cat_s)
                    _mm_dual(cat_s, layer_idx, 1, 1, half_s)
            ev[done_key].record(work_s)
            return half_v

        if has_nblk:
            aiv.set_aiv_nblk(nb_full)
        if dp.res_layers == 0:
            ev["sw_go"].record(work_s)
            c_s.wait_event(ev["sw_go"])
            with torch.npu.stream(c_s):
                dp._swap_peer(0, 0)
                pb_ev[0].record(c_s)

        aiv.mod_5376(rd_a, h_d, rd_c, b0_a2, rd_c, b0_n1_w, b0_a0, b0_a1, idx_d, eps0, 1)
        aiv.mod_5376(rt_a, h_t_loc, rt_c, b0_a2, rt_c, b0_n1_w, b0_a0, b0_a1, idx_t, eps0, 1)
        ev["t_c"].record(work_s)
        c_s.wait_event(ev["t_c"])
        with torch.npu.stream(c_s):
            self._p2p_ag_t(h_t_loc, h_t_peer)
            ev["t_ag"].record(c_s)
        if dp.res_layers == 0:
            work_s.wait_event(pb_ev[0])

        w4_overlap_tmod = os.environ.get("H3_W4_OVERLAP_TMOD", "0").strip() == "1"
        prev_t_m_half = None
        for i in range(n_layers):
            _, eps_n2, eps_qk, _, w_n2, w_qn, w_kn = w4_layer_meta[i]
            wq_loc, wo_loc, wf1_loc, wf2_loc = w4_layer_local[i]
            w4_r110_m, w4_r110_s = w4_r110_policy[i]
            if use_w4_decoupled:
                use_w4_cert = w4_r118_on and (not w4_r118_fm0) and (w4_r118_all or w4_r110_m == 0)
                w4_c56, w4_c28 = (self._r118_w4_diag_certs[i] if w4_diag_all else self._r118_w4_certs) if use_w4_cert else (None, None)
                nxt_slot = (i + 1) % n_slots
                need_swap_nxt = (i + 1 < n_layers) and (i + 1 >= dp.res_layers)
                if i > 0:
                    if i >= dp.res_layers:
                        work_s.wait_event(pb_ev[i % n_slots])
                    work_s.wait_event(ev["d_c"])
                    if not w4_overlap_tmod:
                        work_s.wait_event(ev["t_c"])
                # Slot 1: R72 D_QKV (q_s 100% idle! Eliminates d_qkv 1.41 GB/L + qkv_bnsd(d)!)
                wq_a, wq_b = w4_layer_pairs[i][0]
                if use_w4_cert:
                    self.plan56.run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_d, wq_a, wq_b, rope_d,
                        w_qn, w_kn, u_d, self.hr, eps_qk, _Q_SCALE_128,
                        3, 0, True, w4_c56,
                    )
                else:
                    self.plan56.run_with_gemm_qkv_post(
                        fa_q, fa_k, fa_v, h_d, wq_a, wq_b, rope_d,
                        w_qn, w_kn, u_d, self.hr, eps_qk, _Q_SCALE_128,
                        3, 0, True,
                    )
                # Slot 2: Standalone FA56(d)
                if use_w4_cert:
                    self.plan56.run_certified(fa_q, fa_k, fa_v, fa_o, 1.0, w4_c56, w4_r118_cs, w4_r118_fm0)
                elif w4_r110_gate_ok:
                    self.plan56.run(fa_q, fa_k, fa_v, fa_o, 1.0, w4_r110_m, w4_r110_s)
                else:
                    self.plan56.run(fa_q, fa_k, fa_v, fa_o, 1.0)
                if w4_dao_hide_a2a:
                    # W4 D_AO-hides-T_A2A + L2-hot back-to-back D_AO -> unsplit full-K T_AO (0-ULP exact!):
                    #   Slot 3..4: wait t_ag -> T_QKV -> FA28(T) into dedicated o28 (fa_o stays intact!)
                    #   Slot 5:    launch 1-part T_A2A on c_s || run D_AO on work_s (5.0 ms hides 0.5 ms P2P!)
                    #   Slot 6:    unsplit M=cur_hh full-K T_AO (hot W_AO in L2!) || mod_attn(D) on q_s
                    work_s.wait_event(ev["t_ag"])
                    prev_t_m_half = None
                    if use_w4_cert:
                        self.plan28.run_with_gemm_qkv_post(
                            q28, k28, v28, h_t, wq_loc, wq_loc, rope_t,
                            w_qn, w_kn, u_t, self.hr, eps_qk, _Q_SCALE_128,
                            0, 0, True, w4_c28,
                        )
                        self.plan28.run_certified(q28, k28, v28, o28, 1.0, w4_c28, w4_r118_cs, w4_r118_fm0)
                    else:
                        self.plan28.run_with_gemm_qkv_post(
                            q28, k28, v28, h_t, wq_loc, wq_loc, rope_t,
                            w_qn, w_kn, u_t, self.hr, eps_qk, _Q_SCALE_128,
                            0, 0, True,
                        )
                        if w4_r110_gate_ok:
                            self.plan28.run(q28, k28, v28, o28, 1.0, w4_r110_m, w4_r110_s)
                        else:
                            self.plan28.run(q28, k28, v28, o28, 1.0)
                    ev["fa28"].record(work_s)
                    c_s.wait_event(ev["fa28"])
                    _recv_v, _cat_v, _half_v, _slices_h, _ops_h, _loc_h, _rem_h, _cat_h, _half_h = ao_a2a_pre
                    import torch.distributed as _dist_h
                    with torch.npu.stream(c_s):
                        _reqs_h = _dist_h.batch_isend_irecv(_ops_h[i][0])
                        for _rq in _reqs_h:
                            _rq.wait()
                        a2a_done_ev[0].record(c_s)
                        if need_swap_nxt:
                            dp._swap_peer(i + 1, nxt_slot)
                            pb_ev[nxt_slot].record(c_s)
                    # D_AO runs on work_s concurrently with T_A2A on c_s!
                    _mm_dual(fa_o_2d, i, 1, 1, d_branch)
                    ev["d_oh"].record(work_s)
                    # Back-to-back unsplit M=cur_hh full-K T_AO (W_AO hot in L2!) || mod_attn(D) on q_s
                    work_s.wait_event(a2a_done_ev[0])
                    _use_dual_ab_h = (
                        os.environ.get("H3_W4_AO_DUAL_A", "0") == "1"
                        and callable(getattr(self.plan56, "run_with_gemm_dual_ab", None))
                    )
                    _wo0_h, _wo1_h = w4_layer_pairs[i][1]
                    if _use_dual_ab_h:
                        if self.rank == 0:
                            self.plan56.run_with_gemm_dual_ab(
                                fa_q, fa_k, fa_v, fa_o, 1.0, _loc_h[0], _rem_h[0], _wo0_h, _wo1_h, _half_h[0]
                            )
                        else:
                            self.plan56.run_with_gemm_dual_ab(
                                fa_q, fa_k, fa_v, fa_o, 1.0, _rem_h[0], _loc_h[0], _wo0_h, _wo1_h, _half_h[0]
                            )
                    else:
                        if self.rank == 0:
                            torch.cat((_loc_h[0], _rem_h[0]), dim=1, out=_cat_h[0])
                        else:
                            torch.cat((_rem_h[0], _loc_h[0]), dim=1, out=_cat_h[0])
                        _mm_dual(_cat_h[0], i, 1, 1, _half_h[0])
                    ev["t_o"].record(work_s)
                    t_ao_half = _half_v
                    q_s.wait_event(ev["d_oh"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs_s4)
                        aiv.mod_5376(
                            rd_a, h_d, rd_c, adaln[i, 2], d_branch,
                            w_n2, adaln[i, 3], adaln[i, 4], idx_d, eps_n2, 0,
                        )
                        ev["d_ct"].record(q_s)
                        q_s.wait_event(ev["t_o"])
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_w4_t_attn)
                        _t_mod_dst = h_t_pad_head if h_t_pad_head is not None else h_t_loc
                        aiv.mod_5376(
                            rt_a, _t_mod_dst, rt_c, adaln[i, 2], t_ao_half,
                            w_n2, adaln[i, 3], adaln[i, 4], idx_t, eps_n2, 0,
                        )
                        ev["t_c2"].record(q_s)
                    rd_c, rd_a = rd_a, rd_c
                else:
                    # Slot 3: D_AO (1 unsplit call instead of 4 -> -462 MiB/L HBM!)
                    _mm_dual(fa_o_2d, i, 1, 1, d_branch)
                    ev["d_oh"].record(work_s)
                    # Slot 4: T_QKV (R72 fused 28H when H3_W4_R72_TQKV=1 -> -1.36 GB/L HBM & 0 exposed qkv_bnsd!)
                    work_s.wait_event(ev["t_ag"])
                    prev_t_m_half = None
                    if use_w4_r72_tqkv:
                        if use_w4_cert:
                            self.plan28.run_with_gemm_qkv_post(
                                q28, k28, v28, h_t, wq_loc, wq_loc, rope_t,
                                w_qn, w_kn, u_t, self.hr, eps_qk, _Q_SCALE_128,
                                0, 0, True, w4_c28,
                            )
                        else:
                            self.plan28.run_with_gemm_qkv_post(
                                q28, k28, v28, h_t, wq_loc, wq_loc, rope_t,
                                w_qn, w_kn, u_t, self.hr, eps_qk, _Q_SCALE_128,
                                0, 0, True,
                            )
                    else:
                        _mm_local(h_t, wq_loc, t_qkv)
                        ev["t_q"].record(work_s)
                        q_s.wait_event(ev["d_oh"])
                        with torch.npu.stream(q_s):
                            if has_nblk:
                                aiv.set_aiv_nblk(nb_qs_s4)
                            aiv.mod_5376(
                                rd_a, h_d, rd_c, adaln[i, 2], d_branch,
                                w_n2, adaln[i, 3], adaln[i, 4], idx_d, eps_n2, 0,
                            )
                            ev["d_ct"].record(q_s)
                            q_s.wait_event(ev["t_q"])
                            aiv.qkv_bnsd_bf16_scaled(
                                t_qkv, rope_t, w_qn, w_kn,
                                q28, k28, v28, u_t, self.hr, eps_qk, _Q_SCALE_128,
                            )
                            ev["t_a"].record(q_s)
                        rd_c, rd_a = rd_a, rd_c
                        work_s.wait_event(ev["t_a"])
                    # Slot 5: Standalone FA28(t)
                    if use_w4_cert and use_w4_r72_tqkv:
                        self.plan28.run_certified(q28, k28, v28, o28, 1.0, w4_c28, w4_r118_cs, w4_r118_fm0)
                    elif w4_r110_gate_ok:
                        self.plan28.run(q28, k28, v28, o28, 1.0, w4_r110_m, w4_r110_s)
                    else:
                        self.plan28.run(q28, k28, v28, o28, 1.0)
                    if use_w4_r72_tqkv:
                        ev["fa28"].record(work_s)
                    # Slot 6: T_O (Full-K FP32 AllToAll or MC2 RS) + swap peer(i+1) on c_s + mod_attn on q_s
                    if ao_a2a_parts > 0:
                        t_ao_half = _project_ao_alltoall(o28_2d, i, "t_o", ao_a2a_parts)
                    else:
                        t_ao_half = _project_rs(o28_2d, wo_loc, "t_o", rs_o_parts)
                    if need_swap_nxt:
                        c_s.wait_event(a2a_done_ev[ao_a2a_parts - 1] if (ao_a2a_parts > 0 and n_slots >= 2) else ev["t_o"])
                        with torch.npu.stream(c_s):
                            dp._swap_peer(i + 1, nxt_slot)
                            pb_ev[nxt_slot].record(c_s)
                    if use_w4_r72_tqkv:
                        q_s.wait_event(ev["fa28"])
                        with torch.npu.stream(q_s):
                            if has_nblk:
                                aiv.set_aiv_nblk(nb_qs_s4)
                            aiv.mod_5376(
                                rd_a, h_d, rd_c, adaln[i, 2], d_branch,
                                w_n2, adaln[i, 3], adaln[i, 4], idx_d, eps_n2, 0,
                            )
                            ev["d_ct"].record(q_s)
                            q_s.wait_event(ev["t_o"])
                            if has_nblk:
                                aiv.set_aiv_nblk(nb_w4_t_attn)
                            aiv.mod_5376(
                                rt_a, h_t_loc, rt_c, adaln[i, 2], t_ao_half,
                                w_n2, adaln[i, 3], adaln[i, 4], idx_t, eps_n2, 0,
                            )
                            if h_t_pad_head is not None:
                                h_t_pad_head.copy_(h_t_loc)
                            ev["t_c2"].record(q_s)
                        rd_c, rd_a = rd_a, rd_c
                    else:
                        q_s.wait_event(ev["t_o"])
                        with torch.npu.stream(q_s):
                            if has_nblk:
                                aiv.set_aiv_nblk(nb_qs)
                            aiv.mod_5376(
                                rt_a, h_t_loc, rt_c, adaln[i, 2], t_ao_half,
                                w_n2, adaln[i, 3], adaln[i, 4], idx_t, eps_n2, 0,
                            )
                            if h_t_pad_head is not None:
                                h_t_pad_head.copy_(h_t_loc)
                            ev["t_c2"].record(q_s)
                rt_c, rt_a = rt_a, rt_c
                # Slot 7 & 8: R72 D_FC1 -> SwiGLU + R72 T_FC1 -> SwiGLU (q_s 100% idle! Eliminates d_fc1 3.12 GB/L!)
                work_s.wait_event(ev["d_ct"])
                if not w4_overlap_tmod:
                    work_s.wait_event(ev["t_c2"])
                    t_ao_half = None
                wf1_a, wf1_b = w4_layer_pairs[i][2]
                self.plan56.run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, h_d, wf1_a, wf1_b,
                    d_sw, 2, w4_r72_bn, w4_r72_gm,
                )
                if w4_overlap_tmod:
                    work_s.wait_event(ev["t_c2"])
                    t_ao_half = None
                ht_in = h_t_pad if h_t_pad is not None else h_t_loc
                self.plan56.run_with_gemm_fc1_post(
                    fa_q, fa_k, fa_v, ht_in, wf1_a, wf1_b,
                    t_sw_loc, 2, w4_r72_bn, w4_r72_gm,
                )
                ev["t_f1"].record(work_s)
                # Slot 9: Back-to-back D_FC2 + T_FC2 (preserves W_FC2 L2 warmth!)
                _mm_dual(d_sw, i, 3, 1, d_branch)
                ev["d_m"].record(work_s)
                _mm_dual(t_sw_loc, i, 3, 1, t_m_buf)
                ev["t_m"].record(work_s)
                t_m_half = t_m_half_pre
                # Slot 10: Overlap mod_mlp(d) + mod_mlp(t) on q_s + p2p_ag_t(i+1) on c_s
                q_s.wait_event(ev["d_m"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs)
                    if i + 1 < n_layers:
                        nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = w4_layer_meta[i + 1]
                        aiv.mod_5376(
                            rd_a, h_d, rd_c, adaln[i, 5], d_branch,
                            nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_d, nxt_eps_n1, 0,
                        )
                    else:
                        aiv.mod_5376(
                            rd_a, rd_a, rd_c, adaln[i, 5], d_branch,
                            rd_c, adaln[i, 5], adaln[i, 5], idx_d, 1e-6, 2,
                        )
                    ev["d_c"].record(q_s)
                    q_s.wait_event(ev["t_m"])
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_w4_t_mlp)
                    if i + 1 < n_layers:
                        aiv.mod_5376(
                            rt_a, h_t_loc, rt_c, adaln[i, 5], t_m_half,
                            nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_t, nxt_eps_n1, 0,
                        )
                    else:
                        aiv.mod_5376(
                            rt_a, rt_a, rt_c, adaln[i, 5], t_m_half,
                            rt_c, adaln[i, 5], adaln[i, 5], idx_t, 1e-6, 2,
                        )
                    ev["t_c"].record(q_s)
                rd_c, rd_a = rd_a, rd_c
                rt_c, rt_a = rt_a, rt_c
                if i + 1 < n_layers:
                    c_s.wait_event(ev["t_m"])
                    c_s.wait_event(ev["t_c"])
                    with torch.npu.stream(c_s):
                        self._p2p_ag_t(h_t_loc, h_t_peer)
                        ev["t_ag"].record(c_s)
                prev_t_m_half = t_m_half
                t_m_half = None
                continue
            nxt_slot = (i + 1) % n_slots
            need_swap_nxt = (i + 1 < n_layers) and (i + 1 >= dp.res_layers)

            if i > 0:
                if i >= dp.res_layers:
                    work_s.wait_event(pb_ev[i % n_slots])
                work_s.wait_event(ev["d_c"])
            _mm_dual(h_d, i, 0, 3, d_qkv)
            ev["d_q"].record(work_s)

            q_s.wait_event(ev["d_q"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs_s2_b3)
                aiv.qkv_bnsd_bf16_scaled(
                    d_qkv, rope_d, w_qn, w_kn,
                    fa_q, fa_k, fa_v, u_d, self.hr, eps_qk, _Q_SCALE_128,
                )
                ev["d_a"].record(q_s)

            work_s.wait_event(ev["t_ag"])
            prev_t_m_half = None
            if m_tq_head > 0:
                _mm_local(h_t[:m_tq_head], wq_loc, t_qkv[:m_tq_head])

            work_s.wait_event(ev["d_a"])
            if need_swap_nxt and swap_in_fa:
                sw_go_ev[nxt_slot].record(work_s)
                c_s.wait_event(sw_go_ev[nxt_slot])
                with torch.npu.stream(c_s):
                    dp._swap_peer(i + 1, nxt_slot)
                    pb_ev[nxt_slot].record(c_s)
            if q_split:
                # Q-Range Split FA56 (100% dense full K/V, bit-exact 0-ULP!):
                #   Seg 1: FA56[0, q_cut) + T_QKV_tail (AUX/FA ~42.7%)
                #   Seg 2: FA56[q_cut, S) + D_FC1[0, m_a) (AUX/FA ~45.9%)
                #   Seg 3: FA28 + D_FC1[m_a, m_a+m_b) (AUX/FA ~53.0%)
                if w4_r110_gate_ok:
                    self.plan56.run_with_gemm(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_t[m_tq_head:], wq_loc, t_qkv[m_tq_head:], 1, 0, q_pairs,
                        w4_r110_m, w4_r110_s,
                    )
                else:
                    self.plan56.run_with_gemm(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_t[m_tq_head:], wq_loc, t_qkv[m_tq_head:], 1, 0, q_pairs,
                    )
                _mm_dual(fa_o_2d[:m_a], i, 1, 1, d_branch[:m_a])
                ev["d_oh"].record(work_s)
                q_s.wait_event(ev["d_oh"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s4)
                    aiv.mod_5376(
                        rd_a[:m_a], h_d[:m_a], rd_c[:m_a],
                        adaln[i, 2], d_branch[:m_a], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_d[:m_a], eps_n2, 0,
                    )
                    ev["d_ch"].record(q_s)
                _mm_dual(fa_o_2d[m_a:q_cut], i, 1, 1, d_branch[m_a:q_cut])
                work_s.wait_event(ev["d_ch"])

                wf1_a, wf1_b = w4_layer_pairs[i][2]
                if w4_r110_gate_ok:
                    self.plan56.run_with_gemm_dual(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_d[:m_a], wf1_a, wf1_b, d_fc1[:m_a], 1, 2, q_pairs, 0,
                        w4_r110_m, w4_r110_s,
                    )
                else:
                    self.plan56.run_with_gemm_dual(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_d[:m_a], wf1_a, wf1_b, d_fc1[:m_a], 1, 2, q_pairs, 0,
                    )
                ev["t_q"].record(work_s)

                _mm_dual(fa_o_2d[q_cut:m_ab], i, 1, 1, d_branch[q_cut:m_ab])
                ev["d_oh2"].record(work_s)
                q_s.wait_event(ev["t_q"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s4)
                    aiv.qkv_bnsd_bf16_scaled(
                        t_qkv, rope_t, w_qn, w_kn,
                        q28, k28, v28, u_t, self.hr, eps_qk, _Q_SCALE_128,
                    )
                    ev["t_a"].record(q_s)
                    aiv.mod_5376(
                        rd_a[m_a:q_cut], h_d[m_a:q_cut], rd_c[m_a:q_cut],
                        adaln[i, 2], d_branch[m_a:q_cut], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_d[m_a:q_cut], eps_n2, 0,
                    )
                    q_s.wait_event(ev["d_oh2"])
                    aiv.mod_5376(
                        rd_a[q_cut:m_ab], h_d[q_cut:m_ab], rd_c[q_cut:m_ab],
                        adaln[i, 2], d_branch[q_cut:m_ab], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_d[q_cut:m_ab], eps_n2, 0,
                    )
                    ev["d_ch2"].record(q_s)

                _mm_dual(fa_o_2d[m_ab:], i, 1, 1, d_branch[m_ab:])
                ev["d_ot"].record(work_s)
                work_s.wait_event(ev["t_a"])
                work_s.wait_event(ev["d_ch2"])

                if w4_r110_gate_ok:
                    self.plan28.run_with_gemm_dual(
                        q28, k28, v28, o28, 1.0, h_d[m_a:m_ab], wf1_a, wf1_b, d_fc1[m_a:m_ab], 1, 2,
                        0, 0, w4_r110_m, w4_r110_s,
                    )
                else:
                    self.plan28.run_with_gemm_dual(
                        q28, k28, v28, o28, 1.0, h_d[m_a:m_ab], wf1_a, wf1_b, d_fc1[m_a:m_ab], 1, 2,
                    )
                ev["fa28"].record(work_s)
                cur_df_end = m_ab
                cur_sw_pre = m_sw_pre
            else:
                if w4_r110_gate_ok:
                    self.plan56.run_with_gemm(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_t[m_tq_head:], wq_loc, t_qkv[m_tq_head:], 1,
                        0, 0, w4_r110_m, w4_r110_s,
                    )
                else:
                    self.plan56.run_with_gemm(
                        fa_q, fa_k, fa_v, fa_o, 1.0, h_t[m_tq_head:], wq_loc, t_qkv[m_tq_head:], 1,
                    )
                ev["t_q"].record(work_s)

                _mm_dual(fa_o_2d[:m_df_head], i, 1, 1, d_branch[:m_df_head])
                ev["d_oh"].record(work_s)
                q_s.wait_event(ev["t_q"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs_s4)
                    aiv.qkv_bnsd_bf16_scaled(
                        t_qkv, rope_t, w_qn, w_kn,
                        q28, k28, v28, u_t, self.hr, eps_qk, _Q_SCALE_128,
                    )
                    ev["t_a"].record(q_s)
                    q_s.wait_event(ev["d_oh"])
                    aiv.mod_5376(
                        rd_a[:m_df_head], h_d[:m_df_head], rd_c[:m_df_head],
                        adaln[i, 2], d_branch[:m_df_head], w_n2, adaln[i, 3], adaln[i, 4],
                        idx_d[:m_df_head], eps_n2, 0,
                    )
                    ev["d_ch"].record(q_s)

                _mm_dual(fa_o_2d[m_df_head:], i, 1, 1, d_branch[m_df_head:])
                ev["d_ot"].record(work_s)
                work_s.wait_event(ev["t_a"])
                work_s.wait_event(ev["d_ch"])

                wf1_a, wf1_b = w4_layer_pairs[i][2]
                if w4_r110_gate_ok:
                    self.plan28.run_with_gemm_dual(
                        q28, k28, v28, o28, 1.0, h_d[:m_df_head], wf1_a, wf1_b, d_fc1[:m_df_head], 1, 2,
                        0, 0, w4_r110_m, w4_r110_s,
                    )
                else:
                    self.plan28.run_with_gemm_dual(
                        q28, k28, v28, o28, 1.0, h_d[:m_df_head], wf1_a, wf1_b, d_fc1[:m_df_head], 1, 2,
                    )
                ev["fa28"].record(work_s)
                cur_df_end = m_df_head
                cur_sw_pre = m_df_head

            if need_swap_nxt and swap_in_fa:
                work_s.wait_event(pb_ev[nxt_slot])
            if ao_a2a_parts > 0:
                t_ao_half = _project_ao_alltoall(o28_2d, i, "t_o", ao_a2a_parts)
            else:
                t_ao_half = _project_rs(o28_2d, wo_loc, "t_o", rs_o_parts)

            # Keep q_s 100% idle during FA28 (40/40 AIVs for FA28); overlap D_mod_tail behind T_O MC2,
            # then prioritize T_mod (unblocking T_FFN_AG + peer swap on c_s) before D_SW_pre (clears t_fc1 alias).
            q_s.wait_event(ev["d_ot"])
            q_s.wait_event(ev["fa28"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                aiv.mod_5376(
                    rd_a[cur_df_end:], h_d[cur_df_end:], rd_c[cur_df_end:],
                    adaln[i, 2], d_branch[cur_df_end:], w_n2, adaln[i, 3], adaln[i, 4],
                    idx_d[cur_df_end:], eps_n2, 0,
                )
                ev["d_ct"].record(q_s)
                if w4n1_r72_mode == 1:
                    d_sw_cut = cur_hr - m_pad
                    if d_sw_cut > 0:
                        aiv.swiglu_bf16(d_fc1[:d_sw_cut], d_sw[:d_sw_cut])
                    ev["d_swh"].record(q_s)
                q_s.wait_event(ev["t_o"])
                aiv.mod_5376(
                    rt_a, h_t_loc, rt_c, adaln[i, 2], t_ao_half,
                    w_n2, adaln[i, 3], adaln[i, 4], idx_t, eps_n2, 0,
                )
                if use_w4n1 and h_t_pad_head is not None:
                    h_t_pad_head.copy_(h_t_loc)
                ev["t_c2"].record(q_s)
                if w4n1_r72_mode != 1:
                    aiv.swiglu_bf16(d_fc1[:cur_sw_pre], d_sw[:cur_sw_pre])
                    ev["d_swh"].record(q_s)
                    if cur_sw_pre < cur_df_end:
                        aiv.swiglu_bf16(d_fc1[cur_sw_pre:cur_df_end], d_sw[cur_sw_pre:cur_df_end])
            rd_c, rd_a = rd_a, rd_c
            rt_c, rt_a = rt_a, rt_c

            if use_w4n1:
                # W4-N1 pad64: 0 T_FFN_AG & 0 T_FC2_RS! Swap i+1 peer weights right after T_O comm completes.
                if need_swap_nxt:
                    c_s.wait_event(a2a_done_ev[ao_a2a_parts - 1] if (ao_a2a_parts > 0 and n_slots >= 2) else ev["t_o"])
                    with torch.npu.stream(c_s):
                        dp._swap_peer(i + 1, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)

                work_s.wait_event(ev["d_ct"])
                _mm_dual(h_d[cur_df_end:], i, 2, 2, d_fc1[cur_df_end:])
                ev["d_f1"].record(work_s)

                ht_in = h_t_pad if h_t_pad is not None else h_t_loc
                if w4n1_r72_mode == 1:
                    # R90 Mode 1: q_s is 100% IDLE after ev["t_c2"]! Run R72 T_FC1->SwiGLU + Companion D_SW[cur_hr-m_pad:]
                    work_s.wait_event(ev["t_c2"])
                    t_ao_half = None
                    d_sw_cut = cur_hr - m_pad
                    self.plan56.run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, ht_in, wf1_a, wf1_b,
                        t_sw_loc, 2, w4_r72_bn, w4_r72_gm,
                        d_fc1[d_sw_cut:], d_sw[d_sw_cut:],
                    )
                    ev["t_f1"].record(work_s)

                    _mm_dual(d_sw, i, 3, 1, d_branch)
                    ev["d_m"].record(work_s)
                    _mm_dual(t_sw_loc, i, 3, 1, t_m_buf)
                    ev["t_m"].record(work_s)
                    t_m_half = t_m_half_pre
                elif w4n1_r72_mode == 2:
                    # R90 Mode 2: Finish all d_sw -> D_FC2 -> deconflicted R72 T_FC1 solo -> T_FC2
                    q_s.wait_event(ev["d_f1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs)
                        aiv.swiglu_bf16(d_fc1[cur_df_end:], d_sw[cur_df_end:])
                        ev["d_swt"].record(q_s)
                    work_s.wait_event(ev["d_swt"])
                    _mm_dual(d_sw, i, 3, 1, d_branch)
                    ev["d_m"].record(work_s)

                    work_s.wait_event(ev["t_c2"])
                    t_ao_half = None
                    self.plan56.run_with_gemm_fc1_post(
                        fa_q, fa_k, fa_v, ht_in, wf1_a, wf1_b,
                        t_sw_loc, 2, w4_r72_bn, w4_r72_gm,
                    )
                    ev["t_f1"].record(work_s)
                    _mm_dual(t_sw_loc, i, 3, 1, t_m_buf)
                    ev["t_m"].record(work_s)
                    t_m_half = t_m_half_pre
                else:
                    work_s.wait_event(ev["d_swh"])
                    work_s.wait_event(ev["t_c2"])
                    t_ao_half = None
                    _mm_dual(ht_in, i, 2, 2, t_fc1_loc)
                    ev["t_f1"].record(work_s)
                    q_s.wait_event(ev["d_f1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs)
                        aiv.swiglu_bf16(d_fc1[cur_df_end:], d_sw[cur_df_end:])
                        ev["d_swt"].record(q_s)

                    work_s.wait_event(ev["d_swt"])
                    _mm_dual(d_sw, i, 3, 1, d_branch)
                    ev["d_m"].record(work_s)
                    q_s.wait_event(ev["t_f1"])
                    with torch.npu.stream(q_s):
                        if has_nblk:
                            aiv.set_aiv_nblk(nb_qs)
                        aiv.swiglu_bf16(t_fc1_loc_head, t_sw_loc_head)
                        if t_sw_loc_tail is not None:
                            t_sw_loc_tail.zero_()
                        ev["t_sw"].record(q_s)
                    work_s.wait_event(ev["t_sw"])

                    _mm_dual(t_sw_loc, i, 3, 1, t_m_buf)
                    ev["t_m"].record(work_s)
                    t_m_half = t_m_half_pre
            else:
                c_s.wait_event(ev["t_o"])
                c_s.wait_event(ev["t_c2"])
                with torch.npu.stream(c_s):
                    self._p2p_ag_t(h_t_loc, h_t_peer)
                    ev["t_ffn_ag"].record(c_s)
                    if need_swap_nxt and not swap_in_fa:
                        dp._swap_peer(i + 1, nxt_slot)
                        pb_ev[nxt_slot].record(c_s)

                work_s.wait_event(ev["d_ct"])
                _mm_dual(h_d[cur_df_end:], i, 2, 2, d_fc1[cur_df_end:])
                ev["d_f1"].record(work_s)

                work_s.wait_event(ev["d_swh"])
                work_s.wait_event(ev["t_ffn_ag"])
                t_ao_half = None
                _mm_local(h_t, wf1_loc, t_fc1)
                ev["t_f1"].record(work_s)
                q_s.wait_event(ev["d_f1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs)
                    aiv.swiglu_bf16(d_fc1[cur_df_end:], d_sw[cur_df_end:])
                    ev["d_swt"].record(q_s)

                work_s.wait_event(ev["d_swt"])
                _mm_dual(d_sw, i, 3, 1, d_branch)
                ev["d_m"].record(work_s)
                q_s.wait_event(ev["t_f1"])
                with torch.npu.stream(q_s):
                    if has_nblk:
                        aiv.set_aiv_nblk(nb_qs)
                    aiv.swiglu_bf16(t_fc1, t_sw)
                    ev["t_sw"].record(q_s)

                work_s.wait_event(ev["t_sw"])
                if need_swap_nxt and not swap_in_fa:
                    work_s.wait_event(pb_ev[nxt_slot])
                t_m_half = _project_rs(t_sw, wf2_loc, "t_m", rs_fc2_parts)

            q_s.wait_event(ev["d_m"])
            if w4n1_r72_mode == 2:
                q_s.wait_event(ev["t_f1"])
            with torch.npu.stream(q_s):
                if has_nblk:
                    aiv.set_aiv_nblk(nb_qs)
                if i + 1 < n_layers:
                    nxt_eps_n1, _, _, nxt_w_n1, _, _, _ = w4_layer_meta[i + 1]
                    aiv.mod_5376(
                        rd_a, h_d, rd_c, adaln[i, 5], d_branch,
                        nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_d, nxt_eps_n1, 0,
                    )
                    ev["d_c"].record(q_s)
                else:
                    aiv.mod_5376(
                        rd_a, rd_a, rd_c, adaln[i, 5], d_branch,
                        rd_c, adaln[i, 5], adaln[i, 5], idx_d, 1e-6, 2,
                    )
                    ev["d_c"].record(q_s)
                q_s.wait_event(ev["t_m"])
                if i + 1 < n_layers:
                    aiv.mod_5376(
                        rt_a, h_t_loc, rt_c, adaln[i, 5], t_m_half,
                        nxt_w_n1, adaln[i + 1, 0], adaln[i + 1, 1], idx_t, nxt_eps_n1, 0,
                    )
                    ev["t_c"].record(q_s)
                else:
                    aiv.mod_5376(
                        rt_a, rt_a, rt_c, adaln[i, 5], t_m_half,
                        rt_c, adaln[i, 5], adaln[i, 5], idx_t, 1e-6, 2,
                    )
                    ev["t_c"].record(q_s)

            rd_c, rd_a = rd_a, rd_c
            rt_c, rt_a = rt_a, rt_c
            if i + 1 < n_layers:
                c_s.wait_event(ev["t_m"])
                c_s.wait_event(ev["t_c"])
                with torch.npu.stream(c_s):
                    self._p2p_ag_t(h_t_loc, h_t_peer)
                    ev["t_ag"].record(c_s)
            prev_t_m_half = t_m_half
            t_m_half = None

        work_s.wait_event(ev["d_c"])
        work_s.wait_event(ev["t_c"])
        del prev_t_m_half
        return rd_c, rd_a, rt_c

    def run(self, hidden, t_emb, indices, rope, used_tuple, *, sharded_final_id=None):
        import torch
        import torch.distributed as dist

        dp = self.dp
        u_t = tuple(int(u) for u in used_tuple)
        cur_hr = int(hidden.shape[0]) // 3
        cur_hh = cur_hr // 2

        # Invalidate parent DP runner caches since we share its rope/idx/plan56 buffers.
        dp._last_rope_sig = dp._last_rope_ref = None
        dp._last_idx_sig = dp._last_idx_ref = None
        dp._last_used = [None, None]

        u_d = u_t[self.rank]
        u_t_img = u_t[2]
        scratch = config.scope.get()
        # P1-01 FIX: Final W4 eligibility & single 13-int consensus vote hoisted BEFORE slab allocation (0 dual-slab peak!).
        w4_mode = self._resolve_w4_mode(cur_hr, u_d, u_t_img)

        # P0-F FIX: Guard W4 slab allocation, _resolve_adaln_stack, local views, and input copies with symmetric
        # consensus BEFORE entering _run_body() / first P2P (rolls back newly-cached sp3_wave_ws on failure!).
        w4_ws_ok = 1
        w4_ws_exc: BaseException | None = None
        ws_newly_allocated = False
        want_local_final = False
        slab = None
        rd_c = rd_a = rt_c = rt_a = idx_d = idx_t = rope_d = rope_t = None
        main_s = None
        try:
            want_local_final = (
                sharded_final_id is not None
                and scratch is not None
                and os.environ.get("H3_FAST_FINAL_LAYER", "1") != "0"
                and os.environ.get("H3_W4_LOCAL_FINAL", "1") != "0"
            )
            adaln_stack = _resolve_adaln_stack(dp.blocks, t_emb, dp.k_adaln, self.device)
            rope_ver = None if rope.is_inference() else rope._version
            rope_sig = (rope.data_ptr(), rope_ver, 3, cur_hr) if rope_ver is not None else None
            rope_same = (
                rope_sig is not None
                and self._last_rope_ref is not None
                and self._last_rope_ref() is rope
                and self._last_rope_sig == rope_sig
            )
            idx_ver = None if indices.is_inference() else indices._version
            idx_sig = (indices.data_ptr(), idx_ver, 3, cur_hr) if idx_ver is not None else None
            idx_same = (
                idx_sig is not None
                and self._last_idx_ref is not None
                and self._last_idx_ref() is indices
                and self._last_idx_sig == idx_sig
            )

            w4_reclaim_ws = w4_mode["w4_reclaim_ws"]
            w4_slab_cols = 10752 if w4_reclaim_ws else 39424
            ws_key = ("mixed_b3", self.hr, self.device, w4_slab_cols)
            ws_cached = scratch.get("sp3_wave_ws") if scratch is not None else None
            if ws_cached is not None and ws_cached[0] == ws_key:
                slab = ws_cached[1]
            else:
                if scratch is not None and ws_cached is not None:
                    scratch.pop("sp3_wave_ws", None)
                    del ws_cached
                slab = torch.empty((self.hr * w4_slab_cols,), dtype=torch.bfloat16, device=self.device)
                ws_newly_allocated = True
                if scratch is not None:
                    scratch["sp3_wave_ws"] = (ws_key, slab)

            rd_c = dp.res_b[0][:cur_hr]
            rd_a = dp.res_alt[0][:cur_hr]
            rt_c = dp.res_b[1][:cur_hh]
            rt_a = dp.res_alt[1][:cur_hh]
            idx_d = dp.idx_b[0][:cur_hr]
            idx_t = dp.idx_b[1][:cur_hh]
            rope_d = dp.rope[0][:cur_hr]
            rope_t = dp.rope[1][:cur_hr]

            d_slc = slice(self.rank * cur_hr, (self.rank + 1) * cur_hr)
            t_full_slc = slice(2 * cur_hr, 3 * cur_hr)
            t_half_slc = slice(2 * cur_hr + self.rank * cur_hh, 2 * cur_hr + (self.rank + 1) * cur_hh)

            main_s = torch.npu.current_stream(self.device)
            self.evs["in"].record(main_s)
            self.work_s.wait_event(self.evs["in"])
            with torch.npu.stream(self.work_s):
                if self._last_used[0] != u_d:
                    self.plan56.set_actual_seqlen(u_d)
                    self._last_used[0] = u_d
                if self._last_used[1] != u_t_img:
                    self.plan28.set_actual_seqlen(u_t_img)
                    self._last_used[1] = u_t_img
                if not rope_same:
                    rope_d.copy_(rope[d_slc])
                    rope_t.copy_(rope[t_full_slc])
                rd_c.copy_(hidden[d_slc])
                rt_c.copy_(hidden[t_half_slc])
                if not idx_same:
                    id_d = indices[d_slc]
                    id_t = indices[t_half_slc]
                    idx_d.copy_(id_d.to(torch.int64) if id_d.dtype != torch.int64 else id_d)
                    idx_t.copy_(id_t.to(torch.int64) if id_t.dtype != torch.int64 else id_t)
                self._last_rope_sig = rope_sig
                self._last_rope_ref = weakref.ref(rope) if rope_sig is not None else None
                self._last_idx_sig = idx_sig
                self._last_idx_ref = weakref.ref(indices) if idx_sig is not None else None
                dp._adaln_buf_stats_key = None
                dp.adaln_buf.copy_(adaln_stack)
                dp._adaln_buf_stats_key = _r110_adaln_immutable_key(adaln_stack, dp.adaln_buf)
        except BaseException as exc:  # noqa: BLE001
            w4_ws_ok = 0
            w4_ws_exc = exc

        if dp.cpu_group is not None:
            v_w4_ws = _vote([int(w4_ws_ok), int(want_local_final)], dp.cpu_group)
            if not bool(v_w4_ws[0]):
                if ws_newly_allocated and scratch is not None:
                    scratch.pop("sp3_wave_ws", None)
                self._last_rope_sig = self._last_rope_ref = None
                self._last_idx_sig = self._last_idx_ref = None
                self._last_used = [None, None]
                slab = None
                if w4_ws_exc is not None:
                    raise w4_ws_exc
                raise RuntimeError("W4 Mixed runner peer failed during slab/input prep before first P2P")
            use_local_final = bool(v_w4_ws[1])
        elif w4_ws_exc is not None:
            if ws_newly_allocated and scratch is not None:
                scratch.pop("sp3_wave_ws", None)
            self._last_rope_sig = self._last_rope_ref = None
            self._last_idx_sig = self._last_idx_ref = None
            self._last_used = [None, None]
            slab = None
            raise w4_ws_exc
        else:
            use_local_final = bool(want_local_final)

        def _rollback_w4_wave():
            if ws_newly_allocated and scratch is not None:
                scratch.pop("sp3_wave_ws", None)
            self._last_rope_sig = self._last_rope_ref = None
            self._last_idx_sig = self._last_idx_ref = None
            self._last_used = [None, None]

        _body_failed = False
        final_p2p_entry = None
        with torch.npu.stream(self.work_s):
            try:
                rd_out, rd_spare, rt_out = self._run_body(
                    cur_hr,
                    u_d,
                    u_t_img,
                    rd_c,
                    rd_a,
                    rt_c,
                    rt_a,
                    idx_d,
                    idx_t,
                    rope_d,
                    rope_t,
                    slab,
                    w4_mode,
                    global_seq_len=max(int(u) for u in u_t),
                    prebuild_final_p2p=(not use_local_final),
                )
                final_p2p_entry = getattr(self, "_step_final_p2p_ops", None)
                self._step_final_p2p_ops = None
            except BaseException:
                _body_failed = True
                # P1-C FIX: Immediately roll back runner-newly-allocated sp3_wave_ws & cache sigs on _run_body failure.
                _rollback_w4_wave()
                raise
            finally:
                # P1-A FIX: Unconditionally release all pure-Python P2P descriptor caches FIRST, then run AIV/stream/
                # event cleanup independently so secondary errors never skip cache release or mask body exceptions!
                dp._step_swap_p2p_ops = None
                self._step_ag_t_p2p_ops = None
                self._step_final_p2p_ops = None
                _cleanup_err: BaseException | None = None
                if callable(getattr(self.aiv, "set_aiv_nblk", None)):
                    try:
                        self.aiv.set_aiv_nblk(dp._full_aiv_nblk)
                    except BaseException as _ce:  # noqa: BLE001
                        _cleanup_err = _cleanup_err or _ce
                for _hs in (self.q_s, self.c_s):
                    try:
                        self.work_s.wait_stream(_hs)
                    except BaseException as _ce:  # noqa: BLE001
                        _cleanup_err = _cleanup_err or _ce
                try:
                    self.evs["out"].record(self.work_s)
                    main_s.wait_event(self.evs["out"])
                except BaseException as _ce:  # noqa: BLE001
                    _cleanup_err = _cleanup_err or _ce
                if _cleanup_err is not None:
                    if _body_failed:
                        _safe_log(f"rank={self.rank} W4 finally cleanup error after body failure: {_cleanup_err!r}")
                    else:
                        _rollback_w4_wave()
                        raise _cleanup_err
        del slab

        # Local D0/D1 FinalLayer ownership: skip 84.7 MiB/step (1.061 GB/6-step) P2P hidden exchange
        # when handing off directly to fast FinalLayer (projects local D_rank_lo/hi + T2_rank, gathers 96-dim vel).
        if use_local_final:
            parts = [rd_out[:cur_hh], rd_out[cur_hh:cur_hr], rt_out]
            sentinel = hidden.new_empty((0, 5376))
            scratch["sharded_final_handoff"] = (
                sentinel,
                sharded_final_id,
                parts,
                cur_hr,
                cur_hh,
                self.rank,
                self.tp_group,
                "w4_local_d",
            )
            return sentinel

        # Fallback: single 84.7 MiB P2P half-exchange of D0/D1 -> standard sharded_final_handoff [D0_half, D1_half, T2_half].
        # P0-B FIX: Consume descriptors & views prebuilt inside w4_r110_post_ok (0 post-vote P2POp.__new__),
        # with symmetric consensus & immediate wave rollback on the defensive fallback path if buffers differ.
        if (
            final_p2p_entry is not None
            and final_p2p_entry[0] is rd_out
            and final_p2p_entry[1] is rd_spare
        ):
            _, _, own_d, recv_d, final_ops = final_p2p_entry
            final_p2p_entry = None
        else:
            final_p2p_entry = None
            fin_p2p_ok = 1
            fin_p2p_exc: BaseException | None = None
            own_d = recv_d = final_ops = None
            try:
                r0, r1 = self.rank * cur_hh, (self.rank + 1) * cur_hh
                p0, p1 = self.peer * cur_hh, (self.peer + 1) * cur_hh
                own_d = rd_out[r0:r1]
                send_d = rd_out[p0:p1]
                recv_d = rd_spare[:cur_hh]
                final_ops = [
                    dist.P2POp(dist.isend, send_d, self.peer, group=self.tp_group),
                    dist.P2POp(dist.irecv, recv_d, self.peer, group=self.tp_group),
                ]
            except BaseException as exc:  # noqa: BLE001
                fin_p2p_ok = 0
                fin_p2p_exc = exc
                own_d = recv_d = final_ops = None
            if dp.cpu_group is not None:
                if not bool(_vote([int(fin_p2p_ok)], dp.cpu_group)[0]):
                    _rollback_w4_wave()
                    if fin_p2p_exc is not None:
                        raise fin_p2p_exc
                    raise RuntimeError("W4 Mixed runner peer failed preparing final half-exchange P2P")
            elif fin_p2p_exc is not None:
                _rollback_w4_wave()
                raise fin_p2p_exc
        try:
            reqs = dist.batch_isend_irecv(final_ops)
            for req in reqs:
                req.wait()
        except BaseException:
            _rollback_w4_wave()
            raise
        parts = [own_d, recv_d, rt_out] if self.rank == 0 else [recv_d, own_d, rt_out]
        if sharded_final_id is not None and scratch is not None:
            sentinel = hidden.new_empty((0, 5376))
            scratch["sharded_final_handoff"] = (
                sentinel,
                sharded_final_id,
                parts,
                cur_hr,
                cur_hh,
                self.rank,
                self.tp_group,
            )
            return sentinel
        w4_out_ok = 1
        w4_out_exc: BaseException | None = None
        local_stack = gathered = None
        try:
            local_stack = torch.stack(parts, dim=0).contiguous()
            gathered = local_stack.new_empty((2, 3, cur_hh, 5376))
        except BaseException as exc:  # noqa: BLE001
            w4_out_ok = 0
            w4_out_exc = exc
            local_stack = gathered = None
        if dp.cpu_group is not None:
            if not bool(_vote([int(w4_out_ok)], dp.cpu_group)[0]):
                del local_stack, gathered
                _rollback_w4_wave()
                if w4_out_exc is not None:
                    raise w4_out_exc
                raise RuntimeError("W4 Mixed runner peer failed allocating final AllGather output")
        elif w4_out_exc is not None:
            del local_stack, gathered
            _rollback_w4_wave()
            raise w4_out_exc
        dist.all_gather_into_tensor(gathered, local_stack, group=self.tp_group)
        return gathered.transpose(0, 1).contiguous().reshape(3 * cur_hr, 5376)


def _get_or_create_mixed_b3_runner(dp_runner):
    # P0-C FIX: Synchronize W4 runner cache-hit decision across TP2 ranks before constructing;
    # asymmetric stale cache is cleared and rebuilt symmetrically, and _MixedB3BF16Runner.__init__
    # only returns after symmetric init consensus so neither rank publishes a broken/asymmetric cache.
    mb = getattr(dp_runner, "_mixed_b3_runner", None)
    cpu_group = getattr(dp_runner, "cpu_group", None)
    local_hit = mb is not None
    if cpu_group is not None:
        all_hit = bool(_vote([int(local_hit)], cpu_group)[0])
    else:
        all_hit = local_hit
    if all_hit and mb is not None:
        return mb
    if mb is not None:
        dp_runner._mixed_b3_runner = None
        mb = None
    mb = _MixedB3BF16Runner(dp_runner)
    dp_runner._mixed_b3_runner = mb
    return mb


def _get_or_create_dp_runner(blocks, hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv):
    sig_ok = 1
    sig_exc: BaseException | None = None
    runner = None
    local_hit = False
    key = None
    alloc_hr = 0
    try:
        dev_idx = device.index if device.index is not None else 0
        hr_i = int(hr)
        alloc_hr = 16640 if (16384 <= hr_i <= 16640) else hr_i
        key = (id(blocks[0]), alloc_hr, int(k_adaln), dev_idx)
        sig = _sp3_weight_signature(blocks)
        runner = _DP_RUNNERS.get(key)
        local_hit = runner is not None and runner.weight_sig == sig
    except BaseException as exc:  # noqa: BLE001
        sig_ok = 0
        sig_exc = exc
        runner = None
        local_hit = False
    if cpu_group is not None:
        v_dp = _vote([int(sig_ok), int(local_hit)], cpu_group)
        if not bool(v_dp[0]):
            if sig_exc is not None:
                raise sig_exc
            raise RuntimeError("Hybrid-DP peer failed during runner cache lookup")
        all_hit = bool(v_dp[1])
    else:
        if sig_exc is not None:
            raise sig_exc
        all_hit = local_hit
    if all_hit and runner is not None:
        return runner
    if len(_DP_RUNNERS) >= _MAX_SP3_RUNNERS or (not all_hit and key in _DP_RUNNERS):
        evict_ok = 1
        evict_exc: BaseException | None = None
        try:
            _DP_RUNNERS.clear()
            _prune_unused_shared_pools()
            gc.collect()
            if device.type == "npu":
                import torch

                torch.npu.empty_cache()
        except BaseException as exc:  # noqa: BLE001
            evict_ok = 0
            evict_exc = exc
    else:
        evict_ok = 1
        evict_exc = None
    if cpu_group is not None:
        if not bool(_vote([int(evict_ok)], cpu_group)[0]):
            if evict_exc is not None:
                raise evict_exc
            raise RuntimeError("Hybrid-DP peer failed during cache eviction")
    elif evict_exc is not None:
        raise evict_exc
    runner = _HybridDpBF16Runner(blocks, alloc_hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv)
    _DP_RUNNERS[key] = runner
    return runner


def _get_or_create_sp3_runner(blocks, hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv, *, bsz=3):
    # P0-01/P0-02 FIX: Negotiate unified (dp_handles_b4, max_bsz) FIRST, then look up the agreed cache key
    # and synchronize cache-hit + cache-eviction strictly from consensus vectors before constructing.
    sig_ok = 1
    sig_exc: BaseException | None = None
    sig = None
    dp_handles_b4 = False
    max_bsz = 3
    alloc_hr = 0
    dev_idx = 0
    try:
        dev_idx = device.index if device.index is not None else 0
        bsz_i = int(bsz)
        hr_i = int(hr)
        alloc_hr = 16640 if (16384 <= hr_i <= 16640) else hr_i
        dp_handles_b4 = (
            os.environ.get("H3_DIT_DP", "1") != "0"
            and _dp_capable(aiv)
            and int(config.current().dit_batch) == 4
        )
        cfg_cap = 3 if dp_handles_b4 else int(config.current().dit_batch)
        max_bsz = max(3, min(5, max(cfg_cap, bsz_i)))
        sig = _sp3_weight_signature(blocks)
    except BaseException as exc:  # noqa: BLE001
        sig_ok = 0
        sig_exc = exc
    if cpu_group is not None:
        v_cfg = _vote([int(sig_ok), int(dp_handles_b4), -max_bsz], cpu_group)
        if not bool(v_cfg[0]):
            if sig_exc is not None:
                raise sig_exc
            raise RuntimeError("SuperPipe-MC2 peer failed during runner config negotiation")
        dp_handles_b4 = bool(v_cfg[1])
        max_bsz = max(3, min(5, -int(v_cfg[2])))
    elif sig_exc is not None:
        raise sig_exc

    hit_ok = 1
    hit_exc: BaseException | None = None
    runner = None
    local_hit = False
    key = None
    try:
        key = (id(blocks[0]), max_bsz, alloc_hr, int(k_adaln), dev_idx)
        runner = _SP3_RUNNERS.get(key)
        local_hit = (
            runner is not None
            and runner.weight_sig == sig
            and bool(getattr(runner, "_use_shared_pool", getattr(runner, "_shared_pool", None) is not None))
            == bool(dp_handles_b4)
        )
    except BaseException as exc:  # noqa: BLE001
        hit_ok = 0
        hit_exc = exc
        runner = None
        local_hit = False
    if cpu_group is not None:
        v_hit = _vote([int(hit_ok), int(local_hit)], cpu_group)
        if not bool(v_hit[0]):
            if hit_exc is not None:
                raise hit_exc
            raise RuntimeError("SuperPipe-MC2 peer failed during runner cache lookup")
        all_hit = bool(v_hit[1])
    else:
        if hit_exc is not None:
            raise hit_exc
        all_hit = local_hit
    if all_hit and runner is not None:
        return runner
    if len(_SP3_RUNNERS) >= _MAX_SP3_RUNNERS or (not all_hit and _SP3_RUNNERS):
        evict_ok = 1
        evict_exc: BaseException | None = None
        try:
            _SP3_RUNNERS.clear()
            _prune_unused_shared_pools()
            gc.collect()
            if device.type == "npu":
                import torch

                torch.npu.empty_cache()
        except BaseException as exc:  # noqa: BLE001
            evict_ok = 0
            evict_exc = exc
    else:
        evict_ok = 1
        evict_exc = None
    if cpu_group is not None:
        if not bool(_vote([int(evict_ok)], cpu_group)[0]):
            if evict_exc is not None:
                raise evict_exc
            raise RuntimeError("SuperPipe-MC2 peer failed during cache eviction")
    elif evict_exc is not None:
        raise evict_exc
    runner = _SuperPipeB3BF16Runner(
        blocks, alloc_hr, k_adaln, device, tp_group, cpu_group, rank, fa4, aiv,
        max_bsz=max_bsz, use_shared_pool=dp_handles_b4,
    )
    _SP3_RUNNERS[key] = runner
    return runner


def prewarm_superpipe_graph(transformer, *, hr=16640, bsz=None):
    """Pre-warm 50L Pure-BF16 SuperPipe (and Hybrid-DP B=4 when configured) during startup dummy run."""
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    cfg = config.current()
    if not dist.is_initialized():
        return False
    supported, cpu_group = _cpu_group()
    if not supported or cpu_group is None or dist.get_world_size(cpu_group) != 2:
        return False
    tp_group = get_tp_group().device_group
    if tp_group is None or dist.get_world_size(tp_group) != 2:
        return False
    tp_rank = dist.get_rank(tp_group)
    ok = False
    pre_exc: BaseException | None = None
    blocks = ()
    dev = torch.device("cpu")
    aiv = fa4 = None
    try:
        blocks = tuple(torch.nn.ModuleList.__iter__(transformer.blocks))
        dev = blocks[0].norm1.weight.device if blocks else torch.device("cpu")
        aiv = get_aiv() if dev.type == "npu" else None
        fa4 = get_sage() if aiv is not None else None
        ok = (
            dev.type == "npu"
            and aiv is not None
            and hasattr(aiv, "swiglu_bf16")
            and fa4 is not None
            and _sp3_blocks_compatible(blocks, dev)
        )
    except (RuntimeError, ValueError, OSError, MemoryError) as exc:
        ok = False
        pre_exc = exc
    v_elig = _vote([int(ok), int(pre_exc is None)], cpu_group)
    if not bool(v_elig[1]):
        if config.STRICT:
            if pre_exc is not None:
                raise pre_exc
            raise RuntimeError("SuperPipe pre-warm peer failed during eligibility check")
        _safe_log(f"Pure-BF16 SuperPipe pre-warm skipped during eligibility check: {pre_exc!r}")
        return False
    if not bool(v_elig[0]):
        return False
    target_bsz = int(bsz) if bsz is not None else max(2, min(5, int(cfg.dit_batch)))
    dp_chk_ok = 1
    dp_chk_exc: BaseException | None = None
    k_adaln = 3
    want_dp = False
    try:
        k_adaln = int(getattr(blocks[0].adaln_proj, "modality_num", 3))
        want_dp = (
            target_bsz == 4
            and os.environ.get("H3_DIT_DP", "1") != "0"
            and _dp_capable(aiv)
            and _dp_blocks_compatible(blocks, dev)
        )
    except (RuntimeError, ValueError, OSError, MemoryError) as exc:
        dp_chk_ok = 0
        dp_chk_exc = exc
        want_dp = False
    v_dp = _vote([int(dp_chk_ok), int(want_dp)], cpu_group)
    if not bool(v_dp[0]):
        if config.STRICT:
            if dp_chk_exc is not None:
                raise dp_chk_exc
            raise RuntimeError("SuperPipe pre-warm peer failed during DP eligibility check")
        _safe_log(f"Pure-BF16 SuperPipe B={target_bsz} pre-warm skipped during DP check: {dp_chk_exc!r}")
        return False
    use_dp = bool(v_dp[1])
    try:
        with torch.inference_mode():
            sp_bsz = 3 if use_dp else target_bsz
            _get_or_create_sp3_runner(
                blocks, hr, k_adaln, dev, tp_group, cpu_group, tp_rank, fa4, aiv, bsz=sp_bsz
            )
            if use_dp:
                dp_r = _get_or_create_dp_runner(blocks, hr, k_adaln, dev, tp_group, cpu_group, tp_rank, fa4, aiv)
                want_mb = os.environ.get("H3_MIXED_B3", "1") != "0" and dp_r._shared_pool is not None
                if bool(_vote([int(want_mb)], cpu_group)[0]):
                    _get_or_create_mixed_b3_runner(dp_r)
        return True
    except (RuntimeError, ValueError, OSError, MemoryError) as exc:
        if config.STRICT:
            raise
        _safe_log(f"Pure-BF16 SuperPipe B={target_bsz} pre-warm skipped: {exc!r}")
        return False


def _try_sp3_batch(blocks, hidden, t_emb, indices, rope, kw, tp_group, tp_rank, cpu_group):
    """Attempt B=4 Pure-BF16 Hybrid-DP or B=2..5 Pure-BF16 SuperPipe-MC2 under TP-wide vote."""
    import torch

    cfg = config.current()
    scratch = config.scope.get()
    slices = scratch.get("batch_slices") if scratch is not None else None
    bsz = len(slices) if isinstance(slices, tuple) else 0
    loc_h = scratch.get("dp_local_hidden") if scratch is not None else None
    is_local_hidden = (
        bsz == 4
        and loc_h is not None
        and loc_h[0] is hidden
        and loc_h[1] == tp_rank
        and loc_h[2] == slices[0][1]
        and hidden.shape == (2 * slices[0][1], 5376)
    )
    valid_slices = (
        bsz in (2, 3, 4, 5)
        and slices[0][0] == 0
        and slices[0][1] > 0
        and all(slices[j][0] == j * slices[0][1] and slices[j][1] == (j + 1) * slices[0][1] for j in range(bsz))
        and (hidden.shape == (bsz * slices[0][1], 5376) or is_local_hidden)
    )
    hr = slices[0][1] if valid_slices else 0
    used_vals = tuple(int(slices[j][2]) for j in range(bsz)) if valid_slices else ()
    u_pad = [used_vals[j] if j < len(used_vals) else 0 for j in range(5)]
    modality_num = int(getattr(blocks[0].adaln_proj, "modality_num", 1)) if blocks else 1
    k_adaln = (int(t_emb.shape[0]) * modality_num) if (t_emb is not None and t_emb.ndim == 2) else 0
    eligible = (
        cfg.dit_superpipe >= 1
        and cfg.fa_mode == "fa4_bf16"
        and cfg.aiv_kernels
        and valid_slices
        and hr >= 512
        and hr % 32 == 0
        and all(256 <= u <= hr for u in used_vals)
        and k_adaln >= 1
        and hidden.device.type == "npu"
        and hidden.dtype == torch.bfloat16
        and indices.shape == (bsz * hr,)
        and indices.device == hidden.device
        and indices.dtype in (torch.int32, torch.int64)
        and rope is not None
        and rope.shape == (bsz * hr, 96)
        and rope.dtype == torch.bfloat16
        and rope.device == hidden.device
        and rope.stride(-1) == 1
        and rope.stride(0) % 16 == 0
        and kw.get("reference_kv_state") is None
        and kw.get("vdn_window") is None
        and not torch.is_grad_enabled()
        and _sp3_blocks_compatible(blocks, hidden.device)
    )
    aiv = get_aiv() if eligible else None
    fa4 = get_sage() if aiv is not None else None
    eligible = eligible and aiv is not None and hasattr(aiv, "swiglu_bf16") and fa4 is not None
    allow_fl = scratch.get("allow_sharded_final") if scratch is not None else None
    allow_dp_fl = scratch.get("allow_dp_final") if scratch is not None else None
    want_sharded_final = eligible and allow_fl is not None
    want_dp = (
        eligible
        and bsz == 4
        and os.environ.get("H3_DIT_DP", "1") != "0"
        and _dp_capable(aiv)
        and _dp_blocks_compatible(blocks, hidden.device)
    )
    want_dp_final = want_dp and allow_dp_fl is not None
    want_mixed_b3 = (
        eligible
        and bsz == 3
        and hr >= 12288
        and (hr % 16) == 0
        and want_sharded_final
        and os.environ.get("H3_MIXED_B3", "1") != "0"
        and os.environ.get("H3_DIT_DP", "1") != "0"
        and os.environ.get("H3_DP_DUAL_NZ", "1") != "0"
        and os.environ.get("H3_CATLASS_GEMM", "1") != "0"
        and os.environ.get("H3_FA4_COSCHED", "1") != "0"
        and _dp_capable(aiv)
        and _dp_blocks_compatible(blocks, hidden.device)
    )
    vote_in = [
        int(eligible),
        int(want_sharded_final),
        int(want_dp),
        int(want_dp_final),
        bsz,
        -bsz,
        hr,
        -hr,
        k_adaln,
        -k_adaln,
    ]
    for u_val in u_pad:
        vote_in.extend((u_val, -u_val))
    vote_in.append(int(want_mixed_b3))
    votes = _vote(vote_in, cpu_group)
    if (
        not votes[0]
        or votes[4] != -votes[5]
        or votes[6] != -votes[7]
        or votes[8] != -votes[9]
        or any(votes[10 + 2 * j] != -votes[11 + 2 * j] for j in range(5))
    ):
        return None
    if votes[2]:
        dp_final_id = allow_dp_fl if votes[3] else None
        dp_runner = _get_or_create_dp_runner(
            blocks, hr, k_adaln, hidden.device, tp_group, cpu_group, tp_rank, fa4, aiv
        )
        return dp_runner.run(hidden, t_emb, indices, rope, used_vals, dp_final_id=dp_final_id)
    if votes[20]:
        dp_runner = _get_or_create_dp_runner(
            blocks, hr, k_adaln, hidden.device, tp_group, cpu_group, tp_rank, fa4, aiv
        )
        can_mb = bool(dp_runner._use_dual_nz(hr) and dp_runner._shared_pool is not None)
        if _vote([int(can_mb)], cpu_group)[0]:
            mb_runner = _get_or_create_mixed_b3_runner(dp_runner)
            sharded_final_id = allow_fl if votes[1] else None
            return mb_runner.run(hidden, t_emb, indices, rope, used_vals, sharded_final_id=sharded_final_id)
    if is_local_hidden:
        return None
    sharded_final_id = allow_fl if votes[1] else None
    runner = _get_or_create_sp3_runner(
        blocks, hr, k_adaln, hidden.device, tp_group, cpu_group, tp_rank, fa4, aiv, bsz=bsz
    )
    return runner.run(hidden, t_emb, indices, rope, used_vals, sharded_final_id=sharded_final_id)


def run_stack(blocks, hidden, t_emb, indices, rope, used, group, rank, hcom, op=None, *, sage=None):
    """Run Pure-BF16 B=1 TP2 50L stack with FA4-BF16 (zero quantization, zero FP16)."""
    del op
    cfg = config.current()
    aiv = get_aiv() if (cfg.aiv_kernels and hidden.device.type == "npu" and hidden.shape[1] == 5376) else None
    if sage is None or aiv is None:
        return None
    return _run_stack_bf16(blocks, hidden, t_emb, indices, rope, used, group, rank, hcom, sage, aiv)


def try_stack(blocks, hidden, t_emb, indices, rope, cu, kw, cpu_group):
    """Vote on Pure-BF16 packed inputs, FA4-BF16 availability, and MC2 before any device collective."""
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    del cu
    try:
        import torch_npu
    except ImportError:
        torch_npu = None
    tp_group = get_tp_group().device_group
    tp_rank = dist.get_rank(tp_group) if tp_group is not None else -1
    tp_world = dist.get_world_size(tp_group) if tp_group is not None else 0
    num_req = kw.get("num_requests", 1)
    if torch_npu is not None and tp_world == 2 and num_req in (2, 3, 4, 5):
        return _try_sp3_batch(blocks, hidden, t_emb, indices, rope, kw, tp_group, tp_rank, cpu_group)
    cfg = config.current()
    eligible = (
        torch_npu is not None
        and tp_world == 2
        and cfg.fa_mode == "fa4_bf16"
        and cfg.aiv_kernels
        and hidden.device.type == "npu"
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 2
        and hidden.shape[1] == 5376
        and hidden.shape[0] > 0
        and kw.get("num_requests", 1) == 1
        and kw.get("max_seqlen", 0) >= 256
        and rope is not None
        and rope.ndim == 2
        and rope.shape == (hidden.shape[0], 96)
        and rope.dtype == torch.bfloat16
        and rope.device == hidden.device
        and rope.stride(-1) == 1
        and rope.stride(0) % 16 == 0
        and indices.shape == (hidden.shape[0],)
        and indices.device == hidden.device
        and indices.dtype in (torch.int32, torch.int64)
        and kw.get("reference_kv_state") is None
        and kw.get("vdn_window") is None
        and not torch.is_grad_enabled()
        and all(_fa4_block_compatible(b, hidden.device) for b in blocks)
    )
    aiv_mod = get_aiv() if eligible else None
    fa4_mod = get_sage() if aiv_mod is not None else None
    eligible = eligible and aiv_mod is not None and fa4_mod is not None
    mc2 = cfg.mc2_rs and callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None))
    rows, used = (hidden.shape[0], kw["max_seqlen"]) if eligible else (0, 0)
    ready, use_mc2, min_t, neg_max_t, min_s, neg_max_s = _vote(
        [int(eligible), int(mc2), rows, -rows, used, -used], cpu_group
    )
    if not ready or min_t != -neg_max_t or min_s != -neg_max_s:
        return None
    hcom = None
    if use_mc2:
        hcom = _hcom_name(tp_group, tp_rank)
        if not _vote([int(bool(hcom))], cpu_group)[0]:
            hcom = None
    return run_stack(
        blocks,
        hidden,
        t_emb,
        indices,
        rope,
        kw["max_seqlen"],
        tp_group,
        tp_rank,
        hcom,
        sage=fa4_mod,
    )
