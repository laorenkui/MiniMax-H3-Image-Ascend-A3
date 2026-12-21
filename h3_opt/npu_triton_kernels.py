"""Ascend dispatch. Triton is imported only after an eligible NPU invocation."""

from . import config

_failed = set()


def compiler_unavailable(exc):
    if isinstance(exc, (ImportError, NotImplementedError)):
        return True
    compile_modules = ("triton.compiler", "triton.backends.ascend.compiler", "triton.runtime.errors")
    if type(exc).__module__.startswith(compile_modules):
        return True
    # Ascend's compiler may propagate a plain RuntimeError or the exit
    # status of bisheng. A device launch error has no compiler frame.
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_globals.get("__name__", "").startswith(compile_modules):
            return True
        tb = tb.tb_next
    return False


def _try(key, run, fallback):
    if key in _failed:
        return fallback()
    try:
        return run()
    except Exception as exc:
        # A completed device launch, HCCL error or OOM cannot safely be retried
        # in place. Limit fallback to pre-launch compiler/capability errors.
        if config.STRICT or not compiler_unavailable(exc):
            raise
        config.log(f"{key} unavailable, using eb8b991: {exc!r}")
        _failed.add(key)
        return fallback()


def _modulate(name, args, cfg):
    import torch

    from ._triton import affine, stats

    x, indices = args[0], args[-2] if "rms_norm" in name else args[-1]
    rows, hidden = x.shape
    programs = min(rows, cfg.triton_progs)
    tile = cfg.triton_tile

    def launch(mode, x, y, a, b, other, weight, inv):
        affine[(programs,)](
            x,
            y,
            other,
            a,
            b,
            weight,
            inv,
            indices,
            rows,
            hidden,
            x.stride(0),
            y.stride(0),
            other.stride(0),
            a.stride(0),
            b.stride(0),
            indices.stride(0),
            programs,
            tile,
            mode,
        )

    if name == "indexed_gate":
        _, gate, other, _ = args
        out = torch.empty_like(x)
        launch(0, x, out, gate, gate, other, gate, gate)
        return out
    if name == "indexed_scale_shift_":
        _, shift, scale, _ = args
        launch(1, x, x, shift, scale, x, shift, shift)
        return x
    if name == "indexed_gate_rms_norm_scale_shift":
        _, gate, branch, weight, shift, scale, _, eps = args
        residual = torch.empty_like(x)
        # Store in BF16 before computing FP32 statistics. This is the
        # residual value consumed by both subsequent paths in the source.
        launch(0, x, residual, gate, gate, branch, gate, gate)
        x = residual
    else:
        _, weight, shift, scale, _, eps = args
    inv = torch.empty(rows, device=x.device, dtype=torch.float32)
    stats[(programs,)](x, inv, rows, hidden, x.stride(0), eps, programs, tile)
    out = torch.empty_like(x)
    launch(2, x, out, shift, scale, x, weight, inv)
    if name == "indexed_gate_rms_norm_scale_shift":
        return x, out
    return out


def modulation(m, p):
    import inspect

    import torch

    def dispatch(orig):
        name = orig.__name__
        signature = inspect.signature(orig)

        def run(*args, **kwargs):
            cfg = config.current()
            if kwargs:
                bound = signature.bind(*args, **kwargs)
                args = bound.args
            x = args[0]
            is_norm = "rms_norm" in name
            if (
                cfg.triton_mod < (2 if is_norm else 1)
                or x.device.type != "npu"
                or x.ndim != 2
                or not x.shape[0]
                or x.shape[1] not in (5120, 5376)
                or not x.is_contiguous()
            ):
                return orig(*args)
            tensors = args[:-2] if is_norm else args[:-1]
            idx = args[-2] if is_norm else args[-1]
            if (
                idx.ndim != 1
                or idx.numel() != x.shape[0]
                or idx.device != x.device
                or idx.dtype not in (torch.int32, torch.int64)
                or any(
                    t.ndim not in (1, 2)
                    or t.device != x.device
                    or t.dtype != torch.bfloat16
                    or t.stride(-1) != 1
                    or t.shape[-1] != x.shape[1]
                    for t in tensors
                )
            ):
                return orig(*args)
            if name == "indexed_gate":
                tables, rows_like, norm_weight = (args[1],), (args[2],), None
            elif name == "indexed_gate_rms_norm_scale_shift":
                tables, rows_like, norm_weight = (args[1], args[4], args[5]), (args[2],), args[3]
            elif is_norm:
                tables, rows_like, norm_weight = args[2:4], (), args[1]
            else:
                tables, rows_like, norm_weight = args[1:3], (), None
            if (
                any(t.ndim != 2 or t.shape != tables[0].shape for t in tables)
                or any(t.shape != x.shape for t in rows_like)
                or (norm_weight is not None and norm_weight.ndim != 1)
            ):
                return orig(*args)
            key = (name, x.shape[1], cfg.triton_tile, cfg.triton_progs)
            return _try(key, lambda: _modulate(name, args, cfg), lambda: orig(*args))

        return run

    for name in (
        "indexed_gate",
        "indexed_scale_shift_",
        "rms_norm_indexed_scale_shift",
        "indexed_gate_rms_norm_scale_shift",
    ):
        p.wrap(m, name, dispatch)


def _native(q, k, qw, kw, table, eps):
    import torch_npu

    scratch = config.scope.get()
    # Strong owner plus version prevents allocator pointer reuse. An inference
    # tensor has no mutation counter: only cache the immutable branch table.
    version = None if table.is_inference() else table._version
    cacheable = scratch is not None and (version is not None or scratch.get("branch_rope") is table)
    key = (table.data_ptr(), version, table.shape, table.stride(), table.device, table.dtype)
    entry = scratch.get("bsnd_rope") if cacheable else None
    if entry is None or entry[0] != key or entry[1] is not table:
        c, s = (half[None, :, None, :].repeat(1, 1, 1, 2) for half in table.chunk(2, dim=-1))
        if cacheable:
            scratch["bsnd_rope"] = (key, table, c, s)
    else:
        c, s = entry[2:]

    def apply(x, weight):
        out = torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
        prefix = out[..., :96]
        # npu_rotary_mul is out-of-place. Write its independent result into
        # the owned norm output only after it has consumed the original slice.
        rotated = torch_npu.npu_rotary_mul(prefix.unsqueeze(0), c, s).squeeze(0)
        prefix.copy_(rotated)
        return out

    return apply(q, qw), apply(k, kw)


def _fused(q, k, qw, kw, table, eps, cfg):
    import torch

    from ._triton import qk as kernel

    oq, ok = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (q, k))
    programs = min(cfg.triton_progs, q.shape[0])
    kernel[(programs,)](
        q,
        k,
        oq,
        ok,
        qw,
        kw,
        table,
        q.shape[0],
        q.shape[1],
        k.shape[1],
        *q.stride()[:2],
        *k.stride()[:2],
        table.stride(0),
        eps,
        programs,
        4,
    )
    return oq, ok


def rope(m, p):
    import torch

    def wrap(orig):
        def run(q, k, q_weight, k_weight, rope_table, eps, rotary_dim):
            cfg = config.current()
            args = (q, k, q_weight, k_weight, rope_table, eps)
            if (
                not cfg.fast_qk_rope
                or rotary_dim != 96
                or q.ndim != 3
                or k.ndim != 3
                or q.shape[0] != k.shape[0]
                or q.shape[-1] != 128
                or k.shape[-1] != 128
                or q_weight.shape != (128,)
                or k_weight.shape != (128,)
                or rope_table.shape != (q.shape[0], 96)
                or q.device.type != "npu"
                or not q.shape[0]
                or torch.is_grad_enabled()
                or any(t.device != q.device or t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in args[:5])
            ):
                return orig(*args, rotary_dim)
            if cfg.fast_qk_rope == 1:
                return _native(*args)
            return _try(
                ("qk", q.shape[1], k.shape[1], cfg.triton_progs),
                lambda: _fused(*args, cfg),
                lambda: orig(*args, rotary_dim),
            )

        return run

    p.wrap(m, "_npu_qk_norm_rope", wrap)
