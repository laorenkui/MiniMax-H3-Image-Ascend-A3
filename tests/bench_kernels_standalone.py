"""Compare exact eb8b991 kernels with each Ascend candidate on the same tensors."""

import argparse
import inspect
import itertools
from dataclasses import replace
from functools import partial

from bench_common import difference, measure, report, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16512)
    parser.add_argument("--hidden", type=int, nargs="+", default=[5120, 5376])
    parser.add_argument("--tile", type=int, nargs="+", default=[1024, 2048, 8192])
    parser.add_argument("--progs", type=int, nargs="+", default=[48, 96])
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    device = setup()
    from importlib import import_module

    import torch
    from vllm_omni.diffusion.layers import indexed_modulation as mod

    from h3_opt import config
    from h3_opt.npu_triton_kernels import (
        _fused,
        _modulate,
        _native,
        compiler_unavailable,
    )
    from h3_opt.runtime import request_scope

    # Some package versions also export a function named fused_qk_norm_rope.
    qkr = import_module("vllm_omni.diffusion.layers.fused_qk_norm_rope")
    torch.manual_seed(17)
    rows = args.rows
    if rows < 1:
        parser.error("--rows must be positive")

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    def result(name, ms, baseline, candidate, reference, **extra):
        error = difference(candidate, reference)
        report(
            op=name,
            ms=ms,
            reference_ms=baseline,
            ms_per_300=ms * 300,
            projected_saving_ms_per_300=(baseline - ms) * 300,
            **extra,
            **error,
        )
        return error

    def benchmark(name, call, base, ref, *, reset=None, **shape):
        try:
            out, ms = measure(call, args.repeat, reset=reset)
        except Exception as exc:
            if not compiler_unavailable(exc):
                raise
            report(op=name, status="compiler_unavailable", detail=str(exc), **shape)
            return
        result(name, ms, base, out, ref, **shape)

    with torch.inference_mode():
        idx = (torch.arange(rows, device=device) >= min(128, rows // 2)).long()
        for hidden in args.hidden:
            x, branch = rand(rows, hidden), rand(rows, hidden)
            gate, shift, scale = rand(6, hidden), rand(6, hidden), rand(6, hidden)
            w = rand(hidden)
            for name, inputs in (
                ("indexed_gate", (x, gate, branch, idx)),
                ("indexed_scale_shift_", (x, shift, scale, idx)),
                ("rms_norm_indexed_scale_shift", (x, w, shift, scale, idx, 1e-5)),
                ("indexed_gate_rms_norm_scale_shift", (x, gate, branch, w, shift, scale, idx, 1e-5)),
            ):
                original = inspect.unwrap(getattr(mod, name))
                seed = x.clone() if name.endswith("_") else None
                reset = partial(x.copy_, seed) if seed is not None else None
                ref, base = measure(partial(original, *inputs), args.repeat, reset=reset)
                if seed is not None:
                    ref = ref.clone()
                for tile, progs in itertools.product(args.tile, args.progs):
                    cfg = replace(config.BOOT, triton_tile=tile, triton_progs=progs)
                    # Call the candidate directly so a compiler fallback cannot be timed as a win.
                    benchmark(
                        name,
                        partial(_modulate, name, inputs, cfg),
                        base,
                        ref,
                        reset=reset,
                        tile=tile,
                        progs=progs,
                        hidden=hidden,
                    )
                if reset:
                    reset()
        phase = torch.randn((rows, 48), device=device)
        rope = torch.cat((phase.cos(), phase.sin()), -1).bfloat16()
        for qh, kh in ((20, 20), (20, 4), (28, 28)):
            # Noncontiguous token strides match split packed QKV projections.
            packed = rand(rows, qh + 2 * kh, 128)
            q, k, _ = packed.split((qh, kh, kh), dim=1)
            inputs = (q, k, rand(128), rand(128), rope, 1e-5)
            before = packed.clone()
            orig = inspect.unwrap(qkr._npu_qk_norm_rope)
            ref, base = measure(partial(orig, *inputs, 96), args.repeat)
            with request_scope(config.BOOT, branch_rope=rope):
                out, ms = measure(partial(_native, *inputs), args.repeat)
                error = result("cached_npu", ms, base, out, ref, q_heads=qh, kv_heads=kh)
                if error["max_abs_err"] or not torch.equal(before, packed):
                    raise AssertionError(
                        "Cached native Q/K differs from eb8b991 or overwrote the packed inputs"
                    )
            for progs in args.progs:
                cfg = replace(config.BOOT, triton_progs=progs)
                benchmark(
                    "triton_fused",
                    partial(_fused, *inputs, cfg),
                    base,
                    ref,
                    q_heads=qh,
                    kv_heads=kh,
                    progs=progs,
                )


if __name__ == "__main__":
    main()
