"""Compare 50 packed H3 blocks on A3 TP2 with seeded shards or a local image checkpoint."""

import argparse
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

from bench_common import measure, report, tp2_session


def checkpoint_weights(folder, index, names):
    from safetensors import safe_open

    for shard, keys in groupby(sorted(names, key=index.__getitem__), key=index.__getitem__):
        with safe_open(folder / shard, framework="pt", device="cpu") as handle:
            for name in keys:
                yield name, handle.get_tensor(name)


def build_blocks(device, parallel, cfg, seed, model_dir):
    import torch
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3DiTArchConfig,
        MiniMaxH3DiTBlock,
    )
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    from h3_opt.dit_bf16_nz import prepare_block

    class CachedAdaLN(torch.nn.Module):
        def __init__(self, params):
            super().__init__()
            self.register_buffer("params", params.to(device), persistent=False)

        def forward(self, t_emb):
            return self.params.chunk(6, dim=-1)

    model = torch.nn.Module()
    arch = MiniMaxH3DiTArchConfig(audio_enabled=False)
    if model_dir is not None:
        folder = model_dir / "transformer"
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        arch = MiniMaxH3DiTArchConfig.from_mapping(
            json.loads((folder / "config.json").read_text(encoding="utf-8"))
        )
        if arch.audio_enabled or (
            arch.num_layers,
            arch.hidden_size,
            arch.num_attention_heads,
            arch.attention_head_dim,
            arch.ffn_hidden_size,
        ) != (50, 5376, 56, 128, 14336):
            raise ValueError("Expected the native 50-block MiniMax-H3-Image transformer")
    model.arch = arch
    model.blocks = torch.nn.ModuleList()
    model.parallel_config, model.controlnet = parallel, None
    shared = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn(1, arch.time_embed_dim, generator=shared, device="cpu", dtype=torch.float32).to(device)
    torch.manual_seed(seed + 1 + torch.distributed.get_rank())
    for i in range(50):
        with torch.device(device):
            b = MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{i}", layer_index=i)
        model.blocks.append(b)
        if model_dir is not None:
            names = {f"blocks.{i}.{name}" for name, _ in b.named_parameters()}
            loaded = MiniMaxH3DiTModel.load_weights(model, checkpoint_weights(folder, index, names))
            if loaded != names:
                raise ValueError(f"Incomplete native TP load for block {i}: {names ^ loaded}")
        else:
            tables = (torch.randn(3, 6 * arch.hidden_size, generator=shared, device="cpu") * 0.15).bfloat16()
            b.adaln_proj = CachedAdaLN(tables)
            for p in b.parameters():
                if p.ndim == 1:
                    p.fill_(1)
                else:
                    p.normal_(0, p.shape[-1] ** -0.5)
        for layer in b.modules():
            method = getattr(layer, "quant_method", None)
            if method is not None:
                method.process_weights_after_loading(layer)
        if model_dir is not None:
            # Resolve the real AdaLN projection once, then release its weight before loading the next block.
            b.adaln_proj = CachedAdaLN(torch.cat(b.adaln_proj(t), dim=-1))
        prepare_block(b, cfg, direct=True)
    torch.npu.empty_cache()
    return model.eval(), t


def metrics(a, b):
    import torch

    stats = []
    for x, y in zip(a.split(512), b.split(512), strict=True):
        x, y = x.float(), y.float()
        stats.append(torch.stack(((x - y).abs().amax(), (x * y).sum(), x.square().sum(), y.square().sum())))
    vals = torch.stack(stats).cpu().double()
    dot, aa, bb = vals[:, 1:].sum(0).tolist()
    maximum = vals[:, 0].max().item()
    if not all(math.isfinite(v) for v in (maximum, dot, aa, bb)) or aa <= 0 or bb <= 0:
        raise AssertionError("Non-finite or zero-norm block output")
    return {"max_diff": maximum, "cos": max(-1.0, min(1.0, dot / math.sqrt(aa * bb)))}


def audit(fn, cfg, group):
    """Count actual operator launches in an untimed pass, retaining no tensor arguments."""
    import torch
    import torch_npu

    from h3_opt import dit_attention_and_graph as attention
    from h3_opt import laser_bnsd
    from h3_opt._aiv_loader import get_aiv
    from h3_opt.dit_sync_and_refiner import _vote

    counts = Counter()
    op = attention.raw_laser_op()
    if not _vote([int(op is not None)], group)[0]:
        raise RuntimeError("MindIE-SD raw laser unavailable on a TP rank")
    aiv = get_aiv() if cfg.aiv_kernels else None
    aiv_on = bool(_vote([int(aiv is not None)], group)[0])

    def raw(q, k, v, **kw):
        if (
            kw["input_layout"] == "BNSD"
            and kw["is_high_precision"] == cfg.laser_hp
            and q.dtype == k.dtype == v.dtype == torch.float16
        ):
            counts["laser"] += 1
        return op(q, k, v, **kw)

    def count(fn, key):
        def call(*args, **kw):
            result = fn(*args, **kw)
            counts[key] += 1
            return result

        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(attention, "raw_laser_op", lambda: raw))
        hooks = [
            (laser_bnsd, "_launch_qkv", "qkv"),
            (laser_bnsd, "_launch_qkv_aiv", "aiv_qkv"),
            (laser_bnsd, "_launch_output", "thd"),
            (torch_npu, "npu_mm_reduce_scatter_base", "mc2"),
            (torch.distributed, "reduce_scatter_tensor", "rs"),
        ]
        if aiv_on:
            hooks.extend(
                (
                    (aiv, "mod_5376_quant", "aiv_mod"),
                    (aiv, "swiglu_14336_quant", "aiv_swiglu"),
                    (aiv, "laser_bnsd_to_thd_i8_quant", "aiv_thd"),
                )
            )
        for mod, name, key in hooks:
            if callable(getattr(mod, name, None)):
                stack.enter_context(patch.object(mod, name, count(getattr(mod, name), key)))
        value = fn()
        torch.npu.synchronize()
    want = Counter(
        laser=50,
        qkv=50 * (cfg.triton_qkv_bnsd and not aiv_on),
        aiv_qkv=50 * aiv_on,
        thd=50 * (cfg.triton_laser_out and not (cfg.sp_mod and aiv_on)),
        aiv_thd=50 * (cfg.sp_mod and aiv_on),
        aiv_mod=100 * (cfg.sp_mod and aiv_on),
        aiv_swiglu=50 * (cfg.sp_mod and aiv_on),
        mc2=100 * (cfg.sp_mod and cfg.mc2_rs),
        rs=100 * (cfg.sp_mod and not cfg.mc2_rs),
    )
    want = Counter({k: v for k, v in want.items() if v})
    if not _vote([int(counts == want)], group)[0]:
        raise RuntimeError(
            f"Dispatched routes differ from the requested benchmark: observed {counts}, expected {want}"
        )
    return value, dict(counts)


def benchmark(device, parallel, args):
    import torch
    from vllm.distributed import get_tp_group

    from h3_opt import config
    from h3_opt import dit_sp_mod as sp
    from h3_opt.dit_attention_and_graph import attention_environment
    from h3_opt.runtime import request_scope

    v6 = config.parse({"H3_OPT_LEVEL": 3, "H3_MC2_RS": int(not args.no_mc2)})
    v4 = replace(v6, aiv_kernels=False)
    v3 = replace(
        v4, sp_mod=False, mc2_rs=False, triton_qkv_bnsd=False, triton_laser_out=False, laser_hp=True
    )
    model, t = build_blocks(device, parallel, v6, args.seed, args.model_dir)
    weights = "native_checkpoint" if args.model_dir is not None else "seeded_synthetic"
    rows, used = args.rows, args.rows - args.padding
    torch.manual_seed(args.seed)  # Replicated inputs, independent projection shards.
    hidden = torch.randn(rows, model.arch.hidden_size, dtype=torch.bfloat16, device=device)
    pos = torch.arange(rows, device=device)
    idx = (pos >= used - 64).long() + (pos >= used).long()
    angles = torch.randn(rows, 48, device=device)
    rope = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    cu = torch.tensor([0, used, rows] if used < rows else [0, used], dtype=torch.int32, device=device)
    kw = {"max_seqlen": used, "packed_total": rows, "num_requests": 1}
    blocks = tuple(model.blocks)
    group = get_tp_group().cpu_group

    def baseline():
        out = hidden
        for b in blocks:
            out = b(out, t_emb=t, combined_indices=idx, rope_table=rope, cu_seqlens=cu, **kw)
        return out

    def sharded():
        if sp.model_vote(model, {}) is None:
            raise RuntimeError("TP2 SP model vote rejected this fixture")
        out = sp.try_stack(blocks, hidden, t, idx, rope, cu, kw, group)
        if out is None:
            raise RuntimeError("TP2 packed-input vote rejected this fixture")
        return out

    with attention_environment("laser_direct"), request_scope(v3):
        _, trace = audit(baseline, v3, group)
        ref, base_ms = measure(baseline, args.repeat, warmup=0)
        report(
            case="v3.1",
            weights=weights,
            blocks=50,
            rows=rows,
            used=used,
            ms_50_blocks=base_ms,
            ms_per_block=base_ms / 50,
            audited_calls=trace,
        )
    with attention_environment("laser_direct"), request_scope(v4):
        _, trace = audit(sharded, v4, group)
        out_v4, ms_v4 = measure(sharded, args.repeat, warmup=0)
        real_v4 = metrics(out_v4[:used], ref[:used])
        report(
            case="v4",
            weights=weights,
            blocks=50,
            rows=rows,
            used=used,
            repeats=args.repeat,
            ms_50_blocks=ms_v4,
            ms_per_block=ms_v4 / 50,
            speedup_vs_v3=base_ms / ms_v4,
            audited_calls=trace,
            **metrics(out_v4, ref),
            real_prefix=real_v4,
        )
    with attention_environment("laser_direct"), request_scope(v6):
        _, trace = audit(sharded, v6, group)
        out_v6, ms_v6 = measure(sharded, args.repeat, warmup=0)
        real_v6 = metrics(out_v6[:used], ref[:used])
        report(
            case="v6",
            weights=weights,
            blocks=50,
            rows=rows,
            used=used,
            repeats=args.repeat,
            ms_50_blocks=ms_v6,
            ms_per_block=ms_v6 / 50,
            speedup_vs_v3=base_ms / ms_v6,
            speedup_vs_v4=ms_v4 / ms_v6,
            audited_calls=trace,
            **metrics(out_v6, ref),
            real_prefix=real_v6,
            vs_v4_prefix=metrics(out_v6[:used], out_v4[:used]),
        )
        if args.min_cos is not None and real_v6["cos"] < args.min_cos:
            raise AssertionError(f"Real-prefix cosine {real_v6['cos']} below requested {args.min_cos}")
    if args.check_w1:
        w1 = replace(v3, sp_mod=True, mc2_rs=v4.mc2_rs)
        with attention_environment("laser_direct"), request_scope(w1):
            out, trace = audit(sharded, w1, group)
            same = torch.equal(out.view(torch.int16), ref.view(torch.int16))
            report(case="W1_only", weights=weights, bit_exact=same, audited_calls=trace, **metrics(out, ref))
            if not same:
                raise AssertionError("SP-MOD alone changed a residual bit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16512)
    parser.add_argument("--padding", type=int, default=32)
    parser.add_argument(
        "--repeat", type=int, default=3, help="synchronized samples after one audited warm-up"
    )
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument(
        "--model-dir", type=Path, help="model root containing transformer/model.safetensors.index.json"
    )
    parser.add_argument(
        "--check-w1", action="store_true", help="also check bit parity with only SP-MOD enabled"
    )
    parser.add_argument("--no-mc2", action="store_true", help="measure QMM + reduce_scatter_tensor")
    parser.add_argument("--min-cos", type=float, help="optional minimum real-token cosine")
    args = parser.parse_args()
    used = args.rows - args.padding
    if (
        args.repeat < 1
        or args.rows % 32
        or not 0 <= args.padding <= used
        or used < 2048
        or (args.min_cos is not None and not -1 <= args.min_cos <= 1)
    ):
        parser.error(
            "require aligned half rows, real length >= 2048, valid padding, positive repeats and cosine in [-1,1]"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        parser.error("use torchrun --standalone --nproc_per_node=2")
    os.environ.setdefault("H3_OPT_LEVEL", "3")
    import mindiesd  # noqa: F401 - register the custom OPP path before HCCL initialization
    import torch

    with tp2_session() as (device, parallel), torch.no_grad():
        benchmark(device, parallel, args)


if __name__ == "__main__":
    main()
