"""One/two dies: torchrun --standalone --nproc_per_node=2 tests/bench_vae_standalone.py"""

import argparse
import gc
import itertools
import math
from dataclasses import replace
from pathlib import Path

from bench_common import measure, report, setup


def pixel_errors(pixels, ref):
    import torch

    total, squares, maximum = 0.0, 0.0, 0
    for a, b in zip(pixels.split(128, dim=2), ref.split(128, dim=2), strict=True):
        d = a.to(torch.int16) - b.to(torch.int16)
        maximum = max(maximum, d.abs().max().item())
        total += d.abs().sum(dtype=torch.int64).item()
        squares += d.float().square().sum(dtype=torch.float64).item()
    mse = squares / ref.numel()
    return {
        "pixel_psnr_dB": 10 * math.log10(255**2 / mse) if mse else "inf",
        "pixel_mae": total / ref.numel(),
        "pixel_max_abs": maximum,
    }


def ints(text):
    return tuple(int(value) for value in text.split(","))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", type=Path, default=Path("/home/model_weights/MiniMax-H3-Image/vae"))
    parser.add_argument("--batches", type=ints, default=ints("1,16,24,32,48,64"))
    parser.add_argument("--graphs", type=ints, default=(0, 1))
    parser.add_argument("--ops", type=ints, default=(0, 1, 2))
    parser.add_argument("--root-only", type=ints, default=(0, 1))
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--size", type=int, default=4096)
    args = parser.parse_args()
    if args.size < 16 or args.size % 16:
        parser.error("--size must be a multiple of 16")
    device = setup(distributed=True)
    import torch
    from vllm_omni.diffusion.models.minimax_h3.image_vae import (
        MiniMaxH3ImageVAE,
        _split_tiles,
    )
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import (
        minimax_h3_quantize_image,
    )

    from h3_opt import config
    from h3_opt.runtime import request_scope

    group = torch.distributed.group.WORLD if torch.distributed.is_initialized() else None
    world = torch.distributed.get_world_size(group) if group is not None else 1
    if world > 2:
        raise ValueError("VAE probe supports 1 or 2 dies")
    rank = torch.distributed.get_rank(group) if world > 1 else 0
    boot = config.BOOT
    baseline = config.parse({"H3_OPT_LEVEL": 0})
    try:
        config.BOOT = baseline
        with torch.inference_mode(), request_scope(baseline):
            model = MiniMaxH3ImageVAE.from_pretrained(args.vae).to(device)
            # 16 is the spatial ratio. Released weights declare 24 latent channels.
            shape = (1, model.latent_channels, 1, args.size // 16, args.size // 16)
            latent = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(9721)).to(device)
            raw, base_ms = measure(lambda: model.decode_latent(latent, group=group), args.repeat)
            ref = minimax_h3_quantize_image(raw).cpu()
            report(case="eb8b991", shape=shape, ms=base_ms)
            del raw, model
    finally:
        config.BOOT = boot
    gc.collect()
    torch.npu.empty_cache()
    if not boot.opt_level:
        raise ValueError("Launch with H3_OPT_LEVEL=2 for the optimization matrix")
    with torch.inference_mode():
        model = MiniMaxH3ImageVAE.from_pretrained(args.vae).to(device)
        tile_count = len(_split_tiles(args.size, model.tile_size, model.tile_overlap_min)[0]) ** 2
        for batch, graph, ops, root in itertools.product(args.batches, args.graphs, args.ops, args.root_only):
            if world == 1 and root:
                continue
            cfg = replace(
                boot,
                vae_tile_batch=batch,
                vae_npugraph=bool(graph),
                vae_op_opt=ops,
                vae_rank0_only=bool(root),
            )
            # Release previous graph before timing a new configuration.
            model._h3_decode_runner = model._h3_graph_key = None
            torch.npu.empty_cache()
            with request_scope(cfg):
                out, ms = measure(lambda: model.decode_latent(latent, group=group), args.repeat)
                nz = getattr(model, "_h3_decoder_nz", False)
                if cfg.vae_bf16_nz and not nz:
                    raise RuntimeError("VAE BF16 NZ preparation did not run")
                stats = getattr(getattr(model, "_h3_decode_runner", None), "stats", {})
                metrics = {}
                if rank == 0 or not root or tile_count < world or not model.decoder_tiling:
                    img = minimax_h3_quantize_image(out).cpu()
                    metrics = pixel_errors(img, ref)
                elif tuple(out.shape) != (1, 3, 1, 1):
                    raise AssertionError(f"Non-output rank received {tuple(out.shape)}")
                report(
                    batch=batch,
                    pad_tiles=cfg.vae_pad_tiles,
                    bf16_nz=nz,
                    graph_requested=bool(graph),
                    graph_replayed=bool(stats.get("hits", 0)),
                    graph_stats=stats,
                    op_opt=ops,
                    rank0_only=root,
                    ms=ms,
                    speedup=base_ms / ms,
                    **metrics,
                )
                del out
    if group is not None:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
