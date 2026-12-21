"""Exercise one real H3 TP block and MindIE-SD on two dies, without loading a checkpoint."""

import argparse
import os
from dataclasses import replace
from functools import partial

from bench_common import difference, measure, report, setup


def quant_probes(device, rows, used, local_heads, repeats):
    import torch
    from mindiesd import attention_forward_varlen

    from h3_opt.dit_attention_and_graph import quant_prefix

    shape = (1, rows, local_heads, 128)
    q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(3))
    scale = 128**-0.5
    k, v = k[:, :used], v[:, :used]

    def exact():
        return attention_forward_varlen(q[0], k[0], v[0], [0, rows], [0, used], softmax_scale=scale)[None]

    ref, base = measure(exact, repeats)
    report(case="BF16_varlen", shape=shape, used_k=used, ms=base)
    for method in ("fp8", "mxfp8"):
        try:
            out, ms = measure(partial(quant_prefix, q, k, v, method, scale), repeats, sync_ranks=False)
            report(case=method, ms=ms, speedup=base / ms, **difference(out, ref))
        except (ImportError, NotImplementedError, ValueError, RuntimeError) as err:
            report(case=method, status="unsupported_or_failed", detail=str(err))
            # An asynchronous device fault is fatal. Propagate it before
            # entering a collective in the subsequent graph benchmark.
            torch.npu.synchronize()


def graph_probe(device, rows, used, arch, repeats):
    import torch
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3DiTBlock,
    )
    from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

    from h3_opt import config
    from h3_opt.dit_attention_and_graph import block_with_modulation, graph_supported
    from h3_opt.runtime import request_scope

    with torch.device(device):
        block = MiniMaxH3DiTBlock(arch, None, prefix="blocks.0", layer_index=0).eval()
    for name, param in block.named_parameters():
        if "norm" in name and name.endswith("weight"):
            param.fill_(1)
        else:
            param.normal_(0, 0.01)
    # Run the same upstream linear post-load methods as for resident weights.
    for child in block.modules():
        method = getattr(child, "quant_method", None)
        if method is not None:
            method.process_weights_after_loading(child)
    hidden = torch.randn((rows, arch.hidden_size), device=device, dtype=torch.bfloat16)
    t = torch.randn((1, arch.time_embed_dim), device=device)
    idx = (torch.arange(rows, device=device) >= 128).long()
    phase = torch.randn((rows, 48), device=device)
    rope = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16()
    cu = torch.tensor([0, used, rows], device=device, dtype=torch.int32)
    raw = block.adaln_proj._project(t)
    kw = {"max_seqlen": used, "packed_total": rows, "num_requests": 1}
    with request_scope(replace(config.BOOT, fast_qk_rope=0, triton_mod=0, fa_mode="default")):
        expected = block(hidden, t_emb=t, combined_indices=idx, rope_table=rope, cu_seqlens=cu, **kw)

        def compute(x, r, indices, lengths, adaln):
            return (block_with_modulation(block, x, adaln, indices, r, lengths, kw),)

        inputs = (hidden, rope, idx, cu, raw)
        eager, base = measure(lambda: compute(*inputs)[0], repeats)
        parity = difference(eager, expected)
        report(case="block_eager_resolved_adaln", ms=base, **parity)
        if parity["max_abs_err"]:
            raise AssertionError("Resolved AdaLN block differs from the upstream block")
        if not graph_supported():
            report(case="tp2_graph", status="unsupported")
            return
        runner = NPUExactGraphRunner(max_graphs=1, component_name="TP2 H3 block probe")

        def replay():
            return runner.run("block", inputs, (rows, used), compute)[0]

        runner_out, ms = measure(replay, repeats, warmup=2)
        if runner.stats["hits"] < repeats or runner.stats["captures"] != 1:
            raise RuntimeError(f"Probe did not replay the block: {runner.stats}")
        report(case="tp2_graph", ms=ms, speedup=base / ms, graph=runner.stats, **difference(runner_out, eager))
        # Catch accidentally baked-in inputs, including a stale modulation stack.
        inputs = (hidden.neg(), rope.roll(1, 0), idx.roll(3), cu, raw.neg())
        replayed = replay()
        parity = difference(replayed, compute(*inputs)[0])
        report(case="tp2_graph_changed_inputs", **parity)
        if parity["max_abs_err"]:
            raise AssertionError("Graph replay changed the block result")


def adaln_probe(device, arch, repeats, loader):
    import weakref
    from unittest.mock import patch

    import torch
    from vllm_omni.diffusion.models.minimax_h3.adaln_cache import (
        MiniMaxH3RuntimeAdalnCache,
    )
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3AdalnProj,
    )

    from h3_opt.hbm_saver import _construct_adaln

    token = _construct_adaln.set(True)
    try:
        cache = MiniMaxH3RuntimeAdalnCache()
    finally:
        _construct_adaln.reset(token)
    if not getattr(cache, "_h3_host", False):
        raise RuntimeError("AdaLN probe needs active H3 hooks")
    emb = torch.randn((1, arch.time_embed_dim), device=device)
    for name, expansion, modalities in (("blocks.0", 6, 3), ("final_layer", 2, 1)):
        cache.clear()
        kwargs = {"expand_ratio": expansion, "modality_num": modalities, "prefix": name + ".adaln_proj"}
        with torch.device(device):
            width = arch.hidden_size * expansion * modalities
            resident = MiniMaxH3AdalnProj(arch, width, None, **kwargs)
            host = MiniMaxH3AdalnProj(arch, width, None, adaln_cache=cache, **kwargs).to(device)
        for t in host.parameters():
            if t.device.type != "cpu":
                raise AssertionError("AdaLN construction/move allocated a resident master")
            t.normal_(0, 0.02)
        resident.load_state_dict(host.state_dict())
        loader._process_weights_after_loading(resident, device)
        with patch.object(host.linear, "to", wraps=host.linear.to) as moves:
            loader._process_weights_after_loading(host, device)
            moves.assert_not_called()
        if not getattr(host.linear, "_h3_pending_postload", False):
            raise AssertionError("Host AdaLN native post-processing was not deferred")
        if any(t.device.type != "cpu" for t in host.parameters()):
            raise AssertionError("Upstream post-load processing retained an NPU weight")
        cache._h3_model = weakref.ref(host)
        cache._h3_leaves = {host._cache_name: host}
        reference = resident(emb)

        def project(projection=host):
            cache.prepare(emb)
            return projection(emb)

        with torch.inference_mode():
            transfers = getattr(cache, "_h3_transfers", 0)
            cold, cold_ms = measure(project, 1, warmup=0)
            warm, warm_ms = measure(project, repeats, warmup=0)
            for value in (cold, warm):
                if any(not torch.equal(x, y) for x, y in zip(value, reference, strict=True)):
                    raise AssertionError("Staged AdaLN differs from resident ColumnParallelLinear")
            if cache._h3_transfers - transfers != 1:
                raise AssertionError("Warm AdaLN hit transferred its host shard")
            if torch.distributed.get_rank() == 1:
                cache.clear()
            rebuilt = project()
            if cache._h3_transfers - transfers != 2 or any(
                not torch.equal(x, y) for x, y in zip(rebuilt, reference, strict=True)
            ):
                raise AssertionError("Rank-asymmetric AdaLN miss did not rebuild both shards")
            report(
                case="host_adaln",
                projection=name,
                cold_ms=cold_ms,
                warm_ms=warm_ms,
                bit_exact=True,
                startup_uploads=0,
                warm_transfers=0,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16512)
    parser.add_argument("--padding", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", choices=("all", "quant", "graph", "adaln"), default="all")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        parser.error("use torchrun --standalone --nproc_per_node=2")
    if not 0 <= args.padding < args.rows or args.heads % 2:
        parser.error("require an even head count and 0 <= padding < rows")
    device = setup()
    import torch
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state as ps
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import (
        DiffusersPipelineLoader,
    )
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
        MiniMaxH3DiTArchConfig,
    )
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.platforms import current_omni_platform

    od = OmniDiffusionConfig.from_kwargs(
        model_class_name="MiniMaxH3ImagePipeline",
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2),
        diffusion_attention_backend="FLASH_ATTN",
    )
    vc = create_diffusion_vllm_config(device, od)
    current_omni_platform.init_diffusion_worker_vllm_config(vc)
    arch = MiniMaxH3DiTArchConfig(
        hidden_size=args.hidden,
        num_attention_heads=args.heads,
        adaln_out_features=18 * args.hidden,
        final_adaln_out_features=2 * args.hidden,
        audio_enabled=False,
    )
    with set_forward_context(vllm_config=vc, omni_diffusion_config=od), set_current_diffusion_config(od):
        ps.init_distributed_environment(2, int(os.environ["RANK"]), "env://", device.index, "hccl")
        ps.initialize_model_parallel(tensor_parallel_size=2, data_parallel_size=1, sequence_parallel_size=1)
        try:
            torch.manual_seed(34)
            with torch.no_grad():
                if args.only in ("all", "adaln"):
                    adaln_probe(device, arch, args.repeat, DiffusersPipelineLoader(vc.load_config, od))
                if args.only in ("all", "graph"):
                    graph_probe(device, args.rows, args.rows - args.padding, arch, args.repeat)
                if args.only in ("all", "quant"):
                    quant_probes(device, args.rows, args.rows - args.padding, args.heads // 2, args.repeat)
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
