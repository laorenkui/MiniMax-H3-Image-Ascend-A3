"""Run the tile-layout checks and production block-loop tests with two CPU/Gloo ranks."""

import ast
import math
import os
import sys
import tempfile
import weakref
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def check_deferred_loader(source, cache_type):
    """Run the real loader loop on CPU modules; fail on any host-shard upload."""
    import __future__

    from unittest.mock import patch

    import torch

    from h3_opt import config, hbm_saver
    from h3_opt.runtime import Patches

    class Method:
        def process_weights_after_loading(self, layer):
            layer.visited = True

    class Loader:
        def _has_online_quant(self, model):
            return False

    path = source / "vllm_omni/diffusion/model_loader/diffusers_loader.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if getattr(n, "name", None) == "DiffusersPipelineLoader")
    method = next(n for n in cls.body if getattr(n, "name", None) == "_process_weights_after_loading")
    ns = {"QuantizeMethodBase": Method}
    code = compile(ast.Module([method], []), str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, ns)  # noqa: S102
    Loader._process_weights_after_loading = ns[method.name]
    edits = Patches()
    hbm_saver.loader(
        SimpleNamespace(DiffusersPipelineLoader=Loader, QuantizeMethodBase=Method),
        edits,
    )
    edits.commit()
    host, resident = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    host.quant_method, resident.quant_method = Method(), Method()
    host._h3_host_adaln = True
    model = torch.nn.ModuleList([host, resident])
    target = SimpleNamespace(type="npu")
    with (
        patch.object(config, "BOOT", config.parse({"H3_ADALN_OFFLOAD": "1"})),
        patch.object(host, "to", side_effect=AssertionError("cold host upload")),
        patch.object(resident, "to", return_value=resident) as moves,
    ):
        Loader()._process_weights_after_loading(model, target)
        assert [call.args[0] for call in moves.call_args_list] == [
            target,
            resident.weight.device,
        ]
    assert resident.visited and host._h3_pending_postload and not hasattr(host, "visited")
    assert not hasattr(host, "_already_called_process_weights_after_loading")
    with torch.no_grad():
        cache = cache_type()
        emb = torch.ones(1, 4)
        cache.prepare(emb)
        key = cache._key, "p", cache._numerical_settings("cpu")
        value = host(emb)
        old = cache._signature(host)
        cache._entries[key] = (old, value, value.numel() * value.element_size())
        # Simulate a native unquantized backend replacing a Parameter.
        host.weight = torch.nn.Parameter(host.weight.detach().clone())
        hbm_saver._refresh_processed_entry(cache, "p", host, emb)
        assert cache._entries[key][0] == cache._signature(host) != old
        assert cache._entries[key][1] is value


def check_request_refiner(rank, dist):
    from unittest.mock import patch

    import torch

    from h3_opt import config, dit_sync_and_refiner
    from h3_opt.runtime import Patches, request_scope

    class Refiner(torch.nn.Module):
        calls = 0

        def forward(self, x, **kwargs):
            self.calls += 1
            result = x * 2
            dist.all_reduce(result)
            return result

    class DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.condition_proj = torch.nn.Linear(4, 4, bias=False)
            self.token_refiner = Refiner()

        def _embed(self, **kw):
            hidden = self.condition_proj(kw["text_embeddings_selected"])
            return self.token_refiner(
                hidden,
                cu_seqlens=kw["refiner_cu_seqlens"],
                max_seqlen=kw["refiner_max_seqlen"],
                num_requests=1,
            )

    model = DiT()
    edits = Patches()
    dit_sync_and_refiner.transformer(
        SimpleNamespace(torch=torch, MiniMaxH3DiTModel=DiT, MiniMaxH3TokenRefiner=Refiner),
        edits,
    )
    edits.commit()
    kw = {
        "device": SimpleNamespace(type="npu"),
        "text_embeddings_selected": torch.ones(3, 4),
        "refiner_cu_seqlens": torch.tensor([0, 3, 3], dtype=torch.int32),
        "refiner_max_seqlen": 3,
    }
    cfg = config.parse({})
    with (
        torch.no_grad(),
        patch.object(dit_sync_and_refiner, "_cpu_group", return_value=(True, dist.group.WORLD)),
    ):
        with request_scope(cfg):
            first = model._embed(**kw)
            for _ in range(5):
                assert torch.equal(first, model._embed(**kw))
            assert model.token_refiner.calls == 1 and config.scope.get()["refiner_hits"] == 5
            if rank:
                kw["text_embeddings_selected"].add_(1)
            changed = model._embed(**kw)
            assert model.token_refiner.calls == 2 and not torch.equal(first, changed)
        with request_scope(cfg):
            assert torch.equal(model._embed(**kw), changed) and model.token_refiner.calls == 3


def check_bf16_nz_row(rank, dist):
    """Exercise the production Pure-BF16 FRACTAL_NZ row forward with two different local shards."""
    from unittest.mock import patch

    import torch

    from h3_opt.dit_bf16_nz import bf16_nz_forward

    def reduce_result(tensor):
        dist.all_reduce(tensor)
        return tensor

    linear = SimpleNamespace(
        _h3_row_parallel=True,
        tp_size=2,
        reduce_results=True,
        _h3_out_features=3,
        _h3_in_features=4,
        _h3_w_bf16_nz=torch.full((4, 3), float(rank + 1), dtype=torch.bfloat16),
    )
    with patch.dict(
        sys.modules,
        {
            "vllm.distributed": SimpleNamespace(tensor_model_parallel_all_reduce=reduce_result),
        },
    ):
        out, bias = bf16_nz_forward(linear, torch.ones((2, 5, 4), dtype=torch.bfloat16))
        assert bias is None and out.shape == (2, 5, 3) and torch.all(out == 12)


def check_batched_text_and_dp_vae(rank, dist):
    """Verify B=2 batched causal text encoding parity and 2-Die DP VAE P2P transfer on 2 Gloo ranks."""
    import torch

    from h3_opt import config, dit_batcher
    from h3_opt.runtime import request_scope

    # 1. Batched causal text encoding parity against sequential B=1
    class _CausalTextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(64, 16)
            self.proj = torch.nn.Linear(16, 16, bias=False)
            self.calls = 0

        def forward(self, inputs_embeds, positions, *, visual_pos_masks=None, deepstack_visual_embeds=None):
            self.calls += 1
            _, seq, _ = inputs_embeds.shape
            pos_bias = positions[0].unsqueeze(-1).to(inputs_embeds.dtype) * 0.01
            x = self.proj(inputs_embeds + pos_bias)
            # Strictly causal prefix average so right-padding never affects earlier tokens.
            mask = torch.tril(torch.ones((seq, seq), dtype=x.dtype, device=x.device))
            out = torch.matmul(mask, x)
            dist.all_reduce(out)
            return out

    torch.manual_seed(123)
    tm = _CausalTextModel()
    enc = SimpleNamespace(
        text_model=tm,
        device_target=torch.device("cpu"),
        image_token_id=62,
        video_token_id=63,
        is_loaded=True,
        load_to_device=lambda: None,
    )

    def _present(_tok, *, prompt, image_token_counts):
        vals = [1 + (ord(ch) % 50) for ch in prompt]
        tlen = len(vals)
        pad = (-tlen) % 8
        return (
            torch.tensor(vals + [0] * pad, dtype=torch.long),
            torch.ones(tlen, dtype=torch.long),
            tlen,
        )

    def _bcast(tensor, *, dtype, device):
        out = tensor.to(device=device, dtype=dtype).contiguous()
        dist.broadcast(out, src=0)
        return out

    m_mock = SimpleNamespace(
        minimax_h3_image_presentation=_present,
        _broadcast_tensor=_bcast,
        _LATENT_CHANNELS=24,
        _PATCH=(1, 2, 2),
        minimax_h3_quantize_image=lambda px: px,
        minimax_h3_resize_image_output=lambda px, w, h: px,
    )
    pipe_mock = SimpleNamespace(
        tokenizer=None,
        text_encoder=enc,
        _dit_rank=rank,
        text_encoder_tp_size=2,
        device=torch.device("cpu"),
        _uses_manual_component_offload=lambda _e: False,
        _encode_text=lambda p, _r: (_ for _ in ()).throw(AssertionError("Should not fall back")),
    )
    prompts = ["short", "a much longer prompt than five chars!"]
    res_b2 = dit_batcher._encode_texts_batched(m_mock, pipe_mock, prompts)
    assert tm.calls == 1 and len(res_b2) == 2
    # Compare each prompt against B=1 single-prompt causal forward
    for idx_p, prompt in enumerate(prompts):
        ids_1, tags_1, tlen_1 = _present(None, prompt=prompt, image_token_counts=[])
        pos_1 = torch.arange(ids_1.shape[0], dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            ref_h = tm(tm.embed_tokens(ids_1[None]), pos_1)[0, :tlen_1].to(torch.bfloat16)
        got_h, got_tags = res_b2[idx_p]
        assert torch.equal(got_tags, tags_1) and got_h.shape == ref_h.shape
        assert torch.allclose(got_h.float(), ref_h.float(), atol=1e-2, rtol=1e-2)

    # 2. 2-Die Data-Parallel VAE pair decode + uint8 int8-view P2P transfer
    decode_calls = []

    class _MockVae:
        pixel_std = torch.ones(3)
        pixel_mean = torch.zeros(3)

        def decode_latent(self, latent, *, group=None, use_cuda_graph=False):
            assert group is None and not use_cuda_graph
            val = int(latent.flatten()[0].item()) & 0xFF
            decode_calls.append(val)
            return torch.full((1, 3, 8, 8), val, dtype=torch.uint8)

    pipe_dp = SimpleNamespace(
        _vae_group=dist.group.WORLD,
        vae=_MockVae(),
        device=torch.device("cpu"),
    )
    vr0 = torch.full((4, 96), 42.0)
    vr1 = torch.full((4, 96), 199.0)
    with request_scope(config.parse({"H3_OPT_LEVEL": 3})):
        h0, h1 = dit_batcher._decode_pair_dp(
            m_mock,
            pipe_dp,
            vr0,
            vr1,
            4,
            4,
            8,
            8,
            8,
            8,
            lambda x, **kw: x,
            clone_cpu=False,
        )
    assert decode_calls == ([42] if rank == 0 else [199])
    if rank == 0:
        assert h0.shape == (1, 8, 8, 3) and h0.dtype == torch.uint8 and int(h0[0, 0, 0, 0]) == 42
        assert h1.shape == (1, 8, 8, 3) and h1.dtype == torch.uint8 and int(h1[0, 0, 0, 0]) == 199
    else:
        assert h0.shape == (1, 1, 1, 3) and h1.shape == (1, 1, 1, 3)


def worker(rank, rendezvous, source):
    import importlib.util
    from unittest.mock import patch

    import torch
    import torch.distributed as dist

    from h3_opt import dit_sync_and_refiner as sync
    from h3_opt.vae_turbo import _root_gather, _tile_chunks, _TilesSent

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=25),
    )
    try:
        from cpu_sp_mod import check_stack

        with torch.no_grad():
            check_stack(rank)
        check_bf16_nz_row(rank, dist)
        check_batched_text_and_dp_vae(rank, dist)
        spec = importlib.util.spec_from_file_location(
            "reference_cache",
            source / "vllm_omni/diffusion/cache/exact_projection_cache.py",
        )
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        cache = ref.ExactProjectionCache()
        check_deferred_loader(source, ref.ExactProjectionCache)
        check_request_refiner(rank, dist)
        # Make the registered objects and signature checks identical to the
        # native projection interface while keeping the entire fixture on CPU.
        model = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(51))
        embedding = torch.ones((1, 4))
        with torch.no_grad():
            cache.prepare(embedding)
            cache._h3_model = weakref.ref(model)
            cache._h3_leaves = {str(i): SimpleNamespace(linear=leaf) for i, leaf in enumerate(model)}
            cache._fast_sig_cache = {}
            settings = cache._numerical_settings("cpu")
            for name, proj in cache._h3_leaves.items():
                cache._entries[cache._key, name, settings] = (
                    cache._signature(proj.linear),
                    proj.linear(embedding),
                    16,
                )
            with patch.object(sync, "_cpu_group", return_value=(True, dist.group.WORLD)):
                sync._plan(cache, embedding)
                assert len(cache._h3_plan) == 51 and all(p[2] for p in cache._h3_plan.values())
                if rank == 1:
                    del cache._entries[cache._key, "17", settings]
                else:
                    model[9].weight.add_(1.0)
                sync._plan(cache, embedding)
                assert {name for name, plan in cache._h3_plan.items() if not plan[2]} == {"9", "17"}
                if rank == 0:
                    model[7].register_forward_hook(lambda mod, args, out: out)
                cache._h3_plan = {}
                sync._plan(cache, embedding)
                assert not cache._h3_plan

        from h3_opt import config
        from h3_opt.runtime import _worker_config

        # The workers see different local settings while an HTTP request is
        # in flight. Only rank zero reads the signed request snapshot.
        expected = config.parse({"H3_OPT_LEVEL": 2, "H3_VAE_TILE_BATCH": 24})
        different = config.parse({"H3_OPT_LEVEL": 1})
        group = SimpleNamespace(cpu_group=dist.group.WORLD)
        with (
            patch.dict(os.environ, {"_H3_CTRL_SESSION": "cpu-gloo-test"}),
            patch.object(config, "CTRL", "enabled"),
            patch.object(config, "reload_from_ctrl_file", return_value=different) as reread,
            patch.dict(
                sys.modules,
                {"vllm.distributed": SimpleNamespace(get_tp_group=lambda: group)},
            ),
        ):
            profile = config.snapshot_packet(expected if rank == 0 else different)
            req = SimpleNamespace(sampling_params=SimpleNamespace(extra_args={config.PACKET: profile}))
            assert _worker_config(req) == expected
            reread.assert_not_called()

        vae = source / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"
        tree = ast.parse(vae.read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if getattr(n, "name", None) in ("_group_world", "_split_tiles")]
        import __future__

        ns = {
            "torch": torch,
            "dist": dist,
            "math": math,
            "MINIMAX_H3_IMAGE_VAE_RATIO": 16,
        }
        code = compile(ast.Module(nodes, []), str(vae), "exec", flags=__future__.annotations.compiler_flag)
        exec(code, ns)  # noqa: S102
        m = SimpleNamespace(**ns)
        side = len(m._split_tiles(4096, 256, 64)[0])
        assert side == 21
        tiles = [torch.tensor([i, i + 1]).view(1, 2, 1, 1, 1) for i in range(side**2)]
        calls = []

        def decode(z):
            calls.append(z.shape[0])
            return z * 2

        mapper = SimpleNamespace(map=lambda xs: _tile_chunks(xs, 32, True, decode))
        assert _root_gather(m, tiles, mapper, None) is None
        if rank:
            try:
                _root_gather(m, tiles, mapper, dist.group.WORLD)
            except _TilesSent:
                pass
            else:
                raise AssertionError("Non-output rank assembled the image")
        else:
            result = _root_gather(m, tiles, mapper, dist.group.WORLD)
            assert torch.equal(torch.stack(result), torch.stack(tiles) * 2)
        assert calls == [32] * 7
        calls.clear()
        local_tiles = tiles[rank :: dist.get_world_size()]
        decoded = _tile_chunks(local_tiles, 64, False, decode)
        assert calls == [64, 64, 64, 29 - rank]
        assert torch.equal(torch.stack(decoded), torch.stack(local_tiles) * 2)
        from unittest.mock import Mock

        from h3_opt.runtime import Patches, request_scope
        from h3_opt.vae_turbo import pipeline_outputs

        quantize, resize = Mock(), Mock()
        pipe = SimpleNamespace(
            torch=torch,
            minimax_h3_quantize_image=quantize,
            minimax_h3_resize_image_output=resize,
        )
        edits = Patches()
        pipeline_outputs(pipe, edits)
        # This fixture represents a module and needs its name for hook logging.
        pipe.__name__ = "cpu_image_pipeline"
        edits.commit()
        dummy = torch.zeros((1, 3, 1, 1))
        with request_scope(config.parse({}), non_output_pixels=dummy):
            tiny = pipe.minimax_h3_quantize_image(dummy)
            assert pipe.minimax_h3_resize_image_output(tiny, 4096, 4096) is tiny
            assert tiny.is_cpu and tiny.dtype == torch.uint8 and tiny.numel() == 3
            quantize.assert_not_called()
            resize.assert_not_called()
            other = dummy.clone()
            pipe.minimax_h3_quantize_image(other)
            quantize.assert_called_once_with(other)
    finally:
        dist.destroy_process_group()


def run(source):
    import torch
    import torch.multiprocessing as mp
    from cpu_triton_layout import check_layouts

    torch.set_num_threads(1)
    with torch.no_grad():
        check_layouts()

    with tempfile.TemporaryDirectory() as directory:
        path = (Path(directory) / "gloo-rendezvous").resolve()
        # FileStore expects an extra slash before a Windows drive letter.
        uri = path.as_uri()
        if os.name == "nt":
            uri = uri.replace("file:///", "file://////", 1) if not path.drive.endswith(":") else uri
        mp.spawn(worker, (uri, source.resolve()), nprocs=2, join=True)
    print("PASS Pure-BF16 NZ row forward with distinct local shards and real TP2 CPU/Gloo all-reduce")
    print("PASS real TP2 CPU/Gloo vote (51 hits, asymmetric eviction and mutation, hook fallback)")
    print("PASS eb8b991 loader deferral, first-entry signature refresh and in-flight TP2 control snapshot")
    print("PASS request-local refiner, five of six hits, one-rank mutation and fresh next request")
    print(
        "PASS real two-rank round-robin gather, 441 valid tiles, 7 padded chunks per rank, single-rank bypass"
    )
    print(
        "PASS TP2 50-block Pure-BF16 SP-MOD votes, MC2 capability votes, and asymmetric hook/LoRA/unpacked fallbacks"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1] / "resources/vllm-omni-eb8b991")
