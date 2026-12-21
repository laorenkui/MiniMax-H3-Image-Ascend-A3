"""Two-rank TP2 Pure-BF16 voting and MC2 contract verification on CPU/Gloo."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from h3_opt import config
from h3_opt import dit_sp_mod as sp
from h3_opt.runtime import request_scope


class Packed(torch.nn.Module):
    def __init__(self, k, n, row, gen):
        super().__init__()
        self._h3_row_parallel = self.reduce_results = row
        self.tp_size = 2
        self._h3_out_features = n
        self._h3_in_features = k
        w = (torch.randn(k, n, generator=gen) / (k**0.5 * 0.5)).bfloat16()
        self.register_buffer("_h3_w_bf16_nz", w.contiguous(), persistent=False)


def make_blocks(rank):
    blocks = torch.nn.ModuleList()
    for i in range(50):
        shared = torch.Generator().manual_seed(1201 + i)
        shard = torch.Generator().manual_seed(115 + i + 7391 * rank)

        def rms(width, generator=shared):
            return SimpleNamespace(
                weight=(0.5 + torch.rand(width, generator=generator)).bfloat16(), variance_epsilon=1e-5
            )

        b = torch.nn.Module()
        b.attn, b.mlp = a, m = (torch.nn.Module(), torch.nn.Module())
        a.num_heads = a.num_kv_heads = 28
        a.head_dim, a.rot_dim, a.softmax_scale = 128, 96, 128**-0.5
        a.to_gate_compress, a.vdn = None, None
        a.q_norm, a.k_norm, b.norm1, b.norm2 = rms(128), rms(128), rms(16), rms(16)
        a.qkv_proj, a.out_proj = Packed(16, 384, False, shard), Packed(128, 16, True, shard)
        m.fc1, m.fc2 = Packed(16, 40, False, shard), Packed(20, 16, True, shard)
        blocks.append(b)
    return blocks


def check_stack(rank):
    group = dist.group.WORLD
    cfg = config.parse({"H3_OPT_LEVEL": 3})
    blocks = make_blocks(rank)
    device = SimpleNamespace(type="npu")
    for b in blocks:
        b.attn.q_norm.weight = SimpleNamespace(shape=(128,), is_contiguous=lambda: True, device=device, dtype=torch.bfloat16)
        b.attn.k_norm.weight = SimpleNamespace(shape=(128,), is_contiguous=lambda: True, device=device, dtype=torch.bfloat16)

    model = torch.nn.Module()
    model.blocks = blocks
    model.arch = SimpleNamespace(audio_enabled=False)
    model.controlnet = None
    model.parallel_config = SimpleNamespace(
        tensor_parallel_size=2, data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False
    )
    with patch.object(sp, "_cpu_group", return_value=(True, group)), request_scope(cfg):
        assert sp.model_vote(model, {}) is group
        hook = blocks[7].register_forward_hook(lambda m, args, value: value) if rank else None
        assert sp.model_vote(model, {}) is None
        if hook:
            hook.remove()
        if rank:
            blocks[3].lora_a_stacked = ()
        assert sp.model_vote(model, {}) is None
        if rank:
            del blocks[3].lora_a_stacked
        assert sp.model_vote(model, {"control_rows": 1} if rank else {}) is None
        with request_scope(replace(cfg, sp_mod=not rank)):
            assert sp.model_vote(model, {}) is None
        with request_scope(replace(cfg, dit_w8a8_skip_layers=(15,) if rank else ())):
            assert sp.model_vote(model, {}) is None

    # Verify BF16 MC2 ReduceScatter fallback and direct dispatch
    x_bf = torch.ones((32, 8), dtype=torch.bfloat16)
    w_bf = torch.full((8, 4), float(rank + 1), dtype=torch.bfloat16)
    called_mc2 = []

    def fake_mc2(x, w, hcom, world, *, reduce_op, comm_mode, comm_turn):
        assert (hcom, world, reduce_op, comm_mode, comm_turn) == ("mock_hcom", 2, "sum", "aiv", 1)
        called_mc2.append(True)
        y = torch.matmul(x, w)
        dist.all_reduce(y, group=group)
        return y.chunk(2)[rank].clone()

    ops = SimpleNamespace(npu_mm_reduce_scatter_base=fake_mc2)
    with request_scope(cfg):
        # Default strict FP32 reduction mode (H3_STRICT_FP32_REDUCE=1): skips BF16 MC2 and reduces in FP32.
        seen_rs_dtypes = []
        orig_rs = dist.reduce_scatter_tensor

        def _spy_rs(dst, src, *args, **kwargs):
            seen_rs_dtypes.append((dst.dtype, src.dtype))
            return orig_rs(dst, src, *args, **kwargs)

        with patch.object(dist, "reduce_scatter_tensor", side_effect=_spy_rs):
            y_strict = sp._mc2_reduce_scatter_bf16(x_bf, w_bf, ops, group, "mock_hcom")
        assert len(called_mc2) == 0 and seen_rs_dtypes == [(torch.float32, torch.float32)]
        # [V48_P0_7_STRICT_FP32_MC2_TEST] Even with H3_STRICT_FP32_REDUCE=0, BF16 MC2 stays permanently disabled!
        with patch.dict(os.environ, {"H3_STRICT_FP32_REDUCE": "0"}):
            with patch.object(dist, "reduce_scatter_tensor", side_effect=_spy_rs):
                y_mc2 = sp._mc2_reduce_scatter_bf16(x_bf, w_bf, ops, group, "mock_hcom")
        y_rs = sp._mc2_reduce_scatter_bf16(x_bf, w_bf, ops, group, None)
        assert (
            len(called_mc2) == 0
            and seen_rs_dtypes == [(torch.float32, torch.float32), (torch.float32, torch.float32)]
            and torch.equal(y_strict, y_rs)
            and torch.equal(y_mc2, y_rs)
            and y_mc2.shape == (16, 4)
        )

    hidden = SimpleNamespace(shape=(4224, 5376), ndim=2, device=device, dtype=torch.bfloat16)
    idx = SimpleNamespace(shape=(4224,), device=device, dtype=torch.int64)
    rope = SimpleNamespace(
        ndim=2,
        shape=(4224, 96),
        dtype=torch.bfloat16,
        device=device,
        stride=lambda d: 1 if d == -1 else 96,
    )
    kw = {"num_requests": 1, "max_seqlen": 4160}
    coordinator = SimpleNamespace(device_group=group)
    modules = {"vllm.distributed": SimpleNamespace(get_tp_group=lambda: coordinator), "torch_npu": ops}
    with (
        request_scope(cfg),
        patch.dict(sys.modules, modules),
        patch.object(sp, "get_aiv", return_value=object()),
        patch.object(sp, "get_sage", return_value=object()),
        patch.object(sp, "run_stack", side_effect=lambda *args, **kwargs: (args[7], args[8])),
    ):
        def select():
            return sp.try_stack(blocks, hidden, None, idx, rope, None, kw, group)

        with patch.object(sp, "_hcom_name", return_value="mock_hcom"):
            assert select() == (rank, "mock_hcom")
        with patch.object(sp, "_hcom_name", return_value=None if rank else "mock_hcom"):
            assert select() == (rank, None)
        with request_scope(replace(cfg, mc2_rs=not rank)), patch.object(sp, "_hcom_name") as name:
            assert select() == (rank, None)
            name.assert_not_called()
        if rank:
            blocks[29].mlp.fc2._h3_w_bf16_nz = None
        assert select() is None
