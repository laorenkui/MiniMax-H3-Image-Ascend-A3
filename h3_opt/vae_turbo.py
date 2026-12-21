"""Batch the released image decoder's independent tiles; preserve blend ordering."""

import os
import threading
from contextvars import ContextVar
from dataclasses import replace
from itertools import groupby

from . import config
from ._aiv_loader import get_aiv

_ramps = ContextVar("h3_blend_ramps", default=None)
_tp2_post_sync = ContextVar("h3_vae_tp2_post_sync", default=None)
_PINNED_RING_SLOTS = 4
_VAE_Q_STREAMS = {}
_VAE_FA_STREAMS = {}
_VAE_Q_EVENTS = {}
_VAE_FA_FALLBACK_FUSION = False
_IMAGENET_STATS_BF16 = (0.228515625, 0.2236328125, 0.224609375, 0.484375, 0.455078125, 0.40625)


def _vae_fa_stream(dev):
    import torch

    idx = dev.index if dev.index is not None else torch.npu.current_device()
    s = _VAE_FA_STREAMS.get(idx)
    if s is None:
        s = torch.npu.Stream(device=dev)
        _VAE_FA_STREAMS[idx] = s
    return s


def _vae_q_stream_and_events(dev, need=16):
    import torch

    idx = dev.index if dev.index is not None else torch.npu.current_device()
    s = _VAE_Q_STREAMS.get(idx)
    if s is None:
        s = torch.npu.Stream(device=dev)
        _VAE_Q_STREAMS[idx] = s
        _VAE_Q_EVENTS[idx] = [torch.npu.Event(enable_timing=False) for _ in range(max(16, need))]
    else:
        evs = _VAE_Q_EVENTS[idx]
        if len(evs) < need:
            evs.extend(torch.npu.Event(enable_timing=False) for _ in range(need - len(evs)))
    return s, _VAE_Q_EVENTS[idx]


def _make_vae_fa_runner(torch_npu):
    """Build env-selectable BSND attention runner (H3_VAE_FA_BACKEND: fusion|fias|pfa)."""
    fusion_op = getattr(torch_npu, "npu_fusion_attention", None)
    raw_backend = os.environ.get("H3_VAE_FA_BACKEND", "").strip().lower()
    backend = raw_backend or "fusion"
    if backend not in ("fusion", "fias", "pfa"):
        backend = "fusion"
    fias_op = getattr(torch_npu, "npu_fused_infer_attention_score", None) if backend == "fias" else None
    pfa_op = getattr(torch_npu, "npu_prompt_flash_attention", None) if backend == "pfa" else None
    if not callable(fusion_op) and not callable(fias_op) and not callable(pfa_op):
        return None

    def _run_fusion(q, k, v, heads, scale_attn):
        return fusion_op(
            q,
            k,
            v,
            head_num=heads,
            input_layout="BSND",
            scale=scale_attn,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            sparse_mode=0,
        )[0]

    if backend == "fias" and callable(fias_op):
        def _run_fias(q, k, v, heads, scale_attn):
            global _VAE_FA_FALLBACK_FUSION
            if not _VAE_FA_FALLBACK_FUSION:
                try:
                    return fias_op(
                        q,
                        k,
                        v,
                        num_heads=heads,
                        num_key_value_heads=heads,
                        input_layout="BSND",
                        scale=scale_attn,
                        sparse_mode=0,
                    )[0]
                except (AttributeError, TypeError, NotImplementedError, ValueError) as exc:
                    if not callable(fusion_op):
                        raise
                    _VAE_FA_FALLBACK_FUSION = True
                    config.log(f"VAE FA backend 'fias' unsupported, falling back to 'fusion': {exc}")
            return _run_fusion(q, k, v, heads, scale_attn)

        return _run_fias

    if backend == "pfa" and callable(pfa_op):
        def _run_pfa(q, k, v, heads, scale_attn):
            global _VAE_FA_FALLBACK_FUSION
            if not _VAE_FA_FALLBACK_FUSION:
                try:
                    out = pfa_op(
                        q,
                        k,
                        v,
                        num_heads=heads,
                        num_key_value_heads=heads,
                        input_layout="BSND",
                        scale_value=scale_attn,
                        sparse_mode=0,
                    )
                    return out[0] if isinstance(out, tuple) else out
                except (AttributeError, TypeError, NotImplementedError, RuntimeError, ValueError) as exc:
                    if not callable(fusion_op):
                        raise
                    _VAE_FA_FALLBACK_FUSION = True
                    config.log(f"VAE FA backend 'pfa' failed, falling back to 'fusion': {exc}")
            return _run_fusion(q, k, v, heads, scale_attn)

        return _run_pfa

    return _run_fusion if callable(fusion_op) else None


def _vae_linear_bf16(layer):
    import torch

    w = getattr(layer, "weight", None)
    return w is not None and w.dtype == torch.bfloat16


def _vae_w1_kn_forward(self, x):
    import torch

    w = self._h3_w_kn_nz
    if x.dtype != w.dtype:
        x = x.to(w.dtype)
    b = self.bias
    if b is not None:
        # P0-05 FIX: Single-rounded FP32 GEMM + FP32 bias (0-ULP match to fused FP32 bias epilogue;
        # avoids BF16(BF16(x@w) + b) double-rounding on 1K / non-fused fallback paths).
        bf = getattr(self, "_h3_bias_f32", None)
        if bf is None:
            bf = b.float()
        if w.device.type == "npu":
            import torch_npu

            w_nd = torch_npu.npu_format_cast(w, 2)
        else:
            w_nd = w
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = torch.matmul(x.float(), w_nd.float()) + bf.float()
        return out.to(w.dtype)
    return torch.matmul(x, w)


def _ensure_vae_w1_kn_nz(blocks, dev, allow_bias: bool = False):
    import types
    import torch
    import torch_npu

    def _bias_valid(w1) -> bool:
        b = w1.bias
        if b is None:
            return True
        if not allow_bias:
            return False
        return b.ndim == 1 and int(b.shape[0]) == 8192 and b.device == dev

    def _is_ready(w1) -> bool:
        if getattr(w1, "_h3_w1_ready", False) is not True:
            return False
        if getattr(w1, "_h3_w_kn_nz", None) is None:
            return False
        if w1.bias is not None:
            return allow_bias and getattr(w1, "_h3_bias_f32", None) is not None
        return True

    if any(not _bias_valid(blk.ff.w1) for blk in blocks):
        return False
    if all(_is_ready(blk.ff.w1) for blk in blocks):
        return True
    for blk in blocks:
        w1 = blk.ff.w1
        if _is_ready(w1):
            continue
        has_nz = getattr(w1, "_h3_w_kn_nz", None) is not None
        if not has_nz and (
            w1.weight is None
            or w1.weight.ndim != 2
            or tuple(w1.weight.shape) != (8192, 1024)
            or w1.weight.device != dev
            or w1.weight.dtype != torch.bfloat16
        ):
            return False
    torch.npu.config.allow_internal_format = True
    with torch.no_grad():
        for blk in blocks:
            w1 = blk.ff.w1
            if _is_ready(w1):
                continue
            # Stage ALL fallible allocations into locals before publishing attributes (atomic per layer; OOM-retry safe).
            w_kn_nz = getattr(w1, "_h3_w_kn_nz", None)
            if w_kn_nz is None:
                w_nd = torch_npu.npu_format_cast(w1.weight.detach(), 2)
                w_kn_nz = torch_npu.npu_format_cast(w_nd.t().contiguous(), 29)
                del w_nd
            bias_f32 = getattr(w1, "_h3_bias_f32", None)
            if w1.bias is not None and bias_f32 is None:
                bias_f32 = w1.bias.detach().float().contiguous()
            empty_param = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False)
            bound_fwd = types.MethodType(_vae_w1_kn_forward, w1)
            if bias_f32 is not None:
                w1._h3_bias_f32 = bias_f32
            w1._h3_w_kn_nz = w_kn_nz
            # Free old [N,K] NZ weight immediately (+0 B weight HBM!) while preserving bf16 metadata & fallback forward
            w1.weight = empty_param
            w1.forward = bound_fwd
            w1._h3_w1_ready = True
    return True

def _ensure_vae_proj_kn_nz(blocks, dev, get_lin, out_dim: int, in_dim: int, allow_bias: bool = True):
    import types
    import torch
    import torch_npu

    lins = [get_lin(blk) for blk in blocks]

    def _bias_valid(lin) -> bool:
        b = getattr(lin, "bias", None)
        if b is None:
            return True
        if not allow_bias:
            return False
        return b.ndim == 1 and int(b.shape[0]) == out_dim and b.device == dev

    def _is_ready(lin) -> bool:
        if getattr(lin, "_h3_proj_ready", False) is not True:
            return False
        w_nz = getattr(lin, "_h3_w_kn_nz", None)
        if w_nz is None or w_nz.device != dev:
            return False
        if getattr(lin, "bias", None) is not None:
            bf = getattr(lin, "_h3_bias_f32", None)
            return allow_bias and bf is not None and bf.device == dev and int(bf.shape[0]) == out_dim
        return True

    if any(not _bias_valid(lin) for lin in lins):
        return False
    if all(_is_ready(lin) for lin in lins):
        return True
    for lin in lins:
        if _is_ready(lin):
            continue
        has_nz = getattr(lin, "_h3_w_kn_nz", None) is not None
        w = getattr(lin, "weight", None)
        if not has_nz and (
            w is None
            or w.ndim != 2
            or tuple(w.shape) != (out_dim, in_dim)
            or w.device != dev
            or w.dtype != torch.bfloat16
        ):
            return False
    torch.npu.config.allow_internal_format = True
    with torch.no_grad():
        for lin in lins:
            if _is_ready(lin):
                continue
            # Atomic staging before publishing attributes (OOM-retry safe; MethodType built before empty_p).
            w_kn_nz = getattr(lin, "_h3_w_kn_nz", None)
            if w_kn_nz is None:
                w_nd = torch_npu.npu_format_cast(lin.weight.detach(), 2)
                w_kn_nz = torch_npu.npu_format_cast(w_nd.t().contiguous(), 29)
                del w_nd
            b_f32 = getattr(lin, "_h3_bias_f32", None)
            if lin.bias is not None and b_f32 is None:
                b_f32 = lin.bias.detach().float().contiguous()
            empty_p = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False)
            bound_fwd = types.MethodType(_vae_w1_kn_forward, lin)
            if b_f32 is not None:
                lin._h3_bias_f32 = b_f32
            lin._h3_w_kn_nz = w_kn_nz
            lin.weight = empty_p
            lin.forward = bound_fwd
            lin._h3_proj_ready = True
    return True


def _vae_qkv_perm_forward(self, x):
    import torch
    import torch_npu

    w = self._h3_qkv_w_nz
    if x.dtype != w.dtype:
        x = x.to(w.dtype)
    w_nd = torch_npu.npu_format_cast(w, 2) if w.device.type == "npu" else w
    bf = getattr(self, "_h3_qkv_b_f32", None)
    with torch.autocast(device_type=x.device.type, enabled=False):
        out = torch.matmul(x.float(), w_nd.float())
        if bf is not None:
            out = out + bf.float()
    out = out.to(w.dtype)
    return out.view(*x.shape[:-1], 3, 16, 64).transpose(-3, -2).reshape(*x.shape[:-1], 3072)


def _ensure_vae_qkv_perm_nz(blocks, dev):
    import types
    import torch
    import torch_npu

    lins = [blk.attn.to_qkv for blk in blocks]

    def _is_ready(lin) -> bool:
        if getattr(lin, "_h3_qkv_perm_ready", False) is not True:
            return False
        w_nz = getattr(lin, "_h3_qkv_w_nz", None)
        if w_nz is None or w_nz.device != dev or w_nz.dtype != torch.bfloat16 or tuple(w_nz.shape) != (1024, 3072):
            return False
        b = getattr(lin, "bias", None)
        bf = getattr(lin, "_h3_qkv_b_f32", None)
        if b is not None:
            return (
                bf is not None
                and bf.device == dev
                and bf.dtype == torch.float32
                and tuple(bf.shape) == (3072,)
                and getattr(lin, "_h3_qkv_b_src_id", None) == id(b)
            )
        return bf is None

    if all(_is_ready(lin) for lin in lins):
        return True
    for lin in lins:
        if _is_ready(lin):
            continue
        b = getattr(lin, "bias", None)
        if b is not None and (b.ndim != 1 or int(b.shape[0]) != 3072 or b.device != dev):
            return False
        has_nz = getattr(lin, "_h3_qkv_w_nz", None) is not None
        w = getattr(lin, "weight", None)
        if not has_nz and (
            w is None
            or w.ndim != 2
            or tuple(w.shape) != (3072, 1024)
            or w.device != dev
            or w.dtype != torch.bfloat16
        ):
            return False
    prev_fmt = getattr(torch.npu.config, "allow_internal_format", None)
    torch.npu.config.allow_internal_format = True
    try:
        with torch.no_grad():
            for lin in lins:
                if _is_ready(lin):
                    continue
                w_nz = getattr(lin, "_h3_qkv_w_nz", None)
                if w_nz is None:
                    w_nd = torch_npu.npu_format_cast(lin.weight.detach(), 2)
                    w_perm = w_nd.view(16, 3, 64, 1024).permute(1, 0, 2, 3).reshape(3072, 1024).t().contiguous()
                    del w_nd
                    w_nz = torch_npu.npu_format_cast(w_perm, 29)
                    del w_perm
                if lin.bias is not None:
                    b_f32 = lin.bias.detach().view(16, 3, 64).permute(1, 0, 2).reshape(3072).float().contiguous()
                    lin._h3_qkv_b_f32 = b_f32
                    lin._h3_qkv_b_src_id = id(lin.bias)
                else:
                    if hasattr(lin, "_h3_qkv_b_f32"):
                        delattr(lin, "_h3_qkv_b_f32")
                    if hasattr(lin, "_h3_qkv_b_src_id"):
                        delattr(lin, "_h3_qkv_b_src_id")
                empty_p = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False)
                bound_fwd = types.MethodType(_vae_qkv_perm_forward, lin)
                lin._h3_qkv_w_nz = w_nz
                lin.weight = empty_p
                lin.forward = bound_fwd
                lin._h3_qkv_perm_ready = True
    finally:
        if prev_fmt is not None:
            torch.npu.config.allow_internal_format = bool(prev_fmt)
    return True


_VAE_R72_PLAN_CACHE: dict[tuple[int, int, int], tuple[object, object]] = {}
_VAE_R72_PLAN_LOCK = threading.Lock()


def _get_cached_vae_r72_plan(fa4_mod, dev, torch):
    if os.environ.get("H3_VAE_PLAN_CACHE", "1") == "0":
        dq = torch.empty((1, 28, 256, 128), dtype=torch.bfloat16, device=dev)
        return dq, fa4_mod.Plan(dq, False), False
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    stream_ptr = int(torch.npu.current_stream(dev).npu_stream)
    key = (int(dev_idx), stream_ptr, id(fa4_mod))
    cached = _VAE_R72_PLAN_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], True
    with _VAE_R72_PLAN_LOCK:
        cached = _VAE_R72_PLAN_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1], True
        dq = torch.empty((1, 28, 256, 128), dtype=torch.bfloat16, device=dev)
        plan = fa4_mod.Plan(dq, False)
        _VAE_R72_PLAN_CACHE[key] = (dq, plan)
        return dq, plan, True


class _TilesSent(Exception):
    pass


def _tile_chunks(tiles, batch, pad, decode):
    import torch

    outputs = []
    for _, group in groupby(tiles, key=lambda t: (t.shape, t.dtype, t.device)):
        run = list(group)
        images = run[0].shape[0]
        for start in range(0, len(run), batch):
            chunk = run[start : start + batch]
            actual = len(chunk)
            if pad and actual < batch:
                chunk += [chunk[-1]] * (batch - actual)
            inputs = torch.cat(chunk) if len(chunk) > 1 else chunk[0].contiguous()
            decoded = decode(inputs)
            outputs.extend(decoded[: actual * images].split(images, dim=0))
    return outputs


class _Batcher:
    def __init__(self, model, fn, cfg):
        self.model, self.fn, self.cfg = model, fn, cfg

    def __call__(self, z):
        return self.fn(z)

    def _batch_matches(self, tiles):
        """Qualify official BF16 batching once per serving geometry on real tiles."""
        import torch

        vae, cfg = self.model, self.cfg
        scratch = config.scope.get()
        if (
            not tiles
            or not scratch
            or "pipeline" not in scratch
            or cfg.vae_tile_batch == 1
            or cfg.vae_op_opt > 1
        ):
            return True
        chunk = tiles[: cfg.vae_tile_batch]
        if any(t.shape != chunk[0].shape for t in chunk):
            return False
        n = len(chunk)
        if cfg.vae_pad_tiles:
            chunk += [chunk[-1]] * (cfg.vae_tile_batch - n)
        key = (
            tuple(chunk[0].shape),
            chunk[0].device,
            chunk[0].dtype,
            len(chunk),
            cfg.vae_op_opt,
            vae.post_quant_conv.weight.data_ptr(),
        )
        checked = getattr(vae, "_h3_batch_checks", {})
        if key not in checked:

            def pixels(decoded):
                decoded = decoded.squeeze(2)
                x = decoded * vae.pixel_std.to(decoded.dtype) + vae.pixel_mean.to(decoded.dtype)
                return (x.float().clamp_(0, 1) * 255).to(torch.uint8).float()

            try:
                batched = self.fn(torch.cat(chunk))
                b = chunk[0].shape[0]
                checks = []
                token = config._request.set(replace(cfg, vae_op_opt=0))
                try:
                    for index in sorted({0, n - 1}):
                        base = self.fn(chunk[index])
                        got = batched[index * b : (index + 1) * b]
                        checks.append((pixels(got) - pixels(base)).square().mean())
                finally:
                    config._request.reset(token)
                mse = torch.stack(checks).max().item()
                passed = mse < 255**2 * 10 ** (-5.5)
                config.log(f"VAE batch {len(chunk)} sampled pixel MSE={mse:.6g}, using batch={passed}")
            except torch.OutOfMemoryError:
                config.log(f"VAE batch {len(chunk)} exceeded available memory; using single tiles")
                passed = False
            checked[key] = passed
            vae._h3_batch_checks = checked
        return checked[key]

    def map(self, tiles):
        import torch

        cfg = self.cfg
        fn = self.fn
        remainder = len(tiles) % cfg.vae_tile_batch
        qualified = self._batch_matches(tiles)
        if qualified and not cfg.vae_pad_tiles and remainder and len(tiles) > cfg.vae_tile_batch:
            qualified = self._batch_matches(tiles[-remainder:])
        if not qualified:
            token = config._request.set(replace(cfg, vae_op_opt=0))
            try:
                return [fn(t) for t in tiles]
            finally:
                config._request.reset(token)
        if cfg.vae_npugraph and tiles:
            from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

            from .dit_attention_and_graph import graph_supported

            if graph_supported() and tiles[0].device.type == "npu":
                vae = self.model
                weights = tuple(
                    (id(t), t.data_ptr(), None if t.is_inference() else t._version)
                    for layer in (vae.post_quant_conv, vae.decoder)
                    for t in (*layer.parameters(), *layer.buffers())
                )
                signature = (
                    weights,
                    cfg.vae_op_opt,
                    cfg.vae_tile_batch,
                    cfg.vae_pad_tiles,
                    tuple(tiles[0].shape),
                    tiles[0].device,
                    tiles[0].dtype,
                )
                if signature != getattr(vae, "_h3_graph_key", None):
                    vae._h3_decode_runner = NPUExactGraphRunner(
                        max_graphs=2,
                        component_name="H3 VAE tile batch",
                        disable_config_hint="set H3_VAE_NPUGRAPH=0",
                    )
                    vae._h3_graph_key = signature

                def decode(z):
                    def compute(t):
                        with torch.autocast("npu", dtype=torch.bfloat16):
                            return (self.fn(t),)

                    return vae._h3_decode_runner.run("decode", (z,), (cfg.vae_op_opt,), compute)[0]

                fn = decode
        return _tile_chunks(tiles, cfg.vae_tile_batch, cfg.vae_pad_tiles, fn)


class _Tp2VaeAbort(RuntimeError):
    """Symmetric TP2 VAE abort raised on both ranks when a peer fails before a collective."""


def _vae_vote_group(m, group):
    from .dit_sync_and_refiner import _cpu_group

    try:
        supported_gloo, cpu_group = _cpu_group()
        if supported_gloo and cpu_group is not None:
            return True, cpu_group
    except Exception:
        pass
    try:
        if group is not None and m.dist.get_backend(group) == "gloo":
            return True, group
    except Exception:
        pass
    return False, None


def _root_gather(m, tiles, fn, group):
    from .dit_sync_and_refiner import _vote

    world, rank = m._group_world(group)
    if world != 2 or len(tiles) < world:
        return None
    scratch = config.scope.get()
    pipe = scratch.get("pipeline") if scratch else None
    local_eligible = True
    if pipe is not None:
        pc = pipe.transformer.parallel_config
        if (
            pipe._vae_group is not group
            or pc.tensor_parallel_size != 2
            or pc.data_parallel_size != 1
            or pc.sequence_parallel_size != 1
            or pipe._dit_rank != rank
            or m.dist.get_global_rank(group, 0) != 0
        ):
            local_eligible = False
    supported_gloo, cpu_group = _vae_vote_group(m, group)
    if not supported_gloo:
        return None
    if not bool(_vote([int(local_eligible)], cpu_group)[0]):
        return None
    local = None
    data = None
    remote = None
    rg_ok = 1
    rg_exc: BaseException | None = None
    try:
        local = fn.map(tiles[rank::world])
        if rank == 1:
            data = m.torch.stack(local).contiguous()
        else:
            remote = local[0].new_empty((len(tiles) // 2, *local[0].shape))
    except BaseException as exc:  # noqa: BLE001
        rg_ok = 0
        rg_exc = exc
        local = data = remote = None
    if not bool(_vote([int(rg_ok)], cpu_group)[0]):
        del local, data, remote
        if rg_exc is not None:
            raise rg_exc
        raise _Tp2VaeAbort("TP2 VAE _root_gather peer failed before send/recv")
    sync_box = _tp2_post_sync.get()
    if rank == 1:
        del local
        m.dist.send(data, dst=m.dist.get_global_rank(group, 0), group=group)
        del data
        if sync_box is not None:
            sync_box[0] = cpu_group
        elif not bool(_vote([1], cpu_group)[0]):
            raise _Tp2VaeAbort("TP2 VAE _root_gather Rank 0 failed during post-recv unpack")
        raise _TilesSent
    # Only valid tiles cross the wire (441 tiles -> 220 sends in one message).
    m.dist.recv(remote, src=m.dist.get_global_rank(group, 1), group=group)
    if sync_box is not None:
        sync_box[0] = cpu_group
        outputs = [None] * len(tiles)
        outputs[::2], outputs[1::2] = local, list(remote.unbind())
        return outputs
    outputs = None
    post_ok = 1
    post_exc: BaseException | None = None
    try:
        outputs = [None] * len(tiles)
        outputs[::2], outputs[1::2] = local, list(remote.unbind())
    except BaseException as exc:  # noqa: BLE001
        post_ok = 0
        post_exc = exc
        outputs = None
    if not bool(_vote([int(post_ok)], cpu_group)[0]):
        if post_exc is not None:
            raise post_exc
        raise _Tp2VaeAbort("TP2 VAE _root_gather peer failed during post-recv unpack")
    return outputs


def _try_fused_vit_blocks(m, decoder, hidden, rope, *, inplace_hidden=False):
    """Run all 24 VAE ViT blocks with 40-AIV AscendC/Triton fusion + FA_BSND (CANN 9.2 aie_ascendc-safe)."""
    import torch
    import torch_npu

    try:
        from vllm.triton_utils import HAS_TRITON
    except ImportError:
        HAS_TRITON = False

    from .npu_triton_kernels import _try

    def _diag(msg):
        if os.environ.get("H3_VAE_DIAG", "0") != "0":
            seen = getattr(decoder, "_h3_vae_vit_diag_shapes", None)
            if seen is None:
                seen = set()
                decoder._h3_vae_vit_diag_shapes = seen
            key = tuple(hidden.shape)
            if key not in seen:
                seen.add(key)
                config.log(f"[VAE_DIAG][vit] {msg}")

    cfg = config.current()
    aiv = get_aiv() if cfg.aiv_kernels else None
    if (not HAS_TRITON and aiv is None) or not cfg.vae_fa_bsnd or hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
        _diag(
            f"skip basic triton={HAS_TRITON} aiv={aiv is not None} fa_bsnd={cfg.vae_fa_bsnd} "
            f"dev={hidden.device.type} dtype={hidden.dtype}"
        )
        return None
    if hidden.ndim != 3 or hidden.shape[-1] != 1024 or not hidden.is_contiguous():
        _diag(f"skip shape={tuple(hidden.shape)} contig={hidden.is_contiguous()}")
        return None
    run_fa = _make_vae_fa_runner(torch_npu)
    if run_fa is None or getattr(decoder, "_h3_vae_fused_disabled", False):
        _diag(f"skip run_fa={run_fa is not None} disabled={getattr(decoder, '_h3_vae_fused_disabled', False)}")
        return None
    blocks = decoder.transformer_blocks
    if not blocks or len(rope) != 2 or not isinstance(decoder.pos_embed, m._RotaryEmbedding2d):
        _diag(f"skip blocks={len(blocks) if blocks else 0} rope_len={len(rope)} pos={type(decoder.pos_embed).__name__}")
        return None
    cos, sin = rope
    batch, seq, dim = hidden.shape
    if (
        cos.ndim != 4
        or sin.ndim != 4
        or cos.shape != (1, seq, 1, 32)
        or sin.shape != (1, seq, 1, 32)
        or cos.device != hidden.device
        or sin.device != hidden.device
        or cos.dtype not in (torch.bfloat16, torch.float32)
        or sin.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    eps = float(blocks[0].norm1.eps)
    for blk in blocks:
        attn = blk.attn
        ff = blk.ff
        if (
            blk._forward_hooks
            or blk._forward_pre_hooks
            or attn._forward_hooks
            or attn._forward_pre_hooks
            or ff._forward_hooks
            or ff._forward_pre_hooks
            or attn.heads != 16
            or attn.dim_head != 64
            or attn.norm_q.weight is not None
            or attn.norm_k.weight is not None
            or float(blk.norm1.eps) != eps
            or float(blk.norm2.eps) != eps
            or float(attn.norm_q.eps) != eps
            or float(attn.norm_k.eps) != eps
            or blk.norm1.weight is None
            or blk.norm2.weight is None
            or blk.norm1.weight.shape != (1024,)
            or blk.norm2.weight.shape != (1024,)
            or blk.scale1.shape != (1024,)
            or blk.scale2.shape != (1024,)
            or not blk.norm1.weight.is_contiguous()
            or not blk.norm2.weight.is_contiguous()
            or not blk.scale1.is_contiguous()
            or not blk.scale2.is_contiguous()
            or blk.norm1.weight.dtype != torch.bfloat16
            or blk.norm2.weight.dtype != torch.bfloat16
            or blk.scale1.dtype != torch.bfloat16
            or blk.scale2.dtype != torch.bfloat16
            or not _vae_linear_bf16(attn.to_qkv)
            or not _vae_linear_bf16(attn.to_out)
            or not _vae_linear_bf16(ff.w1)
            or not _vae_linear_bf16(ff.w2)
            or getattr(attn, "_h3_fa_bsnd_disabled", False)
        ):
            _diag(
                f"skip blk heads={attn.heads} dim_head={attn.dim_head} "
                f"qkv={_vae_linear_bf16(attn.to_qkv)} out={_vae_linear_bf16(attn.to_out)} "
                f"w1={_vae_linear_bf16(ff.w1)} w2={_vae_linear_bf16(ff.w2)} "
                f"n1={blk.norm1.weight.dtype if blk.norm1.weight is not None else None} "
                f"s1={blk.scale1.dtype}"
            )
            return None

    cos_c = cos.contiguous() if not cos.is_contiguous() else cos
    sin_c = sin.contiguous() if not sin.is_contiguous() else sin
    cos_bf = (cos_c if cos_c.dtype == torch.bfloat16 else cos_c.to(torch.bfloat16)).contiguous()
    sin_bf = (sin_c if sin_c.dtype == torch.bfloat16 else sin_c.to(torch.bfloat16)).contiguous()
    scale_attn = float(64**-0.5)
    m_rows = batch * seq

    # Pure-BF16 40-AIV SuperPipe (8-chunk Cube+AIV overlap, 2-slot static SwiGLU ping-pong, ZERO recordStream!)
    sw_half = int(blocks[0].ff.w1.out_features) // 2
    sw_compat = (
        sw_half > 0
        and sw_half % 64 == 0
        and all(blk.ff.w1.out_features == 2 * sw_half and blk.ff.w2.in_features == sw_half for blk in blocks)
    )
    if (
        aiv is not None
        and sw_compat
        and hasattr(aiv, "vae_sr_rms_bf16")
        and hasattr(aiv, "vae_qkv_bsnd")
        and hasattr(aiv, "swiglu_bf16")
    ):
        def _run_all_bf16_aiv():
            dev = hidden.device
            main_s = torch.npu.current_stream(dev)
            use_sp = os.environ.get("H3_VAE_BF16_SUPERPIPE", "1") != "0" and batch >= 16
            raw_chunks = int(os.environ.get("H3_VAE_SUPERPIPE_CHUNKS", "4"))
            n_chunks = max(2, min(raw_chunks, max(2, batch // 16))) if use_sp else 1
            _diag(
                f"run all_bf16_aiv batch={batch} seq={seq} n_chunks={n_chunks} "
                f"fa_mode={os.environ.get('H3_VAE_FA_MODE', 'fusion')} inplace={inplace_hidden}"
            )
            last_idx = len(blocks) - 1
            # ARM_E_QKV_FUSION: 0-ULP fused L1-pinned h3_vae_qkv (BSND Direct-V) + full-batch FA + R72_AO/W1/W2.
            # Single-stream on main_s (0 q_s/fa_s contention, -225 MiB peak HBM vs ARM_A, -43.0 ms/img = -0.323s/15img).
            if (
                dim == 1024
                and sw_half == 4096
                and os.environ.get("H3_VAE_QKV_FUSED", "1") != "0"
                and os.environ.get("H3_VAE_R72_W1", "1") != "0"
                and os.environ.get("H3_VAE_R72_W2", "1") != "0"
                and os.environ.get("H3_VAE_R72_AO", "1") != "0"
                and os.environ.get("H3_VAE_FA_PROF", "0") == "0"
            ):
                from ._sage_loader import get_sage
                from ._vae_qkv_loader import get_vae_qkv_plan

                fa4_mod = get_sage()
                qkv_plan = get_vae_qkv_plan(dev)
                has_r106_bt = bool(getattr(fa4_mod, "r106_bt_bias_enabled", False)) if fa4_mod is not None else False
                if (
                    fa4_mod is not None
                    and qkv_plan is not None
                    and callable(getattr(fa4_mod.Plan, "run_with_gemm_fc1_post", None))
                    and callable(getattr(fa4_mod.Plan, "run_with_gemm_vae_sr_rms", None))
                    and _ensure_vae_w1_kn_nz(blocks, dev, allow_bias=has_r106_bt)
                    and _ensure_vae_proj_kn_nz(blocks, dev, lambda b: b.ff.w2, 1024, 4096, allow_bias=has_r106_bt)
                    and _ensure_vae_proj_kn_nz(blocks, dev, lambda b: b.attn.to_out, 1024, 1024, allow_bias=has_r106_bt)
                    and _ensure_vae_qkv_perm_nz(blocks, dev)
                ):
                    m_pad = ((m_rows + 63) // 64) * 64
                    res_out = hidden if inplace_hidden else hidden.clone()
                    res_2d = res_out.view(m_rows, dim)
                    _alias_pool = None
                    _alias_pack = None
                    if os.environ.get("H3_VAE_ALIAS_DIT_POOL", "0").strip() != "0":
                        try:
                            from .dit_sp_mod import get_vae_alias_buffers

                            _alias_pack = get_vae_alias_buffers(dev, m_pad, batch, seq, dim, sw_half)
                        except Exception:  # noqa: BLE001
                            _alias_pack = None
                    if _alias_pack is not None:
                        _alias_pool, h_full, q_buf, k_buf, v_buf, sw_full = _alias_pack
                    else:
                        h_full = torch.empty((m_pad, dim), dtype=torch.bfloat16, device=dev)
                        q_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                        k_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                        v_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                        sw_full = torch.empty((m_pad, sw_half), dtype=torch.bfloat16, device=dev)
                    vae_r72_dq = vae_r72_plan = None
                    _vae_plan_cached = True
                    try:
                        if m_pad > m_rows:
                            h_full[m_rows:].zero_()
                        vae_r72_dq, vae_r72_plan, _vae_plan_cached = _get_cached_vae_r72_plan(fa4_mod, dev, torch)
                        r72_bn = max(1, min(63, int(os.environ.get("H3_VAE_R72_BN", "16"))))
                        r72_gm = max(1, min(63, int(os.environ.get("H3_VAE_R72_GM", "2"))))
                        aiv.vae_sr_rms_bf16(
                            res_2d, h_full[:m_rows], res_2d, res_2d,
                            blocks[0].scale1, blocks[0].norm1.weight, eps, 1,
                        )
                        for i, blk in enumerate(blocks):
                            attn_l, ff_l = blk.attn, blk.ff
                            qkv_plan.run(
                                h_full[:m_rows],
                                attn_l.to_qkv._h3_qkv_w_nz,
                                getattr(attn_l.to_qkv, "_h3_qkv_b_f32", None),
                                cos_bf,
                                sin_bf,
                                q_buf,
                                k_buf,
                                v_buf,
                                batch,
                                seq,
                                eps,
                                False,
                            )
                            ao = run_fa(q_buf, k_buf, v_buf, 16, scale_attn).reshape(m_rows, dim)
                            if not ao.is_contiguous():
                                ao = ao.contiguous()
                            vae_r72_plan.run_with_gemm_vae_sr_rms(
                                res_2d, vae_r72_dq, vae_r72_dq, ao, attn_l.to_out._h3_w_kn_nz,
                                h_full[:m_rows], blk.scale1, blk.norm2.weight, eps, 0,
                                getattr(attn_l.to_out, "_h3_bias_f32", None),
                            )
                            del ao
                            w1_b_f32 = getattr(ff_l.w1, "_h3_bias_f32", None)
                            if ff_l.w1.bias is not None and w1_b_f32 is None:
                                raise RuntimeError("R106-BT missing _h3_bias_f32 for biased VAE w1")
                            if w1_b_f32 is not None:
                                vae_r72_plan.run_with_gemm_fc1_post(
                                    vae_r72_dq, vae_r72_dq, vae_r72_dq, h_full, ff_l.w1._h3_w_kn_nz, ff_l.w1._h3_w_kn_nz,
                                    sw_full, 0, r72_bn, r72_gm, None, None, w1_b_f32,
                                )
                            else:
                                vae_r72_plan.run_with_gemm_fc1_post(
                                    vae_r72_dq, vae_r72_dq, vae_r72_dq, h_full, ff_l.w1._h3_w_kn_nz, ff_l.w1._h3_w_kn_nz,
                                    sw_full, 0, r72_bn, r72_gm,
                                )
                            next_nw = blocks[i + 1].norm1.weight if i < last_idx else blk.norm2.weight
                            end_mode = 0 if i < last_idx else 2
                            vae_r72_plan.run_with_gemm_vae_sr_rms(
                                res_2d, vae_r72_dq, vae_r72_dq, sw_full, ff_l.w2._h3_w_kn_nz,
                                h_full[:m_rows], blk.scale2, next_nw, eps, end_mode,
                                getattr(ff_l.w2, "_h3_bias_f32", None),
                            )
                    finally:
                        if _alias_pool is not None:
                            try:
                                _alias_pool.fa_slab.zero_()
                            finally:
                                _alias_pool.res_b_slab.zero_()
                    del h_full, q_buf, k_buf, v_buf, sw_full, _alias_pack, _alias_pool
                    if not _vae_plan_cached:
                        del vae_r72_plan, vae_r72_dq
                    return res_out
            if n_chunks > 1:
                ff_sub_m = int(os.environ.get("H3_VAE_FF_SUBM", "0"))
                sw_l2_bypass = int(os.environ.get("H3_VAE_SW_L2_BYPASS", "0" if ff_sub_m > 0 else "1"))
                _fa_prof = os.environ.get("H3_VAE_FA_PROF", "0") != "0"
                _fa_evs = (
                    [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in blocks]
                    if _fa_prof
                    else None
                )
                use_cross_pp = (
                    os.environ.get("H3_VAE_CROSS_PINGPONG", "1") != "0"
                    and n_chunks == 4
                    and ff_sub_m == 0
                    and (not _fa_prof)
                    and len(blocks) >= 2
                    and batch >= 16
                )
                extra_ev = 8 if ff_sub_m > 0 else (2 if use_cross_pp else 0)
                q_s, ev_all = _vae_q_stream_and_events(dev, 8 * n_chunks + extra_ev)
                fa_s = _vae_fa_stream(dev) if use_cross_pp else None
                base_b, rem_b = divmod(batch, n_chunks)
                chunk_bs = [base_b + (1 if c < rem_b else 0) for c in range(n_chunks)]
                m_lens = [b_c * seq for b_c in chunk_bs]
                max_cm = max(m_lens)
                sw_alloc_m = min(max_cm, ff_sub_m) if ff_sub_m > 0 else max_cm
                res_out = hidden if inplace_hidden else hidden.clone()
                res_2d = res_out.view(m_rows, dim)
                h_buf = torch.empty((m_rows, dim), dtype=torch.bfloat16, device=dev)
                q_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                k_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                v_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
                # 2-slot static chunk ping-pong SwiGLU outputs allocated on main_s (0 q_s alloc, 0 recordStream).
                sw_pp = (
                    torch.empty((sw_alloc_m, sw_half), dtype=torch.bfloat16, device=dev),
                    torch.empty((sw_alloc_m, sw_half), dtype=torch.bfloat16, device=dev),
                )
                ff_subs = []
                if ff_sub_m > 0:
                    for c in range(n_chunks):
                        m_c = m_lens[c]
                        for s0 in range(0, m_c, ff_sub_m):
                            s1 = min(m_c, s0 + ff_sub_m)
                            ff_subs.append((c, s0, s1, s0 == 0, s1 == m_c))
                q_c, k_c, v_c, r_c, h_c, m_slices = [], [], [], [], [], []
                b_off = 0
                for b_c in chunk_bs:
                    m_start, m_end = b_off * seq, (b_off + b_c) * seq
                    q_c.append(q_buf[b_off : b_off + b_c])
                    k_c.append(k_buf[b_off : b_off + b_c])
                    v_c.append(v_buf[b_off : b_off + b_c])
                    r_c.append(res_2d[m_start:m_end])
                    h_c.append(h_buf[m_start:m_end])
                    m_slices.append((m_start, m_end))
                    b_off += b_c
                ev_qkv = ev_all[0:n_chunks]
                ev_bnsd = ev_all[n_chunks : 2 * n_chunks]
                ev_ay = ev_all[2 * n_chunks : 3 * n_chunks]
                ev_h2 = ev_all[3 * n_chunks : 4 * n_chunks]
                ev_f1 = ev_all[4 * n_chunks : 5 * n_chunks]
                ev_sw = ev_all[5 * n_chunks : 6 * n_chunks]
                ev_fy = ev_all[6 * n_chunks : 7 * n_chunks]
                ev_next = ev_all[7 * n_chunks : 8 * n_chunks]
                ev_sf1 = ev_all[8 * n_chunks : 8 * n_chunks + 2] if ff_sub_m > 0 else None
                ev_ssw = ev_all[8 * n_chunks + 2 : 8 * n_chunks + 4] if ff_sub_m > 0 else None
                ev_sfy = ev_all[8 * n_chunks + 4 : 8 * n_chunks + 6] if ff_sub_m > 0 else None
                ev_srms = ev_all[8 * n_chunks + 6 : 8 * n_chunks + 8] if ff_sub_m > 0 else None
                try:
                    use_r72_w1 = False
                    use_r72_w2 = False
                    use_r72_ao = False
                    vae_r72_plan = None
                    vae_r72_dq = None
                    h_half_bufs = None
                    sw_half_buf = None
                    r72_bn = 16
                    r72_gm = 5
                    if (
                        use_cross_pp
                        and dim == 1024
                        and sw_half == 4096
                        and os.environ.get("H3_VAE_R72_W1", "1") != "0"
                    ):
                        from ._sage_loader import get_sage

                        fa4_mod = get_sage()
                        has_r106_bt = bool(getattr(fa4_mod, "r106_bt_bias_enabled", False)) if fa4_mod is not None else False
                        if (
                            fa4_mod is not None
                            and callable(getattr(fa4_mod.Plan, "run_with_gemm_fc1_post", None))
                            and _ensure_vae_w1_kn_nz(blocks, dev, allow_bias=has_r106_bt)
                        ):
                            # Drop unused h_buf/sw_pp BEFORE allocating padded half buffers (-860 MiB VAE peak HBM!)
                            h_c = None
                            h_buf = None
                            sw_pp = None
                            h_m0 = m_lens[0] + m_lens[1]
                            h_m1 = m_lens[2] + m_lens[3]
                            h_pad0 = ((h_m0 + 63) // 64) * 64
                            h_pad1 = ((h_m1 + 63) // 64) * 64
                            h_half_bufs = (
                                torch.zeros((h_pad0, dim), dtype=torch.bfloat16, device=dev),
                                torch.zeros((h_pad1, dim), dtype=torch.bfloat16, device=dev),
                            )
                            h_c = [
                                h_half_bufs[0][: m_lens[0]],
                                h_half_bufs[0][m_lens[0] : h_m0],
                                h_half_bufs[1][: m_lens[2]],
                                h_half_bufs[1][m_lens[2] : h_m1],
                            ]
                            sw_half_buf = torch.empty((max(h_pad0, h_pad1), sw_half), dtype=torch.bfloat16, device=dev)
                            vae_r72_dq = torch.empty((1, 28, 256, 128), dtype=torch.bfloat16, device=dev)
                            vae_r72_plan = fa4_mod.Plan(vae_r72_dq, False)
                            r72_bn = max(1, min(63, int(os.environ.get("H3_VAE_R72_BN", "8"))))
                            r72_gm = max(1, min(63, int(os.environ.get("H3_VAE_R72_GM", "5"))))
                            use_r72_w1 = True
                            has_vae_sr = callable(getattr(fa4_mod.Plan, "run_with_gemm_vae_sr_rms", None))
                            if has_vae_sr and os.environ.get("H3_VAE_R72_W2", "1") != "0":
                                use_r72_w2 = _ensure_vae_proj_kn_nz(
                                    blocks, dev, lambda b: b.ff.w2, 1024, 4096, allow_bias=has_r106_bt
                                )
                            if has_vae_sr and os.environ.get("H3_VAE_R72_AO", "1") != "0":
                                use_r72_ao = _ensure_vae_proj_kn_nz(
                                    blocks, dev, lambda b: b.attn.to_out, 1024, 1024, allow_bias=has_r106_bt
                                )
                    if use_r72_w1:
                        h_m0 = m_lens[0] + m_lens[1]
                        aiv.vae_sr_rms_bf16(
                            res_2d[:h_m0], h_half_bufs[0][:h_m0], res_2d[:h_m0], res_2d[:h_m0],
                            blocks[0].scale1, blocks[0].norm1.weight, eps, 1,
                        )
                        aiv.vae_sr_rms_bf16(
                            res_2d[h_m0:], h_half_bufs[1][: m_rows - h_m0], res_2d[h_m0:], res_2d[h_m0:],
                            blocks[0].scale1, blocks[0].norm1.weight, eps, 1,
                        )
                    else:
                        aiv.vae_sr_rms_bf16(
                            res_2d, h_buf, res_2d, res_2d, blocks[0].scale1, blocks[0].norm1.weight, eps, 1,
                        )
                    if use_cross_pp:
                        ev_fa = ev_all[8 * n_chunks : 8 * n_chunks + 2]
                        h_chunks = ((0, 1), (2, 3))
                        h_bs = (chunk_bs[0] + chunk_bs[1], chunk_bs[2] + chunk_bs[3])
                        q_h = (q_buf[: h_bs[0]], q_buf[h_bs[0] :])
                        k_h = (k_buf[: h_bs[0]], k_buf[h_bs[0] :])
                        v_h = (v_buf[: h_bs[0]], v_buf[h_bs[0] :])
                        # Strict ZERO-record_stream lifetime lists: every tensor is released ONLY after its
                        # cross-stream consumer event has been awaited on its owning stream (0 HBM frag/growth!).
                        qkv_live = [None, None, None, None]
                        fy_live = [None, None, None, None]
                        ao_live = [None, None]

                        def _pp_fa_half(hi: int):
                            fa_s.wait_event(ev_bnsd[h_chunks[hi][1]])
                            with torch.npu.stream(fa_s):
                                # Strict happens-before: prev main_s to_out(ao_live[hi]) -> ev_next -> ev_qkv -> ev_bnsd -> fa_s.
                                ao_live[hi] = None
                                ao = run_fa(q_h[hi], k_h[hi], v_h[hi], 16, scale_attn).reshape(h_bs[hi] * seq, dim)
                                ev_fa[hi].record(fa_s)
                            ao_live[hi] = ao

                        def _pp_qkv_half(hi: int, layer_idx: int, wait_prev: bool):
                            attn_l = blocks[layer_idx].attn
                            c0, c1 = h_chunks[hi]
                            for c in (c0, c1):
                                if wait_prev:
                                    main_s.wait_event(ev_next[c])
                                    fy_live[c] = None
                                qc = attn_l.to_qkv(h_c[c]).view(chunk_bs[c], seq, 16 * 192)
                                ev_qkv[c].record(main_s)
                                q_s.wait_event(ev_qkv[c])
                                with torch.npu.stream(q_s):
                                    aiv.vae_qkv_bsnd(qc, cos_bf, sin_bf, q_c[c], k_c[c], v_c[c], chunk_bs[c], seq, eps)
                                    ev_bnsd[c].record(q_s)
                                qkv_live[c] = qc

                        def _pp_post_half(hi: int, layer_idx: int):
                            blk_l = blocks[layer_idx]
                            attn_l, ff_l = blk_l.attn, blk_l.ff
                            next_nw_l = blocks[layer_idx + 1].norm1.weight if layer_idx < last_idx else blk_l.norm2.weight
                            end_mode_l = 0 if layer_idx < last_idx else 2
                            c0, c1 = h_chunks[hi]
                            main_s.wait_event(ev_fa[hi])
                            # Strict happens-before: q_s vae_qkv_bsnd -> ev_bnsd -> fa_s -> ev_fa[hi] -> main_s.
                            qkv_live[c0] = None
                            qkv_live[c1] = None
                            ao_h = ao_live[hi]
                            l0, l1 = m_lens[c0], m_lens[c1]
                            r_lo, r_hi = m_slices[c0][0], m_slices[c1][1]
                            r_half = res_2d[r_lo:r_hi]
                            ao_fused = bool(use_r72_ao and use_r72_w1 and ao_h.is_contiguous())
                            if ao_fused:
                                to_out_nz = attn_l.to_out._h3_w_kn_nz
                                to_out_b = getattr(attn_l.to_out, "_h3_bias_f32", None)
                                vae_r72_plan.run_with_gemm_vae_sr_rms(
                                    r_half, vae_r72_dq, vae_r72_dq, ao_h, to_out_nz,
                                    h_half_bufs[hi][: l0 + l1], blk_l.scale1, blk_l.norm2.weight, eps, 0, to_out_b,
                                )
                                ay0 = ay1 = None
                            else:
                                ay0 = attn_l.to_out(ao_h[:l0])
                                ev_ay[c0].record(main_s)
                                q_s.wait_event(ev_ay[c0])
                                with torch.npu.stream(q_s):
                                    aiv.vae_sr_rms_bf16(r_c[c0], h_c[c0], r_c[c0], ay0, blk_l.scale1, blk_l.norm2.weight, eps, 0)
                                    ev_h2[c0].record(q_s)

                                ay1 = attn_l.to_out(ao_h[l0 : l0 + l1])
                                ev_ay[c1].record(main_s)
                                q_s.wait_event(ev_ay[c1])
                                with torch.npu.stream(q_s):
                                    aiv.vae_sr_rms_bf16(r_c[c1], h_c[c1], r_c[c1], ay1, blk_l.scale1, blk_l.norm2.weight, eps, 0)
                                    ev_h2[c1].record(q_s)

                            if use_r72_w1:
                                if not ao_fused:
                                    main_s.wait_event(ev_h2[c0])
                                    del ay0
                                    main_s.wait_event(ev_h2[c1])
                                    del ay1
                                # q_s is 100% IDLE; run fused R72 w1->SwiGLU on full padded half (0 f1 HBM, 0-ULP!)
                                h_in_hi = h_half_bufs[hi]
                                sw_out_hi = sw_half_buf[: h_in_hi.shape[0]]
                                w1_nz = ff_l.w1._h3_w_kn_nz
                                w1_b_f32 = getattr(ff_l.w1, "_h3_bias_f32", None)
                                if ff_l.w1.bias is not None and w1_b_f32 is None:
                                    raise RuntimeError("R106-BT missing _h3_bias_f32 for biased VAE w1")
                                if w1_b_f32 is not None:
                                    vae_r72_plan.run_with_gemm_fc1_post(
                                        vae_r72_dq, vae_r72_dq, vae_r72_dq, h_in_hi, w1_nz, w1_nz,
                                        sw_out_hi, 0, r72_bn, r72_gm, None, None, w1_b_f32,
                                    )
                                else:
                                    vae_r72_plan.run_with_gemm_fc1_post(
                                        vae_r72_dq, vae_r72_dq, vae_r72_dq, h_in_hi, w1_nz, w1_nz,
                                        sw_out_hi, 0, r72_bn, r72_gm,
                                    )
                                if use_r72_w2:
                                    w2_nz = ff_l.w2._h3_w_kn_nz
                                    w2_b = getattr(ff_l.w2, "_h3_bias_f32", None)
                                    vae_r72_plan.run_with_gemm_vae_sr_rms(
                                        r_half, vae_r72_dq, vae_r72_dq, sw_out_hi, w2_nz,
                                        h_half_bufs[hi][: l0 + l1], blk_l.scale2, next_nw_l, eps, end_mode_l, w2_b,
                                    )
                                    ev_next[c0].record(main_s)
                                    ev_next[c1].record(main_s)
                                    fy_live[c0] = None
                                    fy_live[c1] = None
                                    return
                                fy0 = ff_l.w2(sw_out_hi[:l0])
                                ev_fy[c0].record(main_s)
                                q_s.wait_event(ev_fy[c0])
                                with torch.npu.stream(q_s):
                                    aiv.vae_sr_rms_bf16(r_c[c0], h_c[c0], r_c[c0], fy0, blk_l.scale2, next_nw_l, eps, end_mode_l)
                                    ev_next[c0].record(q_s)
                                fy_live[c0] = fy0
                                fy1 = ff_l.w2(sw_out_hi[l0 : l0 + l1])
                            else:
                                main_s.wait_event(ev_h2[c0])
                                del ay0
                                f1_0 = ff_l.w1(h_c[c0])
                                ev_f1[c0].record(main_s)
                                q_s.wait_event(ev_f1[c0])
                                with torch.npu.stream(q_s):
                                    aiv.swiglu_bf16(f1_0, sw_pp[0][:l0], sw_l2_bypass)
                                    ev_sw[c0].record(q_s)

                                main_s.wait_event(ev_h2[c1])
                                del ay1
                                f1_1 = ff_l.w1(h_c[c1])
                                ev_f1[c1].record(main_s)
                                q_s.wait_event(ev_f1[c1])
                                with torch.npu.stream(q_s):
                                    aiv.swiglu_bf16(f1_1, sw_pp[1][:l1], sw_l2_bypass)
                                    ev_sw[c1].record(q_s)

                                main_s.wait_event(ev_sw[c0])
                                del f1_0
                                fy0 = ff_l.w2(sw_pp[0][:l0])
                                ev_fy[c0].record(main_s)
                                q_s.wait_event(ev_fy[c0])
                                with torch.npu.stream(q_s):
                                    aiv.vae_sr_rms_bf16(r_c[c0], h_c[c0], r_c[c0], fy0, blk_l.scale2, next_nw_l, eps, end_mode_l)
                                    ev_next[c0].record(q_s)
                                fy_live[c0] = fy0

                                main_s.wait_event(ev_sw[c1])
                                del f1_1
                                fy1 = ff_l.w2(sw_pp[1][:l1])
                            ev_fy[c1].record(main_s)
                            q_s.wait_event(ev_fy[c1])
                            with torch.npu.stream(q_s):
                                aiv.vae_sr_rms_bf16(r_c[c1], h_c[c1], r_c[c1], fy1, blk_l.scale2, next_nw_l, eps, end_mode_l)
                                ev_next[c1].record(q_s)
                            fy_live[c1] = fy1

                        _pp_qkv_half(0, 0, False)
                        _pp_fa_half(0)
                        _pp_qkv_half(1, 0, False)
                        _pp_fa_half(1)
                        for i in range(len(blocks)):
                            _pp_post_half(0, i)
                            if i < last_idx:
                                _pp_qkv_half(0, i + 1, True)
                                _pp_fa_half(0)
                                _pp_post_half(1, i)
                                _pp_qkv_half(1, i + 1, True)
                                _pp_fa_half(1)
                            else:
                                _pp_post_half(1, i)
                        main_s.wait_event(ev_next[3])
                        main_s.wait_stream(q_s)
                        main_s.wait_stream(fa_s)
                        del qkv_live, fy_live, ao_live, sw_pp, vae_r72_plan, vae_r72_dq, h_half_bufs, sw_half_buf
                        return res_out
                    fy_list = [None] * n_chunks
                    for i, blk in enumerate(blocks):
                        attn = blk.attn
                        ff = blk.ff
                        # Stage 1: QKV BF16-NZ Cube (main_s) || vae_qkv_bsnd + prev tail vae_sr_rms_bf16 (q_s)
                        qkv_list = []
                        for c, b_c in enumerate(chunk_bs):
                            if i > 0:
                                main_s.wait_event(ev_next[c])
                                fy_list[c] = None
                            qkv_c = attn.to_qkv(h_c[c]).view(b_c, seq, 16 * 192)
                            ev_qkv[c].record(main_s)
                            q_s.wait_event(ev_qkv[c])
                            with torch.npu.stream(q_s):
                                aiv.vae_qkv_bsnd(qkv_c, cos_bf, sin_bf, q_c[c], k_c[c], v_c[c], b_c, seq, eps)
                                ev_bnsd[c].record(q_s)
                            qkv_list.append(qkv_c)
                        # Stage 2: Full-batch FA_BSND on main_s with q_s 100% idle (zero AIV contention)
                        main_s.wait_event(ev_bnsd[n_chunks - 1])
                        del qkv_list
                        if _fa_prof:
                            _fa_evs[i][0].record(main_s)
                        ao_flat = run_fa(q_buf, k_buf, v_buf, 16, scale_attn).reshape(m_rows, dim)
                        if _fa_prof:
                            _fa_evs[i][1].record(main_s)
                        # Stage 3: to_out BF16-NZ Cube (main_s) || vae_sr_rms_bf16 (q_s)
                        ay_list = []
                        for c in range(n_chunks):
                            ms, me = m_slices[c]
                            ay_c = attn.to_out(ao_flat[ms:me])
                            ev_ay[c].record(main_s)
                            q_s.wait_event(ev_ay[c])
                            with torch.npu.stream(q_s):
                                aiv.vae_sr_rms_bf16(
                                    r_c[c], h_c[c], r_c[c], ay_c, blk.scale1, blk.norm2.weight, eps, 0
                                )
                                ev_h2[c].record(q_s)
                            ay_list.append(ay_c)
                        del ao_flat
                        # Stage 4+5: 2-slot ping-pong ff.w1/ff.w2 (main_s) || aiv.swiglu_bf16/vae_sr_rms_bf16 (q_s)
                        next_nw = blocks[i + 1].norm1.weight if i < last_idx else blk.norm2.weight
                        end_mode = 0 if i < last_idx else 2
                        if ff_sub_m > 0:
                            f1_live = [None, None]
                            fy_live = [None, None]
                            for k_sub, (c, s0, s1, is_first, _) in enumerate(ff_subs):
                                sc = k_sub & 1
                                sp = (k_sub - 1) & 1
                                if is_first:
                                    main_s.wait_event(ev_h2[c])
                                    ay_list[c] = None
                                if k_sub >= 2:
                                    main_s.wait_event(ev_srms[sc])
                                    fy_live[sc] = None
                                f1_live[sc] = ff.w1(h_c[c][s0:s1])
                                ev_sf1[sc].record(main_s)
                                q_s.wait_event(ev_sf1[sc])
                                with torch.npu.stream(q_s):
                                    aiv.swiglu_bf16(f1_live[sc], sw_pp[sc][: s1 - s0], sw_l2_bypass)
                                    ev_ssw[sc].record(q_s)
                                if k_sub >= 1:
                                    pc, ps0, ps1, _, p_last = ff_subs[k_sub - 1]
                                    main_s.wait_event(ev_ssw[sp])
                                    f1_live[sp] = None
                                    fy_sub = ff.w2(sw_pp[sp][: ps1 - ps0])
                                    ev_sfy[sp].record(main_s)
                                    q_s.wait_event(ev_sfy[sp])
                                    with torch.npu.stream(q_s):
                                        aiv.vae_sr_rms_bf16(
                                            r_c[pc][ps0:ps1], h_c[pc][ps0:ps1], r_c[pc][ps0:ps1], fy_sub,
                                            blk.scale2, next_nw, eps, end_mode,
                                        )
                                        ev_srms[sp].record(q_s)
                                        if p_last:
                                            ev_next[pc].record(q_s)
                                    fy_live[sp] = fy_sub
                            pc, ps0, ps1, _, _ = ff_subs[-1]
                            sl = (len(ff_subs) - 1) & 1
                            main_s.wait_event(ev_ssw[sl])
                            f1_live[sl] = None
                            fy_sub = ff.w2(sw_pp[sl][: ps1 - ps0])
                            ev_sfy[sl].record(main_s)
                            q_s.wait_event(ev_sfy[sl])
                            with torch.npu.stream(q_s):
                                aiv.vae_sr_rms_bf16(
                                    r_c[pc][ps0:ps1], h_c[pc][ps0:ps1], r_c[pc][ps0:ps1], fy_sub,
                                    blk.scale2, next_nw, eps, end_mode,
                                )
                                ev_srms[sl].record(q_s)
                                ev_next[pc].record(q_s)
                            main_s.wait_event(ev_srms[1 - sl])
                            fy_list[pc] = fy_sub
                            del ay_list, f1_live, fy_live
                        else:
                            f1_live = [None, None]
                            main_s.wait_event(ev_h2[0])
                            ay_list[0] = None
                            f1_live[0] = ff.w1(h_c[0])
                            ev_f1[0].record(main_s)
                            q_s.wait_event(ev_f1[0])
                            with torch.npu.stream(q_s):
                                aiv.swiglu_bf16(f1_live[0], sw_pp[0][: m_lens[0]], sw_l2_bypass)
                                ev_sw[0].record(q_s)
                            for c in range(1, n_chunks):
                                s_cur = c & 1
                                s_prev = (c - 1) & 1
                                main_s.wait_event(ev_h2[c])
                                ay_list[c] = None
                                f1_live[s_cur] = ff.w1(h_c[c])
                                ev_f1[c].record(main_s)
                                q_s.wait_event(ev_f1[c])
                                with torch.npu.stream(q_s):
                                    aiv.swiglu_bf16(f1_live[s_cur], sw_pp[s_cur][: m_lens[c]], sw_l2_bypass)
                                    ev_sw[c].record(q_s)
                                main_s.wait_event(ev_sw[c - 1])
                                f1_live[s_prev] = None
                                fy_c = ff.w2(sw_pp[s_prev][: m_lens[c - 1]])
                                ev_fy[c - 1].record(main_s)
                                q_s.wait_event(ev_fy[c - 1])
                                with torch.npu.stream(q_s):
                                    aiv.vae_sr_rms_bf16(
                                        r_c[c - 1], h_c[c - 1], r_c[c - 1], fy_c, blk.scale2, next_nw, eps, end_mode
                                    )
                                    ev_next[c - 1].record(q_s)
                                fy_list[c - 1] = fy_c
                            last_c = n_chunks - 1
                            s_last = last_c & 1
                            main_s.wait_event(ev_sw[last_c])
                            f1_live[s_last] = None
                            fy_c = ff.w2(sw_pp[s_last][: m_lens[last_c]])
                            ev_fy[last_c].record(main_s)
                            q_s.wait_event(ev_fy[last_c])
                            with torch.npu.stream(q_s):
                                aiv.vae_sr_rms_bf16(
                                    r_c[last_c], h_c[last_c], r_c[last_c], fy_c, blk.scale2, next_nw, eps, end_mode
                                )
                                ev_next[last_c].record(q_s)
                            fy_list[last_c] = fy_c
                            del ay_list, f1_live
                    main_s.wait_event(ev_next[n_chunks - 1])
                    if _fa_prof:
                        main_s.synchronize()
                        _fa_ms = sum(a.elapsed_time(b) for a, b in _fa_evs)
                        print(f"[VAE_FA_PROF] batch={batch} 24L_fias={_fa_ms:.2f}ms ({_fa_ms/len(blocks):.3f}ms/L)", flush=True)
                    del fy_list, sw_pp
                    return res_out
                finally:
                    main_s.wait_stream(q_s)
                    if fa_s is not None:
                        main_s.wait_stream(fa_s)

            # Single-chunk pure-BF16 40-AIV path (small batch)
            q_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
            k_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=dev)
            res_out = hidden if inplace_hidden else hidden.clone()
            res_2d = res_out.view(m_rows, dim)
            h_buf = torch.empty((m_rows, dim), dtype=torch.bfloat16, device=dev)
            sw_buf = torch.empty((m_rows, sw_half), dtype=torch.bfloat16, device=dev)
            aiv.vae_sr_rms_bf16(
                res_2d, h_buf, res_2d, res_2d, blocks[0].scale1, blocks[0].norm1.weight, eps, 1,
            )
            for i, blk in enumerate(blocks):
                qkv = blk.attn.to_qkv(h_buf).view(batch, seq, 16 * 192)
                aiv.vae_qkv_bsnd(qkv, cos_bf, sin_bf, q_buf, k_buf, v_buf, batch, seq, eps)
                del qkv
                ao = run_fa(q_buf, k_buf, v_buf, 16, scale_attn)
                ay = blk.attn.to_out(ao.reshape(m_rows, dim))
                del ao
                aiv.vae_sr_rms_bf16(res_2d, h_buf, res_2d, ay, blk.scale1, blk.norm2.weight, eps, 0)
                del ay
                f1 = blk.ff.w1(h_buf)
                aiv.swiglu_bf16(f1, sw_buf)
                del f1
                fy = blk.ff.w2(sw_buf)
                next_nw = blocks[i + 1].norm1.weight if i < last_idx else blk.norm2.weight
                aiv.vae_sr_rms_bf16(res_2d, h_buf, res_2d, fy, blk.scale2, next_nw, eps, 0 if i < last_idx else 2)
                del fy
            return res_out

        if inplace_hidden:
            res_bf16 = _run_all_bf16_aiv()
        else:
            res_bf16 = _try(("vae_vit_bf16_aiv", dim), _run_all_bf16_aiv, lambda: None)
        if res_bf16 is not None:
            return res_bf16

    if not HAS_TRITON:
        _diag("skip fallback_no_triton")
        return None
    _diag(f"fallback_triton batch={batch} seq={seq} aiv={aiv is not None} sw_compat={sw_compat}")
    from . import _triton as kernels

    def _run_all(use_dl):
        q_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=hidden.device)
        k_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=hidden.device)
        v_buf = torch.empty((batch, seq, 16, 64), dtype=torch.bfloat16, device=hidden.device)
        h_buf = torch.empty_like(hidden)
        res_buf = torch.empty_like(hidden)
        kernels._vae_rmsnorm_1024_p40[(40,)](
            h_buf,
            hidden,
            blocks[0].norm1.weight,
            m_rows,
            eps,
            BLOCK_M=8,
            PROGS=40,
            num_stages=1,
        )
        cur_res = hidden
        qkv_kern = kernels._vae_qkv_dl_bsnd_p40 if use_dl else kernels._vae_qkv_std_bsnd_p40
        last_idx = len(blocks) - 1
        for i, blk in enumerate(blocks):
            attn = blk.attn
            ff = blk.ff
            qkv = attn.to_qkv(h_buf)
            if aiv is not None and qkv.is_contiguous():
                aiv.vae_qkv_bsnd(qkv, cos_bf, sin_bf, q_buf, k_buf, v_buf, batch, seq, eps)
            else:
                qkv_kern[(40,)](
                    qkv,
                    cos_c,
                    sin_c,
                    q_buf,
                    k_buf,
                    v_buf,
                    batch,
                    seq,
                    eps,
                    BLOCK_S=32,
                    PROGS=40,
                    num_stages=1,
                )
            del qkv
            # Env-selectable BSND attention (default npu_fusion_attention, immune to CANN 9.2 aie_ascendc EZ1009).
            ao = run_fa(q_buf, k_buf, v_buf, 16, scale_attn)
            attn_y = attn.to_out(ao.reshape(batch, seq, dim))
            del ao
            kernels._vae_scale_res_rmsnorm_1024_p40[(40,)](
                res_buf,
                h_buf,
                cur_res,
                attn_y,
                blk.scale1,
                blk.norm2.weight,
                m_rows,
                eps,
                BLOCK_M=8,
                PROGS=40,
                num_stages=1,
            )
            del attn_y
            cur_res = res_buf
            ff_y = ff.w2(torch_npu.npu_swiglu(ff.w1(h_buf), dim=-1))
            if i < last_idx:
                kernels._vae_scale_res_rmsnorm_1024_p40[(40,)](
                    res_buf,
                    h_buf,
                    cur_res,
                    ff_y,
                    blk.scale2,
                    blocks[i + 1].norm1.weight,
                    m_rows,
                    eps,
                    BLOCK_M=8,
                    PROGS=40,
                    num_stages=1,
                )
            else:
                kernels._vae_scale_res_1024_p40[(40,)](
                    res_buf,
                    cur_res,
                    ff_y,
                    blk.scale2,
                    m_rows,
                    BLOCK_M=8,
                    PROGS=40,
                    num_stages=1,
                )
            del ff_y
        return cur_res

    def _run_std():
        return _try(("vae_vit_fa_std", dim), lambda: _run_all(False), lambda: None)

    try:
        if aiv is not None:
            return _try(("vae_vit_fa_aiv", dim), lambda: _run_all(False), _run_std)
        if getattr(kernels, "_CAN_DL_SLICE", False):
            return _try(("vae_vit_fa_dl", dim), lambda: _run_all(True), _run_std)
        return _run_std()
    except (AttributeError, TypeError, NotImplementedError, RuntimeError, ValueError) as exc:
        if config.STRICT:
            raise
        decoder._h3_vae_fused_disabled = True
        config.log(f"VAE fused ViT path disabled, falling back to block loop: {exc}")
        return None


def _decoder_forward(m, orig):
    def forward(self, x):
        if not config.current().vae_op_opt or x.device.type != "npu":
            return orig(self, x)
        if getattr(self, "_h3_nhwc_input", False):
            batch, h, w, _ = x.shape
            tokens = x.reshape(batch, h * w, -1)
        else:
            batch, _, h, w = x.shape
            tokens = x.flatten(2).transpose(1, 2).contiguous()
        hidden = self._linear_no_autocast(self.x_embedder, tokens, tokens.dtype)
        patches = hidden.shape[1]
        hidden = m.torch.cat(
            (hidden, self.register_tokens.expand(batch, -1, -1), m.torch.zeros_like(hidden[:, :1])), dim=1
        )
        dtype = m.torch.get_autocast_dtype("npu") if m.torch.is_autocast_enabled("npu") else hidden.dtype
        freq = self.pos_embed.inv_freq
        key = (
            h,
            w,
            x.device,
            x.dtype,
            dtype,
            hidden.shape[1] - patches,
            freq.data_ptr(),
            None if freq.is_inference() else freq._version,
        )
        entry = getattr(self, "_h3_positions", None)
        if entry is None or entry[0] != key or entry[1] is not freq:
            ids = m._token_ids_2d(h, w, x.device, x.dtype)
            ids = m.torch.cat((ids, ids.new_zeros(1, hidden.shape[1] - patches, 2)), dim=1)
            rope = tuple(t.to(dtype) for t in self.pos_embed(ids))
            self._h3_positions = (key, freq, ids, rope)
        else:
            rope = entry[3]
        use_inplace = bool(getattr(self, "_h3_vae_fused_verified", False))
        fused_out = (
            _try_fused_vit_blocks(m, self, hidden, rope, inplace_hidden=use_inplace)
            if config.current().vae_op_opt >= 2
            else None
        )
        if fused_out is not None:
            self._h3_vae_fused_verified = True
            hidden = fused_out
        else:
            if use_inplace:
                raise RuntimeError("Verified VAE fused ViT path returned None after in-place handoff")
            for block in self.transformer_blocks:
                hidden = block(hidden, rope)
        # Slice dead register/pad tokens BEFORE norm_out and proj_out (both are strictly token-wise).
        hidden = self.norm_out(hidden[:, :patches])
        if getattr(self, "_h3_raw_proj_out", False):
            # proj_out computes in proj_out.weight.dtype (BF16); avoid useless BF16->FP32 upcast so
            # _try_fused_tiled_u8 feeds native BF16 directly into aiv.vae_tiles_blend_to_nhwc_u8 (no double-decode!).
            out_dtype = self.proj_out.weight.dtype if getattr(self.proj_out, "weight", None) is not None else hidden.dtype
            return self._linear_no_autocast(self.proj_out, hidden, out_dtype)
        out = self._linear_no_autocast(self.proj_out, hidden, hidden.dtype)
        patch = self.patch_size
        return (
            out.view(batch, h, w, -1, patch, patch)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, -1, h * patch, w * patch)
        )

    return forward


def _prepare_decoder_nz(vae):
    import torch

    if vae.device.type != "npu" or getattr(vae, "_h3_decoder_nz", False):
        return
    import torch_npu

    layers = [
        layer
        for block in vae.decoder.transformer_blocks
        for layer in (block.attn.to_qkv, block.attn.to_out, block.ff.w1, block.ff.w2)
    ]
    if any(
        getattr(layer, "weight", None) is None
        or layer.weight.device != vae.device
        or layer.weight.dtype != torch.bfloat16
        for layer in layers
    ):
        return
    torch.npu.config.allow_internal_format = True
    cast_nz = config.BOOT.vae_bf16_nz
    with torch.no_grad():
        for layer in layers:
            if cast_nz and layer.weight is not None and torch_npu.get_npu_format(layer.weight) != 29:
                layer.weight.data = torch_npu.npu_format_cast(layer.weight.detach(), 29)
        proj_out = getattr(vae.decoder, "proj_out", None)
        if (
            cast_nz
            and os.environ.get("H3_VAE_PROJ_OUT_NZ", "1") != "0"
            and proj_out is not None
            and getattr(proj_out, "weight", None) is not None
            and proj_out.weight.device == vae.device
            and proj_out.weight.dtype == torch.bfloat16
            and proj_out.weight.ndim == 2
            and proj_out.weight.shape[0] % 16 == 0
            and proj_out.weight.shape[1] % 16 == 0
            and torch_npu.get_npu_format(proj_out.weight) != 29
        ):
            proj_out.weight.data = torch_npu.npu_format_cast(proj_out.weight.detach(), 29)
    vae._h3_decoder_nz = True


def _uniform_tile_spec(m, vae, lh, lw):
    ratio = m.MINIMAX_H3_IMAGE_VAE_RATIO
    y_idx, y_len, y_overlap = m._split_tiles(lh * ratio, vae.tile_size, vae.tile_overlap_min)
    x_idx, x_len, x_overlap = m._split_tiles(lw * ratio, vae.tile_size, vae.tile_overlap_min)
    grid_h, grid_w = len(y_idx), len(x_idx)
    if grid_h < 1 or grid_w < 1:
        return None
    tile_h, tile_w = y_len[0], x_len[0]
    if tile_h != tile_w or tile_h % ratio != 0:
        return None
    if any(v != tile_h for v in y_len) or any(v != tile_w for v in x_len):
        return None
    ov_y = y_overlap[0] if y_overlap else 0
    ov_x = x_overlap[0] if x_overlap else 0
    if any(v != ov_y for v in y_overlap) or any(v != ov_x for v in x_overlap):
        return None
    if ov_y < 0 or ov_x < 0 or ov_y >= tile_h or ov_x >= tile_w:
        return None
    if ov_y % ratio != 0 or ov_x % ratio != 0:
        return None
    step_y = tile_h - ov_y
    step_x = tile_w - ov_x
    if y_idx != [i * step_y for i in range(grid_h)] or x_idx != [j * step_x for j in range(grid_w)]:
        return None
    return (grid_h, grid_w, tile_h, ov_y, ov_x, y_overlap, x_overlap)


def _unfold_latent_nhwc(x, tile_l, step_y_l, step_x_l):
    """Zero-cat unfold of [1, C, 1, lh, lw] latent into [grid_h * grid_w, tile_l, tile_l, C]."""
    c_dim = x.shape[1]
    u = x[0, :, 0].unfold(1, tile_l, step_y_l).unfold(2, tile_l, step_x_l)
    return u.permute(1, 2, 3, 4, 0).contiguous().reshape(-1, tile_l, tile_l, c_dim)


def _can_root_gather_tp2(m, group, scratch):
    world, rank = m._group_world(group)
    if world != 2:
        return False
    pipe = scratch.get("pipeline") if scratch else None
    if pipe is not None:
        pc = pipe.transformer.parallel_config
        if (
            pipe._vae_group is not group
            or pc.tensor_parallel_size != 2
            or pc.data_parallel_size != 1
            or pc.sequence_parallel_size != 1
            or pipe._dit_rank != rank
            or m.dist.get_global_rank(group, 0) != 0
        ):
            return False
    return True


def _decode_nhwc_chunks(m, vae, tiles_nhwc, batch_limit, *, raw_proj):
    import torch

    conv = vae.post_quant_conv
    w = conv.weight
    b = conv.bias
    b_cast = None if b is None else (b if b.dtype == w.dtype else b.to(w.dtype))
    w_2d = w.view(w.shape[0], w.shape[1])
    n_local = tiles_nhwc.shape[0]
    parts = []
    vae.decoder._h3_nhwc_input = True
    vae.decoder._h3_raw_proj_out = raw_proj
    try:
        for start in range(0, n_local, batch_limit):
            chunk = tiles_nhwc[start : start + batch_limit]
            if chunk.dtype != w.dtype:
                chunk = chunk.to(w.dtype)
            y_nhwc = m.F.linear(chunk, w_2d, b_cast)
            parts.append(vae.decoder(y_nhwc))
    finally:
        vae.decoder._h3_nhwc_input = False
        vae.decoder._h3_raw_proj_out = False
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _vectorized_assemble_stacked(raw, n_rows, n_cols, ov_y, ov_x):
    """Bit-exact vectorized tile assembly directly from stacked [n_tiles, *prefix, tile_h, tile_w]."""
    import torch

    shape = raw.shape[1:]
    dtype = raw.dtype
    device = raw.device
    tile_h, tile_w = shape[-2], shape[-1]
    prefix = shape[:-2]
    p_ndim = len(prefix)
    step_y = tile_h - ov_y
    step_x = tile_w - ov_x
    out_h = (n_rows - 1) * step_y + tile_h
    out_w = (n_cols - 1) * step_x + tile_w

    raw = raw.view(n_rows, n_cols, *prefix, tile_h, tile_w)
    wy_pos = torch.arange(ov_y, device=device, dtype=dtype)
    wy_a = (1 - wy_pos / ov_y).view((1,) * (2 + p_ndim) + (ov_y, 1))
    wy_b = (wy_pos / ov_y).view((1,) * (2 + p_ndim) + (ov_y, 1))
    wx_pos = torch.arange(ov_x, device=device, dtype=dtype)
    wx_a = (1 - wx_pos / ov_x).view((1,) * (2 + p_ndim) + (1, ov_x))
    wx_b = (wx_pos / ov_x).view((1,) * (2 + p_ndim) + (1, ov_x))

    # 1. Vertical blend for rows i >= 1 (matches upstream _blend(rows[i-1][j], tile, ov_y, -2))
    v = raw.clone()
    v_ov = raw[:-1, :, ..., tile_h - ov_y :, :] * wy_a
    v_ov.add_(raw[1:, :, ..., :ov_y, :] * wy_b)
    v[1:, :, ..., :ov_y, :] = v_ov
    del v_ov

    # 2. Horizontal blend for cols j >= 1 (reads unmodified raw[:, :-1], matching upstream)
    h_ov = raw[:, :-1, ..., :, tile_w - ov_x :] * wx_a
    h_ov.add_(v[:, 1:, ..., :, :ov_x] * wx_b)
    v[:, 1:, ..., :, :ov_x] = h_ov
    del h_ov, raw

    # 3. Assemble 4 contiguous regions into output [*prefix, out_h, out_w]
    output = v.new_empty((*prefix, out_h, out_w))
    mid_h = (n_rows - 1) * step_y
    mid_w = (n_cols - 1) * step_x
    p_axes = tuple(range(2, 2 + p_ndim))
    interior = v[:-1, :-1, ..., :step_y, :step_x].permute(*p_axes, 0, 2 + p_ndim, 1, 3 + p_ndim)
    output[..., :mid_h, :mid_w].copy_(interior.reshape(*prefix, mid_h, mid_w))
    right_axes = tuple(range(1, 1 + p_ndim))
    right = v[:-1, -1, ..., :step_y, :].permute(*right_axes, 0, 1 + p_ndim, 2 + p_ndim)
    output[..., :mid_h, mid_w:].copy_(right.reshape(*prefix, mid_h, tile_w))
    bottom = v[-1, :-1, ..., :, :step_x].permute(*right_axes, 1 + p_ndim, 0, 2 + p_ndim)
    output[..., mid_h:, :mid_w].copy_(bottom.reshape(*prefix, tile_h, mid_w))
    output[..., mid_h:, mid_w:].copy_(v[-1, -1])
    return output


def _vectorized_assemble_tiles(rows, y_overlap, x_overlap):
    """Bit-exact vectorized replacement for image_vae._assemble_tiles on uniform-overlap grids."""
    import torch

    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    if n_rows < 2 or n_cols < 2:
        return None
    if not y_overlap or not x_overlap:
        return None
    ov_y = y_overlap[0]
    ov_x = x_overlap[0]
    if ov_y <= 0 or ov_x <= 0:
        return None
    if any(v != ov_y for v in y_overlap) or any(v != ov_x for v in x_overlap):
        return None
    first = rows[0][0]
    shape = first.shape
    dtype = first.dtype
    device = first.device
    tile_h, tile_w = shape[-2], shape[-1]
    if ov_y >= tile_h or ov_x >= tile_w:
        return None
    if any(
        len(r) != n_cols or any(t.shape != shape or t.dtype != dtype or t.device != device for t in r)
        for r in rows
    ):
        return None

    raw = torch.stack([t for r in rows for t in r], dim=0)
    return _vectorized_assemble_stacked(raw, n_rows, n_cols, ov_y, ov_x)


def _pinned_host_nhwc(vae, shape):
    import torch

    pool = getattr(vae, "_h3_pinned_ring", None)
    if pool is None or pool[0] != shape:
        try:
            bufs = [torch.empty(shape, dtype=torch.uint8, pin_memory=True) for _ in range(_PINNED_RING_SLOTS)]
        except RuntimeError:
            return None
        pool = [shape, bufs, 0]
        vae._h3_pinned_ring = pool
    idx = pool[2]
    pool[2] = (idx + 1) % len(pool[1])
    return pool[1][idx]


def _pixel_stats_bf16(vae):
    import torch

    key = (vae.pixel_std.data_ptr(), vae.pixel_mean.data_ptr())
    cached = getattr(vae, "_h3_pixel_sm", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    s = [float(v) for v in vae.pixel_std.to(torch.bfloat16).reshape(3).tolist()]
    m = [float(v) for v in vae.pixel_mean.to(torch.bfloat16).reshape(3).tolist()]
    stats = (*s, *m)
    vae._h3_pixel_sm = (key, stats)
    return stats


def _try_fused_tiled_u8(m, vae, raw, group, aiv, scratch):
    """Unfold Pre-ViT + raw proj_out + 40-AIV fused patch blend directly to [1, H, W, 3] uint8."""
    import torch

    def _diag(msg):
        if os.environ.get("H3_VAE_DIAG", "0") != "0":
            seen = getattr(vae, "_h3_vae_tiled_diag_shapes", None)
            if seen is None:
                seen = set()
                vae._h3_vae_tiled_diag_shapes = seen
            key = (tuple(raw.shape), int(m._group_world(group)[0]))
            if key not in seen:
                seen.add(key)
                config.log(f"[VAE_DIAG][tiled] {msg}")

    # P0-R3-A FIX: Wrap ALL fused eligibility checks + _pixel_stats_bf16() + spec inside ONE consensus.
    world, rank = m._group_world(group)
    if world not in (1, 2):
        return None
    supported_gloo = False
    cpu_group = None
    if world == 2:
        from .dit_sync_and_refiner import _vote

        supported_gloo, cpu_group = _vae_vote_group(m, group)

    cfg = config.current()
    elig_ok = False
    elig_exc: BaseException | None = None
    grid_h = grid_w = tile_px = ov_y = ov_x = n_tiles = 0
    try:
        basic_ok = not (
            os.environ.get("H3_VAE_FUSED_BLEND", "1") == "0"
            or not callable(getattr(aiv, "vae_tiles_blend_to_nhwc_u8", None))
            or not vae.decoder_tiling
            or cfg.vae_npugraph
            or cfg.vae_op_opt < 2
            or raw.device.type != "npu"
            or raw.ndim != 5
            or raw.shape[0] != 1
            or raw.shape[2] != 1
            or vae.decoder.patch_size != m.MINIMAX_H3_IMAGE_VAE_RATIO
            or m.MINIMAX_H3_IMAGE_VAE_RATIO != 16
            or vae.decoder._forward_hooks
            or vae.decoder._forward_pre_hooks
        )
        if not basic_ok:
            _diag(
                f"skip basic blend_fn={callable(getattr(aiv, 'vae_tiles_blend_to_nhwc_u8', None))} "
                f"tiling={vae.decoder_tiling} npugraph={cfg.vae_npugraph} op_opt={cfg.vae_op_opt} "
                f"raw={tuple(raw.shape)} patch={vae.decoder.patch_size}"
            )
        else:
            conv = vae.post_quant_conv
            conv_ok = not (
                not isinstance(conv, m.nn.Conv2d)
                or conv.kernel_size != (1, 1)
                or conv.stride != (1, 1)
                or conv.padding != (0, 0)
                or conv.dilation != (1, 1)
                or conv.groups != 1
                or conv._forward_hooks
                or conv._forward_pre_hooks
            )
            if conv_ok:
                stats = _pixel_stats_bf16(vae)
                if stats != _IMAGENET_STATS_BF16:
                    _diag(f"skip pixel_stats={stats}")
                else:
                    spec = _uniform_tile_spec(m, vae, raw.shape[-2], raw.shape[-1])
                    if spec is None:
                        _diag(f"skip spec=None raw_hw={(raw.shape[-2], raw.shape[-1])}")
                    else:
                        grid_h, grid_w, tile_px, ov_y, ov_x, _, _ = spec
                        if ov_y != ov_x or (ov_y // 16) > 16:
                            _diag(f"skip ov={(ov_y, ov_x)}")
                        else:
                            n_tiles = grid_h * grid_w
                            if world == 2:
                                elig_ok = (
                                    supported_gloo
                                    and n_tiles >= 2
                                    and cfg.vae_rank0_only
                                    and _can_root_gather_tp2(m, group, scratch)
                                )
                            else:
                                elig_ok = True
    except BaseException as exc:  # noqa: BLE001
        elig_ok = False
        elig_exc = exc

    if world == 2:
        if not supported_gloo:
            if elig_exc is not None:
                raise elig_exc
            return None
        v_elig = _vote([int(elig_ok), int(elig_exc is None)], cpu_group)
        if not v_elig[1]:
            if elig_exc is not None:
                raise elig_exc
            raise _Tp2VaeAbort("TP2 fused VAE peer failed during eligibility/pixel_stats check")
        if not v_elig[0]:
            return None
    else:
        if elig_exc is not None:
            raise elig_exc
        if not elig_ok:
            return None

    tile_l = tile_px // 16
    step_l = (tile_px - ov_y) // 16
    out_h = (grid_h - 1) * (tile_px - ov_y) + tile_px
    out_w = (grid_w - 1) * (tile_px - ov_x) + tile_px
    has_dual_blend = hasattr(aiv, "vae_tiles_blend_to_nhwc_u8_dual")
    local_proj = None
    send_proj = None
    nhwc_npu = None
    remote_proj = None
    local_proj_c = None
    full_proj = None
    prep_ok = False
    prep_exc: BaseException | None = None
    # P0-06B FIX: Wrap local unfold, decode, dtype cast AND all P2P/output allocations inside ONE
    # symmetric error boundary BEFORE consensus vote; distinguish shape-ineligible (None) vs OOM/error (abort).
    try:
        all_nhwc = _unfold_latent_nhwc(raw, tile_l, step_l, step_l)
        my_nhwc = all_nhwc if world == 1 else all_nhwc[rank::2].contiguous()
        my_tiles = int(my_nhwc.shape[0])
        del all_nhwc
        local_proj = _decode_nhwc_chunks(m, vae, my_nhwc, max(1, cfg.vae_tile_batch), raw_proj=True)
        del my_nhwc
        if local_proj.dtype != torch.bfloat16 and local_proj.is_floating_point():
            local_proj = local_proj.to(torch.bfloat16)
        shape_ok = local_proj.dtype == torch.bfloat16 and tuple(local_proj.shape) == (my_tiles, tile_l * tile_l, 768)
        _diag(
            f"decoded world={world} rank={rank} grid={grid_h}x{grid_w} tile_px={tile_px} ov={ov_y} "
            f"my_tiles={my_tiles} tile_batch={cfg.vae_tile_batch} proj={tuple(local_proj.shape)}/{local_proj.dtype} ok={shape_ok}"
        )
        if shape_ok:
            if world == 2:
                if rank == 1:
                    send_proj = local_proj.contiguous()
                else:
                    nhwc_npu = torch.empty((1, out_h, out_w, 3), dtype=torch.uint8, device=raw.device)
                    remote_proj = local_proj.new_empty((n_tiles // 2, *local_proj.shape[1:]))
                    if has_dual_blend:
                        local_proj_c = local_proj.contiguous()
                    else:
                        full_proj = local_proj.new_empty((n_tiles, *local_proj.shape[1:]))
            else:
                nhwc_npu = torch.empty((1, out_h, out_w, 3), dtype=torch.uint8, device=raw.device)
                full_proj = local_proj.contiguous()
            prep_ok = True
    except BaseException as exc:  # noqa: BLE001
        prep_ok = False
        prep_exc = exc
        local_proj = send_proj = nhwc_npu = remote_proj = local_proj_c = full_proj = None

    if world == 2:
        from .dit_sync_and_refiner import _vote

        v_prep = _vote([int(prep_ok), int(prep_exc is None)], cpu_group)
        if not v_prep[0]:
            del send_proj, nhwc_npu, remote_proj, local_proj_c, full_proj, local_proj
            if not v_prep[1]:
                if prep_exc is not None:
                    raise prep_exc
                raise _Tp2VaeAbort("TP2 fused VAE peer failed during local decode/buffer prep")
            return None
        sync_box = _tp2_post_sync.get()
        if rank == 1:
            del local_proj
            m.dist.send(send_proj, dst=m.dist.get_global_rank(group, 0), group=group)
            del send_proj
            if sync_box is not None:
                sync_box[0] = cpu_group
            elif not bool(_vote([1], cpu_group)[0]):
                raise _Tp2VaeAbort("TP2 fused VAE Rank 0 failed during post-recv blend")
            raise _TilesSent
        m.dist.recv(remote_proj, src=m.dist.get_global_rank(group, 1), group=group)
        if sync_box is not None:
            sync_box[0] = cpu_group
            if has_dual_blend:
                aiv.vae_tiles_blend_to_nhwc_u8_dual(
                    local_proj_c, remote_proj, nhwc_npu.view(out_h, out_w, 3), grid_h, grid_w, tile_px, ov_y
                )
                del local_proj, local_proj_c, remote_proj
                return nhwc_npu
            full_proj[0::2] = local_proj
            full_proj[1::2] = remote_proj
            del local_proj, remote_proj
            aiv.vae_tiles_blend_to_nhwc_u8(full_proj, nhwc_npu.view(out_h, out_w, 3), grid_h, grid_w, tile_px, ov_y)
            del full_proj
            return nhwc_npu
        post_ok = 1
        post_exc: BaseException | None = None
        try:
            if has_dual_blend:
                aiv.vae_tiles_blend_to_nhwc_u8_dual(
                    local_proj_c, remote_proj, nhwc_npu.view(out_h, out_w, 3), grid_h, grid_w, tile_px, ov_y
                )
                del local_proj, local_proj_c, remote_proj
            else:
                full_proj[0::2] = local_proj
                full_proj[1::2] = remote_proj
                del local_proj, remote_proj
                aiv.vae_tiles_blend_to_nhwc_u8(full_proj, nhwc_npu.view(out_h, out_w, 3), grid_h, grid_w, tile_px, ov_y)
                del full_proj
        except BaseException as exc:  # noqa: BLE001
            post_ok = 0
            post_exc = exc
            nhwc_npu = None
        if not bool(_vote([int(post_ok)], cpu_group)[0]):
            if post_exc is not None:
                raise post_exc
            raise _Tp2VaeAbort("TP2 fused VAE peer failed during post-recv blend")
        return nhwc_npu
    else:
        if prep_exc is not None:
            del send_proj, nhwc_npu, remote_proj, local_proj_c, full_proj, local_proj
            raise prep_exc
        if not prep_ok:
            del send_proj, nhwc_npu, remote_proj, local_proj_c, full_proj, local_proj
            return None
        del local_proj

    aiv.vae_tiles_blend_to_nhwc_u8(full_proj, nhwc_npu.view(out_h, out_w, 3), grid_h, grid_w, tile_px, ov_y)
    del full_proj
    return nhwc_npu


def _finish_nhwc_u8(vae, nhwc_npu, scratch):
    if scratch.get("vae_return_npu_u8"):
        view = nhwc_npu.permute(0, 3, 1, 2)
        scratch["fast_u8_pixels"] = view
        return view
    host = _pinned_host_nhwc(vae, tuple(nhwc_npu.shape))
    if host is not None:
        host.copy_(nhwc_npu)
    else:
        host = nhwc_npu.cpu()
    del nhwc_npu
    # Expose as NCHW view on CPU so downstream .permute(0, 2, 3, 1).contiguous().cpu() is a 0-copy no-op.
    view = host.permute(0, 3, 1, 2)
    scratch["fast_u8_pixels"] = view
    return view


def _fast_aiv_decode_latent(m, vae, latent, group, aiv, scratch):
    """Decode latent and run 0-diff AscendC fused blend or vgather BF16 NCHW -> NHWC uint8 + pinned D2H."""
    import torch
    from .dit_sync_and_refiner import _vote

    if m._group_world(group)[0] > 1:
        supported_gloo, cpu_group = _vae_vote_group(m, group)
        raw = None
        prep_ok = 1
        prep_exc: BaseException | None = None
        # P0-01-A FIX: Wrap latent transfer/norm/contiguous + weight prep in consensus BEFORE broadcast.
        try:
            raw = latent.to(device=vae.device, dtype=torch.float32)
            raw = raw * vae.latents_std.to(raw.device) + vae.latents_mean.to(raw.device)
            raw = raw.contiguous()
            vae.prepare_decoder_weights(torch.bfloat16)
        except BaseException as exc:  # noqa: BLE001
            prep_ok = 0
            prep_exc = exc
            raw = None
        if supported_gloo:
            if not bool(_vote([int(prep_ok)], cpu_group)[0]):
                del raw
                if prep_exc is not None:
                    raise prep_exc
                raise _Tp2VaeAbort("TP2 VAE peer failed during latent/weight prep before broadcast")
        elif prep_exc is not None:
            raise prep_exc
        m.dist.broadcast(raw, src=m.dist.get_global_rank(group, 0), group=group)
    else:
        raw = latent.to(device=vae.device, dtype=torch.float32)
        raw = raw * vae.latents_std.to(raw.device) + vae.latents_mean.to(raw.device)
        vae.prepare_decoder_weights(torch.bfloat16)
    with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16):
        nhwc_fused = _try_fused_tiled_u8(m, vae, raw, group, aiv, scratch)
        if nhwc_fused is not None:
            return _finish_nhwc_u8(vae, nhwc_fused, scratch)
        if vae.decoder_tiling:
            decoded = vae._tiled(raw, vae._decode_tile, latent_in=True, group=group)
        else:
            decoded = vae._decode_tile(raw)
        decoded = decoded.squeeze(2)
    if (
        decoded.device.type == "npu"
        and decoded.dtype == torch.bfloat16
        and decoded.ndim == 4
        and decoded.shape[0] == 1
        and decoded.shape[1] == 3
        and decoded.is_contiguous()
        and (decoded.shape[2] * decoded.shape[3]) % 32 == 0
    ):
        _, _, h, w = decoded.shape
        nhwc_npu = torch.empty((1, h, w, 3), dtype=torch.uint8, device=decoded.device)
        s0, s1, s2, m0, m1, m2 = _pixel_stats_bf16(vae)
        aiv.bf16_nchw_to_nhwc_u8(decoded, nhwc_npu, s0, s1, s2, m0, m1, m2)
        del decoded
        return _finish_nhwc_u8(vae, nhwc_npu, scratch)
    with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16):
        pixels = decoded * vae.pixel_std.to(decoded.dtype) + vae.pixel_mean.to(decoded.dtype)
    return pixels.float().clamp_(0, 1)


def install(m, p):
    cls = m.MiniMaxH3ImageVAE

    def weights(orig):
        def prepare(self, dtype=m.torch.bfloat16):
            result = orig(self, dtype)
            if config.current().vae_bf16_nz and dtype == m.torch.bfloat16:
                _prepare_decoder_nz(self)
            return result

        return prepare

    def decode(orig):
        def run(self, latent, *, group=None, use_cuda_graph=False):
            cfg = config.current()
            if self.device.type != "npu":
                return orig(self, latent, group=group, use_cuda_graph=use_cuda_graph)
            if not cfg.vae_npugraph and getattr(self, "_h3_decode_runner", None) is not None:
                self._h3_decode_runner = self._h3_graph_key = None
            # Release DiT scratch buffers back to NPU allocator before tiled 4K VAE decode.
            scratch = config.scope.get()
            if scratch is not None:
                for k in (
                    "sp_res_alt",
                    "sp_rope",
                    "attn_out_bf16",
                    "dp_wave_ws",
                    "sp3_wave_ws",
                    "rs_full_f32",
                    "rs_half_f32",
                ):
                    scratch.pop(k, None)
            pipe = scratch.get("pipeline") if scratch is not None else None
            # P0-1 FIX: Negotiate AIV fast-path eligibility across TP2 ranks BEFORE branching so asymmetric
            # AIV loader fallback on one rank never causes [2] vs [1] collective mismatch!
            aiv = None
            use_fast_u8 = False
            fast_exc: BaseException | None = None
            try:
                aiv = get_aiv() if (cfg.aiv_kernels and cfg.vae_op_opt >= 2) else None
                use_fast_u8 = (
                    aiv is not None
                    and scratch is not None
                    and pipe is not None
                    and pipe.vae is self
                    and not use_cuda_graph
                    and latent.ndim == 5
                    and latent.shape[0] == 1
                    and self.pixel_std.numel() == 3
                    and self.pixel_mean.numel() == 3
                )
            except BaseException as exc:  # noqa: BLE001
                aiv = None
                use_fast_u8 = False
                fast_exc = exc

            world_dec, _ = m._group_world(group)
            tp2_supported_gloo = False
            tp2_cpu_group = None
            if world_dec == 2:
                from .dit_sync_and_refiner import _vote

                tp2_supported_gloo, tp2_cpu_group = _vae_vote_group(m, group)
                if tp2_supported_gloo:
                    v_fast = _vote([int(use_fast_u8), int(fast_exc is None)], tp2_cpu_group)
                    if not v_fast[1]:
                        if fast_exc is not None:
                            raise fast_exc
                        raise _Tp2VaeAbort("TP2 VAE peer failed during AIV fast-path eligibility check")
                    use_fast_u8 = bool(v_fast[0])
                elif fast_exc is not None:
                    raise fast_exc
            elif fast_exc is not None:
                raise fast_exc

            token = _ramps.set({} if cfg.vae_op_opt or cfg.vae_rank0_only else None)
            post_sync_box: list[Any] = [None]
            sync_tok = _tp2_post_sync.set(post_sync_box)
            try:
                if use_fast_u8:
                    with m.torch.inference_mode():
                        res = _fast_aiv_decode_latent(m, self, latent, group, aiv, scratch)
                elif (
                    not (use_cuda_graph and self.device.type == "cuda")
                    and world_dec > 1
                    and hasattr(self, "latents_std")
                    and hasattr(self, "latents_mean")
                ):
                    # P0-4 / P1-1 FIX: Guard non-AIV TP2 pre-broadcast prep AND restore upstream torch.inference_mode()!
                    from .dit_sync_and_refiner import _vote

                    with m.torch.inference_mode():
                        supported_gloo = tp2_supported_gloo if world_dec == 2 else False
                        cpu_group = tp2_cpu_group if world_dec == 2 else None
                        if world_dec != 2:
                            supported_gloo, cpu_group = _vae_vote_group(m, group)
                        raw = None
                        prep_ok = 1
                        prep_exc: BaseException | None = None
                        try:
                            raw = latent.to(device=self.device, dtype=m.torch.float32)
                            raw = raw * self.latents_std.to(raw.device) + self.latents_mean.to(raw.device)
                            raw = raw.contiguous()
                            self.prepare_decoder_weights(m.torch.bfloat16)
                        except BaseException as exc:  # noqa: BLE001
                            prep_ok = 0
                            prep_exc = exc
                            raw = None
                        if supported_gloo:
                            if not bool(_vote([int(prep_ok)], cpu_group)[0]):
                                del raw
                                if prep_exc is not None:
                                    raise prep_exc
                                raise _Tp2VaeAbort("TP2 VAE peer failed during non-AIV pre-broadcast latent prep")
                        elif prep_exc is not None:
                            del raw
                            raise prep_exc
                        m.dist.broadcast(raw, src=m.dist.get_global_rank(group, 0), group=group)
                        with m.torch.autocast(device_type=raw.device.type, dtype=m.torch.bfloat16):
                            if self.decoder_tiling:
                                decoded = self._tiled(raw, self._decode_tile, latent_in=True, group=group)
                            else:
                                decoded = self._decode_tile(raw)
                            decoded = decoded.squeeze(2)
                            pixels = decoded * self.pixel_std.to(decoded.dtype) + self.pixel_mean.to(decoded.dtype)
                        res = pixels.float().clamp_(0, 1)
                else:
                    res = orig(self, latent, group=group, use_cuda_graph=use_cuda_graph)
            except _TilesSent:
                r1_ok = 1
                r1_exc: BaseException | None = None
                dummy = None
                try:
                    dummy = m.torch.zeros(1, 3, 1, 1, dtype=m.torch.float32, device="cpu")
                    if scratch is not None and pipe is not None and pipe.vae is self:
                        scratch["non_output_pixels"] = dummy
                except BaseException as exc:  # noqa: BLE001
                    r1_ok = 0
                    r1_exc = exc
                    dummy = None
                sync_grp = post_sync_box[0]
                if sync_grp is not None:
                    from .dit_sync_and_refiner import _vote

                    if not bool(_vote([int(r1_ok)], sync_grp)[0]):
                        if r1_exc is not None:
                            raise r1_exc
                        raise _Tp2VaeAbort("TP2 VAE Rank 0 failed during post-recv assembly/output prep")
                elif r1_exc is not None:
                    raise r1_exc
                return dummy
            except BaseException:  # noqa: BLE001
                sync_grp = post_sync_box[0]
                if sync_grp is not None:
                    from .dit_sync_and_refiner import _vote

                    _vote([0], sync_grp)
                raise
            else:
                sync_grp = post_sync_box[0]
                if sync_grp is not None:
                    from .dit_sync_and_refiner import _vote

                    if not bool(_vote([1], sync_grp)[0]):
                        raise _Tp2VaeAbort("TP2 VAE Rank 1 failed during post-send dummy prep")
                return res
            finally:
                _tp2_post_sync.reset(sync_tok)
                _ramps.reset(token)
                if (
                    latent.numel() >= 1_000_000
                    and not getattr(self, "_h3_4k_flushed", False)
                    and hasattr(m.torch, "npu")
                ):
                    self._h3_4k_flushed = True
                    try:
                        m.torch.npu.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass

        return run

    def tiled(orig):
        def run(self, x, fn, *, latent_in, group=None):
            cfg = config.current()
            world, rank = m._group_world(group)
            supported_gloo = False
            cpu_group = None
            if world == 2:
                from .dit_sync_and_refiner import _vote

                supported_gloo, cpu_group = _vae_vote_group(m, group)

            # P0-2 FIX: Wrap secondary _tiled eligibility + _uniform_tile_spec inside unified TP2 consensus.
            elig_ok = False
            elig_exc: BaseException | None = None
            grid_h = grid_w = tile_px = ov_y = ov_x = 0
            try:
                if (
                    latent_in
                    and x.device.type == "npu"
                    and x.ndim == 5
                    and x.shape[0] == 1
                    and x.shape[2] == 1
                    and cfg.vae_op_opt >= 2
                    and not cfg.vae_npugraph
                    and getattr(fn, "__func__", None) is cls._decode_tile
                    and os.environ.get("H3_VAE_UNFOLD_TILES", "1") != "0"
                    and world in (1, 2)
                ):
                    conv = self.post_quant_conv
                    spec = _uniform_tile_spec(m, self, x.shape[-2], x.shape[-1])
                    if (
                        spec is not None
                        and isinstance(conv, m.nn.Conv2d)
                        and conv.kernel_size == (1, 1)
                        and conv.stride == (1, 1)
                        and conv.padding == (0, 0)
                        and conv.dilation == (1, 1)
                        and conv.groups == 1
                        and not conv._forward_hooks
                        and not conv._forward_pre_hooks
                    ):
                        grid_h, grid_w, tile_px, ov_y, ov_x, _, _ = spec
                        if grid_h >= 2 and grid_w >= 2 and ov_y > 0 and ov_x > 0:
                            if world == 2:
                                scratch = config.scope.get()
                                elig_ok = (
                                    supported_gloo
                                    and grid_h * grid_w >= 2
                                    and cfg.vae_rank0_only
                                    and _can_root_gather_tp2(m, group, scratch)
                                )
                            else:
                                elig_ok = True
            except BaseException as exc:  # noqa: BLE001
                elig_ok = False
                elig_exc = exc

            run_unfold_tp2 = False
            run_unfold_single = False
            if world == 2:
                if supported_gloo:
                    v_elig = _vote([int(elig_ok), int(elig_exc is None)], cpu_group)
                    if not v_elig[1]:
                        if elig_exc is not None:
                            raise elig_exc
                        raise _Tp2VaeAbort("TP2 tiled VAE peer failed during eligibility/spec check")
                    run_unfold_tp2 = bool(v_elig[0])
                elif elig_exc is not None:
                    raise elig_exc
            else:
                if elig_exc is not None:
                    raise elig_exc
                run_unfold_single = elig_ok

            if run_unfold_tp2:
                tile_l = tile_px // m.MINIMAX_H3_IMAGE_VAE_RATIO
                step_y_l = (tile_px - ov_y) // m.MINIMAX_H3_IMAGE_VAE_RATIO
                step_x_l = (tile_px - ov_x) // m.MINIMAX_H3_IMAGE_VAE_RATIO
                local_dec = send_dec = remote_dec = full_dec = None
                t_ok = 1
                t_exc: BaseException | None = None
                try:
                    all_nhwc = _unfold_latent_nhwc(x, tile_l, step_y_l, step_x_l)
                    my_nhwc = all_nhwc[rank::2].contiguous()
                    del all_nhwc
                    local_dec = _decode_nhwc_chunks(
                        m, self, my_nhwc, max(1, cfg.vae_tile_batch), raw_proj=False
                    ).unsqueeze(2)
                    del my_nhwc
                    if rank == 1:
                        send_dec = local_dec.contiguous()
                    else:
                        remote_dec = local_dec.new_empty((grid_h * grid_w // 2, *local_dec.shape[1:]))
                        full_dec = local_dec.new_empty((grid_h * grid_w, *local_dec.shape[1:]))
                except BaseException as exc:  # noqa: BLE001
                    t_ok = 0
                    t_exc = exc
                    local_dec = send_dec = remote_dec = full_dec = None
                if not bool(_vote([int(t_ok)], cpu_group)[0]):
                    del local_dec, send_dec, remote_dec, full_dec
                    if t_exc is not None:
                        raise t_exc
                    raise _Tp2VaeAbort("TP2 tiled VAE peer failed during decode/alloc before send/recv")
                sync_box = _tp2_post_sync.get()
                if rank == 1:
                    del local_dec
                    m.dist.send(send_dec, dst=m.dist.get_global_rank(group, 0), group=group)
                    del send_dec
                    if sync_box is not None:
                        sync_box[0] = cpu_group
                    elif not bool(_vote([1], cpu_group)[0]):
                        raise _Tp2VaeAbort("TP2 tiled VAE Rank 0 failed during post-recv assembly")
                    raise _TilesSent
                m.dist.recv(remote_dec, src=m.dist.get_global_rank(group, 1), group=group)
                if sync_box is not None:
                    sync_box[0] = cpu_group
                    full_dec[0::2] = local_dec
                    full_dec[1::2] = remote_dec
                    del local_dec, remote_dec
                    return _vectorized_assemble_stacked(full_dec, grid_h, grid_w, ov_y, ov_x).unsqueeze(0)
                out_img = None
                post_ok = 1
                post_exc: BaseException | None = None
                try:
                    full_dec[0::2] = local_dec
                    full_dec[1::2] = remote_dec
                    del local_dec, remote_dec
                    out_img = _vectorized_assemble_stacked(full_dec, grid_h, grid_w, ov_y, ov_x).unsqueeze(0)
                    del full_dec
                except BaseException as exc:  # noqa: BLE001
                    post_ok = 0
                    post_exc = exc
                    out_img = None
                    local_dec = remote_dec = full_dec = None
                if not bool(_vote([int(post_ok)], cpu_group)[0]):
                    del out_img
                    if post_exc is not None:
                        raise post_exc
                    raise _Tp2VaeAbort("TP2 tiled VAE peer failed during post-recv assembly")
                return out_img
            if run_unfold_single:
                tile_l = tile_px // m.MINIMAX_H3_IMAGE_VAE_RATIO
                step_y_l = (tile_px - ov_y) // m.MINIMAX_H3_IMAGE_VAE_RATIO
                step_x_l = (tile_px - ov_x) // m.MINIMAX_H3_IMAGE_VAE_RATIO
                all_nhwc = _unfold_latent_nhwc(x, tile_l, step_y_l, step_x_l)
                local_dec = _decode_nhwc_chunks(
                    m, self, all_nhwc, max(1, cfg.vae_tile_batch), raw_proj=False
                ).unsqueeze(2)
                del all_nhwc
                return _vectorized_assemble_stacked(local_dec, grid_h, grid_w, ov_y, ov_x).unsqueeze(0)
            if (
                latent_in
                and x.device.type == "npu"
                and (cfg.vae_tile_batch > 1 or cfg.vae_npugraph or cfg.vae_rank0_only)
            ):
                fn = _Batcher(self, fn, cfg)
            return orig(self, x, fn, latent_in=latent_in, group=group)

        return run

    def tiles(orig):
        def run(tiles, fn, group):
            if isinstance(fn, _Batcher) and fn.cfg.vae_rank0_only:
                gathered = _root_gather(m, tiles, fn, group)
                if gathered is not None:
                    return gathered
            return orig(tiles, fn, group)

        return run

    def blend(orig):
        def run(a, b, extent, dim):
            cache = _ramps.get()
            if cache is None:
                return orig(a, b, extent, dim)
            extent = min(a.shape[dim], b.shape[dim], extent)
            key = (extent, b.device, b.dtype)
            if key not in cache:
                positions = m.torch.arange(extent, device=b.device, dtype=b.dtype) / extent
                cache[key] = 1 - positions, positions
            shape = [1] * a.ndim
            shape[dim] = extent
            wa, wb = cache[key]
            result = a.narrow(dim, a.shape[dim] - extent, extent) * wa.view(shape)
            result.add_(b.narrow(dim, 0, extent) * wb.view(shape))
            if extent < b.shape[dim]:
                return m.torch.cat((result, b.narrow(dim, extent, b.shape[dim] - extent)), dim=dim)
            return result

        return run

    def ff(orig):
        def forward(self, x):
            if config.current().vae_op_opt < 2 or x.device.type != "npu":
                return orig(self, x)
            import torch_npu

            return self.w2(torch_npu.npu_swiglu(self.w1(x), dim=-1))

        return forward

    def norm(orig):
        def run(norm, x):
            layer = norm
            if config.current().vae_op_opt < 2 or x.device.type != "npu":
                return orig(layer, x)
            import torch_npu

            with m.torch.autocast("npu", enabled=False):
                w = layer.weight
                if w is None:
                    w = getattr(layer, "_h3_ones", None)
                    if w is None or w.device != x.device or w.numel() != x.shape[-1]:
                        layer._h3_ones = w = m.torch.ones(x.shape[-1], device=x.device, dtype=m.torch.float32)
                return torch_npu.npu_rms_norm(x.float(), w.float(), epsilon=layer.eps)[0].to(x.dtype)

        return run

    def rope(orig):
        def run(t, cos, sin):
            if config.current().vae_op_opt < 2 or t.device.type != "npu":
                return orig(t, cos, sin)
            import torch_npu

            r = cos.shape[-1]
            c = cos if cos.dtype == t.dtype else cos.to(t.dtype)
            s = sin if sin.dtype == t.dtype else sin.to(t.dtype)
            rotated = torch_npu.npu_rotary_mul(t[..., :r], c, s)
            return m.torch.cat((rotated, t[..., r:]), dim=-1)

        return run

    def attn_forward(orig):
        def forward(self, x, rope):
            cfg = config.current()
            if (
                cfg.vae_op_opt < 2
                or not cfg.vae_fa_bsnd
                or x.device.type != "npu"
                or getattr(self, "_h3_fa_bsnd_disabled", False)
            ):
                return orig(self, x, rope)
            import torch_npu

            run_fa = _make_vae_fa_runner(torch_npu)
            if run_fa is None:
                self._h3_fa_bsnd_disabled = True
                return orig(self, x, rope)
            batch, seq, _ = x.shape
            qkv = self.to_qkv(x).view(batch, seq, self.heads, 3 * self.dim_head)
            q, k, v = m.torch.chunk(qkv, 3, dim=-1)
            q = m._apply_rope(m._fp32_norm(self.norm_q, q), *rope).contiguous()
            k = m._apply_rope(m._fp32_norm(self.norm_k, k), *rope).contiguous()
            v = v.contiguous()
            try:
                out = run_fa(q, k, v, self.heads, float(self.dim_head**-0.5))
                return self.to_out(out.reshape(batch, seq, -1))
            except (AttributeError, TypeError, NotImplementedError, RuntimeError, ValueError) as exc:
                if config.STRICT:
                    raise
                self._h3_fa_bsnd_disabled = True
                config.log(f"VAE FA_BSND unavailable, falling back to SDPA: {exc}")
                return orig(self, x, rope)

        return forward

    def decode_tile(orig):
        def run(self, z):
            conv = self.post_quant_conv
            if (
                config.current().vae_op_opt < 2
                or z.device.type != "npu"
                or not isinstance(conv, m.nn.Conv2d)
                or conv.kernel_size != (1, 1)
                or conv.stride != (1, 1)
                or conv.padding != (0, 0)
                or conv.dilation != (1, 1)
                or conv.groups != 1
                or conv._forward_hooks
                or conv._forward_pre_hooks
            ):
                return orig(self, z)
            x = z.squeeze(2)
            w = conv.weight
            b = conv.bias
            x_nhwc = x.permute(0, 2, 3, 1)
            if x_nhwc.dtype != w.dtype:
                x_nhwc = x_nhwc.to(w.dtype)
            b_cast = None if b is None else (b if b.dtype == w.dtype else b.to(w.dtype))
            y_nhwc = m.F.linear(x_nhwc, w.view(w.shape[0], w.shape[1]), b_cast)
            self.decoder._h3_nhwc_input = True
            try:
                return self.decoder(y_nhwc).unsqueeze(2)
            finally:
                self.decoder._h3_nhwc_input = False

        return run

    def assemble(orig):
        def run(rows, y_overlap, x_overlap):
            if config.current().vae_op_opt and rows and rows[0]:
                out = _vectorized_assemble_tiles(rows, y_overlap, x_overlap)
                if out is not None:
                    return out
            return orig(rows, y_overlap, x_overlap)

        return run

    p.wrap(cls, "prepare_decoder_weights", weights)
    p.wrap(cls, "decode_latent", decode)
    p.wrap(cls, "_decode_tile", decode_tile)
    p.wrap(cls, "_tiled", tiled)
    p.wrap(m, "_run_tiles", tiles)
    p.wrap(m, "_blend", blend)
    p.wrap(m, "_assemble_tiles", assemble)
    p.wrap(m._ViT2dDecoder, "forward", lambda orig: _decoder_forward(m, orig))
    if hasattr(m, "_Attention"):
        p.wrap(m._Attention, "forward", attn_forward)
    p.wrap(m._FeedForward, "forward", ff)
    p.wrap(m, "_fp32_norm", norm)
    p.wrap(m, "_apply_rope", rope)


def pipeline_outputs(m, p):
    # Let the released pipeline/profiler finish normally on both ranks. Only
    # the exact sentinel returned after a rank-1 send or AIV u8 fast-path bypasses re-quantization.
    def quantize(orig):
        def run(pixels):
            scratch = config.scope.get()
            if scratch is not None and scratch.get("non_output_pixels") is pixels:
                image = pixels.to(m.torch.uint8)
                scratch["non_output_pixels"] = image
                return image
            if scratch is not None and scratch.get("fast_u8_pixels") is pixels:
                return pixels
            if (
                config.current().vae_op_opt >= 2
                and pixels.device.type == "npu"
                and pixels.dtype == m.torch.float32
                and pixels.ndim == 4
                and pixels.shape[1] == 3
                and pixels.is_contiguous()
            ):
                from vllm.triton_utils import HAS_TRITON

                if HAS_TRITON:
                    from . import _triton as kernels
                    from .npu_triton_kernels import _try

                    def _triton_quant():
                        out_u8 = m.torch.empty(pixels.shape, dtype=m.torch.uint8, device=pixels.device)
                        kernels._nchw_f32_to_nchw_u8_p40[(40,)](
                            pixels,
                            out_u8,
                            pixels.numel(),
                            BLOCK=4096,
                            PROGS=40,
                            num_stages=1,
                        )
                        return out_u8.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)

                    return _try(("vae_quantize_u8_p40",), _triton_quant, lambda: orig(pixels))
            return orig(pixels)

        return run

    def resize(orig):
        def run(images, width, height):
            scratch = config.scope.get()
            if scratch is not None and scratch.get("non_output_pixels") is images:
                return images
            return orig(images, width, height)

        return run

    p.wrap(m, "minimax_h3_quantize_image", quantize)
    p.wrap(m, "minimax_h3_resize_image_output", resize)
