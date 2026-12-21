"""Exact timestep projections and request-local text refinement for H3."""

import os
import weakref
from contextvars import ContextVar
from hashlib import blake2b
from itertools import pairwise

from . import config
from .runtime import scratch_tensor

_refiner = ContextVar("h3_refiner_key", default=None)
_MAX_HOST_KEYS = 64
_MAX_ADALN_STACKS = 12


def _cpu_group():
    import torch.distributed as dist
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

    if get_tensor_model_parallel_world_size() == 1:
        return True, None
    group = getattr(get_tp_group(), "cpu_group", None)
    return group is not None and dist.get_backend(group) == "gloo", group


def _vote(flags, group):
    if group is None:
        return flags
    import torch
    import torch.distributed as dist

    vote = torch.tensor(flags, dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return vote.tolist()


def _leaf_signature(cache, module):
    from torch.nn.modules import module as hooks

    if (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or module._forward_hooks
        or module._forward_pre_hooks
    ):
        return None
    try:
        if (
            module._modules
            or module._buffers
            or hasattr(module, "lora_a_stacked")
            or hasattr(module, "lora_b_stacked")
        ):
            return None if cache._has_forward_hooks(module) else cache._signature(module)
        # A plain ColumnParallelLinear has only weight and bias. Validate the
        # live slots too: a new Parameter can have exactly the old version.
        state = tuple(
            (name, id(t), t.data_ptr(), t._version, tuple(t.shape), t.dtype, t.device)
            for name, t in module._parameters.items()
            if t is not None
        )
        fingerprint = (
            id(module),
            id(getattr(module, "quant_method", None)),
            getattr(module, "_diffusion_lora_active_slices", None),
            *state,
        )
        previous = cache._fast_sig_cache.get(id(module))
        if previous != fingerprint:
            cache._fast_sig_cache[id(module)] = fingerprint
            return fingerprint
        return previous
    except RuntimeError:
        return None


def _has_hooks_recursive(module):
    return any(child._forward_hooks or child._forward_pre_hooks for child in module.modules())


def _time_embedder_signature(cache, model):
    from torch.nn.modules import module as hooks

    te = getattr(model, "time_embedder", None)
    if te is None or hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return None
    if cache is not None and hasattr(cache, "_has_forward_hooks"):
        if cache._has_forward_hooks(te):
            return None
    elif _has_hooks_recursive(te):
        return None
    try:
        tensors = []
        for child_name, child in te.named_modules():
            if hasattr(child, "lora_a_stacked") or hasattr(child, "lora_b_stacked"):
                return None
            for pname, p in child._parameters.items():
                if p is not None:
                    tensors.append((f"{child_name}.{pname}", id(p), p.data_ptr(), p._version, tuple(p.shape), p.dtype, p.device))
            for bname, b in child._buffers.items():
                if b is not None:
                    tensors.append((f"{child_name}.{bname}", id(b), b.data_ptr(), b._version, tuple(b.shape), b.dtype, b.device))
        return (id(te), tuple(tensors))
    except RuntimeError:
        return None


def _resolve_host_timesteps(scratch, unique_timesteps):
    if scratch is None:
        return None
    ref = scratch.get("host_timestep_ref")
    if (
        isinstance(ref, tuple)
        and len(ref) == 2
        and ref[0] is unique_timesteps
        and isinstance(ref[1], tuple)
        and len(ref[1]) == int(unique_timesteps.numel())
    ):
        return ref[1]
    ht = scratch.get("host_timestep")
    if isinstance(ht, tuple) and len(ht) == int(unique_timesteps.numel()):
        return ht
    return None


def _time_embed_cache_key(model, unique_timesteps, scratch):
    if (
        unique_timesteps is None
        or os.environ.get("H3_TIME_EMBED_CACHE", "1") == "0"
        or getattr(model, "controlnet", None) is not None
        or unique_timesteps.device.type != "npu"
    ):
        return None
    host_t = _resolve_host_timesteps(scratch, unique_timesteps)
    if host_t is None:
        return None
    te_sig = _time_embedder_signature(getattr(model, "adaln_cache", None), model)
    if te_sig is None:
        return None
    return (
        host_t,
        unique_timesteps.dtype,
        tuple(unique_timesteps.shape),
        unique_timesteps.device.type,
        getattr(unique_timesteps.device, "index", None),
        te_sig,
    )


def _store_time_embed_cache(model, key, emb):
    if key is None:
        return
    te_cache = getattr(model, "_h3_te_out_cache", None)
    if te_cache is None:
        te_cache = {}
        model._h3_te_out_cache = te_cache
    if len(te_cache) >= _MAX_HOST_KEYS:
        te_cache.pop(next(iter(te_cache)), None)
    te_cache[key] = emb.detach().clone()


def _maybe_publish_adaln_stack(cache, model, embedding, settings):
    if os.environ.get("H3_ADALN_STACK_CACHE", "1") == "0":
        return
    scratch = config.scope.get()
    if scratch is None:
        return
    import torch

    blocks_mod = getattr(model, "blocks", None)
    if blocks_mod is None:
        return
    blocks = tuple(torch.nn.ModuleList.__iter__(blocks_mod))
    if len(blocks) != 50:
        return
    plan = cache._h3_plan
    block_entries = []
    block_sigs = []
    for blk in blocks:
        proj = getattr(blk, "adaln_proj", None)
        if proj is None:
            return
        name = getattr(proj, "_cache_name", None)
        item = plan.get(name) if name is not None else None
        if item is None or not item[2]:
            return
        key, sig, _ = item
        entry = cache._entries.get(key)
        if entry is None or entry[0] != sig:
            return
        block_entries.append((proj, entry[1]))
        block_sigs.append(sig)

    stack_key = (cache._key, settings, tuple(block_sigs))
    stacks = getattr(cache, "_h3_adaln_stacks", None)
    if stacks is None:
        stacks = {}
        cache._h3_adaln_stacks = stacks
    stacked = stacks.get(stack_key)
    if stacked is None:
        views = []
        for proj, raw in block_entries:
            m_t = raw.shape[0]
            views.append(raw.view(m_t * proj.modality_num, proj.expand_ratio, proj.hidden_size).transpose(0, 1))
        with torch.inference_mode(False), torch.no_grad():
            stacked = torch.stack(views, dim=0).contiguous()
        if len(stacks) >= _MAX_ADALN_STACKS:
            stacks.pop(next(iter(stacks)), None)
        stacked._h3_adaln_stack_key = object()
        stacked._h3_adaln_base_ver = None if stacked.is_inference() else stacked._version
        stacks[stack_key] = stacked
    elif not hasattr(stacked, "_h3_adaln_stack_key"):
        stacked._h3_adaln_stack_key = object()
        stacked._h3_adaln_base_ver = None if stacked.is_inference() else stacked._version
    scratch["adaln_stack_cached"] = stacked
    scratch["adaln_stack_key"] = (id(embedding), cache._key)


def _plan(cache, embedding):
    supported, group = _cpu_group()
    if not supported or cache._key is None:
        return
    model = cache._h3_model()
    if model is None:
        return
    from torch.nn.modules import module as hooks

    # A user hook can mutate a later leaf during this forward. In that case
    # both ranks must use the individual projection vote at the call site.
    scratch = config.scope.get()
    check = ("adaln_no_hooks", id(model))
    if scratch is None or check not in scratch:
        clean = not any(child._forward_hooks or child._forward_pre_hooks for child in model.modules())
        if scratch is not None:
            scratch[check] = clean
    else:
        clean = scratch[check]
    clean = clean and not hooks._global_forward_hooks and not hooks._global_forward_pre_hooks
    settings = cache._numerical_settings(embedding.device.type)
    plan, flags = {}, [int(clean)]
    for name, proj in cache._h3_leaves.items():
        key = cache._key, name, settings
        signature = _leaf_signature(cache, proj.linear)
        entry = cache._entries.get(key)
        flags.append(int(signature is not None and entry is not None and entry[0] == signature))
        plan[name] = (key, signature)
    votes = _vote(flags, group)
    if group is not None:
        cache._h3_gloo_votes = getattr(cache, "_h3_gloo_votes", 0) + 1
    if votes[0]:
        cache._h3_plan = {name: (*pair, hit) for (name, pair), hit in zip(plan.items(), votes[1:], strict=True)}
        _maybe_publish_adaln_stack(cache, model, embedding, settings)


def prime_host_adaln_cache(model, pipeline):
    """Pre-bind host timestep keys and pre-stacked [50,6,3,5376] AdaLN tensors once after startup priming."""
    if os.environ.get("H3_ADALN_HOST_KEY", "1") == "0" and os.environ.get("H3_ADALN_STACK_CACHE", "1") == "0":
        return
    cache = getattr(model, "adaln_cache", None)
    if (
        cache is None
        or getattr(cache, "_h3_host_primed", False)
        or getattr(pipeline, "_h3_prime_pending", False)
        or not hasattr(cache, "_h3_leaves")
        or len(getattr(cache, "_entries", ())) < 50
        or getattr(pipeline, "pdd_sigmas", None) is None
        or getattr(pipeline, "device", None) is None
        or pipeline.device.type != "npu"
    ):
        return
    import torch
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import (
        minimax_h3_image_run_sigmas,
    )

    scratch = config.scope.get()
    if scratch is None:
        return
    prev_ht = scratch.get("host_timestep")
    prev_st = scratch.get("adaln_stack_cached")
    prev_sk = scratch.get("adaln_stack_key")
    try:
        with torch.no_grad():
            for sigma in minimax_h3_image_run_sigmas(pipeline.pdd_sigmas)[:-1]:
                t_val = float(1.0 - sigma)
                t_dev = torch.tensor([t_val], dtype=torch.float32, device=pipeline.device)
                emb = model.time_embedder(t_dev)
                scratch["host_timestep"] = (t_val,)
                te_k = _time_embed_cache_key(model, t_dev, scratch)
                _store_time_embed_cache(model, te_k, emb)
                cache.prepare(emb)
                if os.environ.get("H3_V50_R110_STATS_CACHE", "1") != "0":
                    st_cached = scratch.get("adaln_stack_cached")
                    blocks_mod = getattr(model, "blocks", None)
                    if st_cached is not None and blocks_mod is not None:
                        try:
                            from .dit_sp_mod import _r110_adaln_xmod_stats

                            _r110_adaln_xmod_stats(
                                tuple(torch.nn.ModuleList.__iter__(blocks_mod)),
                                st_cached,
                            )
                        except Exception:
                            pass
        cache._h3_host_primed = True
    finally:
        if prev_ht is None:
            scratch.pop("host_timestep", None)
        else:
            scratch["host_timestep"] = prev_ht
        if prev_st is None:
            scratch.pop("adaln_stack_cached", None)
        else:
            scratch["adaln_stack_cached"] = prev_st
        if prev_sk is None:
            scratch.pop("adaln_stack_key", None)
        else:
            scratch["adaln_stack_key"] = prev_sk


def projections(m, p):
    cls = m.ExactProjectionCache

    def clear_wrap(orig):
        def reset(self):
            orig(self)
            host_map = getattr(self, "_h3_host_key_map", None)
            if host_map is not None:
                host_map.clear()
            stacks = getattr(self, "_h3_adaln_stacks", None)
            if stacks is not None:
                stacks.clear()
            model_ref = getattr(self, "_h3_model", None)
            model_obj = model_ref() if callable(model_ref) else None
            if model_obj is not None:
                te_cache = getattr(model_obj, "_h3_te_out_cache", None)
                if te_cache is not None:
                    te_cache.clear()
                blocks_mod = getattr(model_obj, "blocks", None)
                if blocks_mod is not None and len(blocks_mod) > 0:
                    xmod_cache = getattr(blocks_mod[0], "_h3_r110_xmod_cache", None)
                    if isinstance(xmod_cache, dict):
                        xmod_cache.clear()
            self._h3_host_primed = False

        return reset

    def prepare(orig):
        def begin(self, embedding):
            scratch = config.scope.get()
            if scratch is not None:
                scratch.pop("adaln_stack_cached", None)
                scratch.pop("adaln_stack_key", None)
            used_host_key = False
            hkey = None
            if (
                os.environ.get("H3_ADALN_HOST_KEY", "1") != "0"
                and config.current().gloo_vote
                and hasattr(self, "_h3_leaves")
                and hasattr(self, "_h3_model")
                and embedding.device.type == "npu"
                and self.max_bytes > 0
                and not m.torch.is_grad_enabled()
                and not m.torch.compiler.is_compiling()
                and getattr(self, "sidecar", None) is None
                and scratch is not None
            ):
                host_t = scratch.get("host_timestep")
                if isinstance(host_t, tuple) and len(host_t) == int(embedding.shape[0]):
                    model = self._h3_model()
                    if model is not None and getattr(model, "controlnet", None) is None:
                        te_sig = _time_embedder_signature(self, model)
                        if te_sig is not None:
                            settings = self._numerical_settings(embedding.device.type)
                            hkey = (
                                host_t,
                                embedding.dtype,
                                tuple(embedding.shape),
                                embedding.device.type,
                                getattr(embedding.device, "index", None),
                                te_sig,
                                settings,
                            )
                            host_map = getattr(self, "_h3_host_key_map", None)
                            if host_map is not None and hkey in host_map:
                                self._key = host_map[hkey]
                                self._input = weakref.ref(embedding)
                                if hasattr(self, "_sidecar_plan"):
                                    self._sidecar_plan = None
                                used_host_key = True
            if not used_host_key:
                orig(self, embedding)
                if hkey is not None and self._key is not None:
                    host_map = getattr(self, "_h3_host_key_map", None)
                    if host_map is None:
                        host_map = {}
                        self._h3_host_key_map = host_map
                    if len(host_map) >= _MAX_HOST_KEYS:
                        host_map.pop(next(iter(host_map)), None)
                    host_map[hkey] = self._key
            self._h3_plan = {}
            if config.current().gloo_vote and hasattr(self, "_h3_leaves") and embedding.device.type == "npu":
                if not hasattr(self, "_fast_sig_cache"):
                    self._fast_sig_cache = {}
                _plan(self, embedding)

        return begin

    def project(orig):
        def run(self, name, module, embedding, compute):
            if (
                not config.current().gloo_vote
                or embedding.device.type != "npu"
                or not hasattr(self, "_h3_leaves")
                or self._key is None
                or self._input is None
                or self._input() is not embedding
                or m.torch.is_grad_enabled()
                or m.torch.compiler.is_compiling()
            ):
                return orig(self, name, module, embedding, compute)
            plan = self._h3_plan.get(name)
            if plan is None:
                supported, group = _cpu_group()
                if not supported:
                    return orig(self, name, module, embedding, compute)
                key = self._key, name, self._numerical_settings(embedding.device.type)
                signature = _leaf_signature(self, module)
                entry = self._entries.get(key)
                (hit,) = _vote(
                    [int(signature is not None and entry is not None and entry[0] == signature)], group
                )
                if group is not None:
                    self._h3_gloo_votes = getattr(self, "_h3_gloo_votes", 0) + 1
            else:
                key, signature, hit = plan
            if hit:
                self.hits += 1
                return self._entries[key][1]
            self.misses += 1
            value = None
            if getattr(self, "sidecar", None) is not None and signature is not None:
                from vllm.distributed import get_tensor_model_parallel_world_size

                if get_tensor_model_parallel_world_size() == 1:
                    value = self._lookup_precomputed(name, embedding, signature)
            if value is None:
                value = compute()
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= old[2]
            size = value.numel() * value.element_size()
            if signature is not None and self._bytes + size <= self.max_bytes:
                self._entries[key] = (signature, value.detach().clone(), size)
                self._bytes += size
            return value

        return run

    p.wrap(cls, "clear", clear_wrap)
    p.wrap(cls, "prepare", prepare)
    p.wrap(cls, "project", project)


def branch(m, p):
    def construct(orig):
        def init(self, **kwargs):
            orig(self, **kwargs)
            self._h3_pure_t2i = (
                bool(self.update_mask.numel() == 0 or self.update_mask.all().item())
                and self.audio_pos.numel() == 0
                and getattr(self, "locked_audio_rows", None) is None
            )
            self._h3_zero_inv = None
            if config.scope.get() is None or not config.current().refiner_cache or self.device.type != "npu":
                return
            # The runner may create inference tensors without a version.
            # Own tracked copies of these two immutable per-branch inputs.
            with m.torch.inference_mode(False), m.torch.no_grad():
                text = self.static_kwargs["prompt_embeds"]
                cu = self.static_kwargs["refiner_packed_seq_params"]["cu_seqlens_q"]
                if text.is_inference():
                    self.static_kwargs["prompt_embeds"] = self.text_embeddings_dev = text.clone()
                if cu.is_inference():
                    self.static_kwargs["refiner_packed_seq_params"]["cu_seqlens_q"] = cu.clone()

        return init

    def forward_kwargs(orig):
        def build(
            self,
            *,
            video_rows,
            audio_rows,
            t_video,
            t_audio,
            imgvid_cond_timestep,
            audio_ref_cond_timestep,
            video_target_timesteps=None,
            audio_target_timesteps=None,
        ):
            scratch = config.scope.get()
            if (
                scratch is not None
                and config.current().opt_level
                and self.device.type == "npu"
                and getattr(self, "_h3_pure_t2i", False)
                and video_target_timesteps is None
                and audio_target_timesteps is None
                and audio_rows.shape[0] == 0
            ):
                # Pure T2I: every packed row shares t_video, eliminating 4x boolean-index
                # and 1x torch.unique device->host synchronization stalls per denoise step.
                x = self.x_base.clone()
                x[0].index_copy_(0, self.img_pos_dev, video_rows)
                if self._h3_zero_inv is None or self._h3_zero_inv.shape != (self.seq_len,):
                    self._h3_zero_inv = m.torch.zeros(self.seq_len, dtype=m.torch.int64, device=self.device)
                t_f = float(t_video)
                unique_timesteps = m.torch.tensor([t_f], dtype=m.torch.float32, device=self.device)
                scratch["host_timestep_ref"] = (unique_timesteps, (t_f,))
                return {
                    **self.static_kwargs,
                    "x": x,
                    "audio_x": self.audio_x_base,
                    "unique_timesteps": unique_timesteps,
                    "inverse_indices": self._h3_zero_inv,
                }
            return orig(
                self,
                video_rows=video_rows,
                audio_rows=audio_rows,
                t_video=t_video,
                t_audio=t_audio,
                imgvid_cond_timestep=imgvid_cond_timestep,
                audio_ref_cond_timestep=audio_ref_cond_timestep,
                video_target_timesteps=video_target_timesteps,
                audio_target_timesteps=audio_target_timesteps,
            )

        return build

    def rope(orig):
        def prepare(self, model):
            cfg = config.current()
            if config.scope.get() is not None and cfg.opt_level and not cfg.rope_cache:
                return
            orig(self, model)
            scratch = config.scope.get()
            if scratch is not None:
                scratch["branch_rope"] = self.static_kwargs.get("rope_table")

        return prepare

    p.wrap(m.MiniMaxH3DenoiseBranch, "__init__", construct)
    p.wrap(m.MiniMaxH3DenoiseBranch, "forward_kwargs", forward_kwargs)
    p.wrap(m.MiniMaxH3DenoiseBranch, "prepare_rope_table", rope)


def _vpp_local_signature(vpp):
    """Return a versioned fingerprint if video_patch_proj is eligible for lossless FP32 replication."""
    import torch
    from torch.nn.modules import module as hooks

    if (
        vpp is None
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or vpp._forward_hooks
        or vpp._forward_pre_hooks
        or hasattr(vpp, "lora_a_stacked")
        or hasattr(vpp, "lora_b_stacked")
        or getattr(vpp, "_diffusion_lora_active_slices", None)
        or not getattr(vpp, "gather_output", False)
        or getattr(vpp, "skip_bias_add", False)
        or type(getattr(vpp, "quant_method", None)).__name__ not in ("NoneType", "UnquantizedLinearMethod")
    ):
        return None
    w = getattr(vpp, "weight", None)
    if w is None or w.dtype != torch.float32 or w.device.type != "npu" or w.ndim != 2:
        return None
    b = getattr(vpp, "bias", None)
    if b is not None and (b.dtype != torch.float32 or b.device != w.device or b.ndim != 1):
        return None
    w_ver = None if w.is_inference() else w._version
    b_sig = (
        None
        if b is None
        else (id(b), b.data_ptr(), None if b.is_inference() else b._version, int(b.shape[0]), b.dtype, b.device)
    )
    return (id(vpp), id(w), w.data_ptr(), w_ver, tuple(w.shape), w.dtype, w.device, b_sig)


def _get_replicated_vpp_fp32(vpp, sig):
    """Lazily replicate tiny 2.06 MB lossless FP32 video_patch_proj across TP2 to eliminate 1.38 GiB AllGather."""
    import torch.distributed as dist
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

    cached = getattr(vpp, "_h3_replicated_fp32", None)
    local_hit = cached is not None and cached[0] == sig
    tp_world = get_tensor_model_parallel_world_size()
    if tp_world > 1 and dist.is_initialized():
        supported_gloo, cpu_group = _cpu_group()
        all_hit = bool(_vote([int(local_hit)], cpu_group)[0]) if supported_gloo and cpu_group is not None else False
    else:
        all_hit = local_hit
    if all_hit and cached is not None:
        return cached[1], cached[2]

    w_shard = vpp.weight.detach()
    if w_shard.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(w_shard) != 2:
            w_shard = torch_npu.npu_format_cast(w_shard, 2)
    w_shard = w_shard.contiguous()
    b_shard = vpp.bias.detach().contiguous() if vpp.bias is not None else None
    if tp_world <= 1 or not dist.is_initialized():
        w_full, b_full = w_shard, b_shard
    else:
        tp_group = get_tp_group().device_group
        w_full = w_shard.new_empty((tp_world * w_shard.shape[0], w_shard.shape[1]))
        dist.all_gather_into_tensor(w_full, w_shard, group=tp_group)
        if b_shard is None:
            b_full = None
        elif b_shard.shape[0] == w_full.shape[0]:
            b_full = b_shard
        else:
            b_full = b_shard.new_empty((tp_world * b_shard.shape[0],))
            dist.all_gather_into_tensor(b_full, b_shard, group=tp_group)
    vpp._h3_replicated_fp32 = (sig, w_full, b_full)
    return w_full, b_full


def transformer(m, p):
    def embed(orig):
        def run(self, **kw):
            scratch = config.scope.get()
            if (
                scratch is None
                or not config.current().refiner_cache
                or kw["device"].type != "npu"
                or m.torch.is_grad_enabled()
                or m.torch.compiler.is_compiling()
            ):
                return orig(self, **kw)
            text, cu = kw["text_embeddings_selected"], kw["refiner_cu_seqlens"]
            supported, group = _cpu_group()
            if not supported:
                return orig(self, **kw)
            # The branch constructor owns versioned inputs. For other callers
            # every rank must still agree before a refiner's TP calls are elided.
            from torch.nn.modules import module as hooks

            leaves = (self.condition_proj, self.token_refiner)
            clean = (
                not text.is_inference()
                and not cu.is_inference()
                and not hooks._global_forward_hooks
                and not hooks._global_forward_pre_hooks
                and all(
                    not child._forward_hooks
                    and not child._forward_pre_hooks
                    and not hasattr(child, "lora_a_stacked")
                    for root in leaves
                    for child in root.modules()
                )
            )
            if not clean:
                _vote([0, 0, 0], group)
                scratch.pop("refined_text", None)
                return orig(self, **kw)
            cu_key = (id(cu), cu._version)
            stored = scratch.get("refiner_cu")
            if stored is None or stored[:2] != cu_key:
                digest = blake2b(cu.detach().cpu().contiguous().numpy().tobytes(), digest_size=16).digest()
                scratch["refiner_cu"] = (*cu_key, digest, cu)
            else:
                digest = stored[2]
            key = (
                id(self),
                text.data_ptr(),
                tuple(text.shape),
                tuple(text.stride()),
                text._version,
                text.dtype,
                text.device,
                digest,
                kw["refiner_max_seqlen"],
                kw.get("num_requests", 1),
            )
            state = tuple(
                (id(t), t.data_ptr(), None if t.is_inference() else t._version)
                for root in leaves
                for t in (*root.parameters(), *root.buffers())
            )
            key += (state,)
            previous = scratch.get("refined_text")
            local_hit = previous is not None and previous[0] == key and previous[1] is text

            want_local_vpp = os.environ.get("H3_LOCAL_PATCH_PROJ", "1") != "0"
            vpp_sig = _vpp_local_signature(getattr(self, "video_patch_proj", None)) if want_local_vpp else None
            te_key = _time_embed_cache_key(self, kw.get("unique_timesteps"), scratch)
            te_cache = getattr(self, "_h3_te_out_cache", None) if te_key is not None else None
            te_cached = te_cache.get(te_key) if te_cache is not None else None
            hit, use_local_vpp, te_hit = _vote(
                [int(local_hit), int(vpp_sig is not None), int(te_cached is not None)], group
            )

            fast_spec = scratch.get("fast_embed_spec")
            if (
                use_local_vpp
                and fast_spec is not None
                and kw["local_span"] == (0, kw["seq_len"])
                and kw.get("global_positions") is None
                and self.audio_patch_proj is None
                and int(kw["audio_pos"].numel()) == 0
            ):
                torch = m.torch
                F = torch.nn.functional
                w_full, b_full = _get_replicated_vpp_fp32(self.video_patch_proj, vpp_sig)
                if hit:
                    scratch["refiner_hits"] = scratch.get("refiner_hits", 0) + 1
                    text_embed = previous[2]
                else:
                    token = _refiner.set((self.token_refiner, key, text, 0))
                    try:
                        text_rows = text.to(device=kw["device"], dtype=torch.bfloat16)
                        cond_out, _ = self.condition_proj(text_rows)
                        text_embed = self.token_refiner(
                            cond_out,
                            cu_seqlens=cu,
                            max_seqlen=kw["refiner_max_seqlen"],
                            num_requests=kw.get("num_requests", 1),
                        )
                    finally:
                        _refiner.reset(token)

                seq_len = int(kw["seq_len"])
                bsz = int(fast_spec["bsz"])
                hr = int(fast_spec["hr"])
                text_lens = fast_spec["text_lens"]
                v_rows = int(fast_spec["v_rows"])
                local_only = bool(fast_spec["local_only"])
                rank = int(fast_spec["rank"])
                video_rows_cat = fast_spec["video_rows"]

                use_half_embed = local_only and os.environ.get("H3_LOCAL_EMBED_HALF", "1") != "0"
                out_rows = (2 * hr) if use_half_embed else seq_len
                embeddings = scratch_tensor(
                    "fast_embed_out_local" if use_half_embed else "fast_embed_out",
                    text_embed,
                    (out_rows, self.hidden_size),
                    torch.bfloat16,
                )
                if use_half_embed:
                    scratch["dp_local_hidden"] = (embeddings, rank, hr)
                else:
                    scratch.pop("dp_local_hidden", None)
                text_offsets = []
                t_acc = 0
                for tl in text_lens:
                    text_offsets.append(t_acc)
                    t_acc += int(tl)
                owned = (2 * rank, 2 * rank + 1) if local_only else tuple(range(bsz))
                te_bf16 = text_embed if text_embed.dtype == torch.bfloat16 else text_embed.to(torch.bfloat16)
                for loc, g_j in enumerate(owned):
                    base = (loc * hr) if use_half_embed else (g_j * hr)
                    tl = int(text_lens[g_j])
                    to = text_offsets[g_j]
                    embeddings[base : base + tl].copy_(te_bf16[to : to + tl])
                    vr = video_rows_cat[loc * v_rows : (loc + 1) * v_rows]
                    if vr.dtype != torch.float32:
                        vr = vr.to(torch.float32)
                    v_emb = F.linear(vr, w_full, b_full)
                    embeddings[base + tl : base + tl + v_rows].copy_(v_emb.to(torch.bfloat16))
                    del v_emb
                    if hr > tl + v_rows:
                        embeddings[base + tl + v_rows : base + hr].zero_()
                if te_hit and te_cached is not None:
                    t_emb = te_cached
                else:
                    t_emb = self.time_embedder(kw["unique_timesteps"])
                    _store_time_embed_cache(self, te_key, t_emb)
                return embeddings, t_emb

            token = _refiner.set((self.token_refiner, key, text, hit))
            orig_cond_fwd = None
            had_inst_fwd = False
            orig_vpp_fwd = None
            had_vpp_fwd = False
            if hit:
                # Skip redundant condition_proj(text_rows) when token_refiner will return cached output.
                cond = self.condition_proj
                had_inst_fwd = "forward" in cond.__dict__
                orig_cond_fwd = cond.__dict__.get("forward")
                cached_out = previous[2]
                cond.forward = lambda _rows, _c=cached_out: (_c, None)
            if use_local_vpp:
                w_full, b_full = _get_replicated_vpp_fp32(self.video_patch_proj, vpp_sig)
                vpp = self.video_patch_proj
                had_vpp_fwd = "forward" in vpp.__dict__
                orig_vpp_fwd = vpp.__dict__.get("forward")
                _lin = m.torch.nn.functional.linear
                vpp.forward = lambda _rows, _w=w_full, _b=b_full, _f=_lin: (_f(_rows, _w, _b), None)
            try:
                return orig(self, **kw)
            finally:
                if use_local_vpp:
                    if had_vpp_fwd:
                        self.video_patch_proj.forward = orig_vpp_fwd
                    else:
                        self.video_patch_proj.__dict__.pop("forward", None)
                if hit:
                    if had_inst_fwd:
                        self.condition_proj.forward = orig_cond_fwd
                    else:
                        self.condition_proj.__dict__.pop("forward", None)
                _refiner.reset(token)

        return run

    def refiner(orig):
        def _call_refiner(self, x, kw):
            if kw.get("num_requests", 1) > 1 and "cu_seqlens" in kw and x.device.type == "npu":
                cu = kw["cu_seqlens"]
                bounds = None
                sc = config.scope.get()
                if sc is not None:
                    cb = sc.get("refiner_cpu_bounds")
                    if cb is not None and cb[0] is cu and cb[1] == cu._version:
                        bounds = cb[2]
                if bounds is None:
                    bounds = cu.tolist()
                parts = []
                for start, stop in pairwise(bounds):
                    seg_len = int(stop - start)
                    if seg_len <= 0:
                        continue
                    seg_cu = m.torch.tensor([0, seg_len], dtype=cu.dtype, device=cu.device)
                    parts.append(
                        orig(self, x[start:stop], cu_seqlens=seg_cu, max_seqlen=seg_len, num_requests=1)
                    )
                return m.torch.cat(parts, dim=0) if parts else x.new_empty((0, x.shape[-1]))
            return orig(self, x, **kw)

        def forward(self, x, **kw):
            context = _refiner.get()
            if context is None or context[0] is not self:
                return _call_refiner(self, x, kw)
            scratch = config.scope.get()
            _, key, source, hit = context
            if hit:
                scratch["refiner_hits"] = scratch.get("refiner_hits", 0) + 1
                return scratch["refined_text"][2]
            result = _call_refiner(self, x, kw)
            scratch["refined_text"] = (key, source, result)
            return result

        return forward

    p.wrap(m.MiniMaxH3DiTModel, "_embed", embed)
    p.wrap(m.MiniMaxH3TokenRefiner, "forward", refiner)
