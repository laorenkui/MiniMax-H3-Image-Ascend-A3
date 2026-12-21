"""Packed H3 attention and optional exact-signature DiT-loop capture (Pure-BF16 / FP32)."""

import os
from contextlib import contextmanager
from contextvars import ContextVar

from . import config
from ._aiv_loader import get_aiv

_graph_list = ContextVar("h3_graph_module_list", default=None)
_sp_list = ContextVar("h3_sp_module_list", default=None)


@contextmanager
def attention_environment(mode):
    env_key = "MINDIE_SD_FA_TYPE"
    selected = {
        "fa4_bf16": "fused_attn_score",
        "fused_attn_score_bsnd": "fused_attn_score",
        "prompt_flash_attn_bsnd": "prompt_flash_attn",
    }.get(mode)
    if selected is None:
        yield
        return
    old = os.environ.get(env_key)
    os.environ[env_key] = selected
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = old


def attention(m, p):
    def wrap(orig):
        def forward(self, query, key, value, attn_metadata=None):
            mode = config.current().fa_mode
            extra = attn_metadata.extra if attn_metadata is not None else {}
            if (
                mode == "default"
                or self.causal
                or not extra.get("npu_attn_varlen")
                or self.qkv_layout != "BSND"
                or attn_metadata.full_attn_spans is not None
                or attn_metadata.attn_mask is not None
                or extra.get("minimax_h3_reference_kv_post_parallel") is not None
            ):
                return orig(self, query, key, value, attn_metadata)
            resolved = self._resolve_packed_seq_npu(query, key, extra)
            if resolved is None:
                return orig(self, query, key, value, attn_metadata)
            used_k = resolved[1][0]
            k, v = key[:, :used_k], value[:, :used_k]
            from mindiesd import attention_forward

            op = "prompt_flash_attn" if mode == "prompt_flash_attn_bsnd" else "fused_attn_score"
            return attention_forward(
                query,
                k,
                v,
                attn_mask=None,
                opt_mode="manual",
                op_type=op,
                layout="BSND",
                scale=self.softmax_scale,
            )

        return forward

    p.wrap(m.FlashAttentionImpl, "forward_fa_npu", wrap)


def graph_supported():
    from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

    return (
        NPUExactGraphRunner.is_supported()
        and os.environ.get("TASK_QUEUE_ENABLE") != "2"
        and os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") != "1"
    )


def block_with_modulation(block, hidden, raw, indices, rope, cu, kwargs):
    """The eb8b991 block body with an already-gathered AdaLN projection."""
    from vllm_omni.diffusion.layers import indexed_modulation as mod

    proj = block.adaln_proj
    params = raw.view(-1, proj.expand_ratio * proj.hidden_size).chunk(6, dim=-1)
    shift1, scale1, gate1, shift2, scale2, gate2 = params
    h = mod.rms_norm_indexed_scale_shift(
        hidden,
        block.norm1.weight,
        shift1,
        scale1,
        indices,
        block.norm1.variance_epsilon,
    )
    h = block.attn(
        h,
        rope_table=rope,
        cu_seqlens=cu,
        reference_kv_layer_index=block.layer_index,
        **kwargs,
    )
    residual, h = mod.indexed_gate_rms_norm_scale_shift(
        hidden,
        gate1,
        h,
        block.norm2.weight,
        shift2,
        scale2,
        indices,
        block.norm2.variance_epsilon,
    )
    return mod.indexed_gate(residual, gate2, block.mlp(h), indices)


def _final_project_chunk(
    fl,
    x_chunk,
    shift,
    scale,
    inv_chunk,
    pdd_step,
    *,
    all_zero_inv: bool,
    scale_p1_f32=None,
    shift_f32=None,
    aiv=None,
    mod_buf=None,
):
    """Run MiniMaxH3FinalLayer on one L2-hot chunk (1 image or 1 shard) with fast non-indexed modulation."""
    import torch

    rows = int(x_chunk.shape[0])
    use_aiv = (
        aiv is not None
        and os.environ.get("H3_FINAL_AIV_MOD", "1") != "0"
        and x_chunk.device.type == "npu"
        and x_chunk.dtype == torch.bfloat16
        and x_chunk.ndim == 2
        and int(x_chunk.shape[1]) == 5376
        and shift.dtype == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and shift.device == x_chunk.device
        and scale.device == x_chunk.device
        and getattr(fl.norm, "weight", None) is not None
        and fl.norm.weight.dtype == torch.bfloat16
        and fl.norm.weight.device == x_chunk.device
        and fl.norm.weight.is_contiguous()
        and not fl.norm._forward_hooks
        and not fl.norm._forward_pre_hooks
    )
    if use_aiv:
        x_c = x_chunk if x_chunk.stride(-1) == 1 else x_chunk.contiguous()
        idx_i64 = inv_chunk if inv_chunk.dtype == torch.int64 else inv_chunk.to(torch.int64)
        mod_out = mod_buf[:rows] if (mod_buf is not None and mod_buf.shape[0] >= rows) else torch.empty_like(x_c)
        aiv.mod_5376(
            mod_out,
            mod_out,
            x_c,
            shift,
            x_c,
            fl.norm.weight,
            shift,
            scale,
            idx_i64,
            float(fl.norm.variance_epsilon),
            1,
        )
        h_f32 = mod_out.to(torch.float32)
    elif all_zero_inv:
        # Constant all-0 inverse_indices (shift/scale have shape [1, H]): replace slow Triton
        # indexed_scale_shift_ with direct broadcast FP32 affine matching the BF16 round-trip.
        h_bf = fl.norm(x_chunk)
        h_f32 = h_bf.to(torch.float32)
        h_f32.mul_(scale_p1_f32).add_(shift_f32)
        h_f32 = h_f32.to(h_bf.dtype).to(torch.float32)
        del h_bf
    else:
        from vllm_omni.diffusion.layers.indexed_modulation import indexed_scale_shift_

        h_bf = fl.norm(x_chunk)
        h_bf = indexed_scale_shift_(h_bf, shift, scale, inv_chunk)
        h_f32 = h_bf.to(torch.float32)
        del h_bf

    if fl.pdd_steps is not None:
        v_out = fl.video_out(h_f32, pdd_step)
        a_out = fl.audio_out(h_f32, pdd_step)
        del h_f32
        return v_out, a_out
    if fl.fused_pdd_heads is not None:
        v_out = fl._fused_pdd_project(h_f32, "video_out", pdd_step)
    else:
        v_out, _ = fl.video_out(h_f32)
    if fl.audio_out is None:
        a_out = h_f32.new_empty((rows, 0))
        del h_f32
        return v_out, a_out
    if fl.fused_pdd_heads is not None:
        a_out = fl._fused_pdd_project(h_f32, "audio_out", pdd_step)
    else:
        a_out, _ = fl.audio_out(h_f32)
    del h_f32
    return v_out, a_out


def transformer(m, p):
    import torch
    from torch import nn
    from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

    from . import dit_sp_mod
    from .dit_sync_and_refiner import prime_host_adaln_cache

    sp_dispatch = config.BOOT.dit_bf16_nz or config.BOOT.sp_mod or bool(config.CTRL)

    class GraphBlockList(nn.ModuleList):
        # All original children, state_dict names and indexing stay intact.
        # Only the image forward's plain loop consumes this grouped callable.
        def __iter__(self):
            sp = _sp_list.get()
            if sp is not None and sp[0] is self:
                return iter((self.run_sp,))
            if _graph_list.get() is self:
                return iter((self.run,))
            return super().__iter__()

        def run_sp(self, hidden, *, t_emb, combined_indices, rope_table, cu_seqlens, **kw):
            blocks = tuple(super().__iter__())
            scratch = config.scope.get()
            static_ci = scratch.get("active_static_combined") if scratch is not None else None
            if (
                static_ci is not None
                and combined_indices is not None
                and static_ci.shape == combined_indices.shape
                and static_ci.device == combined_indices.device
            ):
                combined_indices = static_ci
            out = dit_sp_mod.try_stack(
                blocks,
                hidden,
                t_emb,
                combined_indices,
                rope_table,
                cu_seqlens,
                kw,
                _sp_list.get()[1],
            )
            if out is not None:
                return out
            for block in blocks:
                hidden = block(
                    hidden,
                    t_emb=t_emb,
                    combined_indices=combined_indices,
                    rope_table=rope_table,
                    cu_seqlens=cu_seqlens,
                    **kw,
                )
            return hidden

        def run(self, hidden, *, t_emb, combined_indices, rope_table, cu_seqlens, **kw):
            blocks = tuple(super().__iter__())
            cfg = config.current()
            constants = (
                kw["max_seqlen"],
                kw["packed_total"],
                kw["num_requests"],
                repr(kw["video_layout"]),
                kw["vsa_prefix_segments"],
                cfg.fa_mode,
                cfg.fast_qk_rope,
                cfg.triton_mod,
                cfg.triton_tile,
                cfg.triton_progs,
            )
            signature = (
                constants,
                hidden.shape,
                rope_table.shape,
                t_emb.shape,
                hidden.dtype,
                hidden.device,
            )
            ready = getattr(self, "_h3_graph_signature", None)
            if ready is not None and ready != signature:
                for block in blocks:
                    hidden = block(
                        hidden,
                        t_emb=t_emb,
                        combined_indices=combined_indices,
                        rope_table=rope_table,
                        cu_seqlens=cu_seqlens,
                        **kw,
                    )
                return hidden
            # prepare(t_emb) ran in the model just before its block loop.
            # Every TP vote and any host copy happens outside capture.
            stack = torch.stack([b.adaln_proj._project_cached(t_emb) for b in blocks])

            def compute(x, rope, indices, cu, modulation):
                for i, block in enumerate(blocks):
                    x = block_with_modulation(block, x, modulation[i], indices, rope, cu, kw)
                return (x,)

            if ready is None:
                self._h3_runner = NPUExactGraphRunner(
                    max_graphs=1,
                    component_name="H3 50-block DiT",
                    disable_config_hint="set H3_DIT_NPUGRAPH=0",
                )
                self._h3_graph_signature = signature
            return self._h3_runner.run(
                "dit",
                (hidden, rope_table, combined_indices, cu_seqlens, stack),
                constants,
                compute,
            )[0]

    def construct(orig):
        def init(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            if config.BOOT.dit_npugraph or sp_dispatch:
                self.blocks = GraphBlockList(self.blocks)

        return init

    def forward(orig):
        def run(self, *, pdd_step=None, **kwargs):
            cfg = config.current()
            if not cfg.dit_npugraph and getattr(self.blocks, "_h3_runner", None) is not None:
                self.blocks._h3_runner = self.blocks._h3_graph_signature = None

            scratch = config.scope.get()
            if scratch is not None:
                pipe = scratch.get("pipeline")
                adaln_cache = getattr(self, "adaln_cache", None)
                if (
                    pipe is not None
                    and adaln_cache is not None
                    and not getattr(adaln_cache, "_h3_host_primed", False)
                ):
                    prime_host_adaln_cache(self, pipe)

            prev_ht = scratch.get("host_timestep") if scratch is not None else None
            set_ht = False
            prev_sci = scratch.get("active_static_combined") if scratch is not None else None
            set_sci = False
            if scratch is not None:
                ht_ref = scratch.get("host_timestep_ref")
                if ht_ref is not None and kwargs.get("unique_timesteps") is ht_ref[0]:
                    scratch["host_timestep"] = ht_ref[1]
                    set_ht = True
                sci = scratch.get("static_combined_indices")
                pc_cur = getattr(self, "parallel_config", None)
                if (
                    sci is not None
                    and kwargs.get("inverse_indices") is sci[0]
                    and kwargs.get("token_tags") is sci[1]
                    and kwargs.get("reference_kv_state") is None
                    and pc_cur is not None
                    and getattr(pc_cur, "sequence_parallel_size", 0) == 1
                ):
                    scratch["active_static_combined"] = sci[2]
                    set_sci = True

            try:
                if sp_dispatch and isinstance(self.blocks, GraphBlockList):
                    group = dit_sp_mod.model_vote(self, kwargs)
                    if group is not None:
                        pc = getattr(self, "parallel_config", None)
                        fl = getattr(self, "final_layer", None)
                        spg = getattr(self, "sp_gather", None)
                        can_shard_fl = (
                            scratch is not None
                            and pc is not None
                            and getattr(pc, "sequence_parallel_size", 0) == 1
                            and getattr(self, "controlnet", None) is None
                            and kwargs.get("control_rows") is None
                            and kwargs.get("reference_kv_state") is None
                            and getattr(self, "vdn_config", None) is None
                            and fl is not None
                            and not getattr(fl, "_forward_hooks", None)
                            and not getattr(fl, "_forward_pre_hooks", None)
                            and spg is not None
                            and type(spg).__name__ == "MiniMaxH3SPGather"
                            and not getattr(spg, "_forward_hooks", None)
                            and not getattr(spg, "_forward_pre_hooks", None)
                        )
                        can_dp_fl = (
                            can_shard_fl
                            and getattr(fl, "fused_pdd_heads", None) is not None
                            and getattr(fl, "pdd_steps", None) is None
                            and getattr(fl, "audio_out", None) is None
                        )
                        prev_fl = scratch.get("allow_sharded_final") if scratch is not None else None
                        prev_dp_fl = scratch.get("allow_dp_final") if scratch is not None else None
                        dp_skip_select = (
                            can_dp_fl
                            and os.environ.get("H3_FAST_FINAL_LAYER", "1") != "0"
                            and bool(scratch.get("dp_local_only"))
                            and bool(kwargs.get("skip_mask_out_condition"))
                            and kwargs.get("img_pos_for_infer_output_info") is not None
                            and kwargs.get("x") is not None
                        )
                        if scratch is not None:
                            scratch["allow_sharded_final"] = id(fl) if can_shard_fl else None
                            scratch["allow_dp_final"] = id(fl) if can_dp_fl else None
                            scratch.pop("dp_final_local_result", None)
                            scratch.pop("dp_fallback_result", None)
                        call_kwargs = kwargs
                        if dp_skip_select:
                            scratch["dp_orig_infer_pos"] = kwargs["img_pos_for_infer_output_info"]
                            scratch["dp_orig_audio_pos"] = kwargs.get("audio_pos_info")
                            empty_pos = torch.empty((0,), dtype=torch.long, device=kwargs["x"].device)
                            call_kwargs = {
                                **kwargs,
                                "img_pos_for_infer_output_info": {"position_ids": empty_pos},
                            }
                        token = _sp_list.set((self.blocks, group))
                        try:
                            out = orig(self, pdd_step=pdd_step, **call_kwargs)
                            if dp_skip_select:
                                local_res = scratch.pop("dp_final_local_result", None)
                                if local_res is not None:
                                    return local_res
                                fb_res = scratch.pop("dp_fallback_result", None)
                                if fb_res is not None:
                                    return fb_res
                            return out
                        finally:
                            _sp_list.reset(token)
                            if scratch is not None:
                                scratch.pop("sharded_final_handoff", None)
                                scratch.pop("dp_final_handoff", None)
                                scratch.pop("dp_orig_infer_pos", None)
                                scratch.pop("dp_orig_audio_pos", None)
                                scratch.pop("dp_final_local_result", None)
                                scratch.pop("dp_fallback_result", None)
                                if prev_fl is None:
                                    scratch.pop("allow_sharded_final", None)
                                else:
                                    scratch["allow_sharded_final"] = prev_fl
                                if prev_dp_fl is None:
                                    scratch.pop("allow_dp_final", None)
                                else:
                                    scratch["allow_dp_final"] = prev_dp_fl
                if (
                    not cfg.dit_npugraph
                    or cfg.fa_mode == "fa4_bf16"
                    or not isinstance(self.blocks, GraphBlockList)
                    or not getattr(self.adaln_cache, "_h3_host", False)
                    or torch.is_grad_enabled()
                    or pdd_step is None
                    or self.controlnet is not None
                    or kwargs.get("reference_kv_state") is not None
                    or kwargs.get("control_rows") is not None
                    or getattr(self, "vdn_config", None) is not None
                    or self.parallel_config.sequence_parallel_size != 1
                    or self.parallel_config.tensor_parallel_size != 2
                    or self.parallel_config.data_parallel_size != 1
                    or len(self.blocks) != 50
                    or kwargs["x"].shape[1] < 16384
                    or kwargs["packed_seq_params"].get("num_requests", 1) != 1
                ):
                    return orig(self, pdd_step=pdd_step, **kwargs)
                # Profile switches, adapters and model moves must never reuse an
                # old graph with baked-in dispatch or stale parameter pointers.
                if scratch is None:
                    return orig(self, pdd_step=pdd_step, **kwargs)
                if "graph_eligible" not in scratch:
                    from torch.nn.modules import module as hooks

                    safe = (
                        graph_supported()
                        and not hooks._global_forward_hooks
                        and not hooks._global_forward_pre_hooks
                    )
                    safe = safe and all(
                        not child._forward_hooks
                        and not child._forward_pre_hooks
                        and not hasattr(child, "lora_a_stacked")
                        for child in self.blocks.modules()
                    )
                    safe = safe and all(
                        b.attn.attention.attn_backend.get_name() == "FLASH_ATTN"
                        and not b.attn.attention._schedule_candidates
                        for b in self.blocks
                    )
                    from .dit_sync_and_refiner import _cpu_group, _vote

                    supported, group = _cpu_group()
                    scratch["graph_eligible"] = supported and _vote([int(safe)], group)[0]
                    if scratch["graph_eligible"]:
                        weights = tuple(
                            (id(t), t.data_ptr(), None if t.is_inference() else t._version)
                            for t in (*self.blocks.parameters(), *self.blocks.buffers())
                        )
                        profile = (
                            weights,
                            cfg.fa_mode,
                            cfg.fast_qk_rope,
                            cfg.triton_mod,
                            cfg.triton_tile,
                            cfg.triton_progs,
                        )
                        changed = getattr(self.blocks, "_h3_profile", None) != profile
                        # Rebuild on both ranks if either rank changed.
                        if not _vote([int(not changed)], group)[0]:
                            self.blocks._h3_graph_signature = None
                            self.blocks._h3_runner = None
                        self.blocks._h3_profile = profile
                if not scratch["graph_eligible"]:
                    return orig(self, pdd_step=pdd_step, **kwargs)
                token = _graph_list.set(self.blocks)
                try:
                    return orig(self, pdd_step=pdd_step, **kwargs)
                finally:
                    _graph_list.reset(token)
            finally:
                if scratch is not None:
                    if set_ht:
                        if prev_ht is None:
                            scratch.pop("host_timestep", None)
                        else:
                            scratch["host_timestep"] = prev_ht
                    if set_sci:
                        if prev_sci is None:
                            scratch.pop("active_static_combined", None)
                        else:
                            scratch["active_static_combined"] = prev_sci

        return run

    def final_layer_fwd(orig):
        def _record_fallback_select(scratch, v_full, a_full):
            if scratch is None or scratch.get("dp_orig_infer_pos") is None:
                return
            orig_pos = scratch["dp_orig_infer_pos"]
            pos_ids = orig_pos["position_ids"] if isinstance(orig_pos, dict) else orig_pos.position_ids
            v_sel = v_full.index_select(0, pos_ids.view(-1).to(device=v_full.device, dtype=torch.long))
            orig_apos = scratch.get("dp_orig_audio_pos")
            if orig_apos is not None and a_full.shape[0] > 0:
                apos_ids = orig_apos["position_ids"] if isinstance(orig_apos, dict) else orig_apos.position_ids
                a_sel = a_full.index_select(0, apos_ids.view(-1).to(device=a_full.device, dtype=torch.long))
            else:
                a_sel = a_full.new_empty((0, a_full.shape[-1]))
            scratch["dp_fallback_result"] = (v_sel, a_sel)

        def run(self, x, *, t_emb, inverse_indices, pdd_step=None):
            scratch = config.scope.get()
            use_fast = os.environ.get("H3_FAST_FINAL_LAYER", "1") != "0"
            dp_handoff = scratch.pop("dp_final_handoff", None) if scratch is not None else None
            if dp_handoff is not None and dp_handoff[0] is x and dp_handoff[1] == id(self):
                import torch.distributed as dist

                _, _, res_list, hr, rank, tp_group = dp_handoff
                local_bsz = len(res_list)
                total_bsz = local_bsz * 2
                v_rows = int(scratch.get("dp_video_rows_per_img", 0)) if scratch is not None else 0
                dp_spans = scratch.get("dp_video_spans") if scratch is not None else None
                if (
                    use_fast
                    and scratch is not None
                    and scratch.get("dp_local_only")
                    and v_rows > 0
                    and isinstance(dp_spans, tuple)
                    and len(dp_spans) == total_bsz
                ):
                    shift, scale = self.adaln_proj(t_emb)
                    all_zero = int(shift.shape[0]) == 1 and int(scale.shape[0]) == 1
                    scale_p1_f32 = (1.0 + scale[0].float()) if all_zero else None
                    shift_f32 = shift[0].float() if all_zero else None
                    aiv = get_aiv() if config.current().aiv_kernels else None
                    mod_buf = torch.empty(
                        (v_rows, res_list[0].shape[-1]), dtype=res_list[0].dtype, device=res_list[0].device
                    )
                    try:
                        v_parts = []
                        for loc in range(local_bsz):
                            g_j = rank * local_bsz + loc
                            v_start, v_end = dp_spans[g_j]
                            x_img = res_list[loc][v_start:v_end]
                            inv_img = inverse_indices[g_j * hr + v_start : g_j * hr + v_end]
                            v_i, _ = _final_project_chunk(
                                self,
                                x_img,
                                shift,
                                scale,
                                inv_img,
                                pdd_step,
                                all_zero_inv=all_zero,
                                scale_p1_f32=scale_p1_f32,
                                shift_f32=shift_f32,
                                aiv=aiv,
                                mod_buf=mod_buf,
                            )
                            v_parts.append(v_i)
                    finally:
                        del mod_buf
                    v_loc = torch.cat(v_parts, dim=0)
                    a_loc = v_loc.new_empty((0, 0))
                    scratch["dp_final_local_result"] = (v_loc, a_loc)
                    scratch["dp_final_local_consumed"] = True
                    if scratch.get("dp_orig_infer_pos") is not None:
                        return v_loc.new_empty((0, v_loc.shape[-1])), a_loc
                    return v_loc, a_loc

                if use_fast:
                    shift, scale = self.adaln_proj(t_emb)
                    all_zero = int(shift.shape[0]) == 1 and int(scale.shape[0]) == 1
                    scale_p1_f32 = (1.0 + scale[0].float()) if all_zero else None
                    shift_f32 = shift[0].float() if all_zero else None
                    aiv = get_aiv() if config.current().aiv_kernels else None
                    mod_buf = torch.empty(
                        (hr, res_list[0].shape[-1]), dtype=res_list[0].dtype, device=res_list[0].device
                    )
                    try:
                        v_parts = []
                        for loc in range(local_bsz):
                            g_j = rank * local_bsz + loc
                            inv_img = inverse_indices[g_j * hr : (g_j + 1) * hr]
                            v_i, _ = _final_project_chunk(
                                self,
                                res_list[loc],
                                shift,
                                scale,
                                inv_img,
                                pdd_step,
                                all_zero_inv=all_zero,
                                scale_p1_f32=scale_p1_f32,
                                shift_f32=shift_f32,
                                aiv=aiv,
                                mod_buf=mod_buf,
                            )
                            v_parts.append(v_i)
                    finally:
                        del mod_buf
                    v_loc = torch.cat(v_parts, dim=0)
                    a_loc = v_loc.new_empty((v_loc.shape[0], 0))
                else:
                    x_local = torch.cat(res_list, dim=0)
                    lo = rank * local_bsz * hr
                    hi = (rank + 1) * local_bsz * hr
                    v_loc, a_loc = orig(
                        self, x_local, t_emb=t_emb, inverse_indices=inverse_indices[lo:hi], pdd_step=pdd_step
                    )
                    del x_local
                v_full = v_loc.new_empty((total_bsz * hr, v_loc.shape[-1]))
                dist.all_gather_into_tensor(v_full, v_loc.contiguous(), group=tp_group)
                a_full = a_loc.new_empty((total_bsz * hr, 0))
                _record_fallback_select(scratch, v_full, a_full)
                return v_full, a_full

            handoff = scratch.pop("sharded_final_handoff", None) if scratch is not None else None
            if handoff is not None and handoff[0] is x and handoff[1] == id(self):
                import torch.distributed as dist

                _, _, res_list, hr, hh, rank, tp_group = handoff[:7]
                local_d = len(handoff) >= 8 and handoff[7] == "w4_local_d"
                bsz = len(res_list)
                if use_fast:
                    shift, scale = self.adaln_proj(t_emb)
                    all_zero = int(shift.shape[0]) == 1 and int(scale.shape[0]) == 1
                    scale_p1_f32 = (1.0 + scale[0].float()) if all_zero else None
                    shift_f32 = shift[0].float() if all_zero else None
                    aiv = get_aiv() if config.current().aiv_kernels else None
                    mod_buf = torch.empty(
                        (hh, res_list[0].shape[-1]), dtype=res_list[0].dtype, device=res_list[0].device
                    )
                    try:
                        v_parts = []
                        a_parts = []
                        for j in range(bsz):
                            if local_d and bsz == 3:
                                if j == 0:
                                    inv_j = inverse_indices[rank * hr : rank * hr + hh]
                                elif j == 1:
                                    inv_j = inverse_indices[rank * hr + hh : (rank + 1) * hr]
                                else:
                                    inv_j = inverse_indices[2 * hr + rank * hh : 2 * hr + (rank + 1) * hh]
                            else:
                                inv_j = inverse_indices[j * hr + rank * hh : j * hr + (rank + 1) * hh]
                            v_j, a_j = _final_project_chunk(
                                self,
                                res_list[j],
                                shift,
                                scale,
                                inv_j,
                                pdd_step,
                                all_zero_inv=all_zero,
                                scale_p1_f32=scale_p1_f32,
                                shift_f32=shift_f32,
                                aiv=aiv,
                                mod_buf=mod_buf,
                            )
                            v_parts.append(v_j)
                            a_parts.append(a_j)
                    finally:
                        del mod_buf
                    v_loc = torch.stack(v_parts, dim=0).contiguous()
                    out_v = int(v_loc.shape[-1])
                    v_g = v_loc.new_empty((2, bsz, hh, out_v))
                    dist.all_gather_into_tensor(v_g, v_loc, group=tp_group)
                    del v_loc, v_parts
                    if local_d and bsz == 3:
                        v_full = torch.cat(
                            (v_g[0, 0], v_g[0, 1], v_g[1, 0], v_g[1, 1], v_g[0, 2], v_g[1, 2]), dim=0
                        )
                    else:
                        v_full = v_g.transpose(0, 1).contiguous().reshape(bsz * hr, out_v)
                    del v_g
                    out_a = int(a_parts[0].shape[-1])
                    if out_a > 0:
                        a_loc = torch.stack(a_parts, dim=0).contiguous()
                        a_g = a_loc.new_empty((2, bsz, hh, out_a))
                        dist.all_gather_into_tensor(a_g, a_loc, group=tp_group)
                        del a_loc, a_parts
                        if local_d and bsz == 3:
                            a_full = torch.cat(
                                (a_g[0, 0], a_g[0, 1], a_g[1, 0], a_g[1, 1], a_g[0, 2], a_g[1, 2]), dim=0
                            )
                        else:
                            a_full = a_g.transpose(0, 1).contiguous().reshape(bsz * hr, out_a)
                        del a_g
                    else:
                        a_full = v_full.new_empty((bsz * hr, 0))
                    _record_fallback_select(scratch, v_full, a_full)
                    return v_full, a_full

                x_local = torch.cat(res_list, dim=0)
                inv_local = torch.cat(
                    [inverse_indices[j * hr + rank * hh : j * hr + (rank + 1) * hh] for j in range(bsz)],
                    dim=0,
                )
                v_loc, a_loc = orig(self, x_local, t_emb=t_emb, inverse_indices=inv_local, pdd_step=pdd_step)
                del x_local
                v_full = v_loc.new_empty((bsz * hr, v_loc.shape[-1]))
                for j in range(bsz):
                    dist.all_gather_into_tensor(
                        v_full[j * hr : (j + 1) * hr],
                        v_loc[j * hh : (j + 1) * hh].contiguous(),
                        group=tp_group,
                    )
                if a_loc.shape[-1] > 0:
                    a_full = a_loc.new_empty((bsz * hr, a_loc.shape[-1]))
                    for j in range(bsz):
                        dist.all_gather_into_tensor(
                            a_full[j * hr : (j + 1) * hr],
                            a_loc[j * hh : (j + 1) * hh].contiguous(),
                            group=tp_group,
                        )
                else:
                    a_full = a_loc.new_empty((bsz * hr, 0))
                _record_fallback_select(scratch, v_full, a_full)
                return v_full, a_full

            v_full, a_full = orig(self, x, t_emb=t_emb, inverse_indices=inverse_indices, pdd_step=pdd_step)
            _record_fallback_select(scratch, v_full, a_full)
            return v_full, a_full

        return run

    p.wrap(m.MiniMaxH3DiTModel, "__init__", construct)
    p.wrap(m.MiniMaxH3DiTModel, "forward", forward)
    if hasattr(m, "MiniMaxH3FinalLayer"):
        p.wrap(m.MiniMaxH3FinalLayer, "forward", final_layer_fwd)
