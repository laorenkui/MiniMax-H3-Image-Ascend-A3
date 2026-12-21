"""Pinned public and private call signatures from eb8b991 (annotations omitted)."""

SOURCE_ABI = """vllm_omni.diffusion.models.minimax_h3.adaln_cache
MiniMaxH3RuntimeAdalnCache.__init__(self, *, max_bytes=256 * 1024 ** 2, offload_weights=False)
vllm_omni.diffusion.model_loader.diffusers_loader
DiffusersPipelineLoader.__init__(self, load_config, od_config)
DiffusersPipelineLoader._get_weights_iterator(self, source, model=None)
DiffusersPipelineLoader._process_weights_after_loading(self, model, target_device, *, preprocessed_module_names=frozenset())
vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks
MiniMaxH3AdalnProj.__init__(self, arch, out_features, quant_config, *, expand_ratio, modality_num, prefix, adaln_cache=None)
MiniMaxH3AdalnProj._apply(self, fn, recurse=True)
MiniMaxH3AdalnProj._prepare_weight_stager(self, device)
MiniMaxH3AdalnProj._project(self, t_emb)
MiniMaxH3AdalnProj._project_cached(self, t_emb)
MiniMaxH3AdalnProj.forward(self, t_emb)
MiniMaxH3DiTBlock.__init__(self, arch, quant_config, *, prefix, layer_index, adaln_cache=None, attention_cls=MiniMaxH3Attention)
MiniMaxH3DiTBlock.forward(self, x, *, t_emb, combined_indices, rope_table, cu_seqlens, max_seqlen, packed_total, num_requests=1, sp_seq_lens=None, video_layout=None, vsa_prefix_segments=(), reference_kv_state=None, reference_kv_compact=False, vdn_window=None)
MiniMaxH3Attention.forward(self, x, *, rope_table, cu_seqlens, max_seqlen, packed_total=None, num_requests=1, sp_seq_lens=None, video_layout=None, vsa_prefix_segments=(), reference_kv_state=None, reference_kv_layer_index=None, reference_kv_compact=False, vdn_window=None)
MiniMaxH3Attention._project_qkv(self, x, rope_table, vdn_window=None)
MiniMaxH3MLP.forward(self, x)
vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer
MiniMaxH3DiTModel.__init__(self, od_config, quant_config=None, *, diffusers_weights=None, attention_cls=MiniMaxH3Attention)
MiniMaxH3DiTModel._embed(self, *, x, audio_x, text_embeddings_selected, unique_timesteps, img_pos, audio_pos, text_pos, refiner_cu_seqlens, refiner_max_seqlen, seq_len, device, local_span, num_requests=1, global_positions=None)
MiniMaxH3TokenRefiner.forward(self, x, *, cu_seqlens, max_seqlen, num_requests=1)
MiniMaxH3DiTModel.forward(self, *, pdd_step=None, **kwargs)
MiniMaxH3DiTModel.load_weights(self, weights)
MiniMaxH3DiTModel.prepare_rope_table(self, img_position_ids, *, seq_len)
vllm_omni.diffusion.models.minimax_h3.encoder
MiniMaxH3Qwen3VLEncoder.__init__(self, model_path, *, device, load_model, encoder_group=None, quant_config=None)
MiniMaxH3Qwen3VLVisionModel.__init__(self, config)
MiniMaxH3Qwen3VLEncoder.load_to_device(self)
MiniMaxH3Qwen3VLEncoder.encode_ids(self, input_ids, *, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None)
MiniMaxH3Qwen3VLEncoder._encode(self, input_ids, *, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None)
MiniMaxH3Qwen3VLEncoder._map_weight_name(self, name)
MiniMaxH3Qwen3VLTextModel.forward(self, inputs_embeds, positions, *, visual_pos_masks=None, deepstack_visual_embeds=None, rotary_inv_freq=None)
vllm_omni.diffusion.models.minimax_h3.image_vae
MiniMaxH3ImageVAE.__init__(self, config)
MiniMaxH3ImageVAE.device(self)
MiniMaxH3ImageVAE.encode_image_latent(self, image, *, generator, group=None)
MiniMaxH3ImageVAE.decode_latent(self, latent, *, group=None, use_cuda_graph=False)
MiniMaxH3ImageVAE.prepare_decoder_weights(self, dtype=torch.bfloat16)
MiniMaxH3ImageVAE._tiled(self, x, fn, *, latent_in, group=None)
MiniMaxH3ImageVAE._decode_tile(self, z)
MiniMaxH3ImageVAE.from_pretrained(cls, path)
_run_tiles(tiles, fn, group)
_blend(a, b, extent, dim)
_ViT2dDecoder.forward(self, x)
_TransformerBlock.__init__(self, heads, dim_head, eps)
_Attention.__init__(self, heads, dim_head, eps)
_FeedForward.forward(self, x)
_fp32_norm(norm, x)
_apply_rope(t, cos, sin)
_token_ids_2d(height, width, device, dtype)
_group_world(group)
_split_tiles(length, tile, overlap_min)
_assemble_tiles(rows, y_overlap, x_overlap)
vllm_omni.diffusion.models.minimax_h3.denoise_loop
MiniMaxH3DenoiseBranch.__init__(self, *, packed, text_embeddings, token_tags, device)
MiniMaxH3DenoiseBranch.prepare_rope_table(self, model)
MiniMaxH3DenoiseBranch.forward_kwargs(self, *, video_rows, audio_rows, t_video, t_audio, imgvid_cond_timestep, audio_ref_cond_timestep, video_target_timesteps=None, audio_target_timesteps=None)
vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image
MiniMaxH3ImagePipeline.forward(self, request)
MiniMaxH3ImagePipeline.load_weights(self, weights)
MiniMaxH3ImagePipeline._denoise(self, *, hidden, text_tags, grids, anchors, target_noise, latent_h, latent_w, num_steps)
minimax_h3_image_run_sigmas(pdd_sigmas)
minimax_h3_image_presentation(tokenizer, *, prompt, image_token_counts)
minimax_h3_quantize_image(pixels)
minimax_h3_resize_image_output(images, width, height)
vllm_omni.diffusion.cache.exact_projection_cache
ExactProjectionCache.prepare(self, embedding)
ExactProjectionCache.project(self, name, module, embedding, compute)
ExactProjectionCache._signature(module)
ExactProjectionCache._numerical_settings(device_type)
ExactProjectionCache._has_forward_hooks(module)
vllm_omni.diffusion.layers.indexed_modulation
indexed_gate(x, gate, other, indices)
indexed_scale_shift_(x, shift, scale, indices)
rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, eps)
vllm_omni.diffusion.layers.fused_qk_norm_rope
fused_qk_norm_rope(q, k, q_weight, k_weight, rope_table, eps, *, head_dim=None, rotary_dim=None, interleaved=False, cuda_rms_norm=False)
_npu_qk_norm_rope(q, k, q_weight, k_weight, rope_table, eps, rotary_dim)
_npu_apply_rope_table(x, rope_table, rotary_dim)
vllm_omni.diffusion.attention.backends.flash_attn
FlashAttentionImpl.forward_fa_npu(self, query, key, value, attn_metadata=None)
FlashAttentionImpl._resolve_packed_seq_npu(self, query, key, extra)
FlashAttentionImpl._forward_prefix_kv_slice_npu(self, query, key, value, extra)
FlashAttentionImpl._forward_varlen_packed_npu(self, query, key, value, extra)
vllm_omni.entrypoints.openai.image_api_utils
encode_png_uncompressed(image)
vllm_omni.entrypoints.openai.api_server
generate_images(request, raw_request)
_build_image_generation_response(*, images, request, stage_durations, peak_memory_mb, response_metrics=None)
_build_image_response_metrics(*, response_metrics, stage_durations, peak_memory_mb)
_image_json_response(response)
vllm_omni.entrypoints.openai.diffusion
_generate_with_async_omni(engine_client, gen_params, stage_configs, **kwargs)
vllm_omni.entrypoints.openai.images.helpers
_choose_output_format(output_format, background)
_generated_size_str(images, fallback)
vllm_omni.platforms.npu.graph_tools
NPUExactGraphRunner.is_supported()
NPUExactGraphRunner.run(self, operation, inputs, constants, compute)
vllm_omni.platforms.npu.quant.kv_quant_npu
get_quant_attention_rotation(device, dtype, head_dim)"""


def contracts():
    result = {}
    for line in SOURCE_ABI.splitlines():
        if line.startswith("vllm_omni."):
            module = line
            result[module] = {}
        else:
            name, _, args = line.partition("(")
            result[module][name] = args[:-1]
    return result


def validate_live(module):
    """Validate names, parameter kinds and optionality without importing dependants."""
    import ast
    import inspect

    for path, expected in contracts()[module.__name__].items():
        obj = module
        for part in path.split("."):
            obj = getattr(obj, part)
        if isinstance(obj, property):
            obj = obj.fget
        if inspect.ismethod(obj):
            obj = obj.__func__
        actual = inspect.signature(obj).parameters
        args = ast.parse(f"def signature({expected}): pass").body[0].args
        P = inspect.Parameter
        positional = [*args.posonlyargs, *args.args]
        required = len(positional) - len(args.defaults)
        want = [
            (
                arg.arg,
                P.POSITIONAL_ONLY if i < len(args.posonlyargs) else P.POSITIONAL_OR_KEYWORD,
                i < required,
            )
            for i, arg in enumerate(positional)
        ]
        if args.vararg:
            want.append((args.vararg.arg, P.VAR_POSITIONAL, True))
        want.extend(
            (a.arg, P.KEYWORD_ONLY, d is None) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        )
        if args.kwarg:
            want.append((args.kwarg.arg, P.VAR_KEYWORD, True))
        found = [(arg.name, arg.kind, arg.default is P.empty) for arg in actual.values()]
        if found != want:
            raise TypeError(
                f"{module.__name__}.{path}{inspect.signature(obj)} differs from eb8b991 ({expected})"
            )
