"""Lossless BF16 FRACTAL_NZ + fused QKV prefill fast-path for Qwen3-VL-32B."""

import os
from contextvars import ContextVar

from . import config

_VARLEN_CTX: ContextVar[tuple[list[int], int] | None] = ContextVar("h3_qwen_varlen_ctx", default=None)
_VARLEN_INSTALLED = False
_CAUSAL_MASK_2048_CACHE: dict[object, object] = {}


def _get_causal_mask_2048(torch_mod, device):
    mask = _CAUSAL_MASK_2048_CACHE.get(device)
    if mask is None:
        mask = torch_mod.triu(torch_mod.ones((2048, 2048), dtype=torch_mod.bool, device=device), diagonal=1)
        _CAUSAL_MASK_2048_CACHE[device] = mask
    return mask


def _env_on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


def _is_plain_bf16_linear(mod, is_quant_fn=None) -> bool:
    w = getattr(mod, "weight", None)
    if w is None or getattr(mod, "bias", None) is not None:
        return False
    if getattr(mod, "quant_config", None) is not None:
        return False
    if is_quant_fn is not None:
        try:
            if is_quant_fn(mod):
                return False
        except Exception:  # noqa: BLE001
            return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return w.device.type == "npu" and str(w.dtype) == "torch.bfloat16" and w.dim() == 2


def _ensure_layer_nz(layer, torch, torch_npu, *, mlp_hooked: bool, is_quant_fn=None):
    """Lazily convert a Qwen3-VL decoder layer's BF16 weights to lossless FRACTAL_NZ in-place (0 extra HBM)."""
    if getattr(layer, "_h3_qwen_nz_done", False):
        return True
    if not _env_on("H3_QWEN_NZ", "1"):
        layer._h3_qwen_nz_done = True
        return False
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None:
        layer._h3_qwen_nz_done = True
        return False
    targets = [
        getattr(attn, "qkv_proj", None),
        getattr(attn, "o_proj", None),
        getattr(mlp, "down_proj", None),
    ]
    if mlp_hooked:
        targets.append(getattr(mlp, "gate_up_proj", None))
    if any(lin is None or not _is_plain_bf16_linear(lin, is_quant_fn) for lin in targets):
        layer._h3_qwen_nz_done = True
        return False
    try:
        torch.npu.config.allow_internal_format = True
        for lin in targets:
            w = lin.weight
            w_t = w.detach().t().contiguous()
            w_nz = torch_npu.npu_format_cast(w_t, 29)
            del w_t
            lin.register_buffer("_h3_bf16_nz", w_nz, persistent=False)
            lin._h3_orig_shape = tuple(w.shape)
            lin.register_parameter("weight", None)
            del w
        layer._h3_qwen_nz_done = True
        layer._h3_qwen_nz_ok = True
        return True
    except Exception as exc:
        if config.STRICT:
            raise
        config.log(f"qwen_turbo NZ cast skipped: {exc!r}")
        layer._h3_qwen_nz_done = True
        layer._h3_qwen_nz_ok = False
        return False


def _linear_nz_or_nd(lin, x, torch, F):
    w_nz = getattr(lin, "_h3_bf16_nz", None)
    if w_nz is not None:
        return torch.matmul(x, w_nz)
    return F.linear(x, lin.weight)


def encoder(m, p):
    """Accelerate Qwen3-VL-32B 50-layer text prefill with lossless BF16 NZ + fused QKV."""
    if not _env_on("H3_QWEN_TURBO", "1"):
        return

    def col_forward(orig):
        def forward(self, input_):
            w_nz = getattr(self, "_h3_bf16_nz", None)
            if w_nz is None:
                return orig(self, input_)
            return m.torch.matmul(input_, w_nz)

        return forward

    def row_forward(orig):
        def forward(self, input_):
            w_nz = getattr(self, "_h3_bf16_nz", None)
            if w_nz is None:
                return orig(self, input_)
            input_parallel = input_ if self.input_is_parallel else input_.split(self.input_size_per_partition, dim=-1)[self._tp_rank].contiguous()
            output_parallel = m.torch.matmul(input_parallel, w_nz)
            if self._tp_size > 1:
                output_parallel = output_parallel.float()
                self.group.all_reduce(output_parallel)
                output_parallel = output_parallel.to(self.output_dtype)
            return output_parallel

        return forward

    def attn_forward(orig):
        def forward(self, hidden_states, position_embeddings):
            varlen = _VARLEN_CTX.get()
            if varlen is not None:
                import torch
                import torch.nn.functional as F
                import torch_npu

                cu_seqlens, max_len_ctx = varlen
                if (
                    hidden_states.device.type != "npu"
                    or hidden_states.ndim != 3
                    or int(hidden_states.shape[0]) != 1
                    or int(hidden_states.shape[1]) != int(cu_seqlens[-1])
                    or int(max_len_ctx) > 2048
                ):
                    raise RuntimeError(
                        f"Qwen varlen shape mismatch: hidden={tuple(hidden_states.shape)} cu_end={cu_seqlens[-1]} max_len={max_len_ctx}"
                    )
                t_len = int(hidden_states.shape[1])
                n_q = int(self.qkv_proj.local_num_heads)
                n_kv = int(self.qkv_proj.local_num_kv_heads)
                hd = int(self.head_dim)
                q_local = n_q * hd
                kv_local = n_kv * hd
                if getattr(self.qkv_proj, "_h3_bf16_nz", None) is not None or getattr(self.qkv_proj, "weight", None) is not None:
                    qkv = _linear_nz_or_nd(self.qkv_proj, hidden_states, torch, F)
                else:
                    qkv = self.qkv_proj(hidden_states)
                query, key, value = qkv.split((q_local, kv_local, kv_local), dim=-1)
                q_bsnd = self.q_norm(query.view(1, t_len, n_q, hd))
                k_bsnd = self.k_norm(key.view(1, t_len, n_kv, hd))
                cos, sin = position_embeddings
                if (
                    cos.ndim == 3
                    and sin.ndim == 3
                    and tuple(int(x) for x in cos.shape) == (1, t_len, hd)
                    and tuple(int(x) for x in sin.shape) == (1, t_len, hd)
                    and cos.device == q_bsnd.device
                    and sin.device == q_bsnd.device
                    and callable(getattr(torch_npu, "npu_rotary_mul", None))
                ):
                    cos_u = cos.unsqueeze(2)
                    sin_u = sin.unsqueeze(2)
                    if cos_u.dtype != q_bsnd.dtype:
                        cos_u = cos_u.to(q_bsnd.dtype)
                    if sin_u.dtype != q_bsnd.dtype:
                        sin_u = sin_u.to(q_bsnd.dtype)
                    q_tnd = torch_npu.npu_rotary_mul(q_bsnd, cos_u, sin_u).squeeze(0)
                    k_tnd = torch_npu.npu_rotary_mul(k_bsnd, cos_u, sin_u).squeeze(0)
                else:
                    q_rot, k_rot = m._apply_rotary_pos_emb(q_bsnd.transpose(1, 2), k_bsnd.transpose(1, 2), cos, sin)
                    q_tnd = q_rot.transpose(1, 2).squeeze(0).contiguous()
                    k_tnd = k_rot.transpose(1, 2).squeeze(0).contiguous()
                v_tnd = value.view(t_len, n_kv, hd).contiguous()
                attn_out = torch_npu.npu_fusion_attention(
                    query=q_tnd,
                    key=k_tnd,
                    value=v_tnd,
                    head_num=n_q,
                    input_layout="TND",
                    atten_mask=_get_causal_mask_2048(torch, hidden_states.device),
                    scale=hd ** -0.5,
                    pre_tockens=2147483647,
                    next_tockens=0,
                    actual_seq_qlen=cu_seqlens,
                    actual_seq_kvlen=cu_seqlens,
                    sparse_mode=3,
                )[0]
                return self.o_proj(attn_out.view(1, t_len, q_local))

            if hidden_states.device.type != "npu" or not _env_on("H3_QWEN_TURBO", "1"):
                return orig(self, hidden_states, position_embeddings)
            has_nz = getattr(self.qkv_proj, "_h3_bf16_nz", None) is not None
            if not has_nz and (
                getattr(self.qkv_proj, "weight", None) is None or not _env_on("H3_QWEN_FUSED_GEMM", "1")
            ):
                return orig(self, hidden_states, position_embeddings)
            import torch
            import torch.nn.functional as F

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_local = self.qkv_proj.local_num_heads * self.head_dim
            kv_local = self.qkv_proj.local_num_kv_heads * self.head_dim
            qkv = _linear_nz_or_nd(self.qkv_proj, hidden_states, torch, F)
            query, key, value = qkv.split((q_local, kv_local, kv_local), dim=-1)
            query_states = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(key.view(hidden_shape)).transpose(1, 2)
            value_states = value.view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = m._apply_rotary_pos_emb(query_states, key_states, cos, sin)
            attn_output = m._scaled_dot_product_attention(query_states, key_states, value_states)
            attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output)

        forward._h3_qwen_varlen_wrapped = True
        return forward

    mlp_hooked = hasattr(m, "MiniMaxH3Qwen3VLTextMLP")
    is_quant_fn = getattr(m, "_is_quantized_linear", None)

    def mlp_forward(orig):
        def forward(self, x):
            w_nz = getattr(self.gate_up_proj, "_h3_bf16_nz", None)
            if w_nz is None or x.device.type != "npu" or not _env_on("H3_QWEN_TURBO", "1"):
                return orig(self, x)
            import torch
            import torch.nn.functional as F

            gate_up = torch.matmul(x, w_nz)
            try:
                import torch_npu
            except ImportError:
                torch_npu = None
            if torch_npu is not None and callable(getattr(torch_npu, "npu_swiglu", None)):
                act = torch_npu.npu_swiglu(gate_up, dim=-1)
            else:
                ip_local = self.gate_up_proj.intermediate_size_per_partition
                gate, up = gate_up.split(ip_local, dim=-1)
                act = F.silu(gate) * up
            return self.down_proj(act)

        return forward

    def layer_forward(orig):
        def forward(self, hidden_states, position_embeddings):
            if (
                hidden_states.device.type == "npu"
                and _env_on("H3_QWEN_TURBO", "1")
                and not getattr(self, "_h3_qwen_nz_done", False)
            ):
                import torch
                import torch_npu

                _ensure_layer_nz(self, torch, torch_npu, mlp_hooked=mlp_hooked, is_quant_fn=is_quant_fn)
            return orig(self, hidden_states, position_embeddings)

        return forward

    def text_model_forward(orig):
        def forward(
            self,
            inputs_embeds,
            positions,
            *,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            rotary_inv_freq=None,
        ):
            was_flushed = getattr(self, "_h3_qwen_nz_flushed", False)
            out = orig(
                self,
                inputs_embeds,
                positions,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds,
                rotary_inv_freq=rotary_inv_freq,
            )
            if (
                not was_flushed
                and inputs_embeds.device.type == "npu"
                and hasattr(self, "layers")
                and len(self.layers) > 0
                and all(getattr(lyr, "_h3_qwen_nz_done", False) for lyr in self.layers)
            ):
                import torch

                if any(getattr(lyr, "_h3_qwen_nz_ok", False) for lyr in self.layers):
                    torch.npu.empty_cache()
                self._h3_qwen_nz_flushed = True
            return out

        return forward

    if hasattr(m, "MiniMaxH3Qwen3VLMergedColumnParallelLinear"):
        p.wrap(m.MiniMaxH3Qwen3VLMergedColumnParallelLinear, "forward", col_forward)
    if hasattr(m, "MiniMaxH3Qwen3VLQKVParallelLinear"):
        p.wrap(m.MiniMaxH3Qwen3VLQKVParallelLinear, "forward", col_forward)
    if hasattr(m, "MiniMaxH3Qwen3VLRowParallelLinear"):
        p.wrap(m.MiniMaxH3Qwen3VLRowParallelLinear, "forward", row_forward)
    global _VARLEN_INSTALLED
    if hasattr(m, "MiniMaxH3Qwen3VLTextAttention"):
        p.wrap(m.MiniMaxH3Qwen3VLTextAttention, "forward", attn_forward)
        _VARLEN_INSTALLED = True
    if mlp_hooked:
        p.wrap(m.MiniMaxH3Qwen3VLTextMLP, "forward", mlp_forward)
    if hasattr(m, "MiniMaxH3Qwen3VLTextDecoderLayer"):
        p.wrap(m.MiniMaxH3Qwen3VLTextDecoderLayer, "forward", layer_forward)
    if hasattr(m, "MiniMaxH3Qwen3VLTextModel"):
        p.wrap(m.MiniMaxH3Qwen3VLTextModel, "forward", text_model_forward)
