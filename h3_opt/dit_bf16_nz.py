"""Lossless BF16 FRACTAL_NZ weight layout preparation for DiT blocks (strict zero quantization)."""

import ctypes
import gc
import os
from types import MethodType

from . import config


def is_packed_linear(linear):
    """Return True if this linear stores a lossless BF16 FRACTAL_NZ transposed weight buffer."""
    import torch

    w_nz = getattr(linear, "_h3_w_bf16_nz", None)
    return w_nz is not None and w_nz.dtype == torch.bfloat16 and w_nz.ndim == 2


def bf16_nz_forward(linear, input_):
    """Native BF16 matmul against lossless FRACTAL_NZ weight (FP32 Cube accumulation, zero quantization)."""
    import torch

    out = torch.matmul(input_, linear._h3_w_bf16_nz)
    if linear._h3_row_parallel and linear.tp_size > 1 and linear.reduce_results:
        from vllm.distributed import tensor_model_parallel_all_reduce

        # Strict FP32 collective reduction (zero BF16 cross-rank SUM accumulation drift).
        out = tensor_model_parallel_all_reduce(out.float()).to(out.dtype)
    return out, None


def pack_linear(linear, *, row_parallel, ops):
    """Convert a 2D BF16 linear weight [N, K] into lossless transposed BF16 FRACTAL_NZ [K, N] in-place."""
    if is_packed_linear(linear):
        return
    weight = linear.weight.detach()
    n, k = weight.shape
    w_t = weight.t().contiguous()
    w_nz = ops.npu_format_cast(w_t, 29)
    del w_t
    w_f32 = weight.float()
    row_l2_max = float(w_f32.norm(dim=1).max().item()) if (n > 0 and k > 0) else 0.0
    abs_max = float(w_f32.abs().max().item()) if (n > 0 and k > 0) else 0.0
    v_row_l2_max = None
    v_abs_max = None
    nh = int(getattr(linear, "num_heads", 0) or 0)
    nkv = int(getattr(linear, "num_kv_heads", 0) or 0)
    hd = int(getattr(linear, "head_size", 0) or 0)
    if (not row_parallel) and nh > 0 and nkv > 0 and hd > 0 and (nh + 2 * nkv) * hd == n:
        v_off = (nh + nkv) * hd
        vw = w_f32[v_off:]
        v_row_l2_max = float(vw.norm(dim=1).max().item())
        v_abs_max = float(vw.abs().max().item())
    del w_f32
    linear.register_buffer("_h3_w_bf16_nz", w_nz, persistent=False)
    linear._h3_row_parallel = row_parallel
    linear._h3_out_features = n
    linear._h3_in_features = k
    linear._h3_row_l2_max = row_l2_max
    linear._h3_abs_max = abs_max
    if v_row_l2_max is not None:
        linear._h3_v_row_l2_max = v_row_l2_max
        linear._h3_v_abs_max = v_abs_max
    linear.forward = MethodType(bf16_nz_forward, linear)
    linear.weight = None


_TP2_NZ_SHAPES = (
    (10752, 5376),
    (5376, 3584),
    (14336, 5376),
    (5376, 7168),
)


def projections(block):
    import torch
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    targets = (
        (block.attn.qkv_proj, QKVParallelLinear, False),
        (block.attn.out_proj, RowParallelLinear, True),
        (block.mlp.fc1, MergedColumnParallelLinear, False),
        (block.mlp.fc2, RowParallelLinear, True),
    )
    for linear, cls, row in targets:
        if is_packed_linear(linear):
            continue
        weight = linear.weight
        if (
            not isinstance(linear, cls)
            or linear.bias is not None
            or not linear.return_bias
            or linear.quant_config is not None
            or hasattr(linear, "lora_a_stacked")
            or (row and not linear.input_is_parallel)
            or (not row and linear.gather_output)
            or weight is None
            or weight.device.type != "npu"
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (linear.output_size_per_partition, linear.input_size_per_partition)
        ):
            raise ValueError(f"Unexpected {cls.__name__} local shard in DiT block {block.layer_index}")
    return [(linear, row) for linear, _, row in targets]


def swiglu_forward(act_fn, x):
    if x.device.type == "npu":
        import torch_npu

        return torch_npu.npu_swiglu(x, dim=-1)
    return act_fn._h3_orig_forward(x)


def prepare_block(block, cfg, *, direct=False):
    """Prepare a DiT block with lossless BF16 FRACTAL_NZ weights and native BF16 SwiGLU."""
    import torch
    import torch_npu

    pack = cfg.dit_bf16_nz and block.layer_index not in cfg.dit_w8a8_skip_layers
    if not (pack or direct):
        return
    targets = projections(block)
    with torch.inference_mode():
        if pack:
            torch.npu.config.allow_internal_format = True
            for linear, row in targets:
                pack_linear(linear, row_parallel=row, ops=torch_npu)
        act_fn = getattr(block.mlp, "act_fn", None)
        if (
            act_fn is not None
            and type(act_fn).__name__ == "SiluAndMul"
            and not hasattr(act_fn, "_h3_orig_forward")
            and hasattr(torch_npu, "npu_swiglu")
        ):
            act_fn._h3_orig_forward = act_fn.forward
            act_fn.forward = MethodType(swiglu_forward, act_fn)


def transformer(m, p):
    boot = config.BOOT
    use_fa4 = boot.fa_mode == "fa4_bf16"
    if not (boot.dit_bf16_nz or use_fa4):
        return
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks

    from .contracts import validate_live

    validate_live(minimax_h3_blocks)

    def wrap(orig):
        def run(self, *, pdd_step=None, **kwargs):
            if not getattr(self, "_h3_packing_ready", False):
                from .dit_sp_mod import has_adapter
                from .dit_sync_and_refiner import _cpu_group, _vote

                pc = self.parallel_config
                eligible = (
                    not self.arch.audio_enabled
                    and len(self.blocks) == 50
                    and self.controlnet is None
                    and pc.tensor_parallel_size == 2
                    and pc.sequence_parallel_size == 1
                    and not pc.use_hsdp
                    and kwargs["x"].device.type == "npu"
                    and not m.torch.is_grad_enabled()
                    and not any(has_adapter(child) for child in self.blocks.modules())
                )
                if m.torch.distributed.is_initialized():
                    supported, cpu_group = _cpu_group()
                    if supported:
                        eligible = _vote([int(eligible)], cpu_group)[0]
                if not eligible:
                    return orig(self, pdd_step=pdd_step, **kwargs)
                for i, block in enumerate(self.blocks):
                    if i != block.layer_index:
                        raise ValueError("Image DiT block order differs from eb8b991")
                    if use_fa4 or i not in boot.dit_w8a8_skip_layers:
                        projections(block)
                for block in self.blocks:
                    prepare_block(block, boot, direct=use_fa4)
                if hasattr(m.torch, "npu") and m.torch.npu.is_available():
                    if boot.aiv_kernels:
                        from ._aiv_loader import get_aiv

                        get_aiv()
                    if boot.fa_mode == "fa4_bf16":
                        from ._sage_loader import get_sage

                        get_sage()
                        from ._vae_qkv_loader import get_vae_qkv

                        get_vae_qkv()
                    m.torch.npu.empty_cache()
                gc.collect()
                if os.name == "posix":
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except (OSError, AttributeError):
                        pass
                self._h3_packing_ready = True
                config.log(
                    f"Finalized 50 DiT blocks (PURE_BF16_NZ={boot.dit_bf16_nz}, "
                    f"W8A8=False, FA={boot.fa_mode}, AIV={boot.aiv_kernels})"
                )
            return orig(self, pdd_step=pdd_step, **kwargs)

        return run

    p.wrap(m.MiniMaxH3DiTModel, "forward", wrap)
