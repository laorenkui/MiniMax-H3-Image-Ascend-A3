"""Execute the production Pure-BF16 Triton kernels' indexing and arithmetic on CPU."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


class Pointer:
    def __init__(self, storage, offset=0):
        self.storage, self.offset = storage, offset

    @classmethod
    def from_tensor(cls, t):
        size = t.untyped_storage().nbytes() // t.element_size() - t.storage_offset()
        return cls(t.as_strided((size,), (1,)))

    def __add__(self, offset):
        return Pointer(self.storage, self.offset + offset)

    def locations(self, mask):
        offsets = torch.as_tensor(self.offset)
        valid = torch.broadcast_to(torch.as_tensor(mask), offsets.shape)
        selected = offsets[valid]
        if selected.numel():
            assert selected.min() >= 0 and selected.max() < self.storage.numel(), (
                "Unmasked out-of-bounds access"
            )
        return offsets, valid, selected


class TileLanguage:
    constexpr = int
    float32, float16, bfloat16, uint8, int64 = (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.uint8,
        torch.int64,
    )
    arange, rsqrt, sum, static_range, maximum, minimum = (
        staticmethod(torch.arange),
        staticmethod(torch.rsqrt),
        staticmethod(torch.sum),
        range,
        staticmethod(torch.maximum),
        staticmethod(torch.minimum),
    )

    @staticmethod
    def cdiv(n, d):
        return (n + d - 1) // d

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def load(p, mask=True, other=0.0):
        offsets, valid, selected = p.locations(mask)
        result = torch.full(offsets.shape, other, dtype=p.storage.dtype)
        result[valid] = p.storage[selected]
        return result

    @staticmethod
    def store(p, value, mask=True):
        offsets, valid, selected = p.locations(mask)
        p.storage[selected] = torch.broadcast_to(value, offsets.shape)[valid]


def load_cpu_kernels():
    tl = TileLanguage()

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def launch(*args, **kw):
                args = [Pointer.from_tensor(t) if torch.is_tensor(t) else t for t in args]
                g0 = grid[0]
                g1 = grid[1] if len(grid) > 1 else 1
                for tile in range(g0):
                    for head in range(g1):
                        tl.program = (tile, head)
                        self.fn(*args, **kw)

            return launch

    triton = SimpleNamespace(jit=Kernel, cdiv=lambda n, d: (n + d - 1) // d)
    path = Path(__file__).resolve().parents[1] / "h3_opt/_triton.py"
    spec = importlib.util.spec_from_file_location("cpu_h3_triton", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}):
        spec.loader.exec_module(module)
    return module


def check_layouts():
    kernels = load_cpu_kernels()
    torch.manual_seed(842)

    # 1. Pure-BF16 VAE RMSNorm (dim=1024, FP32 accumulation)
    rows = 19
    x = torch.randn(rows, 1024).bfloat16()
    w = torch.randn(1024).bfloat16()
    out = torch.full_like(x, float("nan"))
    eps = 1e-6
    kernels._vae_rmsnorm_1024_p40[(4,)](out, x, w, rows, EPS=eps, BLOCK_M=8, PROGS=4)
    xf = x.float()
    ref_norm = (xf * (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * w.float()).bfloat16()
    torch.testing.assert_close(out, ref_norm, rtol=0, atol=0)

    # 2. Pure-BF16 VAE LayerScale residual + RMSNorm (exact BF16 intermediate rounding)
    y = torch.randn(rows, 1024).bfloat16()
    scale = torch.randn(1024).bfloat16()
    res_out = torch.full_like(x, float("nan"))
    norm_out = torch.full_like(x, float("nan"))
    kernels._vae_scale_res_rmsnorm_1024_p40[(4,)](
        res_out, norm_out, x, y, scale, w, rows, EPS=eps, BLOCK_M=8, PROGS=4
    )
    prod = (y.float() * scale.float()).bfloat16().float()
    ref_res = (x.float() + prod).bfloat16()
    rf = ref_res.float()
    ref_rn = (rf * (rf.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * w.float()).bfloat16()
    torch.testing.assert_close(res_out, ref_res, rtol=0, atol=0)
    torch.testing.assert_close(norm_out, ref_rn, rtol=0, atol=0)

    # 3. Pure-BF16 VAE QKV BSND (FP32 RMSNorm + Partial-32 RoPE)
    batch, seq = 2, 11
    qkv = torch.randn(batch, seq, 16, 192).bfloat16()
    angles = torch.randn(seq, 16)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).bfloat16().contiguous()
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).bfloat16().contiguous()
    qo = torch.full((batch, seq, 16, 64), float("nan"), dtype=torch.bfloat16)
    ko = torch.full((batch, seq, 16, 64), float("nan"), dtype=torch.bfloat16)
    vo = torch.full((batch, seq, 16, 64), float("nan"), dtype=torch.bfloat16)
    kernels._vae_qkv_std_bsnd_p40[(3,)](
        qkv.contiguous(), cos, sin, qo, ko, vo, batch, seq, EPS=eps, BLOCK_S=4, PROGS=3
    )
    q_ref, k_ref, v_ref = qkv.split(64, dim=-1)
    torch.testing.assert_close(vo, v_ref, rtol=0, atol=0)
    c16 = cos[:, :16].bfloat16().float()[None, :, None, :]
    s16 = sin[:, :16].bfloat16().float()[None, :, None, :]
    for got, raw in ((qo, q_ref), (ko, k_ref)):
        raw_f = raw.float()
        nrm = (raw_f * (raw_f.square().mean(dim=-1, keepdim=True) + eps).rsqrt()).bfloat16()
        n0, n1, n2 = nrm[..., :16].float(), nrm[..., 16:32].float(), nrm[..., 32:]
        exp = torch.cat(((n0 * c16 - n1 * s16).bfloat16(), (n1 * c16 + n0 * s16).bfloat16(), n2), dim=-1)
        torch.testing.assert_close(got, exp, rtol=0, atol=0)

    print("PASS Pure-BF16 Triton kernel bodies on CPU (VAE RMSNorm, LayerScale+RMSNorm, QKV+RoPE BSND)")
