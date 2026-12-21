"""On-demand lock-guarded AscendC compiler, self-test, and loader for h3_aiv_npu v7 (Pure-BF16)."""

import glob
import hashlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sysconfig
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

_LOCK = threading.Lock()
_LOADED = False
_MODULE = None

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_SRC_FILES = ("h3_aiv_launch.h", "h3_aiv_kernels.cpp", "h3_aiv_api.cpp")


def _resolve_src_dir():
    for candidate in (_NATIVE_DIR / "h3_aiv_v7", _NATIVE_DIR):
        if all((candidate / name).is_file() for name in _SRC_FILES):
            return candidate
    return None


_REQUIRED_SYMBOLS = (
    "mod_5376",
    "qkv_bnsd",
    "qkv_bnsd_bf16_scaled",
    "bf16_nz_interleave_n",
    "bf16_nz_cat_k",
    "vae_qkv_bsnd",
    "vae_sr_rms_bf16",
    "swiglu_bf16",
    "bf16_nchw_to_nhwc_u8",
    "vae_tiles_blend_to_nhwc_u8",
    "raw_nd_u8_view",
    "set_aiv_nblk",
    "get_aiv_nblk",
)


def _find_bisheng():
    found = shutil.which("bisheng")
    if found:
        return found
    candidates = []
    for env in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env)
        if val:
            candidates.append(Path(val) / "bin" / "bisheng")
    candidates.extend(
        (
            Path("/usr/local/Ascend/cann/bin/bisheng"),
            Path("/usr/local/Ascend/ascend-toolkit/latest/bin/bisheng"),
        )
    )
    for pattern in ("/usr/local/Ascend/cann*/bin/bisheng", "/home/*/Ascend/cann*/bin/bisheng"):
        candidates.extend(Path(p) for p in sorted(glob.glob(pattern), reverse=True))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _find_cann_home(compiler):
    triplet = platform.machine() + "-linux"
    candidates = [os.environ.get(k) for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")]
    candidates.extend(str(p) for p in Path(compiler).resolve().parents)
    for raw in candidates:
        if not raw:
            continue
        root = Path(raw)
        if (
            (root / "compiler" / "tikcpp" / "include").is_dir()
            or (root / triplet / "tikcpp" / "include").is_dir()
            or (root / "toolkit" / "toolchain" / "hcc" / "bin").is_dir()
        ):
            return root
    return None


def _compiler_signature(compiler):
    try:
        res = subprocess.run([compiler, "--version"], check=False, capture_output=True, text=True, timeout=5)
        txt = (res.stdout or res.stderr).strip()
        return txt.splitlines()[0].strip() if txt else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cache_key(src_dir, compiler, home, torch, torch_npu):
    h = hashlib.sha256()
    for name in _SRC_FILES:
        h.update(name.encode())
        h.update((src_dir / name).read_bytes())
    meta = "|".join(
        (
            str(Path(compiler).resolve()),
            _compiler_signature(compiler),
            str(Path(home).resolve()),
            torch.__version__,
            getattr(torch_npu, "__version__", ""),
            str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
            sysconfig.get_config_var("EXT_SUFFIX") or ".so",
            platform.machine(),
            f"l2b={1 if os.environ.get('H3_ENABLE_L2_BYPASS', '1') != '0' else 0}",
            f"mod_l2b={1 if os.environ.get('H3_MODOUT_L2_BYPASS', '0') == '1' else 0}",
            f"mod_br_l2b={1 if os.environ.get('H3_MOD_BR_L2_BYPASS', '0') != '0' else 0}",
            f"mod5376_mode={os.environ.get('H3_V49_MOD5376_MODE', '1').strip() or '1'}",
        )
    )
    h.update(meta.encode())
    return h.hexdigest()[:16]


def _compile_extension(src_dir, compiler, home, out_path, torch, torch_npu):
    t0 = time.monotonic()
    triplet = platform.machine() + "-linux"
    arch = home / triplet
    torch_dir = Path(torch.__file__).parent
    npu_dir = Path(torch_npu.__file__).parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    tv = tuple(map(int, match.groups())) if match else (2, 1)
    host_std = "-std=c++20" if tv >= (2, 14) else "-std=c++17"

    incl = [
        src_dir,
        home / "compiler" / "tikcpp" / "include",
        arch / "tikcpp" / "include",
        arch / "ascendc" / "include" / "basic_api" / "interface",
        arch / "ascendc" / "include" / "basic_api" / "impl",
        arch / "asc" / "include",
        home / "include",
        home / "pkg_inc",
        home / "runtime" / "include",
    ]
    incl = [p for p in incl if p.is_dir()]
    host_incl = [
        *incl,
        Path(sysconfig.get_path("include")),
        torch_dir / "include",
        torch_dir / "include" / "torch" / "csrc" / "api" / "include",
        npu_dir / "include",
    ]
    host_incl = [p for p in host_incl if p.is_dir()]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aiv7-build-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        common = [compiler, "-O2", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
        l2_bypass = 1 if os.environ.get("H3_ENABLE_L2_BYPASS", "1") != "0" else 0
        mod_l2_bypass = 1 if os.environ.get("H3_MODOUT_L2_BYPASS", "0") == "1" else 0
        mod_br_l2_bypass = 1 if os.environ.get("H3_MOD_BR_L2_BYPASS", "0") != "0" else 0
        _m5376 = os.environ.get("H3_V49_MOD5376_MODE", "1").strip() or "1"
        if _m5376 not in ("0", "1", "2"):
            raise ValueError(f"Invalid H3_V49_MOD5376_MODE={_m5376!r}; expected 0, 1, or 2")
        dev_base = [
            *common,
            "-x",
            "asc",
            "--npu-arch=dav-2201",
            "-std=c++17",
            f"-DH3_ENABLE_L2_BYPASS={l2_bypass}",
            f"-DH3_MODOUT_L2_BYPASS={mod_l2_bypass}",
            f"-DH3_MOD_BR_L2_BYPASS={mod_br_l2_bypass}",
            f"-DH3_V49_MOD5376_MODE={_m5376}",
            *(f"-I{p}" for p in incl),
        ]
        dev_cmd = [*dev_base, "-c", str(src_dir / "h3_aiv_kernels.cpp"), "-o", str(d / "kernels.o")]
        host_cmd = [
            *common,
            host_std,
            *(f"-I{p}" for p in host_incl),
            "-c",
            str(src_dir / "h3_aiv_api.cpp"),
            "-o",
            str(d / "api.o"),
        ]

        def _run(cmd):
            res = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if res.returncode != 0:
                msg = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(f"bisheng failed ({res.returncode}) on {cmd[-3]}:\n{msg[-2000:]}")
            return res

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(_run, (dev_cmd, host_cmd)))

        link_dirs = [
            p
            for p in (
                arch / "lib64",
                home / "compiler" / "lib64",
                home / "lib64",
                npu_dir / "lib",
                torch_dir / "lib",
            )
            if p.is_dir()
        ]
        staged = d / out_path.name
        subprocess.run(
            [
                compiler,
                "--npu-arch=dav-2201",
                "-shared",
                "-fPIC",
                str(d / "kernels.o"),
                str(d / "api.o"),
                "-Wl,-s",
                *(f"-L{p}" for p in link_dirs),
                "-lascendcl",
                "-ltorch_npu",
                "-ltorch_python",
                "-o",
                str(staged),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        staged.replace(out_path)
    config.log(f"Built h3_aiv_npu v7 at {out_path} in {time.monotonic() - t0:.2f}s")


def _self_test(mod, torch, torch_npu):
    """Self-test strictly Pure-BF16 / FP32 AIV kernels (zero quantization, zero FP16)."""
    dev = torch.device("npu", torch.npu.current_device())
    with torch.inference_mode():
        torch.npu.config.allow_internal_format = True
        # 1. Pure-BF16 mod_5376 (including non-4-aligned tail rows to guard DMA bounds)
        for m in (63, 64):
            h = 5376
            res = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
            br = torch.randn((m, h), device=dev, dtype=torch.bfloat16) * 0.25
            gate = torch.randn((2, h), device=dev, dtype=torch.bfloat16) * 0.5
            sh = torch.randn((2, h), device=dev, dtype=torch.bfloat16) * 0.2
            sc = torch.randn((2, h), device=dev, dtype=torch.bfloat16) * 0.2
            w = torch.ones((h,), device=dev, dtype=torch.bfloat16)
            idx = torch.zeros((m,), device=dev, dtype=torch.int64)
            idx[m // 2 :] = 1
            res_out = torch.empty_like(res)
            mod_out = torch.empty_like(res)
            mod.mod_5376(res_out, mod_out, res, gate, br, w, sh, sc, idx, 1e-6, 0)
            res_ref = (res.float() + gate[idx].float() * br.float()).to(torch.bfloat16)
            if not torch.equal(res_out, res_ref):
                raise RuntimeError(f"mod_5376 res_out mismatch (m={m})")
            rms_ref = torch.rsqrt(res_ref.float().square().mean(dim=-1, keepdim=True) + 1e-6)
            mod_ref = (res_ref.float() * rms_ref * w.float() * (1.0 + sc[idx].float()) + sh[idx].float()).to(
                torch.bfloat16
            )
            cos = torch.nn.functional.cosine_similarity(
                mod_out.float().reshape(1, -1), mod_ref.float().reshape(1, -1)
            ).item()
            if not (cos >= 0.9999):
                raise RuntimeError(f"mod_5376 cosine too low (m={m}): {cos:.7f}")

        # 2. Pure-BF16 qkv_bnsd_bf16_scaled (56H + tail zeroing)
        used, padded, n = 193, 256, 56
        qkv = torch.randn((padded, 3 * n * 128), device=dev, dtype=torch.bfloat16) * 0.25
        rope = torch.randn((padded, 96), device=dev, dtype=torch.bfloat16) * 0.5
        qw = torch.ones((128,), device=dev, dtype=torch.bfloat16)
        kw = torch.ones((128,), device=dev, dtype=torch.bfloat16)
        bq = torch.full((1, n, padded, 128), 7.0, device=dev, dtype=torch.bfloat16)
        bk = torch.full((1, n, padded, 128), 7.0, device=dev, dtype=torch.bfloat16)
        bv = torch.full((1, n, padded, 128), 7.0, device=dev, dtype=torch.bfloat16)
        mod.qkv_bnsd_bf16_scaled(qkv, rope, qw, kw, bq, bk, bv, used, padded, 1e-6, 128**-0.5)
        if bq[:, :, used:].abs().max().item() != 0.0 or bv[:, :, used:].abs().max().item() != 0.0:
            raise RuntimeError("qkv_bnsd_bf16_scaled tail zeroing failed")

        # 3. Bit-exact bf16_nz_interleave_n & bf16_nz_cat_k
        wa = torch.randn((192, 64), device=dev, dtype=torch.bfloat16) * 0.1
        wb = torch.randn((192, 64), device=dev, dtype=torch.bfloat16) * 0.1
        wa_nz = torch_npu.npu_format_cast(wa.t().contiguous(), 29)
        wb_nz = torch_npu.npu_format_cast(wb.t().contiguous(), 29)
        dst_n = torch_npu.npu_format_cast(torch.empty((64, 384), device=dev, dtype=torch.bfloat16), 29)
        mod.bf16_nz_interleave_n(wa_nz, wb_nz, dst_n, 3, 4 * 4)
        p0a, p1a, p2a = wa.split(64, dim=0)
        p0b, p1b, p2b = wb.split(64, dim=0)
        ref_n = torch.cat((p0a, p0b, p1a, p1b, p2a, p2b), dim=0).t().contiguous()
        x_t = torch.randn((16, 64), device=dev, dtype=torch.bfloat16)
        if (
            torch.matmul(x_t, dst_n).float() - torch.matmul(x_t, torch_npu.npu_format_cast(ref_n, 29)).float()
        ).abs().max().item() != 0.0:
            raise RuntimeError("bf16_nz_interleave_n parity mismatch")
        dst_k = torch_npu.npu_format_cast(torch.empty((128, 192), device=dev, dtype=torch.bfloat16), 29)
        mod.bf16_nz_cat_k(wa_nz, wb_nz, dst_k, 12, 4)
        ref_k = torch.cat((wa, wb), dim=1).t().contiguous()
        x_k = torch.randn((16, 128), device=dev, dtype=torch.bfloat16)
        if (
            torch.matmul(x_k, dst_k).float() - torch.matmul(x_k, torch_npu.npu_format_cast(ref_k, 29)).float()
        ).abs().max().item() != 0.0:
            raise RuntimeError("bf16_nz_cat_k parity mismatch")

        # 4. Pure-BF16 VAE kernels (vae_qkv_bsnd with non-identity 2D partial RoPE, vae_sr_rms_bf16, blend)
        vqkv = torch.randn((2, 32, 16 * 192), device=dev, dtype=torch.bfloat16)
        vtheta = torch.randn((1, 32, 1, 16), device=dev, dtype=torch.float32).repeat(1, 1, 1, 2)
        vcos = torch.cos(vtheta).to(torch.bfloat16).contiguous()
        vsin = torch.sin(vtheta).to(torch.bfloat16).contiguous()
        vq = torch.empty((2, 32, 16, 64), device=dev, dtype=torch.bfloat16)
        vk = torch.empty((2, 32, 16, 64), device=dev, dtype=torch.bfloat16)
        vv = torch.empty((2, 32, 16, 64), device=dev, dtype=torch.bfloat16)
        mod.vae_qkv_bsnd(vqkv, vcos, vsin, vq, vk, vv, 2, 32, 1e-6)
        if not (torch.isfinite(vq).all().item() and torch.isfinite(vk).all().item() and torch.isfinite(vv).all().item()):
            raise RuntimeError("vae_qkv_bsnd produced NaN/Inf")
        rq, rk, rv = vqkv.view(2, 32, 16, 3, 64).unbind(dim=3)
        rq_f = rq.float() * torch.rsqrt(rq.float().square().mean(-1, keepdim=True) + 1e-6)
        rk_f = rk.float() * torch.rsqrt(rk.float().square().mean(-1, keepdim=True) + 1e-6)
        vc_f, vs_f = vcos[..., :16].float(), vsin[..., :16].float()
        rq_ref = torch.cat(
            (
                rq_f[..., :16] * vc_f - rq_f[..., 16:32] * vs_f,
                rq_f[..., 16:32] * vc_f + rq_f[..., :16] * vs_f,
                rq_f[..., 32:],
            ),
            dim=-1,
        )
        rk_ref = torch.cat(
            (
                rk_f[..., :16] * vc_f - rk_f[..., 16:32] * vs_f,
                rk_f[..., 16:32] * vc_f + rk_f[..., :16] * vs_f,
                rk_f[..., 32:],
            ),
            dim=-1,
        )
        if not (
            torch.nn.functional.cosine_similarity(vq.float().reshape(1, -1), rq_ref.reshape(1, -1)).item() >= 0.9999
            and torch.nn.functional.cosine_similarity(vk.float().reshape(1, -1), rk_ref.reshape(1, -1)).item() >= 0.9999
            and torch.equal(vv, rv)
        ):
            raise RuntimeError("vae_qkv_bsnd RoPE/norm/V parity mismatch")

        vr_in = torch.randn((64, 1024), device=dev, dtype=torch.bfloat16) * 0.5
        vb_in = torch.randn((64, 1024), device=dev, dtype=torch.bfloat16) * 0.5
        vsw = torch.randn((1024,), device=dev, dtype=torch.bfloat16) * 0.5
        vnw = torch.ones((1024,), device=dev, dtype=torch.bfloat16)
        vr_out = torch.empty_like(vr_in)
        vh_out = torch.empty_like(vr_in)
        mod.vae_sr_rms_bf16(vr_out, vh_out, vr_in, vb_in, vsw, vnw, 1e-6, 0)
        vr_ref = (vr_in.float() + vb_in.float() * vsw.float()).to(torch.bfloat16)
        vh_ref = (
            vr_ref.float() * torch.rsqrt(vr_ref.float().square().mean(-1, keepdim=True) + 1e-6) * vnw.float()
        ).to(torch.bfloat16)
        if (
            torch.nn.functional.cosine_similarity(
                vr_out.float().reshape(1, -1), vr_ref.float().reshape(1, -1)
            ).item()
            < 0.9999
            or torch.nn.functional.cosine_similarity(
                vh_out.float().reshape(1, -1), vh_ref.float().reshape(1, -1)
            ).item()
            < 0.9999
        ):
            raise RuntimeError("vae_sr_rms_bf16 parity mismatch")

        pix = torch.randn((1, 3, 16, 16), device=dev, dtype=torch.bfloat16) * 0.5
        dst_u8 = torch.empty((1, 16, 16, 3), device=dev, dtype=torch.uint8)
        mod.bf16_nchw_to_nhwc_u8(pix, dst_u8, 0.229, 0.224, 0.225, 0.485, 0.456, 0.406)

        gh, gw, tpx, opx = 2, 2, 64, 16
        step = tpx - opx
        oh, ow = (gh - 1) * step + tpx, (gw - 1) * step + tpx
        tiles_t = torch.randn((gh * gw, (tpx // 16) * (tpx // 16), 768), device=dev, dtype=torch.bfloat16) * 0.5
        out_u8_t = torch.empty((oh, ow, 3), device=dev, dtype=torch.uint8)
        mod.vae_tiles_blend_to_nhwc_u8(tiles_t, out_u8_t, gh, gw, tpx, opx)
        t4 = tiles_t.view(gh, gw, tpx // 16, tpx // 16, 3, 16, 16).permute(0, 1, 4, 2, 5, 3, 6).reshape(
            gh, gw, 3, tpx, tpx
        )
        blended = t4.clone()
        vw = (torch.arange(opx, device=dev, dtype=torch.bfloat16) / opx).view(1, 1, 1, opx, 1)
        blended[1:, :, :, :opx, :] = t4[:-1, :, :, -opx:, :] * (1.0 - vw) + t4[1:, :, :, :opx, :] * vw
        hw = (torch.arange(opx, device=dev, dtype=torch.bfloat16) / opx).view(1, 1, 1, 1, opx)
        blended[:, 1:, :, :, :opx] = t4[:, :-1, :, :, -opx:] * (1.0 - hw) + blended[:, 1:, :, :, :opx] * hw
        canvas = torch.empty((3, oh, ow), device=dev, dtype=torch.bfloat16)
        for rr in range(gh):
            for cc in range(gw):
                canvas[:, rr * step : rr * step + tpx, cc * step : cc * step + tpx] = blended[rr, cc]
        std_bf = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.bfloat16).view(3, 1, 1)
        mean_bf = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.bfloat16).view(3, 1, 1)
        ref_blend = (
            (canvas * std_bf + mean_bf).float().clamp(0.0, 1.0).mul(255.0).to(torch.uint8).permute(1, 2, 0).contiguous()
        )
        if (out_u8_t.int() - ref_blend.int()).abs().max().item() > 1:
            raise RuntimeError("vae_tiles_blend_to_nhwc_u8 parity mismatch")

        # 5. Pure-BF16 swiglu_bf16 parity (DiT 14336, TP2 7168, VAE 4096) + extreme-value safety
        for sw_rows, sw_half in ((64, 14336), (32, 7168), (64, 4096)):
            fc1_in = torch.randn((sw_rows, 2 * sw_half), device=dev, dtype=torch.bfloat16) * 0.5
            sw_out = torch.empty((sw_rows, sw_half), device=dev, dtype=torch.bfloat16)
            mod.swiglu_bf16(fc1_in, sw_out)
            g_f = fc1_in[:, :sw_half].float()
            u_f = fc1_in[:, sw_half:].float()
            sw_ref = (torch.nn.functional.silu(g_f) * u_f).to(torch.bfloat16)
            sw_cos = torch.nn.functional.cosine_similarity(
                sw_out.float().reshape(1, -1), sw_ref.float().reshape(1, -1)
            ).item()
            sw_max = (sw_out.float() - sw_ref.float()).abs().max().item()
            if sw_cos <= 0.99999 or sw_max > 0.02:
                raise RuntimeError(
                    f"swiglu_bf16 parity mismatch (half_dim={sw_half}): cos={sw_cos:.7f}, max_diff={sw_max:.6f}"
                )
        ext_in = torch.zeros((2, 256), device=dev, dtype=torch.bfloat16)
        ext_in[:, :64] = -120.0
        ext_in[:, 64:128] = 120.0
        ext_in[:, 128:] = 0.25
        ext_out = torch.empty((2, 128), device=dev, dtype=torch.bfloat16)
        mod.swiglu_bf16(ext_in, ext_out)
        if not torch.isfinite(ext_out).all().item():
            raise RuntimeError("swiglu_bf16 produced NaN/Inf on extreme values")
        if ext_out[:, :64].float().abs().max().item() != 0.0 or (ext_out[:, 64:].float() - 30.0).abs().max().item() > 0.5:
            raise RuntimeError(
                f"swiglu_bf16 extreme-value parity mismatch: neg_max={ext_out[:, :64].float().abs().max().item():.3e}"
            )

        # 6. Zero-copy raw_nd_u8_view on FRACTAL_NZ tensor (safe ND alias for HCCL P2P)
        nz_probe = torch_npu.npu_format_cast(torch.randn((64, 64), device=dev, dtype=torch.bfloat16), 29)
        u8_view = mod.raw_nd_u8_view(nz_probe)
        if (
            u8_view.dtype != torch.uint8
            or u8_view.data_ptr() != nz_probe.data_ptr()
            or u8_view.numel() != nz_probe.numel() * nz_probe.element_size()
            or torch_npu.get_npu_format(u8_view) != 2
        ):
            raise RuntimeError(
                f"raw_nd_u8_view contract mismatch: ptr_eq={u8_view.data_ptr() == nz_probe.data_ptr()} "
                f"fmt={torch_npu.get_npu_format(u8_view)} numel={u8_view.numel()}"
            )
        torch.npu.synchronize()


def _load_locked():
    if os.name != "posix":
        return None
    src_dir = _resolve_src_dir()
    if src_dir is None:
        return None
    try:
        import torch
        import torch_npu
    except ImportError:
        return None
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None

    compiler = _find_bisheng()
    if not compiler:
        config.log("h3_aiv_npu disabled: bisheng compiler not found")
        return None
    home = _find_cann_home(compiler)
    if home is None:
        config.log("h3_aiv_npu disabled: CANN toolkit root not found")
        return None

    import fcntl

    key = _cache_key(src_dir, compiler, home, torch, torch_npu)
    cache_root = Path(os.environ.get("H3_AIV_CACHE_DIR", "/tmp/h3_aiv_v7_cache"))
    out_dir = cache_root / key
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_name = "h3_aiv_npu" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    so_path = out_dir / ext_name
    lock_path = out_dir / ".build.lock"

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not so_path.is_file():
                _compile_extension(src_dir, compiler, home, so_path, torch, torch_npu)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location("h3_aiv_npu", so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [name for name in _REQUIRED_SYMBOLS if not callable(getattr(mod, name, None))]
    if missing:
        raise RuntimeError(f"h3_aiv_npu missing symbols: {missing}")
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        vec_cores = int(getattr(props, "vector_core_num", 40) or 40)
        if 1 <= vec_cores <= 64:
            mod.set_aiv_nblk(vec_cores)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        config.log(f"AIV vector_core_num probe fell back to 40: {exc!r}")
    _self_test(mod, torch, torch_npu)
    config.log(f"Loaded and self-tested h3_aiv_npu v7 ({so_path.name}, aiv_nblk={mod.get_aiv_nblk()})")
    return mod


def get_aiv():
    """Return the verified h3_aiv_npu module, or None to fall back to Triton/torch_npu."""
    global _LOADED, _MODULE
    if _LOADED:
        return _MODULE
    with _LOCK:
        if _LOADED:
            return _MODULE
        try:
            _MODULE = _load_locked()
        except Exception as exc:
            if config.STRICT:
                raise
            config.log(f"h3_aiv_npu unavailable, falling back to Triton/torch_npu: {exc!r}")
            _MODULE = None
        _LOADED = True
        return _MODULE
