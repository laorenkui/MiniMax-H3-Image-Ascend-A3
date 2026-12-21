"""On-demand lock-guarded AscendC+CATLASS compiler, self-test, and loader for h3_vae_qkv (Pure-BF16/FP32)."""

import fcntl
import hashlib
import importlib.util
import math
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
_PLANS = {}  # (dev_idx, stream_ptr) -> Plan

_NATIVE_DIR = Path(__file__).resolve().parent / "_native" / "h3_vae_turbo"
_SRC_FILE = "h3_vae_qkv.cpp"
_MOD_NAME = "h3_vae_qkv_npu"


def _cache_dir():
    raw = os.environ.get("H3_VAE_QKV_CACHE_DIR", "").strip()
    if raw:
        return Path(raw)
    sage_raw = os.environ.get("H3_SAGE_CACHE_DIR", "").strip()
    if sage_raw:
        return Path(sage_raw) / "vae_qkv"
    return Path.home() / ".cache" / "h3_vae_qkv"


def _load_so(path: Path):
    spec = importlib.util.spec_from_file_location(_MOD_NAME, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {_MOD_NAME} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_qkv(src_path: Path, out_dir: Path, l2_bypass: str, compiler: str, home: Path, catlass_inc: Path, flash_dir: Path, torch, torch_npu):
    triplet = platform.machine() + "-linux"
    arch = home / triplet
    torch_dir = Path(torch.__file__).parent
    npu_dir = Path(torch_npu.__file__).parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    m = re.match(r"(\d+)\.(\d+)", torch.__version__)
    tv = tuple(map(int, m.groups())) if m else (2, 1)
    host_std = "-std=c++20" if tv >= (2, 14) else "-std=c++17"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    h = hashlib.sha256()
    h.update(src_path.read_bytes())
    srcpack = Path(__file__).resolve().parent / "_native" / "h3_sage_v7.srcpack"
    if srcpack.is_file():
        h.update(srcpack.read_bytes())
    for dep in (flash_dir / "fwd_resource.hpp", flash_dir / "host_compat.hpp"):
        if dep.is_file():
            h.update(dep.read_bytes())
    try:
        comp_ver = subprocess.run([compiler, "--version"], check=False, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:  # noqa: BLE001
        comp_ver = ""
    h.update(
        "|".join(
            (
                _MOD_NAME,
                f"l2b={l2_bypass}",
                str(Path(compiler).resolve()),
                comp_ver,
                str(home.resolve()),
                host_std,
                torch.__version__,
                getattr(torch_npu, "__version__", ""),
                str(abi),
                ext_suffix,
                platform.machine(),
            )
        ).encode()
    )
    out_path = out_dir / f"{_MOD_NAME}_{h.hexdigest()[:16]}{ext_suffix}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        return out_path

    incl = [
        home / "compiler" / "tikcpp" / "include",
        arch / "tikcpp" / "include",
        home / "include",
        home / "pkg_inc",
        home / "pkg_inc" / "profiling",
        home / "runtime" / "include",
        home / "include" / "experiment" / "runtime",
        home / "include" / "experiment" / "msprof",
        catlass_inc,
        flash_dir,
    ]
    incl = [p for p in incl if p.is_dir()]
    host_incl = [
        *incl,
        Path(sysconfig.get_path("include")),
        torch_dir / "include",
        torch_dir / "include" / "torch" / "csrc" / "api" / "include",
        npu_dir / "include",
        arch / "asc" / "include",
    ]
    host_incl = [p for p in host_incl if p.is_dir()]
    host_compat = flash_dir / "host_compat.hpp"
    defs = [
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-DH3_VAE_QKV_L2_BYPASS={l2_bypass}",
        f"-DH3_VAE_QKV_MOD_NAME={_MOD_NAME}",
    ]

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".vae-qkv-", dir=str(out_path.parent)) as tmp:
        d = Path(tmp)
        dev_cmd = [
            compiler, "-O3", "-fPIC", *defs,
            "-x", "asc", "--npu-arch=dav-2201", "--cce-auto-infer-kernel-type=false",
            "-DCATLASS_ARCH=2201", "-std=c++17",
            *(f"-I{p}" for p in incl),
            "-c", str(src_path), "-o", str(d / "device.o"),
        ]
        host_cmd = [
            compiler, "-O2", "-fPIC", *defs, "-DH3_VAE_QKV_HOST=1", host_std,
            *(["-include", str(host_compat)] if host_compat.is_file() else []),
            *(f"-I{p}" for p in host_incl),
            "-c", str(src_path), "-o", str(d / "host.o"),
        ]

        def _run(cmd):
            res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
            if res.returncode != 0:
                msg = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(f"bisheng failed ({res.returncode}) building {_MOD_NAME}:\n{msg[-2000:]}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(_run, (dev_cmd, host_cmd)))

        link_dirs = [
            p for p in (
                arch / "lib64",
                home / "compiler" / "lib64",
                home / "lib64",
                npu_dir / "lib",
                torch_dir / "lib",
            ) if p.is_dir()
        ]
        staged = d / out_path.name
        res = subprocess.run(
            [
                compiler, "--npu-arch=dav-2201", "-shared", "-o", str(staged),
                str(d / "device.o"), str(d / "host.o"), "-Wl,-s",
                *(f"-L{p}" for p in link_dirs),
                *(f"-Wl,-rpath,{p}" for p in link_dirs),
                "-lruntime", "-lascendcl", "-ltorch_npu", "-ltorch_cpu", "-ltorch", "-lc10",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode != 0:
            msg = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"bisheng link failed ({res.returncode}) for {_MOD_NAME}:\n{msg[-2000:]}")
        staged.replace(out_path)
    config.log(f"Built {_MOD_NAME} at {out_path} in {time.monotonic() - t0:.2f}s")
    return out_path


def _self_test(mod, torch, torch_npu):
    dev = torch.device("npu", torch.npu.current_device())
    prev_fmt = getattr(torch.npu.config, "allow_internal_format", None)
    try:
        with torch.inference_mode():
            torch.npu.config.allow_internal_format = True
            ref_t = torch.empty((1,), dtype=torch.bfloat16, device=dev)
            plan = mod.Plan(ref_t)
            g = torch.Generator(device=dev).manual_seed(20261215)
            w = (torch.randn((3072, 1024), dtype=torch.bfloat16, device=dev, generator=g) * 0.02).contiguous()
            b = (torch.randn((3072,), dtype=torch.bfloat16, device=dev, generator=g) * 0.05).contiguous()
            w_perm = w.view(16, 3, 64, 1024).permute(1, 0, 2, 3).reshape(3072, 1024).t().contiguous()
            w_nz = torch_npu.npu_format_cast(w_perm, 29)
            b_f32 = b.view(16, 3, 64).permute(1, 0, 2).reshape(3072).float().contiguous()

            def _ref_qk(x_bf, c_bf, s_bf, eps_val):
                xf = x_bf.float()
                inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps_val))
                yn = (xf * inv).to(torch.bfloat16)
                y0 = yn[..., :16].float()
                y1 = yn[..., 16:32].float()
                cf = c_bf[..., :16].float()
                sf = s_bf[..., :16].float()
                r0 = (y0 * cf - y1 * sf).to(torch.bfloat16)
                r1 = (y1 * cf + y0 * sf).to(torch.bfloat16)
                return torch.cat((r0, r1, yn[..., 32:]), dim=-1)

            # Test both cached RoPE (B=2, S=65) and uncached RoPE + same-core full->tail (B=9, S=289, non-default eps).
            for bs, sq, eps_v in ((2, 65, 1e-5), (9, 289, 2.5e-5)):
                h = (torch.randn((bs * sq, 1024), dtype=torch.bfloat16, device=dev, generator=g) * 0.3).contiguous()
                h[0].mul_(1e-3)  # near-zero row tests eps sensitivity
                c_r = torch.cos(torch.randn((1, sq, 1, 16), dtype=torch.float32, device=dev, generator=g))
                s_r = torch.sin(torch.randn((1, sq, 1, 16), dtype=torch.float32, device=dev, generator=g))
                cos_bf = torch.cat([c_r, c_r], dim=-1).to(torch.bfloat16).contiguous()
                sin_bf = torch.cat([s_r, s_r], dim=-1).to(torch.bfloat16).contiguous()

                qo = torch.full((bs, sq, 16, 64), float("nan"), dtype=torch.bfloat16, device=dev)
                ko = torch.full((bs, sq, 16, 64), float("nan"), dtype=torch.bfloat16, device=dev)
                vo = torch.full((bs, sq, 16, 64), float("nan"), dtype=torch.bfloat16, device=dev)
                plan.run(h, w_nz, b_f32, cos_bf, sin_bf, qo, ko, vo, bs, sq, eps_v, False)
                torch.npu.synchronize()

                qkv_ref = (torch.matmul(h.float(), w.float().t()) + b.float()).to(torch.bfloat16).view(bs, sq, 16, 3, 64)
                q_ref = _ref_qk(qkv_ref[:, :, :, 0, :], cos_bf, sin_bf, eps_v)
                k_ref = _ref_qk(qkv_ref[:, :, :, 1, :], cos_bf, sin_bf, eps_v)
                v_ref = qkv_ref[:, :, :, 2, :].contiguous()
                for nm, got, ref in (("Q", qo, q_ref), ("K", ko, k_ref), ("V", vo, v_ref)):
                    if not torch.isfinite(got).all().item():
                        raise RuntimeError(f"h3_vae_qkv self-test non-finite {nm} for B={bs},S={sq}")
                    max_e = float((got.float() - ref.float()).abs().max().item())
                    gf = got.float().reshape(-1)
                    rf = ref.float().reshape(-1)
                    cos_e = float((gf * rf).sum().item()) / max(
                        1e-30, math.sqrt(float((gf * gf).sum().item()) * float((rf * rf).sum().item()))
                    )
                    if not math.isfinite(cos_e) or cos_e < 0.9995 or max_e > 0.05:
                        raise RuntimeError(
                            f"h3_vae_qkv self-test {nm} mismatch B={bs},S={sq}: cos={cos_e:.7f}, max_abs={max_e:.6f}"
                        )
                del h, c_r, s_r, cos_bf, sin_bf, qo, ko, vo, qkv_ref, q_ref, k_ref, v_ref
            del plan, ref_t, w, b, w_perm, w_nz, b_f32
    finally:
        if prev_fmt is not None:
            torch.npu.config.allow_internal_format = bool(prev_fmt)


def get_vae_qkv():
    """Return compiled & self-tested h3_vae_qkv module, or None if disabled/unavailable."""
    global _LOADED, _MODULE
    if os.environ.get("H3_VAE_QKV_FUSED", "1") == "0":
        return None
    if _LOADED:
        return _MODULE
    with _LOCK:
        if _LOADED:
            return _MODULE
        try:
            import torch
            import torch_npu
            from . import _sage_loader as sage

            src_path = _NATIVE_DIR / _SRC_FILE
            if not src_path.is_file():
                _LOADED = True
                return None

            compiler = shutil.which("bisheng") or sage._find_bisheng()
            if not compiler:
                _LOADED = True
                return None
            home = Path(sage._find_cann_home(compiler))
            out_dir = _cache_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            sage_cache = Path(os.environ.get("H3_SAGE_CACHE_DIR", "/tmp/h3_sage_v7_cache").strip() or "/tmp/h3_sage_v7_cache")
            src_root = sage._resolve_src_root(sage_cache)
            if src_root is None:
                _LOADED = True
                return None
            flash_dir = src_root / "csrc" / "ascend910" / "flash_attn_npu_4"
            catlass_inc = src_root / "csrc" / "catlass" / "include"
            l2_bypass = "0" if os.environ.get("H3_VAE_QKV_L2_BYPASS", "1") == "0" else "1"

            lock_path = out_dir / ".build.lock"
            with lock_path.open("w") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    so_path = _compile_qkv(src_path, out_dir, l2_bypass, compiler, home, catlass_inc, flash_dir, torch, torch_npu)
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

            mod = _load_so(so_path)
            _self_test(mod, torch, torch_npu)
            _MODULE = mod
            config.log(f"Loaded and self-tested {_MOD_NAME} ({so_path.name})")
        except Exception as exc:  # noqa: BLE001
            config.log(f"{_MOD_NAME} disabled (falling back to standard VAE QKV): {exc}")
            _MODULE = None
        finally:
            _LOADED = True
        return _MODULE


def get_vae_qkv_plan(dev):
    """Return cached h3_vae_qkv Plan bound to (dev, current_stream) or None."""
    mod = get_vae_qkv()
    if mod is None:
        return None
    import torch

    idx = dev.index if dev.index is not None else torch.npu.current_device()
    stream_ptr = int(torch.npu.current_stream(dev).npu_stream)
    key = (idx, stream_ptr)
    plan = _PLANS.get(key)
    if plan is None:
        with _LOCK:
            plan = _PLANS.get(key)
            if plan is None:
                ref = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                plan = mod.Plan(ref)
                _PLANS[key] = plan
    return plan
