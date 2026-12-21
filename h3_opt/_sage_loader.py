"""On-demand lock-guarded AscendC+CATLASS compiler, self-test, and loader for Pure-BF16 FA4-BF16."""

import glob
import hashlib
import importlib.util
import math
import os
import platform
import re
import shutil
import subprocess
import sysconfig
import tarfile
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
_SRC_ROOT = _NATIVE_DIR / "h3_sage_v7"
_SRC_ARCHIVE = _NATIVE_DIR / "h3_sage_v7.srcpack"
_ENTRY_REL = Path("csrc") / "ascend910" / "flash_attn_npu_4" / "autogen" / "fwd_dispatch_bf16_bnsd.cpp"
_MOD_NAME = "h3_fa4_bf16_npu"

# Verified Pure-BF16 + Pure-FP32 OnlineSoftmax FA4-BF16 configuration (strict zero quantization, zero FP16):
#   Q/K/V/S/P/O = native BF16, QK/PV Cube accum = FP32; M0 uses FP32 OnlineSoftmax, M1/M2 use FP32 Exp + BF16-rounded P RowSum in FP32.
#   Direct BF16->FP32 upcast + KV_STACK=1024 + SM_PIPE + RESCALE_MLA + HOIST_VEC (49.17 ms @ 56H, 24.56 ms @ 28H).
#   Supports both H=28 (TP2) and H=56 (Hybrid-DP) with dynamic set_actual_seqlen & scale=1.0 prescaled Q.
_BASE_DEFINES = (
    "-DT016_KV_STACK=1024",
    "-DT016_SKIP_SCALE=1",
    "-DT016_SUB_OPT=1",
    "-DT016_REDUCE_OPT=1",
    "-DT016_STRICT_MAX=1",
    "-DT016_IDENTITY_O=0",
    "-DT016_WRITE_LSE=0",
    "-DT016_HEAD_MAJOR=1",
    "-DT016_STATIC_HD=1",
    "-DT016_FP16_SOFTMAX=0",
    "-DT016_RESCALE_THRESH_X10=0",
    "-DT016_SAGE_INT8=0",
    "-DT019_QK_N256=0",
    "-DT019_FAST_REDUCE=1",
    "-DT019_INPLACE_LO=0",
    "-DT019_NO_ALPHA=0",
    "-DT019_CUBE_ROWSUM=0",
    "-DT020_ADDS_OPT=0",
    "-DT020_FAST_SHIFT=0",
    "-DT020_FAST_EXP=0",
    "-DT020_EXP_FLOOR=0",
    "-DT020_ALL_OOP=0",
    "-DT021_QK_M128_UF=0",
    "-DT021_PV_STREAM_V_FAST=0",
    "-DT021_PV_UF=0",
    "-DT021_RS_SHIFT32=0",
    "-DT022_PV_VRES_FAST=0",
    "-DT023_PIPESOFT=0",
    "-DT024_PV_V4CHUNK=0",
    "-DT024_RESCALE_MLA=1",
    "-DT024_INTERLEAVE_VEC=0",
    "-DT025_LATE_FIXM=0",
    "-DSOL_SAGE_LEAN_SYNC=0",
    "-DSOL_V3_CUBE_PP=0",
    "-DSOL_V3_VEC=0",
    "-DSOL_V3_PV_P512=0",
    "-DSOL_POST_EXP=0",
    "-DSOL_TAIL_FAST=0",
    "-DT026_DIAG_FIRST=0",
    "-DT026_ALL_DM_ONE=0",
    "-DT026_HOIST_VEC=1",
    "-DT026_L2_BYPASS=1",
    "-DT026_QK_TILED_STRIDE=0",
    "-DT026_QK_CFG_NZ=0",
    "-DT026_QK_K256_N128_PP=0",
    "-DT019_XRAY_STAGE=0",
    "-DFA4_BF16_STATIC=1",
    "-DFA4_BF16_QK_AHEAD=0",
    "-DFA4_BF16_KSTEP=128",
    "-DFA4_BF16_P128_64=0",
    "-DFA4_BF16_VPREF=0",
    "-DFA4_BF16_UF=1",
    "-DFA4_BF16_PV_L0APP=1",
    "-DFA4_BF16_CREDIT=0",
    "-DFA4_BF16_DIAG=0",
    "-DFA4_BF16_SM_PIPE=1",
    "-DFA4_BF16_STATE64=1",
    "-DFA4_BF16_VEC_V2=0",
    "-DFA4_BF16_S_BF16=1",
    "-DFA4_BF16_INPLACE_SP=1",
    "-DFA4_BF16_UNIFIED_256K_L1=1",
    "-DFA4_BF16_PRELAUNCH=5",
    "-DFA4_BF16_AUX_GEMM=1",
    "-DFA4_BF16_AUX_UF=1",
    "-DFA4_BF16_AUX_BM=12",
    "-DFA4_BF16_AUX_GN=4",
    "-DFA4_BF16_AUX_SLOTS=2",
    "-DV30_UNIF_AUX=1",
    "-DV30_P256=0",
    "-DV30_K256=1",
    "-DV30_SINGLE_LS=1",
    "-DV30_DUAL_Q=1",
    "-DV30_DUAL_Q_CREDIT=0",
    "-DV30_SP_PANEL=128",
    "-DV30_DUAL_Q_EARLY_SM=1",
    "-DV32_INHEAD_TAIL=1",
    "-DV32_EARLY_PV=0",
    "-DV33_AIV_TURBO=1",
    "-DV33_EARLY_S_RELEASE=0",
    "-DV34_BATCH16_1DMA=1",
    "-DV35_NBAND_OUTER=1",
    "-DV35_AUX_MODE2_UF_ONLY=1",
    "-DV35_MODE1_BN=14",
    "-DV45_KV_WEIGHTED_AUX=1",
    "-DV46_AUX_STAGGER4=1",
    "-DV46_AUX_MODE2_XTILE=1",
    "-DV46_AUX_LEAN_L0_EV=1",
    "-DV47_OPT_BNGM=1",
    "-DV49_GROUP_SCALAR_ADDS=3",
    "-DR61_PANELS=1",
    "-DR61_CONST_QK=1",
    "-DR72_MODE2_MIX_POST=1",
    "-DR78_PV_SHARED_L0B=8",
    "-DR70_V49_PIPE=1",
    "-DR78_V49_PREFETCH2=1",
    "-DR69_M2_L1PIN=0",
    "-DR74_M2_PIN_GM=0",
    "-DR81_V49_MULS2=1",
    "-DR81_V49_WHOLE_MAX=1",
    "-DR81_V49_UNIF_MAX=0",
    "-DR83_UB_BANK_STAGGER=2",
    "-DR63_Q0_FIRST=1",
    "-DR94_WARM_V=1",
    "-DR95_AB=1",
    "-DR98_PVR8_4SLOT=1",
    "-DR98_LATE_SM=1",
    "-DR102_QK_M256=3",
    "-DR107_PV_M256=2",
    "-DR103_TAIL_TURBO=2",
    "-DR110_ZERO_SHIFT_EXP=1",
    "-DR111_FIXPIPE_ATOMIC_O=1",
    "-DR110_RUNTIME_GATE=1",
    "-DR110_BF16_ROWSUM=0",
    "-DR112_QUAD_Q=1",
    "-DR116_KV_OUTER_PIN=1",
    "-DR116_PRELAUNCH=2",
    "-DR116_FIN_DB=1",
    "-DV47_AO_BN=21",
    "-DV47_AO_GM=3",
    "-DV47_QKV_BN=21",
    "-DV47_QKV_GM=4",
    "-DV47_FC1_BN=12",
    "-DV47_FC1_GM=3",
    "-DR117_QK256X64=0",
    "-DR117_EXPLICIT_CEVT=0",
    "-DR117_STABLE_KV_PIN=0",
    "-DR117_S_FP32=0",
    "-DR117_STRIP_GROUPS=5",
    "-DR117_STABLE_FORCE_ALL=2",
    "-DR116_P6_EARLY_Q=0",
    "-DV47_FC2_BN=7",
    "-DV47_FC2_GM=3",
    "-DR118_CERT_ENABLE=1",
    "-DR118_VEC_REDUCE=1",
    "-DR112_PREFER_QUAD_Q=0",
    "-DR117_INTERLEAVE=1",
    "-DR117_ILV_UF=2",
    "-DR117_ILV_FA16=2",
    "-DR117_ILV_57BAR=0",
    "-DR117_ILV_PRELAUNCH=3",
    "-DR117_ILV_P0PREF=1",
    "-DR117_ILV_P64MID=1",
    "-DR117_ILV_XHEAD=1",
    "-DR117_ILV_KEEPKV=1",
    "-DR117_ILV_SEGKV=1",
    "-DH3_V49_QKV_ROPE_CACHE=1",
    "-DH3_V49_FC1_SWIGLU_PIPE=0",
    "-DH3_V49_GEMM_MTE2_COALESCE=0",
    "-DH3_V49_MODE2_C_L2_CACHE=0",
    "-DR117_ILV_MASKED_TAIL=0",
    "-DR117_ILV_SP_SKEW=0",
    f"-DT016_PYMOD_NAME={_MOD_NAME}",
)


def _active_defines():
    """Return strictly locked Pure-BF16/FP32 production compile defines (no skip-compute/quant overrides)."""
    defines_map = {}
    for entry in _BASE_DEFINES:
        key, val = entry[2:].split("=", 1)
        defines_map[key] = val

    l2b = os.environ.get("H3_FA4_L2_BYPASS", "1").strip()
    if l2b == "0":
        defines_map["T026_L2_BYPASS"] = "0"
    elif l2b != "1":
        raise ValueError(f"Invalid H3_FA4_L2_BYPASS={l2b!r}; expected 0 or 1")

    r116_pre = os.environ.get("H3_R116_PRELAUNCH", "").strip()
    if r116_pre:
        if r116_pre not in ("2", "3", "4", "5", "6", "7"):
            raise ValueError(f"Invalid H3_R116_PRELAUNCH={r116_pre!r}; expected 2..7")
        defines_map["R116_PRELAUNCH"] = r116_pre
    r116_fdb = os.environ.get("H3_R116_FIN_DB", "").strip()
    if r116_fdb:
        if r116_fdb not in ("0", "1"):
            raise ValueError(f"Invalid H3_R116_FIN_DB={r116_fdb!r}; expected 0 or 1")
        defines_map["R116_FIN_DB"] = r116_fdb
    for _env_k, _mac_k, _lo, _hi in (
        ("H3_V47_AO_BN", "V47_AO_BN", 1, 21),
        ("H3_V47_AO_GM", "V47_AO_GM", 1, 20),
        ("H3_V47_QKV_BN", "V47_QKV_BN", 1, 42),
        ("H3_V47_QKV_GM", "V47_QKV_GM", 1, 20),
        ("H3_V47_FC1_BN", "V47_FC1_BN", 1, 56),
        ("H3_V47_FC1_GM", "V47_FC1_GM", 1, 20),
        ("H3_V47_FC2_BN", "V47_FC2_BN", 1, 21),
        ("H3_V47_FC2_GM", "V47_FC2_GM", 1, 20),
    ):
        _v = os.environ.get(_env_k, "").strip()
        if _v:
            try:
                _iv = int(_v)
            except ValueError as exc:
                raise ValueError(f"Invalid {_env_k}={_v!r}") from exc
            if not (_lo <= _iv <= _hi):
                raise ValueError(f"Out-of-range {_env_k}={_iv}; expected {_lo}..{_hi}")
            defines_map[_mac_k] = str(_iv)
    r117_q64 = os.environ.get("H3_R117_QK256X64", "").strip()
    if r117_q64:
        if r117_q64 not in ("0", "1"):
            raise ValueError(f"Invalid H3_R117_QK256X64={r117_q64!r}; expected 0 or 1")
        defines_map["R117_QK256X64"] = r117_q64
    r117_cevt = os.environ.get("H3_R117_EXPLICIT_CEVT", "").strip()
    if r117_cevt:
        if r117_cevt not in ("0", "1"):
            raise ValueError(f"Invalid H3_R117_EXPLICIT_CEVT={r117_cevt!r}; expected 0 or 1")
        defines_map["R117_EXPLICIT_CEVT"] = r117_cevt
    for _ek, _mk, _allowed in (
        ("H3_R117_STABLE_KV_PIN", "R117_STABLE_KV_PIN", ("0", "1")),
        ("H3_R117_S_FP32", "R117_S_FP32", ("0", "1")),
        ("H3_R117_STRIP_GROUPS", "R117_STRIP_GROUPS", ("2", "4", "5", "8", "10")),
        ("H3_R117_STABLE_FORCE_ALL", "R117_STABLE_FORCE_ALL", ("0", "1", "2")),
        ("H3_R118_CERT_ENABLE", "R118_CERT_ENABLE", ("0", "1")),
        ("H3_R118_VEC_REDUCE", "R118_VEC_REDUCE", ("0", "1")),
        ("H3_R112_PREFER_QUAD_Q", "R112_PREFER_QUAD_Q", ("0", "1")),
        ("H3_R117_INTERLEAVE", "R117_INTERLEAVE", ("0", "1")),
        ("H3_R117_ILV_UF", "R117_ILV_UF", ("0", "1", "2")),
        ("H3_R117_ILV_FA16", "R117_ILV_FA16", ("0", "1", "2")),
        ("H3_R117_ILV_57BAR", "R117_ILV_57BAR", ("0", "1")),
        ("H3_R117_ILV_PRELAUNCH", "R117_ILV_PRELAUNCH", ("2", "3", "4", "5", "6")),
        ("H3_R117_ILV_P0PREF", "R117_ILV_P0PREF", ("0", "1")),
        ("H3_R117_ILV_P64MID", "R117_ILV_P64MID", ("0", "1")),
        ("H3_R117_ILV_XHEAD", "R117_ILV_XHEAD", ("0", "1")),
        ("H3_R117_ILV_KEEPKV", "R117_ILV_KEEPKV", ("0", "1")),
        ("H3_R117_ILV_SEGKV", "R117_ILV_SEGKV", ("0", "1")),
        ("H3_V49_QKV_ROPE_CACHE", "H3_V49_QKV_ROPE_CACHE", ("0", "1")),
        ("H3_V49_FC1_SWIGLU_PIPE", "H3_V49_FC1_SWIGLU_PIPE", ("0", "1")),
        ("H3_V49_GEMM_MTE2_COALESCE", "H3_V49_GEMM_MTE2_COALESCE", ("0", "1")),
        ("H3_V49_MODE2_C_L2_CACHE", "H3_V49_MODE2_C_L2_CACHE", ("0", "1")),
        ("H3_R117_ILV_MASKED_TAIL", "R117_ILV_MASKED_TAIL", ("0", "1")),
        ("H3_R117_ILV_SP_SKEW", "R117_ILV_SP_SKEW", ("0", "1")),
        ("H3_V50_QKV_L1_APIN", "H3_V50_QKV_L1_APIN", ("0", "1")),
        ("H3_V49_FC1_128_APIN", "H3_V49_FC1_128_APIN", ("0", "1")),
    ):
        _ev = os.environ.get(_ek, "").strip()
        if _ev:
            if _ev not in _allowed:
                raise ValueError(f"Invalid {_ek}={_ev!r}; expected {_allowed}")
            defines_map[_mk] = _ev

    # ILV consumes 128-column nZ K panels, including its generic tail path.
    # SEGKV (front panels 0,6,1 vs back 2,3,4,5) requires P64MID panel ordering;
    # KEEPKV alternating orderA/orderB reuse requires both P64MID and P0PREF.
    if defines_map.get("R117_ILV_57BAR", "0") == "1":
        if (
            defines_map.get("R117_INTERLEAVE", "0") != "1"
            or defines_map.get("R117_ILV_XHEAD", "0") != "1"
            or defines_map.get("R117_ILV_FA16", "0") != "0"
        ):
            raise ValueError(
                "R117_ILV_57BAR=1 requires R117_INTERLEAVE=1, R117_ILV_XHEAD=1, R117_ILV_FA16=0"
            )
    if defines_map["R117_INTERLEAVE"] == "1":
        defines_map["R117_QK256X64"] = "0"
        if defines_map["R117_ILV_P64MID"] == "0":
            defines_map["R117_ILV_SEGKV"] = "0"
        if defines_map["R117_ILV_P64MID"] == "0" or defines_map["R117_ILV_P0PREF"] == "0":
            defines_map["R117_ILV_KEEPKV"] = "0"

    if defines_map.get("H3_V49_FC1_128_APIN", "0") == "1" and defines_map.get("H3_V49_GEMM_MTE2_COALESCE", "0") == "1":
        raise ValueError("H3_V49_FC1_128_APIN=1 requires H3_V49_GEMM_MTE2_COALESCE=0")
    if defines_map.get("H3_V50_QKV_L1_APIN", "0") == "1" and defines_map.get("H3_V49_GEMM_MTE2_COALESCE", "0") == "1":
        raise ValueError("H3_V50_QKV_L1_APIN=1 requires H3_V49_GEMM_MTE2_COALESCE=0")
    return tuple(f"-D{k}={v}" for k, v in defines_map.items())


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
    candidates = [os.environ.get(k) for k in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH")]
    candidates.extend(str(p) for p in Path(compiler).resolve().parents)
    for raw in candidates:
        if not raw:
            continue
        root = Path(raw)
        if (root / "toolkit" / "toolchain" / "hcc" / "bin").is_dir():
            return root
    return None


def _resolve_src_root(cache_root):
    if (_SRC_ROOT / _ENTRY_REL).is_file():
        return _SRC_ROOT
    if not _SRC_ARCHIVE.is_file():
        return None
    import fcntl

    raw = _SRC_ARCHIVE.read_bytes()
    src_key = hashlib.sha256(raw).hexdigest()[:16]
    cache_root.mkdir(parents=True, exist_ok=True)
    extract_dir = cache_root / f"_src_{src_key}"
    done_marker = extract_dir / ".extracted"
    if done_marker.is_file() and (extract_dir / _ENTRY_REL).is_file():
        return extract_dir
    lock_path = cache_root / f".extract_{src_key}.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not (done_marker.is_file() and (extract_dir / _ENTRY_REL).is_file()):
                if extract_dir.exists():
                    shutil.rmtree(extract_dir)
                staging = Path(tempfile.mkdtemp(prefix=f".sage-src-{src_key}-", dir=cache_root))
                try:
                    with tarfile.open(_SRC_ARCHIVE, "r:xz") as tf:
                        for member in tf.getmembers():
                            mp = Path(member.name)
                            if mp.is_absolute() or ".." in mp.parts:
                                raise RuntimeError(f"Unsafe archive member: {member.name}")
                        tf.extractall(staging)
                    (staging / ".extracted").write_text(src_key, encoding="utf-8")
                    staging.replace(extract_dir)
                except Exception:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return extract_dir


def _load_hcc_helper(src_root):
    path = src_root / "t016_hcc.py"
    spec = importlib.util.spec_from_file_location("_h3_t016_hcc", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Missing HCC helper at {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._get_hcc_cpp_include


def _compiler_signature(compiler):
    try:
        res = subprocess.run([compiler, "--version"], check=False, capture_output=True, text=True, timeout=5)
        return (res.stdout or res.stderr).splitlines()[0].strip() if (res.stdout or res.stderr) else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cache_key(src_root, compiler, home, torch, torch_npu, defines):
    h = hashlib.sha256()
    for p in sorted(src_root.rglob("*")):
        if p.is_file() and p.name != ".extracted" and "__pycache__" not in p.parts and p.suffix != ".pyc":
            h.update(str(p.relative_to(src_root)).encode())
            h.update(p.read_bytes())
    meta = "|".join(
        (
            str(compiler),
            _compiler_signature(compiler),
            str(home),
            torch.__version__,
            getattr(torch_npu, "__version__", ""),
            str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
            sysconfig.get_config_var("EXT_SUFFIX") or ".so",
            platform.machine(),
            "dev_opt=-O" + (os.environ.get("H3_SAGE_DEVICE_OPT", "3").strip() if os.environ.get("H3_SAGE_DEVICE_OPT", "3").strip() in ("2", "3") else "2"),
            *defines,
        )
    )
    h.update(meta.encode())
    return h.hexdigest()[:16]


def _compile_extension(src_root, src_dir, compiler, home, out_path, torch, torch_npu, defines):
    t0 = time.monotonic()
    triplet = platform.machine() + "-linux"
    arch = home / triplet
    hcc = home / "toolkit" / "toolchain" / "hcc"
    cpp = Path(_load_hcc_helper(src_root)(str(hcc)))
    torch_dir = Path(torch.__file__).parent
    npu_dir = Path(torch_npu.__file__).parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    tv = tuple(map(int, match.groups())) if match else (2, 1)
    host_std = "-std=c++20" if tv >= (2, 14) else "-std=c++17"

    incl = [
        home / "compiler" / "tikcpp" / "include",
        arch / "tikcpp" / "include",
        home / "include",
        home / "pkg_inc",
        home / "pkg_inc" / "profiling",
        home / "runtime" / "include",
        home / "include" / "experiment" / "runtime",
        home / "include" / "experiment" / "msprof",
        src_root / "csrc" / "catlass" / "include",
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sage7-build-", dir=out_path.parent) as tmp:
        d = Path(tmp)
        _dev_opt = os.environ.get("H3_SAGE_DEVICE_OPT", "3").strip()
        if _dev_opt not in ("2", "3"):
            _dev_opt = "2"
        common = [compiler, "-O2", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *defines]
        dev_common = [compiler, f"-O{_dev_opt}", "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", *defines]
        dev_cmd = [
            *dev_common,
            "-x",
            "asc",
            "--npu-arch=dav-2201",
            "--cce-auto-infer-kernel-type=false",
            "-DCATLASS_ARCH=2201",
            "-std=c++17",
            *(f"-I{p}" for p in incl),
            "-c",
            str(src_dir / "autogen" / "fwd_dispatch_bf16_bnsd.cpp"),
            "-o",
            str(d / "device.o"),
        ]
        host_cmd = [
            *common,
            host_std,
            "-include",
            str(src_dir / "host_compat.hpp"),
            *(f"-I{p}" for p in host_incl),
            "-c",
            str(src_dir / "t016" / "flash_api.cpp"),
            "-o",
            str(d / "host.o"),
        ]
        cpu_cmd = [
            compiler,
            "-O2",
            "-std=c++17",
            "-x",
            "aicpu",
            "-fvisibility=default",
            "-fvisibility-inlines-hidden",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-D_FORTIFY_SOURCE=2",
            "-D_GNU_SOURCE",
            *defines,
            f"-I{arch / 'asc' / 'include' / 'aicpu_api'}",
            f"-I{src_dir}",
            f"--cce-aicpu-L{arch / 'lib64' / 'device' / 'lib64'}",
            "--cce-aicpu-laicpu_api",
            f"--cce-aicpu-toolkit-path={hcc / 'bin'}",
            f"--cce-aicpu-sysroot={hcc / 'sysroot'}",
        ]
        for path in (
            hcc / "aarch64-target-linux-gnu" / "include",
            cpp,
            cpp / "aarch64-target-linux-gnu",
            cpp / "backward",
        ):
            cpu_cmd.extend(["-isystem", str(path)])
        cpu_cmd.extend(["-c", str(src_dir / "fa_metadata.aicpu"), "-o", str(d / "cpu.o")])

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(
                pool.map(
                    lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True),
                    (dev_cmd, host_cmd, cpu_cmd),
                )
            )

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
                str(d / "device.o"),
                str(d / "host.o"),
                str(d / "cpu.o"),
                "-Wl,-s",
                *(f"-L{p}" for p in link_dirs),
                "-lascendcl",
                "-ltorch_npu",
                "-ltorch_python",
                "-ltiling_api",
                "-lplatform",
                "-o",
                str(staged),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        staged.replace(out_path)
    config.log(f"Built {_MOD_NAME} at {out_path} in {time.monotonic() - t0:.2f}s")


def _self_test(mod, torch, torch_npu):
    dev = torch.device("npu", torch.npu.current_device())
    scale = 128**-0.5
    with torch.inference_mode():
        gen = torch.Generator(device=dev)
        gen.manual_seed(7)
        # Cover H=28 non-divisible and H=56 multi-stack (2*1024 + 129 tail) exercising STATE64 + Q/KV tails.
        for heads, s_live, s_alloc, sc in ((28, 579, 579, scale), (56, 2177, 2304, 1.0)):
            q = torch_npu.npu_format_cast(
                torch.randn((1, heads, s_alloc, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.35, 2
            )
            k = torch_npu.npu_format_cast(
                torch.randn((1, heads, s_alloc, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.35, 2
            )
            v = torch_npu.npu_format_cast(
                torch.randn((1, heads, s_alloc, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.35, 2
            )
            if sc == 1.0:
                q.mul_(scale)
            o = torch_npu.npu_format_cast(torch.empty((1, s_alloc, heads, 128), dtype=torch.bfloat16, device=dev), 2)
            pl = mod.Plan(q, False)
            if s_live < s_alloc:
                pl.set_actual_seqlen(s_live)
            pl.run(q, k, v, o, sc)
            if not torch.isfinite(o[:, :s_live]).all().item():
                raise RuntimeError(f"FA4-BF16 H={heads} S={s_live} produced non-finite output")
            qd = q[:, :4, :s_live].float() * sc
            kd = k[:, :4, :s_live].float()
            vd = v[:, :4, :s_live].float()
            ref = torch.matmul(torch.softmax(torch.matmul(qd, kd.transpose(-1, -2)), dim=-1), vd).transpose(1, 2)
            out_s = o[:, :s_live, :4].float()
            cos = torch.nn.functional.cosine_similarity(out_s.reshape(1, -1), ref.reshape(1, -1)).item()
            max_abs = (out_s - ref).abs().max().item()
            if not math.isfinite(cos) or cos < 0.9999 or not math.isfinite(max_abs) or max_abs > 0.05:
                raise RuntimeError(
                    f"FA4-BF16 H={heads} S={s_live} self-test failed: cos={cos:.7f}, max_abs={max_abs:.6f}"
                )
            if (
                heads == 56
                and bool(getattr(mod, "r110_runtime_gate_enabled", False))
                and os.environ.get("H3_R110_MODE", "auto").strip() != "0"
            ):
                for r110_m, r110_sh in ((1, 0.0),):
                    o.zero_()
                    pl.run(q, k, v, o, sc, r110_mode=r110_m, logit_shift=r110_sh)
                    if not torch.isfinite(o[:, :s_live]).all().item():
                        raise RuntimeError(f"FA4-BF16 R110 M{r110_m} H={heads} S={s_live} non-finite output")
                    out_m = o[:, :s_live, :4].float()
                    cos_m = torch.nn.functional.cosine_similarity(out_m.reshape(1, -1), ref.reshape(1, -1)).item()
                    max_m = (out_m - ref).abs().max().item()
                    if not math.isfinite(cos_m) or cos_m < 0.9999 or not math.isfinite(max_m) or max_m > 0.05:
                        raise RuntimeError(
                            f"FA4-BF16 R110 M{r110_m} H={heads} S={s_live} self-test failed: cos={cos_m:.7f}, max_abs={max_m:.6f}"
                        )
            if heads == 56 and callable(getattr(pl, "run_with_gemm", None)):
                prev_ifmt = getattr(torch.npu.config, "allow_internal_format", False)
                torch.npu.config.allow_internal_format = True
                try:
                    aux_a = torch_npu.npu_format_cast(
                        torch.randn((256, 512), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1, 2
                    )
                    aux_b = torch_npu.npu_format_cast(
                        torch.randn((512, 512), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1, 29
                    )
                    aux_ref = torch_npu.npu_format_cast(
                        torch.empty((256, 512), dtype=torch.bfloat16, device=dev), 2
                    )
                    torch.mm(aux_a, aux_b, out=aux_ref)
                    aux_c = torch.empty_like(aux_ref)
                    for mode in (2, 1):
                        aux_c.zero_()
                        o.zero_()
                        pl.run_with_gemm(q, k, v, o, sc, aux_a, aux_b, aux_c, mode)
                        c_err = (aux_c.float() - aux_ref.float()).abs().max().item()
                        if not math.isfinite(c_err) or c_err > 1e-2:
                            raise RuntimeError(
                                f"FA4-BF16 aux GEMM mode={mode} self-test failed: max_abs={c_err:.6f}"
                            )
                        if mode == 1:
                            out_co = o[:, :s_live, :4].float()
                            co_cos = torch.nn.functional.cosine_similarity(
                                out_co.reshape(1, -1), ref.reshape(1, -1)
                            ).item()
                            if not math.isfinite(co_cos) or co_cos < 0.9999:
                                raise RuntimeError(
                                    f"FA4-BF16 co-sched mode=1 self-test failed: cos={co_cos:.7f}"
                                )
                    if callable(getattr(pl, "run_with_gemm_dual", None)):
                        # Verify v30-D1 zero-copy dual-NZ-shard GEMM (split=1 K-cat, split=2/3 N-interleave) is 0-ULP bit-exact.
                        dual_cases = (
                            (1, 256, 512, 512, (2,)),
                            (2, 256, 256, 1024, (2, 1)),
                            (3, 256, 256, 1536, (2, 1)),
                        )
                        for smode, dm, dk, dn, modes in dual_cases:
                            da = torch_npu.npu_format_cast(
                                torch.randn((dm, dk), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1, 2
                            )
                            if smode == 1:
                                b0_nd = torch.randn((dk // 2, dn), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
                                b1_nd = torch.randn((dk // 2, dn), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
                                bf_nd = torch.cat((b0_nd, b1_nd), dim=0).contiguous()
                            else:
                                b0_nd = torch.randn((dk, dn // 2), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
                                b1_nd = torch.randn((dk, dn // 2), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
                                sw = (dn // 2) // smode
                                parts = []
                                for sec in range(smode):
                                    parts.append(b0_nd[:, sec * sw : (sec + 1) * sw])
                                    parts.append(b1_nd[:, sec * sw : (sec + 1) * sw])
                                bf_nd = torch.cat(parts, dim=1).contiguous()
                            b0_nz = torch_npu.npu_format_cast(b0_nd, 29)
                            b1_nz = torch_npu.npu_format_cast(b1_nd, 29)
                            bf_nz = torch_npu.npu_format_cast(bf_nd, 29)
                            dc_ref = torch_npu.npu_format_cast(
                                torch.empty((dm, dn), dtype=torch.bfloat16, device=dev), 2
                            )
                            dc_got = torch.empty_like(dc_ref)
                            for m_id in modes:
                                dc_ref.zero_()
                                dc_got.zero_()
                                pl.run_with_gemm(q, k, v, o, sc, da, bf_nz, dc_ref, m_id)
                                pl.run_with_gemm_dual(q, k, v, o, sc, da, b0_nz, b1_nz, dc_got, m_id, smode)
                                if not torch.equal(dc_got, dc_ref):
                                    d_err = (dc_got.float() - dc_ref.float()).abs().max().item()
                                    raise RuntimeError(
                                        f"FA4-BF16 dual-NZ split={smode} mode={m_id} self-test mismatch: max_abs={d_err:.6f}"
                                    )
                    if (
                        os.environ.get("H3_W4_AO_DUAL_A", "0") == "1"
                        and os.environ.get("H3_W4_AO_ALLTOALL", "0").strip() in ("1", "2")
                        and callable(getattr(pl, "run_with_gemm_dual", None))
                        and callable(getattr(pl, "run_with_gemm_dual_ab", None))
                    ):
                        wb0 = torch_npu.npu_format_cast(
                            torch.randn((3584, 5376), dtype=torch.bfloat16, device=dev, generator=gen) * 0.05, 29
                        )
                        wb1 = torch_npu.npu_format_cast(
                            torch.randn((3584, 5376), dtype=torch.bfloat16, device=dev, generator=gen) * 0.05, 29
                        )
                        for dm_ab in (32, 144):
                            da0 = torch_npu.npu_format_cast(
                                torch.randn((dm_ab, 3584), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1, 2
                            )
                            da1 = torch_npu.npu_format_cast(
                                torch.randn((dm_ab, 3584), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1, 2
                            )
                            da_cat = torch_npu.npu_format_cast(torch.cat((da0, da1), dim=1).contiguous(), 2)
                            dc_ref = torch_npu.npu_format_cast(
                                torch.empty((dm_ab, 5376), dtype=torch.bfloat16, device=dev), 2
                            )
                            dc_got = torch.empty_like(dc_ref)
                            pl.run_with_gemm_dual(q, k, v, o, sc, da_cat, wb0, wb1, dc_ref, 2, 1)
                            pl.run_with_gemm_dual_ab(q, k, v, o, sc, da0, da1, wb0, wb1, dc_got)
                            if not torch.equal(dc_got, dc_ref):
                                d_err = (dc_got.float() - dc_ref.float()).abs().max().item()
                                raise RuntimeError(
                                    f"FA4-BF16 dual_ab M={dm_ab} self-test mismatch: max_abs={d_err:.6f}"
                                )
                        del wb0, wb1, da0, da1, da_cat, dc_ref, dc_got
                finally:
                    torch.npu.config.allow_internal_format = prev_ifmt
            if (
                heads == 56
                and bool(getattr(mod, "r118_cert_enabled", False))
                and hasattr(mod, "R118Cert")
                and callable(getattr(pl, "run_certified", None))
            ):
                cert_st = mod.R118Cert(q)
                # Unproduced cert MUST deterministically fall back to M0 with exact match across all heads
                expected = torch.empty_like(o)
                expected.fill_(float("nan"))
                pl.run(q, k, v, expected, sc, 0, 0.0)
                o.fill_(float("nan"))
                pl.run_certified(q, k, v, o, sc, cert_st, 75.0, False)
                got_live = o[:, :s_live].cpu().contiguous()
                want_live = expected[:, :s_live].cpu().contiguous()
                if (
                    not torch.isfinite(got_live).all().item()
                    or not torch.equal(got_live.view(torch.int16), want_live.view(torch.int16))
                ):
                    raise RuntimeError(
                        "FA4-BF16 R118 unproduced certificate did not reproduce M0 bit-exactly"
                    )
                del got_live, want_live, expected
            del pl
        if (
            bool(getattr(mod, "r110_runtime_gate_enabled", False))
            and os.environ.get("H3_R110_MODE", "auto").strip() != "0"
            and (
                os.environ.get("H3_R117_ILV_MASKED_TAIL", "0").strip() == "1"
                or os.environ.get("H3_R117_ILV_SP_SKEW", "0").strip() == "1"
                or os.environ.get("H3_R117_ILV_57BAR", "0").strip() == "1"
            )
        ):
            # P1-05: Cover 7-panel Core-19 non-64 tails (16577, 16639) and max Core-19 SP_SKEW (16640) via sampled Q rows.
            s_alloc_4k = 16640
            h_4k = 28
            q4 = torch_npu.npu_format_cast(
                torch.randn((1, h_4k, s_alloc_4k, 128), dtype=torch.bfloat16, device=dev, generator=gen) * (0.35 * scale), 2
            )
            k4 = torch_npu.npu_format_cast(
                torch.randn((1, h_4k, s_alloc_4k, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.35, 2
            )
            v4 = torch_npu.npu_format_cast(
                torch.randn((1, h_4k, s_alloc_4k, 128), dtype=torch.bfloat16, device=dev, generator=gen) * 0.35, 2
            )
            o4 = torch_npu.npu_format_cast(torch.empty((1, s_alloc_4k, h_4k, 128), dtype=torch.bfloat16, device=dev), 2)
            pl4 = mod.Plan(q4, False)
            chk_heads = (0, 7, 14, 27)
            for s_live_4k in (16577, 16639, 16640):
                pl4.set_actual_seqlen(s_live_4k)
                o4.fill_(float("nan"))
                pl4.run(q4, k4, v4, o4, 1.0, r110_mode=1, logit_shift=0.0)
                if not torch.isfinite(o4[:, :s_live_4k]).all().item():
                    raise RuntimeError(f"FA4-BF16 4K tail/skew H={h_4k} S={s_live_4k} produced non-finite output")
                row_ids = (0, 127, 128, s_live_4k - 1)
                idx_r = torch.tensor(row_ids, dtype=torch.long, device=dev)
                idx_h = torch.tensor(chk_heads, dtype=torch.long, device=dev)
                qs = q4.index_select(1, idx_h).index_select(2, idx_r).float()
                ks = k4.index_select(1, idx_h)[:, :, :s_live_4k].float()
                vs = v4.index_select(1, idx_h)[:, :, :s_live_4k].float()
                ref4 = torch.matmul(torch.softmax(torch.matmul(qs, ks.transpose(-1, -2)), dim=-1), vs).transpose(1, 2)
                got4 = o4.index_select(1, idx_r).index_select(2, idx_h).float()
                cos4 = torch.nn.functional.cosine_similarity(got4.reshape(1, -1), ref4.reshape(1, -1)).item()
                max4 = (got4 - ref4).abs().max().item()
                if not math.isfinite(cos4) or cos4 < 0.9999 or not math.isfinite(max4) or max4 > 0.05:
                    raise RuntimeError(
                        f"FA4-BF16 4K tail/skew H={h_4k} S={s_live_4k} self-test failed: cos={cos4:.7f}, max_abs={max4:.6f}"
                    )
                del idx_r, idx_h, qs, ks, vs, ref4, got4
            del pl4, q4, k4, v4, o4
        torch.npu.synchronize()


def _load_locked():
    if os.name != "posix":
        return None
    cache_root = Path(os.environ.get("H3_SAGE_CACHE_DIR", "/tmp/h3_sage_v7_cache"))
    src_root = _resolve_src_root(cache_root)
    if src_root is None:
        return None
    src_dir = src_root / "csrc" / "ascend910" / "flash_attn_npu_4"
    try:
        import torch
        import torch_npu
    except ImportError:
        return None
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None

    compiler = _find_bisheng()
    if not compiler:
        config.log("h3_sage_t019_npu disabled: bisheng compiler not found")
        return None
    home = _find_cann_home(compiler)
    if home is None:
        config.log("h3_sage_t019_npu disabled: CANN HCC toolchain not found")
        return None

    import fcntl

    defines = _active_defines()
    key = _cache_key(src_root, compiler, home, torch, torch_npu, defines)
    out_dir = cache_root / key
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_name = _MOD_NAME + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    so_path = out_dir / ext_name
    lock_path = out_dir / ".build.lock"

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not so_path.is_file():
                _compile_extension(src_root, src_dir, compiler, home, so_path, torch, torch_npu, defines)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location(_MOD_NAME, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Plan"):
        raise RuntimeError(f"{_MOD_NAME} missing Plan class")
    _self_test(mod, torch, torch_npu)
    config.log(f"Loaded and self-tested {_MOD_NAME} ({so_path.name})")
    return mod


def get_sage():
    """Return the verified Pure-BF16 FA4 module, or None to fall back to native FlashAttention."""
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
            config.log(f"h3_fa4_bf16_npu unavailable, falling back to native FlashAttention: {exc!r}")
            _MODULE = None
        _LOADED = True
        return _MODULE
