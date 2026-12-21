"""Immutable boot settings and request-boundary configuration snapshots."""

import json
import os
import sys
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path


def log(message):
    print(f"[h3-opt pid={os.getpid()}] {message}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Config:
    opt_level: int = 2
    adaln_offload: bool = False
    adaln_offload_layers: int = 20
    lazy_vision: bool = True
    vae_cpu_encoder: bool = True
    adaln_prime: bool = True
    gloo_vote: bool = True
    refiner_cache: bool = True
    rope_cache: bool = True
    triton_mod: int = 0
    triton_tile: int = 1024
    triton_progs: int = 48
    fast_qk_rope: int = 1
    fa_mode: str = "fused_attn_score_bsnd"
    dit_w8a8: bool = False
    dit_w8a8_skip_layers: tuple[int, ...] = ()
    dit_bf16_nz: bool = True
    dit_npugraph: bool = False
    sp_mod: bool = False
    mc2_rs: bool = False
    sp_native_mod: bool = False
    triton_qkv_bnsd: bool = False
    triton_laser_out: bool = False
    aiv_kernels: bool = False
    wquant_overlap: int = 0
    dit_batch: int = 1
    dit_batch_wait_ms: int = 60
    dit_superpipe: int = 0
    laser_hp: bool = True
    vae_tile_batch: int = 111
    vae_pad_tiles: bool = False
    vae_bf16_nz: bool = True
    vae_w8a8: bool = False
    vae_fa_bsnd: bool = True
    vae_npugraph: bool = False
    vae_op_opt: int = 2
    vae_rank0_only: bool = True
    api_fast_png: bool = True


INIT = {
    "adaln_offload",
    "adaln_offload_layers",
    "lazy_vision",
    "vae_cpu_encoder",
    "adaln_prime",
    "dit_w8a8",
    "dit_w8a8_skip_layers",
    "dit_bf16_nz",
    "vae_bf16_nz",
    "vae_w8a8",
}
BINARY = {
    "sp_mod",
    "mc2_rs",
    "sp_native_mod",
    "triton_qkv_bnsd",
    "triton_laser_out",
    "aiv_kernels",
    "laser_hp",
    "vae_bf16_nz",
    "vae_w8a8",
    "vae_fa_bsnd",
}
OPTIONS = {
    "opt_level": range(4),
    "adaln_offload_layers": range(52),
    "triton_mod": range(3),
    "fast_qk_rope": range(3),
    "triton_tile": (1024, 2048, 8192),
    "triton_progs": range(1, 257),
    "wquant_overlap": range(4),
    "dit_batch": range(1, 7),
    "dit_batch_wait_ms": range(5001),
    "dit_superpipe": range(4),
    "vae_tile_batch": range(1, 513),
    "vae_op_opt": range(3),
    "fa_mode": (
        "default",
        "fa4_bf16",
        "fused_attn_score_bsnd",
        "prompt_flash_attn_bsnd",
    ),
}
NAMES = {f"H3_{f.name.upper()}": f.name for f in fields(Config)}
STRICT = os.environ.get("H3_OPT_STRICT", "0").lower() in {"1", "true", "on", "yes"}
CTRL = os.environ.get("H3_OPT_CTRL_FILE")


def parse(mapping):
    level = int(mapping.get("H3_OPT_LEVEL", 2))
    if level not in range(4):
        raise ValueError("H3_OPT_LEVEL must be 0..3")
    safe, full = level >= 1, level >= 2
    cfg = Config(
        opt_level=level,
        adaln_offload_layers=51 if level == 3 else (20 if full else 0),
        adaln_prime=full,
        lazy_vision=safe,
        vae_cpu_encoder=safe,
        gloo_vote=safe,
        refiner_cache=safe,
        rope_cache=safe,
        api_fast_png=safe,
        fast_qk_rope=int(full),
        vae_tile_batch=441 if level == 3 else (111 if full else 1),
        vae_op_opt=2 if full else 0,
        fa_mode="fa4_bf16" if level == 3 else ("fused_attn_score_bsnd" if full else "default"),
        dit_w8a8=False,
        dit_bf16_nz=level == 3,
        sp_mod=level == 3,
        mc2_rs=level == 3,
        triton_qkv_bnsd=level == 3,
        triton_laser_out=False,
        aiv_kernels=level == 3,
        wquant_overlap=0,
        dit_batch=4 if level == 3 else 1,
        dit_superpipe=2 if level == 3 else 0,
        laser_hp=True,
        vae_bf16_nz=full,
        vae_w8a8=False,
        vae_fa_bsnd=full,
        vae_rank0_only=full,
    )
    values = {}
    for env, name in NAMES.items():
        if env not in mapping or name == "opt_level":
            continue
        raw = mapping[env]
        default = getattr(cfg, name)
        if name == "dit_w8a8_skip_layers":
            items = str(raw).strip()
            value = tuple(sorted({int(i) for i in items.split(",")})) if items else ()
            if any(i not in range(50) for i in value):
                raise ValueError(f"Invalid {env}={raw!r}, expected block indices 0..49")
        elif name in BINARY:
            if not isinstance(raw, bool) and str(raw) not in ("0", "1"):
                raise ValueError(f"Invalid {env}={raw!r}, expected 0 or 1")
            value = bool(int(raw))
        elif isinstance(default, bool):
            word = str(raw).lower()
            if word not in {"0", "1", "true", "false", "on", "off", "yes", "no"}:
                raise ValueError(f"Invalid {env}={raw!r}")
            value = word in {"1", "true", "yes", "on"}
        else:
            value = type(default)(raw)
            if value not in OPTIONS[name]:
                raise ValueError(f"Invalid {env}={raw!r}")
        if name in ("dit_w8a8", "vae_w8a8") and value:
            raise ValueError(f"{env}=1 is disabled under strict zero-quantization pure-BF16 compliance")
        values[name] = value
    return replace(cfg, **{k: v for k, v in values.items() if level or k in INIT})


_ENV = {key: os.environ[key] for key in NAMES if key in os.environ}
BOOT = parse(_ENV)
_last = BOOT
_request = ContextVar("h3_config", default=None)
scope = ContextVar("h3_request_scratch", default=None)
api_snapshot = ContextVar("h3_api_snapshot", default=None)
PACKET = "_h3_request_profile"


def snapshot_packet(cfg):
    import hmac

    body = json.dumps(asdict(cfg), separators=(",", ":"))
    key = os.environ["_H3_CTRL_SESSION"].encode()
    return [body, hmac.digest(key, body.encode(), "sha256").hex()]


def unpack_snapshot(packet):
    import hmac

    if not isinstance(packet, (list, tuple)) or len(packet) != 2:
        return None
    body, signature = packet
    if not isinstance(body, str) or not isinstance(signature, str) or len(body) > 4096:
        return None
    key = os.environ["_H3_CTRL_SESSION"].encode()
    expected = hmac.digest(key, body.encode(), "sha256").hex()
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        return None
    values = json.loads(body)
    values["dit_w8a8_skip_layers"] = tuple(values["dit_w8a8_skip_layers"])
    return Config(**values)


def current():
    return _request.get() or _last


def reload_from_ctrl_file():
    """An atomically replaced JSON object overlays the boot environment per request."""
    global _last
    if not CTRL:
        return BOOT
    try:
        path = Path(CTRL)
        try:
            data = json.loads(path.read_bytes())
        except FileNotFoundError:
            data = {}
        if not isinstance(data, dict) or data.keys() - NAMES.keys():
            raise ValueError("Control file must be an object of known H3_* settings")
        illegal = [key for key in data if NAMES[key] in INIT]
        if illegal:
            raise ValueError(f"Boot-only settings in control file: {illegal}")
        cfg = parse({**_ENV, **data})
        cfg = replace(cfg, **{name: getattr(BOOT, name) for name in INIT})
    except (OSError, ValueError, TypeError) as error:
        if STRICT:
            raise
        log(f"Control file rejected, retaining last snapshot: {error}")
        return _last
    if _last != cfg:
        log(f"Request settings {asdict(cfg)}")
    _last = cfg
    return cfg
