"""Cross-request dynamic batching (Clause 2.4) for MiniMax-H3-Image T2I on Ascend A3 TP2.

Two clean hooks:
  1. API coalescer on vllm_omni.entrypoints.openai.diffusion._generate_with_async_omni:
     Groups concurrent matching pure-T2I img_gen-* requests (up to H3_DIT_BATCH, default 4)
     behind a 1-batch NPU gate so CPU PNG encoding of batch k overlaps 100% with NPU
     execution of batch k+1.
  2. Worker executor on MiniMaxH3ImagePipeline.forward:
     Encodes each request's own seed/noise/prompt independently, snaps items to a shared
     32/256-aligned sequence length, builds static batched DiT kwargs once outside the
     6-step loop (preserving refiner_cache hits, static combined_indices, and zero-AllGather
     DP ownership for B=4), runs per-item SageA3 attention with zero cross-request leakage,
     and decodes each latent cleanly through DP-aligned overlapped VAE + zero-copy IPC.
"""

import asyncio
import json
import os
import socket
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext, suppress
from copy import copy
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from . import config
from ._aiv_loader import get_aiv

COALESCED_KEY = "_h3_coalesced"
EARLY_SOCK_KEY = "_h3_early_sock"
EARLY_WAVE_KEY = "_h3_early_wave"
DEFAULT_4K_GRAPH_HR = 16640
DEFAULT_4K_EAGER_HR = 16640


def _safe_log(msg: str) -> None:
    """Best-effort diagnostic logging that never aborts collectives, fallbacks, or SHM lifecycle."""
    try:
        log_fn = getattr(config, "log", None)
        if callable(log_fn):
            log_fn(msg)
    except Exception:  # noqa: BLE001
        pass

_PINNED_D2H_LOCK = threading.Lock()
_PINNED_D2H_FREE: dict[tuple[int, int, int], list[Any]] = {}
_MAX_PINNED_D2H_PER_SHAPE = 2
_MAX_PINNED_D2H_TOTAL_BYTES = 384 * 1024 * 1024
_PINNED_D2H_TOTAL_BYTES = 0
_D2H_STREAMS: dict[int, Any] = {}
_IPC_PATCH_LOCK = threading.Lock()


def _pinned_d2h_nbytes(key: tuple[int, int, int]) -> int:
    return int(key[0]) * int(key[1]) * int(key[2]) * 3


def _acquire_pinned_d2h(torch, bsz: int, height: int, width: int):
    global _PINNED_D2H_TOTAL_BYTES
    key = (bsz, height, width)
    use_pool = os.environ.get("H3_IPC_ZEROCOPY", "1") != "0"
    if use_pool:
        with _PINNED_D2H_LOCK:
            bucket = _PINNED_D2H_FREE.get(key)
            if bucket:
                buf = bucket.pop()
                _PINNED_D2H_TOTAL_BYTES = max(0, _PINNED_D2H_TOTAL_BYTES - _pinned_d2h_nbytes(key))
                if not bucket:
                    _PINNED_D2H_FREE.pop(key, None)
                buf._h3_d2h_pool_key = key
                return buf
    shape = (bsz, height, width, 3)
    try:
        buf = torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
        if use_pool and buf.is_pinned():
            buf._h3_d2h_pool_key = key
        return buf
    except RuntimeError:
        return torch.empty(shape, dtype=torch.uint8, device="cpu")


def _release_pinned_d2h(key: tuple[int, int, int], buf: Any) -> None:
    global _PINNED_D2H_TOTAL_BYTES
    if os.environ.get("H3_IPC_ZEROCOPY", "1") == "0":
        return
    nbytes = _pinned_d2h_nbytes(key)
    if nbytes > _MAX_PINNED_D2H_TOTAL_BYTES:
        return
    with _PINNED_D2H_LOCK:
        bucket = _PINNED_D2H_FREE.get(key)
        if bucket is not None and len(bucket) >= _MAX_PINNED_D2H_PER_SHAPE:
            return
        while _PINNED_D2H_TOTAL_BYTES + nbytes > _MAX_PINNED_D2H_TOTAL_BYTES and _PINNED_D2H_FREE:
            old_key = next(iter(_PINNED_D2H_FREE))
            old_bucket = _PINNED_D2H_FREE[old_key]
            old_bucket.pop(0)
            _PINNED_D2H_TOTAL_BYTES = max(0, _PINNED_D2H_TOTAL_BYTES - _pinned_d2h_nbytes(old_key))
            if not old_bucket:
                _PINNED_D2H_FREE.pop(old_key, None)
        _PINNED_D2H_FREE.setdefault(key, []).append(buf)
        _PINNED_D2H_TOTAL_BYTES += nbytes


def _get_d2h_stream(torch, device):
    idx = device.index if device.index is not None else torch.npu.current_device()
    stream = _D2H_STREAMS.get(idx)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _D2H_STREAMS[idx] = stream
    return stream


def prewarm_d2h_pool(device, height: int = 4096, width: int = 4096) -> bool:
    """Pre-warm D2H stream and B=4 (192 MiB) + B=3 (144 MiB) pinned host buffers on rank 0."""
    if os.environ.get("H3_IPC_ZEROCOPY", "1") == "0" or os.environ.get("H3_D2H_PREWARM", "1") == "0":
        return False
    try:
        import torch
        import torch.distributed as dist

        if device is None or getattr(device, "type", "") != "npu":
            return False
        if dist.is_initialized() and dist.get_rank() != 0:
            return False
        _get_d2h_stream(torch, device)
        warmed = []
        for bsz in (4, 3):
            key = (bsz, height, width)
            with _PINNED_D2H_LOCK:
                already = bool(_PINNED_D2H_FREE.get(key))
            if already:
                continue
            buf = _acquire_pinned_d2h(torch, bsz, height, width)
            if getattr(buf, "_h3_d2h_pool_key", None) == key:
                warmed.append((key, buf))
        for key, buf in warmed:
            _release_pinned_d2h(key, buf)
        return True
    except (RuntimeError, ValueError, OSError):
        return False


def _make_lazy_rgb_image_cls(image_cls):
    """Build a Pillow-version-agnostic lazy PIL.Image.Image view over a contiguous uint8 RGB ndarray."""

    class _ZeroCopyRgbImage(image_cls):
        def __init__(self, arr_c, owner=None):
            self._h3_lazy_im = None
            super().__init__()
            h, w = int(arr_c.shape[0]), int(arr_c.shape[1])
            self._size = (w, h)
            self._mode = "RGB"
            self._h3_backing = arr_c
            self._h3_owner = owner

        def _materialize(self):
            from PIL import Image

            real = Image.frombuffer("RGB", self._size, self._h3_backing, "raw", "RGB", 0, 1)
            self._h3_lazy_im = real.im
            self._im = real.im

        @property
        def im(self):
            if self._h3_lazy_im is None:
                self._materialize()
            return self._h3_lazy_im

        @im.setter
        def im(self, value):
            self._h3_lazy_im = value
            self._im = value

        def load(self):
            if self._h3_lazy_im is None:
                self._materialize()
            return super().load()

        def close(self):
            if self._h3_lazy_im is None:
                self._h3_backing = None
                self._h3_owner = None
                return
            super().close()

    return _ZeroCopyRgbImage


_LAZY_RGB_IMAGE_CLS = None


def _wrap_post_process_fn(orig_fn):
    """Wrap MiniMax-H3-Image post_process_func to return zero-copy PIL.Image views backed by SHM."""
    if orig_fn is None or getattr(orig_fn, "_h3_zc_wrapped", False) is True:
        return orig_fn

    def post_process_func(images, output_type: str = "pil"):
        global _LAZY_RGB_IMAGE_CLS
        if os.environ.get("H3_IPC_ZEROCOPY", "1") != "0" and output_type == "pil":
            import numpy as np
            import torch
            from PIL import Image

            if (
                isinstance(images, torch.Tensor)
                and images.dtype == torch.uint8
                and images.ndim == 4
                and images.shape[-1] == 3
                and images.device.type == "cpu"
            ):
                use_lazy = os.environ.get("H3_LAZY_PIL", "1") != "0"
                if use_lazy and _LAZY_RGB_IMAGE_CLS is None:
                    _LAZY_RGB_IMAGE_CLS = _make_lazy_rgb_image_cls(Image.Image)
                t_c = images if images.is_contiguous() else images.contiguous()
                arrays = t_c.numpy()
                out_imgs = []
                for array in arrays:
                    h, w = int(array.shape[0]), int(array.shape[1])
                    arr_c = array if array.flags.c_contiguous else np.ascontiguousarray(array)
                    if use_lazy:
                        im = _LAZY_RGB_IMAGE_CLS(arr_c, owner=t_c)
                    else:
                        im = Image.frombuffer("RGB", (w, h), arr_c, "raw", "RGB", 0, 1)
                        im._h3_backing = arr_c
                        im._h3_owner = t_c
                    out_imgs.append(im)
                return out_imgs
        return orig_fn(images, output_type=output_type)

    post_process_func._h3_zc_wrapped = True
    return post_process_func


def _ensure_ipc_zerocopy(engine_client: Any = None) -> None:
    """Idempotently install #4A zero-copy SHM tensor packing and zero-copy PIL post-processing."""
    if os.environ.get("H3_IPC_ZEROCOPY", "1") == "0":
        return
    if "vllm_omni" not in sys.modules and engine_client is None:
        return
    with _IPC_PATCH_LOCK:
        ipc_mod = sys.modules.get("vllm_omni.diffusion.ipc")
        if ipc_mod is None and "vllm_omni" in sys.modules:
            try:
                import vllm_omni.diffusion.ipc as ipc_mod
            except Exception:  # noqa: BLE001
                ipc_mod = None
        if ipc_mod is not None and getattr(ipc_mod._tensor_to_shm, "_h3_zc_patched", False) is not True:
            orig_to_shm = ipc_mod._tensor_to_shm

            @wraps(orig_to_shm)
            def _h3_tensor_to_shm(
                tensor,
                d2h_stream=None,
                created=None,
                *,
                enable_registered_shm: bool = False,
            ):
                if os.environ.get("H3_IPC_ZEROCOPY", "1") != "0" and tensor.device.type == "cpu":
                    import torch

                    original_dtype = tensor.dtype
                    guard = getattr(tensor, "_h3_prebuilt_shm", None)
                    handle = None
                    if guard is not None:
                        try:
                            delattr(tensor, "_h3_prebuilt_shm")
                        except AttributeError:
                            pass
                        handle = guard.consume()
                    if handle is None:
                        t = tensor.detach()
                        if original_dtype == torch.bfloat16:
                            t = t.to(torch.float32)
                        if not t.is_contiguous():
                            t = t.contiguous()
                        handle = ipc_mod._array_to_shm(t.numpy())
                    handle["borrow_on_unpack"] = True
                    handle.update(
                        {
                            "__tensor_shm__": True,
                            "torch_dtype": str(original_dtype),
                        }
                    )
                    if created is not None:
                        created.append(handle)
                    pool_key = getattr(tensor, "_h3_d2h_pool_key", None)
                    if pool_key is not None:
                        try:
                            delattr(tensor, "_h3_d2h_pool_key")
                        except AttributeError:
                            pass
                        _release_pinned_d2h(pool_key, tensor)
                    return handle
                return orig_to_shm(
                    tensor,
                    d2h_stream=d2h_stream,
                    created=created,
                    enable_registered_shm=enable_registered_shm,
                )

            _h3_tensor_to_shm._h3_zc_patched = True
            ipc_mod._tensor_to_shm = _h3_tensor_to_shm
            config.log("Installed zero-copy CPU->SHM _tensor_to_shm patch (borrow_on_unpack=True)")

        pipe_mod = sys.modules.get("vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image")
        if pipe_mod is not None:
            orig_getter = getattr(pipe_mod, "get_minimax_h3_image_post_process_func", None)
            if orig_getter is not None and getattr(orig_getter, "_h3_zc_patched", False) is not True:

                @wraps(orig_getter)
                def _wrapped_getter(od_config):
                    return _wrap_post_process_fn(orig_getter(od_config))

                _wrapped_getter._h3_zc_patched = True
                pipe_mod.get_minimax_h3_image_post_process_func = _wrapped_getter

        reg_mod = sys.modules.get("vllm_omni.diffusion.registry")
        if reg_mod is not None:
            orig_reg_get = getattr(reg_mod, "get_diffusion_post_process_func", None)
            if orig_reg_get is not None and getattr(orig_reg_get, "_h3_zc_patched", False) is not True:

                @wraps(orig_reg_get)
                def _wrapped_reg_get(od_config):
                    fn = orig_reg_get(od_config)
                    if getattr(od_config, "model_class_name", None) == "MiniMaxH3ImagePipeline":
                        return _wrap_post_process_fn(fn)
                    return fn

                _wrapped_reg_get._h3_zc_patched = True
                reg_mod.get_diffusion_post_process_func = _wrapped_reg_get

        if engine_client is not None:
            # Wrap already-instantiated InlineStageDiffusionClient -> DiffusionEngine.post_process_func.
            candidates = [engine_client]
            for attr in ("stage_clients", "stage_list", "_stage_clients", "stages"):
                seq = getattr(engine_client, attr, None)
                if isinstance(seq, (list, tuple)):
                    candidates.extend(seq)
                elif isinstance(seq, dict):
                    candidates.extend(seq.values())
            for obj in candidates:
                eng = getattr(obj, "_engine", None) or getattr(obj, "engine", None) or getattr(obj, "diffusion_engine", None)
                if eng is None:
                    continue
                od_cfg = getattr(eng, "od_config", None)
                if getattr(od_cfg, "model_class_name", None) == "MiniMaxH3ImagePipeline":
                    cur_pp = getattr(eng, "post_process_func", None)
                    if cur_pp is not None and getattr(cur_pp, "_h3_zc_wrapped", False) is not True:
                        eng.post_process_func = _wrap_post_process_fn(cur_pp)
                        config.log("Wrapped live DiffusionEngine.post_process_func for zero-copy PIL")


def _extract_t2i_prompt(prompt: Any) -> str | None:
    """Return raw prompt text iff this is a pure single-prompt T2I request with no refs/neg."""
    if isinstance(prompt, str):
        return prompt if prompt.strip() else None
    if isinstance(prompt, dict):
        if prompt.get("multi_modal_data") or prompt.get("negative_prompt"):
            return None
        text = prompt.get("prompt")
        return text if isinstance(text, str) and text.strip() else None
    mm = getattr(prompt, "multi_modal_data", None)
    neg = getattr(prompt, "negative_prompt", None)
    text = getattr(prompt, "prompt", None)
    if mm or neg:
        return None
    return text if isinstance(text, str) and text.strip() else None


def _coalesce_key(engine_client: Any, gen_params: Any, cfg_packet: Any) -> tuple | None:
    """Only coalesce requests with identical resolution, steps, sampling settings, and server config."""
    n_out = getattr(gen_params, "num_outputs_per_prompt", 1)
    if n_out not in (None, 1):
        return None
    out_type = getattr(gen_params, "output_type", None) or "pil"
    if out_type != "pil":
        return None
    if (
        getattr(gen_params, "lora_request", None) is not None
        or getattr(gen_params, "sigmas", None) is not None
        or getattr(gen_params, "attention_schedule", None) is not None
        or getattr(gen_params, "layers", 4) not in (None, 4)
    ):
        return None
    extra = getattr(gen_params, "extra_args", None) or {}
    allowed = {config.PACKET, "min_generation_area"}
    if set(extra.keys()) - allowed:
        return None
    w = getattr(gen_params, "width", None)
    h = getattr(gen_params, "height", None)
    # Only coalesce resolutions whose latent token count satisfies specialized multi-doc runner bounds (hr>=512, used>=256).
    if isinstance(w, int) and isinstance(h, int) and (w * h < 512 * 512 or (w * h) // (32 * 32) < 256):
        return None
    w_missing = bool(getattr(gen_params, "width_not_provided", False))
    h_missing = bool(getattr(gen_params, "height_not_provided", False))
    steps = getattr(gen_params, "num_inference_steps", None)
    gs = getattr(gen_params, "guidance_scale", None)
    tcfg = getattr(gen_params, "true_cfg_scale", None)
    gdev = getattr(gen_params, "generator_device", None)
    min_area = extra.get("min_generation_area", None)
    pkt_sig = tuple(cfg_packet) if isinstance(cfg_packet, list) else cfg_packet
    return (id(engine_client), w, h, w_missing, h_missing, steps, gs, tcfg, gdev, min_area, pkt_sig)


def _slice_result(result: Any, idx: int) -> Any:
    """Create a shallow per-caller copy of AsyncOmni output containing only images[idx]."""
    out = copy(result)
    imgs = getattr(result, "images", None)
    if imgs is None:
        raise RuntimeError("Batched H3 output missing images attribute")
    if len(imgs) == 1 and isinstance(imgs[0], list):
        imgs = imgs[0]
    if idx >= len(imgs):
        raise RuntimeError(f"Batched H3 output missing image index {idx} (got {len(imgs)})")
    out.images = [imgs[idx]]
    return out


def _can_build_omni_early_shell() -> bool:
    if os.environ.get("H3_EARLY_W1_SHELL", "1").strip() == "0":
        return False
    try:
        from vllm_omni.outputs import OmniRequestOutput  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _make_early_result(w: "_Waiter", im: Any, tpl: Any) -> Any:
    if os.environ.get("H3_EARLY_W1_SHELL", "1").strip() != "0":
        try:
            from vllm_omni.outputs import OmniRequestOutput
            return OmniRequestOutput(
                request_id=str(w.kwargs.get("request_id", "")),
                finished=True,
                final_output_type="image",
                images=[im],
            )
        except Exception:  # noqa: BLE001
            pass
    if tpl is None:
        return None
    out = copy(tpl)
    out.images = [im]
    return out


@dataclass
class _Waiter:
    prompt_text: str
    seed: int
    engine_client: Any
    gen_params: Any
    stage_configs: list[Any]
    kwargs: dict[str, Any]
    future: asyncio.Future
    arrival_ts: float = 0.0


@dataclass
class _KeyQueue:
    waiters: list[_Waiter] = field(default_factory=list)
    full_event: asyncio.Event = field(default_factory=asyncio.Event)
    arrive_event: asyncio.Event = field(default_factory=asyncio.Event)
    runner_task: asyncio.Task | None = None


class _EarlyShmOwner:
    """Keep an early-released or transferred SharedMemory mapping alive until its views are GC'd."""

    def __init__(self, shm: Any) -> None:
        self._shm = shm

    def disarm(self) -> None:
        self._shm = None

    def __del__(self) -> None:
        shm = getattr(self, "_shm", None)
        self._shm = None
        if shm is None:
            return
        try:
            shm.close()
        except Exception as exc:  # noqa: BLE001
            # P1-3 FIX: Enqueue into _DEFERRED_SHM_CLEANUPS FIRST (deduped by shm identity), log best-effort AFTER.
            enqueued = False
            try:
                owner_cls = _ShmOwner
                lock_obj = _DEFERRED_SHM_LOCK
                q_list = _DEFERRED_SHM_CLEANUPS
                if owner_cls is not None and lock_obj is not None and q_list is not None:
                    owner = owner_cls(shm_obj=shm)
                    owner._close_warned = True
                    with lock_obj:
                        if not any(existing.shm_obj is shm for existing in q_list):
                            owner.deferred = True
                            q_list.append(owner)
                            enqueued = True
            except Exception:  # noqa: BLE001
                pass
            if enqueued:
                try:
                    log_fn = getattr(config, "log", None)
                    if callable(log_fn):
                        log_fn(f"Deferred transferred SHM close retry scheduled: {exc!r}")
                except Exception:  # noqa: BLE001
                    pass


def _shm_owned_tensor(torch_mod: Any, shm: Any, shape: tuple[int, ...]) -> Any:
    """Build a complete zero-copy CPU uint8 Tensor over `shm.buf`; arm close ownership ONLY after from_numpy succeeds."""
    import numpy as _np

    class _OwnedNdarray(_np.ndarray):
        pass

    # P1-2 FIX: Keep _EarlyShmOwner disarmed until torch.from_numpy() succeeds so failure never double-closes shm!
    owner = _EarlyShmOwner(None)
    arr = _np.ndarray(shape, dtype=_np.uint8, buffer=shm.buf).view(_OwnedNdarray)
    arr._h3_shm_owner = owner
    try:
        tensor = torch_mod.from_numpy(arr)
    except BaseException:
        owner.disarm()
        arr._h3_shm_owner = None
        del arr
        raise
    owner._shm = shm
    return tensor


class _ApiCoalescer:
    """Event-loop-local request coalescer with a 1-in-flight NPU dispatch gate."""

    def __init__(self) -> None:
        self._lock: asyncio.Lock | None = None
        self._npu_gate: asyncio.Semaphore | None = None
        self._queues: dict[tuple, _KeyQueue] = {}
        self._last_bsz: dict[tuple, int] = {}
        self._last_done_ts: dict[tuple, float] = {}
        self._last_early_released: dict[tuple, bool] = {}
        self._observed_refill_s: dict[tuple, float] = {}
        self._ipc_checked = False
        self._result_template: Any = None
        self._early_sock: socket.socket | None = None
        self._early_sock_path: str | None = None
        self._early_waves: dict[str, list[_Waiter]] = {}
        self._early_released_waves: set[str] = set()
        self._early_shm_cache: dict[str, tuple[_EarlyShmOwner, Any]] = {}

    def _ensure_early_sock(self, loop: asyncio.AbstractEventLoop) -> str | None:
        if self._early_sock_path is not None:
            return self._early_sock_path
        if not hasattr(socket, "AF_UNIX"):
            return None
        path = f"/tmp/h3_early_{os.getpid()}.sock"
        try:
            with suppress(OSError):
                os.unlink(path)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(path)
            sock.setblocking(False)
            loop.add_reader(sock.fileno(), self._on_early_datagram)
            self._early_sock = sock
            self._early_sock_path = path
            return path
        except OSError:
            return None

    def _on_early_datagram(self) -> None:
        sock = self._early_sock
        if sock is None:
            return
        from multiprocessing.shared_memory import SharedMemory

        import numpy as np
        from PIL import Image

        global _LAZY_RGB_IMAGE_CLS
        use_lazy = os.environ.get("H3_LAZY_PIL", "1") != "0"
        if use_lazy and _LAZY_RGB_IMAGE_CLS is None:
            _LAZY_RGB_IMAGE_CLS = _make_lazy_rgb_image_cls(Image.Image)

        while True:
            try:
                raw, _ = sock.recvfrom(4096)
            except BlockingIOError:
                return
            except OSError:
                return
            try:
                msg = json.loads(raw.decode("utf-8"))
                shm_name = msg["shm_name"]
                wave_id = msg["wave_id"]
                indices = msg["indices"]
                shape = tuple(int(x) for x in msg["shape"])
            except Exception:  # noqa: BLE001
                continue
            shared = msg.get("shared_stage") is True
            batch = self._early_waves.get(wave_id)
            tpl = self._result_template
            can_shell = (tpl is not None) or _can_build_omni_early_shell()
            cached_pair = self._early_shm_cache.get(wave_id) if shared else None
            if cached_pair is not None:
                if not batch or not can_shell:
                    continue
                owner, arr = cached_pair
            else:
                shm = None
                try:
                    shm = SharedMemory(name=shm_name, create=False)
                except OSError:
                    continue
                if shared:
                    with suppress(Exception):
                        from multiprocessing import resource_tracker

                        resource_tracker.unregister(shm._name, "shared_memory")
                else:
                    with suppress(OSError):
                        shm.unlink()
                if not batch or not can_shell:
                    with suppress(Exception):
                        shm.close()
                    continue
                owner = _EarlyShmOwner(shm)
                arr = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
                if shared:
                    self._early_shm_cache[wave_id] = (owner, arr)
            try:
                released = 0
                for slot, idx in enumerate(indices):
                    if 0 <= idx < len(batch):
                        w = batch[idx]
                        if not w.future.done():
                            frame = arr[idx if shared else slot]
                            if use_lazy:
                                im = _LAZY_RGB_IMAGE_CLS(frame, owner=owner)
                            else:
                                h, w_px = int(frame.shape[0]), int(frame.shape[1])
                                im = Image.frombuffer("RGB", (w_px, h), frame, "raw", "RGB", 0, 1)
                                im._h3_backing = frame
                                im._h3_owner = owner
                            out = _make_early_result(w, im, tpl)
                            if out is not None:
                                w.future.set_result(out)
                                released += 1
                if released:
                    self._early_released_waves.add(wave_id)
                    _safe_log(f"Early Pair-0 HTTP release wave={wave_id[:8]} indices={indices} count={released}")
            except Exception as exc:  # noqa: BLE001
                _safe_log(f"Early Pair-0 receive fallback: {exc!r}")

    def _ensure_primitives(self) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
            self._npu_gate = asyncio.Semaphore(1)

    async def submit(
        self,
        orig,
        key: tuple,
        max_batch: int,
        wait_ms: int,
        prompt_text: str,
        seed: int,
        engine_client: Any,
        gen_params: Any,
        stage_configs: list[Any],
        kwargs: dict[str, Any],
    ):
        self._ensure_primitives()
        if not self._ipc_checked:
            self._ipc_checked = True
            _ensure_ipc_zerocopy(engine_client)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        waiter = _Waiter(
            prompt_text=prompt_text,
            seed=seed,
            engine_client=engine_client,
            gen_params=gen_params,
            stage_configs=stage_configs,
            kwargs=kwargs,
            future=fut,
            arrival_ts=loop.time(),
        )
        assert self._lock is not None
        eff_max_batch = max(1, min(5, int(max_batch)))
        async with self._lock:
            q = self._queues.get(key)
            if q is None:
                q = _KeyQueue()
                self._queues[key] = q
            q.waiters.append(waiter)
            q.arrive_event.set()
            if len(q.waiters) >= eff_max_batch:
                q.full_event.set()
            if q.runner_task is None or q.runner_task.done():
                q.runner_task = loop.create_task(self._drain(orig, key, eff_max_batch, wait_ms))
        return await fut

    async def _drain(self, orig, key: tuple, max_batch: int, wait_ms: int) -> None:
        assert self._lock is not None and self._npu_gate is not None
        loop = asyncio.get_running_loop()
        first_batch = True
        try:
            while True:
                async with self._npu_gate:
                    async with self._lock:
                        q = self._queues.get(key)
                        if q is not None:
                            q.waiters = [w for w in q.waiters if not w.future.done()]
                        if q is None or not q.waiters:
                            self._queues.pop(key, None)
                            if len(self._last_done_ts) > 32:
                                now_ts = loop.time()
                                stale = [k for k, ts in self._last_done_ts.items() if now_ts - ts > 60.0]
                                for k in stale:
                                    self._last_done_ts.pop(k, None)
                                    self._last_bsz.pop(k, None)
                                    self._last_early_released.pop(k, None)
                                    self._observed_refill_s.pop(k, None)
                            return
                        n_wait = len(q.waiters)
                        recent = (loop.time() - self._last_done_ts.get(key, -1e9)) < 3.0
                        prev_bsz = self._last_bsz.get(key, 0) if recent else 0
                        # On cold start (first_batch) or explicit wait_ms >= 1000, wait up to wait_ms
                        # for max_batch. After a recent full B>=4 wave (prev_bsz >= 4), use an adaptive
                        # idle-gap window (default 450 ms reset on each arriving waiter, hard cap 750 ms,
                        # immediate wakeup at max_batch) to keep Conc=5 coalesced into 4,4,4,3 waves.
                        eff_wait_ms = wait_ms
                        explicit_wait = "H3_DIT_BATCH_WAIT_MS" in os.environ or wait_ms != 60
                        use_idle_gap = False
                        if wait_ms >= 1000:
                            need_wait = n_wait < max_batch and wait_ms > 0
                        elif max_batch >= 4 and prev_bsz >= 2 and wait_ms > 0 and not explicit_wait:
                            need_wait = n_wait < max_batch
                            use_idle_gap = need_wait
                        elif first_batch:
                            need_wait = n_wait < max_batch and wait_ms > 0
                            eff_wait_ms = wait_ms if explicit_wait else max(wait_ms, 200)
                        elif max_batch >= 3 and prev_bsz >= max_batch and wait_ms > 0:
                            need_wait = n_wait < max_batch
                            eff_wait_ms = wait_ms if explicit_wait else max(wait_ms, 280)
                        else:
                            need_wait = n_wait < min(max_batch, 2) and wait_ms > 0
                        if need_wait and not use_idle_gap:
                            q.full_event.clear()
                    if use_idle_gap:
                        try:
                            first_gap_s = max(
                                0.05, float(os.environ.get("H3_DIT_BATCH_FIRST_GAP_MS", "1500")) / 1000.0
                            )
                        except ValueError:
                            first_gap_s = 1.5
                        try:
                            idle_gap_s = max(
                                0.01, float(os.environ.get("H3_DIT_BATCH_IDLE_GAP_MS", "200")) / 1000.0
                            )
                        except ValueError:
                            idle_gap_s = 0.35
                        try:
                            hard_cap_s = max(
                                first_gap_s, float(os.environ.get("H3_DIT_BATCH_HARD_CAP_MS", "2000")) / 1000.0
                            )
                        except ValueError:
                            hard_cap_s = 2.0
                        try:
                            early_gap_s = max(
                                idle_gap_s, float(os.environ.get("H3_DIT_BATCH_EARLY_GAP_MS", "400")) / 1000.0
                            )
                        except ValueError:
                            early_gap_s = max(idle_gap_s, 0.4)
                        was_early = bool(self._last_early_released.get(key, False))
                        adaptive_early = os.environ.get("H3_DIT_BATCH_ADAPTIVE_EARLY", "0").strip() == "1"
                        try:
                            min_early_s = max(
                                0.05, float(os.environ.get("H3_DIT_BATCH_MIN_EARLY_MS", "180")) / 1000.0
                            )
                        except ValueError:
                            min_early_s = 0.18
                        obs_refill = self._observed_refill_s.get(key, 0.0)
                        if adaptive_early and was_early and obs_refill > 0.0:
                            eff_early_gap_s = min(early_gap_s, max(min_early_s, 1.35 * obs_refill + 0.05))
                        else:
                            eff_early_gap_s = early_gap_s
                        now0 = loop.time()
                        deadline = now0 + hard_cap_s
                        early_deadline = now0 + eff_early_gap_s
                        while True:
                            async with self._lock:
                                q = self._queues.get(key)
                                if q is not None:
                                    q.waiters = [w for w in q.waiters if not w.future.done()]
                                if q is None or not q.waiters or len(q.waiters) >= max_batch:
                                    break
                                cur_t = loop.time()
                                rem = deadline - cur_t
                                if rem <= 0.0:
                                    break
                                q.arrive_event.clear()
                                last_arr = max(w.arrival_ts for w in q.waiters)
                                idle_rem = max(0.0, (last_arr + idle_gap_s) - cur_t) if adaptive_early else idle_gap_s
                                if len(q.waiters) <= 1:
                                    gap_s = first_gap_s
                                elif was_early:
                                    gap_s = max(max(0.0, early_deadline - cur_t), idle_rem)
                                else:
                                    gap_s = idle_rem
                                if gap_s <= 0.0:
                                    break
                                step_timeout = min(gap_s, rem)
                            try:
                                await asyncio.wait_for(q.arrive_event.wait(), timeout=step_timeout)
                            except TimeoutError:
                                break
                    elif need_wait:
                        try:
                            await asyncio.wait_for(q.full_event.wait(), timeout=eff_wait_ms / 1000.0)
                        except TimeoutError:
                            pass
                    async with self._lock:
                        q = self._queues.get(key)
                        if q is not None:
                            q.waiters = [w for w in q.waiters if not w.future.done()]
                        if q is None or not q.waiters:
                            self._queues.pop(key, None)
                            return
                        batch = q.waiters[:max_batch]
                        del q.waiters[:max_batch]
                        if len(q.waiters) < max_batch:
                            q.full_event.clear()
                    if use_idle_gap and len(batch) >= max_batch and self._last_early_released.get(key, False):
                        prev_done = self._last_done_ts.get(key, -1e9)
                        last_arr_b = max(w.arrival_ts for w in batch)
                        refill_dt = last_arr_b - prev_done
                        if 0.001 <= refill_dt <= early_gap_s:
                            prev_obs = self._observed_refill_s.get(key, 0.0)
                            if refill_dt > prev_obs:
                                self._observed_refill_s[key] = refill_dt
                                _safe_log(
                                    f"Adaptive coalescer observed pair1 refill={refill_dt * 1000.0:.1f}ms "
                                    f"(next_early_gap={min(early_gap_s, max(min_early_s, 1.35 * refill_dt + 0.05)) * 1000.0:.1f}ms)"
                                )
                    first_batch = False
                    self._last_bsz[key] = len(batch)

                    lead = batch[0]
                    early_wave_id: str | None = None
                    try:
                        gp = copy(lead.gen_params)
                        if len(batch) > 1:
                            _safe_log(f"Coalesced batch size={len(batch)} wh=({key[1]},{key[2]})")
                            extra_map = {
                                **(gp.extra_args or {}),
                                COALESCED_KEY: [{"prompt": w.prompt_text, "seed": w.seed} for w in batch[1:]],
                            }
                            if (
                                len(batch) in (3, 4)
                                and (self._result_template is not None or _can_build_omni_early_shell())
                                and os.environ.get("H3_EARLY_PAIR0_RELEASE", "0") == "1"
                                and os.environ.get("H3_IPC_ZEROCOPY", "1") != "0"
                            ):
                                esock = self._ensure_early_sock(loop)
                                if esock is not None:
                                    early_wave_id = uuid.uuid4().hex
                                    extra_map[EARLY_SOCK_KEY] = esock
                                    extra_map[EARLY_WAVE_KEY] = early_wave_id
                                    self._early_waves[early_wave_id] = batch
                            gp.extra_args = extra_map
                        result = await orig(lead.engine_client, gp, lead.stage_configs, **lead.kwargs)
                    except BaseException as exc:
                        if early_wave_id is not None:
                            self._early_waves.pop(early_wave_id, None)
                            self._early_shm_cache.pop(early_wave_id, None)
                            self._early_released_waves.discard(early_wave_id)
                        self._last_done_ts[key] = loop.time()
                        for w in batch:
                            if not w.future.done():
                                if isinstance(exc, asyncio.CancelledError):
                                    w.future.cancel()
                                else:
                                    w.future.set_exception(exc)
                        if isinstance(exc, asyncio.CancelledError):
                            raise
                        continue
                    actually_early = False
                    if early_wave_id is not None:
                        self._on_early_datagram()
                        self._early_waves.pop(early_wave_id, None)
                        self._early_shm_cache.pop(early_wave_id, None)
                        actually_early = (early_wave_id in self._early_released_waves) or any(
                            w.future.done() for w in batch
                        )
                        self._early_released_waves.discard(early_wave_id)
                    self._last_early_released[key] = actually_early
                    self._last_done_ts[key] = loop.time()
                    if self._result_template is None:
                        try:
                            tpl = copy(result)
                            tpl.images = []
                            self._result_template = tpl
                        except Exception:  # noqa: BLE001
                            pass

                    if len(batch) == 1:
                        if not lead.future.done():
                            lead.future.set_result(result)
                    else:
                        for idx, w in enumerate(batch):
                            if not w.future.done():
                                try:
                                    w.future.set_result(_slice_result(result, idx))
                                except Exception as exc:  # noqa: BLE001 - propagate slice errors per caller
                                    w.future.set_exception(exc)
        finally:
            # Never strand remaining queued waiters if this runner exits via CancelledError or any BaseException.
            q = self._queues.get(key)
            if q is not None:
                q.waiters = [w for w in q.waiters if not w.future.done()]
                if q.waiters:
                    if not loop.is_closed():
                        q.runner_task = loop.create_task(self._drain(orig, key, max_batch, wait_ms))
                    else:
                        for w in q.waiters:
                            if not w.future.done():
                                w.future.cancel()
                        q.waiters.clear()
                        self._queues.pop(key, None)
                else:
                    self._queues.pop(key, None)


_COALESCER = _ApiCoalescer()


def _shared_seq_len(raw_lens: list[int], bsz: int, used_lens: list[int] | None = None) -> int:
    """Choose one uniform aligned sequence length for all items in a coalesced batch."""
    cfg = config.current()
    if (
        used_lens
        and bsz in (2, 3, 4, 5)
        and cfg.dit_superpipe < 3
        and os.environ.get("H3_DIT_DYNAMIC_HR", "1") != "0"
    ):
        max_used = max(used_lens)
        if 16384 <= max_used <= DEFAULT_4K_EAGER_HR:
            _hr_align = int(os.environ.get("H3_HR_ALIGN", "32").strip() or "32")
            if _hr_align not in (32, 64, 128):
                raise ValueError(f"Invalid H3_HR_ALIGN={_hr_align!r}; expected 32, 64, or 128")
            _cand = ((max_used + _hr_align - 1) // _hr_align) * _hr_align
            return _cand if _cand <= DEFAULT_4K_EAGER_HR else ((max_used + 31) // 32) * 32
    max_raw = max(raw_lens)
    if bsz in (2, 3, 4, 5) and 16384 <= max_raw <= DEFAULT_4K_EAGER_HR and cfg.dit_superpipe < 3:
        return DEFAULT_4K_EAGER_HR
    if bsz in (2, 3) and 16384 <= max_raw <= DEFAULT_4K_GRAPH_HR:
        return DEFAULT_4K_GRAPH_HR
    if bsz in (2, 3) and max_raw > DEFAULT_4K_GRAPH_HR:
        return ((max_raw + 255) // 256) * 256
    return ((max_raw + 31) // 32) * 32


def _noise_rows_npu(m, pipe, generator, latent_h: int, latent_w: int, dev):
    """Generate and patchify target noise directly on NPU (bit-exact to CPU 8D einsum, zero sync)."""
    if os.environ.get("H3_NPU_NOISE_PATCHIFY", "1") == "0":
        return pipe._noise_rows(generator, latent_h, latent_w).to(dev)
    import torch

    noise = torch.randn(
        1,
        m._LATENT_CHANNELS,
        1,
        latent_h,
        latent_w,
        generator=generator,
        device=generator.device,
        dtype=torch.float32,
    )
    if noise.device != dev:
        noise = noise.to(dev, non_blocking=True)
    ph, pw = latent_h // 2, latent_w // 2
    return (
        noise.reshape(m._LATENT_CHANNELS, ph, 2, pw, 2)
        .permute(1, 3, 0, 2, 4)
        .reshape(ph * pw, m._LATENT_CHANNELS * 4)
        .contiguous()
    )


def _build_static_batched_kwargs_packed(packed_items, transformer, dev, *, alloc_x_base: bool):
    """Build static batched DiT kwargs directly from packed dicts (no dead per-branch x_base/audio_x_base)."""
    import torch
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_ROW_WIDTH,
        MINIMAX_H3_VIDEO_ROW_WIDTH,
    )

    bsz = len(packed_items)
    total_seq = sum(int(item["seq_len"]) for item in packed_items)
    img_pos_cpu = []
    audio_pos_cpu = []
    text_pos_cpu = []
    update_cpu = []
    tag_cpu = []
    pos_id_cpu = []
    text_embed_parts = []
    cu_bounds = [0]
    refiner_bounds = [0]
    max_seqlen = 0
    refiner_max_seqlen = 0
    batch_slices = []

    seq_offset = 0
    text_offset = 0
    for item in packed_items:
        packed = item["packed"]
        seq_len = int(item["seq_len"])
        used_len = int(item["used_len"])
        text_len = int(item["text_len"])
        img_pos_cpu.append(packed["img_pos"].view(-1).to(torch.long) + seq_offset)
        audio_pos_cpu.append(packed["audio_pos"].view(-1).to(torch.long) + seq_offset)
        text_pos_cpu.append(packed["text_pos"].view(-1).to(torch.long) + seq_offset)
        update_cpu.append(packed["update_mask"].view(-1).to(torch.bool))
        tag_cpu.append(item["tags"].view(-1).to(torch.long))
        pos_id_cpu.append(packed["img_position_ids"])
        text_embed_parts.append(item["hidden"])

        real_end = seq_offset + used_len
        padded_end = seq_offset + seq_len
        cu_bounds.append(real_end)
        if padded_end != real_end:
            cu_bounds.append(padded_end)
        max_seqlen = max(max_seqlen, used_len, seq_len - used_len)
        batch_slices.append((seq_offset, padded_end, used_len))

        text_offset += text_len
        refiner_bounds.append(text_offset)
        refiner_max_seqlen = max(refiner_max_seqlen, text_len)
        seq_offset = padded_end

    img_pos_all = torch.cat(img_pos_cpu).to(dev, non_blocking=True)
    audio_pos_all = torch.cat(audio_pos_cpu).to(dev, non_blocking=True)
    text_pos_all = torch.cat(text_pos_cpu).to(dev, non_blocking=True)
    update_all = torch.cat(update_cpu).to(dev, non_blocking=True)
    img_pos_ids_all = torch.cat(pos_id_cpu, dim=0).to(dev, non_blocking=True)[None]

    if alloc_x_base:
        x_base = torch.zeros(1, total_seq, MINIMAX_H3_VIDEO_ROW_WIDTH, dtype=torch.float32, device=dev)
        audio_x = torch.zeros(1, total_seq, MINIMAX_H3_AUDIO_ROW_WIDTH, dtype=torch.float32, device=dev)
    else:
        # 0-copy expanded dummy views when fast_embed_spec projects directly from video_rows_cat.
        x_base = torch.zeros((1, 1, MINIMAX_H3_VIDEO_ROW_WIDTH), dtype=torch.float32, device=dev).expand(
            1, total_seq, MINIMAX_H3_VIDEO_ROW_WIDTH
        )
        audio_x = torch.zeros((1, 1, MINIMAX_H3_AUDIO_ROW_WIDTH), dtype=torch.float32, device=dev).expand(
            1, total_seq, MINIMAX_H3_AUDIO_ROW_WIDTH
        )
    zero_inv = torch.zeros(total_seq, dtype=torch.int64, device=dev)

    # Keep prompt_embeds, refiner cu_seqlens, rope_table, token_tags, and static combined_indices
    # as version-tracked non-inference tensors so refiner_cache, rope_same, and idx_same hit on steps 1..5.
    with torch.inference_mode(False), torch.no_grad():
        prompt_embeds = torch.cat(text_embed_parts)
        if prompt_embeds.is_inference():
            prompt_embeds = prompt_embeds.clone()
        refiner_cu = torch.tensor(refiner_bounds, dtype=torch.int32, device=dev)
        if refiner_cu.is_inference():
            refiner_cu = refiner_cu.clone()
        if hasattr(transformer, "_rope_local_span") and transformer._rope_local_span(total_seq) == (0, total_seq):
            rope_all = transformer.prepare_rope_table(img_pos_ids_all, seq_len=total_seq)
        else:
            rope_parts = [
                transformer.prepare_rope_table(p.to(dev)[None], seq_len=int(item["seq_len"]))
                for p, item in zip(pos_id_cpu, packed_items, strict=True)
            ]
            rope_all = torch.cat(rope_parts, dim=0)
        if rope_all.is_inference():
            rope_all = rope_all.clone()
        token_tags_all = torch.cat(tag_cpu).to(dev, non_blocking=True)
        if token_tags_all.is_inference():
            token_tags_all = token_tags_all.clone()
        combined_indices_static = token_tags_all.clamp(min=0)
        if combined_indices_static.is_inference():
            combined_indices_static = combined_indices_static.clone()

    base_kwargs = {
        "audio_x": audio_x,
        "img_position_ids": img_pos_ids_all,
        "update_mask": update_all,
        "token_tags": token_tags_all,
        "skip_mask_out_condition": True,
        "prompt_embeds": prompt_embeds,
        "img_pos_info": {"position_ids": img_pos_all},
        "audio_pos_info": {"position_ids": audio_pos_all},
        "text_pos_info": {"position_ids": text_pos_all},
        "img_pos_for_infer_output_info": {"position_ids": img_pos_all},
        "packed_seq_params": {
            "cu_seqlens_q": torch.tensor(cu_bounds, dtype=torch.int32, device=dev),
            "max_seqlen_q": max_seqlen,
            "num_requests": bsz,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": refiner_cu,
            "max_seqlen_q": refiner_max_seqlen,
        },
        "inverse_indices": zero_inv,
        "rope_table": rope_all,
    }
    if scratch := config.scope.get():
        from hashlib import blake2b

        import numpy as np

        cu_digest = blake2b(np.asarray(refiner_bounds, dtype=np.int32).tobytes(), digest_size=16).digest()
        scratch["refiner_cu"] = (id(refiner_cu), refiner_cu._version, cu_digest, refiner_cu)
        scratch["refiner_cpu_bounds"] = (refiner_cu, refiner_cu._version, tuple(refiner_bounds))
    return base_kwargs, x_base, img_pos_all, tuple(batch_slices), zero_inv, token_tags_all, combined_indices_static


def _encode_texts_batched(m, pipe, prompts):
    """Batch-encode B>=2 pure-text prompts through causal Qwen3-VL (1x weight read, 1x H2D, 0 TP2 bcast)."""
    import torch

    bsz = len(prompts)

    def fallback():
        return [pipe._encode_text(p, []) for p in prompts]

    enc = getattr(pipe, "text_encoder", None)
    if bsz < 2:
        return fallback()

    # P0-A / P0-D FIX: Resolve TP2 Qwen CPU consensus group BEFORE checking enc is None or running presentation,
    # so single-rank missing text_encoder, presentation OOM, or eligibility divergence aborts symmetrically (0 timeout!).
    _vl_gloo = False
    _vl_cpu_grp = None
    _vote_fn = None
    if (
        int(getattr(pipe, "text_encoder_tp_size", 0)) >= 2
        and hasattr(m, "_dit_rank_world")
        and int(pipe.text_encoder_tp_size) == int(m._dit_rank_world()[2])
    ):
        from .dit_sync_and_refiner import _cpu_group, _vote as _vote_fn

        _vl_gloo, _vl_cpu_grp = _cpu_group()

    if enc is None and not (_vl_gloo and _vl_cpu_grp is not None):
        return fallback()

    pres_ok = 1
    pres_exc: BaseException | None = None
    can_batch_local = False
    pres = None
    max_len = 0
    try:
        if enc is None:
            if pipe._dit_rank < pipe.text_encoder_tp_size:
                raise RuntimeError("TP2 Qwen text_encoder is None")
            static_ok = False
        else:
            static_ok = not (
                getattr(pipe, "_model_cpu_offload_modules", None)
                or not hasattr(enc, "text_model")
                or not hasattr(enc, "device_target")
                or not hasattr(enc, "image_token_id")
                or not hasattr(enc, "video_token_id")
                or getattr(enc, "_forward_hooks", None)
                or getattr(enc, "_forward_pre_hooks", None)
                or getattr(enc.text_model, "_forward_hooks", None)
                or getattr(enc.text_model, "_forward_pre_hooks", None)
                or not hasattr(m, "minimax_h3_image_presentation")
                or not hasattr(m, "_broadcast_tensor")
            )
        if static_ok and (pipe._dit_rank >= pipe.text_encoder_tp_size or getattr(enc, "is_loaded", True)):
            pres = [m.minimax_h3_image_presentation(pipe.tokenizer, prompt=p, image_token_counts=[]) for p in prompts]
            bad_tok = any(
                ids.ndim != 1
                or int(ids.shape[0]) == 0
                or tlen <= 0
                or bool(((ids == enc.image_token_id) | (ids == enc.video_token_id)).any())
                for ids, _, tlen in pres
            )
            if not bad_tok:
                max_len = max(int(ids.shape[0]) for ids, _, _ in pres)
                if max_len <= 4096:
                    can_batch_local = True
    except BaseException as exc:  # noqa: BLE001
        pres_ok = 0
        pres_exc = exc
        can_batch_local = False

    if _vl_gloo and _vl_cpu_grp is not None:
        v_pres = _vote_fn([int(can_batch_local), int(pres_ok)], _vl_cpu_grp)
        if not v_pres[1]:
            if pres_exc is not None:
                raise pres_exc
            raise RuntimeError("TP2 Qwen peer failed during prompt presentation/eligibility prep")
        if not v_pres[0]:
            return fallback()
    else:
        if pres_exc is not None:
            raise pres_exc
        if not can_batch_local:
            return fallback()

    hiddens_local = [None] * bsz
    if pipe._dit_rank < pipe.text_encoder_tp_size:
        dev_t = enc.device_target
        use_manual = pipe._uses_manual_component_offload(enc)
        ctx = pipe._component_on_device(enc) if use_manual else nullcontext()
        has_cudnn_sdp = (
            hasattr(torch.backends, "cuda")
            and hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
            and hasattr(enc, "cudnn_sdp")
        )
        prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled() if has_cudnn_sdp else None
        if has_cudnn_sdp:
            torch.backends.cuda.enable_cudnn_sdp(enc.cudnn_sdp)
        try:
            with ctx, torch.inference_mode():
                # P0-B / P0-C FIX: Guard TP2 Qwen varlen/init, Varlen & padded input prep, default vocab-parallel
                # embedding (pre-all_reduce consensus!), CPU full-mmap vs CPU shard embedding, and post-model slicing.
                from . import qwen_turbo as _qt

                q_init_ok = 1
                q_init_exc: BaseException | None = None
                use_varlen = False
                emb_mod = None
                emb_w = None
                try:
                    if not use_manual:
                        enc.load_to_device()
                    try:
                        import torch_npu as _tnpu
                    except ImportError:
                        _tnpu = None
                    seq_lens = [int(ids_i.shape[0]) for ids_i, _, _ in pres]
                    total_tok = sum(seq_lens)
                    _vl_layers = tuple(getattr(enc.text_model, "layers", ()))
                    use_varlen = (
                        os.environ.get("H3_QWEN_VARLEN", "1") != "0"
                        and os.environ.get("H3_QWEN_TURBO", "1") != "0"
                        and getattr(_qt, "_VARLEN_INSTALLED", False)
                        and getattr(_qt, "_VARLEN_CTX", None) is not None
                        and _tnpu is not None
                        and callable(getattr(_tnpu, "npu_fusion_attention", None))
                        and getattr(dev_t, "type", str(dev_t)).startswith("npu")
                        and max_len <= 2048
                        and total_tok <= 8192
                        and len(_vl_layers) > 0
                        and all(
                            (sa := getattr(lyr, "self_attn", None)) is not None
                            and not getattr(sa, "_forward_hooks", None)
                            and not getattr(sa, "_forward_pre_hooks", None)
                            and ("forward" not in getattr(sa, "__dict__", {}))
                            and getattr(getattr(type(sa), "forward", None), "_h3_qwen_varlen_wrapped", False)
                            for lyr in _vl_layers
                        )
                    )
                    emb_mod = enc.text_model.embed_tokens
                    emb_w = getattr(emb_mod, "weight", None)
                except BaseException as exc:  # noqa: BLE001
                    q_init_ok = 0
                    q_init_exc = exc
                    use_varlen = False

                if _vl_gloo and _vl_cpu_grp is not None:
                    v_q_init = _vote_fn([int(use_varlen), int(q_init_ok)], _vl_cpu_grp)
                    if not v_q_init[1]:
                        if q_init_exc is not None:
                            raise q_init_exc
                        raise RuntimeError("TP2 Qwen peer failed during varlen/init prep")
                    use_varlen = bool(v_q_init[0])
                elif q_init_exc is not None:
                    raise q_init_exc

                cpu_embed_direct = bool(
                    getattr(emb_mod, "_h3_cpu_embed_direct", False)
                    and emb_w is not None
                    and emb_w.device.type == "cpu"
                )
                # P0-C (REG-04) + P0-D FIX: Route ALL TP2 CPU direct embeddings (both full-mmap and CPU shard,
                # across arbitrary full<->shard reloads) through ONE self-contained consensus+hook guard, and
                # keep emb_is_local strictly for plain torch.nn.Embedding (never lagged by stale _h3_full_mmap_agreed)!
                cpu_embed_tp_direct = bool(
                    cpu_embed_direct
                    and int(getattr(emb_mod, "_tp_size", 1)) == int(getattr(pipe, "text_encoder_tp_size", 0))
                )
                emb_is_local = bool(type(emb_mod) is torch.nn.Embedding)
                # P0-E + P1-B (REG-03) FIX: Guard default TP2 MiniMaxH3Qwen3VLVocabParallelEmbedding INSIDE
                # nn.Module.__call__() (preserving ALL instance & global forward/pre-forward hooks!) while placing
                # symmetric consensus BEFORE emb_mod.group.all_reduce() and AFTER hook execution.
                emb_is_vocab_parallel_tp = bool(
                    (not cpu_embed_direct)
                    and (not emb_is_local)
                    and type(emb_mod).__name__ == "MiniMaxH3Qwen3VLVocabParallelEmbedding"
                    and int(getattr(emb_mod, "_tp_size", 1)) > 1
                    and hasattr(emb_mod, "group")
                    and hasattr(emb_mod, "_tp_rank")
                    and hasattr(emb_mod, "num_embeddings_per_partition")
                    and emb_w is not None
                    and ("forward" not in getattr(emb_mod, "__dict__", {}))
                )

                def _run_embed_guarded(
                    ids_cpu_in,
                    ids_dev_in,
                    sync_local_after: bool,
                    run_vp_guarded: bool,
                    run_cpu_direct_guarded: bool,
                    tag: str,
                ):
                    if run_cpu_direct_guarded:
                        cpu_state = {"voted_ids": False, "aborted_inner": False}
                        post_ok = 1
                        post_exc: BaseException | None = None
                        cpu_res = None
                        emb_mod._h3_cpu_embed_call_state = cpu_state
                        try:
                            cpu_res = emb_mod(ids_cpu_in, out_device=dev_t)
                        except BaseException as exc:  # noqa: BLE001
                            if _vl_gloo and _vl_cpu_grp is not None and not cpu_state["voted_ids"]:
                                # Pre-hook raised before _cpu_embed_forward() reached v_ag = _vote([local_full, ids_ok]):
                                # send [0, 0] to match peer's 2-int vote so peer aborts cleanly with 0 AR & 0 timeout!
                                cpu_state["voted_ids"] = True
                                cpu_state["aborted_inner"] = True
                                _vote_fn([0, 0], _vl_cpu_grp)
                                raise
                            if cpu_state["aborted_inner"]:
                                raise
                            post_ok = 0
                            post_exc = exc
                            cpu_res = None
                        finally:
                            if getattr(emb_mod, "_h3_cpu_embed_call_state", None) is cpu_state:
                                emb_mod._h3_cpu_embed_call_state = None
                        if _vl_gloo and _vl_cpu_grp is not None and not cpu_state["aborted_inner"]:
                            if not bool(_vote_fn([int(post_ok)], _vl_cpu_grp)[0]):
                                del cpu_res
                                if post_exc is not None:
                                    raise post_exc
                                raise RuntimeError(f"TP2 Qwen peer failed during {tag} CPU embedding post-hook")
                        elif post_exc is not None:
                            raise post_exc
                        return cpu_res
                    if run_vp_guarded:
                        voted_pre_ar = [False]
                        aborted_pre_ar = [False]

                        def _guarded_vp_forward(input_):
                            vp_ok = 1
                            vp_exc: BaseException | None = None
                            vp_out = None
                            try:
                                start_idx = emb_mod._tp_rank * emb_mod.num_embeddings_per_partition
                                end_idx = start_idx + emb_mod.num_embeddings_per_partition
                                input_mask = (input_ < start_idx) | (input_ >= end_idx)
                                masked_input = torch.where(
                                    input_mask, torch.zeros_like(input_), input_ - start_idx
                                )
                                vp_out = torch.nn.functional.embedding(masked_input, emb_mod.weight)
                                vp_out = vp_out.masked_fill(input_mask.unsqueeze(-1), 0.0)
                            except BaseException as exc:  # noqa: BLE001
                                vp_ok = 0
                                vp_exc = exc
                                vp_out = None
                            if _vl_gloo and _vl_cpu_grp is not None:
                                voted_pre_ar[0] = True
                                if not bool(_vote_fn([int(vp_ok)], _vl_cpu_grp)[0]):
                                    aborted_pre_ar[0] = True
                                    del vp_out
                                    if vp_exc is not None:
                                        raise vp_exc
                                    raise RuntimeError(
                                        f"TP2 Qwen peer failed during {tag} vocab-parallel embedding prep"
                                    )
                            elif vp_exc is not None:
                                aborted_pre_ar[0] = True
                                raise vp_exc
                            emb_mod.group.all_reduce(vp_out)
                            return vp_out

                        had_inst_fwd = "forward" in emb_mod.__dict__
                        prev_inst_fwd = emb_mod.__dict__.get("forward")
                        post_ok = 1
                        post_exc: BaseException | None = None
                        vp_res = None
                        emb_mod.__dict__["forward"] = _guarded_vp_forward
                        try:
                            vp_res = emb_mod(ids_dev_in)
                        except BaseException as exc:  # noqa: BLE001
                            if _vl_gloo and _vl_cpu_grp is not None and not voted_pre_ar[0]:
                                # Pre-hook raised before forward(): still participate in pre-AR vote so peer aborts with 0 AR!
                                voted_pre_ar[0] = True
                                aborted_pre_ar[0] = True
                                _vote_fn([0], _vl_cpu_grp)
                                raise
                            if aborted_pre_ar[0]:
                                raise
                            post_ok = 0
                            post_exc = exc
                            vp_res = None
                        finally:
                            if had_inst_fwd:
                                emb_mod.__dict__["forward"] = prev_inst_fwd
                            else:
                                emb_mod.__dict__.pop("forward", None)
                        if _vl_gloo and _vl_cpu_grp is not None and not aborted_pre_ar[0]:
                            if not bool(_vote_fn([int(post_ok)], _vl_cpu_grp)[0]):
                                del vp_res
                                if post_exc is not None:
                                    raise post_exc
                                raise RuntimeError(f"TP2 Qwen peer failed during {tag} vocab-parallel post-hook")
                        elif post_exc is not None:
                            raise post_exc
                        return vp_res
                    if sync_local_after:
                        emb_ok = 1
                        emb_exc: BaseException | None = None
                        emb_out = None
                        try:
                            if cpu_embed_direct:
                                emb_out = emb_mod(ids_cpu_in, out_device=dev_t)
                            else:
                                emb_out = emb_mod(ids_dev_in)
                        except BaseException as exc:  # noqa: BLE001
                            emb_ok = 0
                            emb_exc = exc
                            emb_out = None
                        if not bool(_vote_fn([int(emb_ok)], _vl_cpu_grp)[0]):
                            del emb_out
                            if emb_exc is not None:
                                raise emb_exc
                            raise RuntimeError(f"TP2 Qwen peer failed during {tag} embedding prep")
                        return emb_out
                    if cpu_embed_direct:
                        return emb_mod(ids_cpu_in, out_device=dev_t)
                    return emb_mod(ids_dev_in)

                if use_varlen:
                    q_prep_ok = 1
                    q_prep_exc: BaseException | None = None
                    ids_cpu = ids_b = positions = cu_seqlens = starts = None
                    eff_max = 0
                    try:
                        _trim_tlen = os.environ.get("H3_QWEN_EXACT_TLEN", "1") != "0"
                        eff_ids = [
                            ids_i[:tlen] if (_trim_tlen and 0 < int(tlen) <= int(ids_i.shape[0])) else ids_i
                            for ids_i, _, tlen in pres
                        ]
                        eff_lens = [int(x.shape[0]) for x in eff_ids]
                        eff_total = sum(eff_lens)
                        eff_max = max(eff_lens)
                        ids_cpu = torch.cat(eff_ids, dim=0).unsqueeze(0)
                        pos_1d = torch.cat([torch.arange(sl, dtype=torch.long) for sl in eff_lens], dim=0)
                        positions = pos_1d.to(dev_t, non_blocking=True).view(1, 1, eff_total).expand(3, 1, eff_total)
                        cu_seqlens = []
                        starts = []
                        acc = 0
                        for sl in eff_lens:
                            starts.append(acc)
                            acc += sl
                            cu_seqlens.append(acc)
                        if not cpu_embed_direct:
                            ids_b = ids_cpu.to(dev_t, non_blocking=True)
                    except BaseException as exc:  # noqa: BLE001
                        q_prep_ok = 0
                        q_prep_exc = exc
                    sync_after_emb = False
                    run_vp_emb = False
                    run_cpu_direct = False
                    if _vl_gloo and _vl_cpu_grp is not None:
                        v_qp = _vote_fn(
                            [int(q_prep_ok), int(emb_is_local), int(emb_is_vocab_parallel_tp), int(cpu_embed_tp_direct)],
                            _vl_cpu_grp,
                        )
                        if not v_qp[0]:
                            if q_prep_exc is not None:
                                raise q_prep_exc
                            raise RuntimeError("TP2 Qwen peer failed during Varlen input prep")
                        sync_after_emb = bool(v_qp[1])
                        run_vp_emb = bool(v_qp[2])
                        run_cpu_direct = bool(v_qp[3])
                    elif q_prep_exc is not None:
                        raise q_prep_exc

                    inputs_embeds = _run_embed_guarded(
                        ids_cpu, ids_b, sync_after_emb, run_vp_emb, run_cpu_direct, "Varlen"
                    )

                    vl_tok = _qt._VARLEN_CTX.set((cu_seqlens, eff_max))
                    try:
                        hidden_b_raw = enc.text_model(
                            inputs_embeds,
                            positions,
                            visual_pos_masks=None,
                            deepstack_visual_embeds=None,
                        )
                    finally:
                        _qt._VARLEN_CTX.reset(vl_tok)
                    q_post_ok = 1
                    q_post_exc: BaseException | None = None
                    try:
                        hidden_b = hidden_b_raw.to(torch.bfloat16)
                        for idx_i, (_, _, tlen) in enumerate(pres):
                            off_i = starts[idx_i]
                            h_i = hidden_b[0, off_i : off_i + tlen].contiguous()
                            if h_i.device != pipe.device or h_i.dtype != torch.bfloat16:
                                h_i = h_i.to(device=pipe.device, dtype=torch.bfloat16)
                            hiddens_local[idx_i] = h_i
                    except BaseException as exc:  # noqa: BLE001
                        q_post_ok = 0
                        q_post_exc = exc
                    if _vl_gloo and _vl_cpu_grp is not None:
                        if not bool(_vote_fn([int(q_post_ok)], _vl_cpu_grp)[0]):
                            if q_post_exc is not None:
                                raise q_post_exc
                            raise RuntimeError("TP2 Qwen peer failed during Varlen post-encode slice")
                    elif q_post_exc is not None:
                        raise q_post_exc
                else:
                    # Pack ids_cpu once; if embed_tokens is CPU-bound, pass CPU IDs directly (0 H2D->D2H round-trip).
                    q_prep_ok = 1
                    q_prep_exc: BaseException | None = None
                    ids_cpu = ids_b = positions = None
                    try:
                        ids_cpu = torch.zeros((bsz, max_len), dtype=torch.long)
                        for idx_i, (ids_i, _, _) in enumerate(pres):
                            ids_cpu[idx_i, : int(ids_i.shape[0])].copy_(ids_i)
                        positions = (
                            torch.arange(max_len, dtype=torch.long, device=dev_t)
                            .view(1, 1, max_len)
                            .expand(3, bsz, max_len)
                        )
                        if not cpu_embed_direct:
                            ids_b = ids_cpu.to(dev_t, non_blocking=True)
                    except BaseException as exc:  # noqa: BLE001
                        q_prep_ok = 0
                        q_prep_exc = exc
                    sync_after_emb = False
                    run_vp_emb = False
                    run_cpu_direct = False
                    if _vl_gloo and _vl_cpu_grp is not None:
                        v_qp = _vote_fn(
                            [int(q_prep_ok), int(emb_is_local), int(emb_is_vocab_parallel_tp), int(cpu_embed_tp_direct)],
                            _vl_cpu_grp,
                        )
                        if not v_qp[0]:
                            if q_prep_exc is not None:
                                raise q_prep_exc
                            raise RuntimeError("TP2 Qwen peer failed during padded input prep")
                        sync_after_emb = bool(v_qp[1])
                        run_vp_emb = bool(v_qp[2])
                        run_cpu_direct = bool(v_qp[3])
                    elif q_prep_exc is not None:
                        raise q_prep_exc

                    inputs_embeds = _run_embed_guarded(
                        ids_cpu, ids_b, sync_after_emb, run_vp_emb, run_cpu_direct, "padded"
                    )

                    hidden_b_raw = enc.text_model(
                        inputs_embeds,
                        positions,
                        visual_pos_masks=None,
                        deepstack_visual_embeds=None,
                    )
                    q_post_ok = 1
                    q_post_exc: BaseException | None = None
                    try:
                        hidden_b = hidden_b_raw.to(torch.bfloat16)
                        for idx_i, (_, _, tlen) in enumerate(pres):
                            h_i = hidden_b[idx_i, :tlen].contiguous()
                            if h_i.device != pipe.device or h_i.dtype != torch.bfloat16:
                                h_i = h_i.to(device=pipe.device, dtype=torch.bfloat16)
                            hiddens_local[idx_i] = h_i
                    except BaseException as exc:  # noqa: BLE001
                        q_post_ok = 0
                        q_post_exc = exc
                    if _vl_gloo and _vl_cpu_grp is not None:
                        if not bool(_vote_fn([int(q_post_ok)], _vl_cpu_grp)[0]):
                            if q_post_exc is not None:
                                raise q_post_exc
                            raise RuntimeError("TP2 Qwen peer failed during padded post-encode slice")
                    elif q_post_exc is not None:
                        raise q_post_exc
        finally:
            if has_cudnn_sdp:
                torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)

    # Under TP2 text encoder (text_encoder_tp_size == dit_world), every DiT rank already holds
    # identical hidden_b after TP2 all_reduce; skip 4x _broadcast_tensor (8 hard NPU->CPU syncs).
    skip_bcast = False
    if (
        os.environ.get("H3_SKIP_TP2_TEXT_BCAST", "1") != "0"
        and hasattr(m, "_dit_rank_world")
        and all(h is not None for h in hiddens_local)
    ):
        _, _, dit_world = m._dit_rank_world()
        skip_bcast = int(pipe.text_encoder_tp_size) == int(dit_world)

    results = []
    if skip_bcast:
        for idx_i, (_, tags_i, _) in enumerate(pres):
            h_loc = hiddens_local[idx_i]
            if h_loc.device != pipe.device or h_loc.dtype != torch.bfloat16:
                h_loc = h_loc.to(device=pipe.device, dtype=torch.bfloat16)
            results.append((h_loc, tags_i))
        return results

    for idx_i, (_, tags_i, _) in enumerate(pres):
        h_out = m._broadcast_tensor(hiddens_local[idx_i], dtype=torch.bfloat16, device=pipe.device)
        results.append((h_out, tags_i))
    return results


def _can_dp_vae(pipe, canvas_w, canvas_h):
    """Return True iff B>=2 can decode independent images in parallel across the 2 TP/VAE dies."""
    import torch.distributed as dist

    cfg = config.current()
    vae_group = getattr(pipe, "_vae_group", None)
    if (
        not cfg.vae_rank0_only
        or cfg.vae_op_opt < 2
        or not cfg.aiv_kernels
        or getattr(pipe, "_vae_cuda_graph", False)
        or pipe.device.type != "npu"
        or vae_group is None
        or not dist.is_initialized()
        or dist.get_world_size(vae_group) != 2
        or (canvas_h * canvas_w) % 32 != 0
        or pipe.vae.pixel_std.numel() != 3
        or pipe.vae.pixel_mean.numel() != 3
    ):
        return False
    rank = dist.get_rank(vae_group)
    pc = getattr(getattr(pipe, "transformer", None), "parallel_config", None)
    if pc is None:
        return False
    return (
        pc.tensor_parallel_size == 2
        and pc.data_parallel_size == 1
        and pc.sequence_parallel_size == 1
        and getattr(pipe, "_dit_rank", -1) == rank
        and dist.get_global_rank(vae_group, 0) == 0
        and get_aiv() is not None
    )


def _check_dp_zero_ag_local(pipe, bsz, seq_len_shared, used_lens, canvas_w, canvas_h, parsed, v_rows, text_lens, packed_list):
    """Check whether this B=4 wave can keep [0,1]/[2,3] strictly rank-local across all 6 steps + VAE."""
    if (
        bsz != 4
        or os.environ.get("H3_DP_ZERO_AG", "1") == "0"
        or os.environ.get("H3_LOCAL_PATCH_PROJ", "1") == "0"
        or os.environ.get("H3_FAST_FINAL_LAYER", "1") == "0"
        or os.environ.get("H3_DIT_DP", "1") == "0"
        or os.environ.get("H3_VAE_D2H_OVERLAP", "1") == "0"
        or (canvas_w, canvas_h) != (parsed["width"], parsed["height"])
        or not _can_dp_vae(pipe, canvas_w, canvas_h)
    ):
        return False
    cfg = config.current()
    if (
        cfg.dit_superpipe < 1
        or cfg.dit_superpipe >= 3
        or not cfg.sp_mod
        or not cfg.dit_bf16_nz
        or cfg.dit_w8a8_skip_layers
        or cfg.fa_mode != "fa4_bf16"
        or not cfg.aiv_kernels
        or not cfg.refiner_cache
        or seq_len_shared < 512
        or seq_len_shared % 32 != 0
        or any(not (256 <= u <= seq_len_shared) for u in used_lens)
    ):
        return False

    import torch
    from torch.nn.modules import module as hooks

    from . import dit_sp_mod
    from ._sage_loader import get_sage
    from .dit_sync_and_refiner import _vpp_local_signature

    model = getattr(pipe, "transformer", None)
    if model is None or torch.is_grad_enabled():
        return False
    aiv = get_aiv()
    sage = get_sage() if aiv is not None else None
    if aiv is None or sage is None or not dit_sp_mod._dp_capable(aiv):
        return False
    blocks_mod = getattr(model, "blocks", None)
    pc = getattr(model, "parallel_config", None)
    if (
        blocks_mod is None
        or type(blocks_mod).__name__ != "GraphBlockList"
        or pc is None
        or getattr(pc, "use_hsdp", False)
        or not (config.BOOT.dit_bf16_nz or config.BOOT.sp_mod or bool(config.CTRL))
    ):
        return False
    blocks = tuple(torch.nn.ModuleList.__iter__(blocks_mod))
    if not dit_sp_mod._dp_blocks_compatible(blocks, pipe.device):
        return False
    fl = getattr(model, "final_layer", None)
    spg = getattr(model, "sp_gather", None)
    if (
        getattr(model, "controlnet", None) is not None
        or getattr(model, "vdn_config", None) is not None
        or getattr(model, "audio_patch_proj", None) is not None
        or getattr(getattr(model, "arch", None), "audio_enabled", True)
        or fl is None
        or getattr(fl, "fused_pdd_heads", None) is None
        or getattr(fl, "pdd_steps", None) is not None
        or getattr(fl, "audio_out", None) is not None
        or spg is None
        or type(spg).__name__ != "MiniMaxH3SPGather"
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or _vpp_local_signature(getattr(model, "video_patch_proj", None)) is None
        or any(
            child._forward_hooks or child._forward_pre_hooks or dit_sp_mod.has_adapter(child)
            for child in model.modules()
        )
    ):
        return False
    for packed, tl in zip(packed_list, text_lens, strict=True):
        ip = packed["img_pos"].view(-1)
        if int(ip.numel()) != v_rows or int(ip[0]) != int(tl) or int(ip[-1]) != int(tl) + v_rows - 1:
            return False
    return True


def _decode_pair_dp(
    m,
    pipe,
    vr0,
    vr1,
    latent_h,
    latent_w,
    canvas_w,
    canvas_h,
    out_w,
    out_h,
    unpatchify_fn,
    *,
    clone_cpu,
    check_cancel=None,
    pre_exc: BaseException | None = None,
    cpu_group=None,
    post_err_out: list[BaseException] | None = None,
):
    """Decode Img 0 on rank 0 and Img 1 on rank 1 simultaneously, transferring 48 MB uint8 over HCCS."""
    import torch
    import torch.distributed as dist

    from .dit_sync_and_refiner import _cpu_group, _vote
    from .vae_turbo import _pinned_host_nhwc

    vae_group = pipe._vae_group
    rank = dist.get_rank(vae_group)
    scratch = config.scope.get()
    vote_group = cpu_group
    if vote_group is None:
        try:
            ok_g, cg = _cpu_group()
            if ok_g and cg is not None:
                vote_group = cg
        except Exception:
            pass
    if vote_group is None:
        try:
            if dist.get_backend(vae_group) == "gloo":
                vote_group = vae_group
        except Exception:
            pass

    # P0-R2 FIX: Pre-P2P try/except + consensus vote in _decode_pair_dp so single-sided cancel/OOM/error
    # in unpatchify, local VAE decode, torch.empty(), or view prep terminates BOTH ranks symmetrically.
    px0 = None
    px1 = None
    nhwc1 = None
    send_view = None
    recv_npu = None
    recv_view = None
    dummy0 = None
    dummy1 = None
    prep_ok = 1
    prep_exc: BaseException | None = None
    try:
        if pre_exc is not None:
            raise pre_exc
        if check_cancel is not None:
            check_cancel()
        my_vr = vr0 if rank == 0 else vr1
        latent = unpatchify_fn(
            my_vr.float(), latent_shape=(1, latent_h // 2, latent_w // 2, m._LATENT_CHANNELS), patch_size=m._PATCH
        )
        if rank == 1:
            prev_flag = scratch.get("vae_return_npu_u8") if scratch is not None else None
            if scratch is not None:
                scratch["vae_return_npu_u8"] = True
            try:
                px1 = pipe.vae.decode_latent(latent, group=None, use_cuda_graph=False)
            finally:
                if scratch is not None:
                    if prev_flag is None:
                        scratch.pop("vae_return_npu_u8", None)
                    else:
                        scratch["vae_return_npu_u8"] = prev_flag
            if px1.dtype != torch.uint8:
                px1 = m.minimax_h3_quantize_image(px1)
            nhwc1 = px1.permute(0, 2, 3, 1).contiguous()
            if nhwc1.device != pipe.device:
                nhwc1 = nhwc1.to(device=pipe.device)
            send_view = nhwc1.view(torch.int8)
            # P0-5 FIX: Pre-allocate Rank-1 return dummies BEFORE P2P consensus (zero post-send alloc).
            dummy0 = torch.zeros((1, 1, 1, 3), dtype=torch.uint8)
            dummy1 = dummy0.clone()
        else:
            px0 = pipe.vae.decode_latent(latent, group=None, use_cuda_graph=False)
            px0 = m.minimax_h3_quantize_image(px0)
            recv_npu = torch.empty((1, canvas_h, canvas_w, 3), dtype=torch.uint8, device=pipe.device)
            recv_view = recv_npu.view(torch.int8)
    except BaseException as exc:  # noqa: BLE001
        prep_ok = 0
        prep_exc = exc
        px0 = px1 = nhwc1 = send_view = recv_npu = recv_view = dummy0 = dummy1 = None

    if vote_group is not None:
        if not bool(_vote([int(prep_ok)], vote_group)[0]):
            del px0, px1, nhwc1, send_view, recv_npu, recv_view, dummy0, dummy1
            if prep_exc is not None:
                raise prep_exc
            raise RuntimeError("DP VAE peer failed before pair P2P transfer")
    elif prep_exc is not None:
        del px0, px1, nhwc1, send_view, recv_npu, recv_view, dummy0, dummy1
        raise prep_exc

    if rank == 1:
        dist.send(send_view, dst=dist.get_global_rank(vae_group, 0), group=vae_group)
        del px1, nhwc1, send_view
        if vote_group is not None and post_err_out is None:
            if not bool(_vote([1], vote_group)[0]):
                raise RuntimeError("DP VAE Rank 0 failed during post-recv pair assembly")
        return dummy0, dummy1

    dist.recv(recv_view, src=dist.get_global_rank(vae_group, 1), group=vae_group)
    del recv_view
    out_pair = None
    post_ok = 1
    post_exc: BaseException | None = None
    try:
        host1 = _pinned_host_nhwc(pipe.vae, (1, canvas_h, canvas_w, 3))
        if host1 is not None:
            host1.copy_(recv_npu)
        else:
            host1 = recv_npu.cpu()
        del recv_npu
        px1 = host1.permute(0, 3, 1, 2)

        out_pair = []
        for px in (px0, px1):
            if (canvas_w, canvas_h) != (out_w, out_h):
                px = m.minimax_h3_resize_image_output(px, out_w, out_h)
            hwc = px.permute(0, 2, 3, 1).contiguous().cpu()
            if clone_cpu:
                hwc = hwc.clone()
            out_pair.append(hwc)
    except BaseException as exc:  # noqa: BLE001
        post_ok = 0
        post_exc = exc
        out_pair = None
    if post_err_out is not None:
        if not post_ok:
            post_err_out.append(post_exc if post_exc is not None else RuntimeError("DP VAE post-recv failed"))
            return None, None
        return out_pair[0], out_pair[1]
    if vote_group is not None:
        if not bool(_vote([int(post_ok)], vote_group)[0]):
            if post_exc is not None:
                raise post_exc
            raise RuntimeError("DP VAE peer failed during post-recv pair assembly")
    elif not post_ok:
        raise post_exc if post_exc is not None else RuntimeError("DP VAE post-recv failed")
    return out_pair[0], out_pair[1]


@contextmanager
def _return_u8_on_npu(scratch):
    existed = "vae_return_npu_u8" in scratch
    prev = scratch.get("vae_return_npu_u8")
    scratch["vae_return_npu_u8"] = True
    try:
        yield
    finally:
        if existed:
            scratch["vae_return_npu_u8"] = prev
        else:
            scratch.pop("vae_return_npu_u8", None)


class _OneFrameD2H:
    """Bounded 2-in-flight async D2H streamer into a pooled pinned host uint8 buffer."""

    _MAX_IN_FLIGHT = 2

    def __init__(self, torch, device, bsz: int, height: int, width: int):
        self.torch = torch
        self.device = device
        self.pending: list[tuple[Any, Any]] = []
        self.output = _acquire_pinned_d2h(torch, bsz, height, width)
        try:
            self.copy_s = (
                _get_d2h_stream(torch, device)
                if (self.output.is_pinned() and getattr(device, "type", None) == "npu")
                else None
            )
        except (RuntimeError, AttributeError):
            self.copy_s = None

    def ensure_free(self, tensor) -> None:
        """Synchronize up through tensor if it is still referenced by an in-flight async D2H copy."""
        for idx, (src, _) in enumerate(self.pending):
            if src is tensor:
                for _ in range(idx + 1):
                    old_src, old_ev = self.pending.pop(0)
                    old_ev.synchronize()
                    del old_src
                return

    def drain(self):
        while self.pending:
            src, event = self.pending[0]
            event.synchronize()
            self.pending.pop(0)
            del src

    def submit(self, pos: int, src):
        while len(self.pending) >= self._MAX_IN_FLIGHT:
            old_src, old_ev = self.pending.pop(0)
            old_ev.synchronize()
            del old_src
        dst = self.output[pos : pos + 1]
        if self.copy_s is None or src.device.type != "npu":
            dst.copy_(src)
            return
        tor = self.torch
        done = tor.npu.Event(enable_timing=False)
        self.copy_s.wait_stream(tor.npu.current_stream(self.device))
        with tor.npu.stream(self.copy_s):
            try:
                dst.copy_(src, non_blocking=True)
                done.record(self.copy_s)
            except BaseException:
                self.copy_s.synchronize()
                raise
        self.pending.append((src, done))


class _ShmGuard:
    """Ensure a pre-staged SHM segment is unlinked if never consumed by _tensor_to_shm."""

    def __init__(self, handle: dict[str, Any], ipc_mod: Any) -> None:
        self._handle: dict[str, Any] | None = handle
        self._ipc_mod = ipc_mod
        self._lock = threading.Lock()

    def consume(self) -> dict[str, Any] | None:
        with self._lock:
            h = self._handle
            self._handle = None
            return h

    def __del__(self) -> None:
        try:
            h = self.consume()
            ipc_mod = getattr(self, "_ipc_mod", None)
            if h is not None and ipc_mod is not None:
                ipc_mod._unlink_shm_handle(h)
        except Exception:  # noqa: BLE001
            pass


class _ShmOwner:
    """Thread-safe live ownership tracker for SHM mmap, parent producer state, and stripe threads."""

    def __init__(self, shm_obj: Any = None, arr_ref: Any = None, pinned_refs: list[Any] | None = None) -> None:
        self._lock = threading.Lock()
        self.threads: list[threading.Thread] = []
        self.parent_done: bool = True
        self.shm_obj: Any = shm_obj
        self.arr_ref: Any = arr_ref
        self.pinned_refs: list[Any] = list(pinned_refs) if pinned_refs else []
        self.deferred: bool = False
        self.closed: bool = False

    def add_thread(self, t: threading.Thread | None) -> None:
        if t is None:
            return
        with self._lock:
            if t not in self.threads:
                self.threads.append(t)

    def add_threads(self, ts: list[threading.Thread]) -> None:
        with self._lock:
            for t in ts:
                if t is not None and t not in self.threads:
                    self.threads.append(t)

    def add_pinned(self, ref: Any) -> None:
        if ref is None:
            return
        with self._lock:
            if not any(r is ref for r in self.pinned_refs):
                self.pinned_refs.append(ref)

    def mark_parent_active(self) -> None:
        with self._lock:
            self.parent_done = False

    def mark_parent_done(self) -> None:
        with self._lock:
            self.parent_done = True

    def snapshot_threads(self) -> list[threading.Thread]:
        with self._lock:
            return list(self.threads)

    def is_idle(self) -> bool:
        with self._lock:
            if not self.parent_done:
                return False
            self.threads = [t for t in self.threads if t.is_alive()]
            return not self.threads

    def has_live_or_active(self) -> bool:
        return not self.is_idle()

    def release_refs(self) -> None:
        with self._lock:
            self.arr_ref = None
            self.pinned_refs.clear()
            self.threads = [t for t in self.threads if t.is_alive()]


_DEFERRED_SHM_LOCK = threading.Lock()
_DEFERRED_SHM_CLEANUPS: list[_ShmOwner] = []


def _try_close_shm_owner(owner: _ShmOwner) -> bool:
    """Release array/pinned views and close owner.shm_obj; store ONLY plain str repr (zero traceback retention!)."""
    owner.release_refs()
    if owner.closed or owner.shm_obj is None:
        owner.closed = True
        owner.shm_obj = None
        owner._last_close_exc_repr = None
        return True
    try:
        owner.shm_obj.close()
    except Exception as exc:  # noqa: BLE001
        # P1-A FIX (REG-01): Never store live Exception/traceback on long-lived _ShmOwner!
        try:
            owner._last_close_exc_repr = repr(exc)
        except Exception:  # noqa: BLE001
            owner._last_close_exc_repr = type(exc).__name__
        return False
    owner.closed = True
    owner.shm_obj = None
    owner._last_close_exc_repr = None
    return True


def _enqueue_deferred_shm_owner(owner: _ShmOwner) -> bool:
    """Register owner in _DEFERRED_SHM_CLEANUPS (deduped by shm identity) BEFORE any best-effort log."""
    enqueued = False
    with _DEFERRED_SHM_LOCK:
        if owner.shm_obj is not None and any(e.shm_obj is owner.shm_obj for e in _DEFERRED_SHM_CLEANUPS):
            return False
        if not owner.deferred:
            owner.deferred = True
            _DEFERRED_SHM_CLEANUPS.append(owner)
            enqueued = True
    exc_repr = getattr(owner, "_last_close_exc_repr", None)
    if enqueued and not getattr(owner, "_close_warned", False) and exc_repr is not None:
        owner._close_warned = True
        owner._last_close_exc_repr = None
        _safe_log(f"Deferred SHM close retry scheduled: {exc_repr}")
    return enqueued


def _reap_deferred_shm_cleanups() -> None:
    """Close deferred SHM mappings only once parent producer is done AND every child thread has exited."""
    with _DEFERRED_SHM_LOCK:
        candidates = list(_DEFERRED_SHM_CLEANUPS)
        _DEFERRED_SHM_CLEANUPS.clear()
    still_live: list[_ShmOwner] = []
    for owner in candidates:
        if not owner.is_idle():
            still_live.append(owner)
            continue
        if not _try_close_shm_owner(owner):
            still_live.append(owner)
    if still_live:
        to_log: list[str] = []
        with _DEFERRED_SHM_LOCK:
            existing_shms = {id(o.shm_obj) for o in _DEFERRED_SHM_CLEANUPS if o.shm_obj is not None}
            deduped: list[_ShmOwner] = []
            for owner in still_live:
                if owner.shm_obj is not None and id(owner.shm_obj) in existing_shms:
                    continue
                if owner.shm_obj is not None:
                    existing_shms.add(id(owner.shm_obj))
                owner.deferred = True
                deduped.append(owner)
                exc_repr = getattr(owner, "_last_close_exc_repr", None)
                if not getattr(owner, "_close_warned", False) and exc_repr is not None:
                    owner._close_warned = True
                    owner._last_close_exc_repr = None
                    to_log.append(exc_repr)
            _DEFERRED_SHM_CLEANUPS[:0] = deduped
        for exc_repr in to_log:
            _safe_log(f"Deferred SHM close retry scheduled: {exc_repr}")


def _defer_shm_owner(owner: _ShmOwner, *, try_now: bool = True) -> None:
    """P1-A/P1-B FIX: Queue owner deduped before logging; pass try_now=False after failed _try_close_shm_owner."""
    if try_now and owner.is_idle():
        if _try_close_shm_owner(owner):
            return
    _enqueue_deferred_shm_owner(owner)


def _defer_shm_cleanup(
    threads: list[threading.Thread], shm_obj: Any, arr_ref: Any, pinned_refs: list[Any]
) -> None:
    owner = _ShmOwner(shm_obj=shm_obj, arr_ref=arr_ref, pinned_refs=pinned_refs)
    owner.add_threads(threads)
    _defer_shm_owner(owner)


def _join_until_deadline(threads_or_owner: Any, deadline: float) -> list[threading.Thread]:
    """Join all threads (including newly-registered threads on a live _ShmOwner) against ONE absolute deadline."""
    seen: set[int] = set()
    while True:
        cur = (
            threads_or_owner.snapshot_threads()
            if isinstance(threads_or_owner, _ShmOwner)
            else list(threads_or_owner)
        )
        new_ts = [t for t in cur if t is not None and id(t) not in seen]
        if not new_ts:
            break
        for t in new_ts:
            seen.add(id(t))
            rem = max(0.0, deadline - time.monotonic())
            with suppress(Exception):
                t.join(timeout=rem)
        if time.monotonic() >= deadline:
            break
    cur = (
        threads_or_owner.snapshot_threads()
        if isinstance(threads_or_owner, _ShmOwner)
        else list(threads_or_owner)
    )
    return [t for t in cur if t is not None and t.is_alive()]


def _join_threads_until(threads: list[threading.Thread], timeout: float) -> list[threading.Thread]:
    """Join all threads against ONE shared absolute deadline; return any still-alive threads."""
    return _join_until_deadline(threads, time.monotonic() + max(0.0, float(timeout)))


class _ShmStage:
    """Overlap Pair-0 uint8 SHM memcpy on a CPU thread while Pair-1 decodes on NPU."""

    def __init__(self, ipc_mod: Any, shape: tuple[int, ...]) -> None:
        import numpy as np

        _reap_deferred_shm_cleanups()
        self._ipc_mod = ipc_mod
        self._shm, self._arr, self._handle = ipc_mod._new_shm_array(shape, np.dtype(np.uint8))
        try:
            self._owner = _ShmOwner(shm_obj=self._shm, arr_ref=self._arr)
        except BaseException:
            self._arr = None
            with suppress(Exception):
                self._shm.close()
            with suppress(Exception):
                self._shm.unlink()
            self._shm = None
            self._handle = None
            raise
        self._thread: threading.Thread | None = None
        self._threads = self._owner.threads
        self._pinned_refs = self._owner.pinned_refs
        self._err: BaseException | None = None
        self._attached = False
        self._closed = False
        self._timed_out = False
        self._deferred = False
        self._deadline: float | None = None

    def register_threads(self, threads: list[threading.Thread], src_ref: Any = None) -> None:
        self._owner.add_threads(threads)
        if src_ref is not None:
            self._owner.add_pinned(src_ref)

    def start_copy(
        self,
        src_np: Any,
        indices: tuple[int, ...],
        *,
        wait_events: tuple[Any, ...] = (),
        npu_mod: Any = None,
        npu_device: Any = None,
        early_sender: Any = None,
        deadline: float | None = None,
    ) -> None:
        import numpy as np

        if deadline is not None:
            if self._deadline is None or deadline < self._deadline:
                self._deadline = deadline
        elif self._deadline is None:
            self._deadline = time.monotonic() + max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0")))
        shm_name_snap = self._shm.name
        arr_shape_snap = tuple(self._arr.shape)

        def _worker() -> None:
            try:
                if wait_events:
                    if npu_mod is not None and npu_device is not None:
                        npu_mod.set_device(npu_device)
                    for item in wait_events:
                        ev = item[1] if isinstance(item, tuple) else item
                        ev.synchronize()
                for idx in indices:
                    np.copyto(self._arr[idx], src_np[idx])
            except BaseException as exc:  # noqa: BLE001
                self._err = exc
                return
            finally:
                self._owner.mark_parent_done()
            if early_sender is not None:
                try:
                    payload = json.dumps(
                        {
                            "wave_id": early_sender._wave_id,
                            "indices": list(indices),
                            "shm_name": shm_name_snap,
                            "shape": list(arr_shape_snap),
                            "shared_stage": True,
                        }
                    ).encode("utf-8")
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                        s.setblocking(False)
                        s.sendto(payload, early_sender._sock_path)
                    early_sender.sent = True
                except OSError as exc:
                    _safe_log(f"Early Pair-0 shared notify fallback: {exc!r}")

        # P1-C FIX: Use _safe_log + guaranteed mark_parent_done() so log failure on thread-start fallback never strands parent_done=False!
        self._owner.mark_parent_active()
        try:
            th = threading.Thread(target=_worker, name="h3-shm-copy", daemon=True)
            self._owner.add_thread(th)
            self._owner.add_pinned(src_np)
            th.start()
            self._thread = th
        except (RuntimeError, OSError, MemoryError) as exc:
            _safe_log(f"SHM copy thread start fallback to sync copy: {exc!r}")
            try:
                _worker()
            finally:
                self._owner.mark_parent_done()
        except BaseException:
            self._owner.mark_parent_done()
            raise

    def join_copy(self, timeout: float | None = None, *, deadline: float | None = None) -> bool:
        if deadline is None:
            if timeout is None:
                timeout = max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0")))
            deadline = time.monotonic() + max(0.0, float(timeout))
        if self._deadline is None or deadline < self._deadline:
            self._deadline = deadline
        if self._thread is not None:
            self._owner.add_thread(self._thread)
        if not self._owner.snapshot_threads() and self._owner.parent_done:
            return True
        live = _join_until_deadline(self._owner, deadline)
        if self._thread is not None and not self._thread.is_alive():
            self._thread = None
        if live or not self._owner.parent_done:
            self._timed_out = True
            if self._err is None:
                t_disp = max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0"))) if timeout is None else float(timeout)
                self._err = TimeoutError(f"SHM copy thread timed out after {t_disp:.1f}s")
            return False
        return True

    def has_live_thread(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        return self._owner.has_live_or_active()

    def finish_and_attach(self, tensor: Any, remaining_indices: tuple[int, ...], *, deadline: float | None = None) -> None:
        import numpy as np

        join_timeout = max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0")))
        if deadline is None:
            deadline = self._deadline if self._deadline is not None else (time.monotonic() + join_timeout)
        elif self._deadline is not None and self._deadline < deadline:
            deadline = self._deadline
        self._deadline = deadline
        self.join_copy(join_timeout, deadline=deadline)
        if self._err is not None:
            if self.has_live_thread() and hasattr(tensor, "_h3_d2h_pool_key"):
                with suppress(AttributeError):
                    delattr(tensor, "_h3_d2h_pool_key")
                self.register_threads([], tensor)
            raise self._err
        src_np = tensor.detach().numpy()
        if len(remaining_indices) >= 1 and src_np.ndim >= 3 and src_np.shape[1] >= 64 and os.environ.get("H3_SHM_MT_COPY", "1") != "0":
            # Split remaining 4K frame(s) into 4 concurrent row stripes (numpy releases GIL; fixes W4 single-frame copy!).
            h_img = src_np.shape[1]
            tasks = []
            if len(remaining_indices) == 1:
                idx = remaining_indices[0]
                q1, q2, q3 = h_img // 4, h_img // 2, (3 * h_img) // 4
                tasks.append((self._arr[idx, :q1], src_np[idx, :q1]))
                tasks.append((self._arr[idx, q1:q2], src_np[idx, q1:q2]))
                tasks.append((self._arr[idx, q2:q3], src_np[idx, q2:q3]))
                tasks.append((self._arr[idx, q3:], src_np[idx, q3:]))
            else:
                mid = h_img // 2
                for idx in remaining_indices:
                    tasks.append((self._arr[idx, :mid], src_np[idx, :mid]))
                    tasks.append((self._arr[idx, mid:], src_np[idx, mid:]))
            errs: list[BaseException] = []

            def _copy_slice(dst_s, src_s):
                try:
                    np.copyto(dst_s, src_s)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            started: list[threading.Thread] = []
            sync_fallback: list[tuple[Any, Any]] = [tasks[0]]
            self._owner.add_pinned(tensor)
            try:
                for pair in tasks[1:]:
                    try:
                        t = threading.Thread(target=_copy_slice, args=pair, daemon=True)
                        self._owner.add_thread(t)
                        t.start()
                        started.append(t)
                    except (RuntimeError, OSError, MemoryError):
                        sync_fallback.append(pair)
                for pair in sync_fallback:
                    _copy_slice(*pair)
            finally:
                live = _join_until_deadline(started, deadline)
                if live:
                    self._timed_out = True
                    if hasattr(tensor, "_h3_d2h_pool_key"):
                        with suppress(AttributeError):
                            delattr(tensor, "_h3_d2h_pool_key")
                    if not errs:
                        errs.append(TimeoutError(f"SHM stripe copy timed out after {join_timeout:.1f}s"))
            if errs:
                raise errs[0]
        else:
            for idx in remaining_indices:
                np.copyto(self._arr[idx], src_np[idx])
        # P1-B FIX: Unify finish_and_attach() close with _try_close_shm_owner + _defer_shm_owner(try_now=False)
        # so BufferError registers deferred owner BEFORE any log and never triggers an immediate 2nd close() in cleanup()!
        self._arr = None
        self._owner.arr_ref = None
        self._owner.pinned_refs.clear()
        self._owner.shm_obj = self._shm
        if _try_close_shm_owner(self._owner):
            self._closed = True
        else:
            err_msg = getattr(self._owner, "_last_close_exc_repr", None) or "SHM close failed"
            self._deferred = True
            _defer_shm_owner(self._owner, try_now=False)
            if not self._attached:
                with suppress(Exception):
                    self._shm.unlink()
                self._attached = True
            raise RuntimeError(f"Deferred SHM close in finish_and_attach: {err_msg}")
        tensor._h3_prebuilt_shm = _ShmGuard(self._handle, self._ipc_mod)
        self._attached = True

    def cleanup(self) -> None:
        if self._deferred:
            return
        if self._thread is not None or self._owner.has_live_or_active():
            with suppress(Exception):
                if self._deadline is not None:
                    self.join_copy(deadline=self._deadline)
                else:
                    self.join_copy(0.0 if self._timed_out else None)
        if self.has_live_thread():
            # P0-R3 FIX: Keep LIVE _ShmOwner (mmap, array view, parent_done, dynamic stripe list & pinned refs)!
            if not self._attached:
                with suppress(Exception):
                    self._shm.unlink()
            self._owner.shm_obj = None if self._closed else self._shm
            self._owner.arr_ref = self._arr
            self._deferred = True
            _defer_shm_owner(self._owner)
            return
        self._arr = None
        self._owner.arr_ref = None
        self._owner.pinned_refs.clear()
        if not self._closed:
            self._owner.shm_obj = self._shm
            if _try_close_shm_owner(self._owner):
                self._closed = True
            else:
                self._deferred = True
                _defer_shm_owner(self._owner, try_now=False)
        if not self._attached:
            with suppress(Exception):
                self._shm.unlink()


def _maybe_create_shm_stage(total_bsz: int, canvas_h: int, canvas_w: int) -> _ShmStage | None:
    if (
        total_bsz not in (3, 4)
        or os.environ.get("H3_IPC_ZEROCOPY", "1") == "0"
        or os.environ.get("H3_VAE_SHM_OVERLAP", "1") == "0"
    ):
        return None
    ipc_mod = sys.modules.get("vllm_omni.diffusion.ipc")
    if (
        ipc_mod is None
        or getattr(getattr(ipc_mod, "_tensor_to_shm", None), "_h3_zc_patched", False) is not True
        or not callable(getattr(ipc_mod, "_new_shm_array", None))
        or not callable(getattr(ipc_mod, "_unlink_shm_handle", None))
    ):
        return None
    try:
        return _ShmStage(ipc_mod, (total_bsz, canvas_h, canvas_w, 3))
    except (OSError, MemoryError, RuntimeError):
        return None


class _EarlyPairSender:
    """Copy Pair-0 RGB frames into dedicated SHM on a CPU thread and notify API early via AF_UNIX."""

    def __init__(self, sock_path: str, wave_id: str, canvas_h: int, canvas_w: int) -> None:
        self._sock_path = sock_path
        self._wave_id = wave_id
        self._h = canvas_h
        self._w = canvas_w
        self._thread: threading.Thread | None = None
        self.sent = False

    def start(self, src_np: Any, indices: tuple[int, ...]) -> None:
        def _worker() -> None:
            from multiprocessing.shared_memory import SharedMemory

            import numpy as np

            shm = None
            sent_ok = False
            try:
                shape = (len(indices), self._h, self._w, 3)
                nbytes = len(indices) * self._h * self._w * 3
                shm = SharedMemory(create=True, size=nbytes)
                arr = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf)
                for slot, idx in enumerate(indices):
                    np.copyto(arr[slot], src_np[idx])
                payload = json.dumps(
                    {"wave_id": self._wave_id, "indices": list(indices), "shm_name": shm.name, "shape": list(shape)}
                ).encode("utf-8")
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                    s.sendto(payload, self._sock_path)
                sent_ok = True
                self.sent = True
            except Exception as exc:  # noqa: BLE001
                _safe_log(f"Early Pair-0 send fallback: {exc!r}")
            finally:
                if shm is not None:
                    with suppress(Exception):
                        shm.close()
                    if not sent_ok:
                        with suppress(OSError):
                            shm.unlink()

        th = threading.Thread(target=_worker, name="h3-early-pair0", daemon=True)
        self._thread = th
        th.start()

    def finish(self) -> bool:
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0"))))
            if not self._thread.is_alive():
                self._thread = None
        return self.sent


def _decode_coalesced_overlap(
    m,
    pipe,
    video_rows_list,
    latent_h,
    latent_w,
    parsed,
    unpatchify_fn,
    check_cancel,
    *,
    bsz: int | None = None,
    dp_owned_split: bool = False,
    early_sock: str | None = None,
    early_wave: str | None = None,
):
    """Overlap DP pair rank0 D2H with rank1->rank0 HCCS recv and next-wave VAE ViT decode.

    For B=4, aligns ownership with Hybrid-DP DiT: Rank 0 decodes [0, 1] while Rank 1 decodes [2, 3]
    (Pair 0: 0 & 2; Pair 1: 1 & 3), allowing zero-AllGather DP waves to decode directly from local latents.
    """
    # P0-R3 FIX: Reap deferred SHM on BOTH Rank 0 and Rank 1 at every overlap entry.
    _reap_deferred_shm_cleanups()
    if os.environ.get("H3_VAE_D2H_OVERLAP", "1") == "0":
        return None
    canvas_w, canvas_h = parsed["canvas"]
    if (canvas_w, canvas_h) != (parsed["width"], parsed["height"]):
        return None
    total_bsz = len(video_rows_list) if bsz is None else int(bsz)
    import torch
    import torch.distributed as dist

    from .dit_sync_and_refiner import _cpu_group, _vote

    scratch = config.scope.get()
    group = getattr(pipe, "_vae_group", None)
    if group is None or not dist.is_initialized() or dist.get_world_size(group) != 2:
        return None
    rank = dist.get_rank(group)
    rank0 = dist.get_global_rank(group, 0)
    rank1 = dist.get_global_rank(group, 1)
    supported_gloo, cpu_group = _cpu_group()
    if not supported_gloo:
        return None

    # P0-C FIX: Capture any exception from _can_dp_vae() / get_aiv() and vote symmetrically inside Step-1 consensus!
    elig_ok = 1
    elig_exc: BaseException | None = None
    local_ok = False
    try:
        local_ok = (
            total_bsz >= 2
            and _can_dp_vae(pipe, canvas_w, canvas_h)
            and scratch is not None
            and scratch.get("pipeline") is pipe
        )
    except BaseException as exc:  # noqa: BLE001
        elig_ok = 0
        elig_exc = exc
        local_ok = False

    def _copy_frame_4t(
        dst_f,
        src_f,
        track_threads: list[threading.Thread] | None = None,
        *,
        owner: _ShmOwner | None = None,
        deadline: float | None = None,
    ):
        import numpy as _np

        if src_f.ndim >= 2 and src_f.shape[0] >= 64 and os.environ.get("H3_SHM_MT_COPY", "1") != "0":
            h_f = src_f.shape[0]
            q1, q2, q3 = h_f // 4, h_f // 2, (3 * h_f) // 4
            parts = (
                (dst_f[:q1], src_f[:q1]),
                (dst_f[q1:q2], src_f[q1:q2]),
                (dst_f[q2:q3], src_f[q2:q3]),
                (dst_f[q3:], src_f[q3:]),
            )
            c_errs: list[BaseException] = []

            def _cp(d_s, s_s):
                try:
                    _np.copyto(d_s, s_s)
                except BaseException as exc:  # noqa: BLE001
                    c_errs.append(exc)

            join_timeout = max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0")))
            eff_deadline = (time.monotonic() + join_timeout) if deadline is None else deadline
            started: list[threading.Thread] = []
            sync_parts: list[tuple[Any, Any]] = [parts[0]]
            try:
                for pr in parts[1:]:
                    try:
                        th = threading.Thread(target=_cp, args=pr, daemon=True)
                        if owner is not None:
                            owner.add_thread(th)
                        if track_threads is not None:
                            track_threads.append(th)
                        th.start()
                        started.append(th)
                    except (RuntimeError, OSError, MemoryError):
                        sync_parts.append(pr)
                for pr in sync_parts:
                    _cp(*pr)
            finally:
                live = _join_until_deadline(started, eff_deadline)
                if live and not c_errs:
                    c_errs.append(TimeoutError(f"SHM 4t copy timed out after {join_timeout:.1f}s"))
            if c_errs:
                raise c_errs[0]
        else:
            _np.copyto(dst_f, src_f)

    def _send_shared_notify(sock_p: str | None, wid: str | None, idxs: tuple[int, ...], sname: str, shp: tuple[int, ...]):
        if not sock_p or not wid:
            return
        try:
            payload = json.dumps(
                {
                    "wave_id": wid,
                    "indices": list(idxs),
                    "shm_name": sname,
                    "shape": list(shp),
                    "shared_stage": True,
                }
            ).encode("utf-8")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
                s.setblocking(False)
                s.sendto(payload, sock_p)
        except OSError as exc:
            _safe_log(f"Early shared notify fallback idxs={idxs}: {exc!r}")

    host = None
    shm_stage = None
    recv_bufs = None
    early_sender = None
    r1_host = None
    r1_shm = None
    r1_arr = None
    # P0-4 FIX: Do NOT instantiate _ShmOwner before the first cross-rank consensus vote.
    r1_owner: _ShmOwner | None = None
    r1_thread = None
    r1_join_deadline: float | None = None
    r0_join_deadline: float | None = None
    r1_err: list[BaseException] = []
    r1_direct_shm = False
    early_pair1_on = os.environ.get("H3_EARLY_PAIR1_RELEASE", "0") == "1"
    want_r1_direct = (
        os.environ.get("H3_RANK1_DIRECT_SHM", "1") != "0"
        and total_bsz in (3, 4)
        and os.environ.get("H3_IPC_ZEROCOPY", "1") != "0"
        and os.environ.get("H3_VAE_SHM_OVERLAP", "1") != "0"
    )
    shm_join_timeout = max(5.0, float(os.environ.get("H3_SHM_JOIN_TIMEOUT_S", "60.0")))

    def _ensure_r1_deadline() -> float:
        nonlocal r1_join_deadline
        if r1_join_deadline is None:
            r1_join_deadline = time.monotonic() + shm_join_timeout
        return r1_join_deadline

    def _ensure_r0_deadline() -> float:
        nonlocal r0_join_deadline
        if r0_join_deadline is None:
            r0_join_deadline = time.monotonic() + shm_join_timeout
        if shm_stage is not None and (shm_stage._deadline is None or r0_join_deadline < shm_stage._deadline):
            shm_stage._deadline = r0_join_deadline
        return r0_join_deadline

    try:
        # Step 1: Unconditional cross-rank consensus on want_r1_direct AND elig_ok BEFORE any rank-specific alloc/collective!
        v_ov = _vote([int(want_r1_direct and bool(elig_ok)), int(elig_ok)], cpu_group)
        if not v_ov[1]:
            if elig_exc is not None:
                raise elig_exc
            raise RuntimeError("DP VAE peer failed during overlap eligibility check")
        want_r1_direct = bool(v_ov[0])

        if local_ok and rank == 0:
            try:
                host = _OneFrameD2H(torch, pipe.device, total_bsz, canvas_h, canvas_w)
                shm_stage = _maybe_create_shm_stage(total_bsz, canvas_h, canvas_w)
                if (
                    early_sock
                    and early_wave
                    and total_bsz in (3, 4)
                    and shm_stage is not None
                    and os.environ.get("H3_EARLY_PAIR0_RELEASE", "0") == "1"
                ):
                    early_sender = _EarlyPairSender(early_sock, early_wave, canvas_h, canvas_w)
                if not (want_r1_direct and shm_stage is not None):
                    n_recv = 2 if total_bsz >= 4 else 1
                    recv_bufs = [
                        torch.empty((1, canvas_h, canvas_w, 3), dtype=torch.uint8, device=pipe.device) for _ in range(n_recv)
                    ]
            except (RuntimeError, MemoryError, OSError):
                local_ok = False
        if not bool(_vote([int(local_ok)], cpu_group)[0]):
            return None

        shm_shape = (total_bsz, canvas_h, canvas_w, 3)
        shared_meta: list[Any] = [None]
        if want_r1_direct:
            if rank == 0:
                shared_meta[0] = (
                    (shm_stage._shm.name, early_sock if early_sender is not None else None, early_wave if early_sender is not None else None)
                    if shm_stage is not None
                    else None
                )
            dist.broadcast_object_list(shared_meta, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
            r1_ok_local = 0
            try:
                if shared_meta[0] is not None:
                    shm_name_b, b_early_sock, b_early_wave = shared_meta[0]
                    if rank == 0:
                        r1_ok_local = 1
                    else:
                        from multiprocessing import resource_tracker
                        from multiprocessing.shared_memory import SharedMemory

                        import numpy as _np

                        r1_shm = SharedMemory(name=shm_name_b, create=False)
                        with suppress(Exception):
                            resource_tracker.unregister(r1_shm._name, "shared_memory")
                        r1_arr = _np.ndarray(shm_shape, dtype=_np.uint8, buffer=r1_shm.buf)
                        r1_host = _OneFrameD2H(torch, pipe.device, 2 if total_bsz == 4 else 1, canvas_h, canvas_w)
                        r1_owner = _ShmOwner(shm_obj=r1_shm, arr_ref=r1_arr, pinned_refs=[r1_host.output])
                        early_sock = b_early_sock
                        early_wave = b_early_wave
                        r1_ok_local = 1
            except Exception as exc:  # noqa: BLE001
                r1_ok_local = 0
                _safe_log(f"Rank-1 direct SHM init fallback: {exc!r}")
            r1_direct_shm = bool(_vote([int(r1_ok_local)], cpu_group)[0])
            if not r1_direct_shm:
                if r1_host is not None:
                    r1_host.drain()
                    r1_host = None
                r1_arr = None
                if r1_owner is not None:
                    r1_owner.arr_ref = None
                    r1_owner.pinned_refs.clear()
                if r1_shm is not None:
                    if r1_owner is not None:
                        r1_owner.shm_obj = r1_shm
                        if _try_close_shm_owner(r1_owner):
                            r1_shm = None
                        else:
                            _defer_shm_owner(r1_owner, try_now=False)
                            r1_shm = None
                    else:
                        with suppress(Exception):
                            r1_shm.close()
                        r1_shm = None
                fb_ok_local = 1
                if rank == 0 and recv_bufs is None:
                    try:
                        n_recv = 2 if total_bsz >= 4 else 1
                        recv_bufs = [
                            torch.empty((1, canvas_h, canvas_w, 3), dtype=torch.uint8, device=pipe.device) for _ in range(n_recv)
                        ]
                    except (RuntimeError, MemoryError, OSError):
                        fb_ok_local = 0
                # Step 2: Second consensus after fallback recv_bufs allocation so Rank-0 OOM cleanly exits BOTH ranks!
                if not bool(_vote([int(fb_ok_local)], cpu_group)[0]):
                    return None

        def prepare_latent(row):
            return unpatchify_fn(
                row.float(), latent_shape=(1, latent_h // 2, latent_w // 2, m._LATENT_CHANNELS), patch_size=m._PATCH
            )

        def decode_latent_u8(latent, decode_group):
            with _return_u8_on_npu(scratch):
                px = pipe.vae.decode_latent(latent, group=decode_group, use_cuda_graph=False)
            u8 = m.minimax_h3_quantize_image(px)
            if scratch.get("fast_u8_pixels") is px:
                scratch.pop("fast_u8_pixels", None)
            return u8.permute(0, 2, 3, 1).contiguous()

        def decode_one(row, decode_group):
            return decode_latent_u8(prepare_latent(row), decode_group)

        def _start_r1_copy(slot_dst: int, slot_src: int, wait_evs: tuple[Any, ...], notify_early: bool):
            nonlocal r1_thread
            assert r1_owner is not None
            dl = _ensure_r1_deadline()
            src_np = r1_host.output.detach().numpy()
            sname = shared_meta[0][0]
            r1_owner.add_pinned(r1_host.output)
            r1_owner.add_pinned(src_np)
            r1_owner.mark_parent_active()

            def _w():
                try:
                    if wait_evs:
                        torch.npu.set_device(pipe.device)
                        for item in wait_evs:
                            ev = item[1] if isinstance(item, tuple) else item
                            ev.synchronize()
                    _copy_frame_4t(r1_arr[slot_dst], src_np[slot_src], owner=r1_owner, deadline=dl)
                except BaseException as exc:  # noqa: BLE001
                    r1_err.append(exc)
                    return
                finally:
                    r1_owner.mark_parent_done()
                if notify_early:
                    _send_shared_notify(early_sock, early_wave, (slot_dst,), sname, shm_shape)

            try:
                th = threading.Thread(target=_w, name="h3-r1-shm-copy", daemon=True)
                r1_owner.add_thread(th)
                th.start()
                r1_thread = th
            except (RuntimeError, OSError, MemoryError) as exc:
                _safe_log(f"Rank-1 SHM copy thread start fallback to sync copy: {exc!r}")
                try:
                    _w()
                finally:
                    r1_owner.mark_parent_done()
            except BaseException:
                r1_owner.mark_parent_done()
                raise

        # P0-01 FIX: Symmetric error capture + cross-rank consensus votes before every HCCL collective
        # and at the Direct SHM / non-Direct exit barriers (zero asymmetric Gloo vote mismatch or HCCL hang!).
        loop_ok_local = 1
        local_exc: BaseException | None = None
        shm_started = False
        post_ok_local = 1
        post_exc: BaseException | None = None

        if total_bsz == 4:
            # DP-aligned ownership: Rank 0 decodes [0, 1], Rank 1 decodes [2, 3].
            local_rows = video_rows_list if dp_owned_split else video_rows_list[2 * rank : 2 * rank + 2]
            if r1_direct_shm:
                try:
                    for pair_i in range(2):
                        check_cancel()
                        nhwc = decode_one(local_rows[pair_i], None)
                        if rank == 1:
                            r1_host.submit(pair_i, nhwc)
                            if pair_i == 0:
                                _start_r1_copy(2, 0, tuple(r1_host.pending), bool(early_sock and early_wave))
                        else:
                            host.submit(pair_i, nhwc)
                            if pair_i == 0:
                                shm_stage.start_copy(
                                    host.output.detach().numpy(),
                                    (0,),
                                    wait_events=tuple(host.pending),
                                    npu_mod=torch.npu,
                                    npu_device=pipe.device,
                                    early_sender=early_sender,
                                    deadline=_ensure_r0_deadline(),
                                )
                        del nhwc
                except BaseException as exc:  # noqa: BLE001
                    loop_ok_local = 0
                    local_exc = exc
            else:
                # P0-R1 FIX: Move Rank-0 host.submit/ensure_free/recv_view & Rank-1 send_view BEFORE vote (B4).
                post_ok_local = 1
                post_exc: BaseException | None = None
                for pair_i in range(2):
                    nhwc = None
                    send_view = None
                    remote = None
                    recv_view = None
                    pair_ok_local = 1
                    pair_exc: BaseException | None = None
                    try:
                        if not post_ok_local:
                            raise post_exc if post_exc is not None else RuntimeError("Prior pair post-recv failed")
                        check_cancel()
                        nhwc = decode_one(local_rows[pair_i], None)
                        if rank == 1:
                            if nhwc.device != pipe.device:
                                nhwc = nhwc.to(pipe.device)
                            send_view = nhwc.view(torch.int8)
                        else:
                            host.submit(pair_i, nhwc)
                            remote = recv_bufs[pair_i]
                            host.ensure_free(remote)
                            recv_view = remote.view(torch.int8)
                    except BaseException as exc:  # noqa: BLE001
                        pair_ok_local = 0
                        pair_exc = exc
                        send_view = recv_view = remote = None
                    if not bool(_vote([int(pair_ok_local)], cpu_group)[0]):
                        del nhwc, send_view, recv_view, remote
                        if pair_exc is not None:
                            raise pair_exc
                        raise RuntimeError("DP VAE peer failed before HCCS pair transfer")
                    if rank == 1:
                        dist.send(send_view, dst=rank0, group=group)
                    else:
                        dist.recv(recv_view, src=rank1, group=group)
                        try:
                            host.submit(2 + pair_i, remote)
                            if pair_i == 0 and shm_stage is not None:
                                # Kick off single-SHM copy + early Pair-0 release while Pair-1 VAE runs on NPU.
                                shm_stage.start_copy(
                                    host.output.detach().numpy(),
                                    (0, 2),
                                    wait_events=tuple(host.pending),
                                    npu_mod=torch.npu,
                                    npu_device=pipe.device,
                                    early_sender=early_sender,
                                    deadline=_ensure_r0_deadline(),
                                )
                        except BaseException as exc:  # noqa: BLE001
                            post_ok_local = 0
                            post_exc = exc
                    del nhwc, send_view, recv_view, remote
        else:
            idx_v = 0
            pair_i = 0
            if r1_direct_shm and total_bsz == 3:
                try:
                    check_cancel()
                    nhwc = decode_one(video_rows_list[rank], None)
                    if rank == 1:
                        r1_host.submit(0, nhwc)
                        _start_r1_copy(1, 0, tuple(r1_host.pending), bool(early_sock and early_wave))
                    else:
                        host.submit(0, nhwc)
                        shm_stage.start_copy(
                            host.output.detach().numpy(),
                            (0,),
                            wait_events=tuple(host.pending),
                            npu_mod=torch.npu,
                            npu_device=pipe.device,
                            early_sender=early_sender,
                            deadline=_ensure_r0_deadline(),
                        )
                    del nhwc
                except BaseException as exc:  # noqa: BLE001
                    loop_ok_local = 0
                    local_exc = exc
                idx_v = 2
                # P0-01-A FIX: Prepare joint decode (check_cancel + row.float + unpatchify_fn) BEFORE consensus vote
                # so single-sided cancel/OOM never causes Gloo/HCCL collective mismatch!
                joint_latent = None
                if loop_ok_local:
                    try:
                        check_cancel()
                        joint_latent = prepare_latent(video_rows_list[2])
                    except BaseException as exc:  # noqa: BLE001
                        loop_ok_local = 0
                        local_exc = exc
                if bool(_vote([int(loop_ok_local)], cpu_group)[0]):
                    try:
                        nhwc = decode_latent_u8(joint_latent, group)
                        if rank == 0:
                            host.submit(2, nhwc)
                        del nhwc
                    except BaseException as exc:  # noqa: BLE001
                        loop_ok_local = 0
                        local_exc = exc
                else:
                    loop_ok_local = 0
                del joint_latent
            else:
                # P0-R1 FIX: Move Rank-0 host.submit/ensure_free/recv_view & Rank-1 send_view BEFORE vote (B2/B3/B5).
                post_ok_local = 1
                post_exc: BaseException | None = None
                while idx_v + 1 < total_bsz:
                    nhwc = None
                    send_view = None
                    remote = None
                    recv_view = None
                    pair_ok_local = 1
                    pair_exc = None
                    try:
                        if not post_ok_local:
                            raise post_exc if post_exc is not None else RuntimeError("Prior pair post-recv failed")
                        check_cancel()
                        nhwc = decode_one(video_rows_list[idx_v + rank], None)
                        if rank == 1:
                            if nhwc.device != pipe.device:
                                nhwc = nhwc.to(pipe.device)
                            send_view = nhwc.view(torch.int8)
                        else:
                            host.submit(idx_v, nhwc)
                            remote = recv_bufs[pair_i % len(recv_bufs)]
                            host.ensure_free(remote)
                            recv_view = remote.view(torch.int8)
                    except BaseException as exc:  # noqa: BLE001
                        pair_ok_local = 0
                        pair_exc = exc
                        send_view = recv_view = remote = None
                    if not bool(_vote([int(pair_ok_local)], cpu_group)[0]):
                        del nhwc, send_view, recv_view, remote
                        if pair_exc is not None:
                            raise pair_exc
                        raise RuntimeError("DP VAE peer failed before HCCS pair transfer")
                    if rank == 1:
                        dist.send(send_view, dst=rank0, group=group)
                    else:
                        dist.recv(recv_view, src=rank1, group=group)
                        try:
                            host.submit(idx_v + 1, remote)
                        except BaseException as exc:  # noqa: BLE001
                            post_ok_local = 0
                            post_exc = exc
                    del nhwc, send_view, recv_view, remote
                    idx_v += 2
                    pair_i += 1
                shm_started = rank == 0 and total_bsz == 3 and shm_stage is not None
                if shm_started and post_ok_local:
                    try:
                        shm_stage.start_copy(
                            host.output.detach().numpy(),
                            (0, 1),
                            wait_events=tuple(host.pending),
                            npu_mod=torch.npu,
                            npu_device=pipe.device,
                            early_sender=early_sender,
                            deadline=_ensure_r0_deadline(),
                        )
                    except BaseException as exc:  # noqa: BLE001
                        post_ok_local = 0
                        post_exc = exc
                while idx_v < total_bsz:
                    pre_ok = 1
                    pre_exc: BaseException | None = None
                    joint_latent = None
                    try:
                        if not post_ok_local:
                            raise post_exc if post_exc is not None else RuntimeError("Prior post-recv/SHM prep failed")
                        check_cancel()
                        joint_latent = prepare_latent(video_rows_list[idx_v])
                    except BaseException as exc:  # noqa: BLE001
                        pre_ok = 0
                        pre_exc = exc
                    if not bool(_vote([int(pre_ok)], cpu_group)[0]):
                        del joint_latent
                        if pre_exc is not None:
                            raise pre_exc
                        raise RuntimeError("DP VAE peer failed/cancelled before TP2 joint decode")
                    with _return_u8_on_npu(scratch):
                        px = pipe.vae.decode_latent(joint_latent, group=group, use_cuda_graph=False)
                    del joint_latent
                    # P0-1 FIX: Guard post-decode sentinel/quantize/NHWC-contiguous/host.submit inside post_ok_local
                    # AFTER decode_latent() has completed its internal TP2 sync, so final_ok_local vote never hangs!
                    nhwc = None
                    try:
                        u8 = m.minimax_h3_quantize_image(px)
                        if scratch.get("fast_u8_pixels") is px:
                            scratch.pop("fast_u8_pixels", None)
                        nhwc = u8.permute(0, 2, 3, 1).contiguous()
                        if rank == 0:
                            host.submit(idx_v, nhwc)
                    except BaseException as exc:  # noqa: BLE001
                        post_ok_local = 0
                        post_exc = exc
                    del px, nhwc
                    idx_v += 1

        if r1_direct_shm:
            # P0-7 FIX: Single task-wide absolute deadline + live _ShmOwner across async, sync fallback, tail, join & finally.
            sname_shared = shared_meta[0][0]
            copy_ok_local = loop_ok_local
            r1_ret = None
            if copy_ok_local:
                try:
                    if rank == 1:
                        assert r1_owner is not None
                        dl_r1 = _ensure_r1_deadline()
                        if r1_owner.has_live_or_active():
                            live_r1 = _join_until_deadline(r1_owner, dl_r1)
                            if live_r1 or r1_owner.has_live_or_active():
                                raise TimeoutError(f"Rank-1 SHM copy thread timed out after {shm_join_timeout:.1f}s")
                            r1_thread = None
                        if r1_err:
                            raise r1_err[0]
                        r1_host.drain()
                        if total_bsz == 4:
                            _copy_frame_4t(
                                r1_arr[3],
                                r1_host.output.detach().numpy()[1],
                                owner=r1_owner,
                                deadline=dl_r1,
                            )
                        r1_arr = None
                        r1_owner.arr_ref = None
                        if r1_shm is not None:
                            r1_owner.shm_obj = r1_shm
                            if _try_close_shm_owner(r1_owner):
                                r1_shm = None
                            else:
                                _defer_shm_owner(r1_owner, try_now=False)
                                r1_shm = None
                        r1_ret = torch.zeros((total_bsz, 1, 1, 3), dtype=torch.uint8, device="cpu")
                    else:
                        dl_r0 = _ensure_r0_deadline()
                        host.drain()
                        if not shm_stage.join_copy(shm_join_timeout, deadline=dl_r0):
                            raise shm_stage._err or TimeoutError("Rank-0 SHM copy thread timed out")
                        if shm_stage._err is not None:
                            raise shm_stage._err
                        r0_tail_idx = 1 if total_bsz == 4 else 2
                        shm_stage.register_threads([], host.output)
                        _copy_frame_4t(
                            shm_stage._arr[r0_tail_idx],
                            host.output.detach().numpy()[r0_tail_idx],
                            owner=shm_stage._owner,
                            deadline=dl_r0,
                        )
                except BaseException as exc:  # noqa: BLE001
                    copy_ok_local = 0
                    if local_exc is None:
                        local_exc = exc
                    r1_ret = None
            # Step 3: Consensus vote acts as BOTH barrier and symmetric error check (zero asymmetric deadlock!).
            copy_ok = bool(_vote([int(copy_ok_local)], cpu_group)[0])
            if not copy_ok:
                if local_exc is not None:
                    raise local_exc
                raise RuntimeError("Rank-1 direct SHM peer failed during VAE/D2H/SHM phase")
            # P1-2 FIX: Guard Rank-0 zero-copy SHM tensor wrap + guard creation with final symmetric completion vote.
            out_ok_local = 1
            out_exc: BaseException | None = None
            ret_tensor = None
            if rank == 0:
                try:
                    if early_sender is not None:
                        early_sender.finish()
                    shm_stage._arr = None
                    shm_stage._owner.arr_ref = None
                    guard = _ShmGuard(shm_stage._handle, shm_stage._ipc_mod)
                    try:
                        ret_tensor = _shm_owned_tensor(torch, shm_stage._shm, shm_shape)
                    except BaseException:
                        guard.consume()
                        raise
                    shm_stage._closed = True
                    shm_stage._owner.closed = True
                    shm_stage._owner.shm_obj = None
                    shm_stage._attached = True
                    ret_tensor._h3_prebuilt_shm = guard
                    try:
                        pk = getattr(host.output, "_h3_d2h_pool_key", None)
                        if pk is not None:
                            try:
                                delattr(host.output, "_h3_d2h_pool_key")
                            except AttributeError:
                                pass
                            _release_pinned_d2h(pk, host.output)
                    except Exception:  # noqa: BLE001
                        pass
                except BaseException as exc:  # noqa: BLE001
                    out_ok_local = 0
                    out_exc = exc
                    ret_tensor = None
            if not bool(_vote([int(out_ok_local)], cpu_group)[0]):
                ret_tensor = None
                if out_exc is not None:
                    raise out_exc
                raise RuntimeError("Direct SHM peer failed during final output tensor handoff")
            if early_pair1_on:
                if rank == 0 and early_sender is not None:
                    _r0_tail = 1 if total_bsz == 4 else 2
                    _send_shared_notify(early_sender._sock_path, early_sender._wave_id, (_r0_tail,), sname_shared, shm_shape)
                elif rank != 0 and total_bsz == 4 and early_sock and early_wave:
                    _send_shared_notify(early_sock, early_wave, (3,), sname_shared, shm_shape)
            return ret_tensor if rank == 0 else r1_ret

        # P0-5 FIX: Symmetric final completion consensus on non-Direct path covering last-frame submit, drain & return prep.
        r1_ret = None
        final_ok_local = post_ok_local
        final_exc = post_exc
        non_direct_rem = None
        if final_ok_local:
            try:
                if rank == 0:
                    host.drain()
                    if early_sender is not None:
                        early_sender.finish()
                    if shm_stage is not None:
                        rem_indices = (1, 3) if total_bsz == 4 else ((2,) if shm_started else tuple(range(total_bsz)))
                        try:
                            shm_stage.finish_and_attach(host.output, rem_indices, deadline=_ensure_r0_deadline())
                        except Exception as exc:  # noqa: BLE001 - safe fallback to standard _tensor_to_shm
                            _safe_log(f"Overlapped SHM stage fallback: {exc!r}")
                            shm_stage.cleanup()
                        else:
                            non_direct_rem = (rem_indices, shm_stage._shm.name)
                else:
                    r1_ret = torch.zeros((total_bsz, 1, 1, 3), dtype=torch.uint8, device="cpu")
            except BaseException as exc:  # noqa: BLE001
                final_ok_local = 0
                final_exc = exc
                r1_ret = None
        if not bool(_vote([int(final_ok_local)], cpu_group)[0]):
            if final_exc is not None:
                raise final_exc
            raise RuntimeError("DP VAE peer failed during final non-Direct D2H/SHM completion")
        if early_pair1_on and rank == 0 and early_sender is not None and non_direct_rem is not None:
            _send_shared_notify(
                early_sender._sock_path, early_sender._wave_id, non_direct_rem[0], non_direct_rem[1], shm_shape
            )
        return host.output if rank == 0 else r1_ret
    finally:
        if r1_owner is not None:
            if r1_thread is not None:
                r1_owner.add_thread(r1_thread)
            if r1_owner.has_live_or_active():
                _join_until_deadline(r1_owner, _ensure_r1_deadline())
            if not r1_owner.has_live_or_active():
                r1_thread = None
                _r1_drained = True
                if r1_host is not None:
                    try:
                        r1_host.drain()
                    except Exception:  # noqa: BLE001
                        _r1_drained = False
                r1_arr = None
                r1_owner.arr_ref = None
                r1_owner.pinned_refs.clear()
                if r1_host is not None and _r1_drained and not r1_host.pending:
                    try:
                        _r1_pk = getattr(r1_host.output, "_h3_d2h_pool_key", None)
                        if _r1_pk is not None:
                            try:
                                delattr(r1_host.output, "_h3_d2h_pool_key")
                            except AttributeError:
                                pass
                            _release_pinned_d2h(_r1_pk, r1_host.output)
                    except Exception:  # noqa: BLE001
                        pass
                if r1_shm is not None:
                    r1_owner.shm_obj = r1_shm
                    if _try_close_shm_owner(r1_owner):
                        r1_shm = None
                    else:
                        _defer_shm_owner(r1_owner, try_now=False)
                        r1_shm = None
            else:
                if r1_host is not None:
                    if hasattr(r1_host.output, "_h3_d2h_pool_key"):
                        with suppress(AttributeError):
                            delattr(r1_host.output, "_h3_d2h_pool_key")
                    r1_owner.add_pinned(r1_host.output)
                r1_owner.shm_obj = r1_shm
                r1_owner.arr_ref = r1_arr
                _defer_shm_owner(r1_owner)
        else:
            if r1_host is not None:
                with suppress(Exception):
                    r1_host.drain()
            r1_arr = None
            if r1_shm is not None:
                with suppress(Exception):
                    r1_shm.close()
                r1_shm = None
        if early_sender is not None:
            with suppress(Exception):
                early_sender.finish()
        if shm_stage is not None:
            # P1-A (REG-02) FIX: Only pin host.output when an active/unfinished copy thread still needs it;
            # never re-pin host.output onto an already-idle deferred SHM owner (e.g. after finish_and_attach BufferError)!
            if host is not None and shm_stage.has_live_thread():
                shm_stage.register_threads([], host.output)
            shm_stage.cleanup()
        r0_alive = shm_stage.has_live_thread() if shm_stage is not None else False
        if not r0_alive:
            if host is not None:
                with suppress(Exception):
                    host.drain()
        elif host is not None and hasattr(host.output, "_h3_d2h_pool_key"):
            # Never return pinned buffer to pool while timed-out SHM copy thread still reads it.
            with suppress(AttributeError):
                delattr(host.output, "_h3_d2h_pool_key")
        del recv_bufs

def run_coalesced_pipeline(m, pipe, request, extra_items):
    """Execute B = 1 + len(extra_items) matching T2I requests in one batched DiT denoise loop."""
    _ensure_ipc_zerocopy()
    _reap_deferred_shm_cleanups()
    import torch
    import torch.distributed as dist
    from vllm_omni.diffusion.cancellation import check_request_cancellation
    from vllm_omni.diffusion.data import DiffusionOutput
    from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
        minimax_h3_unpatchify_video_tokens,
    )

    from .dit_sync_and_refiner import _cpu_group, _vote, _vpp_local_signature
    from .vae_turbo import _PINNED_RING_SLOTS

    check_request_cancellation()
    if (
        not isinstance(extra_items, list)
        or not (1 <= len(extra_items) <= 4)
        or not all(
            isinstance(it, dict) and isinstance(it.get("prompt"), str) and isinstance(it.get("seed"), int)
            for it in extra_items
        )
    ):
        return None
    parsed = pipe._parse_request(request)
    if parsed["references"] or parsed["output_type"] != "pil":
        return None

    items = [{"prompt": parsed["prompt"], "seed": parsed["seed"]}, *extra_items]
    bsz = len(items)
    canvas_w, canvas_h = parsed["canvas"]
    latent_h, latent_w = canvas_h // 16, canvas_w // 16
    v_rows = (latent_h * latent_w) // 4
    num_steps = parsed["steps"]
    dev = pipe.device

    # Launch batched Qwen3-VL asynchronously on NPU FIRST (0 syncs under TP2!), so CPU
    # packed_sequence construction + CPU RNG noise overlap behind Qwen3-VL on the NPU.
    trace_stage = os.environ.get("H3_STAGE_TRACE", "0") != "0"
    t_s0 = time.perf_counter() if trace_stage else 0.0
    ev_s0 = torch.npu.Event(enable_timing=True) if trace_stage else None
    ev_s1 = torch.npu.Event(enable_timing=True) if trace_stage else None
    ev_s2 = torch.npu.Event(enable_timing=True) if trace_stage else None
    ev_s3 = torch.npu.Event(enable_timing=True) if trace_stage else None
    ev_s4 = torch.npu.Event(enable_timing=True) if trace_stage else None
    if trace_stage:
        ev_s0.record(torch.npu.current_stream(dev))
    # P0-A FIX: Guard async CPU noise pool creation/submission and prompt list prep BEFORE entering _encode_texts_batched!
    supported_gloo, cpu_group = _cpu_group()
    pre_qwen_ok = 1
    pre_qwen_exc: BaseException | None = None
    _async_noise_futs = None
    prompts_list = None
    try:
        check_request_cancellation()
        prompts_list = [str(item["prompt"]) for item in items]
        _gen_dev_str = str(parsed["generator_device"]).lower()
        if (
            os.environ.get("H3_ASYNC_CPU_NOISE", "1") != "0"
            and os.environ.get("H3_NPU_NOISE_PATCHIFY", "1") != "0"
            and _gen_dev_str == "cpu"
        ):
            _vae_grp = getattr(pipe, "_vae_group", None)
            _likely_dp_rank = dist.get_rank(_vae_grp) if (_vae_grp is not None and bsz == 4) else None
            _pre_idxs = (
                (2 * _likely_dp_rank, 2 * _likely_dp_rank + 1)
                if _likely_dp_rank is not None
                else tuple(range(bsz))
            )
            _n_ch = int(m._LATENT_CHANNELS)
            _pool = getattr(run_coalesced_pipeline, "_h3_noise_pool", None)
            if _pool is None:
                from concurrent.futures import ThreadPoolExecutor

                _pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="h3_rng")
                run_coalesced_pipeline._h3_noise_pool = _pool

            def _gen_cpu_noise(seed_i: int):
                g_cpu = torch.Generator(device="cpu").manual_seed(seed_i)
                return torch.randn(
                    1, _n_ch, 1, latent_h, latent_w,
                    generator=g_cpu, device="cpu", dtype=torch.float32,
                )

            submitted_futs: dict[int, Any] = {}
            try:
                for idx_n in _pre_idxs:
                    submitted_futs[idx_n] = _pool.submit(_gen_cpu_noise, int(items[idx_n]["seed"]))
            except BaseException:
                for fut in submitted_futs.values():
                    try:
                        fut.cancel()
                    except Exception:  # noqa: BLE001
                        pass
                if getattr(run_coalesced_pipeline, "_h3_noise_pool", None) is _pool:
                    run_coalesced_pipeline._h3_noise_pool = None
                try:
                    _pool.shutdown(wait=False, cancel_futures=True)
                except Exception:  # noqa: BLE001
                    pass
                raise
            _async_noise_futs = submitted_futs
    except BaseException as exc:  # noqa: BLE001
        pre_qwen_ok = 0
        pre_qwen_exc = exc
        _async_noise_futs = None

    if supported_gloo:
        if not bool(_vote([int(pre_qwen_ok)], cpu_group)[0]):
            if _async_noise_futs:
                for fut in _async_noise_futs.values():
                    try:
                        fut.cancel()
                    except Exception:  # noqa: BLE001
                        pass
                _async_noise_futs = None
            if pre_qwen_exc is not None:
                raise pre_qwen_exc
            raise RuntimeError("Coalesced pipeline peer failed during pre-Qwen async noise/prompt prep")
    elif pre_qwen_exc is not None:
        raise pre_qwen_exc

    text_encoded = _encode_texts_batched(m, pipe, prompts_list)
    if trace_stage:
        ev_s1.record(torch.npu.current_stream(dev))

    pack_ok = 1
    pack_exc: BaseException | None = None
    text_lens = []
    used_lens = []
    raw_seq_lens = []
    seq_len_shared = 0
    packed_list = []
    packed_items = []
    want_fast_embed = False
    want_dp_local = False
    try:
        for hidden, _ in text_encoded:
            tlen = int(hidden.shape[0])
            text_lens.append(tlen)
            used = tlen + v_rows
            used_lens.append(used)
            raw_seq_lens.append(m._image_packed_seq_len(used))

        seq_len_shared = _shared_seq_len(raw_seq_lens, bsz, used_lens)

        packed_cache = getattr(run_coalesced_pipeline, "_h3_packed_cache", None)
        if packed_cache is None:
            packed_cache = {}
            run_coalesced_pipeline._h3_packed_cache = packed_cache
        use_packed_cache = os.environ.get("H3_PACKED_SEQ_CACHE", "1") != "0"
        for (hidden, text_tags), tlen, used in zip(text_encoded, text_lens, used_lens, strict=True):
            pkey = (tlen, latent_h, latent_w, seq_len_shared)
            packed = packed_cache.get(pkey) if use_packed_cache else None
            if packed is None:
                packed = minimax_h3_packed_sequence_ref2va_blocks(
                    text_len=tlen,
                    latent_t=1,
                    latent_h=latent_h,
                    latent_w=latent_w,
                    audio_t=0,
                    ref_blocks=[],
                    seq_len=seq_len_shared,
                )
                if use_packed_cache:
                    if len(packed_cache) >= 64:
                        packed_cache.pop(next(iter(packed_cache)), None)
                    packed_cache[pkey] = packed
            tags = packed["token_tags"].clone()
            tags[packed["text_pos"].view(-1)] = text_tags
            packed_list.append(packed)
            packed_items.append(
                {
                    "packed": packed,
                    "tags": tags,
                    "hidden": hidden,
                    "seq_len": seq_len_shared,
                    "used_len": used,
                    "text_len": tlen,
                }
            )
        del text_encoded

        # Decide upfront (via 1 Gloo vote) whether to use local 2.06 MB FP32 video_patch_proj
        # and DP-aligned [0,1]/[2,3] zero-AllGather ownership for B=4 BEFORE noise generation,
        # so B=4 ranks only generate noise for their own 2 images (preserving exact per-image seeds).
        want_fast_embed = (
            os.environ.get("H3_LOCAL_PATCH_PROJ", "1") != "0"
            and config.current().refiner_cache
            and dev.type == "npu"
            and getattr(pipe.transformer, "audio_patch_proj", None) is None
            and _vpp_local_signature(getattr(pipe.transformer, "video_patch_proj", None)) is not None
            and all(
                int(p["img_pos"].numel()) == v_rows
                and int(p["img_pos"].view(-1)[0]) == int(tl)
                and int(p["img_pos"].view(-1)[-1]) == int(tl) + v_rows - 1
                for p, tl in zip(packed_list, text_lens, strict=True)
            )
        )
        want_dp_local = want_fast_embed and _check_dp_zero_ag_local(
            pipe, bsz, seq_len_shared, used_lens, canvas_w, canvas_h, parsed, v_rows, text_lens, packed_list
        )
    except BaseException as exc:  # noqa: BLE001
        pack_ok = 0
        pack_exc = exc
        want_fast_embed = False
        want_dp_local = False

    supported_gloo, cpu_group = _cpu_group()
    if supported_gloo:
        use_fast_embed, use_dp_local, all_pack_ok = (
            bool(v) for v in _vote([int(want_fast_embed), int(want_dp_local), int(pack_ok)], cpu_group)
        )
        if not all_pack_ok:
            if pack_exc is not None:
                raise pack_exc
            raise RuntimeError("Coalesced pipeline peer failed during sequence packing/eligibility prep")
    else:
        if pack_exc is not None:
            raise pack_exc
        use_fast_embed, use_dp_local = False, False

    # P0-3 FIX: Guard noise futures, patchify, _build_static_batched_kwargs_packed, video_rows_cat,
    # step cache, scratch init, and per-step local prep with symmetric consensus before every distributed step!
    pre_dit_ok = 1
    pre_dit_exc: BaseException | None = None
    dp_rank = 0
    base_kwargs = x_base = img_pos_all = batch_slices = zero_inv = token_tags_all = combined_indices_static = None
    video_rows_cat = None
    step_t_floats = step_t_tensors = deltas_f32 = None
    scratch = config.scope.get()
    try:
        dp_rank = dist.get_rank(pipe._vae_group) if use_dp_local else 0
        noise_indices = (2 * dp_rank, 2 * dp_rank + 1) if use_dp_local else tuple(range(bsz))
        video_rows_local = []
        _ph, _pw = latent_h // 2, latent_w // 2
        for idx_n in noise_indices:
            check_request_cancellation()
            fut = _async_noise_futs.get(idx_n) if _async_noise_futs is not None else None
            if fut is not None:
                n_cpu = fut.result()
                n_dev = n_cpu.to(dev, non_blocking=True) if n_cpu.device != dev else n_cpu
                video_rows_local.append(
                    n_dev.reshape(m._LATENT_CHANNELS, _ph, 2, _pw, 2)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(_ph * _pw, m._LATENT_CHANNELS * 4)
                    .contiguous()
                )
            else:
                gen = torch.Generator(device=parsed["generator_device"]).manual_seed(int(items[idx_n]["seed"]))
                video_rows_local.append(_noise_rows_npu(m, pipe, gen, latent_h, latent_w, dev))

        (
            base_kwargs,
            x_base,
            img_pos_all,
            batch_slices,
            zero_inv,
            token_tags_all,
            combined_indices_static,
        ) = _build_static_batched_kwargs_packed(
            packed_items, pipe.transformer, dev, alloc_x_base=not use_fast_embed
        )
        del packed_items, packed_list

        video_rows_cat = torch.cat(video_rows_local, dim=0).contiguous()
        del video_rows_local

        sigmas = m.minimax_h3_image_run_sigmas(pipe.pdd_sigmas)
        step_key = (str(dev), tuple(float(x) for x in sigmas), int(num_steps))
        step_cache = getattr(pipe, "_h3_step_tensor_cache", None)
        if step_cache is None or step_cache[0] != step_key:
            step_t_floats = [float(1.0 - sigmas[s]) for s in range(num_steps)]
            step_t_tensors = [torch.tensor([tv], dtype=torch.float32, device=dev) for tv in step_t_floats]
            deltas_f32 = (
                torch.tensor(sigmas[:-1], dtype=torch.float32) - torch.tensor(sigmas[1:], dtype=torch.float32)
            ).tolist()
            step_cache = (step_key, step_t_floats, step_t_tensors, deltas_f32)
            pipe._h3_step_tensor_cache = step_cache
        _, step_t_floats, step_t_tensors, deltas_f32 = step_cache

        if scratch is not None:
            scratch["batch_slices"] = batch_slices
            scratch["static_combined_indices"] = (zero_inv, token_tags_all, combined_indices_static)
            if use_fast_embed:
                scratch["fast_embed_spec"] = {
                    "bsz": bsz,
                    "hr": seq_len_shared,
                    "text_lens": tuple(text_lens),
                    "v_rows": v_rows,
                    "local_only": use_dp_local,
                    "rank": dp_rank,
                    "video_rows": video_rows_cat,
                }
            if use_dp_local:
                scratch["dp_local_only"] = True
                scratch["dp_video_rows_per_img"] = v_rows
                scratch["dp_video_spans"] = tuple((int(tl), int(tl) + v_rows) for tl in text_lens)
        if trace_stage:
            ev_s2.record(torch.npu.current_stream(dev))
    except BaseException as exc:  # noqa: BLE001
        pre_dit_ok = 0
        pre_dit_exc = exc

    try:
        if supported_gloo:
            if not bool(_vote([int(pre_dit_ok)], cpu_group)[0]):
                if pre_dit_exc is not None:
                    raise pre_dit_exc
                raise RuntimeError("Coalesced pipeline peer failed during pre-DiT noise/kwargs/cat prep")
        elif pre_dit_exc is not None:
            raise pre_dit_exc

        post_step_ok = 1
        post_step_exc: BaseException | None = None
        with pipe._resident_dit_layers_on_device(), pipe.progress_bar(total=num_steps) as progress_bar:
            for step in range(num_steps):
                step_ok = 1
                step_exc: BaseException | None = None
                kwargs = None
                try:
                    if not post_step_ok:
                        raise post_step_exc if post_step_exc is not None else RuntimeError("Prior DiT step update failed")
                    check_request_cancellation()
                    if scratch is not None:
                        scratch["host_timestep_ref"] = (step_t_tensors[step], (step_t_floats[step],))
                    if use_fast_embed:
                        x_in = x_base
                    else:
                        x_in = x_base.clone()
                        x_in[0].index_copy_(0, img_pos_all, video_rows_cat)
                    kwargs = {
                        **base_kwargs,
                        "x": x_in,
                        "unique_timesteps": step_t_tensors[step],
                    }
                except BaseException as exc:  # noqa: BLE001
                    step_ok = 0
                    step_exc = exc
                    kwargs = None
                if supported_gloo:
                    if not bool(_vote([int(step_ok)], cpu_group)[0]):
                        if step_exc is not None:
                            raise step_exc
                        raise RuntimeError(f"Coalesced pipeline peer failed before DiT step {step}")
                elif step_exc is not None:
                    raise step_exc
                velocity_all, _ = pipe.transformer(pdd_step=step, **kwargs)
                try:
                    vel_f32 = velocity_all if velocity_all.dtype == torch.float32 else velocity_all.float()
                    if use_dp_local:
                        consumed = bool(scratch.pop("dp_final_local_consumed", False)) if scratch is not None else False
                        if not (consumed and vel_f32.shape == video_rows_cat.shape):
                            raise RuntimeError(
                                f"B=4 DP zero-AG invariant violated on step {step}: "
                                f"consumed={consumed}, vel_shape={tuple(vel_f32.shape)}, expected={tuple(video_rows_cat.shape)}"
                            )
                        video_rows_cat.add_(vel_f32, alpha=deltas_f32[step])
                    else:
                        video_rows_cat.add_(vel_f32, alpha=deltas_f32[step])
                    progress_bar.update()
                except BaseException as exc:  # noqa: BLE001
                    post_step_ok = 0
                    post_step_exc = exc
    finally:
        if scratch is not None:
            scratch.pop("batch_slices", None)
            scratch.pop("static_combined_indices", None)
            scratch.pop("fast_embed_spec", None)
            scratch.pop("dp_local_only", None)
            scratch.pop("dp_local_hidden", None)
            scratch.pop("dp_video_rows_per_img", None)
            scratch.pop("dp_video_spans", None)
            scratch.pop("dp_final_local_consumed", None)
            scratch.pop("host_timestep_ref", None)
            scratch.pop("dp_wave_ws", None)
            scratch.pop("sp3_wave_ws", None)

    del base_kwargs, x_base, img_pos_all, zero_inv, token_tags_all, combined_indices_static

    video_rows_list = None
    if post_step_ok:
        try:
            if use_dp_local:
                video_rows_list = [video_rows_cat[:v_rows], video_rows_cat[v_rows : 2 * v_rows]]
            else:
                video_rows_list = [video_rows_cat[i * v_rows : (i + 1) * v_rows] for i in range(bsz)]
            if trace_stage:
                ev_s3.record(torch.npu.current_stream(dev))
        except BaseException as exc:  # noqa: BLE001
            post_step_ok = 0
            post_step_exc = exc
            video_rows_list = None
    if supported_gloo:
        if not bool(_vote([int(post_step_ok)], cpu_group)[0]):
            if post_step_exc is not None:
                raise post_step_exc
            raise RuntimeError("Coalesced pipeline peer failed during post-DiT velocity update/slicing")
    elif not post_step_ok:
        raise post_step_exc if post_step_exc is not None else RuntimeError("Post-DiT velocity update/slicing failed")
    req_extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
    overlap_out = _decode_coalesced_overlap(
        m,
        pipe,
        video_rows_list,
        latent_h,
        latent_w,
        parsed,
        minimax_h3_unpatchify_video_tokens,
        check_request_cancellation,
        bsz=bsz,
        dp_owned_split=use_dp_local,
        early_sock=req_extra.get(EARLY_SOCK_KEY),
        early_wave=req_extra.get(EARLY_WAVE_KEY),
    )
    if overlap_out is not None:
        if trace_stage:
            ev_s4.record(torch.npu.current_stream(dev))
            ev_s4.synchronize()
            t_wall_ms = (time.perf_counter() - t_s0) * 1000.0
            tr_rank = dist.get_rank(pipe._vae_group) if dist.is_initialized() and pipe._vae_group is not None else dp_rank
            _safe_log(
                f"[STAGE_TRACE] rank={tr_rank} bsz={bsz} hr={seq_len_shared} dp_local={int(use_dp_local)} "
                f"qwen={ev_s0.elapsed_time(ev_s1):.1f}ms prep={ev_s1.elapsed_time(ev_s2):.1f}ms "
                f"dit6={ev_s2.elapsed_time(ev_s3):.1f}ms vae={ev_s3.elapsed_time(ev_s4):.1f}ms "
                f"npu_tot={ev_s0.elapsed_time(ev_s4):.1f}ms wall={t_wall_ms:.1f}ms"
            )
        return DiffusionOutput(output=overlap_out)

    # P0-R2 FIX: Symmetric outer fallback consensus (DP all_gather alloc, pair decode, and joint decode).
    if use_dp_local:
        ag_ok = 1
        ag_exc: BaseException | None = None
        full_rows = None
        send_rows = None
        try:
            full_rows = video_rows_cat.new_empty((bsz * v_rows, video_rows_cat.shape[-1]))
            send_rows = video_rows_cat.contiguous()
        except BaseException as exc:  # noqa: BLE001
            ag_ok = 0
            ag_exc = exc
            full_rows = send_rows = None
        if supported_gloo:
            if not bool(_vote([int(ag_ok)], cpu_group)[0]):
                del full_rows, send_rows
                if ag_exc is not None:
                    raise ag_exc
                raise RuntimeError("DP fallback peer failed allocating AllGather video rows")
        elif ag_exc is not None:
            del full_rows, send_rows
            raise ag_exc
        dist.all_gather_into_tensor(full_rows, send_rows, group=pipe._vae_group)
        del send_rows
        video_rows_list = [full_rows[i * v_rows : (i + 1) * v_rows] for i in range(bsz)]

    # Pinned-ring holds _PINNED_RING_SLOTS frames; torch.cat copies out into a fresh CPU tensor below.
    clone_cpu = bsz > _PINNED_RING_SLOTS
    pixels_out = []
    idx_v = 0
    use_dp_vae = False
    if bsz >= 2 and supported_gloo:
        fb_dp_ok = 1
        fb_dp_exc: BaseException | None = None
        can_dp_local = False
        try:
            can_dp_local = bool(_can_dp_vae(pipe, canvas_w, canvas_h))
        except BaseException as exc:  # noqa: BLE001
            fb_dp_ok = 0
            fb_dp_exc = exc
            can_dp_local = False
        v_fb_dp = _vote([int(can_dp_local), int(fb_dp_ok)], cpu_group)
        if not v_fb_dp[1]:
            if fb_dp_exc is not None:
                raise fb_dp_exc
            raise RuntimeError("DP VAE peer failed during fallback eligibility check")
        use_dp_vae = bool(v_fb_dp[0])
    vae_grp = getattr(pipe, "_vae_group", None)
    joint_is_tp2 = (
        vae_grp is not None
        and dist.is_initialized()
        and dist.get_world_size(vae_grp) > 1
    )
    fb_prev_ok = 1
    fb_prev_exc: BaseException | None = None
    while idx_v < bsz:
        if use_dp_vae and idx_v + 1 < bsz:
            post_errs: list[BaseException] = []
            h0, h1 = _decode_pair_dp(
                m,
                pipe,
                video_rows_list[idx_v],
                video_rows_list[idx_v + 1],
                latent_h,
                latent_w,
                canvas_w,
                canvas_h,
                parsed["width"],
                parsed["height"],
                minimax_h3_unpatchify_video_tokens,
                clone_cpu=clone_cpu,
                check_cancel=check_request_cancellation,
                pre_exc=None if fb_prev_ok else (fb_prev_exc or RuntimeError("Prior fallback step failed")),
                cpu_group=cpu_group if supported_gloo else None,
                post_err_out=post_errs if supported_gloo else None,
            )
            if post_errs:
                fb_prev_ok = 0
                fb_prev_exc = post_errs[0]
            else:
                pixels_out.extend((h0, h1))
            idx_v += 2
            continue
        pre_ok = 1
        pre_exc: BaseException | None = None
        latent = None
        try:
            if not fb_prev_ok:
                raise fb_prev_exc if fb_prev_exc is not None else RuntimeError("Prior fallback step failed")
            check_request_cancellation()
            vr = video_rows_list[idx_v]
            latent = minimax_h3_unpatchify_video_tokens(
                vr.float(), latent_shape=(1, latent_h // 2, latent_w // 2, m._LATENT_CHANNELS), patch_size=m._PATCH
            )
        except BaseException as exc:  # noqa: BLE001
            pre_ok = 0
            pre_exc = exc
            latent = None
        if joint_is_tp2 and supported_gloo:
            if not bool(_vote([int(pre_ok)], cpu_group)[0]):
                del latent
                if pre_exc is not None:
                    raise pre_exc
                raise RuntimeError("DP VAE peer failed/cancelled before fallback TP2 joint decode")
        elif pre_exc is not None:
            del latent
            raise pre_exc
        px = pipe.vae.decode_latent(latent, group=pipe._vae_group, use_cuda_graph=pipe._vae_cuda_graph)
        del latent
        try:
            px = m.minimax_h3_quantize_image(px)
            if (canvas_w, canvas_h) != (parsed["width"], parsed["height"]):
                px = m.minimax_h3_resize_image_output(px, parsed["width"], parsed["height"])
            px_hwc = px.permute(0, 2, 3, 1).contiguous().cpu()
            if clone_cpu:
                px_hwc = px_hwc.clone()
            pixels_out.append(px_hwc)
        except BaseException as exc:  # noqa: BLE001
            if supported_gloo and (use_dp_vae or joint_is_tp2):
                fb_prev_ok = 0
                fb_prev_exc = exc
            else:
                raise
        idx_v += 1
    out_cat = None
    if fb_prev_ok:
        try:
            out_cat = torch.cat(pixels_out, dim=0)
        except BaseException as exc:  # noqa: BLE001
            fb_prev_ok = 0
            fb_prev_exc = exc
            out_cat = None
    if supported_gloo and (use_dp_vae or joint_is_tp2):
        if not bool(_vote([int(fb_prev_ok)], cpu_group)[0]):
            if fb_prev_exc is not None:
                raise fb_prev_exc
            raise RuntimeError("DP VAE peer failed during fallback output assembly")
    elif not fb_prev_ok:
        raise fb_prev_exc if fb_prev_exc is not None else RuntimeError("Fallback output assembly failed")
    return DiffusionOutput(output=out_cat)


if "vllm_omni" in sys.modules:
    _ensure_ipc_zerocopy()
