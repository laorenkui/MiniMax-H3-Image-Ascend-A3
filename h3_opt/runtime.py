"""Post-exec import hooks. Nothing in the discovery path imports torch or vLLM."""

import importlib
import os
import sys
from contextlib import contextmanager
from functools import wraps

from . import config

H3 = "vllm_omni.diffusion.models.minimax_h3."
LAYERS = "vllm_omni.diffusion.layers."
API = "vllm_omni.entrypoints.openai."
TARGETS = {
    "vllm_omni.diffusion.model_loader.diffusers_loader": ("hbm_saver.loader",),
    H3 + "adaln_cache": ("hbm_saver.cache",),
    H3 + "minimax_h3_blocks": ("hbm_saver.blocks",),
    H3 + "minimax_h3_transformer": (
        "hbm_saver.transformer",
        "dit_sync_and_refiner.transformer",
        "dit_attention_and_graph.transformer",
        "dit_bf16_nz.transformer",
    ),
    H3 + "encoder": ("hbm_saver.encoder", "qwen_turbo.encoder"),
    H3 + "image_vae": ("hbm_saver.vae", "vae_turbo.install"),
    H3 + "denoise_loop": ("dit_sync_and_refiner.branch",),
    H3 + "pipeline_minimax_h3_image": ("runtime.pipeline", "vae_turbo.pipeline_outputs"),
    "vllm_omni.diffusion.cache.exact_projection_cache": ("dit_sync_and_refiner.projections",),
    LAYERS + "indexed_modulation": ("npu_triton_kernels.modulation",),
    LAYERS + "fused_qk_norm_rope": ("npu_triton_kernels.rope",),
    "vllm_omni.diffusion.attention.backends.flash_attn": ("dit_attention_and_graph.attention",),
    API + "image_api_utils": ("api_fast_png.media",),
    API + "diffusion": ("runtime.api_dispatch",),
    API + "api_server": ("api_fast_png.server",),
}


class Patches:
    """Validate each install group before committing any of its edits."""

    def __init__(self):
        self.edits = []

    def wrap(self, obj, name, factory):
        orig = getattr(obj, name)
        self.edits.append((obj, name, wraps(orig)(factory(orig))))

    def prop(self, obj, name, factory):
        orig = getattr(obj, name)
        self.edits.append((obj, name, property(wraps(orig.fget)(factory(orig.fget)))))

    def commit(self):
        for obj, name, value in self.edits:
            setattr(obj, name, value)
            config.log(f"hook {getattr(obj, '__qualname__', obj.__name__)}.{name}")


def _apply(module):
    from .contracts import validate_live

    try:
        validate_live(module)
    except Exception as error:
        config.log(f"ABI mismatch, keeping original {module.__name__}: {error!r}")
        if config.STRICT:
            raise
        return
    for target in TARGETS[module.__name__]:
        component, method = target.split(".")
        try:
            patches = Patches()
            getattr(importlib.import_module("h3_opt." + component), method)(module, patches)
            patches.commit()
            _installed.add(target)
        except Exception as error:
            config.log(f"disabled {target} for {module.__name__}: {error!r}")
            if config.STRICT:
                raise


_installed = set()


class Loader:
    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        _apply(module)


class Finder:
    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        # Delegate to the normal path finder and editable-install finders too.
        # Never recursively ask importlib to find the same module.
        for finder in tuple(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if hasattr(spec.loader, "exec_module"):
                    spec.loader = Loader(spec.loader)
                return spec
        return None


def install():
    if not (config.BOOT.opt_level or config.CTRL or any(getattr(config.BOOT, k) for k in config.INIT)):
        return
    if any(isinstance(finder, Finder) for finder in sys.meta_path):
        return
    if config.CTRL and "_H3_CTRL_SESSION" not in os.environ:
        # Inherited by the API and spawned workers. Only the server's control
        # file may select experimental paths via request-carried extra_args.
        os.environ["_H3_CTRL_SESSION"] = os.urandom(32).hex()
    sys.meta_path.insert(0, Finder())
    config.log(f"eb8b991 import hooks armed {config.BOOT}")
    for name in TARGETS:
        if name in sys.modules:
            _apply(sys.modules[name])


@contextmanager
def request_scope(cfg, **entries):
    settings = config._request.set(cfg)
    scratch = config.scope.set(entries)
    try:
        yield
    finally:
        config.scope.reset(scratch)
        config._request.reset(settings)


def scratch_tensor(name, like, shape, dtype):
    """Borrow contiguous storage on this request's inference stream."""
    scratch = config.scope.get()
    out = scratch.get(name) if scratch is not None else None
    if out is None or out.shape != shape or out.dtype != dtype or out.device != like.device:
        out = like.new_empty(shape, dtype=dtype)
        if scratch is not None:
            scratch[name] = out
    return out


def api_dispatch(m, p):
    if not (config.CTRL or config.BOOT.dit_batch > 1):
        return
    from copy import copy

    from .dit_batcher import _COALESCER, _coalesce_key, _extract_t2i_prompt

    def wrap(orig):
        async def generate(engine_client, gen_params, stage_configs, **kwargs):
            if str(kwargs.get("request_id", "")).startswith("img_gen-"):
                cfg = config.reload_from_ctrl_file() if config.CTRL else config.BOOT
                cfg_pkt = None
                if config.CTRL:
                    config.api_snapshot.set(cfg)
                    cfg_pkt = config.snapshot_packet(cfg)
                    gen_params = copy(gen_params)
                    gen_params.extra_args = {
                        **(gen_params.extra_args or {}),
                        config.PACKET: cfg_pkt,
                    }
                if cfg.dit_batch > 1:
                    prompt_text = _extract_t2i_prompt(kwargs.get("prompt"))
                    key = _coalesce_key(engine_client, gen_params, cfg_pkt) if prompt_text is not None else None
                    if key is not None:
                        seed = int(getattr(gen_params, "seed", 0) or 0)
                        api_cap = max(
                            1,
                            min(cfg.dit_batch, int(os.environ.get("H3_API_BATCH_CAP", str(cfg.dit_batch)))),
                        )
                        return await _COALESCER.submit(
                            orig,
                            key,
                            api_cap,
                            cfg.dit_batch_wait_ms,
                            prompt_text,
                            seed,
                            engine_client,
                            gen_params,
                            stage_configs,
                            kwargs,
                        )
            return await orig(engine_client, gen_params, stage_configs, **kwargs)

        return generate

    p.wrap(m, "_generate_with_async_omni", wrap)


def _worker_config(request):
    if not config.CTRL:
        return config.BOOT
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    if not dist.is_initialized():
        return config.reload_from_ctrl_file()
    group = get_tp_group().cpu_group
    # Only one file read decides every collective on this TP group.
    packet = [None]
    if dist.get_rank(group) == 0:
        try:
            extra = getattr(request.sampling_params, "extra_args", None) or {}
            packet[0] = config.unpack_snapshot(extra.get(config.PACKET)) or config.reload_from_ctrl_file()
        except (ValueError, OSError, TypeError, KeyError) as error:
            packet[0] = {"error": str(error)}
    dist.broadcast_object_list(packet, src=dist.get_global_rank(group, 0), group=group)
    if isinstance(packet[0], dict):
        raise ValueError(packet[0]["error"])  # noqa: TRY004 - propagate rank-zero validation failure
    return packet[0]


def _worker_coalesced_items(request):
    """Broadcast any coalesced partner prompts from rank 0 so TP ranks agree identically."""
    from .dit_batcher import COALESCED_KEY

    extra = getattr(request.sampling_params, "extra_args", None) or {}
    local_items = extra.get(COALESCED_KEY)
    if local_items is not None and not isinstance(local_items, list):
        local_items = None
    try:
        import torch.distributed as dist
        from vllm.distributed import get_tp_group
    except ImportError:
        return local_items
    if not dist.is_initialized():
        return local_items
    group = getattr(get_tp_group(), "cpu_group", None)
    if group is None:
        return local_items
    packet = [local_items if dist.get_rank(group) == 0 else None]
    dist.broadcast_object_list(packet, src=dist.get_global_rank(group, 0), group=group)
    return packet[0]


def pipeline(m, p):
    from .dit_attention_and_graph import attention_environment
    from .dit_batcher import (
        DEFAULT_4K_EAGER_HR,
        DEFAULT_4K_GRAPH_HR,
        prewarm_d2h_pool,
        run_coalesced_pipeline,
    )
    from .dit_sp_mod import prewarm_superpipe_graph
    from .hbm_saver import prime

    def wrap(orig):
        def forward(self, request):
            cfg = _worker_config(request)
            coalesced = None
            is_dummy = bool(callable(getattr(request, "is_dummy_run", None)) and request.is_dummy_run())
            if cfg.dit_batch > 1 and not is_dummy:
                coalesced = _worker_coalesced_items(request)
            with request_scope(cfg, pipeline=self), attention_environment(cfg.fa_mode):
                if config.BOOT.adaln_prime:
                    prime(self)
                cache = self.transformer.adaln_cache
                before = (
                    cache.hits,
                    cache.misses,
                    getattr(cache, "_h3_transfers", 0),
                    getattr(cache, "_h3_gloo_votes", 0),
                )
                try:
                    if coalesced:
                        result = run_coalesced_pipeline(m, self, request, coalesced)
                        if result is not None:
                            return result
                    out = orig(self, request)
                    if (
                        is_dummy
                        and cfg.dit_superpipe >= 2
                        and cfg.dit_batch >= 2
                        and getattr(self.transformer, "_h3_packing_ready", False)
                    ):
                        target_hr = DEFAULT_4K_EAGER_HR if cfg.dit_superpipe < 3 else DEFAULT_4K_GRAPH_HR
                        prewarm_superpipe_graph(self.transformer, hr=target_hr)
                        prewarm_d2h_pool(getattr(self, "device", None))
                    return out
                finally:
                    if getattr(cache, "_h3_host", False):
                        config.log(
                            f"rank={self._dit_rank} AdaLN hits={cache.hits - before[0]} "
                            f"misses={cache.misses - before[1]} "
                            f"staged_shards={getattr(cache, '_h3_transfers', 0) - before[2]} "
                            f"adaln_gloo_votes={getattr(cache, '_h3_gloo_votes', 0) - before[3]} "
                            f"refiner_hits={config.scope.get().get('refiner_hits', 0)}"
                        )

        return forward

    p.wrap(m.MiniMaxH3ImagePipeline, "forward", wrap)
    if config.BOOT.adaln_prime:
        from .hbm_saver import prime_on_load

        p.wrap(m.MiniMaxH3ImagePipeline, "load_weights", prime_on_load)
