"""Keep official FP32/BF16 masters on the host, with TP-aware cache misses."""

import ctypes
import os
import weakref
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from types import MethodType

from . import config

_construct_adaln = ContextVar("h3_construct_adaln", default=0)
_construct_vision = ContextVar("h3_construct_vision", default=False)
_construct_embed_cpu = ContextVar("h3_construct_embed_cpu", default=False)
_allow_move = ContextVar("h3_allow_move", default=False)
_MADV_DONTNEED = 4


def _find_ro_file_vma(addr: int, nbytes: int, *, allow_rw_private: bool = True):
    """Return (path, file_offset, addr, nbytes) iff [addr, addr+nbytes) lies in a clean file-backed VMA."""
    if os.name != "posix" or addr <= 0 or nbytes <= 0:
        return None
    end_req = addr + nbytes
    allowed_perms = ("r--p", "r--s", "rw-p") if allow_rw_private else ("r--p", "r--s")
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) < 6:
                    continue
                bounds, perms, off_hex, _dev, inode_s, path = parts
                if perms not in allowed_perms or inode_s == "0":
                    continue
                path = path.strip()
                if not path.startswith("/") or path.endswith(" (deleted)"):
                    continue
                if perms == "rw-p" and not path.endswith(".safetensors"):
                    continue
                lo_s, hi_s = bounds.split("-", 1)
                lo, hi = int(lo_s, 16), int(hi_s, 16)
                if lo <= addr and end_req <= hi:
                    return (path, int(off_hex, 16) + (addr - lo), addr, nbytes)
    except OSError:
        return None
    return None


def _release_mmap_pages(projections):
    """Drop clean read-only file-backed page-cache mappings after AdaLN priming (100% reloadable on miss)."""
    if os.name != "posix":
        return 0, 0
    try:
        page_sz = os.sysconf("SC_PAGESIZE")
        libc = ctypes.CDLL("libc.so.6")
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
    except (OSError, AttributeError, ValueError):
        return 0, 0
    released = 0
    freed_bytes = 0
    fadvise_spans: dict[str, list[tuple[int, int]]] = {}
    for proj in projections:
        linear = getattr(proj, "linear", None)
        if linear is None or not getattr(linear, "_h3_host_adaln", False):
            continue
        if getattr(linear, "_h3_mmap_vma", None) is None:
            continue
        w = getattr(linear, "weight", None)
        if w is None or w.device.type != "cpu":
            continue
        addr = int(w.data_ptr())
        nbytes = int(w.numel() * w.element_size())
        saved_vma = getattr(linear, "_h3_mmap_vma", None)
        # Only MADV_DONTNEED untouched read-only .safetensors mmap views whose VMA still matches _h3_mmap_vma.
        vma = _find_ro_file_vma(addr, nbytes, allow_rw_private=True)
        if vma is None or vma != saved_vma:
            continue
        path, file_off, _, _ = vma
        p_start = (addr + page_sz - 1) & ~(page_sz - 1)
        p_end = (addr + nbytes) & ~(page_sz - 1)
        if p_end > p_start:
            if libc.madvise(ctypes.c_void_p(p_start), ctypes.c_size_t(p_end - p_start), _MADV_DONTNEED) == 0:
                released += 1
                freed_bytes += p_end - p_start
            fadvise_spans.setdefault(path, []).append((file_off, nbytes))
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if callable(fadvise) and dontneed is not None:
        for path, spans in fadvise_spans.items():
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                for off, length in spans:
                    try:
                        fadvise(fd, off, length, dontneed)
                    except OSError:
                        pass
            finally:
                os.close(fd)
    return released, freed_bytes


def _host_transform(fn):
    # nn.Module.to() closes over both device and dtype. Probe with zero elements
    # so a parent .to(npu) never uploads the real host-resident shard.
    targets = {}

    def convert(tensor):
        key = (tensor.device, tensor.dtype)
        if key not in targets:
            targets[key] = fn(tensor.new_empty(0))
        target = targets[key]
        if target.device.type == "npu":
            return tensor.to(device="cpu", dtype=target.dtype)
        return fn(tensor)

    return convert


def _keep_child(child):
    apply = child._apply

    def guarded(self, fn, recurse=True):
        return apply(fn if _allow_move.get() else _host_transform(fn), recurse=recurse)

    child._apply = MethodType(guarded, child)


def _track_linear_format(linear):
    # CPU cannot represent an Ascend NZ format. Remember the native
    # descriptor before returning the processed shard to CPU on its first miss.
    import torch_npu

    get_format = getattr(torch_npu, "get_npu_format", None)
    if get_format is None:
        return
    apply = linear._apply
    linear._h3_formats = {}

    def move(self, fn, recurse=True):
        formats = {name: get_format(t) for name, t in self.named_parameters() if t.device.type == "npu"}
        result = apply(fn, recurse=recurse)
        for name, t in self.named_parameters():
            if name in formats and t.device.type == "cpu":
                self._h3_formats[name] = formats[name]
        return result

    linear._apply = MethodType(move, linear)


def loader(m, p):
    if os.environ.get("H3_LAZY_SHARDS", "0") == "1":
        from .fast_loader import install as install_fast_loader

        install_fast_loader(m, p)

    def defer(orig):
        def process(self, model, target_device, *, preprocessed_module_names=frozenset()):
            if target_device.type != "npu" or not (
                config.BOOT.adaln_offload or config.BOOT.adaln_offload_layers
            ):
                return orig(self, model, target_device, preprocessed_module_names=preprocessed_module_names)
            # eb8b991 honors this flag before module.to(target_device).
            # Set it only during the loader pass. Native processing will see
            # the flag's original value when the first projection is computed.
            marked = []
            try:
                for name, linear in model.named_modules():
                    if (
                        getattr(linear, "_h3_host_adaln", False)
                        and name not in preprocessed_module_names
                        and isinstance(linear.quant_method, m.QuantizeMethodBase)
                        and not getattr(linear, "_already_called_process_weights_after_loading", False)
                    ):
                        marked.append((linear, "_already_called_process_weights_after_loading" in vars(linear)))
                        linear._already_called_process_weights_after_loading = True
                result = orig(self, model, target_device, preprocessed_module_names=preprocessed_module_names)
                for linear, _ in marked:
                    linear._h3_pending_postload = True
            finally:
                for linear, had_flag in marked:
                    if had_flag:
                        linear._already_called_process_weights_after_loading = False
                    else:
                        del linear._already_called_process_weights_after_loading
            if config.BOOT.adaln_prime and getattr(model, "_h3_prime_pending", False):
                prime(model)
            return result

        return process

    p.wrap(m.DiffusersPipelineLoader, "_process_weights_after_loading", defer)


def _refresh_processed_entry(cache, name, linear, embedding):
    # process_weights_after_loading and Module.to may replace a Parameter.
    # The first result was computed with the processed weights. Attach their
    # final host identity to that very entry, including with Gloo voting off.
    key = cache._key, name, cache._numerical_settings(embedding.device.type)
    entry = cache._entries.get(key)
    if entry is None:
        return
    try:
        if not cache._has_forward_hooks(linear):
            signature = cache._signature(linear)
            cache._entries[key] = (signature, entry[1], entry[2])
            return
    except RuntimeError:
        pass  # Inference-only parameters without version counters cannot be reused.
    cache._bytes -= cache._entries.pop(key)[2]


@contextmanager
def _on_device(children, device):
    token = _allow_move.set(True)
    try:
        for child in children:
            child.to(device)
        yield
    finally:
        try:
            for child in children:
                child.to("cpu")
        finally:
            _allow_move.reset(token)


def cache(m, p):
    def wrap(orig):
        def init(self, *, max_bytes=256 * 1024**2, offload_weights=False):
            budget = _construct_adaln.get()
            enabled = bool(max_bytes and budget)
            # Keep shared offload_weights untouched; blocks.construct enables it
            # strictly around each selected layer's MiniMaxH3AdalnProj.__init__.
            orig(self, max_bytes=max_bytes, offload_weights=offload_weights)
            self._h3_host = enabled
            self._h3_host_remaining = int(budget) if enabled else 0

        return init

    p.wrap(m.MiniMaxH3RuntimeAdalnCache, "__init__", wrap)


def transformer(m, p):
    def wrap(orig):
        def init(self, od_config, quant_config=None, **kwargs):
            offload = m.resolve_offload(od_config)
            from .runtime import _installed

            budget = 51 if config.BOOT.adaln_offload else config.BOOT.adaln_offload_layers
            enabled = (
                budget > 0
                and "hbm_saver.blocks" in _installed
                and m.current_omni_platform.is_npu()
                and quant_config is None
                and not getattr(od_config.parallel_config, "use_hsdp", False)
                and not (offload.strategy is not m.OffloadStrategy.NONE and offload.offloads(m.DIT_COMPONENT))
            )
            token = _construct_adaln.set(budget if enabled else 0)
            try:
                orig(self, od_config, quant_config, **kwargs)
            finally:
                _construct_adaln.reset(token)
            cache = self.adaln_cache
            projections = [block.adaln_proj for block in self.blocks] + [self.final_layer.adaln_proj]
            cache._h3_model = weakref.ref(self)
            cache._h3_leaves = {proj._cache_name: proj for proj in projections}
            if getattr(cache, "_h3_host", False):
                host_projs = [proj for proj in projections if getattr(proj, "_h3_host_shard", False)]
                params = [t for proj in host_projs for t in proj.linear.parameters()]
                if any(t.device.type != "cpu" for t in params):
                    raise RuntimeError("AdaLN CPU construction failed")
                size = sum(t.numel() * t.element_size() for t in params)
                config.log(
                    f"{len(host_projs)}/{len(projections)} host AdaLN shards, "
                    f"{size / 2**30:.3f} GiB on this rank"
                )

        return init

    p.wrap(m.MiniMaxH3DiTModel, "__init__", wrap)


def blocks(m, p):
    import torch

    cls = m.MiniMaxH3AdalnProj

    def construct(orig):
        def init(self, *args, **kwargs):
            cache = kwargs.get("adaln_cache")
            take = getattr(cache, "_h3_host_remaining", 0) > 0
            if not take:
                orig(self, *args, **kwargs)
                self._h3_host_shard = False
                return
            old = cache.offload_weights
            cache.offload_weights = True
            try:
                # Even if the loader is called under inference_mode, keep version
                # counters on the CPU masters, which the native cache requires.
                with torch.inference_mode(False), torch.no_grad():
                    orig(self, *args, **kwargs)
                    self._h3_host_shard = True
                    self.linear._h3_host_adaln = True
                    self.linear._h3_mmap_vma = None
                    _track_linear_format(self.linear)
                    w_param = getattr(self.linear, "weight", None)
                    orig_loader = getattr(w_param, "weight_loader", None)
                    if w_param is not None and callable(orig_loader):
                        linear_ref = self.linear

                        def _mmap_loader(param, loaded_weight, _orig=orig_loader, _lin=linear_ref):
                            if (
                                os.name == "posix"
                                and os.environ.get("H3_ADALN_MMAP", "1") != "0"
                                and loaded_weight.device.type == "cpu"
                                and param.device.type == "cpu"
                                and loaded_weight.dtype == param.dtype
                                and loaded_weight.ndim == 2
                                and param.ndim == 2
                                and getattr(param, "output_dim", 0) == 0
                            ):
                                tp_rank = int(getattr(_lin, "tp_rank", 0))
                                shard_size = int(param.shape[0])
                                start_idx = tp_rank * shard_size
                                if (
                                    loaded_weight.shape[1] == param.shape[1]
                                    and start_idx + shard_size <= loaded_weight.shape[0]
                                ):
                                    shard = loaded_weight.narrow(0, start_idx, shard_size)
                                    if shard.is_contiguous():
                                        addr = int(shard.data_ptr())
                                        nbytes = int(shard.numel() * shard.element_size())
                                        vma = _find_ro_file_vma(addr, nbytes)
                                        if vma is not None:
                                            with torch.inference_mode(False), torch.no_grad():
                                                if shard.is_inference():
                                                    buf = (ctypes.c_uint8 * nbytes).from_address(addr)
                                                    view = (
                                                        torch.frombuffer(buf, dtype=torch.uint8)
                                                        .view(shard.dtype)
                                                        .view(shard.shape)
                                                    )
                                                    param.data = view
                                                    _lin._h3_mmap_keepalive = shard
                                                else:
                                                    param.data = shard
                                            _lin._h3_mmap_vma = vma
                                            return
                            if os.environ.get("H3_LAZY_SHARDS", "0") == "1":
                                raise RuntimeError("H3 AdaLN mmap fallback blocked under H3_LAZY_SHARDS=1")
                            _orig(param, loaded_weight)

                        w_param.weight_loader = _mmap_loader
            finally:
                cache.offload_weights = old
            cache._h3_host_remaining -= 1

        return init

    def apply(orig):
        def move(self, fn, recurse=True):
            if getattr(self, "_h3_host_shard", False):
                return orig(self, _host_transform(fn), recurse=recurse)
            return orig(self, fn, recurse=recurse)

        return move

    def prepare(orig):
        def validate(self, device):
            if not getattr(self, "_h3_host_shard", False):
                return orig(self, device)
            if device.type != "npu" or torch.is_grad_enabled() or torch.compiler.is_compiling():
                raise RuntimeError("H3 host AdaLN requires eager NPU inference")
            if not isinstance(self.linear, m.ColumnParallelLinear) or not self.linear.gather_output:
                raise RuntimeError("Unsupported H3 AdaLN parallel projection")

        return validate

    def project(orig):
        def forward(self, t_emb):
            if not getattr(self, "_h3_host_shard", False):
                return orig(self, t_emb)
            linear, cache = self.linear, self._adaln_cache
            postprocessed = False

            def compute():
                nonlocal postprocessed
                self._prepare_weight_stager(t_emb.device)
                # The original ColumnParallelLinear still applies its linear
                # method, bias, TP gather and return_bias contract.
                x = torch.nn.functional.silu(t_emb).to(torch.bfloat16)
                cache._h3_transfers = getattr(cache, "_h3_transfers", 0) + 1
                if getattr(linear, "_h3_pending_postload", False):
                    # Use Module.to and the real registered layer, just like
                    # DiffusersPipelineLoader. Retain normal version counters
                    # if the loader creates a new weight under inference_mode.
                    mmap_vma = getattr(linear, "_h3_mmap_vma", None)
                    mmap_data = (
                        linear.weight.data
                        if (mmap_vma is not None and linear.weight is not None and linear.weight.device.type == "cpu")
                        else None
                    )
                    try:
                        with torch.inference_mode(False), torch.no_grad():
                            linear.to(t_emb.device)
                            linear.quant_method.process_weights_after_loading(linear)
                            linear._h3_pending_postload = False
                            postprocessed = True
                        return linear(x)[0]
                    finally:
                        with torch.inference_mode(False), torch.no_grad():
                            restored_mmap = False
                            if mmap_data is not None and linear.weight is not None and linear.weight.device.type == "npu":
                                try:
                                    import torch_npu

                                    w_npu = linear.weight.detach()
                                    fmt = torch_npu.get_npu_format(w_npu)
                                    w_nd = torch_npu.npu_format_cast(w_npu, 2) if fmt != 2 else w_npu
                                    if (
                                        w_nd.shape == mmap_data.shape
                                        and w_nd.dtype == mmap_data.dtype
                                        and torch.equal(
                                            w_nd[:1, : min(64, w_nd.shape[1])].cpu(),
                                            mmap_data[:1, : min(64, mmap_data.shape[1])],
                                        )
                                    ):
                                        if hasattr(linear, "_h3_formats"):
                                            linear._h3_formats["weight"] = fmt
                                        linear.weight = torch.nn.Parameter(mmap_data, requires_grad=False)
                                        for pname, pval in list(linear._parameters.items()):
                                            if pname != "weight" and pval is not None and pval.device.type != "cpu":
                                                linear._parameters[pname] = torch.nn.Parameter(
                                                    pval.detach().to("cpu"), requires_grad=False
                                                )
                                        del w_npu, w_nd
                                        restored_mmap = True
                                except Exception:  # noqa: BLE001 - safe fallback to normal CPU move
                                    restored_mmap = False
                            if not restored_mmap:
                                linear._h3_mmap_vma = None
                                linear.to("cpu")
                try:
                    params = {
                        name: param.to(t_emb.device, non_blocking=False)
                        for name, param in linear.named_parameters()
                    }
                    for name, fmt in getattr(linear, "_h3_formats", {}).items():
                        import torch_npu

                        if torch_npu.get_npu_format(params[name]) != fmt:
                            params[name] = torch_npu.npu_format_cast(params[name], fmt)
                    return torch.func.functional_call(linear, params, (x,))[0]
                finally:
                    if getattr(linear, "_h3_mmap_vma", None) is not None:
                        _release_mmap_pages([self])

            result = cache.project(self._cache_name, linear, t_emb, compute)
            if postprocessed:
                _refresh_processed_entry(cache, self._cache_name, linear, t_emb)
            return result

        return forward

    p.wrap(cls, "__init__", construct)
    p.wrap(cls, "_apply", apply)
    p.wrap(cls, "_prepare_weight_stager", prepare)
    p.wrap(cls, "_project", project)


def _install_cpu_embed(embed):
    """Keep Qwen3-VL embed_tokens on CPU (zero-copy .safetensors mmap when available), freeing ~742 MiB/Die HBM."""
    import torch

    _keep_child(embed)
    embed._h3_cpu_embed = True
    embed._h3_full_mmap_weight = None
    embed._h3_mmap_keepalive = None
    embed._h3_mmap_vma = None

    w_param = getattr(embed, "weight", None)
    orig_loader = getattr(w_param, "weight_loader", None)
    if w_param is not None and callable(orig_loader):

        def _embed_mmap_loader(param, loaded_weight, loaded_shard_id=None, _orig=orig_loader, _emb=embed):
            shard_size = int(_emb.num_embeddings_per_partition)
            start_idx = int(_emb._tp_rank) * shard_size
            if (
                os.name == "posix"
                and loaded_weight.device.type == "cpu"
                and param.device.type == "cpu"
                and loaded_weight.dtype == param.dtype
                and loaded_weight.ndim == 2
                and tuple(loaded_weight.shape) == (int(_emb.num_embeddings), int(_emb.embedding_dim))
                and loaded_weight.is_contiguous()
            ):
                full_addr = int(loaded_weight.data_ptr())
                full_nbytes = int(loaded_weight.numel() * loaded_weight.element_size())
                vma = _find_ro_file_vma(full_addr, full_nbytes)
                if vma is not None:
                    use_full = os.environ.get("H3_TEXT_EMBED_FULL_MMAP", "1") != "0"
                    with torch.inference_mode(False), torch.no_grad():
                        if loaded_weight.is_inference():
                            buf = (ctypes.c_uint8 * full_nbytes).from_address(full_addr)
                            full_view = (
                                torch.frombuffer(buf, dtype=torch.uint8)
                                .view(loaded_weight.dtype)
                                .view(loaded_weight.shape)
                            )
                        else:
                            full_view = loaded_weight
                        param.data = full_view.narrow(0, start_idx, shard_size)
                        _emb._h3_full_mmap_weight = full_view if use_full else None
                        _emb._h3_full_mmap_agreed = None
                        _emb._h3_mmap_keepalive = loaded_weight
                        _emb._h3_mmap_vma = vma
                    saved_mib = shard_size * int(_emb.embedding_dim) * param.element_size() / 2**20
                    mode_tag = "full mmap, 0 HCCL all_reduce" if use_full else "shard mmap + TP all_reduce"
                    config.log(
                        f"Qwen3-VL embed_tokens CPU bound ({mode_tag}, "
                        f"saved={saved_mib:.1f} MiB/Die HBM, 0 anon RSS)"
                    )
                    return
            # Non-mmap fallback: keep only this rank's vocab shard on CPU (never duplicate full 1.5 GiB in anon RAM).
            # P1-B FIX: Allocate an independent writable shard tensor before invoking _orig so downgrading from
            # mmap -> CPU shard NEVER writes in-place into prior mmap/full_weight aliased storage!
            was_mmap = (
                getattr(_emb, "_h3_mmap_keepalive", None) is not None
                or getattr(_emb, "_h3_mmap_vma", None) is not None
                or getattr(_emb, "_h3_full_mmap_weight", None) is not None
            )
            if was_mmap:
                with torch.inference_mode(False), torch.no_grad():
                    fresh_buf = torch.empty(
                        (shard_size, int(_emb.embedding_dim)), dtype=param.dtype, device=param.device
                    )
                    fresh_param = torch.nn.Parameter(fresh_buf, requires_grad=False)
                _orig(fresh_param, loaded_weight, loaded_shard_id)
                with torch.inference_mode(False), torch.no_grad():
                    param.data = fresh_param.data
                _emb._h3_full_mmap_weight = None
                _emb._h3_full_mmap_agreed = None
                _emb._h3_mmap_keepalive = None
                _emb._h3_mmap_vma = None
            else:
                _emb._h3_full_mmap_weight = None
                _emb._h3_full_mmap_agreed = None
                _emb._h3_mmap_keepalive = None
                _emb._h3_mmap_vma = None
                _orig(param, loaded_weight, loaded_shard_id)
            saved_mib = shard_size * int(_emb.embedding_dim) * param.element_size() / 2**20
            config.log(
                f"Qwen3-VL embed_tokens CPU shard bound "
                f"(tp={_emb._tp_rank}/{_emb._tp_size}, saved={saved_mib:.1f} MiB/Die HBM)"
            )

        w_param.weight_loader = _embed_mmap_loader

    orig_forward = embed.forward

    def _cpu_embed_forward(self, input_, *, out_device=None):
        w = self.weight
        if w is None or w.device.type != "cpu":
            return orig_forward(input_)
        out_dev = out_device if out_device is not None else input_.device
        full_w = getattr(self, "_h3_full_mmap_weight", None)
        local_full = full_w is not None and full_w.device.type == "cpu"

        embed_cpu_group = None
        if self._tp_size > 1:
            import torch.distributed as dist

            from .dit_sync_and_refiner import _cpu_group, _vote

            if dist.is_initialized():
                ok_gloo, cg = _cpu_group()
                if ok_gloo and cg is not None and dist.get_world_size(cg) == self._tp_size:
                    embed_cpu_group = cg

        ids_ok = 1
        ids_exc: BaseException | None = None
        ids_cpu = None
        try:
            ids_cpu = (
                input_.detach().to(device="cpu", dtype=torch.long)
                if input_.device.type != "cpu"
                else input_.to(dtype=torch.long)
            )
        except BaseException as exc:  # noqa: BLE001
            ids_ok = 0
            ids_exc = exc
            ids_cpu = None

        call_state = getattr(self, "_h3_cpu_embed_call_state", None)
        if self._tp_size > 1:
            # P0-F / P0-C / P0-D FIX: Always re-verify local_full jointly inside the existing ids_ok consensus vote,
            # recording call_state["voted_ids"] / ["aborted_inner"] so caller pre-hook/forward-hook guards stay in lockstep!
            if embed_cpu_group is not None:
                if call_state is not None:
                    call_state["voted_ids"] = True
                v_ag = _vote([int(local_full), int(ids_ok)], embed_cpu_group)
                if not v_ag[1]:
                    if call_state is not None:
                        call_state["aborted_inner"] = True
                    if ids_exc is not None:
                        raise ids_exc
                    raise RuntimeError("TP2 Qwen CPU embed peer failed preparing ids_cpu")
                agreed = bool(v_ag[0])
            else:
                if ids_exc is not None:
                    if call_state is not None:
                        call_state["aborted_inner"] = True
                    raise ids_exc
                agreed = False if dist.is_initialized() else local_full
            self._h3_full_mmap_agreed = agreed
            use_full = agreed and local_full
        else:
            if ids_exc is not None:
                if call_state is not None:
                    call_state["aborted_inner"] = True
                raise ids_exc
            use_full = local_full

        if use_full:
            # P0-C (REG-04) FIX: Guard full-mmap local embedding + H2D directly inside _cpu_embed_forward with
            # symmetric consensus so shard -> full-mmap recovery ALWAYS protects against single-rank embed OOM!
            full_ok = 1
            full_exc: BaseException | None = None
            output = None
            try:
                out_cpu = torch.nn.functional.embedding(ids_cpu, full_w)
                output = out_cpu.to(device=out_dev, dtype=w.dtype) if out_dev.type != "cpu" else out_cpu
            except BaseException as exc:  # noqa: BLE001
                full_ok = 0
                full_exc = exc
                output = None
            if embed_cpu_group is not None:
                if not bool(_vote([int(full_ok)], embed_cpu_group)[0]):
                    del output
                    if call_state is not None:
                        call_state["aborted_inner"] = True
                    if full_exc is not None:
                        raise full_exc
                    raise RuntimeError("TP2 Qwen CPU full-mmap embedding peer failed")
            elif full_exc is not None:
                if call_state is not None:
                    call_state["aborted_inner"] = True
                raise full_exc
            return output
        if self._tp_size == 1:
            out_cpu = torch.nn.functional.embedding(ids_cpu, w)
            return out_cpu.to(device=out_dev, dtype=w.dtype) if out_dev.type != "cpu" else out_cpu

        # P0-C FIX: Guard CPU shard local embedding/mask/H2D prep with symmetric consensus BEFORE self.group.all_reduce!
        prep_ok = 1
        prep_exc: BaseException | None = None
        output = None
        try:
            start_idx = self._tp_rank * self.num_embeddings_per_partition
            end_idx = start_idx + self.num_embeddings_per_partition
            input_mask = (ids_cpu < start_idx) | (ids_cpu >= end_idx)
            masked_input = torch.where(input_mask, torch.zeros_like(ids_cpu), ids_cpu - start_idx)
            out_cpu = torch.nn.functional.embedding(masked_input, w)
            out_cpu = out_cpu.masked_fill(input_mask.unsqueeze(-1), 0.0)
            # [V48_P0_7_EMBED_FP32_AR] Strict Pure-BF16/FP32 compliance: unconditional FP32 collective AllReduce (guarded by prep_ok vote).
            output = out_cpu.to(device=out_dev, dtype=torch.float32) if out_dev.type != "cpu" else out_cpu.float()
        except BaseException as exc:  # noqa: BLE001
            prep_ok = 0
            prep_exc = exc
            output = None
        if embed_cpu_group is not None:
            if not bool(_vote([int(prep_ok)], embed_cpu_group)[0]):
                del output
                if call_state is not None:
                    call_state["aborted_inner"] = True
                if prep_exc is not None:
                    raise prep_exc
                raise RuntimeError("TP2 Qwen CPU shard embedding peer failed before all_reduce")
        elif prep_exc is not None:
            if call_state is not None:
                call_state["aborted_inner"] = True
            raise prep_exc
        self.group.all_reduce(output)
        return output.to(dtype=w.dtype)

    embed.forward = MethodType(_cpu_embed_forward, embed)
    embed._h3_cpu_embed_direct = True


def encoder(m, p):
    import torch

    cls = m.MiniMaxH3Qwen3VLEncoder

    def construct(orig):
        def init(self, model_path, *, device, load_model, **kwargs):
            enabled = config.BOOT.lazy_vision and device.type == "npu" and kwargs.get("quant_config") is None
            embed_cpu = (
                os.environ.get("H3_TEXT_EMBED_CPU", "0") != "0"
                and device.type == "npu"
                and kwargs.get("quant_config") is None
            )
            token_v = _construct_vision.set(enabled)
            token_e = _construct_embed_cpu.set(embed_cpu)
            try:
                orig(self, model_path, device=device, load_model=load_model, **kwargs)
            finally:
                _construct_embed_cpu.reset(token_e)
                _construct_vision.reset(token_v)
            self._h3_lazy = enabled and load_model and self.quant_config is None
            if self._h3_lazy:
                _keep_child(self.vision)
            embed_cls = getattr(m, "MiniMaxH3Qwen3VLVocabParallelEmbedding", None)
            embed = getattr(getattr(self, "text_model", None), "embed_tokens", None)
            self._h3_embed_cpu = (
                embed_cpu
                and load_model
                and self.quant_config is None
                and embed_cls is not None
                and isinstance(embed, embed_cls)
            )
            if self._h3_embed_cpu:
                _install_cpu_embed(embed)

        return init

    def vision(orig):
        def init(self, *args, **kwargs):
            with torch.device("cpu") if _construct_vision.get() else nullcontext():
                orig(self, *args, **kwargs)

        return init

    def vocab_embed(orig):
        def init(self, *args, **kwargs):
            with torch.device("cpu") if _construct_embed_cpu.get() else nullcontext():
                orig(self, *args, **kwargs)

        return init

    def _text_device(self):
        layers = getattr(self.text_model, "layers", None)
        if layers:
            first = next(layers.parameters(), None)
            if first is not None:
                return first.device
        return next(self.text_model.parameters()).device

    def active(self):
        return (self._h3_lazy or getattr(self, "_h3_embed_cpu", False)) and not getattr(
            self, "_omni_layerwise_enabled", False
        )

    def load(orig):
        def load_text(self):
            if not active(self):
                return orig(self)
            if not self._h3_lazy:
                vis_first = next(self.vision.parameters(), None)
                if vis_first is not None and vis_first.device != self.device_target:
                    self.vision.to(self.device_target)
            if _text_device(self) != self.device_target:
                self.text_model.to(self.device_target)

        return load_text

    def encode(orig):
        @torch.inference_mode()
        def encode_ids(
            self,
            input_ids,
            *,
            pixel_values=None,
            image_grid_thw=None,
            pixel_values_videos=None,
            video_grid_thw=None,
        ):
            kw = {
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "pixel_values_videos": pixel_values_videos,
                "video_grid_thw": video_grid_thw,
            }
            if not active(self):
                return orig(self, input_ids, **kw)
            if input_ids.ndim != 1:
                raise ValueError("input_ids must be 1-D")
            if (pixel_values is None) != (image_grid_thw is None):
                raise ValueError("pixel_values and image_grid_thw must be provided together")
            if (pixel_values_videos is None) != (video_grid_thw is None):
                raise ValueError("pixel_values_videos and video_grid_thw must be provided together")
            if _text_device(self).type != self.device_target.type:
                raise RuntimeError("call load_to_device() before encode_ids()")
            media = pixel_values is not None or pixel_values_videos is not None
            with _on_device([self.vision], self.device_target) if (self._h3_lazy and media) else nullcontext():
                saved = torch.backends.cuda.cudnn_sdp_enabled()
                try:
                    torch.backends.cuda.enable_cudnn_sdp(self.cudnn_sdp)
                    return self._encode(input_ids, **kw).cpu()
                finally:
                    torch.backends.cuda.enable_cudnn_sdp(saved)

        return encode_ids

    p.wrap(cls, "__init__", construct)
    p.wrap(m.MiniMaxH3Qwen3VLVisionModel, "__init__", vision)
    if hasattr(m, "MiniMaxH3Qwen3VLVocabParallelEmbedding"):
        p.wrap(m.MiniMaxH3Qwen3VLVocabParallelEmbedding, "__init__", vocab_embed)
    p.wrap(cls, "load_to_device", load)
    p.wrap(cls, "encode_ids", encode)


def vae(m, p):
    cls = m.MiniMaxH3ImageVAE

    def construct(orig):
        def init(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            if config.BOOT.vae_cpu_encoder:
                _keep_child(self.encoder)
                _keep_child(self.quant_conv)

        return init

    def device(orig):
        def get(self):
            return self.post_quant_conv.weight.device if config.BOOT.vae_cpu_encoder else orig(self)

        return get

    def encode(orig):
        def forward(self, image, *, generator, group=None):
            if config.BOOT.vae_cpu_encoder and self.device.type == "npu":
                with _on_device([self.encoder, self.quant_conv], self.device):
                    return orig(self, image, generator=generator, group=group)
            return orig(self, image, generator=generator, group=group)

        return forward

    p.wrap(cls, "__init__", construct)
    p.prop(cls, "device", device)
    p.wrap(cls, "encode_image_latent", encode)


def prime_on_load(orig):
    # The normal loader calls prime after post-processing all other linears.
    # For loaders without that pass, the pipeline's first forward primes instead.
    def loaded(self, weights):
        names = orig(self, weights)
        self._h3_prime_pending = True
        return names

    return loaded


def _stage_and_compute_all_steps(proj, x_embs, device, cache):
    """Stage one host AdaLN shard to NPU ONCE, compute all timesteps, restore CPU mmap, and release pages."""
    import torch

    linear = proj.linear
    proj._prepare_weight_stager(device)
    cache._h3_transfers = getattr(cache, "_h3_transfers", 0) + 1
    postprocessed = False
    if getattr(linear, "_h3_pending_postload", False):
        mmap_vma = getattr(linear, "_h3_mmap_vma", None)
        mmap_data = (
            linear.weight.data
            if (mmap_vma is not None and linear.weight is not None and linear.weight.device.type == "cpu")
            else None
        )
        try:
            with torch.inference_mode(False), torch.no_grad():
                linear.to(device)
                linear.quant_method.process_weights_after_loading(linear)
                linear._h3_pending_postload = False
                postprocessed = True
            outs = [linear(x)[0] for x in x_embs]
        finally:
            with torch.inference_mode(False), torch.no_grad():
                restored_mmap = False
                if mmap_data is not None and linear.weight is not None and linear.weight.device.type == "npu":
                    try:
                        import torch_npu

                        w_npu = linear.weight.detach()
                        fmt = torch_npu.get_npu_format(w_npu)
                        w_nd = torch_npu.npu_format_cast(w_npu, 2) if fmt != 2 else w_npu
                        if (
                            w_nd.shape == mmap_data.shape
                            and w_nd.dtype == mmap_data.dtype
                            and torch.equal(
                                w_nd[:1, : min(64, w_nd.shape[1])].cpu(),
                                mmap_data[:1, : min(64, mmap_data.shape[1])],
                            )
                        ):
                            if hasattr(linear, "_h3_formats"):
                                linear._h3_formats["weight"] = fmt
                            linear.weight = torch.nn.Parameter(mmap_data, requires_grad=False)
                            for pname, pval in list(linear._parameters.items()):
                                if pname != "weight" and pval is not None and pval.device.type != "cpu":
                                    linear._parameters[pname] = torch.nn.Parameter(
                                        pval.detach().to("cpu"), requires_grad=False
                                    )
                            del w_npu, w_nd
                            restored_mmap = True
                    except Exception:  # noqa: BLE001 - safe fallback to normal CPU move
                        restored_mmap = False
                if not restored_mmap:
                    linear._h3_mmap_vma = None
                    linear.to("cpu")
        return outs, postprocessed

    params = {name: param.to(device, non_blocking=False) for name, param in linear.named_parameters()}
    for name, fmt in getattr(linear, "_h3_formats", {}).items():
        import torch_npu

        if torch_npu.get_npu_format(params[name]) != fmt:
            params[name] = torch_npu.npu_format_cast(params[name], fmt)
    outs = [torch.func.functional_call(linear, params, (x,))[0] for x in x_embs]
    del params
    return outs, False


def prime(pipeline):
    import torch
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
        MINIMAX_H3_IMGVID_COND_TIMESTEP,
    )
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import (
        minimax_h3_image_run_sigmas,
    )

    model = pipeline.transformer
    if not getattr(pipeline, "_h3_prime_pending", False) or not getattr(model.adaln_cache, "_h3_host", False):
        return
    cache = model.adaln_cache
    leaves = list(cache._h3_leaves.values())
    released = 0
    freed_bytes = 0
    with torch.no_grad():
        sigmas = list(minimax_h3_image_run_sigmas(pipeline.pdd_sigmas)[:-1])
        # Prime both pure-T2I 6-step schedule (K=1) and startup dummy-run edit prefix (K=2, steps 0..1)
        # in the SAME single pass over each mmap'd AdaLN shard so dummy_run has 0 NFS misses (-4 min boot).
        t_inputs = [torch.tensor([1.0 - sigma], dtype=torch.float32, device=pipeline.device) for sigma in sigmas]
        for sigma in sigmas[:2]:
            t_pair = torch.tensor(
                [1.0 - sigma, float(MINIMAX_H3_IMGVID_COND_TIMESTEP)],
                dtype=torch.float32,
                device=pipeline.device,
            ).unique(sorted=True)
            t_inputs.append(t_pair)
        embs = [model.time_embedder(t_in) for t_in in t_inputs]
        x_embs = [torch.nn.functional.silu(emb).to(torch.bfloat16) for emb in embs]

        # Block-outer, timestep-inner: touch each mmap'd AdaLN shard ONCE (all 6 steps on NPU in <0.5 ms),
        # then immediately MADV_DONTNEED it so peak page cache stays <0.5 GiB instead of thrashing 24 GiB x 6!
        # [V48_COLD_NFS_PRIME_V2] Strictly 1-block-ahead bounded multi-stream pread() for host AdaLN shards.
        precomputed = {}
        postprocessed_names = set()
        host_leaves = [proj for proj in leaves if getattr(proj, "_h3_host_shard", False)]
        from .fast_loader import _cold_nfs_cfg, prefetch_file_span_async

        pf_cur = None
        pf_nxt = None

        def _start_adaln_pf(proj_obj):
            # P0-01 + P1-03 FIX: Resample cgroup headroom per block and never let prefetch launch failure abort prime().
            try:
                pf_on, pf_threads, pf_chunk, pf_window = _cold_nfs_cfg()
                if not pf_on or pf_window <= 0:
                    return None
                vma = getattr(getattr(proj_obj, "linear", None), "_h3_mmap_vma", None)
                if not vma:
                    return None
                prime_threads = max(1, min(8, max(1, pf_threads // 2)))
                return prefetch_file_span_async(
                    vma[0], int(vma[1]), int(vma[3]),
                    n_threads=prime_threads, chunk_bytes=pf_chunk, max_bytes=pf_window,
                )
            except (RuntimeError, OSError, MemoryError):
                return None

        try:
            if host_leaves:
                pf_cur = _start_adaln_pf(host_leaves[0])
            for idx_p, proj in enumerate(host_leaves):
                if pf_cur is not None:
                    pf_cur.wait_and_close()
                    pf_cur = None
                if idx_p + 1 < len(host_leaves):
                    pf_nxt = _start_adaln_pf(host_leaves[idx_p + 1])
                outs, did_pp = _stage_and_compute_all_steps(proj, x_embs, pipeline.device, cache)
                precomputed[proj._cache_name] = outs
                if did_pp:
                    postprocessed_names.add(proj._cache_name)
                r_one, f_one = _release_mmap_pages([proj])
                released += r_one
                freed_bytes += f_one
                pf_cur, pf_nxt = pf_nxt, None
        finally:
            if pf_cur is not None:
                pf_cur.close()
            if pf_nxt is not None:
                pf_nxt.close()

        for step_idx, emb in enumerate(embs):
            cache.prepare(emb)
            for proj in leaves:
                name = proj._cache_name
                if name in precomputed:
                    out_step = precomputed[name][step_idx]
                    cache.project(name, proj.linear, emb, lambda _o=out_step: _o)
                    if name in postprocessed_names:
                        _refresh_processed_entry(cache, name, proj.linear, emb)
                else:
                    proj(emb)
        precomputed.clear()

    pipeline._h3_prime_pending = False
    if pipeline.device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.empty_cache()
    if released:
        config.log(
            f"Primed T2I AdaLN schedule from finalized local shards "
            f"(mmap_released={released}/{len(leaves)}, {freed_bytes / 2**30:.3f} GiB, "
            f"entries={len(cache._entries)}, bytes={cache._bytes})"
        )
    else:
        config.log(
            f"Primed T2I AdaLN schedule from finalized local shards "
            f"(entries={len(cache._entries)}, bytes={cache._bytes})"
        )
