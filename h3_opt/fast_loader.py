"""Lockstep shard-by-shard safetensors loader for MiniMax-H3-Image TP2 on Ascend A3.

Reads one safetensors shard at a time via safe_open() in lockstep across TP2 ranks,
skips unused Qwen3-VL tail/lm_head weights (~14.16 GiB) before faulting pages,
advises POSIX_FADV_DONTNEED after each text shard to prevent 32 GiB cgroup page-cache
thrashing on cold NFS mounts, and verifies all 51 host AdaLN shards remain file-backed
mmap views with zero anonymous RAM duplication.
"""

import os
import time


def _cgroup_mem_limit_bytes() -> int:
    """Return Linux cgroup memory limit in bytes, or 0 if unconstrained/unknown."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(p, encoding="utf-8").read().strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < (1 << 60):
                    return val
        except OSError:
            pass
    return 0



# [V48_COLD_NFS_PREFETCH_V2]
import ctypes
import errno
import json
import struct
import threading


def _read_cgroup_stat_map(stat_path: str) -> dict[str, int] | None:
    try:
        stats: dict[str, int] = {}
        with open(stat_path, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.split()
                if len(parts) == 2 and parts[1].isdigit():
                    stats[parts[0]] = int(parts[1])
        return stats
    except OSError:
        return None


def _cgroup_headroom_bytes() -> int | None:
    """Return true non-reclaimable cgroup headroom (memory.max - non_reclaimable), or None if unconstrained.

    Crucially excludes clean evictable file page cache (inactive_file + active_file - file_dirty - file_writeback)
    so a warm Linux page cache near memory.max never falsely disables Cold-NFS prefetch for text_encoder / prime().
    """
    lim = _cgroup_mem_limit_bytes()
    if lim <= 0:
        return None
    # cgroup v2
    v2_cur_p = "/sys/fs/cgroup/memory.current"
    v2_stat_p = "/sys/fs/cgroup/memory.stat"
    try:
        raw = open(v2_cur_p, encoding="utf-8").read().strip()
        if raw.isdigit():
            cur = int(raw)
            st = _read_cgroup_stat_map(v2_stat_p)
            if st is not None:
                if "inactive_file" in st or "active_file" in st:
                    reclaim = max(
                        0,
                        st.get("inactive_file", 0)
                        + st.get("active_file", 0)
                        - st.get("file_dirty", 0)
                        - st.get("file_writeback", 0),
                    )
                    non_reclaim = max(0, cur - reclaim)
                    return max(0, lim - non_reclaim)
            return max(0, lim - cur)
    except OSError:
        pass
    # cgroup v1
    v1_cur_p = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
    v1_stat_p = "/sys/fs/cgroup/memory/memory.stat"
    try:
        raw = open(v1_cur_p, encoding="utf-8").read().strip()
        if raw.isdigit():
            cur = int(raw)
            st = _read_cgroup_stat_map(v1_stat_p)
            if st is not None:
                if "total_inactive_file" in st or "total_active_file" in st:
                    reclaim = max(
                        0,
                        st.get("total_inactive_file", 0)
                        + st.get("total_active_file", 0)
                        - st.get("total_dirty", 0)
                        - st.get("total_writeback", 0),
                    )
                    non_reclaim = max(0, cur - reclaim)
                    return max(0, lim - non_reclaim)
                if "inactive_file" in st or "active_file" in st:
                    reclaim = max(
                        0,
                        st.get("inactive_file", 0)
                        + st.get("active_file", 0)
                        - st.get("dirty", 0)
                        - st.get("writeback", 0),
                    )
                    non_reclaim = max(0, cur - reclaim)
                    return max(0, lim - non_reclaim)
            return max(0, lim - cur)
    except OSError:
        pass
    return None


def _cold_nfs_cfg() -> tuple[bool, int, int, int]:
    """Return (enabled, n_threads, chunk_bytes, window_bytes) with strict cgroup-aware bounds."""
    if os.name != "posix":
        return False, 1, 4 * 1024 * 1024, 512 * 1024 * 1024
    if os.environ.get("H3_COLD_NFS_PREFETCH", "1").strip() == "0":
        return False, 1, 4 * 1024 * 1024, 512 * 1024 * 1024

    def _clamped_int(env_key: str, default: int, lo: int, hi: int) -> int:
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            return default
        try:
            v = int(raw)
        except ValueError:
            return default
        return max(lo, min(hi, v))

    threads = _clamped_int("H3_COLD_NFS_THREADS", 16, 1, 16)
    chunk_mb = _clamped_int("H3_COLD_NFS_CHUNK_MB", 4, 1, 16)
    window_mb = _clamped_int("H3_COLD_NFS_WINDOW_MB", 512, 32, 1024)
    # P0-V2 FIX: headroom reflects true non-reclaimable memory (excluding clean file page cache).
    headroom = _cgroup_headroom_bytes()
    if headroom is not None:
        if headroom < 512 * (1 << 20):
            return False, 1, chunk_mb * 1024 * 1024, window_mb * 1024 * 1024
        if headroom < 4 * (1 << 30):
            threads = min(threads, 4)
            chunk_mb = min(chunk_mb, 4)
            window_mb = min(window_mb, 128)
    return True, threads, chunk_mb * 1024 * 1024, window_mb * 1024 * 1024


_LIBC_PREAD = None
_LIBC_PREAD_INIT = False
_LIBC_PREAD_LOCK = threading.Lock()


def _get_libc_pread():
    global _LIBC_PREAD, _LIBC_PREAD_INIT
    if _LIBC_PREAD_INIT:
        return _LIBC_PREAD
    with _LIBC_PREAD_LOCK:
        if _LIBC_PREAD_INIT:
            return _LIBC_PREAD
        fn_res = None
        if os.name == "posix":
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                fn = libc.pread
                fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
                fn.restype = ctypes.c_ssize_t
                fn_res = fn
            except (OSError, AttributeError):
                fn_res = None
        _LIBC_PREAD = fn_res
        _LIBC_PREAD_INIT = True
        return _LIBC_PREAD


def _cold_nfs_close_timeout_s() -> float:
    raw = os.environ.get("H3_COLD_NFS_CLOSE_TIMEOUT_S", "").strip()
    if not raw:
        return 120.0
    try:
        v = float(raw)
    except ValueError:
        return 120.0
    if not (v == v and 0.05 <= v <= 600.0):
        return max(0.05, min(600.0, v)) if (v == v) else 120.0
    return v


def _pread_exact_discard(fd: int, buf, offset: int, length: int, stop_ev: threading.Event | None = None) -> int:
    """Buffered pread(fd, buf, length, offset) populating Linux VFS page cache with ZERO heap allocs."""
    if length <= 0:
        return 0
    fn = _get_libc_pread()
    done = 0
    if fn is not None and buf is not None:
        base_addr = ctypes.addressof(buf)
        while done < length:
            if stop_ev is not None and stop_ev.is_set():
                break
            n = int(fn(fd, ctypes.c_void_p(base_addr + done), length - done, offset + done))
            if n > 0:
                done += n
            elif n == 0:
                break
            else:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                break
        return done
    pread_py = getattr(os, "pread", None)
    if callable(pread_py):
        while done < length:
            if stop_ev is not None and stop_ev.is_set():
                break
            try:
                chunk = pread_py(fd, length - done, offset + done)
            except InterruptedError:
                continue
            except OSError:
                break
            if not chunk:
                break
            done += len(chunk)
    return done


def _parse_safetensors_plan(
    path: str,
    keep_pred,
    *,
    coalesce_gap: int = 512 * 1024,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[dict[str, int], list[tuple[int, int]]]:
    """Parse .safetensors header (<0.5 ms) -> (cum_kept_end_map, coalesced_chunk_list) for KEPT tensors only.

    cum_kept_end_map[name] gives cumulative kept bytes across coalesced chunks up through tensor `name`'s
    end offset, so advancing the sliding window in kept-byte space seamlessly jumps across skipped AdaLN
    or Qwen vision holes of ANY size (>512 MiB) while strictly bounding unconsumed page cache <= window_bytes.
    """
    cum_kept_map: dict[str, int] = {}
    tensor_ends: list[tuple[int, str]] = []
    spans: list[tuple[int, int]] = []
    try:
        with open(path, "rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return cum_kept_map, []
            hdr_len = struct.unpack("<Q", raw_len)[0]
            # P1 #10 FIX: tight 16 MiB cap on safetensors JSON header (real shards are < 1 MiB).
            if hdr_len == 0 or hdr_len > 16 * 1024 * 1024:
                return cum_kept_map, []
            hdr_bytes = fh.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                return cum_kept_map, []
            hdr = json.loads(hdr_bytes.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return cum_kept_map, []

    data_base = 8 + hdr_len
    for name, meta in hdr.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        offs = meta.get("data_offsets")
        if not (isinstance(offs, list) and len(offs) == 2):
            continue
        lo = data_base + int(offs[0])
        hi = data_base + int(offs[1])
        if hi <= lo:
            continue
        tensor_ends.append((hi, name))
        if keep_pred(name):
            spans.append((lo, hi))

    if not spans:
        return cum_kept_map, []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for lo, hi in spans[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + coalesce_gap:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))

    chunks: list[tuple[int, int]] = []
    step = max(65536, int(chunk_bytes))
    for lo, hi in merged:
        pos = lo
        while pos < hi:
            take = min(step, hi - pos)
            chunks.append((pos, take))
            pos += take

    # Compute exact cumulative kept bytes up through each tensor's end offset in O(N + M).
    tensor_ends.sort()
    m_idx = 0
    cum_before = 0
    n_merged = len(merged)
    for hi, name in tensor_ends:
        while m_idx < n_merged and merged[m_idx][1] <= hi:
            cum_before += merged[m_idx][1] - merged[m_idx][0]
            m_idx += 1
        extra = 0
        if m_idx < n_merged and hi > merged[m_idx][0]:
            extra = hi - merged[m_idx][0]
        cum_kept_map[name] = cum_before + extra
    return cum_kept_map, chunks


class _BoundedPreadPrefetcher:
    """Bounded kept-byte sliding-window multi-threaded buffered pread() page-cache warmer (zero persistent RAM)."""

    def __init__(
        self,
        path: str,
        chunks: list[tuple[int, int]],
        *,
        n_threads: int,
        chunk_bytes: int,
        window_bytes: int,
    ):
        self._path = path
        self._chunks = chunks
        self._cum_ends: list[int] = []
        acc = 0
        for _off, ln in chunks:
            acc += ln
            self._cum_ends.append(acc)
        self._n_threads = max(1, min(int(n_threads), max(1, len(chunks))))
        self._chunk_bytes = max(65536, int(chunk_bytes))
        self._window_bytes = max(self._chunk_bytes, int(window_bytes))
        self._fd = -1
        self._fd_lock = threading.Lock()
        self._active_workers = 0
        self._close_requested = False
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._consumed_kept = 0
        self._next_idx = 0
        self._threads: list[threading.Thread] = []
        self.prefetched_bytes = 0
        self._bytes_lock = threading.Lock()

    def _maybe_close_fd_locked(self) -> None:
        if self._close_requested and self._active_workers <= 0 and self._fd >= 0:
            fd = self._fd
            self._fd = -1
            try:
                os.close(fd)
            except OSError:
                pass

    def start(self) -> bool:
        if not self._chunks:
            return False
        try:
            self._fd = os.open(self._path, os.O_RDONLY)
        except OSError:
            self._fd = -1
            return False
        fadvise = getattr(os, "posix_fadvise", None)
        seq_flag = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
        if callable(fadvise) and seq_flag is not None:
            try:
                fadvise(self._fd, 0, 0, seq_flag)
            except OSError:
                pass
        try:
            for wid in range(self._n_threads):
                t = threading.Thread(target=self._worker, name=f"h3-nfs-pf-{wid}", daemon=True)
                with self._fd_lock:
                    self._active_workers += 1
                try:
                    t.start()
                except BaseException:
                    with self._fd_lock:
                        self._active_workers -= 1
                    raise
                self._threads.append(t)
        except (RuntimeError, OSError, MemoryError):
            # P0-01 FIX: Recoverable thread/resource failure cleanly disables prefetch and falls back to mmap.
            self.close()
            return False
        except BaseException:
            self.close()
            raise
        return True

    def advance(self, consumed_kept_bytes: int) -> None:
        if self._fd < 0:
            return
        with self._cond:
            if consumed_kept_bytes > self._consumed_kept:
                self._consumed_kept = consumed_kept_bytes
                self._cond.notify_all()

    def _worker(self) -> None:
        buf = ctypes.create_string_buffer(self._chunk_bytes) if _get_libc_pread() is not None else None
        local_bytes = 0
        fd = self._fd
        try:
            while not self._stop.is_set():
                with self._cond:
                    while not self._stop.is_set():
                        if self._next_idx >= len(self._chunks):
                            return
                        if self._cum_ends[self._next_idx] <= self._consumed_kept + self._window_bytes:
                            off, ln = self._chunks[self._next_idx]
                            self._next_idx += 1
                            break
                        self._cond.wait(timeout=0.05)
                    if self._stop.is_set():
                        return
                got = _pread_exact_discard(fd, buf, off, ln, self._stop)
                local_bytes += got
        finally:
            if local_bytes:
                with self._bytes_lock:
                    self.prefetched_bytes += local_bytes
            with self._fd_lock:
                self._active_workers -= 1
                self._maybe_close_fd_locked()

    def _join_bounded(self, timeout: float | None = None) -> list[threading.Thread]:
        eff_timeout = _cold_nfs_close_timeout_s() if timeout is None else max(0.0, float(timeout))
        deadline = time.monotonic() + eff_timeout
        alive: list[threading.Thread] = []
        for t in self._threads:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)
            if t.is_alive():
                alive.append(t)
        self._threads = alive
        return alive

    def wait_and_close(self, timeout: float | None = None) -> int:
        """Wait up to bounded timeout for scheduled chunks, then safely release fd without fd-reuse race."""
        alive = self._join_bounded(timeout)
        if alive:
            self._stop.set()
            with self._cond:
                self._cond.notify_all()
            self._join_bounded(0.2)
        with self._fd_lock:
            self._close_requested = True
            self._maybe_close_fd_locked()
        return self.prefetched_bytes

    def close(self, timeout: float | None = None) -> int:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._join_bounded(timeout)
        with self._fd_lock:
            self._close_requested = True
            self._maybe_close_fd_locked()
        return self.prefetched_bytes

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def prefetch_file_span_async(
    path: str,
    file_off: int,
    nbytes: int,
    *,
    n_threads: int = 8,
    chunk_bytes: int = 4 * 1024 * 1024,
    max_bytes: int | None = None,
) -> _BoundedPreadPrefetcher | None:
    """Start async multi-threaded buffered pread() for a single contiguous span, capped by max_bytes."""
    eff_nbytes = int(nbytes)
    if max_bytes is not None:
        eff_nbytes = min(eff_nbytes, int(max_bytes))
    if eff_nbytes <= 0 or not path:
        return None
    step = max(65536, int(chunk_bytes))
    chunks: list[tuple[int, int]] = []
    pos = int(file_off)
    end = pos + eff_nbytes
    while pos < end:
        take = min(step, end - pos)
        chunks.append((pos, take))
        pos += take
    pf = _BoundedPreadPrefetcher(
        path,
        chunks,
        n_threads=max(1, int(n_threads)),
        chunk_bytes=step,
        window_bytes=eff_nbytes,
    )
    if not pf.start():
        return None
    return pf


def install(m, p):
    from safetensors import safe_open

    from .dit_sync_and_refiner import _cpu_group
    from .hbm_saver import _find_ro_file_vma

    def wrap(orig):
        def get(self, source, model=None):
            part = source.subfolder
            if (
                os.environ.get("H3_LAZY_SHARDS", "0") != "1"
                or type(model).__name__ != "MiniMaxH3ImagePipeline"
                or part not in ("text_encoder", "transformer")
                or source.prefix != part + "."
                or source.weight_name_patterns is not None
                or self._get_source_quant_config(source) is not None
                or self.load_config.safetensors_load_strategy not in (None, "lazy")
            ):
                return orig(self, source, model=model)

            import torch.distributed as dist

            ok, group = _cpu_group()
            tp2 = (
                ok
                and group is not None
                and dist.is_initialized()
                and dist.get_world_size(group) == 2
                and getattr(getattr(model, "text_encoder", None), "tp_size", 0) == 2
            )
            if not tp2:
                return orig(self, source, model=model)

            _, files, safe = self._prepare_weights(
                source.model_or_path,
                part,
                source.revision,
                source.fall_back_to_pt,
                source.allow_patterns_overrides,
            )
            if not safe or not all(str(f).endswith(".safetensors") for f in files):
                return orig(self, source, model=model)

            adapter = self._get_checkpoint_adapter(model, source, True)
            if adapter is not None:
                return orig(self, source, model=model)

            if not self.counter_before_loading_weights:
                self.counter_before_loading_weights = time.perf_counter()

            return stream(model, part, sorted(files, key=m._natural_sort_key), group)

        return get

    def stream(model, part, files, group):
        import torch
        import torch.distributed as dist

        from . import config

        t_start = time.monotonic()
        text = part == "text_encoder"
        host_adaln = (not text) and getattr(getattr(model.transformer, "adaln_cache", None), "_h3_host", False)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        page_sz = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096
        cg_lim = _cgroup_mem_limit_bytes()
        low_ram = (0 < cg_lim < 128 * (1 << 30))
        evicted_bytes = 0
        prefetched_bytes = 0
        is_rank0 = dist.get_rank(group) == 0
        pf_on, pf_threads, pf_chunk, pf_window = _cold_nfs_cfg()
        embed_cpu = text and getattr(model.text_encoder, "_h3_embed_cpu", False)

        for path in files:
            adaln_spans: list[tuple[int, int]] = []
            has_cpu_embed = False
            pf_cum_map: dict[str, int] = {}
            pf_kept_order: list[tuple[str, int]] = []
            pf_obj: _BoundedPreadPrefetcher | None = None
            if is_rank0:
                # P1-03 FIX: Resample cgroup headroom on every shard so mid-load anon growth throttles/disables cleanly.
                pf_on, pf_threads, pf_chunk, pf_window = _cold_nfs_cfg()
            if is_rank0 and pf_on:
                def _keep(tname: str) -> bool:
                    if text:
                        if model.text_encoder._map_weight_name(tname) is None:
                            return False
                        if embed_cpu and "embed_tokens" in tname:
                            return False
                        return True
                    if host_adaln and tname.endswith("adaln_proj.linear.weight"):
                        return False
                    return True

                pf_cum_map, pf_chunks = _parse_safetensors_plan(str(path), _keep, chunk_bytes=pf_chunk)
                if pf_chunks:
                    pf_kept_order = [(n, c) for n, c in pf_cum_map.items() if _keep(n)]
                    pf_obj = _BoundedPreadPrefetcher(
                        str(path), pf_chunks,
                        n_threads=pf_threads, chunk_bytes=pf_chunk, window_bytes=pf_window,
                    )
            try:
                if pf_obj is not None:
                    if not pf_obj.start():
                        pf_obj = None
                with safe_open(path, framework="pt", device="cpu") as h:
                    has_off_keys = hasattr(h, "offset_keys")
                    keys = h.offset_keys if has_off_keys else h.keys
                    consumed_set: set[str] = set()
                    prefix_idx = 0
                    n_kept_order = len(pf_kept_order)
                    for name in keys():
                        if text and model.text_encoder._map_weight_name(name) is None:
                            continue
                        if text and "embed_tokens" in name:
                            has_cpu_embed = True
                        t = h.get_tensor(name)
                        t_bytes = t.numel() * t.element_size()
                        is_adaln_w = host_adaln and name.endswith("adaln_proj.linear.weight")
                        if is_adaln_w:
                            vma = _find_ro_file_vma(t.data_ptr(), t_bytes)
                            if not vma:
                                raise RuntimeError("AdaLN weight is not file-backed mmap: " + name)
                            adaln_spans.append((vma[1], vma[1] + vma[3]))
                        yield part + "." + name, t
                        del t
                        # P1-02 FIX: Advance window ONLY across strictly contiguous consumed physical prefix
                        # (guarantees unconsumed page cache <= window_bytes under ANY key permutation!).
                        if pf_obj is not None and n_kept_order > 0:
                            consumed_set.add(name)
                            advanced = False
                            while prefix_idx < n_kept_order and pf_kept_order[prefix_idx][0] in consumed_set:
                                prefix_idx += 1
                                advanced = True
                            if advanced:
                                pf_obj.advance(pf_kept_order[prefix_idx - 1][1])
            finally:
                if pf_obj is not None:
                    prefetched_bytes += pf_obj.close()

            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.synchronize()

            dist.barrier(group=group)

            if is_rank0 and low_ram and callable(fadvise) and dontneed is not None:
                if text and not (has_cpu_embed and getattr(model.text_encoder, "_h3_embed_cpu", False)):
                    try:
                        with open(path, "rb") as fd:
                            fadvise(fd.fileno(), 0, 0, dontneed)
                            evicted_bytes += os.fstat(fd.fileno()).st_size
                    except OSError:
                        pass
                elif host_adaln:
                    # Drop already-uploaded non-AdaLN spans from page cache so 24.3 GiB AdaLN shards
                    # stay hot in the 32 GiB cgroup RAM for prime() instead of thrashing cold NFS.
                    try:
                        with open(path, "rb") as fd:
                            fsize = os.fstat(fd.fileno()).st_size
                            merged: list[tuple[int, int]] = []
                            for lo, hi in sorted(adaln_spans):
                                if merged and lo <= merged[-1][1]:
                                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                                else:
                                    merged.append((lo, hi))
                            cur = 0
                            for lo, hi in merged:
                                p_lo = (cur + page_sz - 1) & ~(page_sz - 1)
                                p_hi = lo & ~(page_sz - 1)
                                if p_hi > p_lo:
                                    fadvise(fd.fileno(), p_lo, p_hi - p_lo, dontneed)
                                    evicted_bytes += p_hi - p_lo
                                cur = max(cur, hi)
                            p_lo = (cur + page_sz - 1) & ~(page_sz - 1)
                            p_hi = fsize & ~(page_sz - 1)
                            if p_hi > p_lo:
                                fadvise(fd.fileno(), p_lo, p_hi - p_lo, dontneed)
                                evicted_bytes += p_hi - p_lo
                    except OSError:
                        pass

        if is_rank0:
            dt = max(1e-6, time.monotonic() - t_start)
            pf_tag = (
                f", prefetched={prefetched_bytes / 2**30:.2f} GiB ({prefetched_bytes / (1e6 * dt):.1f} MB/s @ {pf_threads}x{pf_chunk // (1024 * 1024)}MiB)"
                if prefetched_bytes > 0
                else ""
            )
            config.log(
                f"fast_loader streamed {part} ({len(files)} shards{pf_tag}, evicted={evicted_bytes / 2**30:.2f} GiB) "
                f"in {dt:.1f}s"
            )

        if host_adaln:
            leaves = model.transformer.adaln_cache._h3_leaves
            live = 0
            for proj in leaves.values():
                if not getattr(proj, "_h3_host_shard", False):
                    continue
                w = proj.linear.weight
                vma = _find_ro_file_vma(w.data_ptr(), w.numel() * w.element_size())
                live += int(vma is not None and vma == getattr(proj.linear, "_h3_mmap_vma", None))
            want = sum(1 for proj in leaves.values() if getattr(proj, "_h3_host_shard", False))
            if live != want or want == 0:
                raise RuntimeError(f"H3 live AdaLN mmap verification failed: {live}/{want}")

    p.wrap(m.DiffusersPipelineLoader, "_get_weights_iterator", wrap)
