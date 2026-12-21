# CANN / PyTorch NPU / vLLM-Omni Ecosystem & Resource Governance Reference

In real Ascend deployments, **~80% of 0-score failures, hangs, and silent slowdowns come from cross-distro ABI mismatches, `torch.inference_mode()` traps, `/dev/shm` limits, container env overrides, and multi-rank collective asymmetry** — not from kernel math.

---

## 1. Cross-Distro ELF64 / GLIBC ABI Hard Gate (Prevents Silent Fallback)

- **Failure Mode**: Compiling `.so` on Ubuntu 24.04 (`GLIBC 2.39`, GCC 13) silently emits `__isoc23_strtol@GLIBC_2.38`, `GLIBCXX_3.4.32`, live `_ZSt21ios_base_library_initv` relocations, and host `RPATH`. On official Ubuntu 22.04 (`GLIBC 2.35`) or openEuler (`GLIBC 2.34`) containers, loaders with fallbacks **do not crash — they silently fall back to slow paths** (costing `2–3+ s`!).
- **Mandatory 3-Layer Defense**:
  1. **Static ELF64 Gate**: Run [../scripts/ascend_elf_abi_gate.py](../scripts/ascend_elf_abi_gate.py) enforcing `EM_AARCH64`, `ET_DYN`, `GLIBC <= 2.34`, `GLIBCXX <= 3.4.29`, `CXXABI <= 1.3.13`, `GCC <= 12.0.0`, `ZERO_RPATH/RUNPATH`, and zero live `_ZSt21ios_base_library_initv` relocs.
  2. **Eager Binding Test**: Load every `.so` with `env -u LD_PRELOAD LD_BIND_NOW=1` so missing symbols fail immediately instead of mid-inference.
  3. **Live `/proc/<pid>/maps` Assertion**: After service startup, scan `/proc/<worker_pid>/maps` and hard-assert `N/N` expected production `.so` files are mapped (`tmp_so == 0`).

---

## 2. PyTorch `torch.inference_mode()` & Host-Sync Landmines

Upstream `vLLM` / `vLLM-Omni` run inference and runner prewarming inside `torch.inference_mode()`.

1. **NEVER read `._version` on an unchecked tensor**:
   - `getattr(t, "_version", None)` **STILL RAISES `RuntimeError: Inference tensors do not track version counter.`** (`getattr` only catches `AttributeError`!). This crashes even when caching is toggled OFF if tagging runs unconditionally.
   - **Safe Pattern**:
     ```python
     with torch.inference_mode(False), torch.no_grad():
         buf = torch.zeros(shape, dtype=dtype, device=device)  # or torch.stack(views)
     buf._cache_id = object()  # NEVER use data_ptr()!
     buf._base_ver = None if buf.is_inference() else buf._version
     ```
2. **Prewarmed reusable buffers silently break caching**: Buffers allocated during `inference_mode()` prewarm have `is_inference() == True`, making `_tensor_ver(buf)` return `None` -> 0% cache hit rate! Wrap ALL buffer allocation sites (shared pool + standalone runners) in `_alloc_tracked_*`.
3. **Cache invalidation & overflow hygiene**:
   - Include strong tensor object refs (prevents Python `id()` reuse) + `(ver, device, dtype, shape, eps)` in cache keys.
   - If ANY weight has `_version is None` (untracked inference tensor), disable caching on both levels so in-place mutation to NaN cannot hit stale cache.
   - Check `all(math.isfinite(x) ...)` on computed FP32 outputs BEFORE writing to cache (finite BF16 like `1e30` can overflow FP32 norm to `Inf`); return raw stats for per-layer fallback without polluting cache.
   - **Unit test requirement**: Always run Python cache tests inside `with torch.inference_mode():` with both `CACHE=0` and `CACHE=1`, plus untracked-weight NaN mutation and `1e30` overflow cases.
4. **Eliminate Hidden Host-Device Syncs**:
   - Audit per-step loops for `.item()`, `.cpu()`, `.tolist()`, `LayerEventPool.drain_all()`. Under `TASK_QUEUE_ENABLE=2`, each drains the entire async NPU queue.
   - Pre-warm immutable per-timestep stats at startup; on cold miss, pack `fin_ok` as an extra column into **one single `.cpu().tolist()`** call.
   - Keep latents in local patch/shard layout across denoising steps (`#152 ZeroBubble`), eliminating `(S-1)/S` redundant `all_gather` + high-dim transpose + dead-token norm/proj compute.

---

## 3. Non-Invasive `vLLM-Omni` Hook Patterns (`sitecustomize.py`)

When container images cannot be modified and evaluators validate the real `vllm serve ... --omni` process tree:

1. **Chain & Lazy-Hook Safely (`spawn` Pickle-Safe)**:
   - Execute any pre-existing container `sitecustomize` first; use `sys.meta_path` Finder/Loader to intercept target modules lazily (never import `torch` during CLI arg parsing!).
   - NEVER monkey-patch `WorkerProc.worker_main` directly (breaks `multiprocessing spawn` qualname pickling). Wrap `WorkerProc.__init__` and `WorkerProc.recv_message` instead, writing child tracebacks to a dedicated log file instead of opaque `EOFError`.
   - Maintain an offline ABI contract verifier (`contracts.py` / `self_check.py`) checking upstream signatures (e.g., 85 functions/classes) before launch.
2. **Survive Default 64 MiB `/dev/shm` (`SIGBUS -7`)**:
   - `vLLM 0.34+` defaults `MessageQueue` to `24 MiB × 10 = 240 MiB/queue` (`720 MiB` across TP2 -> instant `SIGBUS` in 64 MiB containers!).
   - Auto-detect `/dev/shm < 1 GiB` and switch to **asymmetric per-role SHM budgets** (e.g., `broadcast 2×2 MiB`, `result_r1 2×2 MiB`, `result_r0 2×16 MiB` = `40 MiB` total).
   - Return **pre-encoded media bytes** (MP4 `2–6 MiB`) or use **Rank-1 Direct SHM** with `_ShmGuard` / `_ShmOwner` + single absolute join deadline instead of passing raw `145 MiB` `uint8` tensors through IPC.
3. **FastAPI 0.135+ Pure ASGI `/health` & CLI Probing**:
   - Do not patch `route.endpoint` on FastAPI 0.135+. Add a zero-overhead pure ASGI middleware for `/health` JSON responses and reset `app.middleware_stack = None` before `app.add_middleware(...)`.
   - Inspect `vllm_omni/entrypoints/cli/serve.py` in `start.sh` before passing version-sensitive CLI flags like `--init-timeout` / `--stage-init-timeout`.
4. **Eliminate Kunpeng CPU Media Bottlenecks (Non-Power-Wall Free Time)**:
   - Video: Replace `PyAV av.open()` frame counting (`~280 ms/req`) with an **O(1) pure-Python `struct` ISO-BMFF `moov/trak[vide]/mdia/minf/stbl/stsz` parser (`0.05 ms`)**, falling back safely on fragmented `moof/mvex`.
   - Image: Use single-pass 16-thread ARM64 NEON `crc32_combine` FastPNG (`1.66 ms` vs streaming `5.42 ms`).
   - Batching: Lock stable coalescing windows (`adaptive_early = 0`) — one jitter-induced split-batch costs `10+ s`, dwarfing small latency savings.

---

## 4. CANN Runtime, Env Vars, Event Pools & Idle Cache Release

1. **Hard-Assign Critical Env Vars (Never `:-` Against Container Presets)**:
   - Official images often preset `TASK_QUEUE_ENABLE=1`. Using `export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}` silently loses `-38..63 ms/req`! Hard-assign locked runtime vars (`export TASK_QUEUE_ENABLE="2"`) and test locally with `TASK_QUEUE_ENABLE=1` pre-injected in the parent shell.
2. **Clean `ASCEND_CUSTOM_OPP_PATH` Before ACL Init**:
   - Strip conflicting vendor OPPs (`eagle` causes `EZ1009`; unused `mindiesd` adds overhead/symbol clashes) in `start.sh` BEFORE Python/ACL initializes.
3. **CPU Quota & Affinity Discipline**:
   - On 8-core quota pods: `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, `TOKENIZERS_PARALLELISM=false`, `CPU_AFFINITY_CONF=2` (`=1` is `+35..38 ms` slower due to thread-pool clash). Simulate locally with `taskset -c 0-7`.
4. **Dynamic SKU Detection & Symmetric Multi-Rank Consensus**:
   - Never hardcode `20` or `24` AIC cores. Probe real hardware core count at init and broadcast to all kernel loaders.
   - Guard ALL multi-rank init/probe/fallback/SHM/policy paths with symmetric CPU Gloo `_vote` / `_sync_bool_and` (capture local exceptions inside `try/except`, vote unconditionally, then fail/fallback identically on all ranks). Always unit-test with real 2-rank `ProcessGroupGloo`.
5. **Event Pooling & Main-Thread-Only Idle `empty_cache()`**:
   - Reuse persistent per-slot `(ready_event, done_event)` pools (`V29SlotEventPool`); dynamically creating `torch.npu.Event()` across 100+ requests exhausts CANN Event IDs!
   - When an online evaluator runs a scoring model (e.g., VBench `~14 GiB`) concurrently on `Die 1` while the server stays alive, **NEVER call `torch.npu.empty_cache()` from a background daemon thread** (crashes CANN/HCCL). Instead, hook `WorkerProc.recv_message` with `mq.dequeue(timeout=5.0, indefinite=True)` and release cache **on the worker main thread only after `5.0 s` true idle** (`0` jitter during back-to-back waves, `20–28 GiB` freed cleanly for concurrent eval).
6. **NPU Format Hygiene**: Explicitly cast weights to `FRACTAL_NZ (29)` and custom kernel activation pools to `ND (2)` via `npu_format_cast`; wrap any `torch.npu.config.allow_internal_format` toggle in `try...finally`.

---

## 5. Extreme HBM (64 GiB/Die) & Host cgroup (32 GiB) Governance

1. **Exact Binary Units & Full-Sequence Peak Accounting**:
   - Always compute `MiB = bytes / 2**20` (never confuse decimal `385.35 MB` with `367.5 MiB`!).
   - Budget for ALL phases: `1K` + `B=1` max-seq independent buffers (`~1.8 GiB` at `rows_pad=16640`) + `Conc=N` + `Post-Conc B=1`.
2. **Dynamic Reserve Governor Over Hardcoded Counts**:
   - In `start.sh`, explicitly `unset` manual override vars (e.g., `unset H3_DP_RES_LAYERS`) and use `HBM_RESERVE_GB` + `MAX_RES_LAYERS` cap so cross-machine driver overhead gracefully drops 1–2 resident layers instead of OOMing.
3. **Serial Cross-Stage Pool Aliasing (0 Extra Host RAM)**:
   - When Stage B (e.g., single-stream VAE) runs strictly after Stage A (DiT) has consumed all handoff tensors, alias Stage A's dead contiguous slabs (`fa_slab`, `res_b_slab`, saving `~1.72 GiB`).
   - Verify exact element capacity at minimum production `hr` (e.g., `hr=16448`: `4*56*16448*128 == 115136*4096 == 471,597,056`!), start `try:` immediately upon binding (before padding zero / plan lookup), and use **nested `try...finally`** to zero EVERY aliased slab unconditionally.
4. **32 GiB Host cgroup Survival**:
   - Offload huge embeddings (`embed_tokens` `1.48 GiB`) via **read-only file-backed `.safetensors` `mmap`** (`0 anon RSS`, `-742 MiB/Die HBM`, zero TP2 `all_reduce`, with safe non-mutating shard fallback).
   - Cold NFS weight loading: bounded-window multi-thread `libc.pread` (`16T × 4 MiB`, `512 MiB` window) with cgroup **anon-RSS** circuit breaker + `MALLOC_ARENA_MAX=2`.
   - Always log `cgroup memory.current`, `memory.peak`, `memory.stat (rss/cache/shmem/unevictable)`, and `memory.events (oom_kill)` — never rely on `vllm_total_rss` alone.
