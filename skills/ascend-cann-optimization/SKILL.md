---
name: ascend-cann-optimization
description: Battle-tested AI engineering rulebook for optimizing, adapting, debugging, and deploying large models (Diffusion, DiT, MoE, VLM/LLM, 2D/3D VAE) on Huawei Ascend NPUs (Atlas 800T A3 / 910C / 910B, dav-c220, dual-Die 750 W TDP), CANN, AscendC / CATLASS, PyTorch NPU (torch_npu), and vLLM / vLLM-Omni. Activate whenever designing or tuning AscendC kernels, diagnosing NPU power-wall / L2 / HBM / 32 GiB cgroup / 64 MiB /dev/shm issues, hooking vLLM-Omni via sitecustomize, verifying ELF/GLIBC ABI or multi-rank HCCL/Gloo safety, or running pre-release Ascend audits and benchmarks.
---

# Ascend NPU & CANN Full-Stack Engineering Rulebook

Distilled from two end-to-end Atlas 800T A3 (`Ascend910_9362/9382/9391`, dual-Die shared 750 W TDP, CANN 9.2.1/9.3.0, `torch_npu 2.10`, `vLLM-Omni`) production optimization campaigns (4K Image DiT + 30B MoE Video DiT). Follow these hard invariants to avoid NVIDIA/CUDA mental-model failures, silent ABI fallbacks, collective hangs, and false benchmark wins.

## Progressive Reference Routing

Load ONLY the reference needed for the current subtask:

| Subtask | Load Reference / Script |
| :--- | :--- |
| AscendC / CATLASS kernel design (FA, GEMM, MoE, VAE, L1/L2/UB, HardEvents, SafeSlot) | [references/ascendc-kernels.md](./references/ascendc-kernels.md) |
| CANN / `torch_npu` / `vLLM-Omni` hooks, `inference_mode`, SHM, HBM, 32 GiB cgroup, Gloo | [references/ecosystem-and-serving.md](./references/ecosystem-and-serving.md) |
| Checking if an optimization idea is already silicon-falsified (32+ proven dead ends) | [references/falsified-dead-ends.md](./references/falsified-dead-ends.md) |
| ABBA benchmarking, 12-Gate verification, adversarial delta audit, atomic release | [references/verification-and-release-gates.md](./references/verification-and-release-gates.md) |
| Auditing `.so` ELF64 GLIBC/GLIBCXX/RPATH ABI & `start.sh` LF / soft-default traps | [scripts/ascend_elf_abi_gate.py](./scripts/ascend_elf_abi_gate.py) |

---

## Core Invariants (Always Enforce)

### 1. Replace CUDA Priors with Dual-Die 750 W Power-Wall Physics

On dual-Die Ascend 910C A3 boards sharing one 750 W package TDP (`P_idle ≈ 179–207 W`, dynamic budget `C ≈ 543–571 W`, hot `77 °C` leakage `+7 W`):

```text
T_layer >= max(T_compute(f_max), E_dyn / (P_TDP - P_static(T_die)))
```

- **Energy-per-op beats single-Die latency under TDP saturation**: Saving Joules raises DVFS clocks across the entire layer. Reject single-Die speedups that add power (`FA16`, `R112_QUAD_Q` atomics, `FP16-QK`, wider blocks); DO test MTE2/HBM traffic cuts on dual-Die even if single-Die unthrottled latency is neutral.
- **Anti-phase dual-Die execution is free power shaping**: Staggering Die 1 by half a layer against Die 0 (`DECOUPLED_AP=2`) collapses dual-Die FA+FA peak overlap (`66 ms/L → ~6 ms/L`) and hides inter-layer weight P2P.
- **Non-power-wall overhead is 100% net wall-clock gain**: When DiT is pinned at 750 W, every millisecond removed outside 750 W saturation (CPU RoPE/preprocess, host-device syncs, IPC/SHM, media encode/decode, `TASK_QUEUE_ENABLE=2`) pays back 1:1.
- **NEVER rank kernels by `iso = wall * f / f_ref` alone**: On memory- or barrier-stalled kernels, higher power drops `f` while worsening `wall`, creating a fake speedup in `wall * f`. Always rank by **pre-burned, isothermal zero-gap ABBA** using **slow-rank `max(t0, t1)` wall time + dynamic `J/L` + `T_die`**. Never compare a compile-cooled run against a hot baseline.

### 2. Non-Negotiable Hardware & Runtime Red Lines

1. **Close the 100% E2E time budget before coding**: Measure real production shapes/scales first. Never invest heavy kernel work in a `< 3%` bucket; verify microbenchmarks match real shapes (e.g., VAE `S=261` not `256`, exact `scale`, profiling flags not disabling fast paths).
2. **Never break Cube/L2/UC invariants**:
   - Preserve Cube alignment (`M % 64 == 0` for `ufOnly`; 256/512 alignment on FixPipe/ND2NZ).
   - Never mix UC (Uncached) and L2-Cached accesses on the same physical buffer across adjacent kernels.
   - Respect L2 capacity (`96/168/192 MiB`): evicting hot weights with write-once outputs or oversized GEMM N-bands causes severe regressions.
3. **Never write AscendC sync/pinning code without a local formal simulator**: Before compiling on NPU, simulate every `(core, idle_core, ticket=0..N, head_count, kLoop, macro_combo)` in Python to prove HardEvent balance and data validity. Enforce invalid macro rejection in BOTH C++ `#error` AND Python loader `ValueError`.
4. **Never touch `._version` blindly under `torch.inference_mode()`**: Upstream `vLLM`/`vLLM-Omni` run in `inference_mode()`. `getattr(t, "_version", None)` still raises `RuntimeError`! Always guard with `t.is_inference()`, allocate version-tracked caches/buffers under `with torch.inference_mode(False), torch.no_grad():`, use `object()` (never `data_ptr()`) as cache identity, and refuse caching untracked weights or non-finite overflow outputs.
5. **Never let multi-rank NPU code fail or fall back asymmetrically**: Wrap local prep/alloc in `try/except`, record `ok_local`, run symmetric CPU Gloo `_vote` / `all_reduce` FIRST, then abort or fall back identically on all ranks.
6. **Never trust soft defaults or cross-distro `.so` builds**:
   - Hard-assign critical env vars in `start.sh` (e.g., `export TASK_QUEUE_ENABLE="2"`, never `:-2` when base images preset `=1`).
   - Run [scripts/ascend_elf_abi_gate.py](./scripts/ascend_elf_abi_gate.py) on every `.so` (`GLIBC <= 2.34`, `GLIBCXX <= 3.4.29`, `ZERO_RPATH`, zero live `_ZSt21ios_base_library_initv` relocs) plus `env -u LD_PRELOAD LD_BIND_NOW=1` and live `/proc/<pid>/maps` verification so zero libraries silently fall back.
7. **Never call `torch.npu.empty_cache()` from a background thread**: Under CANN/HCCL this causes cross-thread crashes. Free idle cache only on the worker main thread (e.g., on `mq.dequeue(timeout=5.0)` idle timeout). Always pool `torch.npu.Event()` objects to avoid CANN Event ID exhaustion.

---

## Standard 5-Step Optimization & Delivery Workflow

### Step 1 — Close Budget & Kill Dead Ends Early
1. Collect E2E stage trace + per-module FLOPs + board power/clock/temperature + exact HBM/cgroup peaks.
2. Check [references/falsified-dead-ends.md](./references/falsified-dead-ends.md) before proposing any kernel, precision, L2, stream, or serving tweak.
3. Compute theoretical ceiling (`ΔE_dyn = C * Δt` in power-wall zones; exact CPU/IPC ms outside power-wall). Drop ideas whose ceiling is `< 50 ms` unless zero-code.

### Step 2 — Design & Pre-Verify Before Burning NPU Hours
- **Kernel work**: Consult [references/ascendc-kernels.md](./references/ascendc-kernels.md). Run Python HardEvent/address simulator + multi-layer BF16 cascade accuracy test (single-layer FP64 equivalence does NOT guarantee 32-layer BF16 PSNR!) before uploading to NPU.
- **Python / Serving / Memory work**: Consult [references/ecosystem-and-serving.md](./references/ecosystem-and-serving.md). Run local CPU tests inside `torch.inference_mode()` AND real 2-rank `ProcessGroupGloo` failure-injection tests.

### Step 3 — Disciplined Silicon Validation
1. Warm-burn board to steady TDP temperature (`>= 20–28` reps or soak).
2. Run zero-gap ABBA (`A-B-B-A`), checking `max(t0, t1)` wall, dynamic `J/L`, `f0/f1`, `T_die`, and `nan == 0`.
3. Enforce immediate stop-loss: kill any variant with NaN, worse dual-Die Joules, or `<= noise` gain. Never stack untested changes together without isolated A/B attribution.

### Step 4 — Full Online-Order E2E & Adversarial Delta Audit
1. Run 1:1 bare `bash start.sh` (zero extra env overrides; simulate target CPU quota via `taskset` and container preset conflicts like `TASK_QUEUE_ENABLE=1`).
2. Cover the complete production sequence (`1K` + `B=1` soak + `Conc=N` + `Post-Conc B=1` reuse + full `N/N` output decode + quality metric + live HBM & cgroup `memory.stat/events` telemetry).
3. Run an independent read-only adversarial delta audit covering every changed file (including unpacked `.srcpack` members) — see [references/verification-and-release-gates.md](./references/verification-and-release-gates.md).

### Step 5 — Freeze & Byte-Verified Atomic Release
1. Run [scripts/ascend_elf_abi_gate.py](./scripts/ascend_elf_abi_gate.py) and standalone self-checks inside a clean staging directory (verifying `tests/` and all assets are packaged).
2. Freeze code after gate passes (zero post-gate code edits; doc-only polish stays outside frozen code).
3. Push to a clean branch/isolated repo, then fetch raw files back from remote and assert **`diffs == 0`, zero `\r` in shell scripts, zero unexpected LFS pointers, and exact SHA match**.
