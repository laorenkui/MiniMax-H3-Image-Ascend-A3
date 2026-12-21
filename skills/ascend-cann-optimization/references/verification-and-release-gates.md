# Verification, Adversarial Audit & Zero-Defect Release Gates

Follow this 5-layer verification and 12-gate release protocol on every Ascend optimization milestone. Never mark a change "verified" until its corresponding silicon gate passes.

---

## 1. Isothermal ABBA Benchmarking Protocol

Never make engineering decisions from cold single-Die or single-run numbers.

1. **Pre-Burn First**: Run `>= 20–28` warm-up iterations (or `10×B=1` soak) until board temperature and 750 W TDP reach thermal steady state (continuous runs show `+350 ms` to `+2.4 s` monotonic thermal drift!).
2. **Zero-Gap ABBA Symmetry**: Execute `A1 → B1 → B2 → A2` (or `Base → Cand1 → ... → Base_ABBA`) with zero idle gap between arms.
3. **Compile-Cooling Rule**: If an arm triggers a `30–60 s` BiSheng compile, the chip cools by `5–10 °C` and fakes a `~1–1.5 s` gain. Always rerun with warm JIT cache before accepting!
4. **True Metrics Only**:
   - Record **slow-rank `max(t0, t1)` raw wall time**, **dynamic energy `J/L`**, **board power `W`**, **dual-Die clocks `f0/f1`**, **`T_die`**, and **`nan == 0`**.
   - **NEVER rank by `iso = wall * f / f_ref` alone** (false positive when higher power drops `f` on memory/barrier-bound kernels).
   - When reporting E2E deltas across runs, **always disclose exact temperature ranges** (e.g., `55–70 °C` vs `57–77 °C`) and compare against thermally matched runs.

---

## 2. Five-Layer Verification Pyramid

| Layer | Scope | Mandatory Checks |
| :--- | :--- | :--- |
| **L1: Offline Static & ABI** | Code, `.so`, scripts, contracts | `self_check.py` (upstream ABI signatures, zero-quant static scan), [../scripts/ascend_elf_abi_gate.py](../scripts/ascend_elf_abi_gate.py) (`GLIBC<=2.34`, `GLIBCXX<=3.4.29`, `ZERO_RPATH`, zero `\r`, hard-assigned critical env vars). |
| **L2: Formal Sim & CPU/Gloo** | HardEvents, schedules, Python caches, multi-rank | Python HardEvent + data-identity simulator across all cores/tickets/macros; loader macro matrix test; `with torch.inference_mode():` cache/NaN/overflow unit tests; real 2-rank `ProcessGroupGloo` asymmetric-failure & NaN injection tests; **32-layer BF16 cascade PSNR check** for any algebraic transform. |
| **L3: Isothermal Dual-Die ABBA** | Isolated kernel / schedule changes | Pre-burned 2-Die 750 W ABBA; verify `nan == 0`, real `wall`, and dynamic `J/L`; immediate stop-loss on regression. |
| **L4: 1:1 Bare Online-Order E2E** | Exact `bash start.sh` under target constraints | Inject target container traps (`taskset -c 0-7`, preset `TASK_QUEUE_ENABLE=1`), zero extra `H3_*` overrides; run full online sequence (`1K → soak B=1 → Conc=N → Post-Conc B=1`); decode **100% (`N/N`)** outputs (never sample `13/15` and claim `15/15`!); verify deterministic SHA-256 on repeat prompts; run live quality gate (`Chinese-CLIP` / `VBench` on live concurrent card if required); capture full HBM peaks + `cgroup memory.stat/events (oom_kill=0)` + `/proc/<pid>/maps` `N/N` `.so` hit. |
| **L5: Independent Audit & Byte-Verify** | Read-only adversarial review + remote fetch | Independent read-only delta audit (`v_prev` vs `v_next`, unpacking binary `.srcpack` tarballs!); freeze code after gate; verify standalone self-checks inside clean staging dir; fetch raw files back from remote and assert **`diffs == 0`**. |

---

## 3. Independent Adversarial Delta Audit Checklist

Never rely solely on the authoring agent to audit its own release. Run a separate read-only audit pass checking:

1. **Full Tree & Archive Diff**: Diff every text file AND unpack every `.srcpack`/archive member to verify zero unintended diffs.
2. **AscendC Concurrency & Bounds**: Check HardEvent balance on `tickets=0,1,2`, `USE_BT=true/false`, `M=0,1,2,>=3`, `nQ <= PRELAUNCH`, idle cores, workspace upper bounds across all production lengths, and invalid macro combinations.
3. **`torch.inference_mode()` & Cache Safety**: Grep every `._version`, `data_ptr()`, buffer allocation, and cache write for `inference_mode` crashes, untracked weight staleness, and non-finite `Inf/NaN` cache poisoning.
4. **Cross-Rank Collective Symmetry**: Verify every `try/except` before an HCCL/Gloo collective votes symmetrically so no rank can hang.
5. **Memory & Lifecycle Proof**: Recompute exact `MiB = bytes / 2**20`, verify all-phase HBM peaks (`1K`, `B=1`, `Conc=N`, `Post-B1`), verify nested `try...finally` cleanup on any aliased slabs, and verify `unset` of manual HBM override vars in `start.sh`.
6. **Compliance & Documentation Honesty**:
   - Confirm compile-time & runtime locks on forbidden features (quantization, FP16 softmax, approximate M2, sparse attention, cross-request cache, private IPC/SIO).
   - Confirm **zero** forbidden-mode calls even inside startup self-tests.
   - Verify `README.md` / `benchmark.output` match exact code behavior (e.g., "conditional dispatch within same API" vs "in-kernel fallback"), exact `MiB/GiB`, exact `N/N` decoded count, and exact temperatures.

---

## 4. Pre-Release 12-Gate Sign-Off Checklist

- [ ] **G1 ELF ABI**: All `.so` pass [../scripts/ascend_elf_abi_gate.py](../scripts/ascend_elf_abi_gate.py) (`AARCH64`, target `GLIBC/GLIBCXX/CXXABI/GCC`, `ZERO_RPATH`, zero live `_ZSt21ios_base_library_initv`).
- [ ] **G2 Eager Bind & Live Maps**: `env -u LD_PRELOAD LD_BIND_NOW=1` loads all `.so`; live `/proc/<pid>/maps` confirms `N/N` loaded and `tmp_so == 0`.
- [ ] **G3 Dynamic SKU**: Zero hardcoded `20/24` AIC counts; multi-rank consensus fallback verified.
- [ ] **G4 Env Hard-Assign & OPP Clean**: Critical runtime vars (`TASK_QUEUE_ENABLE="2"`, etc.) hard-assigned (not `:-`); conflicting OPPs stripped before ACL init; parent override vars (`unset H3_DP_RES_LAYERS`) cleared.
- [ ] **G5 64 MiB `/dev/shm` & 32 GiB cgroup**: Asymmetric `MessageQueue` / Direct SHM tested; `cgroup rss << 32 GiB`, `oom_kill == 0`.
- [ ] **G6 Event Pool & Main-Thread Idle Free**: Pooled `torch.npu.Event()` survives `70+` consecutive requests; idle `empty_cache()` runs only on worker main thread.
- [ ] **G7 HTTP & Media Contracts**: Pure ASGI `/health` JSON middleware verified; `100%` (`N/N`) media outputs decoded and byte/dimension/quality verified.
- [ ] **G8 L2 & Precision Integrity**: SafeSlot arena persists all tensors (incl. `beta`); 32-layer BF16 cascade / `0-ULP` / quality gate (`CLIP` or `VBench`) passed on frozen tree.
- [ ] **G9 Compliance Zero-Gray-Zone**: Zero forbidden quantization/precision/skipping/hardcoding/self-test invocations; boundary disclosures transparent and accurate.
- [ ] **G10 Freeze-After-Gate**: Zero code edits after final E2E gate passes; `.so` / `.srcpack` SHA-256 matches gate logs byte-for-byte.
- [ ] **G11 Standalone Staging Self-Check**: Clean staging directory (including `tests/` and `assets/`) passes `self_check.py` and CPU/Gloo tests standalone; zero `__pycache__`, secrets, or CRLF.
- [ ] **G12 Isolated Atomic Push + Remote Raw Byte-Verify**: Never overwrite an already-queued submission repo; after push, download raw files from remote (`/resolve/main/...`) and assert **`total == N, diffs == 0, start_sh_cr == 0, lfs_badge == False`**.
