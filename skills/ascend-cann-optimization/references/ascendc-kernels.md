# AscendC & DaVinci v2 (`dav-c220`) Kernel Engineering Reference

Apply these hardware-verified patterns when writing, tuning, or auditing AscendC / CATLASS kernels on Atlas 800T A3 (`Ascend910_9362` 20-AIC / `9382/9391` 24-AIC, `dav-2201`).

---

## 1. Exact On-Chip SRAM & Alignment Budgets

| Resource | Capacity | Hard Engineering Rule |
| :--- | ---: | :--- |
| AIC L1 | `512 KiB` | Standard GEMM double-buffered A/B occupies `[64K, 448K)` (`384 KiB`), leaving `[0, 64K)` and `[448K, 512K)` free when bias-in-L1 (`USE_BT`) is off. FA `2Q` (`Br=256`) uses all `512 KiB` (`256K P ping/pong + 128K K/V DB + 64K Q0/Q1 + 64K K0 prefetch`) — `3Q/4Q` overflows L1 (`672/832 KiB`). |
| L0A / L0B / L0C | `64K / 64K / 128K` | L0C cannot stream directly to AIV UB; handoff MUST go `FixPipe → GM/L2 → MTE2 → UB`. Keeping `Q` resident in `64K L0A` (`2Q` FA) cuts `Q L1→L0A` traffic from `~39 GB` to `1.315 GB`. |
| AIV UB | `192 KiB` | Keep cross-segment FP32 `O_acc` (`carry0/carry1` `64×128`) resident in UB where feasible so GM only passes partial `dO`. |
| L2 Cache | `96 / 168 / 192 MiB` | Working sets exceeding L2 trigger severe HBM thrashing and 750 W clock drop. Keep write-once large outputs UC (`h3_try_disable_l2_cache`) so hot weights and `S/P` stay resident. |
| Cube Alignment | `64 / 256 / 512` | Keep `M % 64 == 0` for `ufOnly` fast paths; NEVER break 256/512 alignment on `S/P` buffers (`pitch=832` caused `+21 ms/L` FixPipe/ND2NZ degradation). |

---

## 2. FlashAttention Patterns (Pure BF16/FP32)

Native CANN 9.2.1/9.3.0 attention (`aclnnLaserAttention`, `NFA/FIA/PFA`) underperforms custom AscendC by `20–45%` on long 4K/video sequences (`S = 16K–50K`) due to oversized GM workspaces, FP32 Cube rescaling, and frequent full-pipe drains. Choose between two proven architectures based on `(S, H, cores)`:

### Pattern A: KV-Outer L1-Resident (`V7/V8 XHEAD+57BAR`) — Best for `S ≈ 16K`, `H = 28/56`
- Partition KV columns across AIC cores (`ceil_div(16448, 20)` aligned to 64 = `832` cols/core = `208 KiB` K/V -> segmented L1-resident across all Q tiles of a head via `KEEPKV + SEGKV + P0PREF + P64MID + XHEAD + UF=2 + PRELAUNCH=3`).
- **True `XHEAD + 57BAR` barrier halving (`111 → 57` barriers/FA56)**:
  - Keep `XHEAD=1` enabled alongside `57BAR=1`.
  - Expand `gLPerCore` from 2 banks to **3 banks (`j % 3`)** while keeping 2-bank `gOAcc (j & 1)`.
  - Trigger finalize at `finTrig = PRELAUNCH - 1` (`t = 2`), emitting `CrossCoreWaitFlag(headDoneFlag) → CrossCoreBarrier<0x0, PIPE_MTE3>() → if (j >= 2) CrossCoreSetFlag(slotFreeFlag) → FinalizeAndZero`.
  - **Mandatory guards**:
    1. Entry eligibility `ilvDepthOk = (nQ > PRELAUNCH)` (prevents deadlock when `S <= 256`).
    2. Final-head `lastLSlot = (M - 1) % 3` MUST be guarded by `R117_ILV_57BAR && R117_ILV_XHEAD` (otherwise `57BAR=1, XHEAD=0` silently reads the wrong bank for `M = 3, 4, 5`).
    3. Size workspace explicitly for `ilvLBanks = 3` (`SP + 2*O + 3*L`).
- **R110 / R118 Exact Mathematical Safety Certificates (Zero Quantization)**:
  - Offline Cauchy-Schwarz / Hölder static upper bounds prove safe layers (e.g., 29/50) directly enter rescale-free M1 with zero runtime cost.
  - Remaining conservative layers run per-head runtime `||Q||_2, ||K||_2, ||V||_inf` + finiteness certification, dispatching safe (~96%) and unsafe heads conditionally inside the same API (`REDUCE → PASS_SAFE → PASS_UNSAFE`) with exact M0 fallback. Hard-lock approximate M2 (`CS_M2 = 0.0`) OFF everywhere including self-tests.

### Pattern B: Q-Outer `2Q` L0Q (`Br=256`, `FFTS+ mode 2`) — Best for Ultra-Long `S ≈ 50K`
- 2× `128×128` Q blocks share one K/V load (`V15_K256 + V15_PV256`) with Q resident in `64K L0A` (`V15_L0Q`).
- Use lock-free `FFTS+ mode 2` hardware flags (`SCORE/PARTIAL` via `PIPE_FIX`, `PROB` via `PIPE_MTE3`), dual-tree interleaved AIV `vadd`/`vmax`, 64-bit bitmask `T9_SKIPO` to skip `alpha` rescale on unchanged 8-row maxes, and `V50_SKIP_DEAD_K` for padding blocks.
- **Dual-SKU Single Binary**: Embed both `20-AIC` and `24-AIC` static dispatch paths in one `.so`, routing dynamically at runtime via detected core count.
- **Power-of-Two Affine Compensation (`BT3`)**: If using hardware FP16 V path with BF16 Q/K/O, verify exhaustively over all `65,536` BF16 bit-patterns and long-sequence FP32 cosine (`>= 0.9993`) + poison-diff `0.0`.

---

## 3. L2-Ring Fused GEMM, MoE & Peeled L1 A-Pinning

1. **Per-AIC 2.5 MiB L2-Resident Ring Fusion (`Mode2` / `CATLASS`)**:
   - Fuse `QKV + FP32 QK-Norm + RoPE + BNSD`, `FC1(Gate+Up) + SwiGLU`, and MoE `GMM1 + SwiGLU` via double-buffered L2 rings + `CrossCoreFlag` handshakes.
   - Verified gains: Mode2 FC2 cuts energy **-33%** vs CANN 9.2.1 `torch.matmul` (`1.895 J` vs `2.827 J`); MoE L2-ring eliminates `466 GB` of `gate_up` HBM roundtrips per video.
2. **L2-Aware GEMM Tiling (`N-Band / Group-M`)**:
   - Sweep `(BN, GM)` under dual-Die 750 W TDP, staying strictly below L2 capacity (e.g., `QKV 28/4, FC1 14/3, AO 21/3, FC2 11/3`).
   - For MoE GMM2 across local/remote experts, align total tile waves modulo actual `aic_cores` (`V115B_WAVE_ALIGN`) to eliminate Cube tail waves on BOTH 20-AIC and 24-AIC SKUs, and split ready-prefix (`RPP stream2`) to overlap downstream Dense+PostNorm with remote expert gather.
3. **Peeled Zero-Branch L1 A-Pinning**:
   - **Rule**: Only apply L1 A-pinning where reuse is **compile-time deterministic** (e.g., paired `Gate → Up` FC1 pinning `kLoop=0,1` in `[0, 64K)` & `[448K, 512K)`, cutting `3.77 GB/B4/L` MTE2). Dynamic ticket-to-ticket pinning (`QKV_L1_APIN`) regressed `+1.43 J/L` on dual-Die despite `81.8%` reuse.
   - **Loop-Peeling Requirement**: NEVER place `kLoop < 2U` checks or ternary L1 tensor selection inside `#pragma unroll for (kp = 0..3)` (causes `+352 µs` Scalar & `+244 µs` MTE1 overhead). Peel `kLoop = 0` and `kLoop = 1` into dedicated compile-time-indexed helpers so `kLoop = 2..K-1` (90%+ of MACs) runs **zero extra branches and compile-time `initC = false`**.
   - **Strict Shape & Macro Guard**: Gate template instantiation tightly (`!USE_BT && K_TILES == 21U`) so short-K / biased paths (e.g., VAE W1 `K_TILES == 4`) are untouched; ban `APIN=1 && MTE2_COALESCE=1` in BOTH C++ `#error` and Python loader `ValueError`.

---

## 4. L2 Address Coloring (`SafeSlot`) & UC Memory Coherence

- **L2 Set-Associative Conflict**: Identical binaries with identical inputs can vary up to **+39%** (`43.98 → 61.19 ms`) purely from physical base-address alignment of `K/V/WS` in L2!
- **SafeSlot Calibration Protocol**:
  1. Mark low-reuse `Q` and final `O` as UC (`L2 bypass`), reserving L2 for `K/V` and `S/P` workspace.
  2. Pre-burn to steady 750 W TDP (`~28` reps).
  3. Calibrate over a **generic, prompt-agnostic shape grid** (e.g., 5 evenly spaced lengths) optimizing slow-rank **`median(max(t0, t1))`**.
  4. **Persist EVERY participating tensor** in the calibrated Arena — including small auxiliary tensors like `beta_fa` (`1.6 MiB`); leaving even one tensor unpinned shifts physical addresses at runtime and breaks the L2 phase!
- **UC Coherence Law**: NEVER mix UC and L2-Cached accesses to the same physical buffer across adjacent kernels (causes stale reads or costly L2 flush-backs). Keep each buffer strictly in one cache domain for its entire lifetime.

---

## 5. 2D/3D VAE Native Format & Zero-Seam Precision

- Keep 3D VAE resident in native **`NDC1HWC0 / FRACTAL_Z_3D`** across fused Conv3D + causal cache + upsample + `RGB uint8` epilogue, avoiding 5D `NCDHW` layout copies.
- Use uniform temporal chunking (`1, 10, 10, 10` for 31 latent frames) to eliminate odd-tail recompilations.
- **Exact Full-Width Global Attention Before Spatial Split**: Never split width with static halo BEFORE a global 2D self-attention `mid_block` (causes `45.11 dB` seam artifacts). Run cheap `mid_block` (`~2%` of VAE FLOPs) at full width on both Dies, then crop along the exact 3×3 convolution receptive-field cone during upsampling (`PSNR 45.11 → 56.07 dB`, max diff `28 → 4`, and lower peak HBM!).
- For 4K tile VAE (`441 tiles × S=261`), fuse `QKV + FP32 RMSNorm + FP32 RoPE + BSND Direct-V` into a single AscendC kernel with lossless `FRACTAL_NZ` permuted weights (`0-ULP`, `-40 ms/img`), and use native `NFA` (faster than `FIA/PFA`).

---

## 6. Mandatory Pre-Compile Formal Verification Protocol

Before submitting ANY AscendC change to NPU compilation:
1. **Write a local Python state-machine simulator** mirroring exact C++ ticket/head/kLoop/event logic:
   - Assert every `HardEvent` (`MTE1_MTE2`, `MTE2_MTE1`, `M_MTE1`, `MTE1_M`, `FIX_M`, `V_MTE2`, `MTE3_V`) stays in `{0, 1}`, never underflows/overflows, and ends in exact initial state across ALL cores (including `myCols == 0`) and ALL `myTickets ∈ {0, 1, 2, 3, ...}`.
   - Assert every L0/UB read sees the exact `(rowOff, mAct, kIdx)` panel expected.
2. **Enumerate all loader macro combinations** (e.g., `192/192` valid accepted / invalid rejected with `ValueError`) and verify JIT cache key hashes ALL `-D` defines + `srcpack` SHA256.
3. **Never ship a cross-core `PIPE_MTE3` read without `CrossCoreBarrier<0x0, PIPE_MTE3>()`**.
4. **BF16 Cascade Accuracy Check**: Any algebraically equivalent BF16 transform (polyphase conv, 3-tap split, rescaling) MUST pass a **32-layer cascaded BF16 PSNR check (`>= 55 dB`)** — single-layer FP64 equivalence hides catastrophic 7-bit mantissa drift!
