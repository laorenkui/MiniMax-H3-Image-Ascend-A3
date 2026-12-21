# Silicon-Falsified Dead-Ends & Anti-Patterns (Ascend 910C A3)

Check this library BEFORE proposing or implementing optimizations on Atlas 800T A3 (`dav-2201`, dual-Die 750 W TDP, CANN 9.2/9.3). Every entry below was empirically falsified on real silicon, PMU, or formal precision models across 4K Image DiT and 30B MoE Video DiT campaigns.

---

## 1. 750 W Dual-Die Power-Wall & Frequency Traps

| Falsified Idea | Tempting Intuition | Real Silicon Evidence & Root Cause |
| :--- | :--- | :--- |
| **`FA16=1/2`** (16-row double-buffered AIV Softmax) | Single-Die `-1.4 ms/FA56` (`aiv_vec -22.8%`) | Spikes AIV instantaneous power under 750 W dual-Die TDP, throttling clocks -> net wall regression. |
| **`R112_PREFER_QUAD_Q=1`** (`512×1024` 4-Q FA) | Cuts `-20.4 GB` MTE1; single-Die `-1.9 ms/FA56` | `21,632` atomic Fixpipe O-writes push dual-Die energy `+1.58 J/L`, regressing **`+3.2 s`** E2E. |
| **`#107 FP16-QK` FA** | FP16 QK might save power or time | Power surged **`+14..+45 W`** and degraded VBench quality; conversion/toggle power + narrow range. |
| **`#139E-P1024`** (wider FA block) | Larger tile reduces segment overhead | Added **`+13.9 W`** power -> slower under 750 W TDP cap. |
| **`R117_ILV_PRELAUNCH=4`** (with `57BAR=1`) | Deeper cushion to hide Finalize | Hit 751 W board cap and added **`+0.65 J/L`** W4 dynamic energy (`75.51` vs `74.86`). |
| **`R117_ILV_PRELAUNCH=2`** | Smaller workspace saves L2 | Exposed Finalize stalls (`+5.2 ms` iso regression). |
| **Dynamic `QKV_L1_APIN=1`** (runtime cross-ticket L1 pin) | 81.8% reuse saves `4.64 GB/B4/L` logical MTE2 | Dual-Die Probe #6 energy jumped **`+1.43 J/L`** (wiped out FC1 win); runtime state/L1 contention outweighs MTE2 cut. |
| **24-AIC SKU assumption ("20% faster than 20-AIC")** | 24 cores vs 20 cores = +20% speed | Once custom FA saturates 750 W TDP on 20-AIC, 24-AIC yields only `-59 ms` (same FLOPs/750 W + larger L2 WS `90 → 108 MiB`). |

---

## 2. On-Chip SRAM, L2 Cache & Cube Alignment Traps

| Falsified Idea | Tempting Intuition | Real Silicon Evidence & Root Cause |
| :--- | :--- | :--- |
| **`K1_SP_CONTIG`** (compact `pitch=832` S/P stride) | Eliminate alignment padding in `S/P` | Breaking 256/512 Cube alignment severely degraded FixPipe/ND2NZ: **`+21 ms/L`**, **`+5.5 J/L`**. |
| **`K3/K4_PROJ144`** (`144×224` GEMM tile) | Higher per-tile reuse vs `128×256` | Single-Die 3-proj slower `+5.42 ms/L (+8.2%)`; dual-Die regressed **`+2.4 s`**. |
| **FA `3Q / 4Q` (`H3 / H4`) on `2Q` kernel** | More Q rows share K/V loads | `H3` requires `608–672 KiB` L1 (> `512 KiB`) and `226 KiB` UB (> `192 KiB`); `H4` half-D regressed; K/V traffic savings only worth `~27 ms`. |
| **Oversized GEMM N-Bands (`QKV=42, FC1=28, FC2=21`)** | Reduce A-matrix reloads | Working set overflows 96 MiB L2 -> severe cache thrashing. |
| **Caching write-once outputs (`AO C + Mod L2C`, `V115B_UC_DN_A=0`)** | L2 caching boosts downstream reads | Evicts hot weights/workspace: `AO+Mod L2C` **`+0.99 J/L`**, `V115B_UC_DN_A=0` **`+52.2 ms`**. |
| **Mixing UC and L2-Cached accesses on one buffer** | Fast bypass on write, cached on read | Hardware cache-coherency hazard (stale reads or expensive flush-back); keep one cache domain per buffer. |
| **Calibrating L2 SafeSlot without pinning auxiliary tensors (`beta_fa`)** | Only large `K/V/WS` matter | Leaving `1.6 MiB` `beta_fa` unpinned shifts runtime physical addresses and breaks calibrated L2 set coloring. |

---

## 3. Sync, Correctness & BF16 Numerical Cascade Traps

| Falsified Idea | Tempting Intuition | Real Silicon Evidence & Root Cause |
| :--- | :--- | :--- |
| **`FIN_CHUNK=1`** (chunk-interleaved Finalize without barrier) | Amortize Finalize across Q tiles | Missing cross-core `PIPE_MTE3` visibility caused **177M NaN** in B4 L1..L4. |
| **Naive `57BAR=1` (legacy flag disabling `XHEAD`)** | Halving global barriers saves sync time | Legacy guard silently turned off `XHEAD=1`, causing net loss; must preserve `XHEAD=1` + 3-bank `gL` + `ilvDepthOk`. |
| **`GEMM_MTE2_COALESCE=1`** | Merge A/B MTE2 flags to save scalar ops | Zero wall win and **deterministic `MTE2_MTE1(4)` deadlock** when combined with `FC1_128_APIN=1` on biased VAE W1. |
| **BF16 Polyphase `2×2` Conv2d** | Fuse upsample + conv (exact in FP64) | 7-bit BF16 mantissa compounds across 32 layers -> PSNR crashed to **`44.17 dB`**. |
| **BF16 `conv2d_3tap` temporal split** | Unroll temporal dim into `aclnnConv2d` | 32-layer BF16 cascade PSNR dropped to **`47.11 dB`** (only FP32 `127.4 dB` is accurate). |
| **Global Q reordering (`q_hwt_only`)** | Better spatial locality lowers power | Altered online Softmax reduction order across waves -> **`3.21%`** element bit-diff. |
| **2-Die VAE spatial split BEFORE `mid_block` (`VAE_HALO=4`)** | Split width early to parallelize whole VAE | Truncated global 2D self-attention -> center seam PSNR crashed to **`45.11 dB` (max diff 28/255)**; running cheap `mid_block` (`2%` FLOPs) full-width raised seam to `56.07 dB` and reduced peak HBM `-1.32 GiB`. |

---

## 4. Native Ops, DSLs & Hardware Spec Traps

| Falsified Idea | Tempting Intuition | Real Silicon Evidence & Root Cause |
| :--- | :--- | :--- |
| **CANN 9.2.1/9.3.0 native FA (`NFA/FIA/PFA`, `aclnnLaserAttention`) for long DiT** | Newer CANN might beat custom AscendC | `NFA/FIA/PFA` `15.8–17.2 J/FA` (`59.5 ms`) vs custom V7/V8 `~10.1 J/FA` (`~35 ms`); `LaserAttention` `51.4 ms` vs `v134` `~42 ms`. |
| **CANN 9.2.1 native `torch.matmul` for DiT FC2/AO** | Avoid custom GEMM maintenance | FC2 `2.827 J` vs custom Mode2 `1.895 J` (**+49% more energy**). |
| **VAE attention using `FIA / PFA`** | Newer FA variants beat `NFA` | Slower than native `NFA` on 441-tile `S=261`. |
| **`catlass_cppgen` / `PTO-ISA` for peak 910C kernels** | High-level DSL accelerates dev | `catlass_cppgen` GroupedMatmul `is_support_evg=False`; `PTO-ISA` `TSTORE` caps at `120–173 TFLOPS`. Drop to C++ `dav-c220` AscendC templates for peak kernels. |
| **Hardware DVPP / VENC H.264 video encoding** | Offload MP4 encode from CPU | Official CANN spec explicitly marks **910B/910C VENC unsupported (×)**; always check hardware matrix first! |

---

## 5. Distributed, Stream, Serving & Memory Traps

| Falsified Idea | Tempting Intuition | Real Silicon Evidence & Root Cause |
| :--- | :--- | :--- |
| **Pure TP2 / SP2 for multi-image DiT** | Simpler uniform sharding | **`8.6×` HCCS traffic** vs B4 Hybrid-DP + W4 Mixed. |
| **Over-slicing streams / P2P (`#144/#143/#154–#158`)** | Finer overlap hides communication | Regressed **`+13.7` to `+76.5 ms`** (ACL/HCCL launch & cross-stream sync bubble overhead). |
| **Custom SIO / `aclrtIpcMem` replacing HCCL** | Bypass HCCL latency | Negligible gain vs severe cross-process memory safety and compliance risks; stay on pure HCCL. |
| **Offline EP=2 trace expert rebalancing** | Balance MoE experts across 2 Dies | `Bias-Snake` already balanced at `98.69%–101.61%` across 48 layers; ceiling `< 45 ms` — not worth complexity. |
| **`CPU_AFFINITY_CONF=1`** | Tighter core pinning reduces migration | **`+35..+38 ms` slower** than `CPU_AFFINITY_CONF=2` (conflicts with multi-process/encoder thread pools). |
| **`H3_PNG_STREAMING=1` / `H3_DIT_BATCH_ADAPTIVE_EARLY=1`** | Overlap PNG or shrink batch wait | Streaming PNG `5.42 ms` vs single-pass 16T NEON `1.66 ms`; adaptive early splits batches on minor client jitter (`+10 s` penalty). |
| **Background thread `torch.npu.empty_cache()`** | Free HBM asynchronously when idle | Triggers cross-thread CANN/HCCL crashes! Only free on the worker main thread via `mq.dequeue(timeout)`. |
| **Hardcoding `H3_DP_RES_LAYERS=29..30`** | Maximize resident peer layers | Ignores `B=1` `1.8 GiB` independent peak & cross-host driver variance -> high OOM risk. Always use dynamic `HBM_RESERVE_GB` + verified cap. |
