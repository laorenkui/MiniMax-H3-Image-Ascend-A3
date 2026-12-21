---
license: apache-2.0
pipeline_tag: text-to-image
language:
  - zh
  - en
base_model:
  - MiniMaxAI/MiniMax-H3-Image
tags:
  - NPU
  - vLLM-Omni
hardware: NPU
---

# MiniMax-H3-Image · Ascend A3 TP2 · `v50-PURE-BF16`（100% 严格零量化纯 BF16/FP32）

本提交面向 **Atlas 800T A3 双 Die（`Ascend910_9362 × 2`，750 W 整板功耗墙，64 GiB HBM/Die，32 GiB Host cgroup）**、**CANN 9.2.1** 与 **`vllm-omni@eb8b991ff692c3c304472044ef18772c65bc7eee`**。服务通过 `sitecustomize.py` 注册运行时导入钩子，由 `start.sh --model-dir <MODEL_DIR> [--port <PORT>]` 前台拉起。

**严格遵守 `2026-12-13` 最新竞赛规则**：全链路 **100% 零量化**（无权重量化、无激活动态量化、无任何算子内部临时 INT8/FP8/W8A8 量化）；完整执行官方 **50 层 DiT × 6 步 PDD × 100% 满密 4K 注意力 × 24 层 441-tile VAE × 精确 `50,339,724 B` 无损 PNG**；无任何层号、Prompt、Seed 或序列白名单特判；官方 127 GiB BF16 safetensors 只读不改。

---

## 一、交付件清单

| 交付文件 / 目录 | 说明 |
|---|---|
| `README.md` | 完整技术说明、交付件清单、全模块精度与合规披露、环境变量清单、同版本双 Die 实测报告 |
| `start.sh` | 一键启动脚本（支持 `--model-dir` / `--port`，LF 行尾，前台 `exec vllm serve`，完整 TP2 纯 BF16 配置） |
| `sitecustomize.py` | 运行时无侵入导入钩子注册入口（针对 `vllm-omni@eb8b991`） |
| `self_check.py` & `tests/` | 18 项离线一致性、纯 BF16 零量化门禁、85 项上游接口签名、4K 无损 PNG 及 TP2 CPU/Gloo 集合通信自检套件 |
| `h3_opt/` | 纯 BF16/FP32 优化包（含 AscendC 源码包 `h3_sage_v7.srcpack`、`h3_aiv_v7/`、`h3_vae_turbo/h3_vae_qkv.cpp` 及各运行时模块） |
| `benchmark.output` | 同版本 `v50-PURE-BF16` 在 Atlas 800T A3 双 Die（CANN 9.2.1）的 Run #1（`soak=2`）与 Run #2（完整线上同序 `--soak-b1 10`）、15/15 全 PNG 解码、双 Die HBM/cgroup 实测及本机 `Chinese-CLIP` 日志 |
| `assets/v50_*.jpg` | 同版本 `v50-PURE-BF16` 实测生成的 4K 样图缩略图（`img_00` / `img_03` / `img_09`） |

---

## 二、核心架构与 750 W 能效优化（相对 `v48` / `v49` 的全部实卡验证增量）

1. **FA4-BF16 V8 真 `XHEAD + 57BAR` 交错 KV-Outer 内核（`R117_INTERLEAVE=1, XHEAD=1, 57BAR=1, FA16=0, PRELAUNCH=3`）**：
   - 在保留 `V7_KEEPKV_SEGKV` 与跨头 `XHEAD=1` 复用的同时，引入三槽 `gL` 缓冲（`j % 3`）与提前 `finTrig = PRELAUNCH - 1` 归约，将每次 56 头 FA 的全核 AIV barrier 由 111 次压至 **57 次（-54 次全局同步）**，并在 `r116Eligible` 入口显式施加 `ilvDepthOk = (r112Nq > PRELAUNCH)` 保护，更新 `R116WorkSpaceSize` 与 4K 尾块自检覆盖；启动自测彻底移除 R110 M2 用例（全生命周期 M2 调用为 0）。
   - 配合 **`R118` 运行时逐头 Cauchy-Schwarz 动态证书（`H3_R118_CERT=1, MODE=m0_only, VEC_REDUCE=1`）**：静态界放行 29/50 层零开销，21/50 保守 M0 层按真实激活每头 `||Q||_2, ||K||_2, ||V||_inf` 及非有限检测逐头签发安全证书，在**同一 API 内按头条件分派（`R118_REDUCE → FA_PASS_SAFE → FA_PASS_UNSAFE`）**，异常头自动精确回退 M0；硬锁 `H3_R110_CS_M2=0.0`。
2. **Peeled Zero-Branch DiT FC1 `128×256` L1 A-Panel 驻留（`H3_V49_FC1_128_APIN=1, GEMM_MTE2_COALESCE=0`）**：
   - 利用 512 KiB L1 中空闲的 `[0, 64 KiB)` 与 `[448, 512 KiB)` 将 DiT FC1（严格限定 `!USE_BT && K_TILES == 21U`，VAE W1 `K_TILES == 4U` 零触碰）的 `kLoop=0,1`（K=512）常驻 L1，在 gate/up 配对计算间免重复读 GM；主循环 `kLoop=2..20` 完整剥离分支，零标量回归，编译期与 Loader 运行期双重拦截 `COALESCE=1` 非法组合。
3. **VAE 复用 DiT 空闲显存池 + Qwen 词表 CPU 零拷贝 mmap，解锁 `res_layers=25/50` 驻留层（`H3_VAE_ALIAS_DIT_POOL=1, H3_TEXT_EMBED_CPU=1, H3_TEXT_EMBED_FULL_MMAP=1, H3_DP_MAX_RES_LAYERS=25, H3_DP_HBM_RESERVE_GB=3.6`）**：
   - 串行 VAE 阶段复用已释放 DiT 共享池中的连续 `res_b_slab`（341.25 MiB）与 `fa_slab`（910 MiB），并在覆盖整个计算/padding/plan 的 `try ... finally` 中嵌套清零完整 `fa_slab` 与 `res_b_slab`；叠加 Qwen3-VL `embed_tokens` CPU 全文件 mmap 绑定（每 Die 实测省 `741.9 MiB` HBM、`0` HCCL all_reduce、`0` 匿名 RSS 增量），将 Hybrid-DP 驻留对端层由 `v49` 的 `18/50` 安全提升至 **`25/50`**（每轮对端交换层数从 32 层降至 25 层，减少 **21.875%** HCCS 权重交换），且在完整 `1K → 10× B=1 → 15×4K Conc=5 → Post-B1` 全序列分阶段快照及 Conc=5 实时采样下双 Die HBM 峰值 `64,498 / 65,536 MiB`（仍保留 **`1,038 MiB`（约 `1.01 GiB`）** 空闲显存）与 `12.81 GiB / 32 GiB` Host 匿名内存（`oom_kill=0`）。
4. **R110 AdaLN 不可变统计缓存优化主机同步（`H3_V50_R110_STATS_CACHE=1`）**：
   - 在 `torch.inference_mode(False), torch.no_grad()` 下构造带独立 `object()` 身份和 `_version` 追踪的 AdaLN stack 与 5 处 runner `adaln_buf`，理论可消除静态时间步重复主机读回（单 rank 至多 72 次同步，未单独打点统计运行时命中率），cache miss 合并为单次 D2H，并对无版本 `norm1` 权重与有限输入溢出产生的 `Inf` 做严格防污染拦截，保持与 `v49` 一致的逐层 R110 策略与 Gloo 共识投票。
5. **B4 反相解耦、W4 `D_AO` 隐藏 `T_A2A`、`G7_BN_PIPE`、24L 441-tile 0-ULP VAE 及高并发服务栈**：
   - 完整继承 `v49` 经双 Die 实卡验证的 `H3_B4_DECOUPLED_AP=2 (swap_slot=ao)`、`H3_W4_DAO_HIDE_A2A=1 + OVERLAP_TMOD=1 + AO_DUAL_A=1`、`G7_BN_PIPE (QKV=28/4, FC1=14/3, AO=21/3, FC2=11/3, FC1_SWIGLU_PIPE=1)`、`h3_vae_qkv` 0-ULP 融核（`489.46 ms/张`，较 `v48` 快 `-39.95 ms/张`）、`H3_EARLY_W1_SHELL=1` + 稳态 `250/420 ms` 拼批（硬锁 `H3_DIT_BATCH_ADAPTIVE_EARLY=0`）、`Cold-NFS V2`、`Qwen3-VL Varlen Exact-tlen` 与 `16T ARM64 NEON FastPNG`（精确 `50,339,724 B` 无损 PNG）。

---

## 三、严格零量化合规与全模块计算精度披露

### 1. 无损权重布局变换（100% 由官方只读权重实时可复现）
- **DiT Linear 权重（`h3_opt/dit_bf16_nz.py`）**：启动加载时直接从官方只读 BF16 safetensors 经 `npu_format_cast(..., 29)` 转为昇腾原生 `FRACTAL_NZ` 物理布局，**零数值舍入、零权重修改、零量化**。
- **VAE QKV 权重与偏置（`h3_opt/vae_turbo.py`）**：仅对官方 BF16 QKV 权重做无损维度重排 `[16, 3, 64, 1024] → permute(1,0,2,3) → [3072, 1024]^T` 并转 `FRACTAL_NZ`，与 `image_vae.py` 数学等价（已验证 `0-ULP`）。

### 2. 修改模块与实际计算精度明细

| 模块 | 修改内容 | 权重 / 激活 / 累加 / 归约精度 | 量化 |
|---|---|---|---|
| `h3_opt/dit_bf16_nz.py` | BF16 FRACTAL_NZ 无损打包与 TP2 分发 | BF16 权重/激活，Cube FP32 累加，跨 Rank FP32 SUM | **无** |
| `h3_opt/dit_sp_mod.py` & `dit_sync_and_refiner.py` | 50L B4 Hybrid-DP AP=2（`res_layers=25/50`）、W4 DAO_HIDE_A2A、R118 证书、VAE 共享池复用、R110 不可变统计缓存 | BF16 主路径，Cube/AIV/跨 Rank 归约全 FP32（永久禁用 BF16 MC2） | **无** |
| `h3_opt/_sage_loader.py` & `h3_sage_v7.srcpack` | FA4-BF16 V8 `XHEAD+57BAR`、Peeled `FC1_128_APIN`、R118 证书、G7_BN_PIPE、FC1 SwiGLU Pipe、W4 Dual-A | BF16 Q/K/V/权重，QK/PV/GEMM 全 FP32 L0C 累加；Softmax/Exp/RowSum/Div/SwiGLU/RMSNorm/RoPE 全 FP32；编译期锁死 `T016_SAGE_INT8=0, T016_FP16_SOFTMAX=0, T020_FAST_EXP=0, R110_BF16_ROWSUM=0` | **无** |
| `h3_opt/_aiv_loader.py` & `h3_aiv_v7/` | 融合调制 `mod_5376`、QKV BNSD、VAE 后处理融合 | BF16 输入/输出，RMSNorm/Scale/Shift/Gate/残差累加全 FP32（详见下方像素阶段披露） | **无** |
| `h3_opt/vae_turbo.py` & `h3_vae_turbo/h3_vae_qkv.cpp` | 441-tile 满批解码、`h3_vae_qkv`、`W1/W2/AO` 融环、流隔离 Plan 缓存、DiT 池别名复用 | BF16 权重/激活，Cube FP32 累加，RMSNorm/RoPE/Softmax/LayerScale/像素反归一化全 FP32（与官方 `0-ULP`） | **无** |
| `h3_opt/qwen_turbo.py` & `hbm_saver.py` | Qwen3-VL-32B 1D Varlen Exact-tlen + `embed_tokens` CPU 全文件 mmap | 原生 BF16 计算，行并行跨 Rank 归约强制 FP32 SUM | **无** |
| `h3_opt/dit_batcher.py` & `api_fast_png.py` | `4+4+4+3` 拼批、W1 Early Shell、Rank-1 Direct SHM、16T FastPNG | 仅做调度与 `uint8` 无损 PNG 编码（精确 `50,339,724 B`），不修改任何模型张量数值 | **无** |
| `h3_opt/fast_loader.py` | Cold-NFS V2 异步 `pread` 页缓存预热与延迟加载 | 纯 I/O 与内存管理，不改权重与计算精度 | **无** |

### 3. 边界精度透明披露（供人工复审核验）
1. **`FA4_BF16_S_BF16=1`**：QK 与 PV 矩阵乘均使用硬件精确 FP32 L0C 累加；中间注意力分数 `S` 落地为原生 BF16 后由 AIV 上转 FP32 执行精确 FP32 Softmax / Exp / RowSum / Div（不含任何 FP16/INT8 量化）。
2. **最终 RGB 像素转 `uint8`**：`h3_aiv_kernels.cpp` 在最终图像输出阶段将像素 clamp 至 `[0, 1]`、乘 `255` 截断为精确整数后再经 `half` 中转至 `uint8`（`0..255` 整数在 FP16 下零舍入误差，仅位于像素导出阶段，不参与任何模型前向计算）。
3. **最终 RGB HCCS 传输视图**：`dit_batcher.py` 中对已生成的 `uint8` 图像像素使用 `.view(torch.int8)` 进行无损原始字节 HCCS 传输，仅做位模式重解释，不涉及量化或算术运算。

---

## 四、`start.sh` 环境变量完整清单

| 环境变量 | 默认值 | 作用与范围 |
|---|---|---|
| `H3_OPT_LEVEL` | `3` | 启用纯 BF16 完整优化栈（`config.py` 硬拒绝任何 W8A8） |
| `H3_R117_INTERLEAVE` / `ILV_UF` / `ILV_FA16` / `ILV_57BAR` | `1` / `2` / `0` / `1` | FA4-BF16 V8 `XHEAD + 57BAR`（57 道全局同步，关闭 16 行高功耗路径） |
| `H3_R117_ILV_PRELAUNCH` / `P0PREF` / `P64MID` / `XHEAD` / `KEEPKV` / `SEGKV` | `3` / `1` / `1` / `1` / `1` / `1` | 832 列分段 L1 KV 驻留与跨头复用 |
| `H3_R117_ILV_MASKED_TAIL` / `SP_SKEW` / `QK256X64` / `S_FP32` | `0` / `0` / `0` / `0` | 750 W 实测回归项均显式关闭 |
| `H3_R110_MODE` / `CS_M1` / `CS_M2` / `V50_R110_STATS_CACHE` | `auto` / `75.0` / `0.0`（硬锁）/ `1` | 静态安全层走 M1；彻底禁用 M2；启用版本安全 AdaLN 统计缓存 |
| `H3_R118_CERT` / `CERT_MODE` / `VEC_REDUCE` | `1` / `m0_only` / `1` | 仅对静态保守 M0 层做运行时逐头认证，异常头精确回退 M0 |
| `H3_V49_FC1_128_APIN` / `V50_QKV_L1_APIN` / `GEMM_MTE2_COALESCE` / `MODE2_C_L2_CACHE` | `1` / `0` / `0` / `0` | 启用 Peeled FC1 L1 A-Pin；按实卡 ABBA 关闭 QKV APIN 与 COALESCE |
| `H3_DECOUPLED_R72` / `DECOUPLED_R72_W4` / `W4_R72_TQKV` / `R113_SLAB_RECLAIM` | `1` / `1` / `1` / `1` | B4/W4 解耦 R72 QKV/FC1 融合与工作区复用 |
| `H3_B4_DECOUPLED_AP` / `DP_MAX_RES_LAYERS` / `DP_HBM_RESERVE_GB` | `2` / `25` / `3.6`（`unset H3_DP_RES_LAYERS`） | B4 半层反相解耦，自动且安全驻留 `25/50` 对端层（实测余量 `1,038 MiB`，约 `1.01 GiB`） |
| `H3_VAE_ALIAS_DIT_POOL` / `TEXT_EMBED_CPU` / `TEXT_EMBED_FULL_MMAP` | `1` / `1` / `1` | VAE 借用空闲 DiT 池并双 slab 清零；Qwen 词表 CPU 全 mmap（省 `741.9 MiB/Die`） |
| `H3_W4_AO_ALLTOALL` / `AO_DUAL_A` / `OVERLAP_TMOD` / `DAO_HIDE_A2A` / `ALIGN64_SPLIT` | `2` / `1` / `1` / `1` / `0` | W4 Full-K FP32 AO、`D_AO` 隐藏 1 段 `T_A2A`、重叠调制 |
| `H3_V47_QKV_BN` / `GM`、`AO_BN` / `GM`、`FC2_BN` / `GM`、`B4/W4N1_FC1_BN` / `GM` | `28/4`、`21/3`、`11/3`、`14/3` | `G7_BN_PIPE` 750 W 实测最优 GEMM N-Band 分块 |
| `H3_V49_QKV_ROPE_CACHE` / `FC1_SWIGLU_PIPE` / `MOD5376_MODE` / `MODOUT_L2_BYPASS` / `MOD_BR_L2_BYPASS` | `1` / `1` / `1` / `1` / `1` | RoPE 缓存、双缓冲 SwiGLU 流水线、Mod5376 整行与 L2 写旁路 |
| `H3_HR_ALIGN` / `STRICT_FP32_REDUCE` | `64` / `1` | 4K 序列 64 对齐保 `ufOnly`；强制跨 Rank FP32 归约 |
| `H3_VAE_QKV_FUSED` / `R72_W1` / `R72_W2` / `R72_AO` / `R72_BN` / `R72_GM` / `PLAN_CACHE` | `1` / `1` / `1` / `1` / `16` / `2` / `1` | 24L Image VAE 0-ULP QKV+FFN+AO 融合与流隔离 Plan 缓存 |
| `H3_EARLY_PAIR0_RELEASE` / `EARLY_W1_SHELL` / `EARLY_PAIR1_RELEASE` / `RANK1_DIRECT_SHM` | `1` / `1` / `0` / `1` | Pair-0 零拷贝早发（含首波独立 shell），关闭 Pair-1 防拆批 |
| `H3_DIT_BATCH_IDLE_GAP_MS` / `EARLY_GAP_MS` / `ADAPTIVE_EARLY` | `250` / `420` / `0`（硬锁） | 稳态 `4+4+4+3` 拼批窗口，禁用自适应收缩杜绝客户端抖动拆批 |
| `H3_QWEN_VARLEN` / `PNG_THREADS` / `PNG_STREAMING` / `ASYNC_CPU_NOISE` | `1` / `16` / `0` / `1` | Qwen3-VL 1D Varlen、16 线程 NEON FastPNG、异步噪声生成 |
| `H3_COLD_NFS_PREFETCH` / `THREADS` / `CHUNK_MB` / `WINDOW_MB` | `1` / `16` / `4` / `512` | 有界多线程 `libc.pread` 冷盘加载加速（cgroup 安全熔断） |
| `H3_SKIP_MINDIESD_OPP` / `PYTHONDONTWRITEBYTECODE` / `TASK_QUEUE_ENABLE` | `1` / `1` / `2` | 清理冗余 OPP、禁止 pyc、昇腾双级下发队列 |

---

## 五、同版本 Atlas 800T A3 双 Die（CANN 9.2.1）实测与质量验证

全部端到端数据均在 **Atlas 800T A3 双 Die（`Ascend910_9362 × 2`, CANN 9.2.1, `750 W` TDP, `32 GiB` cgroup）** 使用 **官方完整 127 GiB 权重** 及 **100% 纯默认 `start.sh`** 实测，15/15 全部生成图像均完整解码校验为精确 `4096×4096`、`50,339,724 B` 无损 PNG；图像语义质量在本机 RTX 5070 Ti 上使用官方 **`OFA-Sys/chinese-clip-vit-large-patch14-336px`** 复检（门禁 `>= 0.375`）：

1. **最终冻结树完整线上同序实测（Run #2，`--soak-b1 10`，`1K → 10× B=1 4K → 4K warmup → 15×4K Conc=5 → Post-Conc5 B=1`）**：
   - **启动与内存**：`SERVER_READY in 550 s`；`res_layers=25/50`（最终默认 `unset H3_DP_RES_LAYERS`、`H3_DP_MAX_RES_LAYERS=25`）；`Qwen3-VL embed_tokens CPU bound (full mmap, saved=741.9 MiB/Die HBM, 0 anon RSS)`；全序列分阶段快照及 Conc=5 期间实时采样双 Die HBM 峰值 **`64,498 / 65,536 MiB`（Die0 余 `1,038 MiB`，约 `1.01 GiB`）、`64,167 / 65,536 MiB`（Die1 余 `1,369 MiB`，约 `1.34 GiB`）**；Host cgroup `rss=12.81 GiB`、`cache=18.91 GiB`、`shmem=0.14 GiB`、`unevictable=0.0 GiB`、**`oom_kill=0`**。
   - **兼容性与复用校验**：`1024×1024` `4.542 s`（`3,147,060 B` PASS）；`10 × B=1 4K` + 4K warmup `16.278 s`（精确 `50,339,724 B`）；`Post-Conc5 B=1` 复用校验 `16.240 s`（精确 `50,339,724 B` PASS）。
   - **`15×4K conc=5` 实测（板温范围 `55–70 °C`，`744.1 W`，`1601.1 / 1596.0 MHz`，`146.87 kJ`）**：**`T_15 = 197.372 s`（`13.158 s/张`，`67.1047 分`）**，**15/15 全部 PNG 完整解码通过**；相对同板 `v49 R3B`（`51–71 °C`, `soak=2`, `197.656 s`）净快 `-0.284 s`，相对 `v49 R3`（`57–77 °C`, `soak=10`, `200.073 s`，该次板温偏高）快 `-2.701 s`；同温 `65–67 °C` 50L 微基准投影（同 v50 树对照模拟 v49 配置，`M0=50`）快约 `0.38 s` 且 W4 动态能耗全场最低（`74.86 J/L`）。
   - **本机官方 `Chinese-CLIP`**：`W1–W3`（10 题）**`MEAN = 0.387384`**（`MIN=0.360049, MAX=0.406310`，`>= 0.375` **PASS**）；`W4`（3 题）**`MEAN = 0.389212`**（`MIN=0.364185, MAX=0.405090`，`>= 0.375` **PASS**）。
2. **首轮新编验证实测（Run #1，`--soak-b1 2`，板温范围 `49–72 °C`，当时默认上限 `H3_DP_MAX_RES_LAYERS=26`，实测驻留 `25/50`）**：
   - 含首次编译 `h3_fa4_bf16_npu`（`52.66 s`）+ `h3_vae_qkv_npu`（`15.22 s`），`SERVER_READY in 426 s`；`15×4K conc=5` 实测 **`T_15 = 197.548 s`（`13.170 s/张`，`67.0754 分`）**，`hbm_peak = [64,497, 64,167] / 65,536 MiB`，`15/15` 全 PNG 解码 PASS，`Post-Conc5 B=1` PASS；本机官方 `Chinese-CLIP`：`W1–W3` **`0.387915 PASS`**，`W4` **`0.387396 PASS`**。
3. **离线门禁与独立审计**：`python3 self_check.py` **18/18 PASS**、`tests/cpu_collectives.py` **7/7 PASS**、13,824 组 APIN HardEvent 模型 0 死锁、192/192 Loader 宏组合校验 PASS、7,239 组 57BAR 调度与 14,593 长度 workspace 边界 PASS、推理核心代码及实卡验收独立审计 **0 P0 / 0 P1 GO**。

### 同版本 `v50-PURE-BF16` 4K 生成样图示例

| 暴雨后江城老街（`CLIP=0.4063`） | 未来赛博朋克重庆（`CLIP=0.4032`） | 中式古典茶室（`CLIP=0.3600`） |
|---|---|---|
| ![v50_00](assets/v50_00_rainy_street.jpg) | ![v50_03](assets/v50_03_cyberpunk_chongqing.jpg) | ![v50_09](assets/v50_09_tea_room.jpg) |
