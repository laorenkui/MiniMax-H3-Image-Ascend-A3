# MiniMax-H3-Image · Ascend A3 (`v50-PURE-BF16`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Hardware-Atlas_800T_A3_(910C_Dual--Die)-red.svg)](docs/ASCEND_A3_TUNING_KB.md)
[![Precision](https://img.shields.io/badge/Precision-100%25_Pure_BF16%2FFP32_(Zero_Quantization)-brightgreen.svg)](docs/SUBMISSION_REPORT_V50.md)
[![Upstream PRs](https://img.shields.io/badge/Upstream_PRs-7_Submitted-orange.svg)](docs/COMMUNITY_PR_REPORT_ZH.md)

> **100% 严格零量化纯 BF16/FP32 · 昇腾 Atlas 800T A3（双 Die 750 W 功耗墙 / 2×64 GiB HBM / 32 GiB Host cgroup）4K 文生图端到端全栈优化、手写 AscendC 算子库、工程复盘知识库与 AI Agent 昇腾优化技能（Skill）。**
>
> **English TL;DR**: Full-stack, **100% pure BF16/FP32 (zero quantization)** inference optimization for **MiniMax-H3-Image (4096×4096, 50-layer DiT × 6-step PDD + 24-layer 441-tile 2D-ViT VAE + Qwen3-VL-32B)** on **Huawei Atlas 800T A3 dual-die NPU (`Ascend910_9362 × 2`, 750 W TDP, CANN 9.2.1, `vllm-omni@eb8b991`)** — achieving **`13.158 s/img` (`197.372 s` for 15×4K at `Conc=5`)** with exact `50,339,724 B` lossless PNG output and verified `Chinese-CLIP` `0.387–0.389` (`>= 0.375`). Includes hand-written AscendC FA4/GEMM/AIV/VAE kernels, zero-invasion `sitecustomize.py` runtime hooks, A3 profiling probes, deep 910C engineering retrospectives, 7 upstream PRs, and a ready-to-install **`ascend-cann-optimization`** AI Agent skill.

- **原 AtomGit 官方参赛模型仓（完整提交历史公开留档）**：https://ai.gitcode.com/laorenkui/minimax-h3-image-ascend-a3
- **参赛队伍**：`重邮超级无敌宇宙神龙3G芯片`（AtomGit / GitHub：`laorenkui`）

---

## 核心实测成果（Atlas 800T A3 双 Die · CANN 9.2.1 · 100% 零量化）

所有端到端数据均在 **Atlas 800T A3 双 Die（`Ascend910_9362 × 2`, 750 W TDP, 64 GiB/Die HBM, 32 GiB Host cgroup）** 上使用官方完整 127 GiB BF16 权重、以默认 `start.sh` 跑满 `1K → 10× B=1 4K → 4K warmup → 15×4K Conc=5 → Post-Conc5 B=1` 同序验证获得（原始日志见 [`benchmark.output`](benchmark.output)）：

| 指标维度 | 终版 `v50-PURE-BF16` 实测结果 | 说明 |
| :--- | :--- | :--- |
| **15×4K（`Conc=5`）总耗时** | **`197.372 s`**（**`13.158 s/张`**） | 板温 `55–70 °C`，`744.1 W`，`1601 / 1596 MHz`，总能耗 `146.87 kJ` |
| **单图输出校验** | **15/15 精确 `4096×4096`、`50,339,724 B` 无损 PNG** | 全像素解码校验通过，无损 16 线程 ARM64 NEON FastPNG |
| **图像质量（`Chinese-CLIP`）** | **`W1–W3: 0.387384`** / **`W4: 0.389212`** | 使用官方 `OFA-Sys/chinese-clip-vit-large-patch14-336px` 复检（门禁 `>= 0.375`） |
| **双 Die HBM 峰值 / 余量** | **`64,498 / 65,536 MiB`**（余 **`1,038 MiB`**） | Die1 `64,167 MiB`（余 `1,369 MiB`），Hybrid-DP 驻留 `25/50` 对端层 |
| **Host cgroup 内存** | **`rss=12.81 GiB / 32 GiB`**（`oom_kill=0`） | Qwen3-VL `embed_tokens` CPU 全 mmap 省 `741.9 MiB/Die` HBM、0 anon RSS 增量 |
| **4K 24 层 441-tile VAE 解码** | **`489.46 ms/张`**（相对官方 `B=1` `6,221 ms` **`12.7×`**） | 0-ULP 手写 `h3_vae_qkv` + W1/W2/AO 融环 + DiT 空闲池别名复用 |
| **离线门禁与单测** | `self_check.py` **18/18 PASS** · `cpu_collectives.py` **7/7 PASS** | 85 项上游 ABI 契约、192 组 Loader 宏、7,239 组 57BAR 调度全绿 |

---

## 核心技术亮点（750 W 功耗墙下的纯 BF16 极致压榨）

```mermaid
flowchart LR
    A["Cold-NFS V2 异步预热<br/>+ Qwen3-VL 词表 CPU mmap"] --> B["Qwen3-VL-32B<br/>1D Varlen Exact-tlen"]
    B --> C["50L DiT · B4 反相解耦 Hybrid-DP<br/>25/50 对端层驻留 + W4 D_AO 藏 A2A"]
    C --> D["FA4-BF16 V8 (XHEAD+57BAR)<br/>+ R118 逐头动态安全证书<br/>+ Peeled FC1 L1 A-Panel 驻留"]
    D --> E["24L 441-Tile 2D-ViT VAE<br/>0-ULP h3_vae_qkv + DiT 显存池复用"]
    E --> F["Rank-1 Direct SHM<br/>+ 16T ARM64 NEON FastPNG"]
```

1. **FA4-BF16 V8 `XHEAD + 57BAR` 交错 KV-Outer AscendC 内核**（[`kernels/fa4_bf16/`](kernels/fa4_bf16/)）
   - 832 列分段 L1 KV 驻留 + 跨头 `XHEAD` 复用 + 三槽 `gL` 提前归约，将 56 头 FA 的全核 AIV barrier 从 111 次砍至 **57 次（-54 次全局同步）**。
   - 配合 **`R118` 运行时逐头 Cauchy-Schwarz 动态证书**：静态安全层（29/50）零开销直通，保守层（21/50）按真实激活逐头签发安全证书并在同一算子内条件分派，异常头自动精确回退 `M0`。
2. **Peeled Zero-Branch DiT FC1 `128×256` L1 A-Panel 驻留 + `G7_BN_PIPE`**
   - 精准复用 512 KiB L1 中空闲区间常驻 DiT FC1 的 `kLoop=0,1`（`K=512`），在 gate/up 配对计算间免重复 GM 读取，主循环零分支剥离。
3. **B4 反相解耦 Hybrid-DP（`25/50` 对端层驻留）+ VAE 借用 DiT 空闲显存池 + Qwen 词表 CPU mmap**
   - 串行 VAE 复用已释放的 DiT `res_b_slab`（341.25 MiB）与 `fa_slab`（910 MiB）并在 `try ... finally` 完整清零；叠加 Qwen 词表全文件 mmap（省 `741.9 MiB/Die`），在 64 GiB HBM 与 32 GiB Host cgroup 双硬约束下将常驻对端层推至 `25/50`（减少 21.875% HCCS 权重交换）。
4. **0-ULP 24 层 441-tile 2D-ViT VAE 融核（`489.46 ms/张`）**（[`h3_opt/_native/h3_vae_turbo/h3_vae_qkv.cpp`](h3_opt/_native/h3_vae_turbo/h3_vae_qkv.cpp)）
   - 手写 AscendC `h3_vae_qkv` + `W1/W2/AO` 融环 + 流隔离 Plan 缓存，与官方精度 `0-ULP` 对齐。
5. **高并发服务栈与零量化合规铁律**
   - `4+4+4+3` 稳态拼批 + Pair-0 零拷贝早发（`W1 Early Shell`）+ `Rank-1 Direct SHM` + `16T NEON FastPNG`；全链路无任何权重量化、激活量化或算子内部 INT8/FP8 降精度，完整合规披露见 [`docs/SUBMISSION_REPORT_V50.md`](docs/SUBMISSION_REPORT_V50.md)。

---

## 仓库目录导航

| 目录 / 文件 | 内容说明 |
| :--- | :--- |
| [`start.sh`](start.sh) / [`sitecustomize.py`](sitecustomize.py) | 终版 `v50-PURE-BF16` 一键启动入口与无侵入导入钩子（面向 `vllm-omni@eb8b991`） |
| [`h3_opt/`](h3_opt/) | 完整纯 BF16 运行时优化包（DiT B4/W4 调度、VAE Turbo、Qwen Varlen、FastPNG、Cold-NFS V2、`h3_aiv_v7`、`h3_vae_turbo` 及运行时源码包 `h3_sage_v7.srcpack`） |
| [`kernels/fa4_bf16/`](kernels/fa4_bf16/) | 解包可读的 AscendC FA4-BF16 V8 / Peeled FC1 / R118 完整 C++ 源码（199 文件，含原始 `LICENSE`） |
| [`self_check.py`](self_check.py) / [`tests/`](tests/) | 18 项离线 ABI/合规/PNG 门禁 + 独立算子微基准 + TP2 CPU 集合通信测试 |
| [`tools/npu_probe_kit/`](tools/npu_probe_kit/) | Atlas 800T A3 Day-1 环境探针、五段拆解压测与 4K PNG 基准套件 |
| [`skills/ascend-cann-optimization/`](skills/ascend-cann-optimization/) | **可直接安装的 AI Agent 昇腾优化 Skill**（适配 Antigravity / Codex / Claude Code，含 4 篇深度参考手册 + ELF/ABI 门禁脚本） |
| [`docs/`](docs/) | [`SUBMISSION_REPORT_V50.md`](docs/SUBMISSION_REPORT_V50.md)（终版技术报告）、[`ASCEND_910C_ENGINEERING_RETROSPECTIVE.md`](docs/ASCEND_910C_ENGINEERING_RETROSPECTIVE.md)（910C 工程全复盘）、[`ASCEND_A3_TUNING_KB.md`](docs/ASCEND_A3_TUNING_KB.md)（A3 调优知识库）、[`EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)（单变量实验台账）、[`COMMUNITY_PR_REPORT_ZH.md`](docs/COMMUNITY_PR_REPORT_ZH.md)（7 份社区 PR 汇总） |
| [`benchmark.output`](benchmark.output) / [`assets/`](assets/) | Atlas 800T A3 同版本实测日志与 4K 生成样图缩略图 |

---

## 快速上手（Atlas 800T A3 双 Die）

### 1. 环境要求
- **硬件**：Huawei Atlas 800T A3（双 Die `Ascend910_9362 × 2`，2×64 GiB HBM）
- **镜像 / 软件栈**：`quay.io/ascend/vllm-omni:minimax-h3-image-a3`（CANN 9.2.1，`vllm-omni@eb8b991ff692c3c304472044ef18772c65bc7eee`）
- **模型权重**：自行准备官方 `MiniMaxAI/MiniMax-H3-Image` 只读 BF16 权重目录（本仓库不包含任何模型权重）

### 2. 启动推理服务（端口默认 `18089`）
```bash
git clone https://github.com/laorenkui/MiniMax-H3-Image-Ascend-A3.git
cd MiniMax-H3-Image-Ascend-A3
bash start.sh --model-dir /path/to/MiniMax-H3-Image --port 18089
```

### 3. 离线自检（无需 NPU）
```bash
# 指向 vllm-omni@eb8b991 源码树运行全部 18 项离线 ABI / 合规 / PNG / Launcher 门禁
python3 self_check.py --source /path/to/vllm-omni-eb8b991

# 运行 TP2 CPU/Gloo 集合通信与 SP 布局测试
PYTHONPATH=. python3 tests/cpu_collectives.py
PYTHONPATH=. python3 tests/cpu_sp_mod.py
PYTHONPATH=. python3 tests/cpu_triton_layout.py
```

### 4. 一键安装 AI Agent 昇腾优化 Skill（Antigravity / Codex / Claude Code）
本仓库将这次攻坚沉淀的全部昇腾 910C/910B 算子、750 W 功耗墙、L2/HBM/cgroup、ELF/GLIBC 跨容器门禁与 `vLLM-Omni` 适配经验封装成了标准 AI Agent Skill：

```bash
# Google Antigravity
cp -r skills/ascend-cann-optimization ~/.gemini/config/skills/

# OpenAI Codex CLI
cp -r skills/ascend-cann-optimization ~/.codex/skills/

# Claude Code
cp -r skills/ascend-cann-optimization ~/.claude/skills/
```

---

## 反哺上游开源社区（7 份 PR 全景）

我们已将通用算子优化、Bugfix、端到端性能实践与自动化门禁技能拆分为 **7 份零冲突、纯 BF16 合规的上游 PR** 回馈昇腾开源生态（详单见 [`docs/COMMUNITY_PR_REPORT_ZH.md`](docs/COMMUNITY_PR_REPORT_ZH.md)）：

| 仓库 | PR | 主题 |
| :--- | :--- | :--- |
| `MinghuasLab/flash-attention-npu` | [#561](https://github.com/MinghuasLab/flash-attention-npu/pull/561) | Ascend 910C 双向纯 BF16 FA4 `HEAD_MAJOR` / `Brcb` / `W1024` / `STRICT_MAX` 内核优化 |
| `vllm-project/vllm-omni` | [#12042](https://github.com/vllm-project/vllm-omni/pull/12042) | 修复静态图 FIA workspace 漏按 `q_len` 索引及 Ascend 950 ACL decode graph 退化 Bug |
| `vllm-project/vllm-omni` | [#11929](https://github.com/vllm-project/vllm-omni/pull/11929) | NPU 打包纯 BF16 注意力 `FIAS BNSD` 快路径与连续 `V` 回退（`-7.52 s/图`） |
| `vllm-project/vllm-omni` | [#11930](https://github.com/vllm-project/vllm-omni/pull/11930) | 解耦 Eager VAE 批处理与 NPUGraph Bug + 昇腾 910C 原生纯 BF16 2D-ViT VAE 算子栈（`11.36×`） |
| `Ascend/MindIE-SD` | [#1210](https://gitcode.com/Ascend/MindIE-SD/pull/1210) | `attention_forward_varlen` 因果掩码按 `(device, stream)` 缓存、连续 TND 强制与 `cu_seqlens` 严格校验 |
| `Ascend/model-agent` | [#8573](https://gitcode.com/Ascend/model-agent/pull/8573) | 昇腾 A3 `vLLM-Omni` 4K DiT 纯 BF16 调优与合规门禁技能（官方评估 `97/100 Tier 1`） |
| `Ascend/model-agent` | [#10563](https://gitcode.com/Ascend/model-agent/pull/10563) | MiniMax-H3-Image 4K 纯 BF16 终版报告 + 跨容器 ELF/GLIBC ABI 与运行时发布门禁技能（`83/100 Tier 1`） |

---

## 4K 实测样图示例（`v50-PURE-BF16`）

| 雨夜古街（`img_00`） | 赛博重庆（`img_03`） | 东方茶室（`img_09`） |
| :---: | :---: | :---: |
| ![v50_00](assets/v50_00_rainy_street.jpg) | ![v50_03](assets/v50_03_cyberpunk_chongqing.jpg) | ![v50_09](assets/v50_09_tea_room.jpg) |

---

## 开源协议与致谢

- 本仓库主体代码与文档采用 **[Apache License 2.0](LICENSE)** 协议开源；第三方派生组件（`MinghuasLab/flash-attention-npu` BSD-3-Clause、Huawei CANN / CATLASS COSL v2.0）保留其原始版权与许可声明，详见 [`NOTICE`](NOTICE)。
- 感谢昇腾社区、AtomGit、MiniMax、vLLM-Omni 与 MinghuasLab 开源生态维护者们的支持与代码评审。
