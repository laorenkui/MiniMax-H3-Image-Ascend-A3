# 昇腾开源生态社区 PR 贡献报告（7 份旗舰 PR 终版）

> **参赛队伍**：`重邮超级无敌宇宙神龙3G芯片`（AtomGit ID：`laorenkui`）  
> **覆盖四层开源生态**：
> 1. **`vllm-project/vllm-omni`**（推理框架层三主炮：`#11929` DiT Attention、`#11930` 2D-ViT VAE、`#12042` 昇腾 910/950 静态图核心 Bugfix）
> 2. **`MinghuasLab/flash-attention-npu`**（底层 AscendC/CATLASS 算子层：`#561` Ascend 910C 双向纯 BF16 FA4 内核优化）
> 3. **`Ascend/MindIE-SD`**（昇腾官方扩散模型算子库层：`#1210` `attention_forward_varlen` 三缺陷修复与全量 CPU 单测）
> 4. **`Ascend/model-agent`**（华为昇腾官方 Model Agent 技能生态层：`#8573` 4K DiT 调优技能 `97/100`、`#10563` v50 纯 BF16 终版报告 + 跨容器 ELF/运行时门禁技能 `83/100`）

---

## 一、7 份开源 PR 终版总览（截至 2026-12-21）

| # | 仓库与平台 | PR 链接 | 核心技术贡献 | 关键验证与评审状态 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `MinghuasLab/flash-attention-npu` (GitHub) | https://github.com/MinghuasLab/flash-attention-npu/pull/561 | Ascend 910C 双向纯 BF16 FA4 通用内核四项优化（`HEAD_MAJOR`、`Brcb` 行广播、`W512/W1024` 破 750 W 功耗墙、`STRICT_MAX`） | Rebase `main@aee9fdc` (`e091320`)，Security Audit `ALLOW`；`aarch64-910B` 连续两轮 100% PASS；`x86_64-950` `3015/3016` 通过（全部 FA4 用例全绿，唯一失败为同期主干共性无关用例 `test_competing_processes_compile_once`） |
| 2 | `vllm-project/vllm-omni` (GitHub) | https://github.com/vllm-project/vllm-omni/pull/12042 | 修复 `OmniStaticShapeAttentionBackend` 漏按 `q_len` 区分 FIA workspace 缓存以及 Ascend 950 ACL decode graph 静默退化回 eager 两处 Bug | Rebase `main@b839226` (`c73fb16`)；DCO & ReadTheDocs **PASS**；`test_static_shape_backend.py` **3/3** + `test_a5_patches.py` **13/13** 全绿，已闭环 ReviewBot 意见 |
| 3 | `vllm-project/vllm-omni` (GitHub) | https://github.com/vllm-project/vllm-omni/pull/11929 | NPU 打包纯 BF16 注意力 `FIAS BNSD` 快路径与连续 `V` 回退（`-7.52 s/图`, `1.81×`），按 `@hsliuustc0106` 意见迁入 `platforms/npu/attention/packed_fias.py` 并三路隔离 | Rebase `main@b839226` (`2c582a0`)；DCO & ReadTheDocs **PASS**；env **12/12**、单测 **15/15** 全绿，已闭环全部 ReviewBot 与维护者意见 |
| 4 | `vllm-project/vllm-omni` (GitHub) | https://github.com/vllm-project/vllm-omni/pull/11930 | 解耦 `--enforce-eager`/`TQ=2` 下 VAE 批处理与 NPUGraph 的上游 Bug + 昇腾 910C 原生纯 BF16 2D-ViT VAE 算子栈（4K VAE `6,221 ms -> 547 ms`, `11.36×`） | Rebase `main@b839226` (`7a49331`)；DCO & ReadTheDocs **PASS**；**68/68** VAE 测试 + **12/12** env 全绿；已获 `@Dong1017` 自动审查代理 **`PR review verdict — PASS`** |
| 5 | `Ascend/model-agent` (AtomGit) | https://gitcode.com/Ascend/model-agent/pull/8573 | 纯新增 16 文件 `vllm-omni-a3-dit-opt` 技能（4 个零依赖 CLI 审计/规划工具 + 19 条单测），填补官方仓 4K Diffusion 调优技能空白 | 官方 `evaluate_skills.py` **`97/100 (Tier 1)`**、`lint_skill` `9/9`、`pytest 19/19`、`ascend-cla/yes` **PASS**、零冲突 |
| 6 | `Ascend/MindIE-SD` (AtomGit) | https://gitcode.com/Ascend/MindIE-SD/pull/1210 | 修复 `attention_forward_varlen` 因果掩码按调用重复分配与 H2D、非连续 TND 视图入慢路径、`cu_seqlens`/QKV 校验不足三类缺陷（关联 Issue `#648`） | `atomgit-bot` 审查 **0 阻塞 / 0 逻辑缺陷**；已按 `@kryocode` 意见补充 NPU 非图捕获同流复用与跨流隔离单测（`451dd3e`）；`tests/UT/layers/flash_attn/*_cpu.py` **256/256 PASSED**；`ascend-cla/yes` & `docs-ci` **PASS** |
| 7 | `Ascend/model-agent` (AtomGit) | https://gitcode.com/Ascend/model-agent/pull/10563 | 纯新增 14 文件：MiniMax-H3-Image 4K 纯 BF16 `v50` 终版调优报告/结构化验证数据 + 全新技能 `ascend-a3-runtime-and-elf-gate`（纯标准库 ELF64 ABI 门禁 + `torch_npu` 运行时 AST 审计） | 官方 `evaluate_skills.py` **`83/100 (Tier 1)`**、`lint_skill` `9/9`、`pytest 8/8`、`ascend-cla/yes` **PASS**；已闭环 `atomgit-bot` 唯一建议（坏 `.so` 异常保护） |

---

## 二、核心实测收益摘要（Atlas 800T A3 双 Die，纯 BF16/FP32 零量化）

| 优化环节 | 基线耗时 | 优化后耗时 | 加速比 / 收益 | 数值精度 |
| :--- | :---: | :---: | :---: | :--- |
| DiT 打包注意力（`S=16450, H=28/Die, D=128`, 300 层） | `16.82 s` (`56.08 ms/L`) | `9.31 s` (`31.02 ms/L`, FIAS BNSD) | **`1.81×` (`-7.52 s/图`)** | `max_abs 2.4e-5` vs FP32 |
| 自研 AscendC FA4-BF16（`W1024 + HEAD_MAJOR + Brcb`） | `32.8 ms/L` (750 W 双 Die) | `26.80 ms/L` (750 W 双 Die) | **`-18.27 s`** (15×4K 单变量实证) | `max_abs <= 7.6e-5` vs FP32 |
| 24 层 441-tile 4K 2D-ViT VAE 解码 | `6,221.2 ms` (`B=1` Eager) | `547.4 ms` (`B=32 + Fused Ops`) | **`11.36×` (`-5.67 s/图`)** | `PSNR 52.61 dB`, `MAE 0.32/255` |
| 终版全链路 `v50-PURE-BF16`（15×4K, `Conc=5`） | 官方基线 `~40+ s/图` | **`197.372 s` (`13.158 s/张`)** | **估算 `67.1047 分`** | 本机 `Chinese-CLIP` `0.3874–0.3892 >= 0.375` PASS |
