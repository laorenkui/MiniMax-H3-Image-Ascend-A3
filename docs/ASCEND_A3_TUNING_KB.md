# 昇腾 Atlas 800T A3（910C）纯 BF16 DiT / 推理工程调优知识库（ASCEND_A3_TUNING_KB）

> **编制日期**：2026-12-09  
> **适用目标**：华为昇腾 Atlas 800T A3（单卡双 Die `Ascend910_9362 / 9382 / 9391`，HCCS 片上直连，61.27 GiB/Die HBM，32 GiB 容器主存上限）上的 **严格零量化纯 BF16** 多模态/文生图 DiT 推理（MiniMax-H3-Image 4K，50L DiT × 6 PDD steps + 24L ViT VAE）。  
> **信息分级口径（严禁混同）**：
> - `【已实机验证】`：来自本团队 CANNLab `Ascend910_9362` 4 轮探针、线上官方评测 `ID 10220 / 10706`、或上游公开实机 910C/A3 复现（均附原始来源）。
> - `【已证实陷阱】`：已实机触发报错、精度劣化或反优化的配置，**严禁在主线开启**。
> - `【待 A3 实机验证】`：有明确源码/文档/算力依据，但尚未在目标线上镜像（`CANN 9.2.1 + triton_ascend 3.6.0`）实测锁定的高潜方向。

---

## 1. 硬件物理边界与环境代差指纹

### 1.1 目标集群与容器硬约束（`【已实机验证】`）

| 维度 | CANNLab 探针环境（`E006`） | 线上官方评测 & Model Agent（`E000` / `ID 10706`） | 工程影响 |
| :--- | :--- | :--- | :--- |
| **芯片型号** | `Ascend910_9362` × 2 Dies | `Ascend910_9391` / `9362` × 2 Dies | 同属 A3 单卡双 Die HCCS 架构 |
| **CANN / 驱动** | `CANN 9.1.0` | **`CANN 9.2.1`** | 9.2.1 内核与 `FIAS v2` / `MC2` 调度可能优于 9.1.0 |
| **PyTorch / `torch_npu`** | `torch 2.10` / `torch_npu 2.10.0.post4` | **`torch_npu 26.2.0 / 2.10.0.post7`** | `npu_fused_infer_attention_score_v2` 均已就绪 |
| **Triton-Ascend** | **`triton 3.2.0`** | **`triton_ascend 3.6.0`** | `3.6.0` 的 `NPUOptions`/`AutoBlockify`/UB 分配更强，且支持 `PR #11857` 实测 `1792` 分块 |
| **预装 Attention 库** | 仅 CANN 原生 + `mindiesd` | 额外预装 **`MinghuasLab/flash-attention-npu@2e532049`**（`flash_attn_npu_4`/`_3`/`flash_attn_npu`） | 线上必须走 `bf16_auto` 自动竞速 `FIAS v2 / v1 / FA4 / FA3 / FA2` |
| **单 Die HBM 上限** | `60.855 GiB` 可用 | `61.27–64 GiB`（`65,536 MiB`） | 官方基线峰值 `65,010 MiB (99.2%)`，纯 BF16 须严控碎片与临时张量 |
| **容器主存 RAM 上限** | — | **`32.0 GiB`（cgroup 硬限 `34,359,738,368 B`）** | `E002a` 实证全量 24.3 GiB AdaLN 卸载直接 `SIGKILL -9`；仅允卸载 ≤ 8 层（~1.9 GiB/Die） |
| **容器 CPU 配额** | — | **8 vCPUs**（宿主机 40 核，配额 `800000`） | 2 Die + FastAPI + PNG 线程池共抢 8 vCPU，慎开激进绑核 |

### 1.2 纯 BF16 算力实测屋顶线（`Ascend910_9362`, `E006` `【已实机验证】`）

- **`8192 × 8192 × 8192` BF16 GEMM 峰值**：ND `5.067 ms`（`216.98 TFLOP/s/die`）；`FRACTAL_NZ (format=29)` **`4.939 ms`（`222.63 TFLOP/s/die`）**。
- **当前已验证纯 BF16 线上里程碑（`ID 10706`, `v5_h3_opt`）**：
  - 15 题 4K（`Conc=5`）总耗时 **`307.27 s`**（`20.484 s/图`，`2.929 张/分`，官方 `CLIPScore = 0.390674 > 0.35`，官方总分 **`48.789104`**，较基线 `15.33` 提分 `+33.45`）。
  - 单层纯 BF16 DiT 构成（CANNLab `64.195 ms/blk × 300 = 19.26 s`，与线上 `20.484 s` 扣除非 DiT `~1.22 s` 吻合至 `0.02 s`）：
    1. **Attention (`FIAS v1 BNSD`)**：`31.021 ms`（`48.3%`，`125.1 TFLOP/s`）
    2. **4× BF16 GEMM + 2× AllGather + 2× MC2 `MM+RS`**：`~27.3 ms`（`42.5%`：`qkv` NZ `8.19` + AG `~1.3` + `out_proj` MC2 `3.31` + `fc1` `11.19` + AG `~1.3` + `fc2` MC2 `5.53` ≈ `30.8 ms` 含重叠/实测合并）
    3. **Triton QKV→BNSD (`2.531 ms`) + BNSD→THD (`0.350 ms`)**：`2.881 ms`（`4.5%`）
    4. **2× `indexed_gate_rms_norm_scale_shift`**：CANNLab `triton 3.2` `~4.43 ms/blk`（`1.33 s/图`）；910C `triton 3.6` 实测约 `~1.4 ms/blk`
    5. **`npu_swiglu`**：`1.345 ms`（`532 GB/s`）

---

## 2. 纯 BF16 Attention 全谱系对比与核心突破

### 2.1 Attention 后端性能与精度矩阵（H3 4K：`H=28/Die, S=16450, D=128`, 3.88 TFLOPs/blk）

| 后端与布局 | 实测 / 来源数据 | 精度与状态 | 结论与落地策略 |
| :--- | :--- | :--- | :--- |
| **`npu_fused_infer_attention_score_v2` (`BNSD_BSND` / `BNSD`)** | `【上游 910C 实测 / 待本机锁定】` `MinghuasLab/flash-attention-npu#375` 在 `Ascend910_9382` (CANN 9.1, `torch_npu 2.10.0.post4`) 实测 `nm_036` (`D=128, 8192/65536`, nonmask BF16) 达 **`144.9 TFLOP/s`**（`7.589 ms` vs FA4 `8.216 ms`，领先 FA4 `8.3%–53%`）；按 `144.9 TFLOP/s` 折算 H3 4K 潜力约 **`~26.8 ms/blk`（省 `-1.27 s/图`）**；叠加 `BNSD_BSND` 免去 `_bnsd_to_thd_bf16` 再省 `~0.10 s/图` | `cos >= 0.999995`；纯 BF16 零量化 | **P0 最高优先级突破口！** 必须纳入 `bf16_auto` 实时竞速与 `exp1` 微基准 |
| **`npu_fused_infer_attention_score` v1 (`BNSD_BSND`)** | `【文档证实支持 / 待实机】` 官方 `hiascend.com` 确认 `Q_S > 1` 支持 `BNSD` 输入直出 `BSND` `[1, S, H, D]`，省去 `_bnsd_to_thd_bf16`（`0.350 ms/blk = 0.105 s/图`） | 纯 BF16 零量化 | 纳入 `bf16_auto` 与 `exp1` |
| **`npu_fused_infer_attention_score` v1 (`BNSD`, `inner_precise=0`)** | `【已实机验证】` CANNLab `Ascend910_9362` 实测 **`31.021 ms/blk`**（`125.1 TFLOP/s`）；线上 `ID 10706` 跑出 `48.79 分` | vs FP32 SDPA **`max_diff = 2.4e-5`** | **当前稳健纯 BF16 基准线 & `bf16_auto` 保底对照** |
| **CATLASS `flash_attn_npu_4` (`FA4`)** | `【待 Model Agent / 线上实测】` 预装于官方评测镜像；源码审计确认 `_flash_attn_forward(..., layout=2, scheduler_metadata=meta, out_=view)` 走零拷贝 BNSD 读 + 原地 BSND 写 + 每请求仅算 1 次 meta | 纯 BF16，受 `max_diff <= 2e-2` 门禁保护 | 已接入 `bf16_auto` 与 `exp1` |
| **CATLASS `flash_attn_npu_3` (`FA3`)** | `【待实测】` `flash_attn_with_kvcache(q.transpose(1,2), ..., cache_seqlens=None, scheduler_metadata=meta)` 走零拷贝 BNSD + 缓存 meta 且无 `.item()` D2H 同步 | 纯 BF16 | 已接入 `bf16_auto` 与 `exp1` |
| **CATLASS `flash_attn_npu` (`FA2`)** | `【待实测】` 仅用 `flash_attn_func(q.transpose(1,2), ..., dropout_p=0.0, causal=False)`（先 `_detect_layout` 识别 BNSD 再 `maybe_contiguous`） | 纯 BF16 | **陷阱**：禁用 `v2.flash_attn_with_kvcache`（C++ L1767 先调 `maybe_contiguous` 破坏零拷贝） |
| **`npu_fusion_attention` (`BNSD`) / `npu_prompt_flash_attention` (`BSND`)** | `【已实机验证】` CANNLab `33.495 ms` / `33.527 ms` | 纯 BF16 | 慢于 FIAS v1 `~2.5 ms/blk`，仅作回退 |
| **`mindiesd` `varlen`（官方默认）** | `【已实机验证】` CANNLab **`56.078 ms/blk`**（非连续 `V` 视图掉入慢核） | 纯 BF16 | 本项目 PR #3 已将之提速 `1.81×` 至 `31.021 ms` |
| **`FIAS v1` `input_layout="TND"`（单文档）** | `【已证实陷阱】` CANNLab 看似 `0.195 ms`，实为未计算/静默错误输出 **`max_diff = 4.94`** | **严重静默损坏** | **严禁使用！** 必须始终校验有限性与 `max_diff <= 2e-2` |
| **`ascend_laser_attention`（MindIE-SD）** | `【已实机验证 / 规则排除】` 实测 `20.89–24.51 ms/blk`，但内部写入 **FP16 GM workspace** 需 `1/256` 缩放 | 非纯 BF16 | 12-08 新规主轨严禁默认开启 |

### 2.2 `FIAS v1` vs `FIAS v2` 精确调用签名（防 `TypeError`）

```python
# FIAS v1 (torch_npu.npu_fused_infer_attention_score)
out = torch_npu.npu_fused_infer_attention_score(
    q_bnsd, k_bnsd, v_bnsd,
    num_heads=heads,
    input_layout="BNSD_BSND",  # 或 "BNSD"
    scale=float(scale),
    pre_tokens=2147483647,
    next_tokens=2147483647,
    sparse_mode=0,
    inner_precise=0,
)

# FIAS v2 (torch_npu.npu_fused_infer_attention_score_v2)
# 注意参数名变化：num_query_heads / num_key_value_heads / softmax_scale！
out = torch_npu.npu_fused_infer_attention_score_v2(
    q_bnsd, k_bnsd, v_bnsd,
    num_query_heads=heads,
    num_key_value_heads=heads,
    input_layout="BNSD_BSND",  # 或 "BNSD"（TND 需额外传 actual_seq_qlen=[Sq], actual_seq_kvlen=[Sk]）
    softmax_scale=float(scale),
    pre_tokens=2147483647,
    next_tokens=2147483647,
    sparse_mode=0,
    inner_precise=0,
)
# 返回值可能为 (attention_out, softmax_lse) tuple，统一取 out[0] if isinstance(out, tuple) else out
```

---

## 3. Triton-Ascend（3.2 / 3.6）与自定义算子融合手册

### 3.1 Ascend 910B / 910C 硬件硬约束（`【已实机验证】`）

1. **UB（Unified Buffer）容量与多缓冲**：单 AIV 片上 UB 仅 ~192 KB（不同版本有效约 192–248 KB）。`triton-ascend` 默认 `multibuffer=True` 会将活跃局部缓冲翻倍导致 `UB_OVERFLOW_MLIR_PLAN_MEMORY_FAILED`。
   - **溢出调优开关**：`num_stages=1`（等效 `multibuffer=False`）是解锁大 tile 或防寄存器溢出的第一手段；另有 `limit_auto_multi_buffer_only_for_local_buffer=True`。
   - **`num_warps` 在 NPU 上不生效**（NPU 非 SIMT warp 调度）。
   - **`enable_dynamic_cv_pipeline` 仅限 Ascend 950**，910B/910C 无片上 CV 直通硬件。
2. **Grid 限制与持久化核**：单维 grid 硬件上限 `uint16 <= 65535`。`TRITON_ALL_BLOCKS_PARALLEL=1` 可由编译器自动折叠大 grid，但不缓存核内不变量（权重、3 行 AdaLN 表、`cos/sin`）；手工持久化 `grid=(num_vectorcore,)`（A3 单 Die 为 48 AIV）才能常驻不变量。
3. **MTE2 访存甜点与 `tl.gather` 禁令**：MTE2 理想连续尾轴 `>= 512 B`（最低 32B 对齐）；UB 无硬件 bank-swizzle，**严禁在热路径用 `tl.gather` 做 RoPE 换位**（`E004` 实证 `fast_qk_rope=2` 用 `tl.gather` 慢至 `28.47 ms`，改分段连续 load/store 的 `_qk_paired_bnsd_bf16` 直接降到 **`2.531 ms`，提速 `11.2×`**）。
4. **【硬核否决】绝不用 Triton-Ascend 重写纯 BF16 FlashAttention**：910B/910C 的 AIC（Cube）与 AIV（Vector）物理分离且无片上 CV 直通流水线，`tl.dot` 与在线 Softmax 须借 HIVM 插同步并往返 GM workspace；`FIAS BNSD` 已达 `125–145 TFLOP/s`（手写 AscendC/Fixpipe 级），Triton-Ascend 无法跑赢。

### 3.2 四大核心非 Attention 算子诊断与落地动作

1. **`indexed_gate_rms_norm_scale_shift`（每图 ~600 次，`[8320, 5376]`）—— `【已验证 1.63× 比特一致突破！】`**：
   - **病灶**：上游 `eb8b991` 将 `H=5376` 向上 pad 到 `block_n = 8192`（浪费 52% 向量宽度与 UB），在 NPU 上严重溢栈；而 `v5` 旧 `triton_mod=2` 拆成 3 个独立核把 HBM 流量从 `358 MB` 放大到 `537 MB`（1.5×），因此默认关闭。
   - **最优解（`vllm-omni` Open PR `#11857` 思路）**：利用 **`5376 = 3 × 1792`**（无掩码、256 元素对齐），单次 Kernel 启动 + **`num_stages=1`**，分 3 个 1792-col tile 计算并常驻 gated residual，再以与上游完全一致的整行归约计算方差并分 3 tile 写出 affine。
   - **Ascend 910C 实测（PR `#11857`）**：**`torch.equal == True`（100% 逐比特一致，9/9 A3 单测 PASS）**；`[15120, 5376]` **`1.242 → 0.763 ms`（`1.63×`）**，`[6144, 5376]` **`0.510 → 0.315 ms`（`1.62×`）**，28 题 4K 像素完全一致。
   - **进一步 `exp2` 探索项（`【待 A3 实测】`）**：在 `3 × 1792` 基础上对比持久化 `grid=(48,)` 缓存 `weight` 与 3 行调制表，看能否压至 `< 0.35 ms`。
2. **`_qk_paired_bnsd_bf16`（`2.531 ms`）+ `_v_bnsd_bf16` + `_bnsd_to_thd_bf16`（`0.350 ms`）**：
   - **严禁把 V 硬塞进 `BLOCK_T=64` 的 QK 核**：同 token 的 Q/K/V 相距 `7,168 B` 无法合并 GM 事务，且吃 UB 迫降 `BLOCK_T=32` 会反劣化至 `2.987 ms`（`-0.137 s/图`）。
   - **`【待 A3 实测】`**：在 `triton_ascend 3.6.0` 上测试 ① `num_stages=1` 解锁 `BLOCK_T=128`；② `TRITON_ALL_BLOCKS_PARALLEL=1`；③ 48-AIV 持久化 + 多头联合读（`H_TILE=4`，连续 `1024 B` 越过 MTE2 512B 甜点且 `cos/sin` 复用提升 4×）。
3. **`npu_swiglu`（`1.345 ms`, `532 GB/s`）**：已接近带宽极限，**保留不动**（不重写、不合入 `fc1`）。
4. **24L ViT VAE Decoder（当前 `B=64` ~0.45 s/图）**：
   - **已立即可落地（零风险）**：① `vae_turbo.py` `NPUExactGraphRunner(max_graphs=2)`（修复 4K `221=64×3+29` 尾批退回 Eager 的 Bug）；② 矢量无损 `_vectorized_assemble_tiles`（CPU 实证 `BIT_EXACT=True, max_diff=0.0`）；③ 避免循环内无意义重复 `cos.to(dtype)`；④ `post_quant_conv` 1×1 `Conv2d(24,24,1)` 等价转 `F.linear`（消除唯一残余 2D 卷积，对 `NPUGraph` 友好）。
   - **`【待 A3 实测，先做 opt-in `H3_VAE_TRITON_3PT=0`】`**：持久化 48-AIV 3-Point ViT Triton 融合（`QK-Norm+Partial-32 RoPE` + `LayerScale+Residual+RMSNorm`，参考 PR `#11835`），待 A3 实测确认收益（上限约 `0.08–0.18 s/图`）与精度后再决定是否默认开启。

---

## 4. GEMM、无损 `FRACTAL_NZ` 与双 Die MC2 / HCCS 通信

### 4.1 4× DiT 线性层实测对比（`Ascend910_9362`, `M=16640`, 纯 BF16 `【已实机验证】`）

| 投影层（Shape `[M, K] @ [K, N]`） | ND `F.linear` | Lossless `NZ` `matmul` | MC2 `MM+RS (aiv)` | 关键发现 |
| :--- | :---: | :---: | :---: | :--- |
| **`qkv_proj`** (`[16640, 5376] → 10752`) | `9.203 ms` | **`8.187 ms`**（快 **`11.0%`**, `-0.305 s/图`） | — | **NZ 收益极大，必开！** |
| **`out_proj`** (`[16640, 3584] → 5376`) | `3.241 ms` | `3.362 ms` | **NZ `3.307 ms`** / ND `3.380 ms` | **MC2 `MM+RS` 几乎 100% 隐藏 ReduceScatter 通信！** |
| **`fc1`** (`[16640, 5376] → 14336`) | **`11.189 ms`** | `11.320 ms` | — | CANN 9.1 上 ND 微胜 `0.131 ms`（9.2.1 上须用 `exp2` 复测 `npu_linear` / ND / NZ，支持按层 `Selective-NZ`） |
| **`fc2`** (`[16640, 7168] → 5376`) | `5.593 ms` | `5.725 ms` | **ND `5.525 ms`** / NZ `5.543 ms` | **MC2 `MM+RS` 通信零暴露；注意 MC2 须预存 `[K,N]` 连续权重防每层 `.t().contiguous()`** |

### 4.2 MC2 `npu_all_gather_base_mm` `507057` 报错根因分析与解禁方案

- **现状（`【已证实陷阱】`）**：`E006` 在 CANN 9.1.0 + `Ascend910_9362` 调用 `npu_all_gather_base_mm(..., comm_mode="aiv")` 触发 `507057 (fftsplus aivector error)`，故 `v5` 默认关闭 `H3_MC2_AG=0`。
- **Scout-2 定位的两大高可能根因**：
  1. **`HCCL_BUFFSIZE` 不足引发 AIV 模式越界/Coredump**：CANN 默认 `HCCL_BUFFSIZE` 约 `200 MB`（旧默认 `100 MB`），而单次 4K AllGather 全量激活 `16640 × 5376 × 2 B = 170.6 MiB`，极易撞穿默认单通道 AIV 缓冲！`vllm-ascend` 官方文档明示：*"If HCCL_BUFFERSIZE too small: Coredump in AIV mode when traffic exceeds allocation"*。
  2. **`comm_mode="aiv"` vs `"ai_cpu"` 限制**：官方手册注明 `npu_all_gather_base_mm` 默认 `comm_mode="ai_cpu"`（且仅 `"ai_cpu"` 声明支持图模式），`"aiv"` 在 `gather_output=False` + CANN 9.1.0 上可能存在核适配限制。
- **`exp2` 实机解禁验证序列（`【待 A3 实测】`）**：在 CANN 9.2.1 线上同构镜像下顺序测试 `HCCL_BUFFSIZE=512` + `comm_mode="ai_cpu"`（ND 权重、`gather_output=True/False`）与 `comm_mode="aiv"`（NZ 权重），若成功隐藏 2× AllGather（`~2.6 ms/blk`）可再省 **`~0.75 s/图`**！

---

## 5. CANN 9.1/9.2 环境变量与 `NPUGraph` 排雷总表

### 5.1 环境变量红黑榜

| 环境变量 / 开关 | 判定 | 实测依据与工程操作 |
| :--- | :---: | :--- |
| **`TASK_QUEUE_ENABLE=1`** | **✅ 必开** | 官方默认；兼容 `NPUGraph`；`E006` 实测 `64.195 ms` 快于 `=2` (`64.961 ms`) |
| **`TASK_QUEUE_ENABLE=2`** | **❌ 禁用** | 与 `NPUGraph` 强冲突直接抛 `RuntimeError`，且 A3 纯 BF16 DiT 实测反而更慢 |
| **`HCCL_OP_EXPANSION_MODE=AIV`** | **❌ 严禁** | **经典陷阱！** 虽部分 LLM/MoE 文档推荐，但 `E001b` 在 A3 DiT 实机已证实其抢占计算核导致 **GEMM 劣化 `2×`**，多流/图模式下还会触发死锁 |
| **`ACLNN_CACHE_LIMIT=100000`** | **❌ 严禁** | **32 GiB 容器杀手！** 会导致 Host RAM 暴涨数十 GB 触发 cgroup `SIGKILL -9`；保持默认 |
| **`HOST_CACHE_CAPACITY`** | **❌ 勿设** | LLM KV 卸载专用，纯 DiT 无收益且吃 32 GiB 容器主存 |
| **`HCCL_CONNECT_TIMEOUT=1200`** | **✅ 推荐** | 防止 127 GiB 权重冷启加载（~600s）期间双 Die HCCL 建链超时（默认 `120s`） |
| **`HCCL_BUFFSIZE=512`** | **🧪 仅测 MC2 AG 时开** | 仅在验证 `npu_all_gather_base_mm` 时测试，常规路径保持默认避免白占 HBM |
| **`CPU_AFFINITY_CONF`** | **⚠️ 慎用（默认 `0`）** | 容器仅 8 vCPU 且有 2 Die + FastAPI + 8 线程 PNG 编码，严禁盲设 `=2`；仅在压测确认下发抖动时 A/B 测试 `0` vs `1` |
| **`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`** | **✅ Eager 必开 / ⚠️ Graph 留意** | Eager 抑碎片极佳；但若开启 `NPUGraph` 遇错误码 **`207005`**，须切回 `expandable_segments:False,max_split_size_mb:256` |
| **`ATB_MATMUL_SHUFFLE_K_ENABLE=1` / `ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=1`** | **✅ 沿用默认** | 仅对 ATB (`libnnal`) 生效，对 `aclnn`/Triton 无影响，保持官方默认即可 |
| **`allow_hf32` / `cube_math_type`** | **ℹ️ 保持默认** | 纯 BF16 MatMul 下 `KEEP_DTYPE(0)` 与默认 `ALLOW_FP32_DOWN_PRECISION(1)` **均走原生 BF16 Cube，零精度差且速度一致**；关闭 `allow_hf32` 只会让 FP32 VAE 变慢 |

### 5.2 `NPUGraph` / `ACLGraph` 避坑与收益上限

- **四大已知坑**：① 禁 `TASK_QUEUE_ENABLE=2`；② 严格收敛到 **1 个静态 Shape 桶**（防 `torch_npu` Capture Stream 泄漏触发 `EE1023`）；③ 图内多流/HCCL 必须在 `capture_end` 前全部 `wait_event` 汇合回主流（否则报 `107025`）；④ 服务多线程场景优先用 `capture_error_mode="thread_local"`，并确保 Triton 核不使用未纳管 `mempool` 的 `NPUWorkspaceAllocator` 且先 Warmup ≥1 次。
- **真实收益上限（`【已实机验证】`）**：DiT 是算力受限而非下发受限，CANNLab 实测 50 层整图 Replay `63.750 ms/blk` vs Eager `64.195 ms/blk`（单层省 `0.445 ms`，全图净上限约 `~0.13–0.8 s`）；VAE 端 `B=32` 实测 Eager `89.9 ms` vs Graph `90.8 ms`（无收益）。均保持 opt-in (`H3_DIT_NPUGRAPH=0`, `H3_VAE_NPUGRAPH=0`)，待 Model Agent 实测端到端净收益后再决定。

---

## 6. 双 Die 并行架构定案与端到端长尾排查

### 6.1 为什么坚守 `TP=2 + SP-MOD`，绝不切回 `Ulysses SP=2`（`【已实机验证】`）

| 指标（Atlas 800T A3 双 Die, 纯 BF16 4K） | **`TP=2 + SP-MOD`（`v5_h3_opt` 现行）** | **上游 `Ulysses SP=2 + DLO`（PR `#11682`）** |
| :--- | :--- | :--- |
| DiT 单 Die 常驻权重 | `~29.1–29.6 GiB`（仅卸 8 层 AdaLN，稳态 100% 命中缓存 **0 ms**） | 全常驻 `~61.9 GiB` 必 OOM → **被迫开 DiT DLO** |
| 6 步总 HCCS 流量（单 Die） | 暴露仅 2× AG **`~51.2 GiB`**（2× RS 被 MC2 硬件零耗时隐藏） | 激活 `68.25 GiB` + **DLO 权重搬运 `~180 GiB` = `248 GiB`（`4.8×`！）** |
| **A3 端到端实测** | **`20.484 s/图`**（15×4K, **`Conc=5`** 线上实测） | **`24.01 s/图`**（4K, **`Conc=1`** 官方文档实测） |

### 6.2 其余非 DiT 环节核查

- **API PNG + Base64 JSON**：`v5_h3_opt/h3_opt/api_fast_png.py` 已实现 8 线程并行 Adler-32 无压缩 PNG + 8 线程 3 字节对齐并行 Base64 直拼 JSON（本机 4K `168 ms → 118 ms`）+ `asyncio.to_thread` 异步响应（`Conc=5` 完全隐藏于 NPU 推理间隙）。**查漏点**：上游 `api_server.py` 的 `/v1/images/edits` 未走 `_build_image_generation_response`，后续若有 Edit 评测可顺手补齐；当前赛题 15 题正式评测全为 `/v1/images/generations`。
- **`_noise_rows` / `pixels.cpu()`**：属 `< 0.05 s/图` 级长尾，优先级低于 Attention 与 Mod 核。

---

## 7. 合规红线与社区贡献奖 PR 撞车核查

### 7.1 绝对合规红线（2026-12-08 官方规则）

- **严禁**：W8A8 / INT8 / INT4 / FP8 / NVFP4 / MXFP4 量化（含动态量化）；FP16 降精 Serving（PR `#11843`）及 FP16 LaserAttention 主轨默认开启；TeaCache / `cache_dit` / `reference_kv_cache` 跨步跳算；VSA / RainFusion 稀疏近似；跳步、跳层、改分辨率或区分性能/CLIPScore 两套配置。
- **合规允许**：无损 `FRACTAL_NZ` 重排（`max_diff = 0.0`）、算子融合（Triton / `FIAS` / `CATLASS` / `MC2` / `npu_swiglu`）、SP-MOD 等价切分、精确缓存（Refiner / RoPE / AdaLN）、VAE 批量解码与向量化比特一致拼图、无损异步 PNG/Base64。

### 7.2 上游 `vllm-omni` Open PR 撞车矩阵（截至 2026-12-08）

| 我方准备的 PR | 目标文件 | 上游撞车状况 | 行动建议 |
| :--- | :--- | :--- | :--- |
| **PR001**（并行 Adler-32 PNG + 异步直出 JSON） | `image_api_utils.py`, `api_server.py` | **⚠️ 高度撞车 Open PR `#11836`**（`sweetcornna` 已提相同思路并完成 `main` rebase） | 提 PR 前须核实 `#11836` 状态；若已合入或评审中，避免重复提交或改为补充 `/v1/images/edits` 差异化增量 |
| **PR002**（`laser_direct` FP16 BNSD） | `flash_attn.py` | 归档（属 FP16 Laser 专轨） | 保持 `ARCHIVED_ALT` |
| **PR003（纯 BF16 `FIAS BNSD` + 连续 `V` 修复，`1.81×`）** | `vllm_omni/diffusion/attention/backends/flash_attn.py` | **✅ 零撞车！** 与 `#11835`（VAE）、`#11836`（API）、`#11857`（Mod）、`#11693`（VAE）、`#11839`（`minimax_h3_image.py`）**完全无文件重叠**！ | **社区贡献奖第一王牌 PR！** 待提交前再扫一次 `flash_attn.py` 新 PR，可顺手追加 `FIAS v2 / BNSD_BSND` 实机实证数据使其更具含金量 |

---

## 8. 冲刺行动路线与分数预期（严格纯 BF16）

| 优先级 | 优化项 | 风险 | 状态 | 预期单图收益 | 预期分数跃迁（基于 `48.79`） |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **P0-1** | **`FIAS v2` (`BNSD_BSND` / `BNSD`) + `FIAS v1` (`BNSD_BSND`) + `FA4/FA3/FA2` 全自动竞速 (`bf16_auto`)** | **极低**（实时 FP32 精度门禁 `<= 2e-2` + 双卡 Gloo 投票 + 保底回退 `FIAS v1`） | **立即可离线合入** | 若 `FIAS v2` 在 9.2.1 命中 `144.9 TFLOP/s` 档：**`-1.0 ~ -1.4 s/图`**；若仅 `BNSD_BSND` 生效：**`-0.08 ~ -0.10 s/图`** | **`+2.5 ~ +3.5 分`**（若命中 `v2` / `FA4` 加速） |
| **P0-2** | **DiT `5376 = 3×1792` 分块防溢栈 Triton 调制核（`num_stages=1`，PR `#11857` 原理）** | **极低**（已在 910C `triton 3.6` 实证 `torch.equal == True` 9/9 PASS，且包 `_try` 自动回退） | **立即可离线合入** | **`-0.16 ~ -0.50 s/图`**（逐比特等价） | **`+0.4 ~ +1.25 分`** |
| **P0-3** | **VAE `B=64` + 向量化拼图 + `max_graphs=2` + `post_quant_conv -> F.linear` + 并行 Base64** | **极低**（全离线逐比特验证） | **`B=64` / 拼图 / Base64 已落；立即补 `max_graphs=2` + `F.linear`** | **`-0.15 ~ -0.25 s/图`** | **`+0.4 ~ +0.6 分`** |
| **P1（待拿到 A3 卡）** | **`exp2` 实机突击**：① `HCCL_BUFFSIZE=512` + `MC2 AG+MM (ai_cpu/aiv)` 解禁 `507057`；② `Selective-NZ` / `npu_linear` 复测；③ `H_TILE=4` 持久化 QKV & 48-AIV Mod；④ 50L `NPUGraph` + VAE 3-Point Triton (`H3_VAE_TRITON_3PT=1`) | 中（须实机测速与 Golden 像素比对） | **脚本已装入 `a3_pack`，等 `02:05` 抢到卡即跑** | 叠加潜力 **`-0.8 ~ -1.5 s/图`** | **`+2.0 ~ +3.7 分`** |

> **现实口径总结**：仅靠今天就能离线落地并带自检门禁的 **P0-1 + P0-2 + P0-3**，保守预期将把纯 BF16 成绩从 `48.79 分`（`20.48 s/图`）推至 **`50.0 ~ 53.5 分`（`18.6 ~ 20.0 s/图`）**（具体取决于线上 `CANN 9.2.1` 下 `FIAS v2` / `FA4` 实测是否突破 `31.02 ms`）；若抢到 A3 卡再叠加 **P1** 解禁 `MC2 AG+MM` 与持久化 QKV/Mod，纯 BF16 稳健冲刺区间在 **`53 ~ 56+ 分`（`17.5 ~ 18.8 s/图`）**。


---

## 9. Wave-2 深度增补：910C 微架构、严格合规屋顶线与隐藏优化点（2026-12-09）

### 9.1 `Ascend910_9362`（20 AIC / 40 AIV）微架构精确档案与线上卡档位实锤
- **`Ascend910_9362` 单 Die 实证规格**（GitCode CANN `Ascend910_9362.ini` + `arXiv:2506.12708` + `E006` 实测）：
  - **算力核**：**`20 AIC (Cube) + 40 AIV (Vector)`**（满血 910C 为 `24 AIC / 48 AIV`）；推演 20-AIC 理论峰值 `~270–295 TFLOP/s/die`，因此咱们在 `E006` 测得的 `qkv` **`234.9 TFLOP/s`** 与 `8K³ NZ` **`222.63 TFLOP/s`** 实际已达 **~78–83% 硬件 MFU**！
  - **关键启示**：持久化 Triton 核在 `9362` 上应实测 **`grid=(40,)` vs `grid=(48,)`**（避免 48 blocks 在 40 AIV 上触发 2 波 tail-wave 拖尾！）。
  - **存储与通信引擎**：`L2 = 192 MB/Die`，`L1 = 512 KB`，`L0A/L0B = 64 KB`，`L0C = 128 KB`，`UB = 192 KB/AIV`，`HBM = 64 GiB @ 1.6 TB/s/Die`（AIV 实测 `532–678 GB/s`），**`2 SDMA/Die`**（独立数据搬运引擎，不抢 AIC/AIV 核），HCCS 双向 `392 GB/s/Die`（实测 `178.9 MB` 集合通信有效 `90–140 GB/s`）。
  - **Fixpipe 硬件边界**：支持 `NZ↔ND`、`FP32→BF16` inline Cast、Bias、ReLU；**不支持**任意维 Transpose（`QKV→BNSD`）和超越函数（`SiLU/Softmax` 必须走 AIV）。
  - **线上评测卡档位实锤**：虽然官方镜像环境变量写 `SOC_VERSION=ascend910_9391`，但同平台 Model Agent 硬件指纹返回 `Ascend910_9362`，且 CANNLab `9362` 单层预测（`20.48 s/图`）与线上 `ID 10706` 实测（`20.484 s/图`）误差仅 `0.02 s`——说明线上极高概率同样运行于 **`20 AIC / 40 AIV` 档位**，唯一明确代差在于线上搭载 **`CANN 9.2.1 + triton_ascend 3.6.0 + flash-attention-npu`**。

### 9.2 严格零量化纯 BF16 物理极限 vs 工程上限（第一性原理 Roofline）
- **单图精确工作量（单 Die）**：DiT Cube **`3,087.5 TFLOP`**（`4×GEMM 1,923.7` + `Attn 1,163.8`）+ VAE **`48.02 TFLOP`** + 显式 AIV/布局 HBM **`644.8–715.9 GB`** + 双 Die HCCS **`53.67 GB` 暴露 AllGather**（`53.67 GB` ReduceScatter 已被 MC2 100% 隐藏）。
- **绝对物理光速下界（100% 峰值无损耗）**：20-AIC 档 `~10.6–11.6 s/图`（`71–73 分`）；24-AIC 满血 `~8.34 s/图`（`79 分`）。
- **真实工程可触达上限（`20-AIC` 单卡双 Die 严格合规纯 BF16）**：
  - **现实稳健冲顶区间**：**`53.5 – 56.2 分`（`17.5 – 18.6 s/图`，15 题 `262.5 – 279 s`）**；
  - **20-AIC 物理工程绝对天花板**：**`~56.7 – 57.5 分`（`~17.0 – 17.3 s/图`）**（`58–60+ 分` 在严格零量化纯 BF16 的 20-AIC 硬件上物理上几乎无法突破；此前 `61.56 / 66.68 分` 是旧规 W8A8 + FP16 Laser 跨出纯 BF16 屋顶线的结果）。

### 9.3 Wave-2 新挖出的高价值纯 BF16 源码级优化清单（及明确否决项）
- **✅ 新增高潜项（排入 A3 实机验证队列）**：
  1. **消除 `3×1792` Mod 核的 `89.4 MB/次` GM 重读（`53.1 GB/图`！）+ 持久化 `grid=(40,)` + 步内预乘 `eff_scale = norm.weight * (1 + scale)` + 补齐剩余 18 次 Mod**：在 UB 内直接累加 `sum(updated0²) + sum(updated1²) + sum(updated2²)` 省去整行重读（误差 `< 1 ULP`，`cos >= 0.9999999`），再省 **`~60–120 ms/图`**。
  2. **`16512` 静态单桶替代 `16640`（`dit_sp_mod.py`）**：TP2 + NZ + MC2 仅需 `rows % 32 == 0`，若确认评测集 `text_len <= 128`（`used <= 16512`），保留单一静态桶防碎片的同时砍掉 `128` 个无效 padding rows，白捡 **`~74 ms/图`**。
  3. **消除 `denoise_loop.py` 步间 `torch.unique(timesteps)` 隐式 D2H 同步 + 空 `audio_x_base.clone()` + `final_layer` 有效行切片**：预计再省 **`~15–35 ms/图`**。
  4. **VAE 尾部精修**：替换非连续 `F.sdpa` 为 `FIAS`（`BSND` / `BNSD_BSND`）+ 运行时合一 `post_quant_conv (24→24)` 与 `x_embedder (24→1024)` + 去掉 `pipeline_minimax_h3_image.py:778` 同步 `.cpu()` 让 `WorkerProc._async_output_loop` 的 `d2h_stream` 真异步生效：合计再省 **`~60–140 ms/图`**。
  5. **探测 `torch_npu.npu_ffn` 与 `aclnnFusedInferAttentionScoreV3`**（CANN 9.2 新增算子，先在微基准里测通与精度校验，不盲开）。
- **❌ 明确否决项（绝不浪费 6 天宝贵时间）**：
  - 否决 **CATLASS / PyPTO / TileLang-Ascend / BiShengIR** 重写规则纯 BF16 GEMM（`aclnnMatmulWeightNz` 已跑出 ~80% MFU，开源 DSL 既无反超实证又有严重编译/版本耦合风险）。
  - 否决 **`TorchAir` GE / `SuperKernel` / `torch.compile`**（冷启编译动辄数十分钟必超时、`AI Core Error 271`、且遇到自定义 Triton/CATLASS/MC2 算子即打断融合；坚持原生 50L `NPUExactGraphRunner`）。
  - 否决 **Token-Chunk 2 块双流 `AllGather` 重叠**：TP2 切块 `AllGather` 产生 `[Rank0_c0, Rank1_c0]` 交错行序，强制每块额外重排 `568 MiB`（`1.14 GB/blk` HBM 访存）+ 双倍读权重（`257 MiB` > 192 MB L2）+ 双倍 HCCL 启动延迟，**定量算账为净负优化 `-0.1 ~ -0.7 ms/blk`**；隐藏 `AllGather` 唯一正解仍是解禁硬件级 **`MC2 npu_all_gather_base_mm`**！
  - 否决改造 `Qwen3-VL` TextEncoder QKV 拆分（仅 `86 ms`，上限 `< 0.06 分` 且改变 BF16 舍入）。

---

## 10. 2026-12-09 深夜实机攻坚突破：750 W 封装功耗墙、`h3_fa4_npu`、全量 MC2 与 CANN 9.2.1 排雷实录（`【已实机验证】`）

### 10.1 Atlas 800T A3 双 Die `750 W` 共享封装 TDP 硬墙（第一性原理发现）

- **实测证据（Model Agent `Ascend910_9362 × 2`，CANN 9.2.1，`S=16450, H=28, D=128`）**：
  - **单 Die 独立跑 `h3_fa4_npu` (`W512` regular Q)**：20 轮恒定 **`24.213 ms`**（`[24.22, 24.22, 24.21, 24.21, 24.22 ... 24.21]`，零抖动）。
  - **双 Die 并发跑 `h3_fa4_npu` (`W512` regular Q)**：前 3 轮满频 **`[24.20, 24.19, 24.18]`**，第 4 轮起触及 **`750 W` 共享封装功耗硬上限（`npu-smi` 实时读数 `749.6 W`, `53°C`）**，硬件 PMU 动态降频 ~10% 至 **`26.58–26.82 ms`**，且功率滑窗回落耗时 ~15 ms，波及紧随 `attn` 的 `out_rs`（`+0.54 ms`）与 `ag_fc1`（`+0.80 ms`），至 `swiglu`/`fc2_rs` 恢复。
- **功率墙下的第一性原理优化定律（$T_{\text{block}} = E_{\text{block}} / 750\text{ W}$）**：
  - 在双 Die 触顶 750 W 墙的稳态区间，单看单 Die 墙钟会被误导；**降低每层焦耳能量（减少 AIV 标量、UB/MTE2 流量与内核发射数）**才能压低双 Die 稳态墙钟。
  - **实证反杀（`W1024` vs `W512`）**：单 Die 上 `W512`（`24.184 ms`）略快于 `W1024`（`24.226 ms`），但在双 Die 20 层真实块循环中，`W1024` 凭借 `-35%` AIV 标量与 `-10%` AIV MTE2 访存，**不仅 `attn` 更快（`26.25 vs 26.83 ms`），还同时缓解了 `out_rs`（`3.03 vs 3.09 ms`）与 `ag_fc1`（`10.77 vs 10.96 ms`）的降频**，整块净胜 **`-0.87 ms/blk`**（`55.612 vs 56.480 ms/blk`），并在 127 GiB 全冷启 E2E 将 5×4K 并发从 `18.087 s/图`（`W512`）压至 **`17.694 s/图`**（`W1024`）。

### 10.2 CANN 9.2.1 + 双 Die 实机核心突破与新排雷总表

| 项目 | 实机结论 | 工程落地与教训 |
| :--- | :--- | :--- |
| **自研单 TU 纯 BF16 `h3_fa4_npu` (`T015→T016`)** | 单 Die `24.18 / 24.23 ms`（`W512/W1024`）；双 Die 20 层全块 `W1024` **`55.612 ms/blk`**（较 `FIAS 7×H4 58.301 ms` 净省 `-2.69 ms/blk`） | 关键技术：`HEAD_MAJOR=1`（`aic_mte2 -38.6%`）、连续 512/1024 归约、`Brcb` 广播将 `Sub 64→8`（`-2.15 ms`）、`WRITE_LSE=0`、动态 `S∈[256, 33554431]`、零拷贝直写 `THD[:used]`；离线冷编 `17.5 s`（`834 KB`），随仓库附 `build_prod.py`/`T016.patch`/`t016_src.tar.xz` |
| **预缩放 Q (`bf16_h3_fa4_prescale`)** | **【已证实陷阱，不进默认】** 理论存在 `≥0.022` 信息损失下界；真实 127 GiB DiT 权重上首块实测 `diff = 0.125 > 0.02` 被 `bf16_auto` 自动拦截；且 750 W 墙下节省的 `-0.96 ms` 注意力被 `+0.77 ms` 后继降频吃掉 | 坚持常规未缩放 Q（`bf16_h3_fa4`），保证高画质与零数值退化（Golden `E000` `PSNR = 20.48–22.28 dB`） |
| **`bf16_auto` 1-ULP 误杀 Bug** | **【已证实陷阱，已根治】** 真实 DiT 激活存在 `|x|∈[4,8)` 通道，该区间 **1 个 BF16 ULP 即为 `0.03125 > 0.02`**，导致旧 `max_diff <= 0.02` 门禁在 `W1024` 首次冷启 Rank 0 误杀 `bf16_h3_fa4` 回退至 `bf16_fias`（慢 `+1.16 s/图`） | 升级为 ULP 感知 + 均值双门禁：`tol = min(0.0625, max(0.02, 0.015 * ref_scale))` 且 `mean_diff <= 5e-3`，既放行 1-ULP 精确核又拦截 `prescale (0.125)` 与 `TND (4.94)` |
| **`mindiesd.env` 注入 `aie_ascendc` 劫持 `FIAS v2` 报 `EZ1009`** | **【已证实陷阱，已根治】** `APIServer` 导入 `mindiesd` 时 `mindiesd/env.py` 偷偷往 `ASCEND_CUSTOM_OPP_PATH` 塞入 `ascend950` 专用 `aie_ascendc`，劫持 `aclnnFusedInferAttentionScoreV4` 触发 `EZ1009` | 在 `h3_opt/runtime.py`（`_MindieEnvLoader` + `_strip_a5_opp()`）与 `start.sh` 双向剥离 `aie_ascendc` 后，DiT 与 VAE 的 `FIAS v2` 全程零 `EZ1009` |
| **MC2 `npu_all_gather_base_mm` 解禁** | **【已实机验证】** 配合 **`gather_output=True` + `HCCL_BUFFSIZE=512` + `comm_mode="aiv"` + 无损 `NZ`** 在 CANN 9.2.1 彻底消除 `507057` 错误；`ai_cpu` 仅支持 ND 且慢 `+4.0 ms/blk`（禁用）；`ag_fc1` NZ (`11.01 ms`) 快于 ND (`11.53 ms`) | 四大 DiT 投影全量 `FRACTAL_NZ + MC2 aiv`（`ag_qkv 7.63 ms`, `out_rs 3.03 ms`, `ag_fc1 10.77 ms`, `fc2_rs 5.06 ms`） |
| **40-AIV 非 2 次幂持久化 Triton 核** | **【已实机验证】** `5376_p40` Mod 实测 **`0.41–0.45 ms`**（零 8192 padding、零 GM 重读、`max_diff=0.0`）；`48/48/32` 拆分 QK + `G=4` 1024B 合并 V 转置实测 **`1.22 ms`**（`max_diff=0.0`） | 较 `ID 10706` 合计在每层稳定省下 `~1.8–2.5 ms/blk` |
| **4K 规范分桶 `16640` vs `16512` vs `64` 对齐** | **【已实机验证】** `_pad_align=64` 在多 prompt 并发触发 `NPUCachingAllocator` 碎片拖慢 `+0.75 s/图`；`16512` 因非 256 对齐慢于 `16640`（`55.999 vs 55.612 ms/blk`） | 坚守 4K 256 行规范单桶（`16640`），5 异长 4K 并发引擎间距稳在 `17.51–17.69 s` 零抖动 |
| **线上官方里程碑更新** | `ID 10815`（Milestone 1，无自定义 `.so` 纯 Python+Triton+MC2+`7×H4`）：**官方 `53.517836 分`（`278.89 s / 18.593 s/图`，官方 `CLIPScore = 0.397266` 超官方基线！）**；**`ID 10821`（Milestone 2，`W1024 h3_fa4_npu`，`commit a5d4f738`）：官方 `56.562665 分`（`260.62 s / 17.375 s/图`，`3.453 张/分`，`P99=87.10 s`，官方 `CLIPScore = 0.397266`，`zh4k-001` RGB SHA256 与本机逐比特一致！）** | 官方评测机散热/TDP 余量略优于 Model Agent（线上 `W1024` 净胜 `ID 10815` `-4.06 ms/blk = -1.218 s/图 = +3.045 分`！），20-AIC 严格纯 BF16 已实证达到 **`56.56 分`**；CANNLab 实证 `W1024` 下 `NPUGraph` 相比 `Eager` 无额外收益（`+0.089 ms`） |
| **`T017` `h3_fa4_npu` 物理极限探底（18 变体 + `msprof` + `GetSystemCycle`）** | **【已实机验证物理天花板】** `T016 W1024` 在 `Ascend910_9362` 上已达 **`AIC L2 命中率 99.174%`、`AIV L2 命中率 100.000%`、`AIV Vec 占空 92.1% (22.23/24.15 ms)`、`双 Die 稳态整包功率 748–751 W (~21.0 J/对)`**；跨核显式等待仅 `AIC 等 P 0.398 ms` / `AIV 等 S 1.749 ms` / `AIV 等 PV 0.050 ms`；源码实锤 CANN 9.1 `dav_c220/kernel_operator_fixpipe_v2_impl.h` L66–69 对 `float→float` 仅支持 `NoQuant`（无法用 Fixpipe 免除常规 Q 缩放）。18 个深度架构变体（`L0A Q 复用`、`W2048` `37.5ms`、`Q256` `26.6/39.0ms`、`4-slot`、`raw-max`、`P 提前写回` 等）中，最优 `cube` 虽将 `AIC MTE1` 从 `13.73→11.48 ms`（L1 读带宽 `235→185 GB/s`），但双拓扑交叉净收益仅 `-0.139 ms`（单 Die）/ `-0.042 ms`（双 Die），未过稳定复测门槛 | **实锤 `T016 W1024` 已逼近 20-AIC / 40-AIV / 750 W 物理墙下纯 BF16 精确 Softmax 极限**；后续若再向 `57.5–58.5+` 突破，应转向 **`~1.0 s` 非 DiT 长尾（VAE/D2H/同步/300×尾清零）** 及非 Attention 部分（4×GEMM+MC2 `26.3 ms`、Triton `2.7 ms`），保留 `T016 W1024` 为主线内核 |
| **`v5_m3` 非 Attention 融合 & CANN Triton Slice 扩展（`E010` CANNLab 实机验收）** | **【已实机验证】** ① Ascend Triton 3.2 的切片原语位于 `triton.language.extra.cann.extension`（`extract_slice`/`insert_slice`），配合 256B 合并 `[BT,128]` 读写与头并行调度，将生产 `QKV→BNSD` 从 **`1.218 → 1.031 ms/blk`**（`-0.186 ms/blk = -0.056 s/img`，较 PyTorch FP32 `max_diff=0.0` 逐比特一致；注意无 `_dl` 时 `48_p40 1.218ms` 快于 `48_hp 1.305ms`）；② 真实 24 层 `eb8b991` VAE ViT 采用 **40-AIV 三点 Triton 融合（RMSNorm / 192→64 `_dl` QKV+RoPE / 精确 BF16 LayerScale 残差+RMSNorm）+ `FIAS v2 BSND`**，221 块实测 **`470.05 → 351.05 ms`（`-119.00 ms/img`, `1.339×`, `cos=0.9999970`）**；③ 单趟 Triton `quantize` + NPU `channels_last` 步长跨 `.cpu()` 保留（`15.92 → 14.76 ms`, `bit_exact=True`，省 `384 MiB` 瞬时 FP32）；④ 排雷实锤：`MC2 npu_all_gather_base_mm(gather_output=False)` 触发 `0x800000` 硬件崩溃（严禁）；`HCCL_BUFFSIZE`/`TQE` 无差异；VAE NPUGraph `+0.22 ms`；`_mod_v2_hoist` 爆 192 KB UB；`Triton NHWC u8` 触发 `hivm-plan-memory` 报错 | 四项实证增益合计 **`-0.179 s/img`**（均带 `_try` 多级无损自动回退，四道离线门禁 + CANNLab 真实 `h3_opt` 模块验收全绿） |

---

## 11. 2026-12-09 运行时低精度 (`v6_h3_opt`) 与 AscendC 40-AIV 排雷铁律（`【已实机验证】`）

| 项目 | 实机结论（CANNLab `Ascend910_9362 × 2`, CANN 9.1.0） | 关键教训与工程铁律 |
| :--- | :--- | :--- |
| **`NPUCachingAllocator::recordStream` 同流误用导致 50 层显存暴涨 + `+12 ms/层` 卡顿** | **【重大实机排雷】** 自定义 `OpCommand::RunOpApiV2` 绑定中，若对**同一当前流（`getCurrentNPUStream()`）**上的中间张量调用 `recordStream(ptr, current_stream)`，`TASK_QUEUE_ENABLE=2` 队列提前发射 50 层会导致 `qkv`/`fc1_out`/`laser_out` 全部滞留 `stream_uses` 无法复用，保留显存从 `10.09 GiB` 暴涨至 `55.06 GiB` 并触发逐层全卡同步清池（50L 耗时劣化 `39.2 → 54.7 ms/blk`，且 55 GiB 真实模型必撞 OOM）；**移除同流 `recordStream` 后**，10 轮连续 50 层保留显存恒定 **`12.23 GiB`**，耗时稳在 **`39.08–39.36 ms/blk`** | **铁律**：`recordStream` **严禁**用于同流算子；仅用于跨流 handoff！且任何自定义 AscendC 算子必须用**真实 50 层多轮连续长跑**监测 `memory_reserved()`，绝不能只看单块微基准 |
| **`h3_aiv_npu` v6 40-AIV 量化融合库（4 算子全部正向叠加）** | 50 层真实维度双 Die 交错实测：`v4`（Triton+MC2）`42.068 ms/blk` → **`v6`（AscendC 40-AIV+MC2）`39.201 ms/blk`**（`-2.867 ms/blk = -0.860 s/img`；10 层二分实测 `42.157 → 38.774 ms/blk`）。单项：`qkv_bnsd_f16` `2.343→0.814 ms`、`mod_5376_quant` `1.081→0.448 ms`、`laser_bnsd_to_thd_i8_quant` `0.604→0.308 ms`、`swiglu_14336_quant` `0.980→0.671 ms`。双卡 `fcntl.flock` 即时冷编 `14.69 s`，热载 `0.44 s` | 融合核必须内置多几何校验（含奇数 `used=193` 尾清零与 `vgather` 0-diff），并严禁将 CANN 9.1 `.so` 预编译二进制打进提交包，必须随源码在线编译并留 Triton 无感回退 |
| **VAE 与 `aie_ascendc` 共存铁律：`FA_BSND` 替代 `FIAS v2`** | 使用 MindIE-SD Laser Attention 时必须保留 `aie_ascendc` 在 `ASCEND_CUSTOM_OPP_PATH`，因此 VAE 不可调用 `FIAS v2`（CANN 9.2 会报 `EZ1009`）。改用 **`torch_npu.npu_fusion_attention(..., input_layout="BSND")` (`FA_BSND`) + AscendC `vae_qkv_bsnd` + `B=111` 纯 BF16-NZ**，441-tile 24 层全解码实测 **`312.14 ms`**（`cos=0.9998376`，比 `v4` `482.26 ms` 快 `-170.1 ms`）；配合 `vgather bf16_nchw_to_nhwc_u8` + 双槽 Pinned Ring，4K 后处理+D2H 压至 **`1.74 ms` (`exact_0diff=True`)** | 注意 `torch_npu.npu_fusion_attention` 的参数拼写为 **`pre_tockens` / `next_tockens`**；VAE W8A8 仅省 `35 ms` 却降合成 SNR 至 `31.71 dB`，果断维持纯 BF16 |
| **已实测否决的低精度/通信路线（避免重复踩坑）** | ① **CANN 原生 `PFA INT8` / `FIAS INT8`**（`S=16640, N=28, D=128`）：BNSD `28.80–29.64 ms`、BSND `33.55–33.86 ms`，远慢于 Laser FP16 `21.84 ms`（9.1）/ `20.79 ms`（9.2）；② **`T018-SageINT8-FULL`**：2-Die 仅 `35.77 vs 37.46 ms`（`-1.685 ms` 裸差扣 SmoothK/V+量化后净益 `<0.7 ms`）且 `S=512/1024` 存在 L1/UB 竞态；③ **`MC2 INT8 npu_all_gather_base_mm`**（`gather_output=True`）：`qkv_proj 4.710 vs 4.607 ms`、`fc1 6.815 vs 5.972 ms` 慢于分离 `AG+QMM`；④ **`NPUGraph (TQ=1)`**：`39.037 ms` vs `TQ=2 Eager 39.023 ms` 零增益（`v6` 单块仅 ~11 次算子发射，主机派发已彻底隐藏） | 运行时低精度主线明确收敛至：**W8A8-NZ 线性层 + `AG+QMM`/`MC2 RS(aiv)` + FP16 Laser + `h3_aiv_npu` v6 40-AIV 量化融合 + 纯 BF16 VAE Turbo (`FA_BSND`)** |

---

## 12. 2026-12-09 第四/第五条全合规突破（`v7_h3_opt`：`T019-SageA3` + `ag_ov2` + 20-AIC 合规硅片屋顶线，`【已实机验证】`）

| 项目 | 实机结论（CANNLab `Ascend910_9362 × 2`, CANN 9.1.0, `TASK_QUEUE_ENABLE=2`） | 关键教训与工程铁律 |
| :--- | :--- | :--- |
| **第四条无损 BF16 Strip + `ag_ov2` 在线临时量化（破解 `npu_quant_matmul` AIV Epilogue 争用）** | **【重大架构发现】** 显存仅常驻 100% 无损 BF16 Strip（`[N/32, K, 32]`，`int8_bufs=0`，逆映射逐比特一致），单步内通过 `bf16_strip_to_i8_nz` 写入 `192.7 MB` 临时 `FRACTAL_NZ` 缓冲。朴素跨 GEMM 异步双流反而劣化 **`+2.26 ms/blk` (`36.83 vs 35.39 ms/blk`)**，根因是 `npu_quant_matmul` 末段反量化占用 AIV，导致 `q_stream` 推迟并与 `qkv_aiv (+0.34)`、`mod1 (+0.48)`、`swiglu (+0.90)`、`mod2 (+0.54)` 激烈争抢 40 AIV；改为 **`ag_ov2` 调度**（仅在纯 SDMA `AllGather` 窗口重叠 `wq+wo` 与 `wf1`，`wf2` 同步）后，在线转换总开销被压至仅 **`+0.56 ms/blk`（`34.58 ms/blk` vs 同步 `34.91 ms/blk`，且 50L `ag_ov2 == sync` 0 比特差异！）** | **铁律**：A3 上切勿将重度 AIV 内核与 `npu_quant_matmul`（自带 AIV epilogue）跨流并发；只应将 AIV 内核放进纯 **SDMA (`AllGather`)** 通信窗口重叠 |
| **`T019-SageA3` 全稠密注意力与 `qkv_bnsd_sage_i8` v5 联合屋顶线** | **`t019_v2_tail`**（`KV_STACK=2048, QK_N256=1, FAST_REDUCE=2, INPLACE_LO=1, NO_ALPHA=0, CUBE_ROWSUM=0`）实测 **`15.622 ms`**（`S=16450`, `S=16384: 15.113 ms`, `bad=0`, `worst_cos=0.9995..0.999999`），较 Laser `20.65 ms` 净省 **`-5.03 ms/blk`**；`aic_mac = 8.26 ms`、`aiv_vec = 13.60 ms`（FP16 Softmax 向量流水已近极限）。同步升级 `qkv_bnsd_sage_i8` 至 v5（`tBlk`-major `HGRP=2` 512B 突发 + Q `BT=32` 复用空闲 `kHalf` + V `BT_V=32` + 单趟向量 `Abs/Max` 归约至 128 half 仅 1 次 `V_S` 停顿 + 8 槽 `scOutTmp` + 去除冗余 clamp），实测 **`2.013 → 1.501 ms/blk` (`-0.512 ms/blk`)**。否决变体：`FAST_REDUCE=3/4` (`15.695/15.683 ms`)、`KV_STACK=1024` (`18.030 ms`)、`CUBE_ROWSUM=1` (`15.71 ms`) | `T019` 配合 `qkv_bnsd_sage_i8` 直接处理精确有效长度 `used=16450`（无需 Laser 的 256 行对齐 `16640`），外层 SP-MOD 仅需 32 行对齐（`16450→16480`）同时省掉 160 行 GEMM/HCCL 计算 |
| **生产 `v7_h3_opt` 5 阶段双 Die 实机成绩 & `.contiguous()` 别名隐患根治** | 生产 `dit_sp_mod.run_stack`（50 层独立权重，`S=16450`，`TASK_QUEUE_ENABLE=2`）实测 **`1729.13 ms / 50L`（`34.58 ms/blk`）**，较 `v6` (`1960 ms`) 省 **`-231 ms/50L (-1.39 s/图)`**，较 `v4` (`2103 ms`) 省 **`-374 ms/50L (-2.24 s/图)`**，4 组奇偶几何 2L `cos=0.999910–0.999911` (`bad=0`)，10×50L `delta=+0.00 MiB`。实机同时抓出并根治了从 `v6` 遗留的 **`residual = hidden[start:stop].contiguous()` 原地视图别名 Bug**（输入连续时 `.contiguous()` 返回视图，ping-pong 交换后第二层覆写调用方 `hidden`；改 `.clone()` 仅 `+0.036 ms/50L` 彻底根除） | 附：`BS=1/2/3` 四大 GEMM 实测 `13.900 / 13.733 / 13.704 ms/img`（跨请求 batching 上限仅 `-0.17 ms/blk`）；`W4A8 (int32_pack8)` 遭 `aclnnQuantMatmulV5` 拒斥（`161002`）；`MC2` 量化归约仅支持 `comm_mode="aiv"` |
| **`Ascend910_9362 × 2` 第四/第五条全合规物理屋顶线实证** | 完整 50L × 6 步 × 全稠密 4K（`S=16450`）实测刚性分项：`4×INT8 GEMM + HCCL` = **`15.15 ms`**（78% Cube 峰值）+ `T019-SageA3` = **`15.62 ms`** + AIV 融合 & 第四条 `ag_ov2` = **`3.81 ms`** → 合计 **`34.58 ms/blk`（`10.37 s` DiT + `~0.38 s` Text/VAE/PNG ≈ `~10.75 s/图 ≈ ~73.1 分`）** | 2026-12-09 15:08 新规前榜单 `#1–#4`（`96.00 / 91.37 / 82.99 / 76.78 分` = `1.60–9.29 s/图`）均低于 20-AIC 全稠密 50L×6 步硬件物理底线，依赖已被禁止的跨步缓存/稀疏/跳算；`v7_h3_opt` 已逼近全合规赛道硅片上限 |

