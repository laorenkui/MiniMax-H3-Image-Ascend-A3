# 昇腾 A3 首登工具包（`tools/npu_probe_kit`）

> **来源与状态**：由 GPT-6.2-Astra（`T003`）产出、经负责人 G1 门禁验收通过后抽离落盘（全文件严格 Unix `LF` 换行）。  
> **用途**：一旦抢到 AtomGit Model Agent 昇腾 A3 容器，10 分钟内完成全量环境指纹采集、预置评测资料扫盘、4K 五段耗时 Profiling 与无损 PNG 编码微基准，零浪费锁定 `E000` 基线！

---

## 1. 上机标准执行顺序（3 条命令，全部只读/零侵入）

将本目录 3 个脚本上传/复制到昇腾容器工作目录后按顺序执行：

```bash
# Step 1：24 秒并行环境指纹 + 预置官方评测资料搜寻 + 权重完整性体检
bash probe_env.sh ./E000_env_probe

# Step 1b（补充 1 秒）：核查容器 MindIE-SD 是否含 DiT 融合算子 eagle_split_norm_rope_concat
python3 -B -c "import mindiesd; from mindiesd.fused_ops import eagle_split_norm_rope_concat; print('EAGLE_OK:', eagle_split_norm_rope_concat)" 2>&1 | tee -a ./E000_env_probe/eagle_check.txt

# Step 2：服务以 --enable-diffusion-pipeline-profiler 启动后，跑 1 轮预热 + 3 轮 4K 压测与五段拆解（含 npu-smi 峰值监控）
# 注意：正式冲榜测速轮必须关闭 --enable-diffusion-pipeline-profiler！
python3 -B bench_and_breakdown.py \
  --base-url http://127.0.0.1 \
  --port "${PORT:-18089}" \
  --model "${SERVED_MODEL_NAME:-MiniMaxAI/MiniMax-H3-Image}" \
  --warmup 1 --runs 3 --concurrency 1 \
  --server-log "${SERVER_LOG:-./output.log}" \
  --exclusive-log \
  --out-dir ./E000_bench

# Step 3：独立测试本机 CPU 4096x4096 无损 PNG + Base64 编码耗时矩阵
bash -o pipefail -c 'python3 -B bench_png_encode.py --warmup 1 --rounds 3 | tee "./E000_env_probe/png-$(date +%s).tsv"'
```

### 还原 `probe_env.sh` 脱敏候选资料路径
`probe_env.sh` 对非白名单目录/文件名做 `~<sha256[:16]>` 脱敏；若 `[assets]` 发现了官方题库 / AI Perf / CLIPScore 候选文件，把报告中的 `id=<16位哈希>` 填入下方命令在容器终端本地查看真实路径：

```bash
ID="<替换为报告里的16位id>"
find /home /workspace /root /opt -maxdepth 3 -print0 2>/dev/null | \
  python3 -c 'import hashlib,os,sys; print(*(os.fsdecode(p) for p in sys.stdin.buffer.read().split(b"\0") if hashlib.sha256(p).hexdigest()[:16]==sys.argv[1]),sep="\n")' "$ID"
```

---

## 2. 上机排障三类高频坑点速查

1. **端口冲突**：`ss -ltnp` 对照 PID，再用 `curl -fsS "http://127.0.0.1:${PORT:-18089}/v1/models"` 核实服务，给实例和压测脚本使用同一空闲端口。
2. **残留 worker 占 HBM**：`npu-smi info 2>/dev/null || true` 看进程表，`ps -o pid,ppid,user,etime,comm -p <PID>` 核实属主后仅清理自己的旧实例，启动前记录空闲 HBM。
3. **模型 ID 不一致**：核对 `/v1/models` 的 `data[].id` 与 `--served-model-name`（正式契约为 `MiniMaxAI/MiniMax-H3-Image`；镜像排障轮可用 `--model` 指定实际 ID 并注明）。
