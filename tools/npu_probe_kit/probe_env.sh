#!/usr/bin/env bash
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LC_ALL=C
exec python3 -B -u - "${1:-./E000_env_probe}" <<'PY'
import ast
import glob
import hashlib
import importlib.metadata as md
import importlib.util as iu
import json
import multiprocessing as mp
import os
import re
import signal
import struct
import subprocess as sp
import sys
import time
from multiprocessing.connection import wait
from pathlib import Path

for key in ("BASH_ENV", "ENV"):
    os.environ.pop(key, None)
start = time.monotonic()
out = Path(sys.argv[1] or "./E000_env_probe")
out.mkdir(parents=True, exist_ok=True)
name = out / "env_fingerprint.txt"
try:
    report = name.open("x", encoding="utf-8")
except FileExistsError:
    report = (out / ("env_fingerprint.%d.txt" % time.time_ns())).open("x", encoding="utf-8")

def emit(line):
    print(line, flush=True)
    print(line, file=report, flush=True)

def run(args, seconds=4):
    try:
        p = sp.run(args, stdout=sp.PIPE, stderr=sp.DEVNULL, timeout=seconds, check=False)
        return p.stdout.decode(errors="replace") if p.returncode == 0 else ""
    except (OSError, sp.TimeoutExpired):
        return ""

def ident(value):
    return hashlib.sha256(os.fsencode(str(value))).hexdigest()[:16]

safe_dirs = set((
    "usr local lib lib64 bin opt home root workspace vllm-workspace vllm-omni "
    "etc ascend_install.info version.info ascend_toolkit_install.info aarch64-linux x86_64-linux "
    "Ascend ascend-toolkit driver latest model_weights MiniMax-H3-Image dist-packages "
    "site-packages __init__.py torch torch_npu vllm vllm_omni mindiesd diffusers "
    "transformers PIL pybase64 tokenizer processor transformer text_encoder vae "
    "start.sh prompts.jsonl benchmark benchmarks"
).split())

def path_id(path):
    parts = Path(path).parts
    return "/".join(p if p in safe_dirs or re.fullmatch(r"python3\.\d{1,2}", p)
                    else "" if p == "/" else "~" + ident(p) for p in parts) or "/"

def ver(s):
    pattern = (r"\d{1,4}(?:\.\d{1,8}){0,4}(?:(?:\.?RC|\.?SPC|rc|a|b|\.post|\.dev)\d{1,8})?"
               r"(?:\+(?:cpu|npu|git[0-9a-f]{7,12}))?")
    return s if re.fullmatch(pattern, s) else "present/version-redacted"

def hw(send):
    vocab = set((
        "NPU Name Health Power W Temp C Hugepages-Usage page Chip Device Bus-Id AICore "
        "Memory-Usage HBM-Usage MB MiB Usage ID Chip-ID Phy-ID OK Alarm Warning Critical "
        "NA N/A Ascend HCCS HCCS_SW PIX PXB PHB SYS NODE X CPU Affinity NUMA SIO HCCS-PCIe"
    ).split())
    token = re.compile(r"[A-Za-z0-9_:.+-]+")
    def smi_token(m):
        v = m[0]
        allowed = (r"(?:NPU|CPU|910[A-Za-z]?|Ascend910[A-Za-z]?|Atlas)?\d{0,6}(?:\.\d{1,3})?"
                   r"|910[A-Z]\d?|[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d")
        if v in vocab or re.fullmatch(allowed, v):
            return v
        return "*" if any(c.isalnum() for c in v) else v

    for cmd in ("npu-smi info", "npu-smi info -t topo"):
        raw = run(["sh", "-c", cmd + " 2>/dev/null || true"])
        send(cmd + (" [unavailable]" if not raw.strip() else ""))
        for line in raw.splitlines():
            if re.search(r"process|pid\b", line, re.I):
                break
            if "|" in line or re.search(r"NPU\d|HCCS|Affinity", line):
                send(token.sub(smi_token, line.encode("ascii", "replace").decode())[:250])

    devs = [p for p in sorted(glob.glob("/dev/davinci*"))
            if re.fullmatch(r"/dev/davinci(?:\d+|_manager)", p)]
    send("ls -l /dev/davinci* (owner/group omitted)")
    for line in (run(["ls", "-ln", "--", *devs]) if devs else "").splitlines():
        cols = line.split()
        if cols and cols[-1] in devs:
            send(cols[0] + " " + cols[-1])
    if not devs:
        send("no matching device nodes")

    for k, v in (line.split(":", 1) for line in run(["lscpu"]).splitlines() if ":" in line):
        if k.strip() in ("Architecture", "CPU(s)", "Thread(s) per core", "Core(s) per socket",
                         "Socket(s)", "NUMA node(s)", "On-line CPU(s) list", "Vendor ID"):
            v = v.strip()
            valid = re.fullmatch(r"[\d,-]+|aarch64|x86_64|GenuineIntel|AuthenticAMD|ARM|HiSilicon", v)
            send("lscpu " + k.strip() + "=" + (v if valid else "present"))
    send("free -h\n" + (run(["free", "-h"]).strip() or "NA"))
    send("ulimit -a\n" + (run(["bash", "--noprofile", "--norc", "-c", "ulimit -a"]).strip() or "NA"))
    send("df -hP: mount_id size used avail use%")
    for line in run(["df", "-hP"]).splitlines()[1:]:
        p = line.split(None, 5)
        if len(p) == 6 and all(re.fullmatch(r"[\d.]+[KMGTPE%]?", x) for x in p[1:5]):
            send(path_id(p[5]) + " " + " ".join(p[1:5]))

def cann(send):
    allowed = {
        "ASCEND_RT_VISIBLE_DEVICES": r"\d+(?:,\d+)*", "ASCEND_VISIBLE_DEVICES": r"\d+(?:,\d+)*|all",
        "HCCL_DETERMINISTIC": r"true|false", "TASK_QUEUE_ENABLE": r"[012]",
        "ASCEND_LAUNCH_BLOCKING": r"[01]", "OMP_NUM_THREADS": r"\d{1,4}",
        "MINDIE_SD_FA_TYPE": r"ascend_laser_attention|npu_fused_infer_attention_score",
        "PYTORCH_NPU_ALLOC_CONF": r"expandable_segments:(?:True|False)",
        "HF_HUB_OFFLINE": r"[01]", "TRANSFORMERS_OFFLINE": r"[01]",
    }
    for key, pattern in allowed.items():
        if key in os.environ and not re.search("TOKEN|KEY|SECRET|PASSWORD", key, re.I):
            v = os.environ[key]
            send(key + "=" + (v if re.fullmatch(pattern, v, re.I) else "<set>"))
    patterns = ["/etc/ascend_install.info", "/usr/local/Ascend/driver/version.info",
                "/usr/local/Ascend/*/latest/version.info", "/usr/local/Ascend/*/latest/*/*install.info",
                "/usr/local/Ascend/*/latest/*-linux/*install.info",
                "/usr/local/Ascend/*/latest/*-linux/*/version.info"]
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if os.getenv(key):
            patterns += [str(Path(os.environ[key]) / p) for p in ("version.info", "*-linux/*install.info")]
    files = sorted({p for pat in patterns for p in glob.glob(pat)})
    for p in files:
        try:
            with open(p, "rb") as f:
                data = f.read(65536).decode(errors="replace")
            vals = re.findall(r"(?im)^\s*(?:version|driver_version|runtime_version|toolkit_version)\s*[:=]\s*([^\s]+)", data)
            send("CANN " + path_id(p) + " version=" + (",".join(map(ver, vals)) or "not-declared"))
        except OSError:
            send("CANN unreadable " + path_id(p))
    if not files:
        send("CANN version files not found")

def package_root():
    spec = iu.find_spec("vllm_omni")
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent
    return Path(os.getenv("OMNI_REPO", "/vllm-workspace/vllm-omni")) / "vllm_omni"

def packages(send):
    send("python3 -V " + sys.version.split()[0])
    for pkg, dist in (("torch","torch"), ("torch_npu","torch-npu"), ("vllm","vllm"),
                      ("vllm_omni","vllm-omni"), ("mindiesd","mindiesd"), ("diffusers","diffusers"),
                      ("transformers","transformers"), ("PIL","Pillow"), ("pybase64","pybase64")):
        spec = iu.find_spec(pkg)
        try:
            version = ver(md.version(dist))
        except md.PackageNotFoundError:
            version = "no-dist-metadata"
        send(pkg + " " + version + " " + (path_id(spec.origin) if spec and spec.origin else "not-found"))
    root = package_root()
    checks = {
        "entrypoints/openai/image_api_utils.py": ("encode_png_uncompressed","encode_image_with_compression"),
        "entrypoints/openai/api_server.py": ("encode_image_base64_with_compression","_image_json_response"),
        "diffusion/models/minimax_h3/pipeline_minimax_h3_image.py": ("diffusion_use_graph","adaln_cache","_PROFILER_TARGETS"),
        "diffusion/models/minimax_h3/minimax_h3_transformer.py": ("minimax_h3_adaln_offload","minimax_h3_adaln_cache"),
        "platforms/npu/platform.py": ("apply_minimax_h3_image_graphs",),
        "platforms/npu/models/minimax_h3_image.py": ("npu_vae_tile_graph","_NPUTileGraphs"),
    }
    for file, words in checks.items():
        try:
            src = (root/file).read_text(encoding="utf-8")
        except OSError:
            send(file + " unavailable")
            continue
        send(file + " " + " ".join(w + "=" + str(w in src) for w in words))
        if "_PROFILER_TARGETS" in words:
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "_PROFILER_TARGETS":
                    targets = ast.literal_eval(n.value)
                    known = {"_encode_text","_encode_references","_denoise","vae.decode_latent"}
                    send("profiler targets " + repr([v if v in known else "<other>" for v in targets]))
    for repo in dict.fromkeys([root.parent, Path(os.getenv("OMNI_REPO", "/vllm-workspace/vllm-omni"))]):
        if not (repo/".git").exists():
            continue
        cmd = ["git", "--no-optional-locks", "-C", str(repo)]
        head = run(cmd + ["rev-parse","HEAD"]).strip()
        send("git " + path_id(repo) + " HEAD " + (head if re.fullmatch("[0-9a-f]{40,64}",head) else "NA"))
        status = sp.run(cmd + ["status","-s","-z","--no-renames"], capture_output=True, timeout=4)
        if status.returncode == 0:
            entries = [v for v in status.stdout.split(b"\0") if v]
            send("git status -s entries=" + str(len(entries)))
            for v in entries[:50]:
                send(v[:2].decode("ascii", "replace") + " path_id=" + ident(os.fsdecode(v[3:])))
        else:
            send("git status unavailable")
        break
    else:
        send("git checkout unavailable")

def runtime(send):
    data = run([sys.executable,"-B","-c",
                "import vllm_omni; print('FILE='+str(vllm_omni.__file__))"], 9)
    found = [s[5:] for s in data.splitlines() if s.startswith("FILE=")]
    send("import vllm_omni " + (path_id(found[-1]) if found else "unavailable/timeout"))
    data = run([sys.executable,"-B","-c",
                "import torch,torch_npu; print('COUNT='+str(torch.npu.device_count())); "
                "print('GRAPH='+str(hasattr(torch.npu,'NPUGraph')))"], 12)
    fields = re.findall(r"(?m)^(?:COUNT=\d{1,4}|GRAPH=True|GRAPH=False)$",data)
    send("torch.npu " + " ".join(fields) if fields else "torch.npu unavailable/timeout")

def cli(send):
    raw = run(["vllm","serve","--omni","--help"], 11)
    if "--diffusion-offload-config" not in raw:
        raw += "\n" + run(["vllm","serve","--omni","--help=all"], 11)
    flags = sorted(set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", raw)))
    supported = [f for f in flags if re.search(
        "parallel|offload|usp|ring|num-gpus|graph|profiler|cache-config|additional-config|enforce-eager", f)]
    send("vllm serve --omni --help " + (" ".join(supported) or "unavailable/no matching options"))

def assets(send):
    roots = [p for p in ("/home","/workspace","/root","/opt") if os.path.isdir(p)]
    if not roots:
        send("asset roots unavailable")
        return
    cmd = ["find",*roots,"-maxdepth","3","(","-iname","*.jsonl","-o","-iname","*prompt*",
           "-o","-iname","*perf*","-o","-iname","*bench*","-o","-iname","*clip*","-o","-name","start.sh",")","-print0"]
    p = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.DEVNULL)
    data = p.communicate()[0]
    hits = [os.fsdecode(s) for s in data.split(b"\0") if s]
    send("candidate paths (name matches only), count=%d find_rc=%s" % (len(hits),p.returncode))
    for path in hits:
        leaf = Path(path).name.lower()
        kinds = [k for k,b in (("prompt",leaf.endswith(".jsonl") or "prompt" in leaf),
                 ("AI-Perf","perf" in leaf or "bench" in leaf),("CLIP","clip" in leaf),
                 ("start",leaf=="start.sh")) if b]
        send("+".join(kinds) + " " + path_id(path) + " id=" + ident(path))

def weights(send):
    model = os.environ.get("MODEL","")
    root = Path(os.environ.get("MODEL_PATH") or
                (model if model and os.path.isdir(model) else "/home/model_weights/MiniMax-H3-Image"))
    send("model root " + path_id(root))
    def nonempty(p):
        return p.is_file() and p.stat().st_size > 0
    for rel in ("model_index.json","pdd_config.json","transformer/config.json","vae/config.json",
                "tokenizer/tokenizer.json","processor/preprocessor_config.json","text_encoder/config.json"):
        send(rel + "=" + ("present" if nonempty(root/rel) else "missing locally"))

    def header(p):
        with p.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n <= 64*1024*1024:
                raise ValueError("header length")
            h = json.loads(f.read(n))
        end = p.stat().st_size - n - 8
        offsets = [v["data_offsets"] for k,v in h.items() if k != "__metadata__"]
        if not offsets or max(b for a,b in offsets) != end or any(not 0 <= a <= b <= end for a,b in offsets):
            raise ValueError("data offsets")
        return h

    total = 0
    for group, single in (("transformer",None),("text_encoder",None),("vae","diffusion_pytorch_model.safetensors"),
                          ("pdd","pdd_fused_heads.safetensors")):
        try:
            d = root if group == "pdd" else root/group
            mapping = {}
            if single is None:
                indexes = list(d.glob("*.safetensors.index.json"))
                if len(indexes) == 1:
                    wm = json.loads(indexes[0].read_bytes())["weight_map"]
                    for key, shard in wm.items():
                        if Path(shard).name != shard:
                            raise ValueError("unexpected shard path")
                        mapping.setdefault(shard,set()).add(key)
                elif not indexes:
                    mapping = {p.name:set() for p in d.glob("*.safetensors")}
                else:
                    raise ValueError("ambiguous index")
            else:
                mapping[single] = set()
            if not mapping:
                raise ValueError("no local shards")
            size = 0
            for shard, keys in mapping.items():
                p = d/shard
                if keys - header(p).keys():
                    raise ValueError("missing indexed keys")
                size += p.stat().st_size
            total += size
            send("%s header/index OK files=%d bytes=%d" % (group,len(mapping),size))
        except (OSError,ValueError,KeyError,TypeError,struct.error) as e:
            send(group + " local weights incomplete/unverified " + type(e).__name__)
    send("verified logical weight bytes=" + str(total))
    du = run(["du","-sh","--",str(root)]).split()
    send("du -sh (external symlink targets excluded) " +
         (du[0] if du and re.fullmatch(r"[\d.]+[KMGTPE]?",du[0]) else "NA"))

def worker(fn, pipe):
    os.setsid()
    null = os.open(os.devnull, os.O_WRONLY)
    for fd in (1,2):
        os.dup2(null, fd)
    try:
        fn(pipe.send)
    except Exception as e:
        pipe.send("partial/unavailable " + type(e).__name__)
    finally:
        pipe.close()

ctx = mp.get_context("fork")
jobs = {}
emit("report " + Path(report.name).name)
for fn in (hw,cann,packages,runtime,cli,assets,weights):
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=worker,args=(fn,tx),daemon=True)
    proc.start()
    tx.close()
    jobs[rx] = (fn.__name__,proc)
deadline = start + 24
while jobs and time.monotonic() < deadline:
    for rx in wait(list(jobs), max(0,deadline-time.monotonic())):
        label, proc = jobs[rx]
        try:
            emit("[" + label + "] " + rx.recv())
        except EOFError:
            rx.close()
            proc.join(.05)
            del jobs[rx]
for rx,(label,proc) in jobs.items():
    emit("[" + label + "] time budget reached; partial")
    try:
        if os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    rx.close()
emit("elapsed_s=%.2f" % (time.monotonic()-start))
PY
