#!/usr/bin/env python3
import argparse
import base64
import collections
import concurrent.futures as futures
import gzip
import hashlib
import http.client
import io
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

try:
    from PIL import Image
except ImportError:
    raise SystemExit("Pillow is required for PNG validation")

PROMPT = ("傍晚的江城老街刚停暴雨，从石阶上方斜向下取景。近处屋檐还滴着水，潮湿青石缝里夹着落叶，"
          "一辆旧单车靠在带水珠的砖墙边。半坡有一间开着暖灯的面铺，竹蒸笼冒汽，穿透明雨衣的人收起红伞。"
          "远端高架和江面被冷蓝色雾气隔开。水洼同时倒映橙窗和云隙，保留漆皮剥落、伞骨、砖缝与电线交错的细节。")
MODEL = "MiniMaxAI/MiniMax-H3-Image"
CLASS = "MiniMaxH3ImagePipeline."
TARGETS = {"_encode_text":"text", "_encode_references":"refs", "_denoise":"dit",
           "vae.decode_latent":"vae", "forward":"forward"}
NUMBER = r"(\d+(?:\.\d+)?)"
PROF = re.compile(r"\[DiffusionPipelineProfiler\]\s+" + re.escape(CLASS) +
                  r"([\w.]+)\s+took\s+" + NUMBER + r"\s*(ms|s)\b")
ENGINE = re.compile(r"\bpostprocess=" + NUMBER + r"\s*ms\b")
# Optional marker proposed below. The downloaded API does not emit it.
API = re.compile(r"\bH3_API_ENCODE\s+png_b64_ms=" + NUMBER + r"\b")
INTEREST = re.compile(r"DiffusionPipelineProfiler|MiniMaxH3ImagePipeline\.|step(?:_streaming)? breakdown|"
                      r"time_request|post.?process|H3_API_ENCODE|png.*(?:took|_ms)|base64.*(?:took|_ms)", re.I)
clock = time.perf_counter

def jline(f, x):
    f.write(json.dumps(x, ensure_ascii=False) + "\n")
    f.flush()

def validate(blob):
    with Image.open(io.BytesIO(blob)) as im:
        if im.format != "PNG" or im.size != (4096,4096) or getattr(im,"n_frames",1) != 1:
            raise ValueError("expected one 4096x4096 PNG")
        im.verify()
    with Image.open(io.BytesIO(blob)) as im:
        im.load()
        rgb = im.convert("RGB")
        bounds = rgb.getextrema()
        if ("A" in im.getbands() or "transparency" in im.info) and im.convert("RGBA").getchannel("A").getextrema()[1] == 0:
            raise ValueError("fully transparent image")
        if all(lo == hi for lo,hi in bounds):
            raise ValueError("constant RGB image")
        return {"png_sha256":hashlib.sha256(blob).hexdigest(), "png_bytes":len(blob),
                "rgb_extrema":bounds, "rgb_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(), "mode":im.mode}

def parse_smi(raw):
    rows, board, header = {}, None, ""
    pci = re.compile(r"\b(?:[0-9a-f]{4,8}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b",re.I)
    for line in raw.splitlines():
        if re.search(r"\b(process|pid)\b",line,re.I):
            break
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if re.search(r"AI\s*Core\s*\(",line,re.I) and "bus" in line.lower():
            header = line
            continue
        first = cells[0].split()
        bus = next((i for i,c in enumerate(cells) if pci.fullmatch(c)), None)
        if bus is None:
            if (first and first[0].isdigit() and (len(first) >= 2 or
                    (len(cells)>1 and re.search(r"Ascend|910",cells[1],re.I)))):
                board = first[0]
            continue
        if board is None or not first or not first[0].isdigit() or not header:
            continue
        chip = first[0]
        ids = " ".join(cells[:bus]).split()
        device = ids[1] if len(ids)>1 and ids[1].isdigit() else None
        tail = " ".join(cells[bus+1:]).replace(",","").strip()
        core = re.match(r"(\d+(?:\.\d+)?)\s*%?(?=\s|$)(?!\s*/)",tail)
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)",tail)
        hbm = re.search(r"HBM[- ]Usage\s*\((MB|MiB)\)",header,re.I)
        expected = 1 + int(bool(re.search(r"\bMemory[- ]Usage\s*\(",header,re.I)))
        used = total = None
        if hbm and len(pairs) == expected:
            used,total = map(int,pairs[-1])
            if total <= 0 or used > total:
                used = total = None
        util = float(core[1]) if core and 0 <= float(core[1]) <= 100 else None
        key = f"{board}/{chip}/{device or '-'}"
        rows[key] = {"aicore_pct":util,"hbm_used":used,"hbm_total":total,
                     "hbm_unit":hbm[1] if hbm else None}
    return rows

def monitor(folder, stop, ready, samples, interval):
    try:
        with (folder/"smi.jsonl").open("w",encoding="utf-8") as f:
            while not stop.is_set():
                t = clock()
                rec = {"from":t,"unix":time.time()}
                try:
                    p = subprocess.run(["npu-smi","info"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                       text=True,errors="replace",timeout=3)
                    rec["rc"] = p.returncode
                    raw = re.split(r"(?im)^.*\b(?:Process ID|Process name|PID)\b",p.stdout,1)[0]
                    rec["dies"] = parse_smi(raw) if p.returncode == 0 else {}
                    if not samples or not rec["dies"] or any(None in v.values() for v in rec["dies"].values()):
                        rec["device_table"] = raw[:16000]
                except (OSError,subprocess.TimeoutExpired) as e:
                    rec.update(dies={},error=type(e).__name__)
                rec["to"] = clock()
                jline(f,rec)
                samples.append((.5*(t+rec["to"]),rec["dies"]))
                ready.set()
                if rec.get("error") == "FileNotFoundError":
                    return
                stop.wait(max(.05,interval-(clock()-t)))
    finally:
        ready.set()

def logfile_pos(path):
    try:
        s = path.stat()
        return s.st_dev,s.st_ino,s.st_size
    except (OSError,AttributeError):
        return None

def scan_log(path, begin, end, folder, label, rank):
    values = collections.defaultdict(list)
    if not begin or not end or begin[:2] != end[:2] or end[2] < begin[2]:
        return values,"unavailable/rotated/truncated"
    if end[2]-begin[2] > 32*1024**2:
        return values,"log window exceeds 32 MiB; inspect original locally"
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            if (st.st_dev,st.st_ino) != begin[:2]:
                return values,"rotated"
            f.seek(begin[2])
            segment = f.read(end[2]-begin[2])
        matches = 0
        workers = collections.defaultdict(lambda: collections.defaultdict(list))
        with (folder/"server-matches.log").open("a",encoding="utf-8") as dest:
            for raw in segment.decode(errors="replace").splitlines():
                line = re.sub(r"\x1b\[[0-9;]*m","",raw)
                if not INTEREST.search(line):
                    continue
                matches += 1
                safe = "[payload omitted]" if re.search(
                    r"authorization|bearer |(?:token|secret|password|api.key)\s*[=:]|b64_json|data:image",
                    line,re.I) else line[:1400]
                dest.write(f"{label} {safe}\n")
                if safe.startswith("[payload omitted]"):
                    continue
                m = PROF.search(line)
                if m and m[1] in TARGETS and (rank is None or rank.search(line)):
                    v = float(m[2])*(.001 if m[3]=="ms" else 1)
                    key = TARGETS[m[1]]
                    values[key].append(v)
                    tag = (re.search(r"\b(?:global_)?rank[ =:]*(\d+)\b",line,re.I)
                           or re.search(r"\bpid[=: ]+\d+",line,re.I))
                    if tag:
                        workers[tag[0].lower()][key].append(v)
                if "DiffusionEngine.step" in line and "breakdown" in line:
                    m = ENGINE.search(line)
                    if m:
                        values["post"].append(float(m[1])*.001)
                m = API.search(line)
                if m:
                    values["api_encode"].append(float(m[1])*.001)
        note = f"{matches} relevant lines"
        if label != "measured-window":
            for tag,w in sorted(workers.items()):
                if all(len(w[k]) == 1 for k in TARGETS.values()):
                    values.update(w)
                    note += "; representative worker " + tag
                    break
        return values,note
    except OSError as e:
        return values,type(e).__name__

def response_stages(metrics):
    d = metrics.get("stage_durations") if isinstance(metrics,dict) else None
    if not isinstance(d,dict):
        return {}
    return {TARGETS[k[len(CLASS):]]:v for k,v in d.items() if isinstance(k,str)
            and k.startswith(CLASS) and k[len(CLASS):] in TARGETS
            and type(v) in (int,float) and math.isfinite(v) and v >= 0}

def stages(body, logs, delivery, exclusive):
    parts = dict(body)
    source = {k:"response" for k in body}
    if exclusive:
        unique_rank = all(len(logs.get(k,[])) <= 1 for k in TARGETS.values())
        for k,vs in logs.items():
            if k not in parts and len(vs)==1 and (k in ("post","api_encode") or (unique_rank and not body)):
                parts[k] = vs[0]
                source[k] = "serial log window"
    def delta(total, keys):
        if total is None or not all(k in parts for k in keys):
            return None
        x = total-sum(parts[k] for k in keys)
        return x if x >= 0 else None
    pa = parts["post"]+parts["api_encode"] if {"post","api_encode"} <= parts.keys() else None
    if pa is not None:
        parts["post_and_encode"] = pa
    return {"Text Encoder":parts.get("text"),"DiT Denoising":parts.get("dit"),"VAE Decode":parts.get("vae"),
            "Postprocess & Encode":pa,"Unaccounted Overhead":delta(delivery,("text","dit","vae","post_and_encode")),
            "references":parts.get("refs"),"forward":parts.get("forward"),
            "other_inside_forward":delta(parts.get("forward"),("text","refs","dit","vae")),
            "delivery_minus_forward":delta(delivery,("forward",)),
            "engine_postprocess_only":parts.get("post"),"api_png_b64_only":parts.get("api_encode"),
            "source":source}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url",default="http://127.0.0.1:18089")
    ap.add_argument("--port",type=int)
    ap.add_argument("--model",default=MODEL)
    ap.add_argument("--warmup",type=int,default=1)
    ap.add_argument("--runs",type=int,default=3)
    ap.add_argument("--concurrency",type=int,default=1)
    ap.add_argument("--server-log",type=Path)
    ap.add_argument("--exclusive-log",action="store_true",help="dedicated service, serial log attribution")
    ap.add_argument("--rank-pattern",type=re.compile,help="profiler lines from one rank, e.g. a worker PID")
    ap.add_argument("--out-dir",type=Path,default=Path("E000_bench"))
    ap.add_argument("--sample-interval",type=float,default=1)
    ap.add_argument("--timeout",type=float,default=600,help="socket operation timeout in seconds")
    a = ap.parse_args()
    u = urlsplit(a.base_url)
    if (u.scheme not in ("http","https") or not u.hostname or u.username is not None or u.query or u.fragment
        or a.warmup < 0 or min(a.runs,a.concurrency,a.sample_interval,a.timeout)<=0
        or (a.port is not None and not 1 <= a.port <= 65535)):
        ap.error("invalid endpoint/count/timeout")
    path = u.path.rstrip("/")
    path += "/images/generations" if path.endswith("/v1") else "/v1/images/generations"
    body = json.dumps(dict(model=a.model,prompt=PROMPT,size="4096x4096",num_inference_steps=6,
                      guidance_scale=1,n=1,seed=20269031,generator_device="cpu",response_format="b64_json",
                      output_format="png"),ensure_ascii=False).encode()
    os.umask(0o077)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-",dir=a.out_dir))
    (folder/"request.json").write_bytes(body)
    print(folder, flush=True)
    local = threading.local()

    def request(label):
        rec = {"id":label,"ok":False}
        try:
            conn = getattr(local,"conn",None)
            if conn is None:
                cls = http.client.HTTPSConnection if u.scheme=="https" else http.client.HTTPConnection
                conn = local.conn = cls(u.hostname,port=a.port or u.port,timeout=a.timeout)
            rec["start_unix"] = time.time()
            t = rec["start"] = clock()
            conn.request("POST",path,body,{"Content-Type":"application/json","Accept-Encoding":"identity"})
            with conn.getresponse() as resp:
                rec.update(http=resp.status,headers_s=clock()-t)
                first = resp.read(1)
                rec["first_body_byte_s"] = clock()-t if first else None
                tail = resp.read()
                end = rec["received"] = clock()
                rec.update(delivery_s=end-t,wire_body_bytes=len(first)+len(tail))
                if rec["first_body_byte_s"] is not None:
                    rec["body_after_first_s"] = end-t-rec["first_body_byte_s"]
                encoding = (resp.getheader("Content-Encoding") or "identity").lower()
            if rec["http"] != 200:
                raise ValueError("HTTP %s" % rec["http"])
            wire = first+tail
            del tail
            if encoding == "gzip":
                wire = gzip.decompress(wire)
            elif encoding != "identity":
                raise ValueError("unsupported Content-Encoding")
            obj = json.loads(wire)
            del wire
            if not isinstance(obj.get("data"),list) or len(obj["data"]) != 1:
                raise ValueError("expected data with exactly one image")
            b64 = obj["data"][0]["b64_json"]
            rec["b64_chars"] = len(b64)
            png = base64.b64decode(b64,validate=True)
            rec["response_stages"] = response_stages(obj.get("metrics"))
            del b64,obj
            rec.update(validate(png))
            (folder/(label+".png")).write_bytes(png)
            rec.update(ok=True,validated_s=clock()-t)
        except Exception as e:
            rec["error"] = type(e).__name__ + " " + str(e)[:180]
            if getattr(local,"conn",None):
                local.conn.close()
                local.conn = None
        return rec

    ready, stop = threading.Event(),threading.Event()
    samples, records = [],[]
    mon = threading.Thread(target=monitor,args=(folder,stop,ready,samples,a.sample_interval),daemon=True)
    mon.start()
    ready.wait(4)

    def record(f,rec,begin,end,serial):
        logs,msg = ({}, "no server log")
        if a.server_log and serial:
            logs,msg = scan_log(a.server_log,begin,end,folder,rec["id"],a.rank_pattern)
        rec.update(log_note=msg if serial else "concurrent phase; see phase log",
                   stages_s=stages(rec.get("response_stages",{}),logs,rec.get("delivery_s"),serial and a.exclusive_log))
        rec["log_values_s"] = dict(logs)
        records.append(rec)
        jline(f,rec)
        print(rec["id"],"ok="+str(rec["ok"]), "HTTP_s="+str(rec.get("delivery_s")),
              json.dumps(rec["stages_s"]),rec.get("error",""),flush=True)

    wall = 0
    try:
        with (folder/"requests.jsonl").open("w",encoding="utf-8") as f, futures.ThreadPoolExecutor(a.concurrency) as pool:
            for i in range(a.warmup):
                pos = logfile_pos(a.server_log)
                rec = pool.submit(request,f"warm-{i:03}").result()
                record(f,rec,pos,logfile_pos(a.server_log),True)
                if not rec["ok"]:
                    break
            if all(r["ok"] for r in records):
                pos = logfile_pos(a.server_log)
                tphase = clock()
                if a.concurrency == 1:
                    for i in range(a.runs):
                        begin = logfile_pos(a.server_log)
                        rec = pool.submit(request,f"run-{i:03}").result()
                        record(f,rec,begin,logfile_pos(a.server_log),True)
                        if not rec["ok"]:
                            break
                else:
                    pending = set()
                    i = 0
                    failed = False
                    while pending or (i < a.runs and not failed):
                        while not failed and i < a.runs and len(pending) < a.concurrency:
                            pending.add(pool.submit(request,f"run-{i:03}"))
                            i += 1
                        done,pending = futures.wait(pending,return_when=futures.FIRST_COMPLETED)
                        for job in done:
                            rec = job.result()
                            record(f,rec,None,None,False)
                            failed |= not rec["ok"]
                wall = clock()-tphase
                if a.concurrency > 1 and a.server_log:
                    logs,note = scan_log(a.server_log,pos,logfile_pos(a.server_log),folder,"measured-window",a.rank_pattern)
                    print("unjoined phase log (seconds)",note,dict(logs),flush=True)
    finally:
        stop.set()
        mon.join(4)

    good = [r for r in records if r["ok"] and r["id"].startswith("run-")]
    spans = [(r["start"],r["received"]) for r in good]
    peaks = {}
    snaps = parsed = 0
    for midpoint,rows in samples:
        if not any(lo <= midpoint <= hi for lo,hi in spans):
            continue
        snaps += 1
        parsed += bool(rows) and all(v["hbm_used"] is not None and v["aicore_pct"] is not None for v in rows.values())
        for key,v in rows.items():
            dest = peaks.setdefault(key,dict(hbm_peak=None,aicore_peak_pct=None,unit=v["hbm_unit"],n=0))
            dest["n"] += 1
            for col,field in (("hbm_peak","hbm_used"),("aicore_peak_pct","aicore_pct")):
                if v[field] is not None:
                    dest[col] = max(dest[col] or 0,v[field])
    ds = sorted(r["delivery_s"] for r in good)
    pos95 = .95*(len(ds)-1)
    p95 = (ds[int(pos95)]+(ds[math.ceil(pos95)]-ds[int(pos95)])*(pos95-int(pos95))) if ds else None
    summary = dict(measured_ok=len(ds),expected=a.runs,wall_s=wall,
                   median_http_s=statistics.median(ds) if ds else None,exploratory_p95_s=p95,
                   images_per_hour=3600*len(ds)/wall if wall else None,
                   measured_samples=snaps,fully_parsed_samples=parsed,observed_die_peaks=peaks,
                   sampling_note="snapshot midpoints within successful measured HTTP windows; device-wide, SMI units")
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return 0 if len(good)==a.runs else 1

if __name__ == "__main__":
    raise SystemExit(main())
