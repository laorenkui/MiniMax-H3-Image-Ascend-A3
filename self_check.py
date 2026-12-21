"""Offline ABI, launcher, cache-control and byte-level verification against eb8b991."""

import argparse
import ast
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import os
import py_compile
import random
import shutil
import subprocess
import sys
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "resources" / "vllm-omni-eb8b991"
COMMIT = "eb8b991ff692c3c304472044ef18772c65bc7eee"

from h3_opt import api_fast_png as png
from h3_opt import config
from h3_opt.contracts import contracts
from h3_opt.runtime import API, H3, TARGETS, Patches, request_scope


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def load_tree(source, name):
    return ast.parse(source.joinpath(*name.split(".")).with_suffix(".py").read_text(encoding="utf-8"))


def lookup(tree, path):
    for part in path.split("."):
        tree = next(node for node in tree.body if getattr(node, "name", None) == part)
    return tree


def verify_sources(source):
    if (source / ".git").exists():
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            result.returncode == 0 and result.stdout.strip() == COMMIT,
            f"Wrong source revision: {result.stdout}",
        )
    signatures = contracts()
    check(set(TARGETS) <= signatures.keys(), "Missing hook module contract")
    total = 0
    for name, entries in signatures.items():
        tree = load_tree(source, name)
        for path, expected in entries.items():
            node = lookup(tree, path)
            for arg in ast.walk(node.args):
                if isinstance(arg, ast.arg):
                    arg.annotation = None
            got = ast.unparse(node.args)
            check(
                expected == got,
                f"ABI mismatch: {name}.{path}({got}), expected ({expected})",
            )
            total += 1
    pipeline = load_tree(source, H3 + "pipeline_minimax_h3_image")
    denoise = lookup(pipeline, "MiniMaxH3ImagePipeline._denoise")
    setup = next(s for s in denoise.body if "branch.prepare_rope_table" in ast.unparse(s))
    loop = next(
        n
        for n in ast.walk(denoise)
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "step"
    )
    check(
        setup.end_lineno < loop.lineno and "branch.forward_kwargs" in ast.unparse(loop),
        "RoPE no longer prepared outside the PDD loop",
    )
    branch = load_tree(source, H3 + "denoise_loop")
    check(
        "self.static_kwargs['rope_table']"
        in ast.unparse(lookup(branch, "MiniMaxH3DenoiseBranch.prepare_rope_table"))
        and "**self.static_kwargs" in ast.unparse(lookup(branch, "MiniMaxH3DenoiseBranch.forward_kwargs")),
        "Prepared RoPE is not forwarded",
    )
    blocks = load_tree(source, H3 + "minimax_h3_blocks")
    for cls, projections in (
        (
            "MiniMaxH3Attention",
            {"qkv_proj": "QKVParallelLinear", "out_proj": "RowParallelLinear"},
        ),
        (
            "MiniMaxH3MLP",
            {"fc1": "MergedColumnParallelLinear", "fc2": "RowParallelLinear"},
        ),
    ):
        ctor = lookup(blocks, cls + ".__init__")
        for attr, name in projections.items():
            call = next(
                n.value
                for n in ctor.body
                if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "self." + attr
            )
            options = {k.arg: ast.unparse(k.value) for k in call.keywords}
            check(
                ast.unparse(call.func) == name and options["bias"] == "False",
                f"Projection ABI: {cls}.{attr}",
            )
    factor = next(
        n.value
        for n in blocks.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "MINIMAX_H3_LASER_INPUT_SCALE"
    )
    check(ast.literal_eval(factor) == 256.0, "Upstream laser scale changed")
    route = lookup(load_tree(source, API + "api_server"), "generate_images")
    calls = [ast.unparse(n.value) for n in ast.walk(route) if isinstance(n, ast.Return) and n.value]
    check(
        any(c.startswith("_build_image_generation_response(") for c in calls)
        and any(c.startswith("_image_json_response(_build_image_generation_response(") for c in calls),
        "Image route no longer passes the ASGI response through both success branches",
    )
    ctor = ast.unparse(lookup(blocks, "MiniMaxH3AdalnProj.__init__"))
    check(
        "ColumnParallelLinear(" in ctor and "gather_output=True" in ctor and "torch.device('cpu')" in ctor,
        "AdaLN construction contract changed",
    )
    loader = load_tree(source, "vllm_omni.diffusion.model_loader.diffusers_loader")
    post = lookup(loader, "DiffusersPipelineLoader._process_weights_after_loading")
    skip = next(
        n
        for n in ast.walk(post)
        if isinstance(n, ast.If) and "_already_called_process_weights_after_loading" in ast.unparse(n.test)
    )
    move = next(
        n for n in ast.walk(post) if isinstance(n, ast.Call) and ast.unparse(n) == "module.to(target_device)"
    )
    check(
        isinstance(skip.body[0], ast.Continue) and skip.lineno < move.lineno,
        "Upstream loader no longer skips deferred linears before uploading the shard",
    )
    print(f"PASS {total} pinned signatures in {len(signatures)} modules, TP gather and request-local RoPE")


def verify_start(tmp):
    raw = (HERE / "start.sh").read_bytes()
    check(
        raw.startswith(b"#!/usr/bin/env bash\n") and b"\r" not in raw and raw.endswith(b"\n"),
        "start.sh is not Unix LF",
    )
    cmd = raw.decode().replace("\\\n", " ")
    for fragment in (
        'exec vllm serve "$MODEL_DIR" --omni --host 127.0.0.1 --port "$MODEL_PORT"',
        "--served-model-name MiniMaxAI/MiniMax-H3-Image",
        "--init-timeout 3600",
        "--stage-init-timeout 3600",
        "--enforce-eager",
        "--num-gpus 2",
        "--tensor-parallel-size 2",
        "--usp 1",
        "--text-encoder-tp-size 2",
        "--model-dir=*",
        "--model-dir|--port",
        "--port=*",
        "MODEL_PORT:-18089",
        "if [[ -z ${VIRTUAL_ENV:-} ]]",
        "export H3_OPT_LEVEL=${H3_OPT_LEVEL:-3}",
        "export H3_SKIP_MINDIESD_OPP=${H3_SKIP_MINDIESD_OPP:-1}",
        "import os, mindiesd",
        'export ASCEND_CUSTOM_OPP_PATH="$_h3_opp"',
        'PYTHONPATH="$SCRIPT_DIR${workspace_paths}${PYTHONPATH:+:$PYTHONPATH}"',
    ):
        check(fragment in cmd, f"Missing launch contract: {fragment}")
    if os.name == "posix":
        check(os.access(HERE / "start.sh", os.X_OK), "start.sh requires chmod +x")
    print("PASS launcher LF, both argument forms, timeouts, foreground exec, PYTHONPATH and TP2")
    bash = shutil.which("bash")
    if os.name == "nt" and shutil.which("git"):
        git_bash = Path(shutil.which("git")).parents[1] / "bin" / "bash.exe"
        bash = str(git_bash) if git_bash.is_file() else None
    if not bash:
        print("SKIP Bash runtime launcher probe: Bash unavailable")
        return
    start = str(HERE / "start.sh")
    subprocess.run([bash, "-n", start], check=True)
    (tmp / "model with spaces").mkdir()
    stub = tmp / "vllm"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$PYTHONPATH" "$@"\n', newline="\n")
    stub.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("H3_") and k not in ("MODEL_PORT", "MODEL_DIR")
    }
    env["PATH"] = str(tmp) + os.pathsep + env["PATH"]
    env["PYTHONPATH"] = "/sentinel/first:/sentinel/second"
    for options, port, in_venv in (
        (["--model-dir", "model with spaces"], "18089", False),
        (["--port", "5219", "--model-dir=model with spaces"], "5219", True),
        (["--model-dir", "model with spaces", "--port=18091"], "18091", False),
    ):
        env["VIRTUAL_ENV"] = "/opt/venv_omni" if in_venv else ""
        r = subprocess.run([bash, start, *options], cwd=tmp, env=env, capture_output=True, check=True)
        fields = r.stdout.decode().strip("\0").split("\0")
        paths = fields[0].split(":")
        check(paths[0].endswith("/" + HERE.name), "Submission must be first on PYTHONPATH")
        deps = [] if in_venv else ["/vllm-workspace/vllm", "/vllm-workspace/vllm-omni"]
        check(
            paths[1:] == [*deps, "/sentinel/first", "/sentinel/second"],
            f"Wrong dependency order: {paths}",
        )
        expected = [
            "serve",
            "model with spaces",
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            port,
            "--served-model-name",
            "MiniMaxAI/MiniMax-H3-Image",
            "--enforce-eager",
            "--init-timeout",
            "3600",
            "--stage-init-timeout",
            "3600",
            "--num-gpus",
            "2",
            "--tensor-parallel-size",
            "2",
            "--usp",
            "1",
            "--text-encoder-tp-size",
            "2",
        ]
        check(fields[1:] == expected, f"Wrong vllm argv: {fields[1:]}")
    for options in (
        ["--model-dir"],
        ["--model-dir="],
        ["--model-dir=model with spaces", "--port=65536"],
    ):
        r = subprocess.run([bash, start, *options], cwd=tmp, env=env, capture_output=True, check=False)
        check(r.returncode == 2, f"Invalid arguments accepted: {options}")
    print("PASS Bash -n, 3 foreground argv probes and 3 invalid argument cases")


@contextmanager
def ref_module(source, name):
    path = source.joinpath(*name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
        yield module


def extracted(source, name, names, namespace):
    # Execute the actual endpoint/helper definitions without importing its
    # GPU server dependencies. Keep the responses and Pydantic models real.
    nodes = [lookup(load_tree(source, name), method) for method in names]
    body = ast.Module(body=nodes, type_ignores=[])
    import __future__

    code = compile(body, name, "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)  # noqa: S102


async def verify_async_png(server, args, image, reference_body):
    import threading

    loop = asyncio.get_running_loop()
    main_thread = threading.get_ident()
    started, release = asyncio.Event(), threading.Event()
    small = image.crop((0, 0, 23, 31))
    png_encode, make_json = png.encode_png_uncompressed, png.json_body

    def encode(im):
        check(threading.get_ident() != main_thread, "PNG encoding blocked the event loop")
        loop.call_soon_threadsafe(started.set)
        check(release.wait(8), "Event loop could not dispatch the next generation")
        return png_encode(im)

    def body(meta, encoded):
        check(
            threading.get_ident() != main_thread,
            "Base64 iterator and JSON join ran on the event loop",
        )
        return make_json(meta, encoded)

    async def serve(im):
        response = server._image_json_response(server._build_image_generation_response(**args, images=[im]))
        messages = []

        async def send(message):
            messages.append(message)

        await response({"type": "http"}, None, send)
        head, data = messages
        payload = data["body"]
        check(
            head["status"] == 200 and int(dict(head["headers"])[b"content-length"]) == len(payload),
            "Deferred ASGI headers",
        )
        return payload

    with (
        patch.object(png, "encode_png_uncompressed", encode),
        patch.object(png, "json_body", body),
    ):
        first = asyncio.create_task(serve(image))
        try:
            await asyncio.wait_for(started.wait(), 5)
            # The next four requests enter the loop while the first encoder is held.
            others = [asyncio.create_task(serve(small)) for _ in range(4)]
            await asyncio.sleep(0)
        finally:
            release.set()
        full, *rest = await asyncio.gather(first, *others)
        check(
            full == reference_body and len(set(rest)) == 1,
            "Concurrent responses changed",
        )
        check(
            base64.b64decode(json.loads(rest[0])["data"][0]["b64_json"]) == png_encode(small),
            "Concurrent small PNG differs",
        )
    print("PASS five ASGI requests, event-loop progress during encoding, exact 4K body and Content-Length")


def verify_bytes(source):
    from numbers import Integral

    import numpy as np
    from PIL import Image
    from starlette.responses import Response, StreamingResponse

    try:
        import pybase64 as b64
    except ImportError:
        b64 = base64
    rng = random.Random(117)
    data = rng.randbytes(250000)
    for cut in [
        0,
        1,
        65520,
        65521,
        65535,
        len(data),
        *(rng.randrange(len(data)) for _ in range(200)),
    ]:
        a, b = data[:cut], data[cut:]
        check(
            png.adler32_combine(zlib.adler32(a), zlib.adler32(b), len(b)) == zlib.adler32(data),
            f"Adler mismatch at {cut}",
        )
    with (
        patch.dict(sys.modules, {"pybase64": b64}),
        ref_module(source, API + "image_api_utils") as ref,
        ref_module(source, API + "protocol.images") as protocol,
    ):
        # Include a full 4K payload, an exact stored-block boundary, and >1 IDAT.
        cases = [
            (1, 1, "RGB"),
            (65534, 1, "L"),
            (257, 151, "RGBA"),
            (4096, 4096, "RGB"),
        ]
        gen = np.random.default_rng(18)
        for w, h, mode in cases:
            shape = (h, w) if mode == "L" else (h, w, 3 if mode == "RGB" else 4)
            im = Image.fromarray(gen.integers(0, 256, shape, dtype=np.uint8))
            actual, expected = (
                png.encode_png_uncompressed(im),
                ref.encode_png_uncompressed(im),
            )
            check(actual == expected, f"PNG byte mismatch: {mode}/{w}x{h}")
            if (w, h) == (4096, 4096):
                check(len(actual) == 50_339_724, "Evaluator 4K PNG length")
            check(
                np.array_equal(np.asarray(im), np.asarray(Image.open(io.BytesIO(actual)))),
                "PNG pixel mismatch",
            )
            print(f"PASS {mode} {w}x{h} PNG {len(actual)} bytes SHA256 {hashlib.sha256(actual).hexdigest()}")
        m = ModuleType("offline_api")
        ns = vars(m)
        ns.update(
            time=SimpleNamespace(time=lambda: 1712345678),
            Image=Image,
            Response=Response,
            ImageGenerationResponse=protocol.ImageGenerationResponse,
            ImageData=protocol.ImageData,
            ResponseFormat=protocol.ResponseFormat,
            Integral=Integral,
            encode_image_base64_with_compression=ref.encode_image_base64_with_compression,
        )
        extracted(
            source,
            API + "images.helpers",
            ("_choose_output_format", "_generated_size_str"),
            ns,
        )
        extracted(
            source,
            API + "api_server",
            (
                "_build_image_response_metrics",
                "_build_image_generation_response",
                "_image_json_response",
            ),
            ns,
        )
        original = m._build_image_generation_response
        patches = Patches()
        png.server(m, patches)
        patches.commit()
        with (
            request_scope(config.parse({"H3_OPT_LEVEL": 2})),
            patch.object(config, "CTRL", None),
        ):
            full = m._build_image_generation_response(
                images=[im],
                request=protocol.ImageGenerationRequest(
                    prompt="4k",
                    size="4096x4096",
                    output_format="png",
                    output_compression=100,
                    response_format="b64_json",
                ),
                stage_durations={},
                peak_memory_mb=None,
            )
            doc = json.loads(m._image_json_response(full).body)
            check(
                doc["size"] == "4096x4096"
                and base64.b64decode(doc["data"][0]["b64_json"], validate=True) == expected,
                "4K HTTP payload differs from the upstream PNG",
            )
            print(f"PASS full 4K JSON response round trip, {len(full.body)} HTTP body bytes")
            asyncio.run(
                verify_async_png(
                    m,
                    {
                        "request": protocol.ImageGenerationRequest(
                            prompt="4k",
                            size="4096x4096",
                            output_format="png",
                            output_compression=100,
                            response_format="b64_json",
                        ),
                        "stage_durations": {},
                        "peak_memory_mb": None,
                    },
                    im,
                    full.body,
                )
            )
            del full, doc, actual, expected
            im = im.crop((0, 0, 53, 39))
            for images in ([im], [im, im], []):
                req = protocol.ImageGenerationRequest(
                    prompt="offline",
                    output_format="png",
                    output_compression=100,
                    response_format="b64_json",
                )
                args = {
                    "images": images,
                    "request": req,
                    "stage_durations": {"vae": 0.1},
                    "peak_memory_mb": 123,
                    "response_metrics": {"label": 'x"\\\n图', "extra": [None, 1, True]},
                }
                reference = original(**args).model_dump(mode="json")
                got = m._build_image_generation_response(**args)
                check(
                    isinstance(got, Response) and got.media_type == "application/json",
                    "Expected raw JSON",
                )
                check(
                    m._image_json_response(got) is got,
                    "HTTP endpoint re-serialized raw JSON",
                )
                check(
                    json.loads(got.body) == reference,
                    "ImageGenerationResponse schema/value mismatch",
                )
            for fmt, compression, rfmt, mode in (
                ("jpeg", 100, "b64_json", "RGB"),
                ("png", 55, "b64_json", "RGB"),
                ("png", 100, "file", "RGB"),
                ("png", 100, "b64_json", "P"),
            ):
                args.update(
                    images=[im.convert(mode)],
                    request=protocol.ImageGenerationRequest(
                        prompt="offline",
                        output_format=fmt,
                        output_compression=compression,
                        response_format=rfmt,
                    ),
                )
                got = m._build_image_generation_response(**args)
                if rfmt == "file":
                    check(isinstance(got, StreamingResponse), "File response fallback")
                else:
                    check(
                        got.model_dump() == original(**args).model_dump(),
                        "Non-fast response fallback",
                    )
    print(
        f"PASS 206 Adler splits, real response model (single/multiple/empty), 4 fallback cases, base64={b64.__name__}"
    )


def verify_controls(tmp):
    import dataclasses

    baseline = config.parse({"H3_OPT_LEVEL": 0})
    default = config.parse({})
    check(
        not baseline.gloo_vote and baseline.vae_tile_batch == 1 and not baseline.api_fast_png,
        "Level 0",
    )
    check(
        default.vae_tile_batch == 111
        and default.fa_mode == "fused_attn_score_bsnd"
        and default.vae_op_opt == 2
        and default.vae_fa_bsnd
        and default.vae_rank0_only
        and default.vae_cpu_encoder
        and default.lazy_vision
        and not default.dit_w8a8
        and not default.vae_w8a8
        and not default.aiv_kernels
        and default.triton_mod == 0,
        "Level 2 A3 defaults",
    )
    for i in range(4):
        profile = config.parse({"H3_OPT_LEVEL": i})
        check(
            not (profile.adaln_offload or profile.dit_npugraph or profile.vae_npugraph),
            f"Level {i} RAM/graph",
        )
        check(
            profile.adaln_offload_layers == (51 if i == 3 else (20 if i == 2 else 0)),
            f"Level {i} AdaLN layer budget",
        )
        check(
            profile.adaln_prime == (i >= 2),
            f"Level {i} AdaLN prime default",
        )
        check(
            profile.wquant_overlap == 0 and not profile.dit_w8a8 and not profile.vae_w8a8,
            f"Level {i} strict zero-quantization defaults",
        )
        check(
            profile.fa_mode == ("fa4_bf16" if i == 3 else ("fused_attn_score_bsnd" if i >= 2 else "default")),
            f"Level {i} fa_mode default",
        )
        check(
            config.parse({"H3_OPT_LEVEL": i, "H3_ADALN_OFFLOAD": "1"}).adaln_offload,
            "Explicit AdaLN",
        )
        check(
            config.parse({"H3_OPT_LEVEL": i, "H3_ADALN_OFFLOAD_LAYERS": "12"}).adaln_offload_layers == 12,
            "Explicit AdaLN layer count",
        )
    for banned_env in ("H3_DIT_W8A8", "H3_VAE_W8A8"):
        try:
            config.parse({banned_env: 1})
        except ValueError:
            continue
        raise AssertionError(f"Banned quantization flag {banned_env}=1 was accepted")
    skip = config.parse({"H3_DIT_W8A8_SKIP_LAYERS": "49, 0,49"})
    check(not skip.dit_w8a8 and skip.dit_w8a8_skip_layers == (0, 49), "Skip layer parsing")
    for bad in ("-1", "50", "1,broken", "4,,7"):
        try:
            config.parse({"H3_DIT_W8A8_SKIP_LAYERS": bad})
        except ValueError:
            continue
        raise AssertionError(f"Invalid skip list accepted: {bad}")
    ctrl = tmp / "control.json"
    with (
        patch.object(config, "CTRL", str(ctrl)),
        patch.object(config, "BOOT", default),
        patch.object(config, "_last", default),
        patch.object(config, "_ENV", {}),
        patch.object(config, "STRICT", False),
    ):
        cfg = {"H3_VAE_TILE_BATCH": 16, "H3_FAST_QK_ROPE": 2}
        ctrl.write_text(json.dumps(cfg))
        first = config.reload_from_ctrl_file()
        check(
            first == dataclasses.replace(default, vae_tile_batch=16, fast_qk_rope=2),
            "Valid control update",
        )
        with patch.dict(os.environ, {"_H3_CTRL_SESSION": "offline-test-key"}):
            packet = config.snapshot_packet(first)
            check(
                config.unpack_snapshot(packet) == first,
                "Request snapshot changed in transit",
            )
            check(
                config.unpack_snapshot([packet[0].replace("fused_attn_score_bsnd", "default"), packet[1]]) is None,
                "Modified request snapshot accepted",
            )
        ctrl.write_text("{")
        check(
            config.reload_from_ctrl_file() == first,
            "Lost valid snapshot on partial write",
        )
        ctrl.write_text('{"H3_ADALN_OFFLOAD":0}')
        check(config.reload_from_ctrl_file() == first, "Boot-only setting changed")
        ctrl.write_text('{"H3_ADALN_OFFLOAD_LAYERS":0}')
        check(config.reload_from_ctrl_file() == first, "Boot-only AdaLN layer budget changed")
        ctrl.write_text('{"H3_DIT_W8A8":1}')
        check(
            config.reload_from_ctrl_file() == first,
            "Banned quantization flag allowed mid-request",
        )
        ctrl.write_text('{"H3_FA_MODE":"prompt_flash_attn_bsnd"}')
        check(
            config.reload_from_ctrl_file().fa_mode == "prompt_flash_attn_bsnd",
            "Request-boundary FA selection",
        )
        ctrl.write_text('{"H3_OPT_LEVEL":0}')
        off = config.reload_from_ctrl_file()
        check(
            not off.adaln_offload and off.fa_mode == "default" and off.vae_tile_batch == 1,
            "Hot level 0",
        )
        ctrl.unlink()
        check(
            config.reload_from_ctrl_file() == default,
            "Deleting control did not restore environment",
        )
    child = tmp / "spawn_probe.py"
    child.write_text(
        "import sys, multiprocessing as mp\n"
        "def probe():\n"
        "    assert any(type(x).__module__=='h3_opt.runtime' for x in sys.meta_path)\n"
        "    assert not {'torch','torch_npu','numpy','vllm'} & sys.modules.keys()\n"
        "if __name__ == '__main__':\n"
        "    probe()\n"
        "    p=mp.get_context('spawn').Process(target=probe)\n"
        "    p.start()\n"
        "    p.join(25)\n"
        "    assert p.exitcode==0\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
    env.update(PYTHONPATH=str(HERE), H3_OPT_LEVEL="2", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", str(child)],
        env=env,
        cwd=tmp,
        capture_output=True,
        timeout=40,
        check=False,
    )
    check(result.returncode == 0, f"Spawn bootstrap failed: {result.stderr!r}")
    print("PASS boot levels, control snapshots, failure retention and lightweight parent/spawn bootstrap")


def verify_v4(source):
    from h3_opt import dit_attention_and_graph, dit_sp_mod, vae_turbo

    for level in range(4):
        cfg = config.parse({"H3_OPT_LEVEL": level})
        check(not cfg.adaln_offload and not cfg.sp_native_mod and not cfg.vae_pad_tiles, "Unsafe defaults")
        for name in ("sp_mod", "mc2_rs", "triton_qkv_bnsd", "aiv_kernels", "dit_bf16_nz"):
            check(getattr(cfg, name) == (level == 3), f"{name} at level {level}")
        check(not cfg.dit_w8a8 and not cfg.vae_w8a8 and not cfg.triton_laser_out, f"Zero-quant defaults at {level}")
        check(cfg.dit_batch == (4 if level == 3 else 1), f"dit_batch at level {level}")
        check(cfg.dit_superpipe == (2 if level == 3 else 0), f"dit_superpipe at level {level}")
        check(
            cfg.laser_hp and cfg.vae_bf16_nz == (level >= 2) and cfg.vae_fa_bsnd == (level >= 2),
            "Pure-BF16 / VAE NZ / FA_BSND defaults",
        )
        expected_vtb = 441 if level == 3 else (111 if level >= 2 else 1)
        check(cfg.vae_tile_batch == expected_vtb, "VAE batch defaults")
    for name in sorted(config.BINARY):
        if name == "vae_w8a8":
            continue
        env = "H3_" + name.upper()
        for n in (0, 1):
            check(getattr(config.parse({env: str(n)}), name) is bool(n), env)
        for bad in ("-1", "2", "invalid"):
            try:
                config.parse({env: bad})
            except ValueError:
                continue
            raise AssertionError(f"{env} accepted {bad}")
    for size in (1, 64, 128, 221, 512):
        check(config.parse({"H3_VAE_TILE_BATCH": size}).vae_tile_batch == size, "VAE tile range")
    for size in (0, 513):
        try:
            config.parse({"H3_VAE_TILE_BATCH": size})
        except ValueError:
            continue
        raise AssertionError(f"Invalid VAE batch size {size}")
    check(
        {"vae_bf16_nz", "dit_bf16_nz"} <= config.INIT,
        "Weight format must stay fixed across control snapshots",
    )

    def tree(module):
        return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))

    def calls(node):
        return {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}

    entries = TARGETS[H3 + "minimax_h3_transformer"]
    check(
        entries.index("dit_attention_and_graph.transformer") < entries.index("dit_bf16_nz.transformer"),
        "Packing must run before SP dispatch in the wrapped forward",
    )
    dit = tree(dit_attention_and_graph)
    check({"dit_sp_mod.try_stack", "dit_sp_mod.model_vote"} <= calls(lookup(dit, "transformer")), "SP hooks")
    check("_prepare_decoder_nz" in calls(lookup(tree(vae_turbo), "install")), "VAE preparation hook")
    sp_source = tree(dit_sp_mod)
    rs = next(
        n
        for n in ast.walk(lookup(sp_source, "_mc2_reduce_scatter_bf16"))
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "ops.npu_mm_reduce_scatter_base"
    )
    check(
        {k.arg: ast.unparse(k.value) for k in rs.keywords}
        == {
            "reduce_op": "'sum'",
            "comm_mode": "'aiv'",
            "comm_turn": "comm_turn",
        },
        "Pure-BF16 MC2 call contract",
    )
    vae_src = (HERE / "h3_opt/vae_turbo.py").read_text(encoding="utf-8")
    check(
        "npu_fused_infer_attention_score_v2" not in vae_src and "npu_fusion_attention" in vae_src,
        "VAE must use FA_BSND (npu_fusion_attention), not FIAS v2 (aie_ascendc EZ1009 hazard on CANN 9.2)",
    )
    for native_file in ("h3_aiv_launch.h", "h3_aiv_kernels.cpp", "h3_aiv_api.cpp"):
        check(
            (HERE / "h3_opt/_native/h3_aiv_v7" / native_file).is_file()
            or (HERE / "h3_opt/_native" / native_file).is_file(),
            f"Missing native source {native_file}",
        )
    from h3_opt import _aiv_loader, qwen_turbo

    check("swiglu_bf16" in _aiv_loader._REQUIRED_SYMBOLS, "swiglu_bf16 missing from _aiv_loader._REQUIRED_SYMBOLS")
    check("raw_nd_u8_view" in _aiv_loader._REQUIRED_SYMBOLS, "raw_nd_u8_view missing from _aiv_loader._REQUIRED_SYMBOLS")
    qwen_src = (HERE / "h3_opt/qwen_turbo.py").read_text(encoding="utf-8")
    check("MiniMaxH3Qwen3VLTextMLP" in qwen_src, "qwen_turbo must wrap MiniMaxH3Qwen3VLTextMLP.forward")
    del qwen_turbo
    check(
        not (HERE / "h3_opt/_native/h3_aiv_v7/h3_sage_aiv.cpp").exists()
        and not (HERE / "h3_opt/_native/h3_sage_aiv.cpp").exists(),
        "Legacy INT8 h3_sage_aiv.cpp must not exist in Pure-BF16 package",
    )
    sage_archive = HERE / "h3_opt/_native/h3_sage_v7.srcpack"
    required_sage = (
        "t016_hcc.py",
        "csrc/ascend910/flash_attn_npu_4/t016/flash_api.cpp",
        "csrc/ascend910/flash_attn_npu_4/autogen/fwd_dispatch_bf16_bnsd.cpp",
        "csrc/ascend910/flash_attn_npu_4/fa_metadata.aicpu",
    )
    if sage_archive.is_file():
        import tarfile

        with tarfile.open(sage_archive, "r:xz") as tf:
            names = {m.name.lstrip("./") for m in tf.getmembers() if m.isfile()}
        for sage_file in required_sage:
            check(sage_file in names, f"Missing FA4-BF16 source {sage_file} in srcpack")
    else:
        for sage_file in required_sage:
            check((HERE / "h3_opt/_native/h3_sage_v7" / sage_file).is_file(), f"Missing FA4-BF16 source {sage_file}")
    check(not (HERE / "h3_opt/dit_w8a8_nz.py").exists(), "Legacy filename dit_w8a8_nz.py must be renamed to dit_bf16_nz.py")
    from h3_opt import _sage_loader

    check("-DFA4_BF16_STATE64=1" in _sage_loader._BASE_DEFINES, "FA4_BF16_STATE64=1 must be enabled by default")
    sage_loader_src = (HERE / "h3_opt/_sage_loader.py").read_text(encoding="utf-8")
    check("H3_FA4_DEFINES" not in sage_loader_src and "xray_stage" not in sage_loader_src, "Production FA4 loader must not expose X-ray/arbitrary macro overrides")
    for path in (HERE / "h3_opt").rglob("*.py"):
        if "_native" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for forbidden in ("npu_quant_matmul", "npu_dynamic_quant", "_h3_w_nz", "_h3_w_scale"):
            check(
                forbidden not in text,
                f"Zero-quantization violation ({forbidden}) in {path.name}",
            )
    # Verify vectorized tile assembly is bit-exact against upstream _assemble_tiles.
    import torch

    ns = {"torch": torch}
    extracted(source, H3 + "image_vae", ["_blend", "_assemble_tiles"], ns)
    torch.manual_seed(7)
    grid = [[torch.randn(1, 3, 1, 32, 32, dtype=torch.bfloat16) for _ in range(4)] for _ in range(4)]
    ref_img = ns["_assemble_tiles"](grid, [8, 8, 8], [8, 8, 8])
    got_img = vae_turbo._vectorized_assemble_tiles(grid, [8, 8, 8], [8, 8, 8])
    check(got_img is not None and torch.equal(ref_img, got_img), "Vectorized tile assembly mismatch")
    # Verify parallel Base64 chunking matches stdlib base64 byte-for-byte.
    payload = os.urandom(300001)
    for parallel_c in (True, False):
        got_b64 = b"".join(bytes(c) for c in png._b64_chunks(payload, base64.b64encode, parallel_c=parallel_c))
        check(got_b64 == base64.b64encode(payload), f"Parallel Base64 mismatch (parallel_c={parallel_c})")
    for path in (HERE / "h3_opt").glob("*.py"):
        check(
            not any(
                name.endswith("npu_all_gather_base_mm")
                for name in calls(ast.parse(path.read_text(encoding="utf-8")))
            ),
            f"Unsupported A3 collective in {path.name}",
        )
    mod = load_tree(source, "vllm_omni.diffusion.layers.indexed_modulation")
    body = ast.unparse(lookup(mod, "_indexed_gate_rms_norm_scale_shift_kernel"))
    check(
        "updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)" in body
        and "tl.sum(updated * updated" in body,
        "Upstream gate / RMS rounding boundary changed",
    )
    # Verify _coalesce_key accepts standard OmniDiffusionSamplingParams (layers=4 default) and rejects overrides.
    from h3_opt import dit_batcher

    base_gp = SimpleNamespace(
        num_outputs_per_prompt=1,
        output_type=None,
        lora_request=None,
        sigmas=None,
        layers=4,
        extra_args={config.PACKET: ["{}", "sig"]},
        width=4096,
        height=4096,
        width_not_provided=False,
        height_not_provided=False,
        num_inference_steps=6,
        guidance_scale=1.0,
        true_cfg_scale=None,
        generator_device="cpu",
    )
    client = object()
    check(dit_batcher._coalesce_key(client, base_gp, ["{}", "sig"]) is not None, "Standard T2I must coalesce")
    for field_name, bad_val in (
        ("layers", 5),
        ("lora_request", "x"),
        ("num_outputs_per_prompt", 2),
        ("extra_args", {"flow_shift": 3.0}),
    ):
        bad_gp = SimpleNamespace(**{**vars(base_gp), field_name: bad_val})
        check(
            dit_batcher._coalesce_key(client, bad_gp, ["{}", "sig"]) is None,
            f"Coalescer must reject {field_name}={bad_val!r}",
        )
    print(
        "PASS Pure-BF16 levels, strict zero-quantization guards, TP dispatch hooks, residual rounding and VAE NZ hook"
    )


def verify_dit():
    import torch

    from h3_opt import dit_bf16_nz as nz

    torch.manual_seed(12)

    def cast(weight, fmt):
        check(fmt == 29 and weight.is_contiguous(), "NZ format or transpose contiguity")
        return weight.clone()

    ops = SimpleNamespace(npu_format_cast=cast)
    reducer = Mock(side_effect=lambda y: y + y)
    dist = SimpleNamespace(tensor_model_parallel_all_reduce=reducer)
    with (
        torch.no_grad(),
        patch.dict(sys.modules, {"torch_npu": ops, "vllm.distributed": dist}),
    ):
        for row, shape in ((True, (8, 12)), (False, (32, 64))):
            k_in, n_out = shape
            fc = torch.nn.Linear(k_in, n_out, bias=False, dtype=torch.bfloat16)
            original = fc.weight.detach().clone()
            fc.tp_size, fc.reduce_results = 2, True
            nz.pack_linear(fc, row_parallel=row, ops=ops)
            check(
                fc.weight is None
                and not fc.state_dict()
                and nz.is_packed_linear(fc)
                and fc._h3_w_bf16_nz.dtype == torch.bfloat16
                and fc._h3_w_bf16_nz.shape == (k_in, n_out)
                and all(buf.dtype == torch.bfloat16 for buf in fc.buffers()),
                "Strict zero-quant check: must retain ONLY lossless BF16 FRACTAL_NZ weight",
            )
            for x in (
                torch.randn(5, k_in).bfloat16(),
                torch.randn(3, k_in, 5).bfloat16().transpose(1, 2),
            ):
                reducer.reset_mock()
                actual, bias = fc(x)
                ref = torch.matmul(x, original.t())
                check(
                    torch.equal(actual, ref + ref if row else ref)
                    and bias is None
                    and reducer.call_count == int(row),
                    "Pure-BF16 column/row TP and noncontiguous activation semantics",
                )
            fc.reduce_results = False
            reducer.reset_mock()
            fc(x)
            reducer.assert_not_called()
    print("PASS Pure-BF16 FRACTAL_NZ packing, TP dispatch and zero-quantization buffer audit")


def verify_block_dispatch():
    import torch

    from h3_opt import dit_attention_and_graph as attention
    from h3_opt import dit_sp_mod

    class Block(torch.nn.Module):
        def forward(self, x, **kw):
            return x + 1

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(50))

        def forward(self, *, pdd_step=None, **kw):
            x = kw.pop("x")
            for b in self.blocks:
                x = b(x, **kw)
            return x

    cfg = config.parse({"H3_OPT_LEVEL": 3})
    graph = SimpleNamespace(NPUExactGraphRunner=object)
    with (
        patch.dict(sys.modules, {"vllm_omni.platforms.npu.graph_tools": graph}),
        patch.object(config, "BOOT", cfg),
        request_scope(cfg),
        torch.no_grad(),
    ):
        edits = Patches()
        attention.transformer(SimpleNamespace(MiniMaxH3DiTModel=Model), edits)
        edits.commit()
        model = Model()
        kw = {
            "x": torch.zeros(1),
            "t_emb": None,
            "combined_indices": None,
            "rope_table": None,
            "cu_seqlens": None,
        }
        with (
            patch.object(dit_sp_mod, "model_vote", return_value="group"),
            patch.object(dit_sp_mod, "try_stack", side_effect=[torch.tensor([7]), None]) as stack,
        ):
            check(model(**kw).item() == 7, "SP result did not reach the model")
            check(model(**kw).item() == 50, "Rejected packed shape lost an ordinary block")
            check(stack.call_count == 2 and len(tuple(model.blocks)) == 50, "Leaked grouped iterator")
        with patch.object(dit_sp_mod, "model_vote", return_value=None):
            call = Mock(return_value=None)
            handle = model.blocks[17].register_forward_hook(call)
            try:
                check(model(**kw).item() == 50, "Hook changed the ordinary block chain")
                call.assert_called_once()
            finally:
                handle.remove()
    print("PASS installed model iterator, 50-layer fallback and hook delivery")


def verify_vae_format():
    import torch

    from h3_opt import vae_turbo

    device = SimpleNamespace(type="npu")

    class Weight:
        def __init__(self, fmt):
            self.device, self.dtype, self.data = device, torch.bfloat16, fmt

        def detach(self):
            return self

    class VAE:
        device = torch.device("cpu")

        def prepare_decoder_weights(self, dtype=torch.bfloat16):
            for w in weights:
                w.dtype = dtype

    linears = [SimpleNamespace(weight=Weight(fmt)) for fmt in (29, 2, 2, 2)]
    weights = [l.weight for l in linears]
    block = SimpleNamespace(
        attn=SimpleNamespace(to_qkv=linears[0], to_out=linears[1]),
        ff=SimpleNamespace(w1=linears[2], w2=linears[3]),
    )
    vae = VAE()
    vae.decoder = SimpleNamespace(transformer_blocks=[block])

    # Install the actual weight hook while leaving unrelated VAE call sites outside this fixture.
    class WeightHook(Patches):
        def wrap(self, obj, name, factory):
            if name == "prepare_decoder_weights":
                super().wrap(obj, name, factory)

    m = SimpleNamespace(torch=torch, MiniMaxH3ImageVAE=VAE, _ViT2dDecoder=object, _FeedForward=object)
    edits = WeightHook()
    vae_turbo.install(m, edits)
    edits.commit()
    ops = SimpleNamespace(
        get_npu_format=Mock(side_effect=lambda w: w.data),
        npu_format_cast=Mock(side_effect=lambda w, fmt: fmt),
    )
    npu_config = SimpleNamespace(allow_internal_format=False)
    with (
        patch.dict(sys.modules, {"torch_npu": ops}),
        patch.object(torch, "npu", SimpleNamespace(config=npu_config), create=True),
        request_scope(config.parse({"H3_OPT_LEVEL": 2})),
    ):
        vae.prepare_decoder_weights()
        ops.get_npu_format.assert_not_called()
        vae.device = device
        vae.prepare_decoder_weights(torch.float32)
        ops.get_npu_format.assert_not_called()
        vae.prepare_decoder_weights()
        vae.prepare_decoder_weights()
        check(
            ops.get_npu_format.call_count == 4
            and ops.npu_format_cast.call_count == 3
            and npu_config.allow_internal_format
            and all(w.data == 29 and w.dtype == torch.bfloat16 for w in weights),
            "VAE NZ conversion",
        )
    print("PASS installed VAE weight hook, CPU/FP32 bypass, BF16 NZ once and already-NZ preservation")


def verify_benchmark(tmp):
    import torch
    from safetensors.torch import save_file

    from h3_opt.dit_sp_mod import _hcom_name

    with patch.object(sys, "path", [str(HERE / "tests"), *sys.path]):
        from bench_v4_2die_block import checkpoint_weights, metrics

    data = {f"blocks.{i}.norm1.weight": torch.arange(8).bfloat16() + i for i in range(3)}
    index = {k: f"shard-{i % 2}.safetensors" for i, k in enumerate(data)}
    for shard in set(index.values()):
        save_file({k: t for k, t in data.items() if index[k] == shard}, tmp / shard)
    got = dict(checkpoint_weights(tmp, index, data))
    check(
        got.keys() == data.keys() and all(torch.equal(got[k], t) for k, t in data.items()),
        "Block shard stream",
    )
    x = torch.ones(1025, 8, dtype=torch.bfloat16)
    check(
        metrics(x, x) == {"max_diff": 0.0, "cos": 1.0} and metrics(x, -x) == {"max_diff": 2.0, "cos": -1.0},
        "A3 benchmark metrics",
    )
    group = Mock()
    backend = group._get_backend.return_value
    backend.get_hccl_comm_name.side_effect = ["tp0", "tp1"]
    with patch.object(torch, "device", return_value="npu"):
        check(
            [_hcom_name(group, rank) for rank in (0, 1, 0, 1)] == ["tp0", "tp1", "tp0", "tp1"]
            and backend.get_hccl_comm_name.call_count == 2,
            "HCCL name identity/rank cache",
        )
        other = Mock()
        other._get_backend.return_value.get_hccl_comm_name.return_value = " "
        check(_hcom_name(other, 0) is None, "Empty HCCL name accepted")
    print("PASS benchmark checkpoint shard reader, max_diff/cos metrics and per-group/rank HCCL name cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omni-src", "--source", dest="source", type=Path, default=SOURCE)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        files = sorted(HERE.rglob("*.py"))
        for i, path in enumerate(files):
            py_compile.compile(str(path), str(tmp / f"{i}.pyc"), doraise=True)
        print(f"PASS py_compile {len(files)} files with Python {sys.version.split()[0]}")
        verify_sources(args.source)
        verify_start(tmp)
        verify_controls(tmp)
        verify_v4(args.source)
        verify_dit()
        verify_block_dispatch()
        verify_vae_format()
        verify_benchmark(tmp)
        verify_bytes(args.source)
    print("PASS offline checks; NPU timings and end-to-end image fidelity require A3")


if __name__ == "__main__":
    main()
