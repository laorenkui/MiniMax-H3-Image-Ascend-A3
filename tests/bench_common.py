"""Device selection, synchronized wall time, and per-rank reporting for A3 probes."""

import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def setup(distributed=False):
    from h3_opt.runtime import install

    install()
    import torch
    import torch_npu  # noqa: F401 - register the NPU backend

    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("npu", local)
    torch.npu.set_device(device)
    if distributed and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        torch.distributed.init_process_group("hccl")
    return device


@contextmanager
def tp2_session():
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        raise ValueError("Use torchrun --standalone --nproc_per_node=2")
    device = setup()
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state as ps
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.platforms import current_omni_platform

    od = OmniDiffusionConfig.from_kwargs(
        model_class_name="MiniMaxH3ImagePipeline",
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2),
        diffusion_attention_backend="FLASH_ATTN",
    )
    vc = create_diffusion_vllm_config(device, od)
    current_omni_platform.init_diffusion_worker_vllm_config(vc)
    with set_forward_context(vllm_config=vc, omni_diffusion_config=od), set_current_diffusion_config(od):
        ps.init_distributed_environment(2, int(os.environ["RANK"]), "env://", device.index, "hccl")
        try:
            ps.initialize_model_parallel(
                tensor_parallel_size=2, data_parallel_size=1, sequence_parallel_size=1
            )
            yield device, od.parallel_config
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


_last_peak = {}


def measure(fn, repeats=3, warmup=1, reset=None, *, sync_ranks=True):
    """Exclude input reset and coordinated starts; use the slowest rank per iteration."""
    import torch

    dist = torch.distributed
    samples = []
    value = None
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for i in range(warmup + repeats):
        del value
        if reset:
            reset()
        torch.npu.synchronize()
        if sync_ranks and dist.is_initialized():
            dist.barrier()
            torch.npu.synchronize()
        if i == warmup:
            torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        value = fn()
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if sync_ranks and dist.is_initialized():
            wall = torch.tensor([elapsed], dtype=torch.float32, device="npu")
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)
            elapsed = wall.item()
        if i >= warmup:
            samples.append(elapsed)
    _last_peak.update(
        peak_allocated_MiB=round(torch.npu.max_memory_allocated() / 2**20, 1),
        peak_reserved_MiB=round(torch.npu.max_memory_reserved() / 2**20, 1),
    )
    return value, statistics.median(samples)


def report(**row):
    import torch

    dist = torch.distributed
    rank = dist.get_rank() if dist.is_initialized() else 0
    row["rank"] = rank
    if "status" not in row:
        row.update(_last_peak)
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def difference(result, reference):
    import torch

    aa = result if isinstance(result, tuple) else (result,)
    bb = reference if isinstance(reference, tuple) else (reference,)
    total, elements, maximum = 0.0, 0, 0.0
    for a, b in zip(aa, bb, strict=True):
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch {a.shape} vs {b.shape}")
        for x, y in zip(a.split(512), b.split(512), strict=True):
            d = (x.float() - y.float()).abs()
            if not torch.isfinite(d).all().item():
                raise ValueError("Non-finite numerical result")
            maximum = max(maximum, d.max().item())
            total += d.sum(dtype=torch.float32).item()
            elements += d.numel()
    return {"max_abs_err": maximum, "mean_abs_err": total / elements}
