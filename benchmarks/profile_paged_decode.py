"""Time one ROCm decode layer with BF16 Qwen2.5-0.5B dimensions."""

import argparse
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from mini_pd_engine.paged_cache import BlockPool, PagedCache


PAGE_SIZE = 16
QUERY_HEADS = 14
KV_HEADS = 2
HEAD_DIM = 64
DTYPE = torch.bfloat16
Operation = Callable[[int], object]
Setup = Callable[[int], Operation]


def measure(setup: Setup, warmup: int, rounds: int, batch: int) -> dict:
    """Exclude fixture setup and report synchronized amortized time per call."""
    operation = setup(warmup)
    for index in range(warmup):
        operation(index)
    del operation
    event_us = []
    wall_us = []
    for _ in range(rounds):
        operation = setup(batch)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        start.record()
        for index in range(batch):
            operation(index)
        end.record()
        end.synchronize()
        wall_us.append((time.perf_counter_ns() - t0) / (1000 * batch))
        event_us.append(start.elapsed_time(end) * 1000 / batch)
        del operation
    return {
        "gpu_event_us": event_us,
        "wall_us": wall_us,
        "median_gpu_event_us": median(event_us),
        "median_wall_us": median(wall_us),
    }


@torch.inference_mode()
def profile(length: int, warmup: int, rounds: int, batch: int, *, direct: bool = False) -> dict:
    # length includes the token appended by this decode step.
    pages = (length + PAGE_SIZE - 1) // PAGE_SIZE
    device = torch.device("cuda", torch.cuda.current_device())

    def new_cache(layer_count: int) -> PagedCache:
        pool = BlockPool(
            capacity=pages, block_size=PAGE_SIZE, num_layers=layer_count,
            num_kv_heads=KV_HEADS, head_dim=HEAD_DIM, dtype=DTYPE, device=device,
        )
        return PagedCache(pool, length)

    shape = (1, KV_HEADS, length, HEAD_DIM)
    keys = torch.randn(shape, device=device, dtype=DTYPE)
    values = torch.randn_like(keys)
    query = torch.randn((1, QUERY_HEADS, 1, HEAD_DIM), device=device, dtype=DTYPE)
    token_keys, token_values = keys[:, :, -1:].contiguous(), values[:, :, -1:].contiguous()

    def append_setup(count: int) -> Operation:
        # Each measured call advances a separate layer exactly once from L-1
        # to L. No artificial rewind or variable-length batch enters timings.
        target = new_cache(count)
        for layer_id in range(count):
            target.append_layer(layer_id, keys[:, :, :-1], values[:, :, :-1])
        return lambda layer_id: target.append_layer(layer_id, token_keys, token_values)

    cache = new_cache(1)
    cache.append_layer(0, keys, values)
    gathered = cache._gather(0, length)
    torch.testing.assert_close(gathered[0], keys, rtol=0, atol=0)
    torch.testing.assert_close(gathered[1], values, rtol=0, atol=0)

    def attention(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Single unpadded decode query attends to every stored token. HF 4.57
        # selects this unmasked GQA call for the pinned full-attention model.
        return F.scaled_dot_product_attention(query, k, v, enable_gqa=True)

    def gather(_: int) -> tuple[torch.Tensor, torch.Tensor]:
        return cache._gather(0, length)

    def sdpa(_: int) -> torch.Tensor:
        return attention(*gathered)

    def gather_sdpa(_: int) -> torch.Tensor:
        return attention(*cache._gather(0, length))

    result = {
        "valid_tokens_after_append": length, "pages": pages,
        "valid_tokens_in_last_page": (length - 1) % PAGE_SIZE + 1,
        "logical_kv_bytes": 2 * KV_HEADS * length * HEAD_DIM * DTYPE.itemsize,
        "append": measure(append_setup, warmup, rounds, batch),
        "gather": measure(lambda _: gather, warmup, rounds, batch),
        "sdpa": measure(lambda _: sdpa, warmup, rounds, batch),
        "gather_sdpa": measure(lambda _: gather_sdpa, warmup, rounds, batch),
    }
    if direct:
        from mini_pd_engine.paged_attention import paged_decode

        def direct_attention(_: int) -> torch.Tensor:
            return paged_decode(query, cache.pool._layer(0), cache._device_table(), length, 1 / 8)

        expected = sdpa(0).transpose(1, 2)
        actual = direct_attention(0)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)
        result["direct_max_abs_diff"] = (actual.float() - expected.float()).abs().max().item()
        result["direct"] = measure(lambda _: direct_attention, warmup, rounds, batch)
    cache.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 1025, 3968, 3969])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--direct", action="store_true", help="Also profile the direct-page Triton kernel")
    args = parser.parse_args()
    if min(args.lengths) < 2 or min(args.warmup, args.rounds, args.batch) < 1:
        parser.error("lengths must be at least two and timing counts must be positive")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("a visible ROCm device is required")

    torch.cuda.init()
    torch.manual_seed(args.seed)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True,
        ).strip(),
        "torch": torch.__version__, "hip": torch.version.hip, "gpu": device.name,
        "arch": device.gcnArchName, "python": platform.python_version(),
        "kernel": platform.release(), "dtype": str(DTYPE), "seed": args.seed,
        "attention_backend": "torch SDPA default; single unmasked query; enable_gqa=True",
        "experimental_aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
        "query_heads": QUERY_HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "page_size_tokens": PAGE_SIZE, "batch_iterations": args.batch, "rounds": args.rounds,
        "warmup_iterations": args.warmup, "physical_page_order": "sequential",
        "timing_unit": "microseconds per one-layer operation",
        "cases": [],
    }
    for length in args.lengths:
        case = profile(length, args.warmup, args.rounds, args.batch, direct=args.direct)
        report["cases"].append(case)
        summary = {k: round(case[k]["median_gpu_event_us"], 2)
                   for k in ("append", "gather", "sdpa", "gather_sdpa", "direct") if k in case}
        print(length, summary, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
