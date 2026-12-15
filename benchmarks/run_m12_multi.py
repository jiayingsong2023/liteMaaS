"""M12 Decode under mixed arrivals and sustained FIFO replenishment."""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from m9_baseline import Audit, check, load_model, make_prompt
from m12_controls import CASES, LIMIT, arguments, metadata
from run_m9 import drained
from mini_pd_engine.qwen4_batch import BatchedDecode
from mini_pd_engine.qwen4_runtime import Qwen4Runtime, RequestState


def memory(runtime: Qwen4Runtime) -> dict[str, int]:
    pool = runtime.memory
    assert pool is not None
    slots = runtime.decode.slots.values()
    rss = int(Path("/proc/self/statm").read_text().split()[1])
    cards = list(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"))
    vram = int(cards[0].read_text()) if len(cards) == 1 else -1
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                rss=rss*os.sysconf("SC_PAGE_SIZE"), device_used=vram,
                active=len(pool.active), waiting=len(runtime._waiting),
                pages=pool.capacity-len(pool.free), tail_tokens=pool.tail_tokens(), caches=len(pool.caches),
                graphs=sum(len(x.graphs)+len(x.sparse) for x in slots)
                + sum(len(batch.graphs) for batch in runtime.decode.batches.values()))


def verify_drain(runtime: Qwen4Runtime, *, rejections: int = 0) -> dict[str, int]:
    stats = drained(runtime)
    pool = runtime.memory
    if (pool is None or stats["waiting"] or stats["state_slots"] or stats["paired_steps"] or runtime._pending_round
            or stats["admission_rejections"] != rejections or stats["page_failures"]
            or sorted(pool.free) != list(range(pool.capacity))
            or sorted(pool.slots) != list(range(runtime._max_active))
            or pool.tables.ne(-1).any().item()):
        raise RuntimeError(f"unexpected execution or incomplete pool cleanup {stats}")
    return stats


def run(runtime: Qwen4Runtime, refs: dict[str, Any], *, mixed: bool, waves: int, audit: bool) -> dict[str, Any]:
    n = runtime._max_active
    # FIFO waves rotate seeds across slots. All queued work arrives at the start.
    jobs = {f"{w}.{i}": f"s{(i+w)%n}" for w in range(waves) for i in range(n)}
    if mixed:
        jobs = {f"0.{i}": f"s{i}" for i in range(n-1)} | {"long": "long"}
    inputs = {k: make_prompt(*CASES[v]) for k, v in jobs.items()}
    checks = {k: Audit() for k in jobs}
    ids: dict[str, list[int]] = {k: [] for k in jobs}
    stamps: dict[str, list[int]] = {k: [] for k in jobs}
    first: dict[str, int] = {}
    attempts: dict[str, str] = {}
    submitted: dict[str, int] = {}
    turns = []
    samples = []
    batches = []
    observed = 0
    step = BatchedDecode.step

    def record(batch: BatchedDecode, states: list[RequestState], tokens: torch.Tensor) -> torch.Tensor:
        nonlocal observed
        logits = step(batch, states, tokens)
        if logits.shape[:2] != (len(states), 1):
            raise RuntimeError("missing joint logits")
        for i, state in enumerate(states):
            checker = checks[state.request_id]
            for sparse in batch.segments[i].sparse.values():
                checker.selection(sparse.indices)
            checker.logits(logits[i:i+1])
        observed += len(states)
        return logits

    slots: dict[str, int] = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = memory(runtime)
    before = runtime.stats()
    start = perf_counter_ns()

    def submit(key: str) -> None:
        submitted[key] = perf_counter_ns()-start
        tenant = key.split(".")[-1]
        attempts[key] = runtime.submit(key, inputs[key], LIMIT, tenant=tenant, ignore_eos=True,
                                       on_prefill=checks[key].prefill if audit else None)

    for key in jobs:
        if key != "long":
            submit(key)
    while key := runtime.next_request:
        now = perf_counter_ns()-start
        if key not in first:
            first[key] = now
            slots[key] = runtime._requests[key].lease.slot
        decoding = bool(stamps[key])
        if not decoding:
            state = runtime._requests[key]
            offset = state.offset
            layer = state.partial.layer if state.partial else 0
            del state
        width = runtime.joint_width() if decoding else 0
        capture = nullcontext()
        if audit:
            capture = patch.object(BatchedDecode, "step", record) if width else checks[key].capture()
        with capture:
            events = runtime.advance_batch()
        end = perf_counter_ns()-start
        if not decoding:
            turns.append([key, offset, layer, now, end])
        if not events and not decoding:
            continue
        if len(events) != (width or 1) or events[0].request_id != key:
            raise RuntimeError("unexpected Decode group")
        if width:
            batches.append([end, [e.request_id for e in events]])
        for event in events:
            name = event.request_id
            if (event.attempt_id != attempts[name] or event.token_id is None
                    or event.token_index != len(ids[name])
                    or event.finish_reason != ("length" if event.token_index == LIMIT-1 else None)):
                raise RuntimeError("wrong attempt, sequence or termination")
            stamps[name].append(end)
            ids[name].append(event.token_id)
            if event.token_index in (0, LIMIT//2, LIMIT-1):
                samples.append(dict(key=name, index=event.token_index, ns=end, **memory(runtime)))
        if mixed and "long" not in attempts and all(len(ids[k]) >= 8 for k in attempts):
            submit("long")
    stats = verify_drain(runtime)
    rows = sum(len(keys) for _, keys in batches)
    if (rows != stats["wide_rows"]-before["wide_rows"] or (audit and observed != rows)
            or bool(rows) != runtime.wide_decode):
        raise RuntimeError("incorrect wide Decode coverage")
    if stats["decode_steps"]-before["decode_steps"] != len(jobs)*(LIMIT-1):
        raise RuntimeError("missing Decode steps")
    for key, recipe in jobs.items():
        if ids[key] != refs[recipe]["output_ids"] or len(ids[key]) != LIMIT:
            raise RuntimeError(f"ID drift or incomplete output for {key}")
        if audit:
            check(checks[key].report(ids[key]), refs[recipe])
    result = dict(mixed=mixed, audit=audit, jobs=jobs, slots=slots, stats=stats, initial=initial,
                  joint_rows=rows, observed_rows=observed, captures=stats["wide_captures"]-before["wide_captures"],
                  widths={w: sum(len(keys) == w for _, keys in batches) for w in (n-1, n)},
                  elapsed_ns=max(ts[-1] for ts in stamps.values()),
                  drained=memory(runtime), yields=stats["prefill_yields"]-before["prefill_yields"])
    if not audit:
        result.update(submitted_ns=submitted, first_dispatch_ns=first, tokens_ns=stamps,
                      prefill=turns, samples=samples, batches=batches)
    return result


def main() -> None:
    args = arguments(__doc__, concurrent=True)
    controls = json.loads(args.controls.read_text())
    if controls["environment"] != metadata(args):
        raise RuntimeError("controls do not match workload or environment")
    rows: list[dict[str, Any]] = []
    data = dict(slots=args.slots, waves=args.waves, layers=args.layers, rows=rows,
                control_sha256=sha256(args.controls.read_bytes()).hexdigest())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=args.context_tokens, max_active=args.slots,
                               token_budget=32768+(args.slots-1)*4096, prefill_slice_layers=args.layers,
                               max_waiting=(args.waves-1)*args.slots)
        for audit, mixed in ((True, True), (True, False), (False, True), (False, False)):
            print("start", args.slots, audit, mixed, flush=True)
            # Audit the initial cohort and one full FIFO refill before the longer replay.
            waves = 2 if audit else args.waves
            row = run(runtime, controls["controls"], mixed=mixed, waves=waves, audit=audit)
            rows.append(row)
            print("done", len(row["jobs"]), row["drained"], flush=True)
            args.output.write_text(json.dumps(data, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
