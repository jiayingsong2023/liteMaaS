"""M12 Decode under mixed arrivals and sustained FIFO replenishment."""

from collections import deque
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns, sleep
from typing import Any, TYPE_CHECKING
from unittest.mock import patch

import torch

from m9_baseline import Audit, check, load_model, make_prompt
from m12_controls import CASES, LIMIT, arguments, metadata
from run_m9 import drained
from mini_pd_engine.qwen4_batch import BatchedDecode
from mini_pd_engine.qwen4_runtime import Qwen4Runtime, RequestState

if TYPE_CHECKING:
    from run_m13_mixed import CacheProbe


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
    return execute(runtime, refs, jobs, inputs, {k: LIMIT for k in jobs}, mixed=mixed, audit=audit)


def execute(runtime: Qwen4Runtime, refs: dict[str, Any], jobs: dict[str, str],
            inputs: dict[str, list[int]], limits: dict[str, int], *, mixed: bool, audit: bool,
            arrivals: dict[str, tuple[int, str]] | None = None,
            probe: "CacheProbe | None" = None) -> dict[str, Any]:
    n = runtime._max_active
    pending = deque(sorted(arrivals, key=lambda k: arrivals[k][0])) if arrivals else deque()
    dispatches = []
    checks = {k: probe.checker(k) if probe and audit else Audit() for k in jobs}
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
        tenant = arrivals[key][1] if arrivals else key.split(".")[-1]
        attempts[key] = runtime.submit(key, inputs[key], limits[key], tenant=tenant, ignore_eos=True,
                                       on_prefill=checks[key].prefill if audit else None)

    if arrivals is None:
        for key in jobs:
            if key != "long":
                submit(key)
    while pending or runtime.next_request:
        while pending and arrivals:
            wait = arrivals[pending[0]][0]*1_000_000-(perf_counter_ns()-start)
            if wait <= 0:
                submit(pending.popleft())
            elif runtime.next_request:
                break
            else:
                sleep(wait/1e9)
        key = runtime.next_request
        if key is None:
            raise RuntimeError("no dispatch after arrival")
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
        if arrivals is not None:
            dispatches.append([now, end, width or int(decoding)])
        if not decoding:
            turns.append([key, offset, layer, now, end])
            if probe and not offset and not layer:
                probe.observe(runtime, key)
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
                    or event.finish_reason != ("length" if event.token_index == limits[name]-1 else None)):
                raise RuntimeError("wrong attempt, sequence or termination")
            stamps[name].append(end)
            ids[name].append(event.token_id)
            if event.token_index in (0, limits[name]//2, limits[name]-1):
                samples.append(dict(key=name, index=event.token_index, ns=end, **memory(runtime)))
        if arrivals is None and mixed and "long" not in attempts and all(len(ids[k]) >= 8 for k in attempts):
            submit("long")
    cache = probe.finish(runtime) if probe else {}
    stats = verify_drain(runtime)
    rows = sum(len(keys) for _, keys in batches)
    if (rows != stats["wide_rows"]-before["wide_rows"] or (audit and observed != rows)
            or bool(rows) != runtime.wide_decode):
        raise RuntimeError("incorrect wide Decode coverage")
    if stats["decode_steps"]-before["decode_steps"] != sum(limits.values())-len(jobs):
        raise RuntimeError("missing Decode steps")
    for key, recipe in jobs.items():
        if ids[key] != refs[recipe]["output_ids"] or len(ids[key]) != limits[key]:
            raise RuntimeError(f"ID drift or incomplete output for {key}")
        if audit and probe:
            probe.validate(key, ids[key], refs[recipe])
        elif audit:
            check(checks[key].report(ids[key]), refs[recipe])
    result = dict(mixed=mixed, audit=audit, jobs=jobs, slots=slots, stats=stats, initial=initial,
                  joint_rows=rows, observed_rows=observed, captures=stats["wide_captures"]-before["wide_captures"],
                  widths={w: sum(len(keys) == w for _, keys in batches)
                          for w in (range(2, n+1) if runtime.adaptive_decode else (n-1, n))},
                  elapsed_ns=max(ts[-1] for ts in stamps.values()),
                  drained=memory(runtime), yields=stats["prefill_yields"]-before["prefill_yields"])
    if probe:
        result.update(cache=cache, chunks=stats["prefill_chunks"]-before["prefill_chunks"])
    if arrivals is not None:
        result.update(start_ns=start, arrivals=arrivals, limits=limits, dispatches=dispatches,
                      output_sha256={k: sha256(json.dumps(v).encode()).hexdigest() for k, v in ids.items()})
    if not audit or arrivals is not None:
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
