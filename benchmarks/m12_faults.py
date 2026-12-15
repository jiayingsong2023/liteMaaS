"""Seeded interruption of live joint Decode with queued replacements."""

from random import Random
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from m12_controls import CASES, LIMIT
from m9_baseline import make_prompt
from run_m12_multi import memory, verify_drain
from mini_pd_engine import CapacityError
from mini_pd_engine.qwen4_batch import BatchedDecode
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


class InjectedError(RuntimeError):
    """Application failure after a real joint GPU step."""


def interrupt(engine: Qwen4Runtime, controls: dict[str, Any], mode: str, rng: Random) -> dict[str, Any]:
    n = engine._max_active
    engine.wide_decode = engine.slice_round = True
    jobs = {str(i): f"s{(i+i//n)%n}" for i in range(n*2)}
    inputs = {k: make_prompt(*CASES[v]) for k, v in jobs.items()}
    checkpoint = rng.randint(2, 16)
    victim = str(rng.randrange(n))
    failed = set(list(jobs)[:n]) if mode == "error" else {victim}
    before = engine.stats()
    stamps: dict[str, list[int]] = {k: [] for k in jobs}
    terminal: set[str] = set()
    trigger = None
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    attempts = {k: engine.submit(k, ids, LIMIT, tenant=str(int(k)%n), ignore_eos=True) for k, ids in inputs.items()}
    try:
        engine.submit("full", [1], 1, tenant="overflow")
    except CapacityError:
        pass
    else:
        raise RuntimeError("overload was not rejected")

    original = BatchedDecode.step

    def fail(*args: Any, **kwargs: Any) -> None:
        original(*args, **kwargs)
        raise InjectedError

    while engine.next_request:
        if trigger is None and len(stamps[str(n-1)]) >= checkpoint and engine.joint_width() == n:
            trigger = perf_counter_ns()-start
            if mode == "error":
                with patch.object(BatchedDecode, "step", fail):
                    try:
                        engine.advance_batch()
                    except InjectedError:
                        terminal.update(failed)
                    else:
                        raise RuntimeError("fault not propagated")
                if engine.decode.batches or engine.stats()["active_handles"]:
                    raise RuntimeError("stale joint bindings")
            elif mode == "cancel":
                if not engine.cancel(victim, attempts[victim]):
                    raise RuntimeError("missed cancellation")
                terminal.add(victim)
            elif mode == "timeout":
                engine._requests[victim].deadline = 0
            else:
                raise ValueError("unknown mode")
            continue
        events = engine.advance_batch()
        now = perf_counter_ns()-start
        for event in events:
            key = event.request_id
            i = len(stamps[key])
            if key in terminal or event.attempt_id != attempts[key] or event.token_index != i:
                raise RuntimeError("stale, duplicated or out-of-order output")
            if event.finish_reason == "timeout":
                if mode != "timeout" or key != victim or event.token_id is not None:
                    raise RuntimeError("unexpected timeout")
                terminal.add(key)
                continue
            if (event.token_id != controls[jobs[key]]["output_ids"][i]
                    or event.finish_reason != ("length" if i+1 == LIMIT else None)):
                raise RuntimeError(f"output changed after interruption: {key} at {i}")
            stamps[key].append(now)
            if event.finish_reason:
                terminal.add(key)
    elapsed = perf_counter_ns()-start
    stats = verify_drain(engine, rejections=before["admission_rejections"]+1)
    if (trigger is None or terminal != set(jobs) or any(engine.cancel(k, attempts[k]) for k in failed)
            or any((len(ts) < LIMIT) != (k in failed) for k, ts in stamps.items())):
        raise RuntimeError("unexpected termination or incomplete recovery")
    return dict(mode=mode, checkpoint=checkpoint, interrupted=sorted(failed), trigger_ns=trigger,
                elapsed_ns=elapsed, tokens_ns=stamps, stats=stats, drained=memory(engine))
