"""Single-load, closed-loop adaptive Decode with real replacement and optional faults."""

import argparse
from collections import Counter, deque
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
from time import perf_counter_ns, thread_time_ns
from typing import Any
from unittest.mock import patch

import torch

from m9_baseline import Audit, check, load_model
from m12_arrivals import recipe, references
from m12_controls import metadata
from m12_faults import InjectedError
from run_m12_multi import memory, verify_drain
from mini_pd_engine import CapacityError
from mini_pd_engine.qwen4 import GGUFWeights, ReferenceModel
from mini_pd_engine.qwen4_batch import BatchedDecode
from mini_pd_engine.qwen4_runtime import Qwen4Runtime, RequestState


def workload(seed: int) -> list[str]:
    rng = Random(seed)
    # Repeated mixed-length traffic, including short requests that split the FIFO.
    names = [f"branch{i}" for i in range(8)] + ["chat", "doc"]
    for i in range(3):
        wave = [f"s{j}" for j in range(8)] + ["chat", "chat", f"branch{i}", f"branch{7-i}"]
        rng.shuffle(wave)
        names.extend(wave)
    return names


def run(engine: Qwen4Runtime, refs: dict[str, Any], *, jobs: int, seconds: int,
        audit: bool, faults: bool, seed: int, trace_ple: bool = False) -> dict[str, Any]:
    recipes = workload(seed)
    prompts = {name: recipe(name) for name in recipes}
    rng = Random(seed)
    attempts: dict[str, str] = {}
    checks: dict[str, Audit] = {}
    tokens: dict[str, list[int]] = {}
    submitted: list[int] = []
    terminal: dict[str, str] = {}
    slots: dict[str, int] = {}
    arrivals: list[str] = []
    records = []
    samples = []
    errors = []
    verified = []
    observed = 0
    gathers: list[dict[str, Any]] = []
    gather = GGUFWeights.gather

    def timed_gather(weights: GGUFWeights, name: str, indices: torch.Tensor) -> torch.Tensor:
        before = resource.getrusage(resource.RUSAGE_THREAD)
        cpu = thread_time_ns()
        start_ns = perf_counter_ns()
        result = gather(weights, name, indices)
        elapsed = perf_counter_ns()-start_ns
        after = resource.getrusage(resource.RUSAGE_THREAD)
        gathers.append(dict(index=len(records), name=name, rows=indices.numel(), wall_ns=elapsed,
                            cpu_ns=thread_time_ns()-cpu, major=after.ru_majflt-before.ru_majflt,
                            input_blocks=after.ru_inblock-before.ru_inblock))
        return result

    step = BatchedDecode.step
    next_fault = 2
    modes = deque(["error", "cancel", "timeout"])
    rejections = 0

    def record(batch: BatchedDecode, states: list[RequestState], ids: torch.Tensor) -> torch.Tensor:
        nonlocal observed
        logits = step(batch, states, ids)
        if logits.shape[:2] != (len(states), 1):
            raise RuntimeError("incorrect joint logits")
        for i, state in enumerate(states):
            checker = checks[state.request_id]
            for sparse in batch.segments[i].sparse.values():
                checker.selection(sparse.indices)
            checker.logits(logits[i:i+1])
        observed += len(states)
        return logits

    def reject() -> None:
        nonlocal rejections
        try:
            engine.submit("overflow", [1], 1, tenant="extra")
        except CapacityError:
            rejections += 1
        else:
            raise RuntimeError("queue capacity exceeded")

    def fail(*args: Any, **kw: Any) -> None:
        step(*args, **kw)
        raise InjectedError("after joint execution")

    def submit() -> None:
        i = len(arrivals)
        key = str(i)
        name = recipes[i % len(recipes)]
        prompt, limit = prompts[name]
        submitted.append(perf_counter_ns()-start)
        arrivals.append(name)
        tokens[key] = []
        if audit:
            checks[key] = Audit()
        attempts[key] = engine.submit(key, prompt, limit, tenant=str(i%4), ignore_eos=True,
                                      on_prefill=checks[key].prefill if audit else None)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    for _ in range(16):
        submit()
    reject()
    cutoff = 0
    while key := engine.next_request:
        if not cutoff and ((seconds and perf_counter_ns()-start >= seconds*10**9)
                           or (not seconds and len(arrivals) == jobs)):
            cutoff = perf_counter_ns()-start
        active = len(engine._requests)
        if not cutoff and (active != 8 or len(engine._waiting) != 8):
            raise RuntimeError("lost saturation")
        if list(engine._requests) + list(engine._waiting) != [k for k in attempts if k not in terminal]:
            raise RuntimeError("non-FIFO admission")
        decode = bool(tokens[key])
        width = engine.joint_width() if decode else 0
        queue = list(engine._decode)
        members = queue[:width] if width else [key]
        kind = "decode" if decode else "prefill"
        # Only the post-step exception requires a partial joint prefix. A
        # deadline or cancellation may interrupt any live Decode head.
        eligible = 2 <= width < len(queue) if modes[0] == "error" else decode
        if faults and not cutoff and len(terminal) >= next_fault and eligible:
            kind = modes[0]
            modes.rotate(-1)
            if kind != "error":
                members = [key]
            next_fault = len(terminal)+rng.randint(5, 9)
            reject()
        physical = [engine._requests[k].lease.slot for k in members]
        for member, slot in zip(members, physical, strict=True):
            if slots.setdefault(member, slot) != slot:
                raise RuntimeError("migrated request")
        captures = engine.decode.wide_captures
        evictions = engine.decode.evictions
        before = len(terminal)
        begin = perf_counter_ns()-start
        events = ()
        if kind == "cancel":
            if not engine.cancel(key, attempts[key]):
                raise RuntimeError("missing cancellation")
            terminal[key] = kind
        elif kind == "timeout":
            engine._requests[key].deadline = 0
            expired, = engine.advance_batch()
            if (expired.request_id != key or expired.attempt_id != attempts[key] or expired.token_id is not None
                    or expired.token_index != len(tokens[key]) or expired.finish_reason != "timeout"):
                raise RuntimeError("wrong expiry")
            terminal[key] = kind
        elif kind == "error":
            pending = engine._pending_round.difference(attempts[k] for k in members)
            remaining = queue[width:]
            waiting = list(engine._waiting)
            with patch.object(BatchedDecode, "step", fail):
                try:
                    engine.advance_batch()
                except InjectedError:
                    pass
                else:
                    raise RuntimeError("missing joint exception")
            if (not remaining or list(engine._decode) != remaining or engine._pending_round != pending
                    or any(set(group).intersection(physical) for group in engine.decode.batches)
                    or not set(waiting[:width]) <= engine._requests.keys()):
                raise RuntimeError("failed prefix contaminated survivors")
            errors.append(dict(index=len(records), suffix=remaining, replacements=waiting[:width]))
            for k in members:
                terminal[k] = kind
        else:
            context = nullcontext()
            if audit:
                context = patch.object(BatchedDecode, "step", record) if width else checks[key].capture()
            probe = patch.object(GGUFWeights, "gather", timed_gather) if trace_ple and not decode else nullcontext()
            with context, probe:
                events = engine.advance_batch()
            if (decode or events) and [e.request_id for e in events] != members:
                raise RuntimeError("wrong event order")
        end = perf_counter_ns()-start
        for event in events:
            k = event.request_id
            index = len(tokens[k])
            expected = refs[arrivals[int(k)]]
            stop = index+1 == len(expected["output_ids"])
            if (k in terminal or event.attempt_id != attempts[k] or event.token_index != index
                    or event.token_id != expected["output_ids"][index]
                    or event.finish_reason != ("length" if stop else None)):
                raise RuntimeError(f"output mismatch {k} at {index}")
            tokens[k].append(event.token_id)
            if stop:
                terminal[k] = "length"
                if audit:
                    check(checks.pop(k).report(tokens[k]), expected)
                    verified.append(k)
        if kind in ("error", "timeout", "cancel"):
            print("injected", kind, members, "after", before, flush=True)
            if any(engine.cancel(k, attempts[k]) for k in members):
                raise RuntimeError("stale attempt was cancellable")
            for k in members:
                checks.pop(k, None)
        records.append([begin, end, kind, [int(k) for k in members], physical, len(events),
                        engine.decode.wide_captures-captures, engine.decode.evictions-evictions,
                        len(engine.decode.batches), active])
        if len(terminal) != before:
            if not cutoff:
                for _ in range(len(terminal)-before):
                    if not seconds and len(arrivals) == jobs:
                        break
                    submit()
            samples.append(dict(index=len(records)-1, done=len(terminal), groups=len(engine.decode.batches),
                                **memory(engine)))
            if len(terminal)//8 > before//8:
                print("progress", len(terminal), round(end/1e9, 2), engine.decode.wide_captures,
                      engine.decode.evictions, len(errors), samples[-1]["allocated"], samples[-1]["reserved"],
                      flush=True)
    stats = verify_drain(engine, rejections=rejections)
    print("outcomes", Counter(terminal.values()), "joint audits", observed, stats["wide_rows"], flush=True)
    if not cutoff or terminal.keys() != attempts.keys() or checks:
        raise RuntimeError(f"incomplete requests {attempts.keys()-terminal.keys()}, pending audits {checks.keys()}")
    if faults and not {"cancel", "timeout", "error"} <= set(terminal.values()):
        raise RuntimeError(f"incomplete fault coverage {Counter(terminal.values())}")
    if audit and observed != stats["wide_rows"]:
        raise RuntimeError("incomplete joint row audit")
    return dict(audit=audit, jobs=jobs, seconds=seconds, faults=faults, seed=seed, arrivals=arrivals,
                submitted_ns=submitted, cutoff_ns=cutoff, elapsed_ns=end, records=records,
                terminal=terminal, samples=samples, stats=stats, drained=memory(engine), errors=errors,
                verified=verified, observed=observed, ple_gathers=gathers,
                outputs={k: sha256(json.dumps(v).encode()).hexdigest() for k, v in tokens.items()})


def collect(args: argparse.Namespace, model: ReferenceModel, refs: dict[str, Any]) -> dict[str, Any]:
    engine = Qwen4Runtime(model, context_tokens=32768, max_active=8, max_waiting=8, token_budget=61440,
                          prefill_slice_layers=4, slice_round=True, chunk_round=True,
                          adaptive_decode=True, stable_slots=True, reuse_graph_warmup=args.reuse_graph_warmup)
    result = run(engine, refs, jobs=args.jobs, seconds=args.seconds, audit=args.audit,
                 faults=args.faults, seed=args.seed, trace_ple=args.trace_ple)
    result.update(prefetch_ple=model.weights.prefetch_ple,
                  controls=[sha256(p.read_bytes()).hexdigest() for p in (args.controls, args.extra)],
                  reuse_graph_warmup=args.reuse_graph_warmup, limit=engine.decode.GROUP_LIMIT)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "config", "output", "controls", "extra"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1215)
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reuse-graph-warmup", action="store_true")
    parser.add_argument("--trace-ple", action="store_true")
    parser.add_argument("--prefetch-ple", action="store_true")
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    if args.jobs < 24 or args.seconds < 0:
        parser.error("expected at least 24 requests or a positive duration")
    refs = references(args.controls, args.extra, metadata(args))
    with load_model(args, prefetch_ple=args.prefetch_ple) as model:
        result = collect(args, model, refs)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, separators=(",", ":"))+"\n")
        print("done", result["elapsed_ns"]/1e9, result["stats"], flush=True)


if __name__ == "__main__":
    main()
