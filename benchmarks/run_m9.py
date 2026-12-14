"""M9 single-GPU Qwen4 acceptance. Use a dedicated process with the Qwen4 overlay."""

import argparse
from contextlib import nullcontext
import gc
import json
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import torch

from m9_baseline import Audit, CHUNK, LENGTHS, check, load_model, make_prompt
from mini_pd_engine.qwen4 import ReferenceModel, generate
from mini_pd_engine.qwen4_connector import ProcessConnector
from mini_pd_engine.qwen4_runtime import PrefillExecutor, Qwen4Runtime, RequestState
from mini_pd_engine.qwen4_weight_ipc import export_experts
from profile_qwen4_breakdown import snapshot


def expected(args: argparse.Namespace, size: int) -> dict[str, Any]:
    record = json.loads((args.baselines / f"baseline-{size}.json").read_text())
    if (record["context_tokens"] != size or record["prompt_tokens"] != LENGTHS[size]
            or record["prefill_chunk_tokens"] != CHUNK or record["output_tokens"] != 512):
        raise ValueError("wrong baseline dimensions")
    return record["audit"]


def drained(runtime: Qwen4Runtime) -> dict[str, int]:
    stats = runtime.stats()
    if runtime.next_request is not None or any(stats[k] for k in (
        "active", "reserved_tokens", "active_handles", "occupied_slots",
    )):
        raise RuntimeError(f"requests did not drain: {stats}")
    if "total_pages" in stats and (
        stats["free_pages"] != stats["total_pages"] or stats["reserved_pages"] or stats["assigned_pages"]
    ):
        raise RuntimeError(f"page leases did not drain: {stats}")
    return stats


def local(
    runtime: Qwen4Runtime, cases: dict[str, dict[str, Any]], prompts: dict[str, list[int]], audit: bool,
) -> dict[str, Any]:
    audits = {name: Audit() for name in cases}
    ids: dict[str, list[int]] = {name: [] for name in cases}
    times: dict[str, list[int]] = {name: [] for name in cases}
    last: str | None = None
    switches = 0
    before = runtime.stats()
    start = perf_counter_ns()
    for name in cases:
        runtime.submit(name, prompts[name], 512, tenant="bench", ignore_eos=True,
                       on_prefill=audits[name].prefill if audit else None)
    while name := runtime.next_request:
        if last and last != name:
            switches += 1
        last = name
        with audits[name].capture() if audit else nullcontext():
            event = runtime.advance()
        if event:
            times[name].append(perf_counter_ns() - start)
            if (event.request_id != name or event.token_index != len(ids[name]) or event.token_id is None
                    or event.finish_reason != ("length" if event.token_index == 511 else None)):
                raise RuntimeError("invalid event stream")
            ids[name].append(event.token_id)
    result: dict[str, Any] = {"mode": "shared", "audit": audit, "switches": switches,
                              "handoff_bytes": 0, "stats": drained(runtime)}
    if switches:
        count = result["stats"]["switches"] - before["switches"]
        if count != switches:
            raise RuntimeError("inconsistent dispatch counts")
        result["switch_dispatch_ns"] = result["stats"]["switch_dispatch_ns"] - before["switch_dispatch_ns"]
        result["switch_state_copy_bytes"] = 0
    for name, reference in cases.items():
        if ids[name] != reference["output_ids"]:
            raise RuntimeError(f"wrong output for {name}")
        if audit:
            check(audits[name].report(ids[name]), reference)
        else:
            result[name] = {"ttft_ms": times[name][0] / 1e6, "elapsed_ms": times[name][-1] / 1e6,
                            "decode_tok_s": 511e9 / (times[name][-1] - times[name][0])}
    if len(cases) > 1 and switches < 3:
        raise RuntimeError("no interleaving")
    return result


def interleave(args: argparse.Namespace, model: ReferenceModel, *, paged: bool = False) -> list[dict[str, Any]]:
    runtime = Qwen4Runtime(model, context_tokens=args.context_tokens, paged=paged,
                           token_budget=sum(LENGTHS) if paged else None)
    cases = {str(n): expected(args, n) for n in LENGTHS}
    prompts = {str(n): make_prompt(length) for n, length in LENGTHS.items()}
    shared = next((i for i, (a, b) in enumerate(zip(*prompts.values())) if a != b),
                  min(map(len, prompts.values())))
    rows = [dict(same_tenant_common_tokens=shared, eligible_blocks=shared // CHUNK, reused_tokens=0)]
    for audited in (True, False):
        rows.append(local(runtime, cases, prompts, audited))
        print(rows[-1], flush=True)
    # End a different prompt while the surviving Graph is live. Immediately
    # reclaim that slot under the same ID but a different attempt.
    survivor = Audit()
    runtime.submit("live", prompts["4096"], 512, tenant="bench", ignore_eos=True, on_prefill=survivor.prefill)
    attempt = runtime.submit("cancel", make_prompt(3583, 114), 8, tenant="other", ignore_eos=True)
    output: list[int] = []
    replacement: list[int] = []
    cancelled = False
    while name := runtime.next_request:
        with survivor.capture() if name == "live" else nullcontext():
            event = runtime.advance()
        if event is None:
            continue
        assert event.token_id is not None
        if name == "live":
            output.append(event.token_id)
        elif event.attempt_id == attempt:
            if event.token_index == 1:
                if runtime.stats()["occupied_slots"] != 2 or not runtime.cancel(name, attempt):
                    raise RuntimeError("cancel failed")
                cancelled = True
                runtime.submit(name, prompts["4096"], 8, tenant="bench", ignore_eos=True)
                if runtime.cancel(name, attempt):
                    raise RuntimeError("stale cancellation accepted")
        else:
            replacement.append(event.token_id)
    if not cancelled or replacement != cases["4096"]["output_ids"][:8]:
        raise RuntimeError("slot reuse failed")
    check(survivor.report(output), cases["4096"])
    rows.append({"cancel_after_t2": drained(runtime), "survivor_audited": True, "replacement_ids": replacement})
    return rows


def regression(args: argparse.Namespace, model: ReferenceModel) -> list[dict[str, Any]]:
    """Bracket the new scheduler with the unchanged generator on the same load."""
    size = args.context_tokens
    prompt = make_prompt(LENGTHS[size])
    ref = expected(args, size)
    runtime = Qwen4Runtime(model, context_tokens=size, paged=False)
    rows: list[dict[str, Any]] = []
    for trial in range(args.pairs + 1):
        for mode in (("generate", "shared") if trial % 2 else ("shared", "generate")):
            start = perf_counter_ns()
            if mode == "generate":
                result = generate(model, prompt, 512, context_tokens=size, ignore_eos=True,
                                  prefill_chunk_tokens=CHUNK)
                times = result["token_ns"]
                if result["output_ids"] != ref["output_ids"]:
                    raise RuntimeError("generator changed")
                metrics = dict(ttft_ms=times[0] / 1e6, decode_tok_s=511e9 / (times[-1] - times[0]))
            else:
                run = local(runtime, {"A": ref}, {"A": prompt}, False)
                metrics = {key: run["A"][key] for key in ("ttft_ms", "decode_tok_s")}
            row = dict(trial=trial, mode=mode, elapsed_ms=(perf_counter_ns() - start) / 1e6, **metrics)
            rows.append(row)
            print(row, flush=True)
    return rows


def _read(pipe: Connection) -> Any:
    if not pipe.poll(300):
        raise TimeoutError("Decode peer stalled")
    return pipe.recv()


def _decode_worker(args: argparse.Namespace, pipe: Connection) -> None:
    """Import weights once, then consume only committed Prefill state."""
    with pipe, load_model(args, expert_pipe=pipe) as model:
        runtime = Qwen4Runtime(model, context_tokens=args.context_tokens, max_active=1, paged=args.paged)
        executor = runtime.decode
        prompt = make_prompt(LENGTHS[args.context_tokens])
        pipe.send(("ready", model.experts.slab.nbytes))
        while command := _read(pipe):
            mode, audited = command
            channel = ProcessConnector(mode, pipe, model.weights.device)
            state = RequestState("A", "attempt", "bench", tuple(prompt), 512, True)
            if runtime.memory:
                state.lease = runtime.memory.reserve(state.reservation)
            audit = Audit()
            # Check all imported tensor bytes before the first mutation.
            executor.begin(state, channel, 0)
            torch.cuda.synchronize()
            bound = perf_counter_ns()
            if audited:
                cache = state.cache
                if state.lease:
                    from mini_pd_engine.qwen4_paged import logical_cache

                    cache = logical_cache(cache)
                imported = snapshot(torch.empty(0), cache)["cache"]
                del cache
                if {k: list(value) for k, value in imported.items()} != expected(args, args.context_tokens)["cache"]:
                    raise RuntimeError("received state differs from baseline")
            with audit.capture() if audited else nullcontext():
                while len(state.output) < state.limit:
                    executor.advance(state)
            if state.lease:
                state.lease.release()
            pipe.send((bound, perf_counter_ns(), state.output, audit.decode_report() if audited else None,
                       drained(runtime) if runtime.memory else None))
            del state
        torch.cuda.synchronize()
        del executor, runtime, model
    gc.collect()


def compare(args: argparse.Namespace, model: ReferenceModel) -> list[dict[str, Any]]:
    size = args.context_tokens
    prompt = make_prompt(LENGTHS[size])
    ref = expected(args, size)
    runtime = Qwen4Runtime(model, context_tokens=size, paged=args.paged, max_active=1)
    producer = PrefillExecutor(model, CHUNK)
    ctx = get_context("spawn")
    pipe, peer = ctx.Pipe()
    worker = ctx.Process(target=_decode_worker, args=(args, peer))
    worker.start()
    peer.close()
    rows: list[dict[str, Any]] = []
    try:
        offer = export_experts(model)
        pipe.send_bytes(offer)
        if _read(pipe) != ("ready", model.experts.slab.nbytes):
            raise RuntimeError("shared weight setup failed")
        rows.append({"shared_expert_bytes": model.experts.slab.nbytes, "descriptor_bytes": len(offer)})
        print(rows[-1], flush=True)
        for trial in range(args.pairs + 1):
            audited = trial == 0
            modes = ("shared", "tcp", "hip-ipc")
            for mode in modes if trial % 2 else reversed(modes):
                print(trial, mode, flush=True)
                if mode == "shared":
                    rows.append(local(runtime, {"A": ref}, {"A": prompt}, audited))
                    continue
                channel = ProcessConnector(mode, pipe, model.weights.device)
                pipe.send((mode, audited))
                audit = Audit()
                state = RequestState("A", "attempt", "bench", tuple(prompt), 512, True,
                                     on_prefill=audit.prefill if audited else None)
                start = perf_counter_ns()
                if runtime.memory:
                    state.lease = runtime.memory.reserve(state.reservation)
                with audit.capture() if audited else nullcontext():
                    while (token := producer.advance(state)) is None:
                        pass
                t1 = perf_counter_ns()
                logical = channel.publish(state.cache, prompt, token)
                channel.release()
                if state.lease:
                    state.lease.release()
                bound, end, ids, decode, peer_stats = _read(pipe)
                if channel.pending or ids != ref["output_ids"]:
                    raise RuntimeError("bad handoff or changed IDs")
                row = dict(mode=mode, audit=audited, logical_bytes=logical, packed_bytes=channel.packed_bytes,
                           released=not channel.pending)
                if runtime.memory:
                    row.update(prefill_stats=drained(runtime), decode_stats=peer_stats)
                if audited:
                    check({**audit.prefill_report(), **decode, "output_ids": ids}, ref)
                else:
                    row.update(prefill_ms=(t1-start)/1e6, handoff_bind_ms=(bound-t1)/1e6,
                               elapsed_ms=(end-start)/1e6, decode_tok_s=511e9/(end-bound))
                rows.append(row)
                del state
        pipe.send(None)
        worker.join(90)
        if worker.exitcode != 0:
            raise RuntimeError(f"Decode exit {worker.exitcode}")
    finally:
        pipe.close()
        if worker.is_alive():
            worker.terminate()
            worker.join(10)
            if worker.is_alive():
                worker.kill()
                worker.join()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    modes = {"interleave": interleave, "compare": compare, "regression": regression}
    parser.add_argument("--mode", choices=modes, required=True)
    parser.add_argument("--paged", action="store_true", help="compare M10 paged handoffs")
    parser.add_argument("--context-tokens", type=int, choices=LENGTHS, default=4096)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.paged and args.mode != "compare":
        parser.error("--paged requires --mode compare")
    if args.pairs < 1 or (args.mode == "interleave" and args.context_tokens != 32768):
        parser.error("need >=1 timed round and context 32768 for interleave")
    with load_model(args) as model:
        rows = modes[args.mode](args, model)
    report = dict(device=torch.cuda.get_device_name(), context=args.context_tokens, mode=args.mode,
                  paged=args.paged, rows=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
