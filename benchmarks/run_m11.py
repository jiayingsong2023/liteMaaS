"""M11 two-slot audit and paired scalar/continuous Decode measurements."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from m9_baseline import Audit, CHUNK, LENGTHS, _raw, check, load_model, make_prompt
from run_m9 import drained, expected
from mini_pd_engine.qwen4_batch import BatchedDecode
from mini_pd_engine.qwen4_graph import _state_tensors
from mini_pd_engine.qwen4_runtime import Qwen4Runtime, RequestState


def checkpoint(state: RequestState) -> dict[str, str]:
    """Compare live data after Decode, including state hidden behind Graph addresses."""
    assert state.lease and state.segments and state.offset == state.lease.length
    rows = state.lease.rows(0, state.offset)
    gdn, qsa = sha256(), sha256()
    for index, layer in enumerate(state.cache.layers):
        if hasattr(layer, "recurrent_states"):
            for t in _state_tensors(layer):
                gdn.update(_raw(t))
        else:
            sparse = state.segments.sparse[index]
            count, tail = divmod(state.offset, sparse.ratio)
            for t in (sparse.k.index_select(2, rows), sparse.v.index_select(2, rows),
                      sparse.pooled[:, :count], sparse.tail[:, :tail]):
                qsa.update(_raw(t))
    return dict(gdn=gdn.hexdigest(), qsa=qsa.hexdigest())


def trial(
    runtime: Qwen4Runtime, prompts: dict[str, list[int]], limit: int, *, batch: bool, audit: bool,
    references: dict[str, dict[str, Any]] | None = None,
    replace: bool = False,
    trace: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    checks = {name: Audit() for name in prompts}
    outputs: dict[str, list[int]] = {name: [] for name in prompts}
    stamps: dict[str, list[int]] = {name: [] for name in prompts}
    first: dict[str, int] = {}
    snapshots = {}
    before = runtime.stats()
    observed = 0
    original = BatchedDecode.step

    def record(pair: BatchedDecode, states: list[RequestState], ids: torch.Tensor) -> torch.Tensor:
        nonlocal observed
        logits = original(pair, states, ids)
        if logits.shape[:2] != (2, 1):
            raise RuntimeError("missing joint logits")
        for i, state in enumerate(states):
            if state.request_id == "victim":
                continue
            checker = checks[state.request_id]
            for sparse in pair.segments[i].sparse.values():
                checker.selection(sparse.indices)
            checker.logits(logits[i:i+1])
        observed += 1
        return logits

    start = perf_counter_ns()
    if replace:
        victim = runtime.submit("victim", make_prompt(2203, 115), limit, tenant="third", ignore_eos=True)
        while not runtime.advance_batch():
            pass
    attempts = {name: runtime.submit(name, prompt, limit, tenant=name, ignore_eos=True,
                                     on_prefill=checks[name].prefill if audit else None)
                for name, prompt in prompts.items()}
    if replace and runtime.stats()["waiting"] != 1:
        raise RuntimeError("expected one queued arrival")
    cancelled = False
    pairs = 0
    with patch.object(BatchedDecode, "step", record) if audit else nullcontext():
        while name := runtime.next_request:
            first.setdefault(name, perf_counter_ns() - start)
            paired = batch and runtime.pair_ready()
            if trace is not None:
                state = runtime._requests[name]
                prefill = state.slot is None
                offset = state.offset
                layer = state.partial.layer if state.partial else 0
                dispatch = perf_counter_ns() - start
            with checks[name].capture() if audit and not paired and name in checks else nullcontext():
                if batch:
                    events = runtime.advance_batch()
                else:
                    single = runtime.advance()
                    events = (single,) if single else ()
            if len(events) == 2:
                pairs += 1
            now = perf_counter_ns() - start
            if trace is not None and prefill:
                stop = state.partial.layer if state.partial else runtime.model.model.config.num_hidden_layers
                trace.setdefault("prefill", []).append([name, offset, layer, stop, dispatch, now])
            for event in events:
                key = event.request_id
                if key == "victim":
                    if pairs == 2:
                        cancelled = runtime.cancel(key, victim)
                        if not cancelled or runtime.cancel(key, victim) or runtime.stats()["waiting"]:
                            raise RuntimeError("replacement failed")
                    continue
                if (event.attempt_id != attempts[key] or event.token_index != len(outputs[key])
                        or event.finish_reason != ("length" if event.token_index == limit - 1 else None)
                        or event.token_id is None):
                    raise RuntimeError("invalid attempt, event order or termination")
                outputs[key].append(event.token_id)
                stamps[key].append(now)
                if audit and runtime.context_tokens == 4096 and event.token_index in (7, 63):
                    snapshots[f"{key}-{event.token_index+1}"] = checkpoint(runtime._requests[key])
    stats = drained(runtime)
    if trace is not None:
        trace["tokens_ns"] = stamps
    if (stats["waiting"] or stats["paired_steps"] - before["paired_steps"] != pairs
            or (batch and not pairs) or (audit and observed != pairs) or (replace and not cancelled)):
        raise RuntimeError("missing or inconsistent paired execution")
    reports = {}
    metrics = {}
    for key, tokens in outputs.items():
        if len(tokens) != limit:
            raise RuntimeError(f"incomplete event stream for {key}")
        if references and tokens != references[key]["output_ids"]:
            expected_ids = references[key]["output_ids"]
            index = next((i for i, (a, b) in enumerate(zip(tokens, expected_ids)) if a != b),
                         min(len(tokens), len(expected_ids)))
            raise RuntimeError(f"ID drift in {key} at output {index}")
        if audit:
            reports[key] = checks[key].report(tokens)
            if references:
                check(reports[key], references[key])
        times = stamps[key]
        metrics[key] = dict(queue_ms=first[key]/1e6, ttft_ms=times[0]/1e6, elapsed_ms=times[-1]/1e6,
                            decode_tok_s=(limit-1)*1e9/(times[-1]-times[0]),
                            max_gap_ms=max(b-a for a, b in zip(times, times[1:]))/1e6)
    end = max(ts[-1] for ts in stamps.values())
    begin = max(ts[0] for ts in stamps.values())
    finish = min(ts[-1] for ts in stamps.values())
    joint = sum(begin < v <= finish for ts in stamps.values() for v in ts)
    row = dict(batch=batch, audit=audit, paired_steps=pairs, observed_pair_logits=observed,
               scalar_steps=stats["decode_steps"]-before["decode_steps"]-2*pairs, stats=stats)
    if snapshots:
        row.update(checkpoints=snapshots, cancelled=cancelled)
    if not audit:
        row.update(requests=metrics, total_ms=end/1e6, throughput_tok_s=limit*len(prompts)*1e9/end,
                   overlap_tok_s=joint*1e9/(finish-begin) if finish > begin else None)
    print(row["batch"], row["audit"], pairs, row.get("throughput_tok_s"), flush=True)
    return row, reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context-tokens", type=int, choices=LENGTHS, default=32768)
    parser.add_argument("--baselines", type=Path, default=Path(__file__).parent / "results/2026-12-14/m9")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need a timed pair")
    long = args.context_tokens == 32768
    limit = 512 if long else 128
    cases = {"a": (3583, 113), "b": (32253, 113) if long else (2717, 114)}
    prompts = {name: make_prompt(*recipe) for name, recipe in cases.items()}
    data: dict[str, Any] = dict(model=args.model.name, config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                                context=args.context_tokens, prompts=cases, output_tokens=limit, chunk=CHUNK,
                                device=torch.cuda.get_device_name(), hip=torch.version.hip, torch=torch.__version__)
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=args.context_tokens, token_budget=36864 if long else 8192,
                               max_waiting=1, prefill_slice_layers=0)
        if long:
            ref = {"a": expected(args, 4096), "b": expected(args, 32768)}
        else:
            ref = {}
            checkpoints = {}
            for name, prompt in prompts.items():
                row, single = trial(runtime, {name: prompt}, limit, batch=False, audit=True)
                checkpoints.update(row["checkpoints"])
                ref.update(single)
            data["replacement"], _ = trial(
                runtime, prompts, limit, batch=True, audit=True, references=ref, replace=True,
            )
            if checkpoints != data["replacement"]["checkpoints"]:
                raise RuntimeError("slot refill changed live GDN or QSA state")
        data["control"] = {name: {k: v for k, v in item.items() if k != "cache"} |
                           {"cache_tensors": len(item["cache"]),
                            "cache_digest": sha256(json.dumps(item["cache"], sort_keys=True).encode()).hexdigest()}
                           for name, item in ref.items()}
        rows = []
        for n in range(args.pairs+1):
            for batched in ((False, True) if n % 2 else (True, False)):
                row, _ = trial(runtime, prompts, limit, batch=batched, audit=not n, references=ref)
                if not long and not n and row["checkpoints"] != checkpoints:
                    raise RuntimeError("live GDN or QSA state changed")
                rows.append(dict(trial=n, **row))
        data["rows"] = rows
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
