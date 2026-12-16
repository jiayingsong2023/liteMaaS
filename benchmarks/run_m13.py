"""M13 prefix snapshots with private or shared KV and independent bit audits."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal
from unittest.mock import patch

import torch
import transformers

from m9_baseline import Audit, CHUNK, SETTINGS, _raw, load_model, make_prompt
from mini_pd_engine import qwen4, qwen4_qsa
from mini_pd_engine.qwen4_runtime import Qwen4Runtime
from run_m9 import drained


def cases() -> dict[str, tuple[list[int], int]]:
    a = make_prompt(3583)
    return {
        "a": (a, 512),
        "b": (a[:CHUNK] + make_prompt(1535, 117), 512),
        **{str(n): (make_prompt(n), 8) for n in (2047, 2048, 2049, 4095, 4096, 4097, 16384, 32760)},
    }


class PrefixAudit(Audit):
    def __init__(self) -> None:
        super().__init__()
        self.indices: list[str] = []

    def record(self) -> Any:
        attention = qwen4_qsa.indexed_prefill_attention

        def indexed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                    *args: Any, **kwargs: Any) -> torch.Tensor:
            self.indices.append(sha256(_raw(indices)).hexdigest())
            return attention(q, k, v, indices, *args, **kwargs)

        return patch.object(qwen4_qsa, "indexed_prefill_attention", indexed)

    def report(self, output_ids: list[int]) -> dict[str, Any]:
        result = super().report(output_ids)
        result["prefill_qsa"] = self.indices
        return result


def control(model: Any, prompt: list[int], limit: int) -> dict[str, Any]:
    audit = PrefixAudit()
    prefill = qwen4.prefill_prompt

    def record(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, Any]:
        logits, cache = prefill(*args, **kwargs)
        audit.prefill(logits, cache)
        return logits, cache

    with audit.capture(), audit.record(), patch.object(qwen4, "prefill_prompt", record):
        result = qwen4.generate(model, prompt, limit, ignore_eos=True, context_tokens=32768,
                                prefill_chunk_tokens=CHUNK)
    return audit.report(result["output_ids"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--fork", action="store_true")
    parser.add_argument("--policies", action="store_true",
                        help="compare M13.4 policies, or use 4096-token SLRU with --fork")
    parser.add_argument("--shared-pages", action="store_true")
    parser.add_argument("--page-size", type=int, choices=(16, 4096), default=16)
    args = parser.parse_args()
    if args.policies and (not args.controls or args.shared_pages):
        parser.error("--policies needs --controls and uses its own shared-page configuration")
    if (args.fork or args.shared_pages) and not args.controls:
        parser.error("replay requires --controls")
    if args.page_size != 16 and not (args.fork and args.shared_pages):
        parser.error("large pages require --fork --shared-pages")
    args.context_tokens = 32768
    info = dict(torch=torch.__version__, hip=torch.version.hip, device=torch.cuda.get_device_name(0),
                transformers=transformers.__version__, settings=SETTINGS, model=args.model.name,
                config_sha256=sha256(args.config.read_bytes()).hexdigest(), chunk=CHUNK,
                prompts={k: [len(p), n, sha256(json.dumps(p).encode()).hexdigest()]
                         for k, (p, n) in cases().items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with load_model(args) as model:
        if not args.controls:
            results: dict[str, Any] = {}
            for key, (prompt, limit) in cases().items():
                result = control(model, prompt, limit)
                print(key, len(result["cache"]), len(result["prefill_qsa"]), result["decode_logits"]["rows"])
                results[key] = result
                args.output.write_text(json.dumps(dict(info=info, controls=results), indent=2) + "\n")
        else:
            reference = json.loads(args.controls.read_text())
            if reference["info"] != json.loads(json.dumps(info)):
                raise ValueError("control metadata differs")
            if args.policies and args.fork:
                fork(model, reference["controls"], args.output, info, shared=True,
                     checkpoint_tokens=4096, policy="slru")
            elif args.policies:
                from m13_policy import evaluate

                evaluate(model, reference["controls"], args.output, info)
            elif args.fork:
                fork(model, reference["controls"], args.output, info, args.shared_pages, args.page_size)
            else:
                run(model, reference["controls"], args.output, info, args.shared_pages)


def idle(runtime: Qwen4Runtime) -> dict[str, int]:
    """Idle requests can leave only pinned pages in the arena."""
    stats = runtime.stats()
    if not stats["pinned_pages"]:
        return drained(runtime)
    if (runtime.next_request is not None or stats["assigned_pages"] != stats["pinned_pages"]
            or stats["page_pins"] != stats["prefix_entries"]
            or stats["prefix_bytes"] != stats["prefix_packed_bytes"] + stats["pinned_bytes"]
            or any(stats[k] for k in ("active", "waiting", "reserved_tokens", "active_handles",
                                      "occupied_slots", "reserved_pages", "active_physical_pages"))):
        raise RuntimeError(f"invalid idle state: {stats}")
    return stats


def compare(actual: dict[str, Any], reference: dict[str, Any], skipped: int) -> None:
    expected = dict(reference)
    expected["prefill_qsa"] = reference["prefill_qsa"][skipped // CHUNK * 10:]
    if len(actual["cache"]) != 132 or actual["decode_logits"]["rows"] != len(actual["output_ids"]) - 1:
        raise RuntimeError("incomplete Qwen4 audit")
    for name, value in expected.items():
        if actual[name] != value:
            if isinstance(value, list):
                first = next((i for i, (a, b) in enumerate(zip(actual[name], value)) if a != b),
                             min(len(actual[name]), len(value)))
                raise RuntimeError(f"{name} diverged at {first}")
            if isinstance(value, dict):
                raise RuntimeError(f"{name} changed {[k for k, v in value.items() if actual[name].get(k) != v]}")
            raise RuntimeError(f"{name} drift")


def request(runtime: Qwen4Runtime, key: str, reference: dict[str, Any], skipped: int,
            *, tenant: str = "local", audit: bool = True) -> dict[str, Any]:
    prompt, limit = cases()[key]
    checker = PrefixAudit()
    ids: list[int] = []
    stamps: list[int] = []
    before = runtime.stats()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    attempt = runtime.submit("stream", prompt, limit, tenant=tenant, ignore_eos=True,
                             on_prefill=checker.prefill if audit else None)
    with checker.capture() if audit else nullcontext(), checker.record() if audit else nullcontext():
        while runtime.next_request:
            event = runtime.advance()
            if event is None:
                continue
            stamps.append(perf_counter_ns() - start)
            if (event.attempt_id != attempt or event.token_id is None or event.token_index != len(ids)
                    or event.finish_reason != ("length" if len(ids) + 1 == limit else None)):
                raise RuntimeError("unexpected output sequence")
            ids.append(event.token_id)
    stats = idle(runtime)

    def delta(name: str) -> int:
        return stats.get(name, 0) - before.get(name, 0)

    if (delta("prefix_skipped_tokens") != skipped or delta("prefill_chunks") !=
            (len(prompt) - skipped + CHUNK - 1) // CHUNK or delta("decode_steps") != limit - 1):
        raise RuntimeError(f"incorrect work for {key}, expected skip={skipped}, before={before} after={stats}")
    if audit:
        compare(checker.report(ids), reference, skipped)
    if ids != reference["output_ids"]:
        raise RuntimeError("timed outputs differ")
    row = dict(case=key, tenant=tenant, audited=audit, skipped=skipped, chunks=delta("prefill_chunks"),
               outputs=len(ids), restore_ms=delta("prefix_restore_ns") / 1e6,
               publish_ms=delta("prefix_publish_ns") / 1e6, entries=stats.get("prefix_entries", 0),
               retained=stats.get("prefix_bytes", 0), evictions=delta("prefix_evictions"),
               peak_allocated=torch.cuda.max_memory_allocated(), free_pages=stats["free_pages"],
               total_pages=stats["total_pages"], pinned_pages=stats["pinned_pages"],
               packed=stats.get("prefix_packed_bytes", 0), ttft_ms=stamps[0]/1e6, elapsed_ms=stamps[-1]/1e6)
    if audit:
        row.update(executed_indices=len(checker.indices),
                   audit_sha256=sha256(json.dumps(checker.report(ids), sort_keys=True).encode()).hexdigest())
    print(key, tenant, skipped, row["chunks"], row["entries"], row["ttft_ms"], flush=True)
    return row


def run(model: Any, controls: dict[str, Any], output: Path, info: dict[str, Any], shared: bool = False) -> None:
    engine = Qwen4Runtime(model, context_tokens=32768, max_active=1,
                          litecache_shared_pages=shared,
                          litecache_bytes=2 << 30, litecache_revision=info["config_sha256"])
    rows: list[dict[str, Any]] = []

    def save() -> None:
        output.write_text(json.dumps(dict(info=info, shared=shared, rows=rows, stats=idle(engine)), indent=2) + "\n")

    for name, skip in (("a", 0), ("b", 2048), ("a", 2048), ("2047", 0), ("2048", 2048),
                       ("2049", 2048), ("4095", 2048), ("4096", 2048), ("4096", 4096),
                       ("4097", 4096), ("16384", 4096), ("32760", 16384)):
        rows.append(request(engine, name, controls[name], skip))
        save()
    rows.append(request(engine, "4096", controls["4096"], 0, tenant="second"))
    engine.clear_litecache()
    baseline = Qwen4Runtime(model, context_tokens=32768, max_active=1)
    request(baseline, "4096", controls["4096"], 0)
    for block, order in enumerate((("off", "cold", "hit"), ("hit", "cold", "off"), ("cold", "off", "hit")), 1):
        for mode in order:
            if mode == "cold":
                engine.clear_litecache()
            target = baseline if mode == "off" else engine
            row = request(target, "4096", controls["4096"], 4096 if mode == "hit" else 0, audit=False)
            rows.append(dict(row, mode=mode, block=block))
            save()
    engine.clear_litecache()
    if engine.stats()["prefix_bytes"] or engine.stats()["prefix_entries"]:
        raise RuntimeError("snapshot leak")
    save()


def fork(model: Any, controls: dict[str, Any], output: Path, info: dict[str, Any],
         shared: bool = False, page_size: int = 16, *, checkpoint_tokens: int = CHUNK,
         policy: Literal["lru", "slru"] = "lru") -> None:
    """Two hot forks under M12 slicing, with a live cross-tenant miss first."""
    from mini_pd_engine.qwen4_batch import BatchedDecode
    from mini_pd_engine.qwen4_runtime import RequestState

    engine = Qwen4Runtime(model, context_tokens=32768, max_active=2, token_budget=8192,
                          litecache_shared_pages=shared, page_size=page_size,
                          litecache_checkpoint_tokens=checkpoint_tokens, litecache_policy=policy,
                          prefill_slice_layers=4, slice_round=True, chunk_round=True,
                          litecache_bytes=512 << 20, litecache_revision=info["config_sha256"])
    warm = [request(engine, "2048", controls["2048"], 0, tenant=t) for t in ("local", "other")]
    warm_stats = engine.stats()
    if warm_stats["prefix_entries"] != 2:
        raise RuntimeError("tenant isolation missing")
    # Each warmup also decodes seven times after publishing its own tail.
    expected_cow = 2 if page_size > CHUNK else 0
    if warm_stats["cow_pages"] != expected_cow or warm_stats["cow_tokens"] != expected_cow * CHUNK:
        raise RuntimeError(f"incorrect warmup COW: {warm_stats}")
    inputs = cases()
    checks = {k: PrefixAudit() for k in ("a", "b")}
    ids: dict[str, list[int]] = {k: [] for k in checks}
    attempts = {k: engine.submit(k, *inputs[k], tenant="local", ignore_eos=True,
                                 on_prefill=checks[k].prefill) for k in checks}
    original = BatchedDecode.step

    def record(pair: BatchedDecode, states: list[RequestState], tokens: torch.Tensor) -> torch.Tensor:
        logits = original(pair, states, tokens)
        for row, state in enumerate(states):
            audit = checks[state.request_id]
            for sparse in pair.segments[row].sparse.values():
                audit.selection(sparse.indices)
            audit.logits(logits[row:row+1])
        return logits

    snapshots = {}
    with patch.object(BatchedDecode, "step", record):
        while name := engine.next_request:
            if engine.pair_ready():
                if not snapshots:
                    a, b = engine._requests["a"], engine._requests["b"]
                    if a.restored_tokens != CHUNK or b.restored_tokens != CHUNK or not a.lease or not b.lease:
                        raise RuntimeError("expected two restored forks")
                    expected = CHUNK // page_size if shared else 0
                    common = set(a.lease.pages).intersection(b.lease.pages)
                    if (len(common) != expected or a.lease.pages[:expected] != b.lease.pages[:expected]
                            or set(a.lease.pages[:expected]) != common):
                        raise RuntimeError("wrong physical aliasing")
                    snapshots["after_warmup"] = warm_stats
                    snapshots["before_clear"] = engine.stats()
                    if policy == "slru" and (snapshots["before_clear"]["prefix_promotions"] != 1
                                             or snapshots["before_clear"]["prefix_hot_hits"] != 1):
                        raise RuntimeError("fork did not exercise hot restoration")
                    engine.clear_litecache()
                    after = snapshots["after_clear"] = engine.stats()
                    pool = a.lease.pool
                    if (any(pool.refs[p] != 2 for p in common) or pool.pins
                            or after["saved_active_pages"] != expected
                            or after["cow_pages"] - warm_stats["cow_pages"] != expected_cow
                            or after["cow_tokens"] - warm_stats["cow_tokens"] != expected_cow * CHUNK):
                        raise RuntimeError(f"incorrect page ownership after clear: {after}")
                events = engine.advance_batch()
            else:
                with checks[name].capture(), checks[name].record():
                    events = engine.advance_batch()
            for event in events:
                key = event.request_id
                if (event.attempt_id != attempts[key] or event.token_index != len(ids[key])
                        or event.finish_reason != ("length" if len(ids[key]) == inputs[key][1]-1 else None)
                        or event.token_id is None):
                    raise RuntimeError("fork event mismatch")
                ids[key].append(event.token_id)
    stats = drained(engine)
    if (not snapshots or stats["prefix_bytes"] or stats["prefix_hits"] != 2 or not stats["paired_steps"]
            or stats["prefill_chunks"] != 4 or not stats["prefill_yields"]):
        raise RuntimeError("incomplete fork coverage")
    reports = {k: check.report(ids[k]) for k, check in checks.items()}
    for key, report in reports.items():
        compare(report, controls[key], CHUNK)
    output.write_text(json.dumps(dict(info=info, shared=shared, warm=warm, forks=reports,
                                      policy=policy, checkpoint_tokens=checkpoint_tokens,
                                      snapshots=snapshots, stats=stats), indent=2) + "\n")
    print("forks verified", stats, flush=True)



if __name__ == "__main__":
    main()
