"""M13.4 single-owner checkpoint selection, duplicate publishers and cache pressure."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Literal

from mini_pd_engine.qwen4_runtime import Qwen4Runtime
from run_m13 import CHUNK, PrefixAudit, cases, compare, drained, idle, request

Policy = Literal["lru", "slru"]
# (control ID, tenant). Distinct tenants deliberately use identical prompt IDs.
TRACES = {
    "interval": (("16384", "a"), ("4096", "a"), ("4097", "a"), ("16384", "a")),
    "pages": (("4096", "a"), ("2048", "b"), ("2048", "a")),
    "scan": (("4096", "a"), ("4096", "a"), ("2048", "b"), ("2048", "c"),
             ("2048", "d"), ("4096", "a")),
}


def replay(model: Any, controls: dict[str, Any], revision: str, trace: str, stride: int,
           policy: Policy, block: int = 0) -> dict[str, Any]:
    capacity = (360 if trace == "scan" else 2048) << 20
    budget = 4104 if trace == "pages" else 32768
    engine = Qwen4Runtime(model, context_tokens=32768, max_active=1, token_budget=budget,
                          litecache_bytes=capacity, litecache_revision=revision, litecache_shared_pages=True,
                          litecache_checkpoint_tokens=stride * CHUNK, litecache_policy=policy)
    expected = {
        "interval": [0, CHUNK if stride == 4 else 4096, 4096, 16384],
        "pages": [0, 0, CHUNK if policy == "slru" else 0],
        "scan": [0, 4096, 0, 0, 0, 4096 if policy == "slru" else 0],
    }
    rows = []
    for (name, tenant), skipped in zip(TRACES[trace], expected[trace], strict=True):
        row = request(engine, name, controls[name], skipped, tenant=tenant, audit=not block)
        stats = idle(engine)
        if stats["prefix_bytes"] > capacity or stats["prefix_recurrent_bytes"] != stats["prefix_entries"] * (60 << 20):
            raise RuntimeError(f"bad storage accounting: {stats}")
        row.update({k: v for k, v in stats.items() if k.startswith("prefix_")})
        rows.append(row)
    if trace == "interval" and rows[0]["entries"] != {1: 8, 2: 5, 4: 3}[stride]:
        raise RuntimeError("unexpected checkpoint count")
    if trace == "pages" and stats["prefix_page_evictions"] != (1 if policy == "slru" else 2):
        raise RuntimeError("missing arena pressure")
    if trace == "scan" and (not stats["prefix_byte_evictions"] or stats["prefix_page_evictions"]):
        raise RuntimeError("expected byte pressure only")
    engine.clear_litecache()
    return dict(trace=trace, policy=policy, checkpoint_tokens=stride * CHUNK, block=block,
                capacity=capacity, token_budget=budget, rows=rows, drained=drained(engine))


def duplicate(model: Any, reference: dict[str, Any], revision: str) -> dict[str, Any]:
    """B restores the first block and publishes block two while A is still queued."""
    engine = Qwen4Runtime(model, context_tokens=32768, max_active=2, token_budget=16384,
                          litecache_bytes=512 << 20, litecache_revision=revision, litecache_shared_pages=True,
                          litecache_checkpoint_tokens=8192, litecache_policy="slru")
    prompt, limit = cases()["4096"]
    audits = {k: PrefixAudit() for k in ("a", "b")}
    outputs: dict[str, list[int]] = {k: [] for k in audits}
    attempts = {k: engine.submit(k, prompt, limit, tenant="local", ignore_eos=True, on_prefill=audit.prefill)
                for k, audit in audits.items()}
    while name := engine.next_request:
        with audits[name].capture(), audits[name].record():
            event = engine.advance()
        if event is not None:
            if (event.request_id != name or event.attempt_id != attempts[name] or event.token_id is None
                    or event.token_index != len(outputs[name])
                    or event.finish_reason != ("length" if event.token_index == limit - 1 else None)):
                raise RuntimeError("incorrect event sequence")
            outputs[name].append(event.token_id)
    hashes = {}
    for name, skipped in (("a", 0), ("b", CHUNK)):
        report = audits[name].report(outputs[name])
        compare(report, reference, skipped)
        hashes[name] = sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    stats = idle(engine)
    if (stats["prefix_duplicates"] != 1 or stats["prefix_published"] != 2 or stats["pinned_pages"] != 256
            or stats["prefix_hits"] != 1 or stats["prefix_skipped_tokens"] != CHUNK
            or stats["prefill_chunks"] != 3 or stats["page_pins"] != 2):
        raise RuntimeError(f"duplicate publication: {stats}")
    engine.clear_litecache()
    return dict(audits=hashes, idle=stats, drained=drained(engine))


def evaluate(model: Any, controls: dict[str, Any], output: Path, info: dict[str, Any]) -> None:
    revision = info["config_sha256"]
    results: dict[str, Any] = dict(info=info, duplicate=duplicate(model, controls["4096"], revision), trials=[])
    plans: list[tuple[str, int, Policy, int]] = [("interval", s, "lru", 0) for s in (1, 2, 4)]
    for trace in ("pages", "scan"):
        plans.extend([(trace, 2, "lru", 0), (trace, 2, "slru", 0)])
    for block in (1, 2, 3):
        pair: list[tuple[str, int, Policy, int]] = [("scan", 2, "lru", block), ("scan", 2, "slru", block)]
        plans.extend(pair[::-1] if block == 2 else pair)
    for plan in plans:
        print("trial", plan, flush=True)
        results["trials"].append(replay(model, controls, revision, *plan))
        output.write_text(json.dumps(results, indent=2) + "\n")
