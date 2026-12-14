"""Exclusive HIP stream intervals for the current Qwen4 Prefill path."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import wraps
import gc
from hashlib import sha256
import json
from resource import RUSAGE_THREAD, getrusage
from statistics import median
from threading import current_thread
from time import perf_counter_ns, thread_time_ns
from typing import Any
from unittest.mock import patch

import torch

from check_qwen4_prefill_bits import cache_tensors
from mini_pd_engine import qwen4, qwen4_qsa as qsa


def snapshot(logits: torch.Tensor, cache: Any) -> dict[str, Any]:
    """Match the stored Prefill audit. Never transfer tensors inside timed intervals."""
    def digest(tensor: torch.Tensor) -> str:
        return sha256(tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    return {
        "first_logits": digest(logits),
        "cache": {k: (str(t.dtype), list(t.shape), digest(t)) for k, t in cache_tensors(cache).items()},
    }


def check_audit(actual: dict[str, Any], expected: dict[str, Any], *, indices: bool = False) -> None:
    for name in ("first_logits", "cache", "prefill_qsa") if indices else ("first_logits", "cache"):
        if not actual.get(name) or actual[name] != expected[name]:
            raise RuntimeError(f"Prefill changed {name}")


@dataclass(slots=True)
class Marker:
    stamp: torch.cuda.Event = field(default_factory=lambda: torch.cuda.Event(enable_timing=True))
    chunk: int = -1
    zone: str = ""
    begin_ns: int = 0
    end_ns: int = 0


def _swap_kib() -> int | None:
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmSwap:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


class Timeline:
    """Exclusive stream intervals. Keep Python marker allocation out of the timed pass."""

    def __init__(self) -> None:
        self.chunk = -1
        self.zone = ""
        self.events: list[Marker] = []
        self.used = 0
        self.calls: Counter[str] = Counter()
        self.phase = "setup"
        self.collections: list[dict[str, Any]] = []

    @contextmanager
    def observe_gc(self) -> Iterator[None]:
        """Measure full CPython collections without changing thresholds or forcing a sweep."""
        begin = cpu = faults = 0
        swap = None

        def record(phase: str, info: dict[str, int]) -> None:
            nonlocal begin, cpu, faults, swap
            if info["generation"] != 2:
                return
            if phase == "start":
                swap = _swap_kib()
                faults = getrusage(RUSAGE_THREAD).ru_majflt
                cpu = thread_time_ns()
                begin = perf_counter_ns()
            elif begin:
                end = perf_counter_ns()
                self.collections.append({
                    "phase": self.phase, "chunk": self.chunk + 1 if self.chunk >= 0 else None,
                    "zone": self.zone, "events_recorded": self.used, "thread": current_thread().name,
                    "wall_ms": (end - begin) / 1e6, "thread_cpu_ms": (thread_time_ns() - cpu) / 1e6,
                    "major_faults": getrusage(RUSAGE_THREAD).ru_majflt - faults,
                    "swap_before_kib": swap, "swap_after_kib": _swap_kib(), "collected": info["collected"],
                })
                begin = 0

        gc.callbacks.append(record)
        try:
            yield
        finally:
            gc.callbacks.remove(record)

    def reserve(self, chunks: int) -> None:
        # Current 40-layer, 2048-token trace needs 1718 marks per full chunk.
        # Create Python wrappers only. Native HIP events still initialize on first record.
        self.events = [Marker() for _ in range(2048 * chunks)]

    def mark(self, zone: str) -> None:
        begin = perf_counter_ns()
        if self.used == len(self.events):
            self.events.append(Marker())
        event = self.events[self.used]
        event.chunk, event.zone, event.begin_ns = self.chunk, zone, begin
        event.stamp.record()
        event.end_ns = perf_counter_ns()
        self.used += 1
        self.zone = zone

    def summary(self, lengths: list[int]) -> dict[str, Any]:
        rows: list[dict[str, float]] = [defaultdict(float) for _ in lengths]
        longest: dict[str, Any] = {}
        for i in range(1, self.used):
            start, end = self.events[i - 1], self.events[i]
            if not start.zone:
                continue
            ms = start.stamp.elapsed_time(end.stamp)
            rows[start.chunk][start.zone] += ms
            if ms > longest.get("stream_ms", -1):
                longest = {
                    "chunk": start.chunk + 1, "zone": start.zone, "next_zone": end.zone,
                    "events_recorded": i, "stream_ms": ms,
                    "host_between_marks_ms": (end.begin_ns - start.end_ns) / 1e6,
                    "host_next_mark_ms": (end.end_ns - end.begin_ns) / 1e6,
                }
        totals: Counter[str] = Counter()
        for row in rows:
            totals.update(row)
        groups: Counter[str] = Counter()
        for zone, ms in totals.items():
            groups[zone.partition(".")[0]] += ms
        return {
            "calls": dict(self.calls), "chunks_ms": rows, "exclusive_ms": dict(totals),
            "groups_ms": dict(groups), "stream_ms": sum(groups.values()),
            "event_count": self.used, "longest_interval": longest,
        }

    @contextmanager
    def trace(self, root: torch.nn.Module) -> Iterator[None]:
        from mini_pd_engine import qwen4_hyper as hyper_ops
        from mini_pd_engine.qwen4_hyper import HyperPrefillNorm
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

        with ExitStack() as stack:
            def wrap(
                obj: Any, attr: str, zone: str, *, within: str = "", after: str = "",
            ) -> None:
                fn: Callable[..., Any] = getattr(obj, attr)

                @wraps(fn)
                def measured(*args: Any, **kwargs: Any) -> Any:
                    parent = self.zone
                    if within and parent != within:
                        return fn(*args, **kwargs)
                    if zone == "model.other":
                        self.chunk += 1
                    self.calls[zone] += 1
                    self.mark(zone)
                    result = fn(*args, **kwargs)
                    self.mark(after or parent)
                    return result

                stack.enter_context(patch.object(obj, attr, measured))

            def hyper(module: torch.nn.Module) -> None:
                ref = module.reference
                wrap(module, "forward", "hc.other")
                norm = ref.hc_norm
                if isinstance(norm, HyperPrefillNorm):
                    wrap(norm, "_fused", "hc.norm_fused")
                    norm = norm.reference
                wrap(norm, "forward", "hc.norm_cast_scale")
                wrap(norm, "_norm", "hc.norm_fp32")
                wrap(ref.input_mix_weight_down, "forward", "hc.down", after="hc.rank_activation")
                wrap(ref.input_mix_weight_up, "forward", "hc.up", after="hc.mix")
                if ref.block_inject_weight is not None:
                    wrap(ref.block_inject_weight, "forward", "hc.inject_projection", after="hc.inject_gate")

            wrap(root, "forward", "model.other")
            wrap(root.model.embed_tokens, "forward", "model.embedding")
            wrap(root.lm_head, "forward", "model.head")
            hyper(root.model.hyper_connection_mixer)
            wrap(torch, "sigmoid", "hc.mix_sigmoid", within="hc.mix")
            wrap(hyper_ops, "_launch_mix", "hc.mix_fused", within="hc.mix")
            for layer in root.model.layers:
                wrap(layer, "forward", "model.layer_other")
                if layer.ple is not None:
                    wrap(layer.ple, "forward", "ple")
                hyper(layer.attn_hyper_connection)
                hyper(layer.mlp_hyper_connection)
                # HF injects residuals outside both HC modules. These two gaps include
                # Python dispatch up to the next HC call or the end of the layer.
                wrap(layer.mlp, "forward", "moe.other", after="residual.mlp")
                wrap(layer.mlp.experts, "forward", "moe.routed")
                wrap(layer.mlp.shared_expert, "forward", "moe.shared")
                if hasattr(layer, "linear_attn"):
                    wrap(layer.linear_attn, "forward", "gdn", after="residual.attention")
                else:
                    attn = layer.self_attn
                    wrap(attn, "forward", "qsa.other", after="residual.attention")
                    wrap(attn, "project", "qsa.qkv", after="qsa.norm_rope")
                    wrap(attn.reference.o_proj, "forward", "qsa.output", after="qsa.other")
            wrap(DynamicCache, "update", "qsa.kv_append", within="qsa.norm_rope", after="qsa.other")
            wrap(qsa, "prefill_indices", "qsa.index_prepare")
            wrap(qsa, "_prefill_index_scores", "qsa.scores")
            wrap(hf, "select_compression_indices", "qsa.mask")
            wrap(hf, "select_topk_indices", "qsa.topk", after="qsa.expand")
            wrap(torch, "searchsorted", "qsa.search", within="qsa.expand")
            wrap(qsa, "indexed_prefill_attention", "qsa.kv_other", after="qsa.gate")
            wrap(qsa._prefill_indexed_split, "run", "qsa.split")
            wrap(qsa._merge_splits, "run", "qsa.merge")
            yield


def check_counts(counts: dict[str, int], lengths: list[int]) -> None:
    chunks = len(lengths)
    tiles = 10 * sum((n + 511) // 512 for n in lengths)
    required = {
        "model.other": chunks, "model.layer_other": 40 * chunks, "moe.other": 40 * chunks,
        "gdn": 30 * chunks, "hc.other": 81 * chunks,
        "hc.inject_projection": 80 * chunks,
        "qsa.split": tiles, "qsa.merge": tiles,
    }
    if counts.get("hc.mix_sigmoid", 0) + counts.get("hc.mix_fused", 0) != 81 * chunks:
        raise RuntimeError("incomplete HC mixing profile")
    if counts.get("hc.norm_fp32", 0) + counts.get("hc.norm_fused", 0) != 81 * chunks:
        raise RuntimeError("incomplete HC normalization profile")
    for stage in ("other", "qkv", "kv_append", "index_prepare", "scores", "mask", "topk", "search", "output"):
        required["qsa." + stage] = 10 * chunks
    for label, n in required.items():
        if counts.get(label) != n:
            raise RuntimeError(f"{label}: expected {n} calls, observed {counts.get(label, 0)}")


@torch.inference_mode()
def profile_prefill(
    model: qwen4.ReferenceModel, prompt: list[int], baseline: dict[str, Any], rounds: int,
    capture: Callable[..., Any], *, lazy_events: bool = False,
) -> dict[str, Any]:
    """Warm with an ordered-index audit, then alternate clean and instrumented passes."""
    from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet

    lengths = [len(prompt[i:i + 2048]) for i in range(0, len(prompt), 2048)]
    prompt_hash = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if not lengths or lengths[-1] < 2 or len(prompt) > 32768 or rounds < 1:
        raise ValueError("expected one or more multi-token chunks within 32K and positive rounds")
    if baseline["prompt_sha256_json"] != prompt_hash or baseline["prefill_chunk_tokens"] != 2048:
        raise ValueError("the archived prompt and chunk size must match")
    expected = baseline["prefill_audits"][0].copy()
    # JSON stores the existing audit tuples as arrays. Restore only the container type.
    expected["cache"] = {k: tuple(v) for k, v in expected["cache"].items()}
    for layer in model.model.model.layers:
        if not layer.mlp.experts.grouped_prefill:
            raise ValueError("expected grouped expert projections")
        if hasattr(layer, "linear_attn"):
            gdn = layer.linear_attn
            if not isinstance(gdn, SingleTokenGatedDeltaNet) or not gdn.prefill_scan_graph or not gdn.prefill_scan_graph.optimize:
                raise ValueError("expected optimized GDN scan graphs")
        else:
            attn = layer.self_attn
            if not attn.optimize_prefill or attn.prefill_split_channels != 64:
                raise ValueError("expected optimized QSA with a 64-channel split")
    ids = torch.tensor([prompt], device="cuda")
    with capture() as audit:
        qwen4.prefill_prompt(model, ids, 2048)
    check_audit(audit, expected, indices=True)
    print(f"Warmup matched {len(audit['cache'])} tensors and {audit['prefill_qsa']['calls']} QSA calls", flush=True)

    trials = []
    for pair in range(rounds):
        for traced in ((False, True) if pair % 2 == 0 else (True, False)):
            timeline = Timeline()
            with ExitStack() as stack:
                stack.enter_context(timeline.observe_gc())
                setup = perf_counter_ns()
                if traced:
                    stack.enter_context(timeline.trace(model.model))
                    if not lazy_events:
                        timeline.phase = "reserve"
                        timeline.reserve(len(lengths))
                torch.cuda.synchronize()
                timeline.phase = "prefill"
                start = perf_counter_ns()
                logits, cache = qwen4.prefill_prompt(model, ids, 2048)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
                timeline.phase = "teardown"
            check_audit(snapshot(logits, cache), expected)
            del logits, cache
            trial: dict[str, Any] = {"pair": pair + 1, "traced": traced, "wall_ms": elapsed}
            trial.update(setup_ms=(start - setup) / 1e6, full_gc=timeline.collections)
            if traced:
                trial.update(timeline.summary(lengths))
                check_counts(trial["calls"], lengths)
            trials.append(trial)
            print(f"Pair {pair + 1} traced={traced} {elapsed / 1000:.3f}s, cache and logits matched", flush=True)
    return {
        "lazy_events": lazy_events, "prompt_sha256_json": prompt_hash, "chunk_lengths": lengths, "audit": audit,
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
        "median_clean_ms": median(t["wall_ms"] for t in trials if not t["traced"]),
        "median_traced_ms": median(t["wall_ms"] for t in trials if t["traced"]), "trials": trials,
    }
