"""Paired GDN stream intervals on a fresh prompt, separate from TTFT trials."""

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4_gdn_prefill as gdn
from mini_pd_engine.qwen4 import ReferenceModel, prefill_prompt
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet


def _probe_scan(graph: gdn.PairedPrefillScanGraph) -> dict[str, Any]:
    """Replay the last full layer's static inputs, isolating the two legacy copies."""
    assert graph._graph is not None and graph._output is not None
    sources = tuple(x.clone() for x in graph._inputs)
    core, state = graph._output
    target = torch.empty_like(core)

    def copy_in() -> None:
        for buffer, source in zip(graph._inputs, sources, strict=True):
            buffer.copy_(source)

    def copy_out() -> torch.Tensor:
        target.copy_(core)
        return state.clone()

    def samples(fn: Callable[[], Any]) -> list[float]:
        fn()
        torch.cuda.synchronize()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
        events[0].record()
        for event in events[1:]:
            fn()
            event.record()
        torch.cuda.synchronize()
        return [a.elapsed_time(b) for a, b in zip(events, events[1:])]

    return {
        "input_bytes": sum(t.nbytes for t in sources), "output_bytes": core.nbytes + state.nbytes,
        "input_copy_ms": samples(copy_in), "replay_ms": samples(graph._graph.replay),
        "output_copy_ms": samples(copy_out),
    }


def _stages(model: ReferenceModel, layers: list[SingleTokenGatedDeltaNet], ids: torch.Tensor) -> dict[str, Any]:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    scan = layers[0].prefill_scan_graph
    if scan is None or scan._graph is None or any(layer.prefill_scan_graph is not scan for layer in layers):
        raise RuntimeError("expected one warmed HIP scan graph")
    events: list[tuple[int, str, torch.cuda.Event, torch.cuda.Event]] = []
    chunk = -1
    in_gdn_conv = False
    with ExitStack() as stack:
        def wrap(obj: Any, attr: str, label: str) -> None:
            original: Callable[..., Any] = getattr(obj, attr)

            @wraps(original)
            def measured(*args: Any, **kwargs: Any) -> Any:
                nonlocal chunk, in_gdn_conv
                # PLE calls the same low-level function outside the GDN cache wrapper.
                if label == "conv_activation" and not in_gdn_conv:
                    return original(*args, **kwargs)
                if label == "conv_with_cache":
                    in_gdn_conv = True
                if label == "chunk":
                    chunk += 1
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                result = original(*args, **kwargs)
                end.record()
                if label == "conv_with_cache":
                    in_gdn_conv = False
                events.append((chunk, label, start, end))
                return result

            stack.enter_context(patch.object(obj, attr, measured))

        wrap(model.model, "forward", "chunk")
        wrap(hf, "causal_conv1d_forward", "conv_with_cache")
        wrap(hf, "causal_conv1d_fn", "conv_activation")
        wrap(gdn, "conv_channels_first", "transpose")
        wrap(gdn, "packed_reference_prefill", "core")
        wrap(gdn, "pack_reference_inputs", "pack")
        wrap(gdn, "_scale_packed", "scale")
        wrap(torch.linalg, "solve_triangular", "triangular")
        wrap(scan._graph, "replay", "scan_replay")
        wrap(scan, "run", "staged_scan")
        wrap(scan, "run_direct", "direct_prepare_scan_output")
        wrap(gdn, "scan_prefill_chunks", "eager_scan")
        wrap(gdn, "gated_prefill_norm", "gate")
        for layer in layers:
            wrap(layer, "forward", "gdn")
            wrap(layer.reference.norm, "forward", "gate")
            wrap(layer.reference.out_proj, "forward", "output_projection")
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                wrap(getattr(layer.reference, name), "forward", "input_projection")
        logits, _ = prefill_prompt(model, ids, 2048)
        torch.cuda.synchronize()

    chunks: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: Counter[str] = Counter()
    for i, label, start, end in events:
        chunks[i][label] += start.elapsed_time(end)
        counts[label] += 1
    if counts["conv_activation"] != counts["conv_with_cache"] or counts["conv_with_cache"] != counts["gdn"]:
        raise RuntimeError("incomplete GDN convolution profile")
    if counts["gdn"] != len(layers) * len(chunks) or counts["scan_replay"] + counts["eager_scan"] != counts["gdn"]:
        raise RuntimeError("incomplete scan profile")
    return {
        "prefill_sha256": sha256(logits.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
        "first": logits.argmax().item(), "counts": counts, "chunks_ms": chunks,
        "totals_s": {k: sum(row.get(k, 0.0) for row in chunks.values()) / 1000 for k in counts},
    }


@torch.inference_mode()
def profile_gdn_prefill(model: ReferenceModel, prompt: list[int]) -> dict[str, Any]:
    """Measure nested intervals. Only sibling or disjoint stages may be added."""
    layers = [m for m in model.model.modules() if isinstance(m, SingleTokenGatedDeltaNet)]
    scan = layers[0].prefill_scan_graph if layers else None
    if scan is None or not scan.optimize or not all(m.prefill_scan_graph is scan for m in layers):
        raise RuntimeError("GDN profiling requires gfx1151 with pinned rocBLAS and paired-updates-graph")
    ids = torch.tensor([prompt], device="cuda")
    profiles = {}
    control = gdn.PairedPrefillScanGraph()
    try:
        for name, current in (("control", control), ("candidate", scan)):
            for layer in layers:
                layer.prefill_scan_graph = current
            # Warm every context-dependent QSA shape before timing this arm.
            prefill_prompt(model, ids, 2048)
            torch.cuda.synchronize()
            profiles[name] = _stages(model, layers, ids)
    finally:
        for layer in layers:
            layer.prefill_scan_graph = scan
    if profiles["control"]["prefill_sha256"] != profiles["candidate"]["prefill_sha256"]:
        raise RuntimeError("GDN profile changed first-token logits")
    return {
        "control_probe": _probe_scan(control), "candidate_probe": _probe_scan(scan),
        "prompt_tokens": len(prompt), "warmup_tokens": len(prompt), "chunk_tokens": 2048,
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), **profiles,
    }
