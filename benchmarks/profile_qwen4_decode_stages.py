"""Measure segmented Decode on the stream without a HIP activity trace."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from hashlib import sha256
from statistics import median
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4_gdn, qwen4_int8, qwen4_q4k, qwen4_qsa
from mini_pd_engine.qwen4 import DiskExperts, HostPLEEmbedding, SingleTokenRouter
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet
from mini_pd_engine.qwen4_sparse_graph import SparseQSAGraph
from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph, SegmentedDecode


@contextmanager
def profile_qsa_decode(
    first_position: int, *, eager_from: int | None = None, index_details: bool = False,
    selections: dict[str, str | int] | None = None,
) -> Iterator[dict[str, dict[str, int | float]]]:
    from transformers.cache_utils import DynamicCompressedLayer, LinearAttentionLayer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

    inside_decode = False
    active = False
    eager = False
    in_gdn = False
    in_index = False
    expert_projection: str | None = None
    index_outputs: list[torch.Tensor] = []
    sparse_outputs: dict[tuple[int, int], torch.Tensor] = {}
    decode_position = first_position
    events: list[tuple[str, int, torch.cuda.Event, torch.cuda.Event]] = []
    result: dict[str, dict[str, int | float]] = {}

    def timed(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        @wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            if not active:
                return fn(*args, **kwargs)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            value = fn(*args, **kwargs)
            end.record()
            events.append((label, decode_position, start, end))
            return value
        return run

    step = timed(SegmentedDecode.step, "decode_step")
    eager_step = timed(SegmentedDecode.step, "decode_step_eager")

    def profile_step(self: SegmentedDecode, ids: torch.Tensor, cache: Any, position: int, **kwargs: Any) -> torch.Tensor:
        nonlocal active, eager, decode_position, inside_decode
        inside_decode = True
        decode_position = position
        active = position >= first_position
        eager = active and eager_from is not None and position >= eager_from
        replay = self.replay
        try:
            if eager:
                self.replay = False
                return eager_step(self, ids, cache, position, **kwargs)
            return step(self, ids, cache, position, **kwargs)
        finally:
            self.replay = replay
            inside_decode = False
            active = False
            eager = False

    gdn_forward = SingleTokenGatedDeltaNet.forward
    gdn = timed(gdn_forward, "gdn_attention_eager")

    def profile_gdn(self: SingleTokenGatedDeltaNet, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal in_gdn
        in_gdn = eager
        try:
            return (gdn if eager else gdn_forward)(self, *args, **kwargs)
        finally:
            in_gdn = False

    projection = qwen4_int8.integer_q8_projection_from_codes
    q8_input = timed(projection, "gdn_q8_input")
    q8_output = timed(projection, "gdn_q8_output")

    def profile_projection(
        codes: torch.Tensor, scales: torch.Tensor, weights: torch.Tensor,
        factors: torch.Tensor, output: torch.Tensor, *, group_weight_cache: str = "", wave: bool = False,
    ) -> None:
        if in_gdn:
            fn = q8_input if weights.shape[1] == 2048 else q8_output
        else:
            fn = projection
        fn(codes, scales, weights, factors, output, group_weight_cache=group_weight_cache, wave=wave)

    expert_forward = qwen4_int8.integer_projection
    expert_forwards = {name: timed(expert_forward, f"moe_{name}") for name in ("gate_up", "down")}

    def profile_expert(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal expert_projection
        if not eager:
            return expert_forward(*args, **kwargs)
        expert_projection = "down" if kwargs.get("fused_swiglu") else "gate_up"
        try:
            return expert_forwards[expert_projection](*args, **kwargs)
        finally:
            expert_projection = None

    def profile_expert_kernel(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        stages = {name: timed(fn, f"moe_{name}_{label}") for name in ("gate_up", "down")}
        full_rows = {name: timed(fn, f"moe_{name}_{label}_full_rows") for name in stages}

        @wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            if expert_projection is None:
                return fn(*args, **kwargs)
            selected = full_rows if kwargs.get("FULL_ROWS") else stages
            return selected[expert_projection](*args, **kwargs)

        return run

    select_indices = timed(qwen4_qsa.select_unpadded_indices, "qsa_index")

    def profile_indices(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal in_index
        in_index = active and index_details
        try:
            indices = select_indices(*args, **kwargs)
            if inside_decode and selections is not None:
                index_outputs.append(indices)
            return indices
        finally:
            in_index = False

    sparse_select = timed(SparseQSAGraph.select, "sparse_rank_and_history")

    def profile_sparse(*args: Any, **kwargs: Any) -> torch.Tensor:
        indices = sparse_select(*args, **kwargs)
        if selections is not None:
            sparse_outputs[args[1], args[0].indexer.layer_idx] = indices
        return indices

    def timed_when(fn: Callable[..., Any], label: str, enabled: Callable[[], bool]) -> Callable[..., Any]:
        measure = timed(fn, label)

        @wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            return (measure if enabled() else fn)(*args, **kwargs)

        return run

    as_float = torch.Tensor.float
    profile_cast = timed(as_float, "qsa_index_history_cast")

    def profile_float(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        # The historic key matrix is transposed before the FP32 conversion.
        if in_index and tensor.ndim == 3 and tensor.stride(-2) == 1 and tensor.dtype != torch.float32:
            return profile_cast(tensor, *args, **kwargs)
        return as_float(tensor, *args, **kwargs)

    with ExitStack() as scope:
        scope.enter_context(patch.object(SegmentedDecode, "step", profile_step))
        scope.enter_context(patch.object(SparseQSAGraph, "select", profile_sparse))
        scope.enter_context(patch.object(qwen4_qsa, "select_unpadded_indices", profile_indices))
        if index_details:
            for obj, name, label in (
                (qwen4_qsa, "maintain_index_history", "qsa_index_history_update"),
                (qwen4_qsa.QSAIndexWorkspace, "fp32_prefix", "qsa_index_fp32_prefix"),
                (torch, "matmul", "qsa_index_matmul"),
                (torch.Tensor, "topk", "qsa_index_topk"),
                (qwen4_qsa, "_rank_index_groups", "qsa_index_rank"),
                (qwen4_qsa, "_expand_index_groups", "qsa_index_expand"),
            ):
                scope.enter_context(patch.object(obj, name, timed_when(getattr(obj, name), label, lambda: in_index)))
            scope.enter_context(patch.object(torch.Tensor, "float", profile_float))
        if eager_from is not None:
            scope.enter_context(patch.object(SingleTokenGatedDeltaNet, "forward", profile_gdn))
            scope.enter_context(patch.object(qwen4_int8, "integer_q8_projection_from_codes", profile_projection))
            scope.enter_context(patch.object(qwen4_int8, "integer_projection", profile_expert))
            for kernel, label in ((qwen4_int8._quantize32, "quantize"), (qwen4_int8._integer_matvec, "matvec")):
                scope.enter_context(patch.object(kernel, "run", profile_expert_kernel(kernel.run, label)))
            for obj, name, label in (
                (qwen4_gdn, "decode_convolution", "gdn_conv"),
                (qwen4_gdn, "decode_gates", "gdn_gates"),
                (qwen4_gdn, "recurrent_step", "gdn_recurrence"),
                (LinearAttentionLayer, "update_recurrent_state", "gdn_state_copy"),
                (Qwen4MoeTextRMSNormGated, "forward", "gdn_output_norm"),
                (qwen4_gdn, "decode_output_norm", "gdn_output_norm_fused"),
            ):
                scope.enter_context(patch.object(obj, name, timed_when(getattr(obj, name), label, lambda: in_gdn)))
            for obj, name, label in (
                (SingleTokenRouter, "forward", "moe_router"),
                (DiskExperts, "forward", "moe_routed_eager"),
                (qwen4_q4k, "resident_routing", "moe_resident_route"),
                (qwen4_q4k._combine, "run", "moe_combine"),
            ):
                scope.enter_context(patch.object(obj, name, timed_when(getattr(obj, name), label, lambda: eager)))
        for obj, name, label in (
            (SparseQSAGraph, "replay", "sparse_layer"),
            (DynamicCompressedLayer, "update", "kv_concat"),
            (qwen4_qsa.ReservedQSAKV, "append", "kv_append"),
            (qwen4_qsa.SingleTokenQSA, "forward", "qsa"),
            (qwen4_qsa, "indexed_attention", "qsa_attention"),
            (RecurrentSegmentGraph, "replay", "gdn_segments"),
            (HostPLEEmbedding, "forward", "ple"),
            (DiskExperts, "forward", "routed_experts_visible"),
        ):
            scope.enter_context(patch.object(obj, name, timed(getattr(obj, name), label)))
        yield result
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = defaultdict(list)
    per_step: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for label, position, start, end in events:
        elapsed = start.elapsed_time(end)
        samples[label].append(elapsed)
        per_step[label][position] += elapsed
    result.update({
        label: {
            "calls": len(values), "stream_ms": sum(values),
            "median_step_ms": median(per_step[label].values()), "max_step_ms": max(per_step[label].values()),
        }
        for label, values in samples.items()
    })
    if selections is not None:
        # Block replay visits layers first. A retry overwrites rejected rows.
        index_outputs.extend(sparse_outputs[key] for key in sorted(sparse_outputs))
        raw = torch.cat(index_outputs).cpu().numpy().tobytes() if index_outputs else b""
        selections.update(calls=len(index_outputs), sha256=sha256(raw).hexdigest())
