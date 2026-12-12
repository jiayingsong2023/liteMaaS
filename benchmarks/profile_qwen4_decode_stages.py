"""Measure segmented Decode on the stream without a HIP activity trace."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from hashlib import sha256
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4_int8, qwen4_qsa
from mini_pd_engine.qwen4 import DiskExperts, HostPLEEmbedding
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet
from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph, SegmentedDecode


@contextmanager
def profile_qsa_decode(
    first_position: int, *, eager_from: int | None = None, index_details: bool = False,
    selections: dict[str, str | int] | None = None,
) -> Iterator[dict[str, dict[str, int | float]]]:
    from transformers.cache_utils import DynamicCompressedLayer

    active = False
    eager = False
    in_gdn = False
    in_index = False
    index_outputs: list[torch.Tensor] = []
    events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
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
            events.append((label, start, end))
            return value
        return run

    step = timed(SegmentedDecode.step, "decode_step")
    eager_step = timed(SegmentedDecode.step, "decode_step_eager")

    def profile_step(self: SegmentedDecode, ids: torch.Tensor, cache: Any, position: int, **kwargs: Any) -> torch.Tensor:
        nonlocal active, eager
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
            active = False
            eager = False

    gdn = timed(SingleTokenGatedDeltaNet.forward, "gdn_attention_eager")

    def profile_gdn(self: SingleTokenGatedDeltaNet, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal in_gdn
        in_gdn = eager
        try:
            return gdn(self, *args, **kwargs)
        finally:
            in_gdn = False

    projection = qwen4_int8.integer_q8_projection_from_codes
    q8_input = timed(projection, "gdn_q8_input")
    q8_output = timed(projection, "gdn_q8_output")

    def profile_projection(
        codes: torch.Tensor, scales: torch.Tensor, weights: torch.Tensor,
        factors: torch.Tensor, output: torch.Tensor, *, group_weight_cache: str = "",
    ) -> None:
        if in_gdn:
            fn = q8_input if weights.shape[1] == 2048 else q8_output
        else:
            fn = projection
        fn(codes, scales, weights, factors, output, group_weight_cache=group_weight_cache)

    select_indices = timed(qwen4_qsa.select_unpadded_indices, "qsa_index")

    def profile_indices(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal in_index
        in_index = active and index_details
        try:
            indices = select_indices(*args, **kwargs)
            if selections is not None:
                index_outputs.append(indices)
            return indices
        finally:
            in_index = False

    def index_stage(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        measure = timed(fn, label)

        @wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            return (measure if in_index else fn)(*args, **kwargs)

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
                scope.enter_context(patch.object(obj, name, index_stage(getattr(obj, name), label)))
            scope.enter_context(patch.object(torch.Tensor, "float", profile_float))
        if eager_from is not None:
            scope.enter_context(patch.object(SingleTokenGatedDeltaNet, "forward", profile_gdn))
            scope.enter_context(patch.object(qwen4_int8, "integer_q8_projection_from_codes", profile_projection))
        for obj, name, label in (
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
    for label, start, end in events:
        samples[label].append(start.elapsed_time(end))
    result.update({label: {"calls": len(values), "stream_ms": sum(values)} for label, values in samples.items()})
    if selections is not None:
        raw = torch.cat(index_outputs).cpu().numpy().tobytes() if index_outputs else b""
        selections.update(calls=len(index_outputs), sha256=sha256(raw).hexdigest())
