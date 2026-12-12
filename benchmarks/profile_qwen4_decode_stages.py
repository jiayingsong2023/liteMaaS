"""Measure segmented Decode on the stream without a HIP activity trace."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4_int8, qwen4_qsa
from mini_pd_engine.qwen4 import DiskExperts, HostPLEEmbedding
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet
from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph, SegmentedDecode


@contextmanager
def profile_qsa_decode(
    first_position: int, *, eager_from: int | None = None,
) -> Iterator[dict[str, dict[str, int | float]]]:
    from transformers.cache_utils import DynamicCompressedLayer

    active = False
    eager = False
    in_gdn = False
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

    with ExitStack() as scope:
        scope.enter_context(patch.object(SegmentedDecode, "step", profile_step))
        if eager_from is not None:
            scope.enter_context(patch.object(SingleTokenGatedDeltaNet, "forward", profile_gdn))
            scope.enter_context(patch.object(qwen4_int8, "integer_q8_projection_from_codes", profile_projection))
        for obj, name, label in (
            (DynamicCompressedLayer, "update", "kv_concat"),
            (qwen4_qsa.ReservedQSAKV, "append", "kv_append"),
            (qwen4_qsa.SingleTokenQSA, "forward", "qsa"),
            (qwen4_qsa, "select_unpadded_indices", "qsa_index"),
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
