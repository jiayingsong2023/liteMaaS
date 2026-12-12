"""Measure QSA Decode on the stream without a HIP activity trace."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4_qsa
from mini_pd_engine.qwen4 import HostPLEEmbedding
from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph, SegmentedDecode


@contextmanager
def profile_qsa_decode(first_position: int) -> Iterator[dict[str, dict[str, int | float]]]:
    from transformers.cache_utils import DynamicCompressedLayer

    active = False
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

    def profile_step(self: SegmentedDecode, ids: torch.Tensor, cache: Any, position: int, **kwargs: Any) -> torch.Tensor:
        nonlocal active
        active = position >= first_position
        try:
            return step(self, ids, cache, position, **kwargs)
        finally:
            active = False

    with ExitStack() as scope:
        scope.enter_context(patch.object(SegmentedDecode, "step", profile_step))
        for obj, name, label in (
            (DynamicCompressedLayer, "update", "kv_concat"),
            (qwen4_qsa.ReservedQSAKV, "append", "kv_append"),
            (qwen4_qsa.SingleTokenQSA, "forward", "qsa"),
            (qwen4_qsa, "select_unpadded_indices", "qsa_index"),
            (qwen4_qsa, "indexed_attention", "qsa_attention"),
            (RecurrentSegmentGraph, "replay", "gdn_segments"),
            (HostPLEEmbedding, "forward", "ple"),
        ):
            scope.enter_context(patch.object(obj, name, timed(getattr(obj, name), label)))
        yield result
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = defaultdict(list)
    for label, start, end in events:
        samples[label].append(start.elapsed_time(end))
    result.update({label: {"calls": len(values), "stream_ms": sum(values)} for label, values in samples.items()})
