"""HIP Graph replay for fixed-shape, stateless Qwen4 Decode blocks."""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from .qwen4 import PackedExpertCache


class DecodeBlockGraph(nn.Module):
    """Replay on one stream. Each block is called once per token."""

    @torch.inference_mode()
    def __init__(
        self, block: nn.Module, shape: tuple[int, ...], device: torch.device, stream: torch.cuda.Stream,
    ) -> None:
        super().__init__()
        self.block = block
        self.input = torch.zeros(shape, device=device, dtype=torch.bfloat16)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                block(self.input)
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = block(self.input)
        current.wait_stream(stream)

    def forward(self, x: torch.Tensor) -> Any:
        if (self.training or torch.is_grad_enabled() or x.shape != self.input.shape
                or x.dtype != self.input.dtype or x.device != self.input.device):
            return self.block(x)
        self.input.copy_(x)
        self.graph.replay()
        if isinstance(self.output, tuple):
            mixed, _, injection = self.output
            return mixed, x, injection
        return self.output


def recurrent_segments(layers: nn.ModuleList) -> dict[int, int]:
    """Map the beginning of each contiguous recurrent span to its exclusive end."""
    spans = {}
    start = 0
    while start < len(layers):
        stop = start
        while stop < len(layers) and layers[stop].ple is None and hasattr(layers[stop], "linear_attn"):
            stop += 1
        if stop > start:
            spans[start] = stop
        start = max(stop, start + 1)
    return spans


def _state_tensors(layer: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return layer.conv_states[0], layer.recurrent_states[0], layer.cumulative_length_linear


class RecurrentSegmentGraph:
    """Own one captured span and its fixed convolution, recurrence and count tensors."""

    def __init__(
        self, x: torch.Tensor, cache: Any, start: int, stop: int,
        execute: Callable[[torch.Tensor], torch.Tensor], experts: "PackedExpertCache",
    ) -> None:
        self.start = start
        self.layers = tuple(cache.layers[start:stop])
        states = tuple(state for layer in self.layers for state in _state_tensors(layer))
        snapshots = tuple(state.clone() for state in states)
        hits = experts.hits
        self.input = torch.zeros_like(x)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    execute(self.input)
            current.wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = execute(self.input)
        finally:
            current.wait_stream(stream)
            for state, snapshot in zip(states, snapshots, strict=True):
                state.copy_(snapshot)
            experts.hits = hits

    def bind(self, cache: Any) -> None:
        for index, fixed in enumerate(self.layers, self.start):
            incoming = cache.layers[index]
            if incoming is not fixed:
                for target, source in zip(_state_tensors(fixed), _state_tensors(incoming), strict=True):
                    target.copy_(source)
                cache.layers[index] = fixed

    def replay(self, x: torch.Tensor) -> torch.Tensor:
        self.input.copy_(x)
        self.graph.replay()
        return self.output


class SegmentedDecode:
    """Batch-one unpadded Decode. Prefill and each QSA/PLE layer use the reference calls."""

    def __init__(
        self, model: nn.Module, experts: "PackedExpertCache", spans: dict[int, int], *, replay: bool,
    ) -> None:
        self.model = model
        self.experts = experts
        self.spans = spans
        self.replay = replay
        self.graphs: dict[int, RecurrentSegmentGraph] = {}
        self.replays = 0

    def begin_request(self, cache: Any) -> None:
        for graph in self.graphs.values():
            graph.bind(cache)

    def _span(self, x: torch.Tensor, cache: Any, start: int, stop: int) -> torch.Tensor:
        for index in range(start, stop):
            x = self.model.model.layers[index](x, position_embeddings=None, cache=cache)
        return x

    def step(self, ids: torch.Tensor, cache: Any, position: int, *, qsa_unpadded: bool) -> torch.Tensor:
        from transformers.masking_utils import create_compression_mask

        body = self.model.model
        x = body.embed_tokens(ids)
        pos = torch.full((3, 1, 1), position, device=ids.device, dtype=torch.long)
        rotary = body.rotary_emb(x, pos)
        attention_mask = create_compression_mask(body.config, x, None, cache=cache)
        x = x.repeat(1, 1, body.config.hc_count)
        index = 0
        while index < len(body.layers):
            stop = self.spans.get(index)
            if stop is None:
                x = body.layers[index](
                    x, position_embeddings=rotary, attention_mask=attention_mask, cache=cache,
                    ple_input_ids=ids, qsa_unpadded=qsa_unpadded,
                )
                index += 1
                continue
            if self.replay:
                if index not in self.graphs:
                    self.graphs[index] = RecurrentSegmentGraph(
                        x, cache, index, stop, partial(self._span, cache=cache, start=index, stop=stop), self.experts,
                    )
                x = self.graphs[index].replay(x)
                self.experts.hits += (stop - index) * body.config.num_experts_per_tok
                self.replays += 1
            else:
                x = self._span(x, cache, index, stop)
            index = stop
        return self.model.lm_head(body.hyper_connection_mixer(x))
