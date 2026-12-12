"""HIP Graph replay for fixed-shape, stateless Qwen4 Decode blocks."""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from .qwen4 import PackedExpertCache
    from .qwen4_qsa import QSAIndexWorkspace, ReservedQSAKV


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


def recurrent_segments(layers: nn.ModuleList, *, include_qsa: bool = False) -> dict[int, int]:
    """Map the beginning of each contiguous recurrent span to its exclusive end."""
    spans = {}
    start = 0
    while start < len(layers):
        stop = start
        while stop < len(layers) and layers[stop].ple is None and (
            include_qsa or hasattr(layers[stop], "linear_attn")
        ):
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
        *, static_kv_layers: frozenset[int] = frozenset(),
    ) -> None:
        self.layers = tuple((i, cache.layers[i]) for i in range(start, stop) if i not in static_kv_layers)
        states = tuple(state for _, layer in self.layers for state in _state_tensors(layer))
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
        for index, fixed in self.layers:
            incoming = cache.layers[index]
            if incoming is not fixed:
                for target, source in zip(_state_tensors(fixed), _state_tensors(incoming), strict=True):
                    target.copy_(source)
                cache.layers[index] = fixed

    def replay(self, x: torch.Tensor) -> torch.Tensor:
        self.input.copy_(x)
        self.graph.replay()
        return self.output


class ShortQSAWorkspace:
    """Fixed-size KV for a request that finishes before any QSA pruning."""

    def __init__(self, layers: tuple[int, ...], capacity: int) -> None:
        self.layers = layers
        self.capacity = capacity
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.position: torch.Tensor | None = None

    def begin_request(self, cache: Any) -> None:
        for index in self.layers:
            layer = cache.layers[index]
            if index not in self.kv:
                self.kv[index] = tuple(
                    x.new_empty((*x.shape[:-2], self.capacity, x.shape[-1])) for x in (layer.keys, layer.values)
                )
            k, v = self.kv[index]
            k[..., :layer.keys.shape[-2], :].copy_(layer.keys)
            v[..., :layer.values.shape[-2], :].copy_(layer.values)
        if self.position is None:
            self.position = torch.zeros(1, dtype=torch.long, device=cache.layers[self.layers[0]].keys.device)

    def workspace(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.position is not None
        return *self.kv[index], self.position


class SegmentedDecode:
    """Batch-one unpadded Decode. Prefill and each QSA/PLE layer use the reference calls."""

    def __init__(
        self, model: nn.Module, experts: "PackedExpertCache", spans: dict[int, int], *, replay: bool,
        short: ShortQSAWorkspace | None = None, fused_residuals: bool = False,
    ) -> None:
        self.model = model
        self.experts = experts
        self.spans = spans
        self.replay = replay
        self.short = short
        self.fused_residuals = fused_residuals
        self.graphs: dict[int, RecurrentSegmentGraph] = {}
        self.replays = 0

    def begin_request(self, cache: Any) -> None:
        if self.short is not None:
            self.short.begin_request(cache)
        for graph in self.graphs.values():
            graph.bind(cache)

    def _span(self, x: torch.Tensor, cache: Any, start: int, stop: int) -> torch.Tensor:
        body = self.model.model
        rotary = None
        if self.short is not None and any(start <= i < stop for i in self.short.layers):
            assert self.short.position is not None
            rotary = body.rotary_emb(x, self.short.position.view(1, 1, 1).expand(3, 1, 1))
        for index in range(start, stop):
            if self.short is not None and index in self.short.kv:
                x = self._layer(index, x, cache, rotary, qsa_workspace=self.short.workspace(index))
            else:
                x = self._layer(index, x, cache, None)
        return x

    def _layer(
        self, index: int, x: torch.Tensor, cache: Any, rotary: tuple[torch.Tensor, torch.Tensor] | None,
        *, ple_input_ids: torch.Tensor | None = None, ple_history: list[int] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        layer = self.model.model.layers[index]
        if not self.fused_residuals or layer.ple is not None:
            if layer.ple is not None:
                kwargs.update(ple_input_ids=ple_input_ids, ple_history=ple_history)
            return layer(x, cache=cache, position_embeddings=rotary, **kwargs)
        from .qwen4_hyper import inject_residual

        hidden, residual, weights = layer.attn_hyper_connection(x)
        if hasattr(layer, "linear_attn"):
            hidden = layer.linear_attn(hidden, cache=cache)
        else:
            hidden, _ = layer.self_attn(hidden, cache=cache, position_embeddings=rotary, **kwargs)
        hidden = inject_residual(hidden, residual, weights)
        hidden, residual, weights = layer.mlp_hyper_connection(hidden)
        return inject_residual(layer.mlp(hidden), residual, weights)

    def step(
        self, ids: torch.Tensor, cache: Any, position: int, *, qsa_unpadded: bool,
        ple_history: list[int] | None = None, qsa_decode_kv: "ReservedQSAKV | None" = None,
        qsa_index_workspace: "QSAIndexWorkspace | None" = None,
    ) -> torch.Tensor:
        from transformers.masking_utils import create_compression_mask

        body = self.model.model
        x = body.embed_tokens(ids)
        if self.short is None:
            pos = torch.full((3, 1, 1), position, device=ids.device, dtype=torch.long)
            rotary = body.rotary_emb(x, pos)
            attention_mask = create_compression_mask(body.config, x, None, cache=cache)
        else:
            assert self.short.position is not None
            self.short.position.fill_(position)
            rotary, attention_mask = None, None
        x = x.repeat(1, 1, body.config.hc_count)
        qsa_options = {}
        if qsa_decode_kv is not None:
            qsa_options["qsa_decode_kv"] = qsa_decode_kv
        if qsa_index_workspace is not None:
            qsa_options["qsa_index_workspace"] = qsa_index_workspace
        index = 0
        while index < len(body.layers):
            stop = self.spans.get(index)
            if stop is None:
                x = self._layer(
                    index, x, cache, rotary, attention_mask=attention_mask,
                    ple_input_ids=ids, qsa_unpadded=qsa_unpadded, ple_history=ple_history,
                    **(qsa_options if qsa_options and hasattr(body.layers[index], "self_attn") else {}),
                )
                index += 1
                continue
            if self.replay:
                if index not in self.graphs:
                    self.graphs[index] = RecurrentSegmentGraph(
                        x, cache, index, stop, partial(self._span, cache=cache, start=index, stop=stop), self.experts,
                        static_kv_layers=frozenset(self.short.layers) if self.short else frozenset(),
                    )
                x = self.graphs[index].replay(x)
                self.experts.hits += (stop - index) * body.config.num_experts_per_tok
                self.replays += 1
            else:
                x = self._span(x, cache, index, stop)
            index = stop
        return self.model.lm_head(body.hyper_connection_mixer(x))
