"""HIP Graph replay for fixed-shape, stateless Qwen4 Decode blocks."""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from .qwen4 import PackedExpertCache
    from .qwen4_sparse_graph import SparseQSAGraph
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


def recurrent_segments(layers: nn.ModuleList, *, include_qsa: bool = False, include_ple: bool = False) -> dict[int, int]:
    """Map the beginning of each contiguous recurrent span to its exclusive end."""
    spans = {}
    start = 0
    while start < len(layers):
        stop = start
        while stop < len(layers) and (include_ple or layers[stop].ple is None) and (
            include_qsa or hasattr(layers[stop], "linear_attn")
        ):
            stop += 1
        if stop > start:
            spans[start] = stop
        start = max(stop, start + 1)
    return spans


def _state_tensors(layer: Any) -> tuple[torch.Tensor, ...]:
    # Also restore the PLE convolution and token history when that layer is captured.
    conv = tuple(layer.conv_states[i] for i in range(len(layer.conv_states)) if layer.conv_states[i] is not None)
    return *conv, layer.recurrent_states[0], layer.cumulative_length_linear


def copy_recurrent_state(fixed: Any, incoming: Any) -> None:
    """Restore the private slot without changing addresses captured by HIP Graphs."""
    for target, source in zip(_state_tensors(fixed), _state_tensors(incoming), strict=True):
        target.copy_(source)
    # DynamicCache.reset() leaves the storage in place but clears these flags.
    # A later joint capture asks get_recurrent_state() before launching GDN.
    if hasattr(fixed, "has_previous_state"):
        fixed.has_previous_state.update(incoming.has_previous_state)


class RecurrentSegmentGraph:
    """Own one captured span and its fixed convolution, recurrence and count tensors."""

    def __init__(
        self, x: torch.Tensor, cache: Any, start: int, stop: int,
        execute: Callable[[torch.Tensor], torch.Tensor], experts: "PackedExpertCache",
        *, static_kv_layers: frozenset[int] = frozenset(), extra_caches: tuple[Any, ...] = (),
        capture_stream: torch.cuda.Stream | None = None, warmed: bool = False,
    ) -> None:
        if warmed and capture_stream is None:
            raise ValueError("warmup reuse requires the original capture stream")
        self.layers = tuple((i, cache.layers[i]) for i in range(start, stop) if i not in static_kv_layers)
        # Paired spans mutate both slots during warmup. Roll back every participant.
        states = tuple(state for owner in (cache, *extra_caches) for index, _ in self.layers
                       for state in _state_tensors(owner.layers[index]))
        snapshots = tuple(state.clone() for state in states)
        hits = experts.hits
        self.input = torch.zeros_like(x)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(x.device)
        stream = capture_stream if capture_stream is not None else torch.cuda.Stream(device=x.device)
        stream.wait_stream(current)
        try:
            if not warmed:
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
                copy_recurrent_state(fixed, incoming)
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
        short: ShortQSAWorkspace | None = None, fused_residuals: bool = False, sparse_capacity: int = 0,
    ) -> None:
        self.model = model
        self.experts = experts
        self.spans = spans
        self.replay = replay
        self.short = short
        self.sparse_capacity = sparse_capacity
        self.optimize_state = True
        self.fuse_mlp_residuals = True
        self.source: dict[int, SparseQSAGraph] | None = None
        self._verifier: SegmentedDecode | None = None
        self.sparse: dict[int, SparseQSAGraph] = {}
        self.sparse_position: torch.Tensor | None = None
        self.sparse_rotary: tuple[torch.Tensor, torch.Tensor] | None = None
        self.sparse_replays = 0
        self.ple_staged: dict[int, torch.Tensor] = {}
        self.ple_layers = tuple(i for i, layer in enumerate(model.model.layers)
                                if sparse_capacity and layer.ple is not None)
        self.fused_residuals = fused_residuals
        self.graphs: dict[int, RecurrentSegmentGraph] = {}
        self.replays = 0

    def verifier(self, width: int) -> "SegmentedDecode":
        """Share committed state and KV storage, but capture a distinct fixed shape."""
        if width != 4 or self.source is not None or not self.sparse_capacity:
            raise ValueError("verification requires a width of four and a scalar sparse graph")
        if self._verifier is None:
            verifier = SegmentedDecode(
                self.model, self.experts, self.spans, replay=True, fused_residuals=True,
                sparse_capacity=self.sparse_capacity,
            )
            verifier.source = self.sparse
            verifier.optimize_state = self.optimize_state
            self._verifier = verifier
        return self._verifier

    def checkpoint(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # Raw K/V and pooled rows are append-only. Rejected rows are outside
        # the next visible prefix and overwritten before becoming visible.
        states = [state for graph in self.graphs.values() for _, layer in graph.layers
                  for state in _state_tensors(layer)]
        states.extend(layer.tail for layer in self.sparse.values())
        return [(state, state.clone()) for state in states]

    def supports_sparse(self, prompt: int, limit: int) -> bool:
        """The very first Decode step must already have more groups than the budget."""
        cfg = self.model.model.config
        ratio = cfg.indexer_compress_ratio
        return (prompt > 0 and limit > 1 and prompt + limit - 1 <= self.sparse_capacity
                and (prompt + 1) // ratio > cfg.indexer_budget // ratio)

    def begin_request(self, cache: Any) -> None:
        if self.short is not None:
            self.short.begin_request(cache)
        for index, sparse in self.sparse.items():
            sparse.seed(cache.layers[index])
        for graph in self.graphs.values():
            graph.bind(cache)

    def _span(self, x: torch.Tensor, cache: Any, start: int, stop: int) -> torch.Tensor:
        body = self.model.model
        rotary = None
        if self.short is not None and any(start <= i < stop for i in self.short.layers):
            assert self.short.position is not None
            rotary = body.rotary_emb(x, self.short.position.view(1, 1, 1).expand(3, 1, 1))
        for index in range(start, stop):
            if index in self.ple_staged:
                x = self._layer(index, x, cache, None, ple_staged=self.ple_staged[index])
            elif self.short is not None and index in self.short.kv:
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
        if not self.fused_residuals or (layer.ple is not None and not self.sparse_capacity):
            if layer.ple is not None:
                kwargs.update(ple_input_ids=ple_input_ids, ple_history=ple_history)
            return layer(x, cache=cache, position_embeddings=rotary, **kwargs)
        from .qwen4_hyper import inject_residual

        verify = self.source is not None
        if layer.ple is not None:
            staged = kwargs["ple_staged"]
            if verify:
                x = torch.cat([row + layer.ple(row, None, cache, ple_staged=emb)
                               for row, emb in zip(x.split(1, 1), staged.split(1, 1), strict=True)], 1)
            else:
                x = x + layer.ple(x, None, cache, ple_staged=staged)
        mix = layer.attn_hyper_connection
        hidden, residual, weights = mix(x, verify=True) if verify else mix(x)
        if hasattr(layer, "linear_attn"):
            hidden = layer.linear_attn(
                hidden, cache=cache, inplace_state=bool(self.sparse_capacity), adjacent=self.optimize_state,
            )
        else:
            hidden, _ = layer.self_attn(hidden, cache=cache, position_embeddings=rotary, **kwargs)
        if self.sparse_capacity:
            from .qwen4_sparse_graph import finish_mlp

            return finish_mlp(layer, hidden, residual, weights, fuse=self.fuse_mlp_residuals)
        hidden = inject_residual(hidden, residual, weights)
        hidden, residual, weights = layer.mlp_hyper_connection(hidden)
        return inject_residual(layer.mlp(hidden), residual, weights)

    def stage_sparse(
        self, ids: torch.Tensor, cache: Any, x: torch.Tensor, position: int, ple_history: list[int] | None,
    ) -> None:
        body = self.model.model
        width = ids.shape[1]
        if width != (4 if self.source is not None else 1):
            raise ValueError("sparse Decode graph requires fixed token width")
        if position < 0 or position + width > self.sparse_capacity:
            raise ValueError("position outside sparse QSA storage")
        if self.sparse_position is None:
            self.sparse_position = torch.empty(width, device=ids.device, dtype=torch.long)
        if width == 1:
            self.sparse_position.fill_(position)
        else:
            torch.arange(position, position + width, out=self.sparse_position)
        for index in self.ple_layers:
            embed = body.layers[index].ple.ple_embedding
            if width == 1:
                embedding = embed(ids, cache, ple_history=ple_history)
            else:
                assert ple_history is not None
                embedding = torch.cat([
                    embed(ids[:, i:i + 1], cache, ple_history=ple_history[:len(ple_history) - width + i + 1])
                    for i in range(width)
                ], 1)
            if index in self.ple_staged:
                self.ple_staged[index].copy_(embedding)
            else:
                self.ple_staged[index] = embedding
        rotary = body.rotary_emb(x, self.sparse_position.view(1, 1, width).expand(3, 1, width))
        if self.sparse_rotary is None:
            self.sparse_rotary = rotary
        else:
            for dst, src in zip(self.sparse_rotary, rotary, strict=True):
                dst.copy_(src)

    def sparse_layer(self, index: int, cache: Any, x: torch.Tensor) -> "SparseQSAGraph":
        body = self.model.model
        if index not in self.sparse:
            from .qwen4_sparse_graph import SparseQSAGraph

            assert self.sparse_position is not None and self.sparse_rotary is not None
            hits = self.experts.hits
            try:
                self.sparse[index] = SparseQSAGraph(
                    body.layers[index], cache.layers[index], self.sparse_capacity, x,
                    self.sparse_position, self.sparse_rotary,
                    source=self.source[index] if self.source is not None else None,
                    ordered_rms=self.optimize_state, fuse_mlp_residuals=self.fuse_mlp_residuals,
                )
            finally:
                self.experts.hits = hits
        return self.sparse[index]

    def step(
        self, ids: torch.Tensor, cache: Any, position: int, *, qsa_unpadded: bool,
        ple_history: list[int] | None = None, qsa_decode_kv: "ReservedQSAKV | None" = None,
        qsa_index_workspace: "QSAIndexWorkspace | None" = None,
    ) -> torch.Tensor:
        from transformers.masking_utils import create_compression_mask

        body = self.model.model
        x = body.embed_tokens(ids)
        if self.sparse_capacity:
            self.stage_sparse(ids, cache, x, position, ple_history)
            rotary = self.sparse_rotary
            attention_mask = None
        elif self.short is None:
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
            if self.sparse_capacity and hasattr(body.layers[index], "self_attn"):
                x = self.sparse_layer(index, cache, x).replay(x, position + 1)
                self.experts.hits += ids.shape[1] * body.config.num_experts_per_tok
                self.sparse_replays += 1
                index += 1
                continue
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
                self.experts.hits += ids.shape[1] * (stop - index) * body.config.num_experts_per_tok
                self.replays += 1
            else:
                x = self._span(x, cache, index, stop)
            index = stop
        if self.source is not None:
            return self.model.lm_head(body.hyper_connection_mixer(x, verify=True), verify=True)
        return self.model.lm_head(body.hyper_connection_mixer(x))
