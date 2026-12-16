"""Independent paged Decode streams in one set of HIP Graphs.

Rows follow sorted physical slots. Only stateless operators share a launch.
Q8's verify flag selects the existing row-preserving integer projection.
No temporal verification, draft tokens or shared recurrence are involved.
"""

from __future__ import annotations

from functools import partial
from typing import Any, TYPE_CHECKING

import torch
from torch import nn

from .qwen4_graph import RecurrentSegmentGraph, SegmentedDecode, _state_tensors
from .qwen4_int8 import _quantize32, integer_projection, integer_q8_projection_from_codes
from .qwen4_q4k import _combine, resident_routing
from .qwen4_qsa import indexed_attention
from .qwen4_sparse_graph import SparseQSAGraph, _shared_projection

if TYPE_CHECKING:
    from .qwen4_runtime import RequestState


def routed_projections(
    x: torch.Tensor, slab: torch.Tensor, slots: torch.Tensor, tune_rows: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slots [request, route] hold sorted global expert IDs, never score offsets."""
    if (slots.ndim != 2 or slots.shape[1] != 8 or not slots.is_contiguous()
            or x.shape != (slots.shape[0], 2048) or not x.is_contiguous()):
        raise ValueError("expected eight resident routes per 2048-wide request")
    gate_up = x.new_empty((slots.numel(), 1024))
    codes, scales = integer_projection(x, slab, slots, gate_up, tune_rows=tune_rows)
    down = x.new_empty((slots.numel(), 2048))
    integer_projection(gate_up, slab, slots, down, offset=1024 * 8 * 144,
                       shared=False, fused_swiglu=True, tune_rows=tune_rows)
    return down.view(x.shape[0], 8, 2048), codes, scales


def _finish(layer: nn.Module, block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    mlp = layer.mlp
    experts = mlp.experts
    packed = experts.packed
    mixed = [layer.mlp_hyper_connection(r, injection=(b, w))
             for r, b, w in zip(residual.split(1), block.split(1), weights.split(1), strict=True)]
    x = torch.cat([h for h, _, _ in mixed]).flatten(0, 1)
    routes = [mlp.gate(row) for row in x.split(1)]
    routing = [resident_routing(ids, experts.layer * packed.resident_experts) for _, _, ids in routes]
    slots = torch.stack([r[0] for r in routing])
    routed, codes, scales = routed_projections(x, packed.slab, slots, experts.tune_rows)
    # Retain the ordered BF16 scalar gate, reusing each row's quantized activation.
    joined = mlp.shared_expert.joined
    down = mlp.shared_expert.reference.down_proj
    gate = x.new_empty((len(mixed), 1))
    projected = x.new_empty((len(mixed), 1024))
    for i in range(len(mixed)):
        _shared_projection[(1025,)](
            x[i].view(torch.uint64), mlp.shared_expert_gate.weight.view(torch.uint64), gate[i],
            joined.codes.view(torch.uint32), joined.scales, codes[i], scales[i], projected[i], num_warps=1,
        )
    _quantize32[(len(mixed), 16)](projected, codes, scales, None, 512, WITH_SUMS=False, SWIGLU=True, num_warps=1)
    shared = torch.empty_like(x)
    integer_q8_projection_from_codes(codes, scales, down.codes, down.scales, shared, wave=True)
    out = torch.empty_like(residual)
    for i, (_, res, inject) in enumerate(mixed):
        _combine[(8,)](routed[i], routing[i], routes[i][1], out[i], 2048, 8, 256, shared[i], gate[i],
                       res, inject, num_warps=4, enable_fp_fusion=False)
    return out


def _attention(x: torch.Tensor, layers: tuple[SparseQSAGraph, ...]) -> torch.Tensor:
    first = layers[0]
    attn = first.layer.self_attn.reference
    out = indexed_attention(
        torch.cat([s.q for s in layers]), first.k, first.v, torch.cat([s.indices for s in layers]),
        attn.scaling, position=torch.cat([s.position for s in layers]),
        page_table=torch.stack([s.page_table for s in layers]), page_size=first.paging["page_size"],
        logical_length=first.paging["logical_length"],
    )
    gate = torch.cat([s.gate for s in layers]).reshape(len(layers), 1, -1)
    block = attn.o_proj(out.flatten(2) * gate.sigmoid(), verify=True)
    return _finish(first.layer, block, x, torch.cat([s.inject for s in layers]))


class BatchedDecode:
    """One bounded capture set. Rebind only to identical private state addresses."""

    def __init__(self, states: list[RequestState], *, capture_stream: torch.cuda.Stream | None = None,
                 warmed: bool = False) -> None:
        self.capture_stream = capture_stream
        self.warmed = warmed
        self.segments: tuple[SegmentedDecode, ...] = tuple(s.segments for s in states if s.segments is not None)
        if (not 2 <= len(states) <= 8 or len(self.segments) != len(states)
                or len(set(self.segments)) != len(states) or len({id(s.cache) for s in states}) != len(states)):
            raise ValueError("expected private sparse Graph slots")
        self.caches = tuple(s.cache for s in states)
        self.graphs: dict[int, RecurrentSegmentGraph] = {}
        self.addresses = self._addresses()

    def _addresses(self) -> tuple[int, ...]:
        return tuple(t.data_ptr() for cache in self.caches for layer in cache.layers
                     if hasattr(layer, "recurrent_states") for t in _state_tensors(layer))

    def matches(self, states: list[RequestState]) -> bool:
        return all(s.segments is seg and s.cache is cache for s, seg, cache in
                   zip(states, self.segments, self.caches, strict=True)) and self._addresses() == self.addresses

    def _span(self, x: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        layers = self.segments[0].model.model.layers
        for index in range(start, stop):
            layer = layers[index]
            if layer.ple is not None:
                x = torch.cat([row + layer.ple(row, None, cache, ple_staged=seg.ple_staged[index])
                               for row, cache, seg in zip(x.split(1), self.caches, self.segments, strict=True)])
            mixed = [layer.attn_hyper_connection(row) for row in x.split(1)]
            hidden = torch.cat([h for h, _, _ in mixed])
            gdn = layer.linear_attn
            ref = gdn.reference
            qkv, z = gdn.joined(hidden, global_cache=True, verify=True).split(
                (2 * ref.key_dim + ref.value_dim, ref.value_dim), dim=-1)
            normalized = torch.cat([
                gdn._advance(row, q, gate, cache, cache.get_recurrent_state(index, state_idx=0),
                             True, seg.optimize_state)
                for row, q, gate, cache, seg in zip(hidden.split(1), qkv.split(1), z.split(1),
                                                    self.caches, self.segments, strict=True)
            ])
            block = ref.out_proj(normalized, global_cache=True, verify=True)
            x = _finish(layer, block, x, torch.cat([w for _, _, w in mixed]))
        return x

    def step(self, states: list[RequestState], ids: torch.Tensor) -> torch.Tensor:
        first = self.segments[0]
        body = first.model.model
        x = body.embed_tokens(ids)
        for i, (s, seg) in enumerate(zip(states, self.segments, strict=True)):
            seg.stage_sparse(ids[i:i+1], s.cache, x[i:i+1], s.offset, s.history)
        x = x.repeat(1, 1, body.config.hc_count)
        index = 0
        while index < len(body.layers):
            stop = first.spans.get(index)
            if stop is None:
                layers = tuple(seg.sparse_layer(index, s.cache, row) for seg, s, row in
                               zip(self.segments, states, x.split(1), strict=True))
                for sparse, row, state in zip(layers, x.split(1), states, strict=True):
                    sparse.x.copy_(row)
                    sparse.front.replay()
                    sparse.indices.copy_(sparse.select(state.offset + 1))
                if index not in self.graphs:
                    self.graphs[index] = RecurrentSegmentGraph(
                        x, self.caches[0], index, index, partial(_attention, layers=layers), first.experts,
                        capture_stream=self.capture_stream, warmed=self.warmed)
                stop = index + 1
            elif index not in self.graphs:
                self.graphs[index] = RecurrentSegmentGraph(
                    x, self.caches[0], index, stop, partial(self._span, start=index, stop=stop),
                    first.experts, extra_caches=self.caches[1:],
                    capture_stream=self.capture_stream, warmed=self.warmed)
            x = self.graphs[index].replay(x)
            index = stop
        first.experts.hits += len(states) * len(body.layers) * body.config.num_experts_per_tok
        mixed = torch.cat([body.hyper_connection_mixer(row) for row in x.split(1)])
        return first.model.lm_head(mixed, verify=True)
