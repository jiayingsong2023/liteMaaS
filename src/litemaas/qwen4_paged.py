"""Qwen4 overlay adapter. Load lazily so Qwen2.5 can keep its locked dependencies."""

from copy import copy
from typing import Any
from weakref import ref

import torch
from transformers.cache_utils import DynamicCache, DynamicCompressedLayer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

from .qwen4_memory import Lease, PagePin


class PrefillSlice:
    """Resume the pinned unpadded Qwen4 forward only between complete decoder layers."""

    def __init__(self, body: Any, ids: torch.Tensor, cache: DynamicCache, offset: int) -> None:
        x = body.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device) + offset
        positions = positions.view(1, 1, -1).expand(3, 1, -1)
        # Build masks once, before any layer has appended this chunk.
        args = dict(config=body.config, inputs_embeds=x, attention_mask=None, cache=cache)
        attention = create_compression_mask(**args, qsa_unpadded=True)
        conv = create_recurrent_attention_mask(**args)
        ple = ids if body.config.ple_layer_ids else None
        if ple is not None and conv is not None:
            eos = body.config.eos_token_id
            ple = torch.where(conv.bool(), ple, eos[0] if isinstance(eos, list) else eos)
        self.kwargs = dict(position_embeddings=body.rotary_emb(x, positions), attention_mask=attention,
                           conv_mask=conv, cache=cache, ple_input_ids=ple, qsa_unpadded=True)
        self.hidden = x.repeat(1, 1, body.config.hc_count)
        self.layer = 0
        self.end = offset + ids.shape[1]

    def advance(self, lm: Any, budget: int) -> torch.Tensor | None:
        body = lm.model
        depth = body.config.num_hidden_layers
        stop = min(depth, self.layer + budget) if budget else depth
        while self.layer < stop:
            self.hidden = body.layers[self.layer](self.hidden, **self.kwargs)
            self.layer += 1
        if self.layer < depth:
            return None
        return lm.lm_head(body.hyper_connection_mixer(self.hidden)[:, -1:, :])


class PagedQSA(DynamicCompressedLayer):
    """One slot's metadata. The pool owns physical KV. Only the logical tail is visible."""

    def __init__(self, lease: Lease, layer: int) -> None:
        super().__init__()
        self._lease = ref(lease)
        self.layer = layer
        self.length = 0
        self.index_buffer: torch.Tensor | None = None
        self.page_table = lease.table
        self.page_size = lease.pool.page_size
        self.device = lease.pool.device

    @property
    def lease(self) -> Lease:
        # A retained, idle cache must not keep its GPU arena alive via a cycle.
        lease = self._lease()
        if lease is None:
            raise ValueError("expired page lease")
        lease._live()
        return lease

    def get_seq_length(self) -> int:
        return self.length

    def reset(self) -> None:
        # Never zero shared physical KV. A fresh lease overwrites every visible row.
        self.length = 0
        self.keys = self.values = None
        self.is_initialized = False
        self.compressed_states.clear()
        self.compression_tails.clear()

    def paging(self) -> dict[str, Any]:
        return dict(page_table=self.page_table, page_size=self.page_size, logical_length=self.length)

    def append_paged(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.length + k.shape[2]
        if end != self.lease.length or not k.shape[2]:
            raise ValueError("QSA append not aligned with the current reservation")
        rows = self.lease.append_rows
        if rows is None or len(rows) != k.shape[2]:
            raise ValueError("missing QSA append positions")
        self.keys, self.values = self.lease.pool.kv[self.layer].unbind(0)
        self.keys.index_copy_(2, rows, k)
        self.values.index_copy_(2, rows, v)
        self.is_initialized = True
        self.length = end
        return self.keys, self.values

    def logical(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.lease.rows(0, self.length)
        return self.keys.index_select(2, rows), self.values.index_select(2, rows)

    def update(self, k: torch.Tensor, v: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        # Reference attention needs logical rows, e.g. a one-token cold start.
        self.append_paged(k, v)
        return self.logical()

    def update_compressed_states(
        self, states: torch.Tensor, attention_mask: torch.Tensor | None, query_length: int, group_size: int = 1,
        name: str = "indexer", tail: torch.Tensor | None = None, groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if name != "indexer" or self.record_past or states.shape[0] != 1:
            raise ValueError("paged index supports unpadded scalar QSA only")
        if self.index_buffer is None:
            capacity = (self.lease.pool.context + group_size - 1) // group_size
            self.index_buffer = states.new_empty((1, capacity, states.shape[-1]))
        start = (self.length - query_length) // group_size
        end = start + states.shape[1]
        if start < 0 or end > self.index_buffer.shape[1]:
            raise ValueError("index update outside QSA workspace")
        self.index_buffer[:, start:end].copy_(states)
        self.compressed_states[name] = self.index_buffer[:, :end]
        if tail is not None:
            self.compression_tails[name] = tail
        return self.compressed_states[name]


def bind_cache(lease: Lease, config: Any) -> DynamicCache:
    lease._live()
    if lease.partial_start is not None:
        raise ValueError("cannot rebind a partial Prefill")
    pool = lease.pool
    if lease.slot not in pool.caches:
        cache = DynamicCache(config=config)
        for index in pool.layout.layers:
            if not isinstance(cache.layers[index], DynamicCompressedLayer):
                raise ValueError("expected a Qwen4 compressed attention layer")
            cache.layers[index] = PagedQSA(lease, index)
        pool.caches[lease.slot] = cache
    else:
        cache = pool.caches[lease.slot]
        cache.reset()
        for index in pool.layout.layers:
            cache.layers[index]._lease = ref(lease)
    return cache


def logical_cache(cache: DynamicCache, *, include_kv: bool = True) -> DynamicCache:
    """Compact committed Prefill rows for auditing or packing. Never serialize a lease."""
    view = copy(cache)
    view.layers = list(cache.layers)
    for i, layer in enumerate(cache.layers):
        if isinstance(layer, PagedQSA):
            if layer.lease.partial_start is not None or layer.length != layer.lease.length:
                raise ValueError("can only export a committed Prefill state")
            logical = DynamicCompressedLayer()
            if include_kv:
                logical.keys, logical.values = layer.logical()
                logical.is_initialized = True
            logical.device = layer.device
            logical.dtype = layer.keys.dtype
            logical.compressed_states = dict(layer.compressed_states)
            logical.compression_tails = dict(layer.compression_tails)
            view.layers[i] = logical
    return view


def receive_cache(lease: Lease, config: Any, incoming: DynamicCache, length: int,
                  *, pin: PagePin | None = None) -> DynamicCache:
    """Keep the local lease, scatter compact KV, or attach a pinned prefix."""
    from .qwen4_graph import copy_recurrent_state

    if pin is None and incoming is lease.pool.caches.get(lease.slot):
        if lease.partial_start is not None or lease.length != length or any(
            incoming.layers[i].lease is not lease or incoming.layers[i].length != length
            for i in lease.pool.layout.layers
        ):
            raise ValueError("inconsistent local Prefill state")
        return incoming
    if lease.length or len(incoming.layers) != len(config.layer_types):
        raise ValueError("incompatible paged handoff")
    for i in lease.pool.layout.layers:
        layer = incoming.layers[i]
        if isinstance(layer, PagedQSA) or (pin is None and layer.get_seq_length() != length):
            raise ValueError("expected compact Prefill rows")
        if pin is not None and (pin.length != length or layer.keys is not None or layer.values is not None):
            raise ValueError("invalid shared Prefill state")
    cache = bind_cache(lease, config)
    if pin is None:
        lease.grow(length)
        lease.append_rows = lease.rows(0, length)
    else:
        lease.attach(pin)
    for i, src in enumerate(incoming.layers):
        if i not in lease.pool.layout.layers:
            # Keep warmed scalar and joint graphs bound to the same private slot.
            fixed = cache.layers[i]
            if (fixed.recurrent_states[0] is not None and src.recurrent_states[0] is not None
                    and fixed.is_conv_states_initialized == src.is_conv_states_initialized
                    and fixed.conv_kernel_size == src.conv_kernel_size):
                copy_recurrent_state(fixed, src)
            else:
                # A new slot can adopt the already isolated incoming layer.
                cache.layers[i] = src
            continue
        dest = cache.layers[i]
        if pin is None:
            dest.append_paged(src.keys, src.values)
        else:
            dest.keys, dest.values = lease.pool.kv[i].unbind(0)
            dest.length = length
            dest.is_initialized = True
        dest.update_compressed_states(
            src.compressed_states["indexer"], None, length, config.indexer_compress_ratio,
            tail=src.compression_tails["indexer"].clone(),
        )
    lease.append_rows = None
    return cache
