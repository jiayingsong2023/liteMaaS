"""Qwen4 overlay adapter. Load lazily so Qwen2.5 can keep its locked dependencies."""

from copy import copy
from typing import Any
from weakref import ref

import torch
from transformers.cache_utils import DynamicCache, DynamicCompressedLayer

from .qwen4_memory import Lease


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


def logical_cache(cache: DynamicCache) -> DynamicCache:
    """Compact committed Prefill rows for auditing or packing. Never serialize a lease."""
    view = copy(cache)
    view.layers = list(cache.layers)
    for i, layer in enumerate(cache.layers):
        if isinstance(layer, PagedQSA):
            if layer.length != layer.lease.length:
                raise ValueError("can only export a committed Prefill state")
            logical = DynamicCompressedLayer()
            logical.keys, logical.values = layer.logical()
            logical.is_initialized = True
            logical.device = layer.device
            logical.dtype = logical.keys.dtype
            logical.compressed_states = dict(layer.compressed_states)
            logical.compression_tails = dict(layer.compression_tails)
            view.layers[i] = logical
    return view


def receive_cache(lease: Lease, config: Any, incoming: DynamicCache, length: int) -> DynamicCache:
    """Keep the local lease, or scatter a private connector payload into a new one."""
    if incoming is lease.pool.caches.get(lease.slot):
        if lease.length != length or any(
            incoming.layers[i].lease is not lease or incoming.layers[i].length != length
            for i in lease.pool.layout.layers
        ):
            raise ValueError("inconsistent local Prefill state")
        return incoming
    if lease.length or len(incoming.layers) != len(config.layer_types):
        raise ValueError("incompatible paged handoff")
    for i in lease.pool.layout.layers:
        layer = incoming.layers[i]
        if isinstance(layer, PagedQSA) or layer.get_seq_length() != length:
            raise ValueError("expected compact Prefill rows")
    cache = bind_cache(lease, config)
    lease.grow(length)
    lease.append_rows = lease.rows(0, length)
    for i, src in enumerate(incoming.layers):
        if i not in lease.pool.layout.layers:
            # ProcessConnector already isolated GDN state from the packed buffer.
            cache.layers[i] = src
            continue
        dest = cache.layers[i]
        dest.append_paged(src.keys, src.values)
        dest.update_compressed_states(
            src.compressed_states["indexer"], None, length, config.indexer_compress_ratio,
            tail=src.compression_tails["indexer"].clone(),
        )
    lease.append_rows = None
    return cache
