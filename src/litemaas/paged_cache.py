"""A single-owner block pool for the Qwen2 full-attention cache adapter."""

from collections import deque
from collections.abc import Callable, Iterator
from typing import Any
from weakref import proxy

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

DEFAULT_BLOCK_SIZE = 16


class BlockPool:
    """Lease physical slots shared by all layers of an executor."""

    def __init__(
        self, *, capacity: int, block_size: int, num_layers: int, num_kv_heads: int,
        head_dim: int, dtype: torch.dtype, device: torch.device, storage: torch.Tensor | None = None,
    ) -> None:
        if capacity < 0 or min(block_size, num_layers, num_kv_heads, head_dim) < 1:
            raise ValueError("block pool capacity must be nonnegative and block dimensions must be positive")
        self.capacity = capacity
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self._free = deque(range(capacity))
        self._leases: dict[object, tuple[int, ...]] = {}
        self._shape = (num_layers, 2, num_kv_heads, capacity, block_size, head_dim)
        if storage is not None and (
            storage.shape != self._shape or storage.dtype != dtype
            or storage.device != self.device or not storage.is_contiguous()
        ):
            raise ValueError("external KV storage does not match the block pool")
        self._storage = storage

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def _reserve(self, owner: object, count: int) -> tuple[int, ...]:
        if count > len(self._free):
            raise BufferError("KV block pool is full")
        table = tuple(self._free.popleft() for _ in range(count))
        self._leases[owner] = table
        return table

    def _release(self, owner: object) -> None:
        self._free.extend(self._leases.pop(owner))

    def detach_storage(self) -> None:
        if self._leases:
            raise RuntimeError("cannot detach KV storage with active page leases")
        self._storage = None

    def _layer(self, layer: int) -> torch.Tensor:
        if self._storage is None:
            # [layer, K_or_V, head, physical_page, page_token, head_dim]
            self._storage = torch.empty(
                self._shape, dtype=self.dtype, device=self.device,
            )
        return self._storage[layer]


class _PagedLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, cache: "PagedCache", index: int) -> None:
        super().__init__()
        self._cache = proxy(cache)
        self._index = index
        self._length = 0

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        self.is_initialized = True

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        cache = self._cache
        pool = cache.pool
        length = keys.shape[-2] if keys.ndim == 4 else 0
        shape = (1, pool.num_kv_heads, length, pool.head_dim)
        if not length or any(t.shape != shape or t.dtype != pool.dtype for t in (keys, values)):
            raise ValueError("KV tensor shape or dtype does not match the block pool")
        end = self._length + length
        if end > cache.max_tokens:
            raise ValueError("KV append exceeds the block table reservation")
        pieces = list(cache._pieces(self._length, end))
        storage = pool._layer(self._index)
        offset = 0
        for page, start, stop in pieces:
            width = stop - start
            storage[0, :, page, start:stop].copy_(keys[0, :, offset : offset + width])
            storage[1, :, page, start:stop].copy_(values[0, :, offset : offset + width])
            offset += width
        self._length = end
        self.lazy_initialization(keys)

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pool = self._cache.pool
        if key_states.device != pool.device or value_states.device != pool.device:
            raise ValueError("KV update is on the wrong device")
        self.append(key_states, value_states)
        return self._cache._gather(self._index, self._length)

    def get_seq_length(self) -> int:
        return self._length

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self._length + cache_position.numel(), 0

    def get_max_cache_shape(self) -> int:
        return -1


class PagedCache(Cache):
    """Map logical token ranges to physical blocks and gather for standard SDPA."""

    def __init__(self, pool: BlockPool, max_tokens: int, *, on_close: Callable[[], None] | None = None) -> None:
        if max_tokens < 1:
            raise ValueError("a block table needs a positive token reservation")
        self.pool = pool
        self.max_tokens = max_tokens
        self._closed = False
        self._on_close = on_close
        self._indices: torch.Tensor | None = None
        self._owner = object()
        super().__init__(layers=[_PagedLayer(self, index) for index in range(pool.num_layers)])
        blocks = (max_tokens + pool.block_size - 1) // pool.block_size
        self._table = pool._reserve(self._owner, blocks)

    @property
    def block_table(self) -> tuple[int, ...]:
        if self._closed:
            raise ValueError("KV block table is closed")
        return self._table

    def close(self) -> None:
        if not self._closed:
            self.pool._release(self._owner)
            self._indices = None
            self._closed = True
            if self._on_close is not None:
                callback, self._on_close = self._on_close, None
                callback()

    @classmethod
    def adopt_prefix(
        cls, pool: BlockPool, max_tokens: int, prefix_tokens: int, *, on_close: Callable[[], None] | None = None,
    ) -> "PagedCache":
        """Adopt a sealed, sequentially laid out prefix from a dedicated IPC slab."""
        required = (max_tokens + pool.block_size - 1) // pool.block_size
        if (pool._storage is None or pool.free_blocks != pool.capacity
                or pool.capacity != required or not 1 <= prefix_tokens < max_tokens):
            raise ValueError("IPC import requires a fresh dedicated pool and a valid sealed prefix")
        cache = cls(pool, max_tokens, on_close=on_close)
        if cache.block_table != tuple(range(required)):
            cache.close()
            raise ValueError("IPC import requires sequential physical pages")
        for layer in cache.layers:
            assert isinstance(layer, _PagedLayer)
            layer._length = prefix_tokens
            layer.is_initialized = True
        return cache

    def _pieces(self, start: int, stop: int) -> Iterator[tuple[int, int, int]]:
        table = self.block_table
        size = self.pool.block_size
        while start < stop:
            page, inner = divmod(start, size)
            width = min(stop - start, size - inner)
            yield table[page], inner, inner + width
            start += width

    def _device_table(self) -> torch.Tensor:
        if self._indices is None:
            self._indices = torch.tensor(self.block_table, dtype=torch.long, device=self.pool.device)
        return self._indices

    def _gather(self, layer: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        count = (length + self.pool.block_size - 1) // self.pool.block_size
        tiles = self.pool._layer(layer).index_select(2, self._device_table()[:count])
        dense = tiles.flatten(2, 3)[:, :, :length].contiguous()
        return dense[0].unsqueeze(0), dense[1].unsqueeze(0)

    def append_layer(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Install verified staged data into pages without producing an SDPA view."""
        if not 0 <= layer < len(self.layers):
            raise ValueError("KV layer is outside the block pool")
        cache_layer = self.layers[layer]
        assert isinstance(cache_layer, _PagedLayer)
        cache_layer.append(keys, values)

    def attend_decode(
        self, layer: int, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, scale: float,
    ) -> torch.Tensor:
        """Append the current token and attend to the resulting full prefix."""
        self.append_layer(layer, keys, values)
        length = self.get_seq_length(layer)
        storage = self.pool._layer(layer)
        if query.device.type == "cpu":
            return self._attend_cpu(query, storage, length, scale)

        from .paged_attention import paged_decode

        return paged_decode(query, storage, self._device_table(), length, scale)

    def _attend_cpu(
        self, query: torch.Tensor, storage: torch.Tensor, length: int, scale: float,
    ) -> torch.Tensor:
        """Use online FP32 softmax over valid page slices, with no dense KV gather."""
        heads = query.shape[1]
        groups = heads // self.pool.num_kv_heads
        q = query[0, :, 0].float().reshape(self.pool.num_kv_heads, groups, -1)
        maximum = q.new_full(q.shape[:-1], -float("inf"))
        mass = torch.zeros_like(maximum)
        total = torch.zeros_like(q)
        for page, start, stop in self._pieces(0, length):
            keys, values = storage[:, :, page, start:stop].float().unbind(0)
            scores = (q @ keys.transpose(-1, -2)) * scale
            updated_max = torch.maximum(maximum, scores.amax(-1))
            previous_weight = (maximum - updated_max).exp()
            weights = (scores - updated_max.unsqueeze(-1)).exp()
            mass = mass * previous_weight + weights.sum(-1)
            total = total * previous_weight.unsqueeze(-1) + weights @ values
            maximum = updated_max
        return (total / mass.unsqueeze(-1)).reshape(1, 1, heads, -1).to(query.dtype)

    def read_slice(
        self, layer: int, kind: int, head: int, start: int, stop: int,
    ) -> torch.Tensor:
        """Return a private BHSD slice in logical order for one wire frame."""
        if (not 0 <= layer < len(self.layers) or kind not in (0, 1)
                or not 0 <= head < self.pool.num_kv_heads
                or not 0 <= start < stop <= self.get_seq_length(layer)):
            raise ValueError("KV slice is outside the initialized cache")
        pieces = list(self._pieces(start, stop))
        storage = self.pool._layer(layer)
        return torch.cat([storage[kind, head, page, lo:hi] for page, lo, hi in pieces]).view(
            1, 1, stop - start, self.pool.head_dim
        )
