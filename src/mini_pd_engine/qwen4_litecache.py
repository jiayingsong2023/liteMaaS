"""LiteCache v0.1. One private index per single-owner, fixed-model Qwen4 runtime.

The connector codec only sees trusted local objects. Never import external
metadata. Restored requests own all writable tensors before leaving restore().
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from struct import pack
from time import perf_counter_ns
from typing import Any

import torch

from .qwen4_connector import _Pack, _Restore, _isolate_recurrent
from .qwen4_memory import Lease

CHUNK = 2048
_LAYOUT = 1


@dataclass(frozen=True, slots=True)
class _Snapshot:
    version: int
    metadata: bytes
    payload: torch.Tensor
    digest: bytes
    size: int

    def valid(self, key: bytes, device: torch.device) -> bool:
        data = self.payload
        return (self.version == _LAYOUT and isinstance(self.metadata, bytes)
                and isinstance(data, torch.Tensor) and data.device == device
                and data.dtype == torch.uint8 and data.ndim == 1 and data.is_contiguous()
                and self.size == data.nbytes + len(self.metadata)
                and self.digest == _digest(key, self.metadata, data))


def prefix_keys(tenant: str, prompt: tuple[int, ...], revision: str) -> tuple[bytes, ...]:
    """A trie path represented by chained hashes of fixed-width token IDs."""
    parent = sha256(sha256(tenant.encode()).digest() + revision.encode()).digest()
    path = []
    for start in range(0, len(prompt) - CHUNK + 1, CHUNK):
        parent = sha256(parent + pack(f"<{CHUNK}I", *prompt[start:start + CHUNK])).digest()
        path.append(parent)
    return tuple(path)


def _digest(key: bytes, metadata: bytes, payload: torch.Tensor) -> bytes:
    # Also fences the producing stream before publication. Bound CPU staging.
    checksum = sha256(key)
    checksum.update(metadata)
    for part in payload.split(8 << 20):
        checksum.update(part.cpu().numpy())
    return checksum.digest()


def _complete(cache: Any, logits: torch.Tensor, config: Any, length: int) -> bool:
    if (len(cache.layers) != len(config.layer_types) or logits.shape != (1, 1, config.vocab_size)
            or not length or length % CHUNK):
        return False
    counts = []
    for i, layer in enumerate(cache.layers):
        if config.layer_types[i] == "indexed_attention":
            pooled = layer.compressed_states.get("indexer")
            if (layer.get_seq_length() != length or layer.keys is None or layer.values is None
                    or pooled is None or pooled.shape[1] != length // config.indexer_compress_ratio
                    or layer.compression_tails.get("indexer") is None):
                return False
        else:
            streams = (0, 1, 2) if i + 1 in config.ple_layer_ids else (0,)
            if (layer.recurrent_states.get(0) is None
                    or any(layer.conv_states.get(j) is None for j in streams)):
                return False
            counts.append(layer.cumulative_length_linear)
    return bool(counts) and torch.stack(counts).tolist() == [length] * len(counts)


class LiteCache:
    """Bound retained packed bytes separately from M10 active page credits."""

    def __init__(self, capacity: int, revision: str) -> None:
        if type(capacity) is not int or capacity < 1 or not isinstance(revision, str) or not revision:
            raise ValueError("LiteCache requires a byte cap and deployment revision")
        self.capacity = capacity
        self.revision = revision
        self._entries: OrderedDict[bytes, _Snapshot] = OrderedDict()
        self.used = self.peak = self.evictions = self.rejected = self.invalid = 0
        self.hits = self.misses = self.skipped = self.published = 0
        self.restore_ns = self.publish_ns = 0

    def stats(self) -> dict[str, int]:
        return dict(prefix_entries=len(self._entries), prefix_bytes=self.used, prefix_peak_bytes=self.peak,
                    prefix_hits=self.hits, prefix_misses=self.misses, prefix_skipped_tokens=self.skipped,
                    prefix_published=self.published, prefix_evictions=self.evictions, prefix_invalid=self.invalid,
                    prefix_rejected=self.rejected, prefix_restore_ns=self.restore_ns, prefix_publish_ns=self.publish_ns)

    def clear(self) -> None:
        self._entries.clear()
        self.used = 0

    def publish(self, key: bytes, lease: Lease, cache: Any, logits: torch.Tensor, config: Any) -> None:
        from .qwen4_paged import logical_cache

        start = perf_counter_ns()
        try:
            if key in self._entries:
                return
            if (lease.partial_start is not None or lease.pool.caches.get(lease.slot) is not cache
                    or not _complete(cache, logits, config, lease.length)):
                self.rejected += 1
                return
            # Avoid gathering KV if even the logical KV alone cannot fit.
            if lease.length * lease.pool.page_bytes // lease.pool.page_size > self.capacity:
                self.rejected += 1
                return
            stream = BytesIO()
            codec = _Pack(stream, lease.pool.device)
            codec.dump((logical_cache(cache), logits))
            metadata = stream.getvalue()
            size = codec.size + len(metadata)
            if size > self.capacity:
                self.rejected += 1
                return
            while self.used + size > self.capacity:
                self.used -= self._entries.popitem(last=False)[1].size
                self.evictions += 1
            data = codec.materialize()
            digest = _digest(key, metadata, data)
            self._entries[key] = _Snapshot(_LAYOUT, metadata, data, digest, size)
            self.used += size
            self.peak = max(self.peak, self.used)
            self.published += 1
        except torch.OutOfMemoryError:
            # Cache admission must never consume the request's page credits.
            self.rejected += 1
        finally:
            self.publish_ns += perf_counter_ns() - start

    def restore(self, path: tuple[bytes, ...], lease: Lease, config: Any) -> tuple[Any, torch.Tensor] | None:
        from .qwen4_paged import receive_cache

        if lease.length or lease.partial_start is not None:
            raise ValueError("prefix restore requires an empty lease")
        start = perf_counter_ns()
        try:
            for depth in range(len(path), 0, -1):
                key = path[depth - 1]
                entry = self._entries.get(key)
                if entry is None:
                    continue
                length = depth * CHUNK
                data = entry.payload
                if entry.valid(key, lease.table.device):
                    # Only deserialize metadata generated in this runtime, after checking
                    # the entire entry. Nothing aliases a live lease until validated.
                    cache, logits = _Restore(entry.metadata, data).load()
                    if _complete(cache, logits, config, length):
                        _isolate_recurrent(cache)
                        logits = logits.clone()
                        cache = receive_cache(lease, config, cache, length)
                        if data.is_cuda:
                            torch.cuda.current_stream(data.device).synchronize()
                        self._entries.move_to_end(key)
                        self.hits += 1
                        self.skipped += length
                        return cache, logits
                self.used -= self._entries.pop(key).size
                self.invalid += 1
                break
            self.misses += 1
            return None
        finally:
            self.restore_ns += perf_counter_ns() - start
