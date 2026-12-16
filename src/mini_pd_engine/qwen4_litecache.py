"""Runtime-local LiteCache. Copy full snapshots or pin read-only Qwen4 KV pages.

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
from typing import Any, Literal

import torch

from .qwen4_connector import _Pack, _Restore, _isolate_recurrent
from .qwen4_memory import Lease, PagePin, Qwen4Memory

CHUNK = 2048
_LAYOUT = 1


@dataclass(frozen=True, slots=True)
class _Snapshot:
    version: int
    metadata: bytes
    payload: torch.Tensor
    digest: bytes
    size: int
    recurrent_bytes: int

    def valid(self, key: bytes, device: torch.device, kv_hash: bytes) -> bool:
        data = self.payload
        return (self.version == _LAYOUT and isinstance(self.metadata, bytes)
                and isinstance(data, torch.Tensor) and data.device == device
                and data.dtype == torch.uint8 and data.ndim == 1 and data.is_contiguous()
                and self.size == data.nbytes + len(self.metadata)
                and self.digest == _digest(key, self.metadata, data, kv_hash))

    def unpack(self, key: bytes, lease: Lease, length: int, config: Any,
               pin: PagePin | None) -> tuple[Any, torch.Tensor] | None:
        if pin is not None and (pin.length != length or pin not in lease.pool.pins):
            return None
        kv_hash = _kv_digest(lease.pool, pin.pages, pin.length) if pin else b""
        if not self.valid(key, lease.table.device, kv_hash):
            return None
        # Unpack trusted runtime metadata only after validating the entire entry.
        cache, logits = _Restore(self.metadata, self.payload).load()
        if not _complete(cache, logits, config, length, external_kv=pin is not None):
            return None
        _isolate_recurrent(cache)
        return cache, logits.clone()


def prefix_keys(tenant: str, prompt: tuple[int, ...], revision: str) -> tuple[bytes, ...]:
    """A trie path represented by chained hashes of fixed-width token IDs."""
    parent = sha256(sha256(tenant.encode()).digest() + revision.encode()).digest()
    path = []
    for start in range(0, len(prompt) - CHUNK + 1, CHUNK):
        parent = sha256(parent + pack(f"<{CHUNK}I", *prompt[start:start + CHUNK])).digest()
        path.append(parent)
    return tuple(path)


def _kv_digest(pool: Qwen4Memory, pages: tuple[int, ...], length: int) -> bytes:
    """Cover committed KV only. Limit staging to one layer and 2048 rows."""
    checksum = sha256(pack("<I", length))
    table = torch.tensor(pages, device=pool.device, dtype=torch.long)
    offsets = torch.arange(length, device=pool.device)
    rows = table.index_select(0, offsets // pool.page_size) * pool.page_size + offsets % pool.page_size
    for arena in pool.kv.values():
        for part in rows.split(CHUNK):
            checksum.update(arena.index_select(3, part).view(torch.uint8).cpu().numpy())
    return checksum.digest()


def _digest(key: bytes, metadata: bytes, payload: torch.Tensor, kv_hash: bytes) -> bytes:
    # Also fences the producing stream before publication. Bound CPU staging.
    checksum = sha256(key)
    checksum.update(kv_hash)
    checksum.update(metadata)
    for part in payload.split(8 << 20):
        checksum.update(part.cpu().numpy())
    return checksum.digest()


def _complete(cache: Any, logits: torch.Tensor, config: Any, length: int, *, external_kv: bool = False) -> bool:
    if (len(cache.layers) != len(config.layer_types) or logits.shape != (1, 1, config.vocab_size)
            or not length or length % CHUNK):
        return False
    counts = []
    for i, layer in enumerate(cache.layers):
        if config.layer_types[i] == "indexed_attention":
            pooled = layer.compressed_states.get("indexer")
            if external_kv:
                if layer.keys is not None or layer.values is not None:
                    return False
            elif layer.keys is None or layer.values is None or layer.get_seq_length() != length:
                return False
            if (pooled is None or pooled.shape[1] != length // config.indexer_compress_ratio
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
    """Charge metadata, packed state and each distinct pinned KV page once."""

    def __init__(self, capacity: int, revision: str, *, pool: Qwen4Memory | None = None,
                 checkpoint_tokens: int = CHUNK, policy: Literal["lru", "slru"] = "lru") -> None:
        if type(capacity) is not int or capacity < 1 or not isinstance(revision, str) or not revision:
            raise ValueError("LiteCache requires a byte cap and deployment revision")
        if type(checkpoint_tokens) is not int or checkpoint_tokens < CHUNK or checkpoint_tokens % CHUNK:
            raise ValueError("checkpoint interval must be a positive multiple of 2048 tokens")
        if policy not in ("lru", "slru"):
            raise ValueError("unknown LiteCache eviction policy")
        self.capacity = capacity
        self.revision = revision
        self.pool = pool
        self.checkpoint_tokens = checkpoint_tokens
        self.policy = policy
        self._hot: OrderedDict[bytes, None] = OrderedDict()
        self.recurrent_bytes = self.omitted = self.duplicates = 0
        self.promotions = self.demotions = self.hot_hits = self.hot_evictions = 0
        self.page_evictions = self.byte_evictions = 0
        # Capabilities stay separate from the serialized snapshot metadata.
        self._pins: dict[bytes, PagePin] = {}
        self._entries: OrderedDict[bytes, _Snapshot] = OrderedDict()
        self.packed = self.peak = self.evictions = self.rejected = self.invalid = 0
        self.hits = self.misses = self.skipped = self.published = 0
        self.restore_ns = self.publish_ns = 0

    @property
    def used(self) -> int:
        return self.packed + (self.pool.pinned_pages * self.pool.page_bytes if self.pool else 0)

    def stats(self) -> dict[str, int]:
        return dict(prefix_entries=len(self._entries), prefix_bytes=self.used, prefix_peak_bytes=self.peak,
                    prefix_packed_bytes=self.packed,
                    prefix_recurrent_bytes=self.recurrent_bytes, prefix_omitted=self.omitted,
                    prefix_duplicates=self.duplicates, prefix_hot_entries=len(self._hot),
                    prefix_hot_bytes=self._protected_bytes(), prefix_hot_hits=self.hot_hits,
                    prefix_promotions=self.promotions, prefix_demotions=self.demotions,
                    prefix_hot_evictions=self.hot_evictions, prefix_page_evictions=self.page_evictions,
                    prefix_byte_evictions=self.byte_evictions,
                    prefix_hits=self.hits, prefix_misses=self.misses, prefix_skipped_tokens=self.skipped,
                    prefix_published=self.published, prefix_evictions=self.evictions, prefix_invalid=self.invalid,
                    prefix_rejected=self.rejected, prefix_restore_ns=self.restore_ns, prefix_publish_ns=self.publish_ns)

    def _protected_bytes(self) -> int:
        total = sum(self._entries[k].size for k in self._hot)
        if self.pool is not None and self._hot:
            pages = {p for k in self._hot for p in self._pins[k].pages}
            total += len(pages) * self.pool.page_bytes
        return total

    def _touch(self, key: bytes) -> None:
        """Only a validated restore earns protection. Bound it to half the byte cap."""
        self._entries.move_to_end(key)
        if self.policy == "lru":
            return
        if key in self._hot:
            self._hot.move_to_end(key)
            self.hot_hits += 1
            return
        size = self._entries[key].size
        if self.pool is not None:
            size += len(self._pins[key].pages) * self.pool.page_bytes
        if size > self.capacity // 2:
            return
        self._hot[key] = None
        self.promotions += 1
        while self._protected_bytes() > self.capacity // 2:
            self._hot.popitem(last=False)
            self.demotions += 1

    def _remove(self, key: bytes) -> None:
        entry = self._entries.pop(key)
        self.packed -= entry.size
        self.recurrent_bytes -= entry.recurrent_bytes
        self._hot.pop(key, None)
        if self.pool is not None:
            self.pool.unpin(self._pins.pop(key))

    def _victim(self, page_pressure: bool) -> bytes:
        if self.policy == "lru":
            return next(iter(self._entries))
        cold = [k for k in self._entries if k not in self._hot]
        order = cold + list(self._hot)
        pool = self.pool
        if page_pressure and pool is not None:
            # A parent may own no page exclusively. Dropping it frees packed
            # bytes but cannot satisfy an arena allocation. Prefer a leaf.
            for key in order:
                if any(pool.refs[p] == 1 for p in self._pins[key].pages):
                    return key
            # Releasing all pins on a cache-only page also makes progress.
            for key in order:
                if any(pool.refs[p] == pool.pin_refs[p] for p in self._pins[key].pages):
                    return key
        # All pages may be live. Unpinning can still make a COW tail private.
        return order[0]

    def evict_one(self, *, page_pressure: bool = True) -> bool:
        if not self._entries:
            return False
        key = self._victim(page_pressure)
        self.hot_evictions += int(key in self._hot)
        self._remove(key)
        self.page_evictions += int(page_pressure)
        self.byte_evictions += int(not page_pressure)
        self.evictions += 1
        return True

    def clear(self) -> None:
        while self._entries:
            self._remove(next(iter(self._entries)))

    def publish(self, key: bytes, lease: Lease, cache: Any, logits: torch.Tensor, config: Any,
                *, last_boundary: bool = False) -> None:
        from .qwen4_paged import logical_cache

        start = perf_counter_ns()
        try:
            pool = self.pool
            if pool is not None and lease.pool is not pool:
                raise ValueError("foreign page pool")
            if key in self._entries:
                self.duplicates += 1
                return
            # Absolute positions preserve checkpoint alignment after a partial hit.
            # Never skip the bootstrap block or last complete block of a prompt.
            if lease.length != CHUNK and not last_boundary and lease.length % self.checkpoint_tokens:
                self.omitted += 1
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
            codec.dump((logical_cache(cache, include_kv=pool is None), logits))
            metadata = stream.getvalue()
            size = codec.size + len(metadata)
            pages = tuple(lease.pages) if pool else ()
            if size + len(pages) * lease.pool.page_bytes > self.capacity:
                self.rejected += 1
                return
            while True:
                # An eviction may drop the last pin for part of this same prefix.
                extra = sum(pool.pin_refs[p] == 0 for p in pages) * pool.page_bytes if pool else 0
                if self.used + size + extra <= self.capacity:
                    break
                if not self.evict_one(page_pressure=False):
                    self.rejected += 1
                    return
            data = codec.materialize()
            kv_hash = _kv_digest(pool, pages, lease.length) if pool else b""
            digest = _digest(key, metadata, data, kv_hash)
            recurrent = sum(t.nbytes for layer in cache.layers
                            for t in getattr(layer, "recurrent_states", {}).values() if t is not None)
            entry = _Snapshot(_LAYOUT, metadata, data, digest, size, recurrent)
            pin = lease.pin() if pool else None
            try:
                if pin is not None:
                    self._pins[key] = pin
                self._entries[key] = entry
            except BaseException:
                if pin is not None:
                    self._pins.pop(key, None)
                    lease.pool.unpin(pin)
                raise
            self.packed += size
            self.recurrent_bytes += recurrent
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
        if self.pool is not None and self.pool is not lease.pool:
            raise ValueError("foreign page pool")
        start = perf_counter_ns()
        try:
            for depth in range(len(path), 0, -1):
                key = path[depth - 1]
                entry = self._entries.get(key)
                if entry is None:
                    continue
                length = depth * CHUNK
                pin = self._pins.get(key)
                try:
                    restored = entry.unpack(key, lease, length, config, pin)
                except torch.OutOfMemoryError:
                    # No lease mutation yet. Drop the entry and recompute.
                    self._remove(key)
                    self.evictions += 1
                    break
                if restored is None:
                    self._remove(key)
                    self.invalid += 1
                    break
                cache, logits = restored
                cache = receive_cache(lease, config, cache, length, pin=pin)
                if entry.payload.is_cuda:
                    torch.cuda.current_stream(entry.payload.device).synchronize()
                self._touch(key)
                self.hits += 1
                self.skipped += length
                return cache, logits
            self.misses += 1
            return None
        finally:
            self.restore_ns += perf_counter_ns() - start
