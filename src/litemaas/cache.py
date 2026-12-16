"""Ownership of request-local KV allocations in a shared executor."""

from dataclasses import dataclass, replace
from threading import Lock
from typing import Literal
from uuid import uuid4

from transformers import Cache

from .paged_cache import PagedCache


@dataclass(frozen=True, slots=True)
class CacheRef:
    """An executor-local ownership handle. Sequence length lives in the cache."""

    request_id: str
    attempt_id: str
    cache_id: str
    executor_id: str
    executor_epoch: str
    owner: Literal["prefill", "decode"]
    version: int


@dataclass(slots=True)
class _Allocation:
    ref: CacheRef
    cache: Cache
    transfer_id: str | None = None


@dataclass(frozen=True, slots=True)
class _Transfer:
    source: CacheRef
    destination: CacheRef


class CacheManager:
    """Move ownership metadata without copying or changing the KV allocation.

    The executor serializes access to the mutable caches returned by get().
    The lock makes authorization and registry transitions atomic.
    """

    def __init__(self, executor_id: str) -> None:
        self._executor_id = executor_id
        self._epoch = uuid4().hex
        self._entries: dict[str, _Allocation] = {}
        self._transfers: dict[str, _Transfer] = {}
        self._lock = Lock()

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def store(self, request_id: str, attempt_id: str, cache: Cache) -> CacheRef:
        ref = CacheRef(
            request_id, attempt_id, uuid4().hex, self._executor_id, self._epoch, "prefill", 0
        )
        with self._lock:
            self._entries[ref.cache_id] = _Allocation(ref, cache)
        return ref

    def get(self, ref: CacheRef, *, owner: str) -> Cache:
        with self._lock:
            entry = self._check(ref)
            if entry.ref.owner != owner:
                raise ValueError("cache owner does not match the requested stage")
            return entry.cache

    def handoff(self, ref: CacheRef, *, transfer_id: str) -> CacheRef:
        if not transfer_id:
            raise ValueError("transfer ID must not be empty")
        with self._lock:
            previous = self._transfers.get(transfer_id)
            if previous is not None:
                if previous.source != ref:
                    raise ValueError("transfer ID is already bound to a different source")
                return previous.destination

            entry = self._check(ref)
            if ref.owner != "prefill":
                raise ValueError("only a prefill cache can be handed off")
            destination = replace(ref, owner="decode", version=ref.version + 1)
            self._transfers[transfer_id] = _Transfer(ref, destination)
            entry.ref = destination
            entry.transfer_id = transfer_id
            return destination

    def release(self, ref: CacheRef) -> None:
        with self._lock:
            entry = self._check(ref)
            if isinstance(entry.cache, PagedCache):
                entry.cache.close()
            del self._entries[ref.cache_id]
            if entry.transfer_id is not None:
                del self._transfers[entry.transfer_id]

    def _check(self, ref: CacheRef) -> _Allocation:
        entry = self._entries.get(ref.cache_id)
        if entry is None or entry.ref != ref:
            raise ValueError("stale, foreign, or released cache reference")
        return entry
