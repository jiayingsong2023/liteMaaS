"""Single-stream Qwen4 page leases with immutable prefix pins and private appends."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from . import CapacityError


@dataclass(frozen=True, slots=True)
class Layout:
    layers: tuple[int, ...]
    heads: int
    dim: int
    gdn_bytes: int
    index_bytes: int

    @classmethod
    def from_config(cls, cfg: Any, context: int) -> Layout:
        qsa = tuple(i for i, kind in enumerate(cfg.layer_types) if kind == "indexed_attention")
        if not qsa or any(kind not in ("indexed_attention", "linear_attention") for kind in cfg.layer_types):
            raise ValueError("unsupported Qwen4 layer layout")
        linear = len(cfg.layer_types) - len(qsa)
        width = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        recurrent = 4 * cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
        ple_span = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        ple = len(cfg.ple_layer_ids) * (ple_span * cfg.hidden_size * cfg.hc_count * 2 + (cfg.ngram_size - 1) * 8)
        gdn = linear * (recurrent + width * cfg.linear_conv_kernel_dim * 2 + 8) + ple
        groups = (context + cfg.indexer_compress_ratio - 1) // cfg.indexer_compress_ratio
        # BF16 Prefill + FP32 Decode indices and two BF16 tail buffers.
        rotary = int(cfg.head_dim * (cfg.rope_parameters or {}).get("partial_rotary_factor", 1.0))
        tail = cfg.indexer_compress_ratio * (cfg.indexer_head_dim + 2 * rotary)
        index = len(qsa) * (groups * cfg.indexer_head_dim * 6 + 4 * tail)
        return cls(qsa, cfg.num_key_value_heads, cfg.head_dim, gdn, index)


@dataclass(frozen=True, slots=True, eq=False)
class PagePin:
    """Identity capability. The issuing pool holds it live until unpin()."""

    pages: tuple[int, ...]
    length: int


@dataclass(slots=True, weakref_slot=True)
class Lease:
    pool: Qwen4Memory
    slot: int
    limit: int
    reserved: int
    pages: list[int] = field(default_factory=list)
    length: int = 0
    append_rows: torch.Tensor | None = None
    partial_start: int | None = None
    reclaim: Callable[[], bool] | None = None

    def _live(self) -> None:
        if self.pool.active.get(self.slot) is not self:
            raise ValueError("expired page lease")

    @property
    def full_pages(self) -> tuple[int, ...]:
        """Borrow complete pages in logical order, valid only while this lease is held."""
        self._live()
        committed = self.length if self.partial_start is None else self.partial_start
        return tuple(self.pages[:committed // self.pool.page_size])

    @property
    def table(self) -> torch.Tensor:
        self._live()
        return self.pool.tables[self.slot]

    def pin(self) -> PagePin:
        self._live()
        if self.partial_start is not None or not self.length:
            raise ValueError("expected a committed prefix")
        pin = PagePin(tuple(self.pages), self.length)
        pool = self.pool
        pool.pins.add(pin)
        for page in pin.pages:
            pool.refs[page] += 1
            pool.pin_refs[page] += 1
            if pool.pin_refs[page] == 1:
                pool.pinned_pages += 1
        return pin

    def attach(self, pin: PagePin) -> None:
        """Acquire separate request references without writing any KV."""
        self._live()
        pool = self.pool
        if self.length or self.pages or pin not in pool.pins or pin.length > self.limit:
            raise ValueError("incompatible or expired page pin")
        pages = list(pin.pages)
        self.table[:len(pages)].copy_(torch.tensor(pages, dtype=torch.int32))
        for page in pages:
            pool.refs[page] += 1
        self.pages = pages
        self.length = pin.length
        pool.peak_tail = max(pool.peak_tail, pool.tail_tokens())

    def grow(self, end: int) -> None:
        self._live()
        pool = self.pool
        if not self.length <= end <= self.limit:
            raise ValueError("invalid page growth")
        if self.length == end:
            return
        tail = self.length % pool.page_size
        # A cache eviction can turn the last partial page private, even if
        # no free page was produced. Re-evaluate before taking a COW credit.
        while True:
            cow = bool(tail and pool.refs[self.pages[-1]] > 1)
            start = len(self.pages) - int(cow)
            needed = pool.blocks(end) - start
            if needed <= len(pool.free):
                break
            if not self.reclaim or not self.reclaim():
                pool.failures += 1
                raise CapacityError("insufficient pages for private append")
        if needed:
            fresh: list[int] = []
            try:
                for _ in range(needed):
                    fresh.append(pool.free.popleft())
                if cow:
                    old = self.pages[-1]
                    src, dst = old * pool.page_size, fresh[0] * pool.page_size
                    # [K/V, batch, heads, physical rows, dim]. Copy only
                    # committed rows, in every layer, before remapping.
                    for arena in pool.kv.values():
                        arena.narrow(3, dst, tail).copy_(arena.narrow(3, src, tail))
                # Keep the captured table address stable for Graph replay.
                self.table[start:start + needed].copy_(torch.tensor(fresh, dtype=torch.int32))
                self.pages[start:] = fresh
            except BaseException:
                pool.free.extendleft(reversed(fresh))
                pool.failures += 1
                raise
            for page in fresh:
                pool.refs[page] = 1
            if cow:
                pool._drop(old)
                pool.cow_pages += 1
                pool.cow_tokens += tail
            pool.peak_pages = max(pool.peak_pages, pool.capacity - len(pool.free))
        self.length = end
        pool.peak_tail = max(pool.peak_tail, pool.tail_tokens())

    def rows(self, start: int, stop: int) -> torch.Tensor:
        self._live()
        if not 0 <= start <= stop <= self.length:
            raise ValueError("access outside allocated page range")
        offsets = torch.arange(start, stop, device=self.pool.device)
        block = self.pool.page_size
        return self.table.index_select(0, offsets // block).long() * block + offsets % block

    @torch.inference_mode()
    def release(self, *, failed: bool = False) -> None:
        self._live()
        pool = self.pool
        if pool.device.type == "cuda":
            # Never expose pages to the next occupant before the final use.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(pool.device))
            event.synchronize()
        self.table.fill_(-1)
        if failed:
            pool.caches.pop(self.slot, None)
        for page in self.pages:
            pool._drop(page)
        self.reclaim = None
        pool.reserved -= self.reserved
        del pool.active[self.slot]
        pool.slots.append(self.slot)


class Qwen4Memory:
    """Reserve admission credits first, assign physical pages only as tokens arrive.

    The byte cap covers the fixed KV arena, tables and per-slot allowances.
    Model parameters, framework allocator overhead and external users are separate.
    """

    def __init__(
        self, layout: Layout, device: torch.device, context: int, max_active: int, token_budget: int,
        *, page_size: int = 16, workspace_bytes: int = 512 << 20, budget_bytes: int | None = None,
    ) -> None:
        if (min(context, max_active, token_budget, page_size, layout.heads, layout.dim) < 1
                or page_size & (page_size - 1) or workspace_bytes < 0 or not layout.layers):
            raise ValueError("invalid page pool layout")
        self.layout, self.device, self.context = layout, device, context
        self.page_size, self.workspace_bytes = page_size, workspace_bytes
        self.page_bytes = len(layout.layers) * 2 * layout.heads * layout.dim * page_size * 2
        table_size = self.blocks(context)
        # Each slot owns one int32 table and one int64 position for Graph replay.
        self.fixed_bytes = max_active * (layout.gdn_bytes + layout.index_bytes + workspace_bytes + 4 * table_size + 8)
        # Round tail allowance independently for each request.
        capacity = min(max_active * table_size, self.blocks(token_budget) + max_active - 1)
        if budget_bytes is not None:
            capacity = min(capacity, (budget_bytes - self.fixed_bytes) // self.page_bytes)
        if capacity < 1:
            raise CapacityError("no room for KV after state, workspace and page tables")
        if capacity * page_size * layout.heads * layout.dim >= 2**31:
            raise ValueError("KV arena exceeds supported indexing range")
        self.capacity = capacity
        self.tables = torch.full((max_active, table_size), -1, dtype=torch.int32, device=device)
        self.positions = torch.empty((max_active, 1), dtype=torch.long, device=device)
        # Same physical page number across every attention layer. Interleave
        # even and odd pages so tests and production both exercise nonidentity.
        self.free = deque(range(0, capacity, 2))
        self.free.extend(range(1, capacity, 2))
        self.refs = [0] * capacity
        self.pin_refs = [0] * capacity
        self.pins: set[PagePin] = set()
        self.pinned_pages = self.cow_pages = self.cow_tokens = 0
        self.slots = list(reversed(range(max_active)))
        self.active: dict[int, Lease] = {}
        self.caches: dict[int, Any] = {}
        self.reserved = self.peak_pages = self.peak_tail = self.failures = 0
        self.kv = {
            i: torch.empty((2, 1, layout.heads, capacity * page_size, layout.dim),
                           device=device, dtype=torch.bfloat16)
            for i in layout.layers
        }

    def blocks(self, tokens: int) -> int:
        return (tokens + self.page_size - 1) // self.page_size

    def _drop(self, page: int) -> None:
        self.refs[page] -= 1
        if self.refs[page] == 0:
            self.free.append(page)

    def unpin(self, pin: PagePin) -> None:
        if pin not in self.pins:
            raise ValueError("foreign or expired page pin")
        self.pins.remove(pin)
        for page in pin.pages:
            self.pin_refs[page] -= 1
            if self.pin_refs[page] == 0:
                self.pinned_pages -= 1
            self._drop(page)

    def reserve(self, limit: int) -> Lease:
        if not 0 < limit <= self.context:
            raise ValueError("invalid reservation length")
        blocks = self.blocks(limit)
        if not self.slots or self.reserved + blocks > self.capacity:
            self.failures += 1
            raise CapacityError("page or state-slot reservation exceeded")
        lease = Lease(self, self.slots.pop(), limit, blocks)
        self.active[lease.slot] = lease
        self.reserved += blocks
        return lease

    def tail_tokens(self) -> int:
        return sum(len(lease.pages) * self.page_size - lease.length for lease in self.active.values())

    def stats(self) -> dict[str, int]:
        free = set(self.free)
        live = [p for lease in self.active.values() for p in lease.pages]
        unique = len(set(live))
        return dict(
            pinned_pages=self.pinned_pages, pinned_bytes=self.pinned_pages * self.page_bytes,
            page_pins=len(self.pins), active_physical_pages=unique, saved_active_pages=len(live) - unique,
            cow_pages=self.cow_pages, cow_tokens=self.cow_tokens,
            page_size=self.page_size, page_bytes=self.page_bytes, total_pages=self.capacity,
            reserved_pages=self.reserved, free_pages=len(self.free), peak_pages=self.peak_pages,
            assigned_pages=self.capacity - len(self.free), tail_tokens=self.tail_tokens(),
            peak_tail_tokens=self.peak_tail, page_failures=self.failures,
            peak_tail_bytes=self.peak_tail * (self.page_bytes // self.page_size),
            free_runs=sum(page - 1 not in free for page in free),
            kv_arena_bytes=self.page_bytes * self.capacity, state_slots=len(self.active),
            gdn_bytes_per_slot=self.layout.gdn_bytes, qsa_index_bytes_per_slot=self.layout.index_bytes,
            workspace_budget_per_slot=self.workspace_bytes, fixed_budget_bytes=self.fixed_bytes,
            managed_budget_bytes=self.fixed_bytes + self.capacity * self.page_bytes,
        )
