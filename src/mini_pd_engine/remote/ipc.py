"""Owner-thread lifecycle for dedicated resident HIP IPC KV slabs."""

from collections.abc import Callable
import logging
from dataclasses import dataclass
from math import prod

import torch

from ..executor import CapacityError, KVLayout
from ..hip_ipc import HipIpcSlab
from ..paged_cache import BlockPool, PagedCache


@dataclass(eq=False)
class Lease:
    slab: HipIpcSlab
    pool: BlockPool
    awaiting_peer: bool = False
    locally_closed: bool = False


class ResidentSlabs:
    def __init__(self, layout: KVLayout, block_size: int, device: torch.device, budget: int) -> None:
        if not torch.version.hip or device.type != "cuda" or layout.dtype != torch.bfloat16:
            raise ValueError("HIP IPC requires a ROCm BF16 executor")
        self.layout = layout
        self.block_size = block_size
        self.device = device
        self.budget = budget
        self.leases: dict[BlockPool, Lease] = {}
        self.bytes = 0
        self.poisoned = False

    def externally_held_bytes(self) -> int:
        return sum(lease.slab.nbytes for lease in self.leases.values() if lease.locally_closed)

    def _allocate(self, total: int, handle: bytes | None) -> Lease:
        layout = self.layout
        pages = (total + self.block_size - 1) // self.block_size
        shape = (layout.num_layers, 2, layout.num_key_value_heads, pages, self.block_size, layout.head_dim)
        size = 2 * prod(shape)
        if self.poisoned or self.bytes + size > self.budget:
            raise CapacityError("HIP IPC slab capacity unavailable")
        slab = HipIpcSlab(shape, self.device, handle=handle)
        try:
            pool = BlockPool(
                capacity=pages, block_size=self.block_size, num_layers=layout.num_layers,
                num_kv_heads=layout.num_key_value_heads, head_dim=layout.head_dim,
                dtype=layout.dtype, device=self.device, storage=slab.tensor(),
            )
        except BaseException:
            slab.close()
            raise
        lease = self.leases[pool] = Lease(slab, pool)
        self.bytes += slab.nbytes
        return lease

    def prefill(self, total: int) -> PagedCache:
        lease = self._allocate(total, None)
        return PagedCache(lease.pool, total, on_close=lambda: self._close_view(lease))

    def adopt(self, total: int, prefix: int, handle: bytes, closed: Callable[[], None]) -> PagedCache:
        lease = self._allocate(total, handle)
        try:
            return PagedCache.adopt_prefix(
                lease.pool, total, prefix, on_close=lambda: self._close_view(lease, closed),
            )
        except BaseException:
            self._close_view(lease, closed)
            raise

    def publish(self, cache: PagedCache) -> tuple[Lease, bytes]:
        lease = self.leases[cache.pool]
        if self.poisoned or lease.awaiting_peer or lease.locally_closed:
            raise RuntimeError("HIP IPC slab is unavailable for publication")
        handle = lease.slab.export_handle()
        lease.awaiting_peer = True
        return lease, handle

    def acknowledge(self, lease: Lease) -> None:
        if not lease.awaiting_peer:
            return
        lease.awaiting_peer = False
        if lease.locally_closed:
            self._free(lease)

    def _close_view(self, lease: Lease, closed: Callable[[], None] | None = None) -> None:
        if lease.locally_closed:
            return
        lease.pool.detach_storage()
        lease.locally_closed = True
        if not lease.awaiting_peer and self._free(lease) and closed is not None:
            closed()

    def _free(self, lease: Lease) -> bool:
        try:
            lease.slab.close()
        except RuntimeError:
            # Keep uncertain memory charged and never attest to a failed close.
            self.poisoned = True
            logging.exception("HIP IPC slab could not close")
            return False
        self.bytes -= lease.slab.nbytes
        del self.leases[lease.pool]
        return True
