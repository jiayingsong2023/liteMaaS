"""Lease-based executor discovery owned by the controller's event loop."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import monotonic


@dataclass(frozen=True, slots=True)
class ExecutorDescriptor:
    executor_id: str
    epoch: str
    endpoint: str
    model_revision: str
    role: str = "hybrid"


@dataclass(slots=True)
class _Lease:
    descriptor: ExecutorDescriptor
    expires_at: float


class RegistryFull(RuntimeError):
    """All registration slots are occupied by live executors."""


class Registry:
    """Call all methods on the owning event loop. Lease times are controller-local."""

    def __init__(
        self,
        lease_seconds: float = 30.0,
        *,
        max_entries: int = 128,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be finite and positive")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._lease_seconds = lease_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._leases: dict[str, _Lease] = {}

    def register(self, descriptor: ExecutorDescriptor) -> None:
        if not all((descriptor.executor_id, descriptor.epoch, descriptor.endpoint, descriptor.model_revision)):
            raise ValueError("executor ID, epoch, endpoint and model revision are required")
        if descriptor.role not in {"hybrid", "prefill", "decode"}:
            raise ValueError("unknown executor role")

        now = self._clock()
        if descriptor.executor_id not in self._leases and len(self._leases) >= self._max_entries:
            self._leases = {
                key: lease for key, lease in self._leases.items() if lease.expires_at > now
            }
            if len(self._leases) >= self._max_entries:
                raise RegistryFull("executor registry is full")
        self._leases[descriptor.executor_id] = _Lease(descriptor, now + self._lease_seconds)

    def _live_lease(self, executor_id: str, now: float) -> _Lease | None:
        lease = self._leases.get(executor_id)
        if lease is not None and lease.expires_at <= now:
            del self._leases[executor_id]
            return None
        return lease

    def heartbeat(self, executor_id: str, epoch: str) -> bool:
        now = self._clock()
        lease = self._live_lease(executor_id, now)
        if lease is None or lease.descriptor.epoch != epoch:
            return False
        lease.expires_at = now + self._lease_seconds
        return True

    def resolve(self, executor_id: str) -> ExecutorDescriptor | None:
        lease = self._live_lease(executor_id, self._clock())
        return lease.descriptor if lease is not None else None
