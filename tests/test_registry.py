from dataclasses import replace
from unittest.mock import Mock

import pytest

from mini_pd_engine.remote.registry import ExecutorDescriptor, Registry, RegistryFull


WORKER = ExecutorDescriptor("worker", "boot-1", "localhost:50051", "revision")


def test_renewal_deadline_and_late_heartbeat() -> None:
    clock = Mock(return_value=50.0)
    registry = Registry(10.0, clock=clock)
    registry.register(WORKER)
    clock.return_value = 59.0
    assert registry.heartbeat("worker", "boot-1")
    clock.return_value = 68.0
    assert registry.resolve("worker") == WORKER
    clock.return_value = 69.0
    assert not registry.heartbeat("worker", "boot-1")
    assert registry.resolve("worker") is None
    assert not registry.heartbeat("unknown", "boot-1")
    registry.register(WORKER)
    assert registry.resolve("worker") == WORKER


def test_restart_replaces_epoch_in_place_and_old_heartbeat_cannot_extend_it() -> None:
    clock = Mock(return_value=0.0)
    registry = Registry(10.0, max_entries=1, clock=clock)
    registry.register(WORKER)
    replacement = replace(WORKER, epoch="boot-2", endpoint="localhost:50052")
    clock.return_value = 1.0
    registry.register(replacement)
    clock.return_value = 9.0
    assert not registry.heartbeat("worker", "boot-1")
    assert registry.resolve("worker") == replacement
    clock.return_value = 11.0
    assert registry.resolve("worker") is None


def test_capacity_reclaims_expired_entries_without_lookup() -> None:
    clock = Mock(return_value=0.0)
    registry = Registry(2.0, max_entries=2, clock=clock)
    another = replace(WORKER, executor_id="another")
    new = replace(WORKER, executor_id="new")
    registry.register(WORKER)
    clock.return_value = 1.0
    registry.register(another)
    with pytest.raises(RegistryFull):
        registry.register(new)
    clock.return_value = 2.0
    registry.register(new)
    assert registry.resolve("worker") is None
    assert registry.resolve("another") == another
    assert registry.resolve("new") == new


@pytest.mark.parametrize("lease", [0, -1, float("inf"), float("nan")])
def test_invalid_lease_duration(lease: float) -> None:
    with pytest.raises(ValueError):
        Registry(lease_seconds=lease)


def test_reject_invalid_configuration_and_descriptor() -> None:
    with pytest.raises(ValueError):
        Registry(max_entries=0)
    registry = Registry()
    for descriptor in [replace(WORKER, endpoint=""), replace(WORKER, role="unknown")]:
        with pytest.raises(ValueError):
            registry.register(descriptor)
    assert registry.resolve("worker") is None
