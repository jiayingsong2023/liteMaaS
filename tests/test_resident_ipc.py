import asyncio
from collections.abc import Iterator
from math import prod

import pytest
import torch

from mini_pd_engine import CapacityError
from mini_pd_engine.executor import KVLayout
from mini_pd_engine.remote import ipc
from mini_pd_engine.remote.service import ExecutorService
from mini_pd_engine.remote.transfer import TransferService, loopback


class Slab:
    shared: dict[bytes, torch.Tensor] = {}
    fail_close = False

    def __init__(self, shape: tuple[int, ...], device: torch.device, *, handle: bytes | None = None) -> None:
        self.nbytes = 2 * prod(shape)
        self._imported = handle is not None
        self.handle = handle or id(self).to_bytes(64, "little")
        self._storage = self.shared[handle] if handle is not None else torch.zeros(shape, dtype=torch.bfloat16)
        self.closed = False

    def tensor(self) -> torch.Tensor:
        return self._storage

    def export_handle(self) -> bytes:
        self.shared[self.handle] = self._storage
        return self.handle

    def close(self) -> None:
        if self.fail_close:
            raise RuntimeError("close failed")
        self.closed = True
        if not self._imported:
            self.shared.pop(self.handle, None)


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[ipc.ResidentSlabs, ipc.ResidentSlabs]]:
    monkeypatch.setattr(torch.version, "hip", "fake")
    monkeypatch.setattr(ipc, "HipIpcSlab", Slab)
    device = torch.device("cuda", 0)
    layout = KVLayout(1, 1, 2, torch.bfloat16)
    exporter, importer = (ipc.ResidentSlabs(layout, 4, device, 128) for _ in range(2))
    # Keep HIP tensors on CPU in this lifecycle test.
    exporter.device = importer.device = torch.device("cpu")
    yield exporter, importer
    Slab.shared.clear()


@pytest.mark.parametrize("source_first", [True, False])
def test_release_needs_local_close_and_bound_peer_ack(
    workers: tuple[ipc.ResidentSlabs, ipc.ResidentSlabs], source_first: bool,
) -> None:
    exporter, importer = workers
    a = exporter.prefill(8)
    b = exporter.prefill(8)
    av, ah = exporter.publish(a)
    bv, bh = exporter.publish(b)
    assert ah != bh
    assert exporter.bytes == 128
    assert av.slab.nbytes == bv.slab.nbytes == 64
    adopted = importer.adopt(8, 3, ah, lambda: exporter.acknowledge(av))
    marker = torch.full((1, 1, 1, 2), 3, dtype=torch.bfloat16)
    adopted.append_layer(0, marker, marker)
    assert Slab.shared[ah][0, 0, 0, 0, 3].tolist() == [3.0, 3.0]
    assert not Slab.shared[bh].any()
    if source_first:
        a.close()
        assert exporter.externally_held_bytes() == 64
        with pytest.raises(CapacityError):
            exporter.prefill(4)
        adopted.close()
    else:
        adopted.close()
        assert exporter.bytes == 128
        a.close()
    assert exporter.bytes == 64 and importer.bytes == 0
    exporter.acknowledge(av)
    assert exporter.bytes == 64
    assert ah not in Slab.shared and bh in Slab.shared
    exporter.acknowledge(bv)
    b.close()
    assert exporter.bytes == importer.bytes == 0


def test_failed_mapping_close_never_acknowledges(
    workers: tuple[ipc.ResidentSlabs, ipc.ResidentSlabs], monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter, importer = workers
    source = exporter.prefill(8)
    lease, handle = exporter.publish(source)
    target = importer.adopt(8, 4, handle, lambda: exporter.acknowledge(lease))
    source.close()
    monkeypatch.setattr(Slab, "fail_close", True)
    target.close()
    assert importer.poisoned and importer.bytes == 64
    assert lease.awaiting_peer and exporter.externally_held_bytes() == 64
    assert handle in Slab.shared
    with pytest.raises(CapacityError):
        importer.adopt(8, 4, handle, lambda: None)


def test_transfer_shutdown_closes_an_accepted_socket_before_waiting_for_listener() -> None:
    def unused_loader() -> None:
        raise AssertionError("listener shutdown test does not load a model")

    async def verify() -> None:
        executor = ExecutorService(unused_loader, "fixture", 8, role="decode", cache_budget_bytes=1024)
        service = TransferService(executor)
        await service.start("127.0.0.1:0")
        reader, writer = await asyncio.open_connection(*loopback(service.address))
        try:
            async with asyncio.timeout(1):
                while not service.connections:
                    await asyncio.sleep(0)
                await service.close()
                assert await reader.read() == b""
        finally:
            writer.close()
            await writer.wait_closed()
            await service.close()
            executor.worker.shutdown()

    asyncio.run(verify())
