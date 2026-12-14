from multiprocessing import Pipe, get_context
from multiprocessing.connection import Connection
import socket
from typing import Any

import pytest
import torch
from transformers import cache_utils

from mini_pd_engine import qwen4_connector as connector

CPU = torch.device("cpu")


def _cache(length: int) -> Any:
    """Exercise both the locked environment and the actual hybrid HF overlay."""
    cache = cache_utils.DynamicCache()
    if hasattr(cache_utils, "DynamicCompressedLayer"):
        cache.layers = [cache_utils.DynamicCompressedLayer(), cache_utils.LinearAttentionLayer(number_of_states=3)]
    for index in range(2 if not cache.layers else 1):
        keys = torch.arange(length * 4).to(torch.bfloat16).view(1, 1, length, 4)
        cache.update(keys, -keys, index)
    qsa, gdn = cache.layers[:2]
    qsa.compressed_states = {"indexer": keys[:, :, ::2]}
    qsa.compression_tails = {"indexer": torch.arange(32)[::2]}
    gdn.conv_states = {0: torch.ones(1, 4, dtype=torch.bfloat16), 1: None, 2: torch.tensor([[6, 8]])}
    gdn.recurrent_states = {0: torch.tensor([0.0, -0.0, 0.125]), 1: None}
    gdn.cumulative_length_linear = torch.tensor(length)
    return cache


def _assert_valid(cache: Any, length: int) -> None:
    original = _cache(length)
    assert cache.get_seq_length() == length
    for new, reference in zip(cache.layers, original.layers, strict=True):
        assert type(new) is type(reference)
        for key, val in vars(reference).items():
            actual = getattr(new, key)
            fields = val.items() if isinstance(val, dict) else [(None, val)]
            for i, component in fields:
                if isinstance(component, torch.Tensor):
                    tensor = actual if i is None else actual[i]
                    assert tensor.shape == component.shape and tensor.dtype == component.dtype
                    assert torch.equal(tensor.reshape(-1).contiguous().view(torch.uint8),
                                       component.reshape(-1).contiguous().view(torch.uint8))
                elif component is None and i is not None:
                    assert actual[i] is None


def _assert_isolated(cache: Any) -> None:
    qsa, gdn = cache.layers
    packed = qsa.keys.untyped_storage().data_ptr()
    assert qsa.compression_tails["indexer"].untyped_storage().data_ptr() == packed
    for state in (*gdn.conv_states.values(), *gdn.recurrent_states.values(), gdn.cumulative_length_linear):
        if state is not None:
            assert state.untyped_storage().data_ptr() != packed
            assert state.untyped_storage().nbytes() == state.nbytes


def _decode(pipe: Connection, length: int) -> None:
    with pipe:
        client = connector.ProcessConnector("tcp", pipe, CPU, timeout=20)
        cache, history, token, logical = client.receive()
        _assert_valid(cache, length)
        _assert_isolated(cache)
        assert history == list(range(length)) and token == 42
        cache.layers[0].keys.zero_()
        pipe.send((logical, client.packed_bytes))


def test_tcp_spawn_max_length_transfers_real_hybrid_tensors() -> None:
    context = get_context("spawn")
    producer, consumer = context.Pipe()
    length = 32768
    worker = context.Process(target=_decode, args=(consumer, length))
    worker.start()
    consumer.close()
    try:
        with producer:
            server = connector.ProcessConnector("tcp", producer, CPU, timeout=20)
            cache = _cache(length)
            logical = server.publish(cache, list(range(length)), 42)
            assert server.pending and server.packed_bytes > logical
            server.release()
            assert not server.pending
            assert producer.poll(20) and producer.recv() == (logical, server.packed_bytes)
            _assert_valid(cache, length)
        worker.join(20)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()


def test_framing_limits_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe, peer = Pipe()
    with pipe, peer:
        with pytest.raises(ValueError, match="timeout"):
            connector.ProcessConnector("tcp", pipe, CPU, timeout=0)
        with pytest.raises(ValueError, match="requires ROCm"):
            connector.ProcessConnector("hip-ipc", pipe, CPU)
        server = connector.ProcessConnector("tcp", pipe, CPU, timeout=0.02)
        with pytest.raises(TimeoutError):
            server.receive()
        peer.send("not an offer")
        with pytest.raises(ValueError, match="incompatible"):
            server.receive()
        with pytest.raises(RuntimeError, match="no pending"):
            server.release()
        cache = _cache(2)
        for history in ([], [-1], [0] * 32769, [0]):
            with pytest.raises(ValueError):
                server.publish(cache, history, 7)
        monkeypatch.setattr(connector, "_MAX_BYTES", 1)
        with pytest.raises(ValueError, match="budget"):
            server.publish(cache, [0, 1], 7)
        assert not server.pending


def test_truncated_tcp_never_restores_partial_state() -> None:
    first, second = socket.socketpair()
    with first, second:
        first.sendall(b"a")
        first.shutdown(socket.SHUT_WR)
        with pytest.raises(EOFError):
            connector._read(second, memoryview(bytearray(2)))


def test_ipc_import_close_before_owner_release_and_ack_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the handshake and split frames on CPU, with real HIP tested separately."""
    exports: dict[bytes, torch.Tensor] = {}
    closes: list[str] = []

    class Slab:
        def __init__(self, shape: tuple[int], device: torch.device, *, handle: bytes | None = None) -> None:
            self.key = handle or str(len(exports)).encode()
            self.owner = handle is None
            if self.owner:
                exports[self.key] = torch.empty(shape, dtype=torch.bfloat16, device=device)
            assert exports[self.key].shape == shape

        def tensor(self) -> torch.Tensor:
            return exports[self.key]

        def export_handle(self) -> bytes:
            return self.key

        def close(self) -> None:
            closes.append("owner" if self.owner else "mapping")
            if self.owner:
                exports.pop(self.key)

    monkeypatch.setattr(connector, "HipIpcSlab", Slab)
    monkeypatch.setattr(connector, "MAX_SLAB_BYTES", 128)
    a, b = Pipe()
    with a, b:
        sender = connector.ProcessConnector("tcp", a, CPU)
        receiver = connector.ProcessConnector("tcp", b, CPU)
        sender.transport = receiver.transport = "hip-ipc"
        cache = _cache(9)
        logical = sender.publish(cache, list(range(9)), 3)
        mappings = len(exports)
        assert mappings > 1 and sender.pending
        with pytest.raises(RuntimeError, match="not released"):
            sender.publish(cache, list(range(9)), 3)
        with pytest.raises(RuntimeError, match="during publication"):
            sender.receive()
        result, history, first, received = receiver.receive()
        assert (history, first, received) == (list(range(9)), 3, logical)
        assert closes == ["mapping"] * mappings
        sender.release()
        assert not exports and closes == ["mapping"] * mappings + ["owner"] * mappings
        _assert_valid(result, 9)
        _assert_isolated(result)

        sender.publish(cache, list(range(9)), 3)
        assert b.recv().handles
        b.send(("closed", b"stale ticket"))
        with pytest.raises(RuntimeError, match="acknowledgement"):
            sender.release()
        assert sender.pending and len(exports) == mappings


def _import_multi_slab(pipe: Connection) -> None:
    # Use a smaller slab boundary to exercise a tensor spanning two allocations.
    connector.MAX_SLAB_BYTES = 1536
    with pipe:
        device = torch.device("cuda", 0)
        remote = connector.ProcessConnector("hip-ipc", pipe, device, timeout=60)
        cache, history, first, logical = remote.receive()
        assert remote.packed_bytes > 4096 and (len(history), first) == (256, 7)
        # Only read the restored tensor once the exporting allocations are gone.
        assert pipe.poll(60) and pipe.recv() == logical
        assert cache.layers[0].keys.device == device
        assert torch.equal(cache.layers[0].keys.cpu(), _cache(256).layers[0].keys)
        _assert_isolated(cache)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm")
def test_spawned_multi_slab_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(connector, "MAX_SLAB_BYTES", 1536)
    device = torch.device("cuda", 0)
    cache = _cache(256)
    cache.layers[0].keys = cache.layers[0].keys.to(device)
    tails = cache.layers[0].compression_tails
    tails["indexer"] = tails["indexer"].to(device)
    ctx = get_context("spawn")
    owner, peer = ctx.Pipe()
    worker = ctx.Process(target=_import_multi_slab, args=(peer,))
    with owner, peer:
        worker.start()
        peer.close()
        try:
            channel = connector.ProcessConnector("hip-ipc", owner, device, timeout=60)
            logical = channel.publish(cache, list(range(256)), 7)
            channel.release()
            assert not channel.pending
            owner.send(logical)
            worker.join(60)
            assert worker.exitcode == 0
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
