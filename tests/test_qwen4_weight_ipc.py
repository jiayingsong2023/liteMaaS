from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
import struct

import pytest
import torch

from mini_pd_engine.gguf import Qwen4GGUF, open_qwen4_gguf
from mini_pd_engine.qwen4 import GGUFWeights, PackedExpertCache, ReferenceModel
from mini_pd_engine.qwen4_weight_ipc import MAX_EXPERT_OFFER, export_experts, import_experts
from mini_pd_engine.qwen4_weights import TensorRows


_PARTS = (TensorRows("gate", 0, (2, 1, 256)),)


def _fixture(path: Path) -> Path:
    def string(s: bytes) -> bytes:
        return struct.pack("<Q", len(s)) + s

    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
    header += string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen4exp")
    header += string(b"general.file_type") + struct.pack("<II", 4, 15)
    header += string(b"gate") + struct.pack("<IQQIQ", 2, 256, 2, 12, 0)
    path.write_bytes(header + bytes(-len(header) % 32) + bytes(range(144)) * 2)
    return path


def _cache(
    checkpoint: Qwen4GGUF, device: torch.device, slab: torch.Tensor | None = None,
) -> PackedExpertCache:
    weights = GGUFWeights(checkpoint, device, torch.bfloat16)
    return PackedExpertCache(weights, 2, 144, routes=1, resident_experts=2, shared_slab=slab)


def test_resident_ownership_and_binding(tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    with open_qwen4_gguf(_fixture(tmp_path / "weights.gguf")) as checkpoint:
        owner = _cache(checkpoint, cpu)
        model = ReferenceModel(torch.nn.Identity(), owner.weights, owner, frozenset())
        with pytest.raises(ValueError, match="only the owner"):
            export_experts(model)
        with pytest.raises(ValueError, match="outside resident"):
            owner.stage_layer(1, _PARTS)
        owner.stage_layer(0, _PARTS)
        assert owner.can_export and owner.bytes == 288
        with pytest.raises(ValueError, match="ROCm"):
            export_experts(model)
        imported = _cache(checkpoint, cpu, owner.slab)
        assert not imported.can_export
        assert imported.slab.data_ptr() == owner.slab.data_ptr()
        assert imported.select(0, [1], _PARTS).tolist() == [[1], [0]]
        assert imported.weights.packed_bytes_read == owner.hits == 0
        assert imported.slab[1].tolist() == list(range(144))
        for cache in (imported, owner):
            with pytest.raises(RuntimeError, match="read-only"):
                cache.stage_layer(0, _PARTS)
        for bad in (owner.slab.float(), owner.slab.view(144, 2), owner.slab.view(144, 2).T,
                    torch.empty(3, 144, dtype=torch.uint8)[1:]):
            with pytest.raises(ValueError, match="incompatible"):
                _cache(checkpoint, cpu, bad)
        with pytest.raises(ValueError, match="incompatible"):
            PackedExpertCache(owner.weights, 2, 144, routes=1, shared_slab=owner.slab)


def test_expert_identity_pins_open_inode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from mini_pd_engine.qwen4_weight_ipc import _identity

    path = _fixture(tmp_path / "weights.gguf")
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="test-device"))
    with open_qwen4_gguf(path) as old:
        identity = _identity(old, device)
        _fixture(tmp_path / "new.gguf").replace(path)
        with open_qwen4_gguf(path) as new:
            assert _identity(old, device) == identity != _identity(new, device)
            for invalid in (b"", identity + b"stale", bytes(MAX_EXPERT_OFFER + 1)):
                with pytest.raises(ValueError, match="incompatible"):
                    import_experts(invalid, new, device)


def _consume(path: Path, pipe: Connection) -> None:
    with pipe, open_qwen4_gguf(path) as checkpoint:
        device = torch.device("cuda", 0)
        slab = import_experts(pipe.recv_bytes(MAX_EXPERT_OFFER), checkpoint, device)
        target = _cache(checkpoint, device, slab)
        assert target.slab.data_ptr() == slab.data_ptr()
        assert target.slab[1].tolist() == list(range(144))
        assert target.weights.packed_bytes_read == 0
        del target, slab
        torch.cuda.synchronize(device)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm")
def test_spawned_expert_import(tmp_path: Path) -> None:
    path = _fixture(tmp_path / "weights.gguf")
    with open_qwen4_gguf(path) as checkpoint:
        owner = _cache(checkpoint, torch.device("cuda", 0))
        owner.stage_layer(0, _PARTS)
        model = ReferenceModel(torch.nn.Identity(), owner.weights, owner, frozenset())
        ctx = get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_consume, args=(path, reader))
        with reader, writer:
            process.start()
            try:
                reader.close()
                writer.send_bytes(export_experts(model))
                process.join(60)
                assert process.exitcode == 0
                assert owner.slab[1].tolist() == list(range(144))
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
