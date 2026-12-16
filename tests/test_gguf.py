import io
import mmap
from pathlib import Path
import struct

import pytest

from mini_pd_engine.gguf import GGUFError, GGUFShard, open_qwen4_gguf, read_gguf_header


def _string(value: str) -> bytes:
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


type _Tensor = tuple[str, tuple[int, ...], int, int]
type _Meta = tuple[str, int, bytes]


def _gguf(
    metadata: tuple[_Meta, ...], tensors: tuple[_Tensor, ...], payload: bytes = b"", *, alignment: int = 32,
) -> bytes:
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, type_id, value in metadata:
        header += _string(key) + struct.pack("<I", type_id) + value
    for name, dimensions, type_id, offset in tensors:
        header += _string(name) + struct.pack(
            f"<I{len(dimensions)}QIQ", len(dimensions), *dimensions, type_id, offset,
        )
    header += bytes(-len(header) % alignment)
    header += payload
    return bytes(header)


def test_metadata_only_range_is_separate_from_payload_validation(tmp_path: Path) -> None:
    metadata = (
        ("general.alignment", 4, struct.pack("<I", 64)),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _string("a") + _string("é")),
        ("qwen4exp.rope.dimension_count", 4, struct.pack("<I", 64)),
    )
    data = _gguf(metadata, (("per_layer_token_embd.weight", (128, 3), 20, 0),), alignment=64)
    stream = io.BytesIO(data)
    header = read_gguf_header(stream)
    assert header.metadata["tokenizer.ggml.tokens"] == ("a", "é")
    assert header.data_offset % 64 == 0
    assert header.required_size == len(data) + 216
    assert stream.tell() <= header.data_offset
    path = tmp_path / "header-only.gguf"
    path.write_bytes(data)
    with pytest.raises(GGUFError, match="truncated GGUF tensor data"):
        GGUFShard(path)


def test_quantized_rows_are_readonly_mmap_ranges(tmp_path: Path) -> None:
    path = tmp_path / "weights.gguf"
    path.write_bytes(_gguf((), (("a", (128, 3), 20, 0), ("b", (256,), 12, 224)),
                           bytes(range(216)) + bytes(8) + bytes([255]) * 144))
    with GGUFShard(path) as gguf:
        assert gguf.tensors["a"].type_name == "IQ4_NL"
        assert gguf.tensors["a"].dimensions == (128, 3)
        assert gguf.tensors["b"].type_name == "Q4_K"
        with gguf.tensor_rows("a", 1, 1) as rows, gguf.tensor_bytes("b", offset=140) as last:
            assert rows.readonly
            assert isinstance(rows.obj, type(last.obj))
            assert bytes(rows) == bytes(range(72, 144))
            assert bytes(last) == bytes([255]) * 4
        with pytest.raises(GGUFError, match="outside GGUF tensor"):
            gguf.tensor_rows("a", 2, 2)
        with pytest.raises(GGUFError, match="outside GGUF tensor"):
            gguf.tensor_bytes("b", offset=-1)


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        ((("q", (128,), 12, 0),), "invalid GGUF tensor shape or offset"),
        ((("q", (256,), 12, 1),), "invalid GGUF tensor shape or offset"),
        ((("q", (256,), 999, 0),), "unsupported GGML type"),
        ((("q", (256,), 12, 0), ("q", (256,), 12, 160)), "duplicate GGUF tensor"),
        ((("q", (256,), 12, 0), ("r", (256,), 12, 128)), "overlapping GGUF tensor"),
    ],
)
def test_header_rejects_invalid_tensor_index(tensors: tuple[_Tensor, ...], message: str) -> None:
    with pytest.raises(GGUFError, match=message):
        read_gguf_header(io.BytesIO(_gguf((), tensors)))


@pytest.mark.parametrize(
    ("prefix", "message"),
    [
        (struct.pack("<4sIQQ", b"GGUF", 2, 0, 0), "GGUF version 3"),
        (struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, 1 << 30), "size limit"),
        (struct.pack("<4sIQQ", b"GGUF", 3, 0, 1), "truncated"),
    ],
)
def test_header_rejects_invalid_metadata_prefix(prefix: bytes, message: str) -> None:
    with pytest.raises(GGUFError, match=message):
        read_gguf_header(io.BytesIO(prefix))


def _split_metadata(index: int, *, tensor_count: int = 2) -> tuple[_Meta, ...]:
    metadata = (
        ("split.no", 2, struct.pack("<H", index)),
        ("split.count", 2, struct.pack("<H", 3)),
        ("split.tensors.count", 5, struct.pack("<i", tensor_count)),
    )
    if index == 0:
        metadata += (
            ("general.architecture", 8, _string("qwen4exp")),
            ("general.file_type", 4, struct.pack("<I", 15)),
        )
    return metadata


def test_qwen4_split_open_handles_metadata_only_first_shard(tmp_path: Path) -> None:
    paths = [tmp_path / f"model-Q4_K_M-{index:05d}-of-00003.gguf" for index in range(1, 4)]
    paths[0].write_bytes(_gguf(_split_metadata(0), ()))
    paths[1].write_bytes(_gguf(_split_metadata(1), (("embedding", (128,), 20, 0),), bytes(72)))
    paths[2].write_bytes(_gguf(_split_metadata(2), (("expert", (256,), 12, 0),), bytes([7]) * 144))
    with open_qwen4_gguf(paths[-1]) as model:
        assert model.metadata["general.architecture"] == "qwen4exp"
        assert tuple(model.tensors) == ("embedding", "expert")
        with model.tensor_rows("expert", 0, 1) as view:
            assert bytes(view) == bytes([7]) * 144
    paths[2].write_bytes(_gguf(_split_metadata(2, tensor_count=9), (("expert", (256,), 12, 0),), bytes(144)))
    with pytest.raises(GGUFError, match="split tensor count"):
        open_qwen4_gguf(paths[0])


def test_prefetch_sorted_rows_cross_page_and_end_of_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "per_layer_token_embd.weight"
    page = mmap.PAGESIZE
    path = tmp_path/"rows.gguf"
    count = 4*page//72 + 4
    path.write_bytes(_gguf((), ((name, (128, count), 20, 0),), bytes(72*count)))
    size = path.stat().st_size
    calls: list[tuple[int, int]] = []

    class Mapping:
        def __len__(self) -> int:
            return size

        def madvise(self, mode: int, start: int, length: int) -> None:
            assert mode == mmap.MADV_WILLNEED
            calls.append((start, length))

    with GGUFShard(path) as shard, monkeypatch.context() as patch:
        patch.setattr(shard, "_mapping", Mapping())
        split = (page-shard.header.data_offset)//72
        if (page-shard.header.data_offset) % 72 == 0:
            split = (2*page-shard.header.data_offset)//72
        start = (shard.header.data_offset + split*72)//page*page
        shard.prefetch_rows(name, [])
        shard.prefetch_rows(name, [split, split, split+1, count-1])
        assert calls == [(start, 2*page), (4*page, size-4*page)]
        for invalid in ([-1], [count], [1, 0]):
            with pytest.raises(GGUFError):
                shard.prefetch_rows(name, invalid)


def test_ple_prefetch_preserves_gather_order_and_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from mini_pd_engine.qwen4 import GGUFWeights

    name = "per_layer_token_embd.weight"
    paths = [tmp_path/f"m-{index:05d}-of-00003.gguf" for index in range(1, 4)]
    paths[0].write_bytes(_gguf(_split_metadata(0), ()))
    payload = b"".join((struct.pack("<e", i+1) + bytes(16))*4 for i in range(4))
    paths[1].write_bytes(_gguf(_split_metadata(1), ((name, (128, 4), 20, 0),), payload))
    paths[2].write_bytes(_gguf(_split_metadata(2), (("b", (1,), 0, 0),), bytes(4)))
    with open_qwen4_gguf(paths[0]) as model:
        weights = GGUFWeights(model, torch.device("cpu"), torch.bfloat16)
        ids = torch.tensor([[3, 0, 3, 1]])
        expected = weights.gather(name, ids)
        weights.prefetch_ple = True
        assert torch.equal(expected, weights.gather(name, ids))
        assert weights.packed_bytes_read == 2*3*72
        calls = []

        class FailingMapping(bytes):
            def madvise(self, mode: int, start: int, length: int) -> None:
                calls.append(start)
                raise OSError("advice unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(model.shards[1], "_mapping", FailingMapping(paths[1].read_bytes()))
            assert torch.equal(expected, weights.gather(name, ids))
            assert calls == [0]
