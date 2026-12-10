import asyncio
import hashlib
import struct
from typing import Never, cast

import pytest
import torch
from transformers import DynamicCache

from mini_pd_engine.paged_cache import BlockPool, PagedCache
from mini_pd_engine.remote.kv_wire import (
    CHUNK_BYTES,
    KVLayout,
    crc32c,
    read_cache,
    read_header,
    write_cache,
)


def cache_with(layout: KVLayout, length: int) -> DynamicCache:
    """Build a dense wire-v1 fixture for compatibility and byte-parity checks."""
    cache = DynamicCache()
    count = layout.kv_heads * layout.head_dim * length
    for index in range(layout.layers):
        # Start with B,H,D,S allocation; BHSD is intentionally strided.
        values = torch.arange(count, dtype=torch.float32).remainder(97).to(layout.dtype)
        keys = (values + index).reshape(1, layout.kv_heads, layout.head_dim, length).transpose(2, 3)
        cache.update(keys, -keys, index)
        cache.layers[index].keys = keys
        cache.layers[index].values = -keys
    return cache


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_tcp_roundtrip_with_strided_and_multichunk_tensors(dtype: torch.dtype) -> None:
    async def run() -> None:
        layout = KVLayout(2, 2, 32, dtype)
        length = 1025  # crosses the 64 KiB limit for all supported dtypes
        cache = cache_with(layout, length)
        assert not cache.layers[0].keys.is_contiguous()
        received = asyncio.get_running_loop().create_future()

        async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                assert await read_header(reader) == ("transfer-1", "secret")
                received.set_result(await read_cache(reader, layout, length))
            except Exception as error:
                received.set_exception(error)
            finally:
                writer.close()
                await writer.wait_closed()

        chunks = []
        async def stage(tensor: torch.Tensor) -> torch.Tensor:
            chunks.append(tensor.numel() * tensor.element_size())
            return tensor.contiguous()

        async with await asyncio.start_server(receive, "127.0.0.1", 0) as server:
            _, writer = await asyncio.open_connection(*server.sockets[0].getsockname()[:2])
            try:
                sent = await write_cache(writer, cache, "transfer-1", "secret", layout, stage=stage)
                restored, actual = await asyncio.wait_for(received, 15)
            finally:
                writer.close()
                await writer.wait_closed()
        assert restored.get_seq_length() == length
        assert sent == actual == sum(chunks) == layout.payload_bytes(length)
        assert max(chunks) == CHUNK_BYTES
        for want, got in zip(cache.layers, restored.layers, strict=True):
            for source, target in ((want.keys, got.keys), (want.values, got.values)):
                assert target.dtype == dtype and target.is_contiguous()
                assert torch.equal(source.contiguous().view(torch.uint8), target.view(torch.uint8))
        restored.update(torch.zeros(1, 2, 1, 32, dtype=dtype), torch.ones(1, 2, 1, 32, dtype=dtype), 0)
        assert restored.get_seq_length() == length + 1

    asyncio.run(run())


def test_crc32c_standard_vector() -> None:
    assert crc32c(b"123456789") == 0xE3069283


def test_paged_source_matches_canonical_wire_bytes_across_fragmented_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_gather(cache: PagedCache, layer: int, length: int) -> Never:
        pytest.fail("wire export must read pages without gathering the full KV cache")

    monkeypatch.setattr(PagedCache, "_gather", reject_gather)

    class Capture:
        def __init__(self) -> None:
            self.data = bytearray()

        def write(self, data: bytes) -> None:
            self.data.extend(data)

        async def drain(self) -> None:
            pass

    async def run() -> None:
        layout = KVLayout(2, 2, 32, torch.bfloat16)
        length = 1025
        pool = BlockPool(
            capacity=37, block_size=31, num_layers=2, num_kv_heads=2,
            head_dim=32, dtype=layout.dtype, device=torch.device("cpu"),
        )
        first, spacer = PagedCache(pool, 93), PagedCache(pool, 62)
        first.close()
        paged = PagedCache(pool, length)
        assert paged.block_table[:2] == (5, 6)
        assert paged.block_table[-2:] == (0, 1)
        dense = cache_with(layout, length)
        for index, layer in enumerate(dense.layers):
            paged.append_layer(index, layer.keys, layer.values)

        dense_wire, paged_wire = Capture(), Capture()
        dense_bytes = await write_cache(cast(asyncio.StreamWriter, dense_wire), dense, "transfer", "secret",
                                        layout)
        paged_bytes = await write_cache(cast(asyncio.StreamWriter, paged_wire), paged, "transfer", "secret",
                                        layout)
        assert paged_bytes == dense_bytes == layout.payload_bytes(length)
        assert paged_wire.data == dense_wire.data
        paged.close()
        spacer.close()
        assert pool.free_blocks == pool.capacity

    asyncio.run(run())


def encoded_example() -> tuple[bytes, bytes, bytes, bytes]:
    manifest = struct.pack("!4sBHHHIIIIQ", b"BHSD", 2, 1, 1, 1, 2, 1, 0, 2, 8)
    # BF16 quiet NaN and negative zero. These must retain their exact bits.
    raw = bytes.fromhex("c17f0080")
    first = struct.pack("!IQII", 0, 0, 4, crc32c(raw)) + raw
    second = struct.pack("!IQII", 1, 4, 4, crc32c(raw)) + raw
    return manifest, first, second, hashlib.sha256(manifest + raw + raw).digest()


def test_little_endian_bfloat16_fixture() -> None:
    async def run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(b"".join(encoded_example()))
        reader.feed_eof()
        cache, size = await read_cache(reader, KVLayout(1, 1, 1, torch.bfloat16), 2)
        assert size == 8
        assert cache.layers[0].keys.view(torch.uint16).flatten().tolist() == [0x7FC1, 0x8000]

    asyncio.run(run())


@pytest.mark.parametrize("fault", ["manifest", "position", "index", "offset", "size", "crc", "digest", "truncated"])
def test_rejects_mismatched_manifest_and_corrupt_frames(fault: str) -> None:
    manifest, first, second, digest = encoded_example()
    parts = list(map(bytearray, (manifest, first, second, digest)))
    if fault == "truncated":
        parts[3].pop()
    else:
        part, byte = {
            "manifest": (0, 4), "position": (0, 22),
            "index": (2, 3), "offset": (2, 11), "size": (1, 12),
            "crc": (1, 20), "digest": (3, 0),
        }[fault]
        parts[part][byte] ^= 1

    async def run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(b"".join(parts))
        reader.feed_eof()
        expected = asyncio.IncompleteReadError if fault == "truncated" else ValueError
        with pytest.raises(expected):
            await read_cache(reader, KVLayout(1, 1, 1, torch.bfloat16), 2)

    asyncio.run(run())


@pytest.mark.parametrize("hello", [
    struct.pack("!4sBHH", b"PDKV", 2, 1, 1),
    struct.pack("!4sBHH", b"BAD!", 1, 1, 1),
    struct.pack("!4sBHH", b"PDKV", 1, 65535, 1),
])
def test_rejects_invalid_hello_before_reading_identifier(hello: bytes) -> None:
    async def run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(hello)
        with pytest.raises(ValueError):
            await asyncio.wait_for(read_header(reader), 1)
    asyncio.run(run())


def test_layout_limits_and_incompatible_source_rejected_before_write() -> None:
    with pytest.raises(ValueError):
        KVLayout(0, 1, 1, torch.float16)
    with pytest.raises(ValueError):
        KVLayout(1, 2, 1, torch.int64)
    with pytest.raises(ValueError):
        KVLayout(256, 8, 128, torch.float16).payload_bytes(131072)
    layout = KVLayout(1, 1, 2, torch.float16)
    with pytest.raises(ValueError):
        layout.payload_bytes(0)
    cache = cache_with(layout, 4)
    cache.layers[0].values = cache.layers[0].values.to(torch.float32)
    with pytest.raises(ValueError, match="shape or dtype"):
        asyncio.run(write_cache(cast(asyncio.StreamWriter, None), cache, "id", "secret", layout))


def test_writes_singleton_with_nonunit_last_stride() -> None:
    class Writer:
        def __init__(self) -> None:
            self.data = bytearray()

        def write(self, data: bytes) -> None:
            self.data.extend(data)

        async def drain(self) -> None:
            pass

    async def run() -> None:
        layout = KVLayout(1, 1, 1, torch.bfloat16)
        cache = cache_with(layout, 1)
        unusual = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)[::2].reshape(1, 1, 1, 1)
        assert unusual.is_contiguous() and unusual.stride(-1) != 1
        cache.layers[0].keys = unusual
        writer = Writer()
        assert await write_cache(cast(asyncio.StreamWriter, writer), cache, "i", "s", layout) == 4
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(writer.data))
        reader.feed_eof()
        await read_header(reader)
        restored, _ = await read_cache(reader, layout, 1)
        assert restored.layers[0].keys.item() == 3.0

    asyncio.run(run())
