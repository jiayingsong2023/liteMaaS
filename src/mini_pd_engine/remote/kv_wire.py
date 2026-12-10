"""TCP v1 for sealed, full-attention, batch-one KV caches.

All framing integers are big endian. Payloads are little-endian tensors in
layer, K/V, BHSD order. Positions start at zero; next_position is prompt_len.
Every chunk identifies its sequence number and absolute payload byte offset.
The receiver authenticates the transfer credentials and checks its reservation
between read_header() and read_cache(). The caller owns connection deadlines.
"""

import asyncio
import hashlib
import struct
import sys
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from ..paged_cache import PagedCache


CHUNK_BYTES = 64 * 1024
MAX_PAYLOAD_BYTES = 2 * 1024**3
_MAX_ID_BYTES = 256
_MAGIC = b"PDKV"
_VERSION = 1
_HELLO = struct.Struct("!4sBHH")
# layout, dtype, batch, layers, heads, length, head_dim, first/next positions, bytes
_MANIFEST = struct.Struct("!4sBHHHIIIIQ")
_FRAME = struct.Struct("!IQII")  # monotonically increasing index, offset, size, CRC32C
_DTYPE_TAGS = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}
Stage = Callable[[torch.Tensor], Awaitable[torch.Tensor]]
StagePaged = Callable[[int, int, int, int, int], Awaitable[torch.Tensor]]


def _crc_table() -> tuple[int, ...]:
    table = []
    for value in range(256):
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return tuple(table)


_CRC32C_TABLE = _crc_table()


def crc32c(data: bytes) -> int:
    """Castagnoli CRC with the reflected polynomial and standard XORs."""
    value = 0xFFFFFFFF
    for byte in data:
        value = _CRC32C_TABLE[(value ^ byte) & 0xFF] ^ (value >> 8)
    return value ^ 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class KVLayout:
    layers: int
    kv_heads: int
    head_dim: int
    dtype: torch.dtype

    def __post_init__(self) -> None:
        for count, limit in ((self.layers, 256), (self.kv_heads, 256), (self.head_dim, 2048)):
            if type(count) is not int or not 1 <= count <= limit:
                raise ValueError("unsupported KV layout dimensions")
        if self.dtype not in _DTYPE_TAGS:
            raise ValueError("unsupported KV dtype")
        if sys.byteorder != "little":
            raise ValueError("TCP v1 supports little-endian tensor hosts only")

    def payload_bytes(self, prompt_len: int) -> int:
        if type(prompt_len) is not int or not 1 <= prompt_len <= 131072:
            raise ValueError("unsupported KV prompt length")
        size = 2 * self.layers * self.kv_heads * prompt_len * self.head_dim * self.dtype.itemsize
        if size > MAX_PAYLOAD_BYTES:
            raise ValueError("KV payload exceeds TCP v1 transfer limit")
        return size

    def manifest(self, prompt_len: int) -> bytes:
        return _MANIFEST.pack(
            b"BHSD", _DTYPE_TAGS[self.dtype], 1, self.layers, self.kv_heads, prompt_len,
            self.head_dim, 0, prompt_len, self.payload_bytes(prompt_len),
        )

    def slices(self, prompt_len: int) -> Iterator[tuple[int, int, int]]:
        """Yield a canonical single-head range without flattening a strided source."""
        tokens_per_chunk = CHUNK_BYTES // (self.head_dim * self.dtype.itemsize)
        for head in range(self.kv_heads):
            for start in range(0, prompt_len, tokens_per_chunk):
                yield head, start, min(start + tokens_per_chunk, prompt_len)


def transfer_header(transfer_id: str, secret: str) -> bytes:
    identifier = transfer_id.encode("utf-8")
    token = secret.encode("utf-8")
    if not (1 <= len(identifier) <= _MAX_ID_BYTES and 1 <= len(token) <= _MAX_ID_BYTES):
        raise ValueError("invalid transfer credential length")
    return _HELLO.pack(_MAGIC, _VERSION, len(identifier), len(token)) + identifier + token


async def read_header(reader: asyncio.StreamReader) -> tuple[str, str]:
    magic, version, id_len, secret_len = _HELLO.unpack(await reader.readexactly(_HELLO.size))
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("unknown KV protocol or version")
    if not (1 <= id_len <= _MAX_ID_BYTES and 1 <= secret_len <= _MAX_ID_BYTES):
        raise ValueError("invalid transfer credential length")
    transfer_id = (await reader.readexactly(id_len)).decode("utf-8")
    secret = (await reader.readexactly(secret_len)).decode("utf-8")
    return transfer_id, secret


async def write_cache(
    writer: asyncio.StreamWriter,
    cache: DynamicCache | PagedCache,
    transfer_id: str,
    secret: str,
    layout: KVLayout,
    *,
    stage: Stage | None = None,
    stage_paged: StagePaged | None = None,
) -> int:
    if len(cache.layers) != layout.layers:
        raise ValueError("KV layer count mismatch")
    prompt_len = cache.get_seq_length()
    manifest = layout.manifest(prompt_len)
    shape = (1, layout.kv_heads, prompt_len, layout.head_dim)
    if isinstance(cache, PagedCache):
        pool = cache.pool
        if (pool.num_kv_heads, pool.head_dim, pool.dtype) != (layout.kv_heads, layout.head_dim, layout.dtype):
            raise ValueError("KV block pool layout mismatch")
        if pool.device.type != "cpu" and stage_paged is None:
            raise ValueError("GPU KV transfer requires an executor-owned page staging callback")
    for layer in cache.layers:
        if layer.is_sliding or layer.get_seq_length() != prompt_len:
            raise ValueError("TCP v1 requires complete, zero-origin KV layers")
        if isinstance(cache, PagedCache):
            continue
        for tensor in (layer.keys, layer.values):
            if tensor is None or tuple(tensor.shape) != shape or tensor.dtype != layout.dtype:
                raise ValueError("KV tensor shape or dtype mismatch")
            if tensor.device.type != "cpu" and stage is None:
                raise ValueError("GPU KV transfer requires an executor-owned staging callback")

    writer.write(transfer_header(transfer_id, secret) + manifest)
    digest = hashlib.sha256(manifest)
    index = offset = 0
    for layer_idx, layer in enumerate(cache.layers):
        for kind, tensor in enumerate((layer.keys, layer.values)):
            for head, start, stop in layout.slices(prompt_len):
                if isinstance(cache, PagedCache):
                    indices = (layer_idx, kind, head, start, stop)
                    cpu = (cache.read_slice(*indices) if stage_paged is None
                           else await stage_paged(*indices))
                else:
                    assert tensor is not None
                    piece = tensor[:, head : head + 1, start:stop, :]
                    cpu = await stage(piece) if stage is not None else piece
                if (cpu.device.type != "cpu" or cpu.shape != (1, 1, stop - start, layout.head_dim)
                        or cpu.dtype != layout.dtype):
                    raise ValueError("staging returned a mismatched tensor")
                # A singleton last dimension can be contiguous with a non-unit
                # stride. A same-width integer view also preserves NaNs and BF16.
                word_dtype = torch.int16 if layout.dtype.itemsize == 2 else torch.int32
                data = cpu.detach().view(word_dtype).numpy().tobytes(order="C")
                digest.update(data)
                checksum = await asyncio.to_thread(crc32c, data)
                writer.write(_FRAME.pack(index, offset, len(data), checksum))
                writer.write(data)
                await writer.drain()
                index += 1
                offset += len(data)
    writer.write(digest.digest())
    await writer.drain()
    return offset


async def read_cache(
    reader: asyncio.StreamReader, layout: KVLayout, prompt_len: int
) -> tuple[DynamicCache, int]:
    expected = layout.manifest(prompt_len)
    if await reader.readexactly(_MANIFEST.size) != expected:
        raise ValueError("KV manifest differs from reserved layout, length or positions")

    digest = hashlib.sha256(expected)
    cache = DynamicCache()
    shape = (1, layout.kv_heads, prompt_len, layout.head_dim)
    index = offset = 0
    for _ in range(layout.layers):
        tensors = []
        for _ in range(2):
            tensor = torch.empty(shape, dtype=layout.dtype, device="cpu")
            output = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
            local_offset = 0
            for _, start, stop in layout.slices(prompt_len):
                size = (stop - start) * layout.head_dim * layout.dtype.itemsize
                frame = _FRAME.unpack(await reader.readexactly(_FRAME.size))
                if frame[:3] != (index, offset, size):
                    raise ValueError("KV chunk index, offset or length mismatch")
                data = await reader.readexactly(size)
                if await asyncio.to_thread(crc32c, data) != frame[3]:
                    raise ValueError("KV chunk CRC32C mismatch")
                digest.update(data)
                output[local_offset : local_offset + size] = data
                local_offset += size
                offset += size
                index += 1
            tensors.append(tensor)
        # DynamicLayer.update() concatenates even on its first call. Attach the
        # filled storage directly to avoid duplicating a full K/V layer.
        layer = DynamicLayer()
        layer.lazy_initialization(tensors[0])
        layer.keys, layer.values = tensors
        cache.layers.append(layer)
    if await reader.readexactly(digest.digest_size) != digest.digest():
        raise ValueError("KV transfer digest mismatch")
    return cache, offset
