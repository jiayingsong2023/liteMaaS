"""Bounded GGUF v3 indexing and read-only tensor access for Qwen4 Q4_K_M."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
import mmap
import os
from pathlib import Path
import re
import struct
from types import MappingProxyType, TracebackType
from typing import BinaryIO, Self


# GGML type ID -> (name, elements per block, bytes per block).
# See https://github.com/ggml-org/ggml/blob/master/docs/gguf.md.
_QUANT = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    20: ("IQ4_NL", 32, 18),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    30: ("BF16", 1, 2),
    43: ("F8_E4M3", 1, 1),
}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
_MAX_HEADER_BYTES = 64 << 20
_MAX_ARRAY_ITEMS = 1 << 20
_MAX_INDEX_ITEMS = 1 << 18
_MAX_SHARDS = 64
_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$")

type MetadataScalar = int | float | bool | str
type MetadataValue = MetadataScalar | tuple[MetadataScalar, ...]


class GGUFError(ValueError):
    """Malformed or unsupported GGUF input."""


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    dimensions: tuple[int, ...]
    type_id: int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return _QUANT[self.type_id][0]

    @property
    def row_bytes(self) -> int:
        _, width, size = _QUANT[self.type_id]
        return self.dimensions[0] // width * size


@dataclass(frozen=True, slots=True)
class GGUFHeader:
    metadata: Mapping[str, MetadataValue]
    tensors: Mapping[str, TensorInfo]
    data_offset: int
    required_size: int


class _HeaderReader:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream

    def read(self, count: int) -> bytes:
        if self.stream.tell() + count > _MAX_HEADER_BYTES:
            raise GGUFError("GGUF header exceeds the supported size limit")
        data = self.stream.read(count)
        if len(data) != count:
            raise GGUFError("truncated GGUF header")
        return data

    def uint(self, fmt: str) -> int:
        return int(struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0])

    def string(self) -> str:
        try:
            return self.read(self.uint("Q")).decode("utf-8")
        except UnicodeError as error:
            raise GGUFError("invalid UTF-8 in GGUF metadata") from error

    def scalar(self, type_id: int) -> MetadataScalar:
        if type_id == 8:
            return self.string()
        fmt = _SCALARS.get(type_id)
        if fmt is None:
            raise GGUFError(f"unsupported GGUF metadata scalar type {type_id}")
        result = struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]
        if type_id == 7:
            if result not in (0, 1):
                raise GGUFError("invalid GGUF boolean")
            return result == 1
        return result

    def value(self, type_id: int) -> MetadataValue:
        if type_id != 9:
            return self.scalar(type_id)
        item_type = self.uint("I")
        count = self.uint("Q")
        if count > _MAX_ARRAY_ITEMS or (item_type != 8 and item_type not in _SCALARS):
            raise GGUFError("unsupported GGUF array size or element type")
        return tuple(self.scalar(item_type) for _ in range(count))


def read_gguf_header(stream: BinaryIO) -> GGUFHeader:
    """Parse a GGUF index from the start of a stream without reading tensor bytes.

    This can inspect range-fetched headers. Use GGUFShard to also validate local
    payload bounds and expose tensor views.
    """
    if stream.tell() != 0:
        raise GGUFError("GGUF header reader expects the start of a file")
    reader = _HeaderReader(stream)
    if reader.read(4) != b"GGUF" or reader.uint("I") != 3:
        raise GGUFError("expected little-endian GGUF version 3")
    tensor_count = reader.uint("Q")
    metadata_count = reader.uint("Q")
    if max(tensor_count, metadata_count) > _MAX_INDEX_ITEMS:
        raise GGUFError("GGUF index item count exceeds the supported limit")
    metadata: dict[str, MetadataValue] = {}
    for _ in range(metadata_count):
        key = reader.string()
        if not key or key in metadata:
            raise GGUFError("empty or duplicate GGUF metadata key")
        metadata[key] = reader.value(reader.uint("I"))
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 0 < alignment <= 4096 or alignment & (alignment - 1):
        raise GGUFError("invalid GGUF tensor alignment")
    tensors: dict[str, TensorInfo] = {}
    for _ in range(tensor_count):
        name = reader.string()
        dimension_count = reader.uint("I")
        if not name or name in tensors or not 1 <= dimension_count <= 4:
            raise GGUFError("empty or duplicate GGUF tensor name or invalid dimension count")
        dimensions = tuple(reader.uint("Q") for _ in range(dimension_count))
        type_id = reader.uint("I")
        offset = reader.uint("Q")
        layout = _QUANT.get(type_id)
        if layout is None:
            raise GGUFError(f"unsupported GGML type {type_id} for tensor {name}")
        _, block_elements, block_bytes = layout
        if not all(dimensions) or dimensions[0] % block_elements or offset % alignment:
            raise GGUFError(f"invalid GGUF tensor shape or offset for {name}")
        nbytes = prod(dimensions) // block_elements * block_bytes
        tensors[name] = TensorInfo(name, dimensions, type_id, offset, nbytes)
    data_offset = (stream.tell() + alignment - 1) // alignment * alignment
    previous_end = 0
    for tensor in sorted(tensors.values(), key=lambda value: value.offset):
        if tensor.offset < previous_end:
            raise GGUFError(f"overlapping GGUF tensor data for {tensor.name}")
        previous_end = tensor.offset + tensor.nbytes
    return GGUFHeader(
        MappingProxyType(metadata), MappingProxyType(tensors), data_offset, data_offset + previous_end,
    )


class GGUFShard:
    """One GGUF file with read-only views. Release all views before closing."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            self.file_identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            self.header = read_gguf_header(stream)
            stream.seek(0, 2)
            if stream.tell() < self.header.required_size:
                raise GGUFError(f"truncated GGUF tensor data: {self.path}")
            self._mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata = self.header.metadata
        self.tensors = self.header.tensors

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._mapping.close()

    def tensor_bytes(self, name: str, *, offset: int = 0, size: int | None = None) -> memoryview:
        tensor = self.tensors[name]
        count = tensor.nbytes - offset if size is None else size
        if offset < 0 or count < 0 or offset + count > tensor.nbytes:
            raise GGUFError(f"byte range outside GGUF tensor {name}")
        start = self.header.data_offset + tensor.offset + offset
        return memoryview(self._mapping)[start:start + count]

    def tensor_rows(self, name: str, start: int, count: int) -> memoryview:
        """Read contiguous rows in file order, with the first GGML dimension varying fastest."""
        width = self.tensors[name].row_bytes
        return self.tensor_bytes(name, offset=start * width, size=count * width)

    def prefetch_rows(self, name: str, rows: list[int]) -> None:
        """Hint only the file pages touched by sorted row IDs. Reads remain authoritative."""
        if not rows or not hasattr(mmap, "MADV_WILLNEED") or not hasattr(self._mapping, "madvise"):
            return
        tensor = self.tensors[name]
        width = tensor.row_bytes
        base = self.header.data_offset + tensor.offset
        page = mmap.PAGESIZE
        limit = tensor.nbytes // width
        previous = -1
        end = 0
        for row in rows:
            if not 0 <= row < limit or row < previous:
                raise GGUFError(f"invalid sorted row IDs for {name}")
            previous = row
            offset = base + row * width
            start = max(end, offset // page * page)
            if offset + width <= start:
                continue
            end = min(len(self._mapping), (offset + width + page - 1) // page * page)
            try:
                self._mapping.madvise(mmap.MADV_WILLNEED, start, end-start)
            except OSError:
                # Advisory I/O can be unavailable on a file system or under memory pressure.
                return


class Qwen4GGUF:
    """A complete Qwen4 Q4_K_M GGUF split set with unified tensor lookup."""

    def __init__(self, shards: tuple[GGUFShard, ...]) -> None:
        self.shards = shards
        self.metadata = shards[0].metadata
        if self.metadata.get("general.architecture") != "qwen4exp":
            raise GGUFError("expected a Qwen4 GGUF (qwen4exp)")
        if self.metadata.get("general.file_type") != 15:
            raise GGUFError("expected a Qwen4 Q4_K_M checkpoint")
        self._owners: dict[str, GGUFShard] = {}
        tensors: dict[str, TensorInfo] = {}
        for index, shard in enumerate(shards):
            count = shard.metadata.get("split.count", 1)
            number = shard.metadata.get("split.no", 0)
            if count != len(shards) or number != index:
                raise GGUFError(f"mismatched GGUF split metadata: {shard.path}")
            for name, tensor in shard.tensors.items():
                if name in tensors:
                    raise GGUFError(f"duplicate GGUF tensor across splits: {name}")
                self._owners[name] = shard
                tensors[name] = tensor
        if not tensors:
            raise GGUFError("Qwen4 GGUF contains no tensors")
        if len(shards) > 1 and any(
            shard.metadata.get("split.tensors.count") != len(tensors) for shard in shards
        ):
            raise GGUFError("GGUF split tensor count does not match the combined index")
        self.tensors: Mapping[str, TensorInfo] = MappingProxyType(tensors)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        for shard in reversed(self.shards):
            shard.close()

    def tensor_bytes(self, name: str, *, offset: int = 0, size: int | None = None) -> memoryview:
        return self._owners[name].tensor_bytes(name, offset=offset, size=size)

    def tensor_rows(self, name: str, start: int, count: int) -> memoryview:
        return self._owners[name].tensor_rows(name, start, count)

    def prefetch_rows(self, name: str, rows: list[int]) -> None:
        self._owners[name].prefetch_rows(name, rows)


def open_qwen4_gguf(path: str | Path) -> Qwen4GGUF:
    """Open Q4_K_M model shards from a single GGUF or any path in its canonical split set."""
    source = Path(path)
    match = _SPLIT.fullmatch(source.name)
    if match is None:
        paths = [source]
    else:
        stem, number, total = match.groups()
        count = int(total)
        if not 1 <= int(number) <= count <= _MAX_SHARDS:
            raise GGUFError("invalid GGUF split filename")
        paths = [source.with_name(f"{stem}-{index:05d}-of-{total}.gguf") for index in range(1, count + 1)]
    shards: list[GGUFShard] = []
    try:
        for part in paths:
            shards.append(GGUFShard(part))
        return Qwen4GGUF(tuple(shards))
    except BaseException:
        for shard in reversed(shards):
            shard.close()
        raise
