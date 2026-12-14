"""One outstanding Qwen4 handoff between trusted local spawned workers.

The private multiprocessing pipe carries Python metadata and capabilities only.
Never accept a pickle on TCP. The socket carries only aligned raw tensor bytes.
HIP IPC exports dedicated allocations, never slices of Torch's allocator. Decode
takes a private copy before closing each mapping because Graph may retain aliases.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from math import isfinite, prod
from multiprocessing.connection import Connection
import pickle
from secrets import token_bytes
import socket
from typing import Any, Literal

import torch

from .hip_ipc import HipIpcSlab, MAX_SLAB_BYTES

_MAX_BYTES = 2 * 1024**3
_MAX_TOKENS = 32768
_ALIGNMENT = 32


class _Pack(pickle.Pickler):
    """Strip all tensors, retaining HF layer types, stream keys, flags and counters."""

    def __init__(self, stream: io.BytesIO, device: torch.device) -> None:
        super().__init__(stream, protocol=5)
        self.device = device
        self.raw: list[tuple[int, torch.Tensor]] = []
        self.logical = self.size = 0

    def persistent_id(self, obj: Any) -> tuple[Any, ...] | None:
        if not isinstance(obj, torch.Tensor):
            return None
        if obj.device.type != "cpu" and obj.device != self.device:
            raise ValueError("unexpected cache device")
        offset = self.size
        self.logical += obj.nbytes
        self.size += (obj.nbytes + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if self.size > _MAX_BYTES:
            raise ValueError("cache exceeds transfer budget")
        self.raw.append((offset, obj))
        return offset, tuple(obj.shape), obj.dtype, obj.device.type == "cpu"

    def materialize(self) -> torch.Tensor:
        if not self.size:
            raise ValueError("cache contains no tensor data")
        data = torch.zeros(self.size, dtype=torch.uint8, device=self.device)
        for offset, tensor in self.raw:
            data[offset:offset + tensor.nbytes].copy_(tensor.detach().reshape(-1).contiguous().view(torch.uint8))
        return data


class _Restore(pickle.Unpickler):
    def __init__(self, metadata: bytes, data: torch.Tensor) -> None:
        super().__init__(io.BytesIO(metadata))
        self.data = data
        self.logical = 0

    def persistent_load(self, pid: tuple[int, tuple[int, ...], torch.dtype, bool]) -> torch.Tensor:
        offset, shape, dtype, host = pid
        count = prod(shape) * dtype.itemsize
        self.logical += count
        tensor = self.data.narrow(0, offset, count).view(dtype).view(shape)
        return tensor.cpu() if host else tensor


@dataclass(frozen=True)
class _Offer:
    ticket: bytes
    device: str
    metadata: bytes
    history: list[int]
    first_token: int
    packed_bytes: int
    handles: tuple[bytes, ...] = ()
    port: int = 0


def _read(sock: socket.socket, dest: memoryview) -> None:
    while dest:
        count = sock.recv_into(dest)
        if not count:
            raise EOFError("short TCP cache payload")
        dest = dest[count:]


def _isolate_recurrent(cache: Any) -> None:
    """Captured GDN layers outlive a request. Retain only their own state."""
    for layer in cache.layers:
        if not hasattr(layer, "recurrent_states"):
            continue
        for states in (layer.conv_states, layer.recurrent_states):
            for key, tensor in states.items():
                if tensor is not None:
                    states[key] = tensor.clone()
        layer.cumulative_length_linear = layer.cumulative_length_linear.clone()


class ProcessConnector:
    """Use a dedicated duplex pipe. Retire both workers on transfer or ACK failure."""

    def __init__(
        self, transport: Literal["tcp", "hip-ipc"], pipe: Connection, device: torch.device, *,
        timeout: float = 300,
    ) -> None:
        if transport not in ("tcp", "hip-ipc") or not isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid transfer mode or timeout")
        if transport == "hip-ipc" and (device.type != "cuda" or not torch.version.hip):
            raise ValueError("HIP IPC requires ROCm")
        self.transport = transport
        self.pipe = pipe
        self.device = device
        self.timeout = timeout
        self._identity = "cpu" if device.type == "cpu" else str(torch.cuda.get_device_properties(device).uuid)
        self._ticket: bytes | None = None
        self._slabs: list[HipIpcSlab] = []
        self.packed_bytes = 0

    @property
    def pending(self) -> bool:
        return self._ticket is not None

    def _recv(self) -> Any:
        if not self.pipe.poll(self.timeout):
            raise TimeoutError("timed out waiting for state connector peer")
        return self.pipe.recv()

    def _export(self, data: torch.Tensor) -> tuple[bytes, ...]:
        try:
            for part in data.split(MAX_SLAB_BYTES):
                slab = HipIpcSlab((part.numel() // 2,), self.device)
                self._slabs.append(slab)
                slab.tensor().view(torch.uint8).copy_(part)
            return tuple(slab.export_handle() for slab in self._slabs)
        except BaseException:
            # No handle has yet been published.
            for slab in self._slabs:
                slab.close()
            self._slabs.clear()
            raise

    def publish(self, cache: Any, history: list[int], first_token: int) -> int:
        """Publish at the Prefill boundary. History excludes the pending first token."""
        if self.pending:
            raise RuntimeError("previous handoff not released")
        if not 1 <= len(history) <= _MAX_TOKENS or any(
            type(t) is not int or t < 0 for t in (*history, first_token)
        ):
            raise ValueError("invalid history or first token")
        if cache.get_seq_length() != len(history):
            raise ValueError("cache length and PLE history differ")
        if any(hasattr(layer, "append_paged") for layer in cache.layers):
            from .qwen4_paged import logical_cache

            cache = logical_cache(cache)
        stream = io.BytesIO()
        pack = _Pack(stream, self.device)
        pack.dump(cache)
        data = pack.materialize()
        self.packed_bytes = pack.size
        ticket = token_bytes(32)
        args = (ticket, self._identity, stream.getvalue(), history, first_token, pack.size)
        if self.transport == "hip-ipc":
            handles = self._export(data)
            self._ticket = ticket
            self.pipe.send(_Offer(*args, handles=handles))
        else:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listener.settimeout(self.timeout)
                self._ticket = ticket
                self.pipe.send(_Offer(*args, port=listener.getsockname()[1]))
                with listener.accept()[0] as peer:
                    peer.settimeout(self.timeout)
                    key = bytearray(len(ticket))
                    _read(peer, memoryview(key))
                    if key != ticket:
                        raise ValueError("wrong TCP transfer ticket")
                    peer.sendall(memoryview(data.cpu().numpy()))
        return pack.logical

    def receive(self) -> tuple[Any, list[int], int, int]:
        """ACK only after all imported views have been closed and state validated."""
        if self.pending:
            raise RuntimeError("cannot receive during publication")
        offer = self._recv()
        if (not isinstance(offer, _Offer) or self._identity != offer.device
                or not 0 < offer.packed_bytes <= _MAX_BYTES or offer.packed_bytes % _ALIGNMENT
                or (self.transport == "tcp") != bool(offer.port)
                or (self.transport == "hip-ipc") != bool(offer.handles)):
            raise ValueError("incompatible state offer")
        self.packed_bytes = offer.packed_bytes
        if self.transport == "hip-ipc":
            data = torch.empty(offer.packed_bytes, dtype=torch.uint8, device=self.device)
            for part, handle in zip(data.split(MAX_SLAB_BYTES), offer.handles, strict=True):
                slab = HipIpcSlab((part.numel() // 2,), self.device, handle=handle)
                try:
                    part.copy_(slab.tensor().view(torch.uint8))
                finally:
                    slab.close()  # synchronizes the local device first
        else:
            data = torch.empty(offer.packed_bytes, dtype=torch.uint8, device="cpu")
            with socket.create_connection(("127.0.0.1", offer.port), timeout=self.timeout) as peer:
                peer.sendall(offer.ticket)
                _read(peer, memoryview(data.numpy()))
            data = data.to(self.device)
        restore = _Restore(offer.metadata, data)
        cache = restore.load()
        if cache.get_seq_length() != len(offer.history):
            raise ValueError("restored cache length and PLE history differ")
        _isolate_recurrent(cache)
        self.pipe.send(("closed", offer.ticket))
        return cache, offer.history, offer.first_token, restore.logical

    def release(self) -> None:
        """Missing or stale close ACK leaves the export quarantined until worker exit."""
        if not self.pending:
            raise RuntimeError("no pending handoff")
        if self._recv() != ("closed", self._ticket):
            raise RuntimeError("missing matching mapping-close acknowledgement")
        for slab in self._slabs:
            slab.close()
        self._slabs.clear()
        self._ticket = None
