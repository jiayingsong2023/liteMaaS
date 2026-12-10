from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
from secrets import compare_digest, token_hex
from time import time

import grpc
import torch
from transformers import DynamicCache


from ..cache import CacheRef
from ..executor import CapacityError, RuntimeStats
from ..paged_cache import PagedCache
from . import STAGING_OVERHEAD
from . import runtime_pb2 as pb
from . import runtime_pb2_grpc as rpc
from .ipc import Lease
from .kv_wire import KVLayout, read_cache, read_header, transfer_header, write_cache
from .service import Attempt, ExecutorService, Failure


IPC_CLOSED = b"\x01"


@dataclass
class Import:
    request: pb.PrepareImportRequest
    key: tuple[str, str]
    deadline: float
    reservation: str
    secret: str
    staging: int
    state: str = "PREPARED"
    cache: DynamicCache | None = None
    payload_bytes: int = 0
    ref: pb.CacheRef | None = None
    first_token: int | None = None
    writer: asyncio.StreamWriter | None = None
    handle: bytes | None = None
    mapping_attempted: bool = False
    mapping_closed: asyncio.Event | None = None


def loopback(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    if host != "127.0.0.1" or not port.isdecimal() or not 0 <= int(port) <= 65535:
        raise ValueError("KV data plane requires a numeric IPv4 loopback address")
    return host, int(port)


class TransferService(rpc.KVTransferServicer):
    def __init__(self, executor: ExecutorService) -> None:
        self.executor = executor
        self.imports: dict[str, Import] = {}
        self.address = ""
        self.staging_used = 0
        self.server: asyncio.Server | None = None
        self.closing = False
        self.timer: asyncio.Task[None] | None = None
        self.connections: set[asyncio.Task[None]] = set()

    @property
    def layout(self) -> KVLayout:
        layout = self.executor.engine.kv_layout
        return KVLayout(layout.num_layers, layout.num_key_value_heads, layout.head_dim, layout.dtype)

    async def start(self, address: str) -> None:
        host, port = loopback(address)
        self.server = await asyncio.start_server(self._receive, host, port, limit=65536, backlog=8)
        port = self.server.sockets[0].getsockname()[1]
        self.address = f"{host}:{port}"
        self.timer = asyncio.create_task(self._reap())

    async def close(self) -> None:
        self.closing = True
        if self.server is not None:
            self.server.close()
        if self.timer is not None:
            self.timer.cancel()
            await asyncio.gather(self.timer, return_exceptions=True)
        async with self.executor.lock:
            for item in self.imports.values():
                if item.state != "COMMITTED":
                    await self._abort(item)
        pending = set(self.connections)
        if pending and self.executor.slabs is not None:
            # Let cancelled imports attest to closure before tearing down their sockets.
            _, pending = await asyncio.wait(pending, timeout=1)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if self.server is not None:
            await self.server.wait_closed()

    def _status(self, item: Import, *, credentials: bool = False) -> pb.TransferStatus:
        return pb.TransferStatus(
            status=item.state, transfer_id=item.request.transfer_id,
            secret=item.secret if credentials and item.state == "PREPARED" else "",
            data_address=self.address if credentials and item.state == "PREPARED" else "",
            cache_ref=item.ref, payload_bytes=item.payload_bytes,
        )

    async def _lookup(
        self, request: pb.CommitImportRequest | pb.TransferQuery, context: grpc.aio.ServicerContext,
    ) -> Import:
        key = await self.executor._key(request.key, context)
        item = self.imports.get(request.transfer_id)
        if item is None or item.key != key:
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown transfer")
        return item

    async def PrepareImport(
        self, request: pb.PrepareImportRequest, context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        e = self.executor
        key = await e._key(request.key, context)
        if e.role != "decode":
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "import requires the decode role")
        if request.model_revision != e.model_revision or request.layout_id != e.layout_id:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "model or KV layout mismatch")
        remaining = request.deadline_unix_ms / 1000 - time()
        if remaining <= 0:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "transfer deadline expired")
        if (not 1 <= request.budget_ms <= 300_000 or remaining > request.budget_ms / 1000 + 0.25
                or not 1 <= len(request.transfer_id) <= 64
                or not 1 <= len(request.source_epoch) <= 128 or request.source_epoch == e.epoch):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid transfer identity or deadline")
        deadline = asyncio.get_running_loop().time() + min(remaining, request.budget_ms / 1000)
        return await asyncio.shield(self._prepare(request, key, deadline, context))

    async def _prepare(
        self, request: pb.PrepareImportRequest, key: tuple[str, str], deadline: float,
        context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        e = self.executor
        async with e.lock:
            old = self.imports.get(request.transfer_id)
            if old is not None:
                if old.request != request:
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "transfer is already bound")
                return self._status(old, credentials=True)
            if key in e.attempts or any(x.key == key for x in self.imports.values()):
                await context.abort(grpc.StatusCode.ALREADY_EXISTS, "attempt already reserved")
            staging = request.prompt_len * e.engine.kv_bytes_per_token + STAGING_OVERHEAD
            if e.slabs is not None:
                if e.slabs.poisoned:
                    await context.abort(grpc.StatusCode.UNAVAILABLE, "HIP IPC pair needs restart")
                staging = 0
            if len(self.imports) >= 256 or self.staging_used + staging > e.staging_limit_bytes:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "import staging capacity exceeded")
            try:
                def reserve() -> tuple[str, RuntimeStats]:
                    identifier = e.engine.reserve_import(request.prompt_len, request.max_new_tokens)
                    return identifier, e.engine.stats()
                reservation, e.stats = await e.gpu(reserve)
            except CapacityError as error:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(error))
            except ValueError as error:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            item = Import(request, key, deadline, reservation, token_hex(32), staging)
            self.staging_used += staging
            self.imports[request.transfer_id] = item
            return self._status(item, credentials=True)

    async def _receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.closing or len(self.connections) >= 8:
            writer.close()
            return
        task = asyncio.current_task()
        assert task is not None
        self.connections.add(task)
        record = None
        try:
            async with asyncio.timeout(2):
                transfer_id, secret = await read_header(reader)
            async with self.executor.lock:
                candidate = self.imports.get(transfer_id)
                ipc = self.executor.slabs is not None
                allowed = {"PREPARED", "ABORTED"} if ipc else {"PREPARED"}
                if (candidate is None or candidate.state not in allowed or candidate.writer is not None
                        or not compare_digest(secret, candidate.secret)):
                    return
                record = candidate
                if record.state == "PREPARED":
                    record.state = "RECEIVING"
                record.writer = writer
            if ipc:
                await self._receive_ipc(record, reader, writer)
                return
            async with asyncio.timeout_at(record.deadline):
                cache, nbytes = await read_cache(reader, self.layout, record.request.prompt_len)
                if await reader.read(1) != b"":
                    raise ValueError("unexpected bytes after KV digest")
            async with self.executor.lock:
                if record.state == "RECEIVING":
                    record.cache = cache
                    del cache
                    record.payload_bytes = nbytes
                    record.state = "IMPORT_READY"
                    self.executor.network_bytes += nbytes
        except (ValueError, OSError, TimeoutError, asyncio.IncompleteReadError):
            if record is not None:
                async with self.executor.lock:
                    await self._abort(record)
        finally:
            if record is not None:
                async with self.executor.lock:
                    record.writer = None
                    if record.state == "ABORTED":
                        self._clear_staging(record)
            self.connections.discard(task)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    def _manifest(self, epoch: str, key: tuple[str, str], prefix: int, total: int) -> dict[str, object]:
        e = self.executor
        return {"protocol": "hip-ipc-v1", "epoch": epoch, "key": list(key), "prefix": prefix, "total": total,
                "device": e.physical_device_id, "revision": e.model_revision, "layout": e.layout_id,
                "block_size": e.kv_block_size}

    async def _receive_ipc(
        self, item: Import, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        closed = asyncio.Event()
        # Even a transfer cancelled before map must attest that it cannot map later.
        async with asyncio.timeout_at(max(item.deadline, asyncio.get_running_loop().time() + 1)):
            manifest = json.loads(await reader.readline())
            prefix = item.request.prompt_len
            if manifest != self._manifest(item.request.source_epoch, item.key, prefix,
                                          prefix + item.request.max_new_tokens):
                raise ValueError("HIP IPC offer does not match the reservation")
            handle = await reader.readexactly(64)
            if await reader.read(1) != b"":
                raise ValueError("trailing data after HIP IPC handle")
        async with self.executor.lock:
            if item.state == "ABORTED":
                closed.set()
            else:
                item.handle = handle
                item.mapping_closed = closed
                item.payload_bytes = self.layout.payload_bytes(prefix)
                item.state = "IMPORT_READY"
        async with asyncio.timeout_at(max(item.deadline, asyncio.get_running_loop().time()) + 5):
            await closed.wait()
        writer.write(IPC_CLOSED)
        await writer.drain()

    async def ExportCache(
        self, request: pb.ExportCacheRequest, context: grpc.aio.ServicerContext,
    ) -> pb.ExportResult:
        e = self.executor
        key = await e._key(request.key, context)
        if e.role != "prefill" or request.layout_id != e.layout_id:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "export role or layout mismatch")
        try:
            host, port = loopback(request.data_address)
            if port == 0:
                raise ValueError("destination port is required")
        except ValueError as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        export = self._export(request, context, key, host, port)
        return await asyncio.shield(export) if e.slabs is not None else await export

    async def _export(
        self, request: pb.ExportCacheRequest, context: grpc.aio.ServicerContext,
        key: tuple[str, str], host: str, port: int,
    ) -> pb.ExportResult:
        e = self.executor
        async with e.lock:  # Pin the source request and its quota through the final send.
            attempt = e.attempts.get(key)
            if attempt is None or attempt.state != "ready":
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "source cache is unavailable")
            first = attempt.first.result()
            if isinstance(first, Failure) or first.cache_ref != request.cache_ref:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "source cache reference mismatch")

            binding = request.transfer_id, request.data_address, request.secret
            if attempt.export_binding is not None and attempt.export_binding != binding:
                await context.abort(grpc.StatusCode.ALREADY_EXISTS, "source is bound to another transfer")
            if attempt.exported_bytes:
                return pb.ExportResult(payload_bytes=attempt.exported_bytes)
            attempt.export_binding = binding

            if e.slabs is not None:
                return await self._export_ipc(attempt, key, request, host, port, context)

            writer = None
            try:
                async with asyncio.timeout_at(attempt.deadline):
                    cache = await e.gpu(lambda: e.engine.export_cache(attempt.local_id))

                    async def stage_paged(layer: int, kind: int, head: int, start: int, stop: int) -> torch.Tensor:
                        return await e.gpu(lambda: cache.read_slice(layer, kind, head, start, stop).to("cpu"))

                    _, writer = await asyncio.open_connection(host, port)
                    nbytes = await write_cache(
                        writer, cache, request.transfer_id, request.secret, self.layout,
                        stage_paged=stage_paged,
                    )
                    writer.write_eof()
                    await writer.drain()
            except (ValueError, OSError, TimeoutError) as error:
                await context.abort(grpc.StatusCode.UNAVAILABLE, f"KV export failed: {error}")
            finally:
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except OSError:
                        pass
            attempt.exported_bytes = nbytes
            e.network_bytes += nbytes
            return pb.ExportResult(payload_bytes=nbytes)

    async def _export_ipc(
        self, attempt: Attempt, key: tuple[str, str], request: pb.ExportCacheRequest, host: str, port: int,
        context: grpc.aio.ServicerContext,
    ) -> pb.ExportResult:
        e = self.executor
        slabs = e.slabs
        assert slabs is not None
        writer = None
        lease = None
        try:
            async with asyncio.timeout_at(attempt.deadline):
                reader, writer = await asyncio.open_connection(host, port)

            def publish() -> tuple[Lease, bytes]:
                return slabs.publish(e.engine.export_cache(attempt.local_id))

            lease, handle = await e.gpu(publish)
            async with asyncio.timeout_at(attempt.deadline):
                prompt, limit, _, _ = attempt.fingerprint
                manifest = self._manifest(e.epoch, key, len(prompt), len(prompt) + limit)
                writer.write(transfer_header(request.transfer_id, request.secret)
                             + json.dumps(manifest).encode() + b"\n" + handle)
                writer.write_eof()
                await writer.drain()
                task = asyncio.create_task(self._await_ipc_close(lease, reader, writer, attempt.deadline + 10))
                self.connections.add(task)
                task.add_done_callback(self.connections.discard)
                writer = None
        except (ValueError, OSError, TimeoutError, RuntimeError) as error:
            if lease is not None:
                slabs.poisoned = True
            await context.abort(grpc.StatusCode.UNAVAILABLE, f"HIP IPC publish failed: {error}")
        finally:
            if writer is not None:
                writer.close()
        attempt.exported_bytes = self.layout.payload_bytes(len(attempt.fingerprint[0]))
        return pb.ExportResult(payload_bytes=attempt.exported_bytes)

    async def _await_ipc_close(
        self, lease: Lease, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, deadline: float,
    ) -> None:
        e = self.executor
        slabs = e.slabs
        assert slabs is not None
        try:
            async with asyncio.timeout_at(deadline):
                if await reader.readexactly(len(IPC_CLOSED)) != IPC_CLOSED or await reader.read(1) != b"":
                    raise ValueError("invalid HIP IPC close acknowledgement")
            async with e.lock:
                def release() -> RuntimeStats:
                    slabs.acknowledge(lease)
                    return e.engine.stats()

                e.stats = await e.gpu(release)
        except (ValueError, OSError, TimeoutError, asyncio.IncompleteReadError):
            slabs.poisoned = True
            logging.error("HIP IPC close unconfirmed; allocation retained for pair retirement")
        finally:
            writer.close()

    def _install(self, item: Import, token: int, loop: asyncio.AbstractEventLoop) -> tuple[CacheRef, RuntimeStats]:
        e = self.executor
        if e.slabs is None:
            assert item.cache is not None
            ref = e.engine.install_import(item.reservation, item.cache, token, e.eos)
        else:
            slabs, handle, closed = e.slabs, item.handle, item.mapping_closed
            assert handle is not None and closed is not None

            def adopt(total: int, prefix: int) -> PagedCache:
                item.mapping_attempted = True
                return slabs.adopt(total, prefix, handle, lambda: loop.call_soon_threadsafe(closed.set))

            ref = e.engine.install_import(item.reservation, adopt, token, e.eos)
        return ref, e.engine.stats()

    async def CommitImport(
        self, request: pb.CommitImportRequest, context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        item = await self._lookup(request, context)
        return await asyncio.shield(self._commit(item, request.first_token_id, context))

    async def _commit(
        self, item: Import, token: int, context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        e = self.executor
        async with e.lock:
            if item.state == "COMMITTED":
                if token != item.first_token:
                    await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "commit T1 conflict")
                return self._status(item)
            if item.state != "IMPORT_READY":
                return self._status(item)
            if asyncio.get_running_loop().time() >= item.deadline:
                await self._abort(item)
                return self._status(item)
            try:
                loop = asyncio.get_running_loop()
                ref, e.stats = await e.gpu(lambda: self._install(item, token, loop))
            except (ValueError, RuntimeError) as error:
                await self._abort(item)
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            item.ref = pb.CacheRef(
                local_request_id=ref.request_id, local_attempt_id=ref.attempt_id, cache_id=ref.cache_id,
                executor_id=e.executor_id, executor_epoch=e.epoch, owner=ref.owner, version=ref.version,
            )
            item.first_token = token
            item.state = "COMMITTED"
            if e.slabs is not None:
                e.ipc_imports += 1
                item.handle = None
            self._clear_staging(item)
            future = asyncio.get_running_loop().create_future()
            future.set_result(pb.PrefillResult(
                first_token=pb.TokenEvent(token_id=token, token_index=1), cache_ref=item.ref,
            ))
            attempt = Attempt(
                ((), item.request.max_new_tokens, item.request.budget_ms, item.request.deadline_unix_ms),
                item.deadline, future, asyncio.Queue(e.output_queue_size),
                local_id=ref.request_id, state="ready",
            )
            e.attempts[item.key] = e.by_local[ref.request_id] = attempt
            return self._status(item)

    async def QueryTransfer(
        self, request: pb.TransferQuery, context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        item = await self._lookup(request, context)
        return self._status(item)

    async def AbortTransfer(
        self, request: pb.TransferQuery, context: grpc.aio.ServicerContext,
    ) -> pb.TransferStatus:
        item = await self._lookup(request, context)
        return await asyncio.shield(self._abort_rpc(item))

    async def _abort_rpc(self, item: Import) -> pb.TransferStatus:
        async with self.executor.lock:
            if item.state == "COMMITTED":
                attempt = self.executor.attempts.get(item.key)
                if attempt is not None:
                    await self.executor._cancel(attempt, Failure(grpc.StatusCode.CANCELLED, "transfer cancelled"))
            else:
                await self._abort(item)
            return self._status(item)

    def _clear_staging(self, item: Import) -> None:
        self.staging_used -= item.staging
        item.staging = 0
        item.cache = None

    async def _abort(self, item: Import) -> None:
        if item.state in {"ABORTED", "COMMITTED"}:
            return
        item.state = "ABORTED"
        if self.executor.slabs is not None:
            if item.mapping_closed is not None and not item.mapping_attempted:
                item.mapping_closed.set()
            item.handle = None
        elif item.writer is not None:
            item.writer.close()
        else:
            self._clear_staging(item)

        def cancel() -> RuntimeStats:
            e = self.executor
            e.engine.cancel_import(item.reservation)
            return e.engine.stats()

        self.executor.stats = await self.executor.gpu(cancel)

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(0.05)
            async with self.executor.lock:
                now = asyncio.get_running_loop().time()
                for identifier, item in tuple(self.imports.items()):
                    if item.deadline <= now:
                        await self._abort(item)
                    if item.deadline + 5 <= now and item.writer is None:
                        del self.imports[identifier]
