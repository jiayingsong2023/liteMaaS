from __future__ import annotations

import asyncio
from dataclasses import dataclass
from secrets import compare_digest, token_hex
from time import time

import grpc
import torch
from transformers import DynamicCache

from ..paged_cache import PagedCache

from ..cache import CacheRef
from ..executor import CapacityError, RuntimeStats
from . import runtime_pb2 as pb
from . import runtime_pb2_grpc as rpc
from .kv_wire import KVLayout, read_cache, read_header, write_cache
from .service import Attempt, ExecutorService, Failure


STAGING_OVERHEAD = 1024 * 1024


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
        if self.server is None:
            return
        self.server.close()
        await self.server.wait_closed()
        if self.timer is not None:
            self.timer.cancel()
            await asyncio.gather(self.timer, return_exceptions=True)
        async with self.executor.lock:
            for item in self.imports.values():
                if item.state != "COMMITTED":
                    await self._abort(item)
        pending = tuple(self.connections)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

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
        if len(self.connections) >= 8:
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
                if (candidate is None or candidate.state != "PREPARED"
                        or not compare_digest(secret, candidate.secret)):
                    return
                record = candidate
                record.state = "RECEIVING"
                record.writer = writer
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

            async def stage(tensor: torch.Tensor) -> torch.Tensor:
                return await e.gpu(lambda: tensor.to("cpu").contiguous())

            writer = None
            try:
                async with asyncio.timeout_at(attempt.deadline):
                    cache = await e.gpu(lambda: e.engine.export_cache(attempt.local_id))

                    async def stage_paged(layer: int, kind: int, head: int, start: int, stop: int) -> torch.Tensor:
                        assert isinstance(cache, PagedCache)
                        return await e.gpu(lambda: cache.read_slice(layer, kind, head, start, stop).to("cpu"))

                    assert isinstance(cache, (DynamicCache, PagedCache))
                    _, writer = await asyncio.open_connection(host, port)
                    nbytes = await write_cache(
                        writer, cache, request.transfer_id, request.secret, self.layout,
                        stage=stage, stage_paged=stage_paged,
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

    def _install(self, item: Import, token: int) -> tuple[CacheRef, RuntimeStats]:
        e = self.executor
        assert item.cache is not None
        cache = item.cache
        if e.device.type != "cpu" and not e.engine.paged_kv:
            device_cache = DynamicCache()
            for index, layer in enumerate(cache.layers):
                device_cache.update(layer.keys.to(e.device), layer.values.to(e.device), index)
            cache = device_cache
        ref = e.engine.install_import(item.reservation, cache, token, e.eos)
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
                ref, e.stats = await e.gpu(lambda: self._install(item, token))
            except (ValueError, RuntimeError) as error:
                await self._abort(item)
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            item.ref = pb.CacheRef(
                local_request_id=ref.request_id, local_attempt_id=ref.attempt_id, cache_id=ref.cache_id,
                executor_id=e.executor_id, executor_epoch=e.epoch, owner=ref.owner, version=ref.version,
            )
            item.first_token = token
            item.state = "COMMITTED"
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
        if item.writer is not None:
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
