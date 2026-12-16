from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from time import time
from uuid import uuid4

import grpc

from .. import CapacityError
from . import runtime_pb2 as pb
from . import runtime_pb2_grpc as rpc
from .controller import Controller
from . import STAGING_OVERHEAD, VERSION


@dataclass(frozen=True)
class DeviceBudget:
    total_bytes: int
    fixed_bytes: int
    prefill_kv_bytes: int
    decode_kv_bytes: int
    staging_bytes: int

    def __post_init__(self) -> None:
        if min(self.total_bytes, self.fixed_bytes, self.prefill_kv_bytes, self.decode_kv_bytes) <= 0:
            raise ValueError("device and process budgets must be positive")
        if self.staging_bytes <= 2 * STAGING_OVERHEAD:
            raise ValueError("staging must leave room for both endpoints")
        if self.fixed_bytes + self.prefill_kv_bytes + self.decode_kv_bytes + self.staging_bytes > self.total_bytes:
            raise ValueError("combined process budgets exceed the physical device budget")


class DistributedController:
    """Coordinate two executors on one physical device."""

    def __init__(
        self, prefill_address: str, decode_address: str, *, budget: DeviceBudget, model_revision: str | None = None,
    ) -> None:
        self.prefill_address = prefill_address
        self.decode_address = decode_address
        self.budget = budget
        self.model_revision = model_revision
        self.staging_used = 0
        self.stack = AsyncExitStack()

    async def __aenter__(self) -> DistributedController:
        try:
            self.prefill = await self.stack.enter_async_context(Controller(self.prefill_address))
            self.decode = await self.stack.enter_async_context(Controller(self.decode_address))
            self.source_transfer = rpc.KVTransferStub(self.prefill.channel)
            self.target_transfer = rpc.KVTransferStub(self.decode.channel)
            await self.describe()
        except BaseException:
            await self.stack.aclose()
            raise
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.stack.aclose()

    async def describe(self) -> tuple[pb.Descriptor, pb.Descriptor]:
        if self.prefill.descriptor is None or self.decode.descriptor is None:
            raise RuntimeError("an executor lease has expired")
        request = pb.DescribeRequest(protocol_version=VERSION)
        p, d = await asyncio.gather(
            self.prefill.stub.Describe(request, timeout=2), self.decode.stub.Describe(request, timeout=2),
        )
        if p.role != "prefill" or d.role != "decode" or p.executor_epoch == d.executor_epoch:
            raise ValueError("two distinct prefill and decode executors are required")
        if p.model_revision != d.model_revision or p.layout_id != d.layout_id:
            raise ValueError("executor model or KV layout mismatch")
        if self.model_revision is not None and p.model_revision != self.model_revision:
            raise ValueError("executor revision does not match the controller tokenizer")
        if not p.physical_device_id or p.physical_device_id != d.physical_device_id:
            raise ValueError("M4 requires both executors to report the same physical device")
        if (p.kv_transport or "tcp") != (d.kv_transport or "tcp"):
            raise ValueError("executors must agree on the KV transport")
        if p.kv_transport == "hip-ipc" and (p.kv_block_size != d.kv_block_size or p.ipc_poisoned or d.ipc_poisoned):
            raise RuntimeError("HIP IPC pair has incompatible page sizes or needs restart")
        if (not 0 < p.cache_budget_bytes <= self.budget.prefill_kv_bytes
                or not 0 < d.cache_budget_bytes <= self.budget.decode_kv_bytes
                or d.staging_limit_bytes > self.budget.staging_bytes):
            raise ValueError("executor quotas do not fit the physical device budget")
        return p, d

    async def _import_ready(self, query: pb.TransferQuery, deadline: float) -> int:
        clock = asyncio.get_running_loop().time
        while clock() < deadline:
            state = await self.target_transfer.QueryTransfer(query, timeout=min(1, max(0, deadline - clock())))
            if state.status == "IMPORT_READY":
                return state.payload_bytes
            if state.status not in {"PREPARED", "RECEIVING"}:
                raise RuntimeError(f"KV transfer ended in state {state.status}")
            await asyncio.sleep(min(0.01, max(0, deadline - clock())))
        raise TimeoutError("destination did not validate the KV payload before the deadline")

    async def _commit(self, request: pb.CommitImportRequest, timeout: float) -> pb.TransferStatus:
        return await self.target_transfer.CommitImport(request, timeout=timeout)

    async def _confirm(
        self, request: pb.CommitImportRequest, query: pb.TransferQuery, deadline: float,
    ) -> pb.TransferStatus:
        clock = asyncio.get_running_loop().time
        while clock() < deadline:
            remaining = deadline - clock()
            try:
                state = await self._commit(request, min(remaining, 1.0))
            except (TimeoutError, grpc.aio.AioRpcError) as error:
                if isinstance(error, grpc.aio.AioRpcError) and error.code() not in {
                    grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE
                }:
                    raise
                remaining = deadline - clock()
                if remaining <= 0:
                    break
                try:
                    state = await self.target_transfer.QueryTransfer(query, timeout=min(remaining, 1.0))
                except grpc.aio.AioRpcError as query_error:
                    if query_error.code() not in {
                        grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE
                    }:
                        raise
                    continue
            if state.status == "COMMITTED":
                if not state.HasField("cache_ref") or state.cache_ref.executor_epoch != query.key.executor_epoch:
                    raise RuntimeError("commit did not return a destination cache reference")
                return state
            if state.status not in {"PREPARED", "RECEIVING", "IMPORT_READY"}:
                raise RuntimeError(f"KV transfer ended in state {state.status}")
            await asyncio.sleep(min(0.01, max(0, deadline - clock())))
        raise TimeoutError("destination commit could not be confirmed before the deadline")

    async def _release_source(self, key: pb.AttemptKey, *, timeout: float = 2) -> None:
        await self.prefill.stub.Cancel(pb.CancelRequest(key=key), timeout=timeout)

    async def _cleanup(self, source: pb.AttemptKey, query: pb.TransferQuery) -> None:
        await asyncio.gather(
            self._release_source(source),
            self.target_transfer.AbortTransfer(query, timeout=2),
            return_exceptions=True,
        )

    async def generate(
        self, prompt_ids: Sequence[int], *, max_new_tokens: int, timeout: float = 30,
    ) -> AsyncIterator[pb.TokenEvent]:
        if not 0 < timeout <= 300 or not 1 <= max_new_tokens <= 128:
            raise ValueError("invalid timeout or output limit")
        p, d = await self.describe()
        clock = asyncio.get_running_loop().time
        deadline = clock() + timeout
        wall_deadline = int((time() + timeout) * 1000)
        budget_ms = max(1, int(timeout * 1000))
        request_id, attempt_id = uuid4().hex, uuid4().hex
        source = pb.AttemptKey(
            protocol_version=VERSION, executor_epoch=p.executor_epoch, request_id=request_id, attempt_id=attempt_id,
        )
        target = pb.AttemptKey(
            protocol_version=VERSION, executor_epoch=d.executor_epoch, request_id=request_id, attempt_id=attempt_id,
        )
        query = pb.TransferQuery(key=target, transfer_id=uuid4().hex)
        staging = 0
        complete = False
        call = None
        try:
            prepared = None
            if max_new_tokens > 1:
                desired = (0 if d.kv_transport == "hip-ipc"
                           else len(prompt_ids) * d.kv_bytes_per_token + 2 * STAGING_OVERHEAD)
                if self.staging_used + desired > self.budget.staging_bytes:
                    raise CapacityError("controller staging capacity exceeded")
                self.staging_used += desired
                staging = desired
                prepared = await self.target_transfer.PrepareImport(
                    pb.PrepareImportRequest(
                        key=target, transfer_id=query.transfer_id, source_epoch=p.executor_epoch,
                        model_revision=p.model_revision, layout_id=p.layout_id, prompt_len=len(prompt_ids),
                        max_new_tokens=max_new_tokens, budget_ms=budget_ms, deadline_unix_ms=wall_deadline,
                    ),
                    timeout=max(0, deadline - clock()),
                )
                if prepared.status != "PREPARED" or not prepared.secret:
                    raise RuntimeError("destination did not reserve the transfer")

            first = await self.prefill.stub.SubmitPrefill(
                pb.PrefillRequest(
                    key=source, prompt_ids=prompt_ids, max_new_tokens=max_new_tokens,
                    budget_ms=budget_ms, deadline_unix_ms=wall_deadline,
                ),
                timeout=max(0, deadline - clock()),
            )
            if first.first_token.finish_reason:
                if prepared is not None:
                    await self.target_transfer.AbortTransfer(query, timeout=max(0, deadline - clock()))
                complete = True
                yield first.first_token
                return
            assert prepared is not None
            exported = await self.source_transfer.ExportCache(
                pb.ExportCacheRequest(
                    key=source, cache_ref=first.cache_ref, transfer_id=query.transfer_id,
                    secret=prepared.secret, data_address=prepared.data_address, layout_id=p.layout_id,
                ),
                timeout=max(0, deadline - clock()),
            )
            received = await self._import_ready(query, deadline)
            if not received or received != exported.payload_bytes:
                raise RuntimeError("destination validated an unexpected KV payload size")
            committed = await self._confirm(
                pb.CommitImportRequest(key=target, transfer_id=query.transfer_id, first_token_id=first.first_token.token_id),
                query, deadline,
            )
            if committed.payload_bytes != exported.payload_bytes or not committed.payload_bytes:
                raise RuntimeError("destination committed an unexpected KV payload size")
            # A TCP exporter may still hold the Prefill lock for another request.
            await self._release_source(source, timeout=max(0, deadline - clock()))
            self.staging_used -= staging
            staging = 0
            yield first.first_token
            call = self.decode.stub.SubmitDecode(
                pb.DecodeRequest(key=target, cache_ref=committed.cache_ref, first_token_id=first.first_token.token_id),
                timeout=max(0, deadline - clock()),
            )
            expected = 2
            async for event in call:
                if event.token_index != expected:
                    raise RuntimeError(f"unexpected decode event: {event.status or event.token_index}")
                expected += 1
                complete = bool(event.finish_reason)
                yield event
            if not complete:
                raise RuntimeError("decode stream ended without a terminal token")
        except grpc.aio.AioRpcError as error:
            if error.code() == grpc.StatusCode.RESOURCE_EXHAUSTED:
                raise CapacityError(error.details()) from error
            raise
        finally:
            if call is not None and not call.done():
                call.cancel()
            try:
                if not complete:
                    await asyncio.shield(self._cleanup(source, query))
            finally:
                self.staging_used -= staging
