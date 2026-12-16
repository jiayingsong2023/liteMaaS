from __future__ import annotations

import asyncio
from time import time
from collections.abc import AsyncIterator, Sequence
from uuid import uuid4

import grpc

from . import runtime_pb2 as pb
from . import runtime_pb2_grpc as rpc
from .registry import ExecutorDescriptor, Registry
from . import VERSION


class Controller:
    """Discover a known executor, submit Prefill, then consume its Decode stream."""

    def __init__(self, address: str, *, heartbeat_seconds: float = 1, require_ready: bool = True) -> None:
        if not 0 < heartbeat_seconds <= 10:
            raise ValueError("heartbeat interval must be in (0, 10]")
        self.address = address
        self.require_ready = require_ready
        self.heartbeat_seconds = heartbeat_seconds
        self.registry = Registry(lease_seconds=3 * heartbeat_seconds)
        self.executor_id = ""

    async def __aenter__(self) -> Controller:
        self.channel = grpc.aio.insecure_channel(
            self.address, options=(("grpc.enable_retries", 0),),
        )
        self.stub = rpc.ExecutorStub(self.channel)
        try:
            if self.require_ready:
                await self._refresh(timeout=5)
        except BaseException:
            await self.channel.close()
            raise
        self.heartbeat = asyncio.create_task(self._heartbeat())
        return self

    async def __aexit__(self, *args: object) -> None:
        self.heartbeat.cancel()
        await asyncio.gather(self.heartbeat, return_exceptions=True)
        await self.channel.close()

    async def _refresh(self, timeout: float) -> None:
        reply = await self.stub.Describe(pb.DescribeRequest(protocol_version=VERSION), timeout=timeout)
        self.executor_id = reply.executor_id
        descriptor = ExecutorDescriptor(
            executor_id=reply.executor_id, epoch=reply.executor_epoch, endpoint=self.address,
            model_revision=reply.model_revision, role=reply.role,
        )
        if self.registry.resolve(descriptor.executor_id) != descriptor:
            self.registry.register(descriptor)
        else:
            self.registry.heartbeat(descriptor.executor_id, descriptor.epoch)

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_seconds)
            try:
                await self._refresh(timeout=self.heartbeat_seconds)
            except grpc.aio.AioRpcError:
                # A missed response leaves the existing lease to expire.
                continue

    @property
    def descriptor(self) -> ExecutorDescriptor | None:
        return self.registry.resolve(self.executor_id)

    async def generate(
        self, prompt_ids: Sequence[int], *, max_new_tokens: int, timeout: float = 30,
    ) -> AsyncIterator[pb.TokenEvent]:
        if not 0 < timeout <= 300:
            raise ValueError("timeout must be in (0, 300]")
        descriptor = self.descriptor
        if descriptor is None:
            raise RuntimeError("executor lease expired")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        key = pb.AttemptKey(
            protocol_version=VERSION, executor_epoch=descriptor.epoch,
            request_id=uuid4().hex, attempt_id=uuid4().hex,
        )
        complete = False
        call = None
        try:
            first = await self.stub.SubmitPrefill(
                pb.PrefillRequest(
                    key=key, prompt_ids=prompt_ids, max_new_tokens=max_new_tokens,
                    budget_ms=max(1, int(timeout * 1000)),
                    deadline_unix_ms=int((time() + timeout) * 1000),
                ),
                timeout=timeout,
            )
            complete = bool(first.first_token.finish_reason)
            yield first.first_token
            if complete:
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("generation deadline exceeded before decode")
            call = self.stub.SubmitDecode(
                pb.DecodeRequest(key=key, cache_ref=first.cache_ref, first_token_id=first.first_token.token_id),
                timeout=remaining,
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
        finally:
            if call is not None and not call.done():
                call.cancel()
            if not complete:
                try:
                    await self.stub.Cancel(pb.CancelRequest(key=key), timeout=1)
                except grpc.aio.AioRpcError:
                    pass
