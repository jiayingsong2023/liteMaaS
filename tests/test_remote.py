"""Loopback gRPC integration tests with a seeded tiny Qwen2 on CPU."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import Event
from typing import Any

import grpc
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast

from mini_pd_engine.engine import generate
from mini_pd_engine.remote import runtime_pb2 as pb
from mini_pd_engine.remote import service
from mini_pd_engine.remote.runtime_pb2_grpc import ExecutorStub
from mini_pd_engine.remote.service import serve


RPC_TIMEOUT = 5
PROMPT = (1, 5, 7)


@pytest.fixture
def model() -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=41,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2ForCausalLM(config).eval()


@asynccontextmanager
async def stub_for(
    model: Qwen2ForCausalLM, eos_ids: tuple[int, ...] = (),
    *, prefill_chunk_tokens: int | None = None,
) -> AsyncIterator[ExecutorStub]:
    async with serve(
        "127.0.0.1:0", lambda: (model, eos_ids), model_revision="test", output_queue_size=1,
        prefill_chunk_tokens=prefill_chunk_tokens,
    ) as endpoint:
        async with grpc.aio.insecure_channel(endpoint.address) as channel:
            yield ExecutorStub(channel)


async def describe(stub: ExecutorStub) -> pb.Descriptor:
    return await stub.Describe(pb.DescribeRequest(protocol_version=1), timeout=RPC_TIMEOUT)


async def new_key(stub: ExecutorStub, name: str = "request") -> pb.AttemptKey:
    desc = await describe(stub)
    return pb.AttemptKey(
        protocol_version=1, executor_epoch=desc.executor_epoch,
        request_id=name, attempt_id="attempt",
    )


async def prefill(
    stub: ExecutorStub, key: pb.AttemptKey, limit: int, *, prompt_ids: tuple[int, ...] = PROMPT,
) -> pb.PrefillResult:
    return await stub.SubmitPrefill(
        pb.PrefillRequest(
            key=key, prompt_ids=prompt_ids, max_new_tokens=limit,
            budget_ms=10_000, deadline_unix_ms=int(time.time() * 1000) + 10_000,
        ),
        timeout=RPC_TIMEOUT,
    )


def decode_request(key: pb.AttemptKey, result: pb.PrefillResult) -> pb.DecodeRequest:
    return pb.DecodeRequest(
        key=key, cache_ref=result.cache_ref, first_token_id=result.first_token.token_id,
    )


def assert_idle(desc: pb.Descriptor) -> None:
    assert (desc.active_requests, desc.active_caches, desc.reserved_kv_bytes) == (0, 0, 0)


def test_chunked_prefill_keeps_the_remote_pump_runnable_and_matches_local(
    model: Qwen2ForCausalLM, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = (1, 5, 7, 9, 11, 13, 15)
    expected = generate(model, torch.tensor([prompt]), max_new_tokens=4, eos_token_ids=())
    wake_checks: list[tuple[int, bool]] = []

    class ObservedWake(asyncio.Event):
        def __init__(self, executor: service.ExecutorService) -> None:
            super().__init__()
            self.executor = executor

        async def wait(self) -> bool:
            stats = self.executor.stats
            if stats.active_requests and stats.prefill_chunks and not stats.prefill_steps:
                # A non-final chunk leaves work queued. The next wait should
                # consume a published wake, without waiting for the reaper poll.
                wake_checks.append((stats.prefill_chunks, self.is_set()))
            return await super().wait()

    class ObservedService(service.ExecutorService):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.wake = ObservedWake(self)

    monkeypatch.setattr(service, "ExecutorService", ObservedService)

    async def scenario() -> None:
        async with stub_for(model, prefill_chunk_tokens=2) as stub:
            key = await new_key(stub)
            first = await prefill(stub, key, 4, prompt_ids=prompt)
            snapshot = await describe(stub)
            assert snapshot.prefill_chunk_limit == 2
            assert (snapshot.prefill_chunks, snapshot.prefill_steps) == (4, 1)
            assert snapshot.decode_steps == 0

            request = decode_request(key, first)
            events = [first.first_token]
            events.extend([event async for event in stub.SubmitDecode(request, timeout=RPC_TIMEOUT)])
            assert [event.token_index for event in events] == [1, 2, 3, 4]
            assert tuple(event.token_id for event in events) == expected.token_ids
            assert events[-1].finish_reason == expected.finish_reason
            snapshot = await describe(stub)
            assert (snapshot.prefill_chunks, snapshot.prefill_steps, snapshot.decode_steps) == (4, 1, 3)
            assert_idle(snapshot)

    asyncio.run(scenario())
    assert wake_checks == [(1, True), (2, True), (3, True)]


def test_cancelling_a_remote_partial_prefill_drains_cache_and_reservation(
    model: Qwen2ForCausalLM, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = (1, 5, 7, 9, 11, 13, 15)
    completed_slice = Event()
    release_worker = Event()
    cache_lengths: list[int] = []

    def hold_slice(
        module: torch.nn.Module, args: tuple[Any, ...], output: BaseModelOutputWithPast,
    ) -> None:
        cache_lengths.append(int(output.past_key_values.get_seq_length()))
        completed_slice.set()
        if not release_worker.wait(RPC_TIMEOUT + 2):
            raise TimeoutError("test did not release the prefill worker")

    original_cancel = service.ExecutorService._cancel_rpc

    async def scenario() -> None:
        cancel_arrived = asyncio.Event()

        async def observe_cancel(executor: service.ExecutorService, attempt: service.Attempt) -> None:
            cancel_arrived.set()
            await original_cancel(executor, attempt)

        monkeypatch.setattr(service.ExecutorService, "_cancel_rpc", observe_cancel)
        async with stub_for(model, prefill_chunk_tokens=2) as stub:
            key = await new_key(stub)
            pending = asyncio.create_task(prefill(stub, key, 4, prompt_ids=prompt))
            try:
                assert await asyncio.to_thread(completed_slice.wait, RPC_TIMEOUT)
                cancel = stub.Cancel(pb.CancelRequest(key=key), timeout=RPC_TIMEOUT)
                await asyncio.wait_for(cancel_arrived.wait(), timeout=RPC_TIMEOUT)
            finally:
                release_worker.set()

            assert (await cancel).status == "cancelled"
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await pending
            assert error.value.code() == grpc.StatusCode.CANCELLED

            snapshot = await describe(stub)
            assert (snapshot.prefill_chunks, snapshot.prefill_steps, snapshot.decode_steps) == (1, 0, 0)
            assert_idle(snapshot)

    with model.model.register_forward_hook(hold_slice):
        asyncio.run(scenario())
    assert cache_lengths == [2]


def test_decode_backpressure_releases_a_chunked_request(
    model: Qwen2ForCausalLM, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        read_allowed = asyncio.Event()

        class PausedOutput(asyncio.Queue[pb.TokenEvent | service.Failure]):
            async def get(self) -> pb.TokenEvent | service.Failure:
                await read_allowed.wait()
                return await super().get()

        class PausedService(service.ExecutorService):
            async def _admit(self, attempt: service.Attempt) -> None:
                attempt.output = PausedOutput(maxsize=self.output_queue_size)
                await super()._admit(attempt)

        monkeypatch.setattr(service, "ExecutorService", PausedService)
        async with stub_for(model, prefill_chunk_tokens=2) as stub:
            key = await new_key(stub)
            first = await prefill(stub, key, 8)
            assert (await describe(stub)).prefill_chunks == 2
            call = stub.SubmitDecode(decode_request(key, first), timeout=RPC_TIMEOUT)
            try:
                async with asyncio.timeout(RPC_TIMEOUT):
                    while (snapshot := await describe(stub)).active_requests:
                        await asyncio.sleep(0.01)
                assert_idle(snapshot)
                assert snapshot.decode_steps == 2
            finally:
                read_allowed.set()
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await call.read()
            assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert "client stream too slow" in error.value.details()
            terminal = await prefill(stub, await new_key(stub, "after-backpressure"), 1)
            assert terminal.first_token.finish_reason == "length"
            assert_idle(await describe(stub))

    asyncio.run(scenario())


def test_remote_tokens_match_local_and_finished_attempt_does_not_restart(
    model: Qwen2ForCausalLM,
) -> None:
    expected = generate(model, torch.tensor([PROMPT]), max_new_tokens=4, eos_token_ids=())

    async def scenario() -> None:
        async with stub_for(model) as stub:
            key = await new_key(stub)
            result = await prefill(stub, key, 4)
            assert result.HasField("cache_ref")
            assert result.first_token.token_index == 1
            request = decode_request(key, result)
            remaining = [event async for event in stub.SubmitDecode(request, timeout=RPC_TIMEOUT)]
            assert [event.token_index for event in remaining] == [2, 3, 4]
            assert [event.finish_reason for event in remaining] == ["", "", "length"]
            assert (result.first_token.token_id, *(e.token_id for e in remaining)) == expected.token_ids
            completed = [event async for event in stub.SubmitDecode(request, timeout=RPC_TIMEOUT)]
            assert [event.status for event in completed] == ["finished"]
            desc = await describe(stub)
            assert desc.decode_steps == 3
            assert_idle(desc)

    asyncio.run(scenario())


@pytest.mark.parametrize(("stop_on_eos", "limit", "reason"), [(True, 4, "stop"), (False, 1, "length")])
def test_remote_first_token_can_finish_without_a_cache_handoff(
    model: Qwen2ForCausalLM, stop_on_eos: bool, limit: int, reason: str
) -> None:
    expected = generate(model, torch.tensor([PROMPT]), max_new_tokens=1, eos_token_ids=())

    async def scenario() -> None:
        async with stub_for(model, expected.token_ids if stop_on_eos else ()) as stub:
            key = await new_key(stub)
            result = await prefill(stub, key, limit)
            assert result.first_token.token_id == expected.token_ids[0]
            assert result.first_token.finish_reason == reason
            assert not result.HasField("cache_ref")
            desc = await describe(stub)
            assert desc.decode_steps == 0
            assert_idle(desc)

    asyncio.run(scenario())


def test_active_decode_attempt_rejects_duplicate_and_conflicting_submissions(
    model: Qwen2ForCausalLM,
) -> None:
    entered_later_decode = Event()
    allow_later_decode = Event()
    position = len(PROMPT) + 1

    def hold_later_decode(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        if kwargs["cache_position"][0].item() == position:
            entered_later_decode.set()
            if not allow_later_decode.wait(RPC_TIMEOUT + 2):
                raise TimeoutError("test did not release the blocked decode")

    async def scenario() -> None:
        async with stub_for(model) as stub:
            result = await prefill(stub, key := await new_key(stub), 4)
            request = decode_request(key, result)
            stream = stub.SubmitDecode(request, timeout=10)
            try:
                first_decode = await stream.read()
                assert first_decode.token_index == 2
                assert await asyncio.to_thread(entered_later_decode.wait, RPC_TIMEOUT)

                duplicate = stub.SubmitDecode(request, timeout=RPC_TIMEOUT)
                with pytest.raises(grpc.aio.AioRpcError) as duplicate_error:
                    await duplicate.read()
                assert duplicate_error.value.code() == grpc.StatusCode.ALREADY_EXISTS

                conflict = pb.DecodeRequest()
                conflict.CopyFrom(request)
                conflict.first_token_id += 1
                with pytest.raises(grpc.aio.AioRpcError) as conflict_error:
                    await stub.SubmitDecode(conflict, timeout=RPC_TIMEOUT).read()
                assert conflict_error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            finally:
                allow_later_decode.set()

            assert (await stream.read()).token_index == 3
            assert (await stream.read()).token_index == 4
            assert await stream.read() == grpc.aio.EOF
            desc = await describe(stub)
            assert desc.decode_steps == 3
            assert_idle(desc)

    with model.register_forward_pre_hook(hold_later_decode, with_kwargs=True):
        asyncio.run(scenario())


def test_disconnected_decode_stream_cancels_and_releases_its_attempt(model: Qwen2ForCausalLM) -> None:
    allow_later_decode = Event()
    position = len(PROMPT) + 1

    def hold_later_decode(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        if kwargs["cache_position"][0].item() == position and not allow_later_decode.wait(
            RPC_TIMEOUT + 2
        ):
            raise TimeoutError("test did not release the blocked decode")

    async def scenario() -> None:
        async with stub_for(model) as stub:
            key = await new_key(stub)
            request = decode_request(key, await prefill(stub, key, 16))
            stream = stub.SubmitDecode(request, timeout=10)
            try:
                assert (await stream.read()).token_index == 2
                assert stream.cancel()
                assert await stream.code() == grpc.StatusCode.CANCELLED
            finally:
                allow_later_decode.set()

            async with asyncio.timeout(RPC_TIMEOUT):
                while (desc := await describe(stub)).active_requests:
                    await asyncio.sleep(0.01)
            assert_idle(desc)
            assert desc.decode_steps < 15

            retried = [event async for event in stub.SubmitDecode(request, timeout=RPC_TIMEOUT)]
            assert [event.status for event in retried] == ["cancelled"]

    with model.register_forward_pre_hook(hold_later_decode, with_kwargs=True):
        asyncio.run(scenario())


def test_explicit_cancel_is_idempotent_and_prevents_parked_decode(model: Qwen2ForCausalLM) -> None:
    async def scenario() -> None:
        async with stub_for(model) as stub:
            key = await new_key(stub)
            request = decode_request(key, await prefill(stub, key, 4))
            cancel = pb.CancelRequest(key=key)
            for _ in range(2):
                assert (await stub.Cancel(cancel, timeout=RPC_TIMEOUT)).status == "cancelled"
            events = [event async for event in stub.SubmitDecode(request, timeout=RPC_TIMEOUT)]
            assert [event.status for event in events] == ["cancelled"]
            desc = await describe(stub)
            assert desc.decode_steps == 0
            assert_idle(desc)

    asyncio.run(scenario())


def test_stale_epoch_is_rejected_and_server_can_close_with_parked_cache(model: Qwen2ForCausalLM) -> None:
    async def scenario() -> None:
        async with serve(
            "127.0.0.1:0", lambda: (model, ()), model_revision="test"
        ) as old_endpoint:
            async with grpc.aio.insecure_channel(old_endpoint.address) as channel:
                old_stub = ExecutorStub(channel)
                old_key = await new_key(old_stub)
                old_prefill = await prefill(old_stub, old_key, 4)
                assert (await describe(old_stub)).active_caches == 1

        async with stub_for(model) as restarted:
            assert old_key.executor_epoch != (await describe(restarted)).executor_epoch
            request = decode_request(old_key, old_prefill)
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await restarted.SubmitDecode(request, timeout=RPC_TIMEOUT).read()
            assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert_idle(await describe(restarted))

    asyncio.run(scenario())


def test_expired_prefill_is_rejected_before_admission(model: Qwen2ForCausalLM) -> None:
    async def scenario() -> None:
        async with stub_for(model) as stub:
            key = await new_key(stub, name="expired-unseen-attempt")
            request = pb.PrefillRequest(
                key=key, prompt_ids=PROMPT, max_new_tokens=4,
                budget_ms=10_000, deadline_unix_ms=int(time.time() * 1000) - 100,
            )
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.SubmitPrefill(request, timeout=RPC_TIMEOUT)
            assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            desc = await describe(stub)
            assert desc.prefill_steps == 0
            assert_idle(desc)

    asyncio.run(scenario())


def test_controller_combines_prefill_and_decode_events(model: Qwen2ForCausalLM) -> None:
    from mini_pd_engine.remote.controller import Controller

    expected = generate(model, torch.tensor([PROMPT]), max_new_tokens=4, eos_token_ids=())

    async def scenario() -> None:
        async with serve("127.0.0.1:0", lambda: (model, ()), model_revision="test") as endpoint:
            async with Controller(endpoint.address) as controller:
                events = [
                    event
                    async for event in controller.generate(
                        list(PROMPT), max_new_tokens=4, timeout=RPC_TIMEOUT
                    )
                ]
        assert [event.token_index for event in events] == [1, 2, 3, 4]
        assert tuple(event.token_id for event in events) == expected.token_ids
        assert events[-1].finish_reason == expected.finish_reason

    asyncio.run(scenario())


def test_prefill_replay_preserves_handle_and_parked_expiry_reclaims_cache(
    model: Qwen2ForCausalLM,
) -> None:
    async def scenario() -> None:
        async with stub_for(model) as stub:
            key = await new_key(stub)
            request = pb.PrefillRequest(
                key=key, prompt_ids=PROMPT, max_new_tokens=4,
                budget_ms=500, deadline_unix_ms=int(time.time() * 1000) + 500,
            )
            first = await stub.SubmitPrefill(request, timeout=RPC_TIMEOUT)
            repeat = await stub.SubmitPrefill(request, timeout=RPC_TIMEOUT)
            assert first == repeat and first.HasField("cache_ref")
            assert (await describe(stub)).prefill_steps == 1
            async with asyncio.timeout(RPC_TIMEOUT):
                while (snapshot := await describe(stub)).active_requests:
                    await asyncio.sleep(0.01)
            assert_idle(snapshot)
            assert snapshot.decode_steps == 0
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.SubmitPrefill(request, timeout=RPC_TIMEOUT)
            assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED

    asyncio.run(scenario())


def test_controller_heartbeat_keeps_live_lease_and_expires_after_shutdown(
    model: Qwen2ForCausalLM,
) -> None:
    from contextlib import AsyncExitStack

    from mini_pd_engine.remote.controller import Controller

    async def scenario() -> None:
        async with AsyncExitStack() as server:
            endpoint = await server.enter_async_context(
                serve("127.0.0.1:0", lambda: (model, ()), model_revision="test")
            )
            async with Controller(endpoint.address, heartbeat_seconds=0.05) as controller:
                initial = controller.descriptor
                assert initial is not None
                await asyncio.sleep(0.3)
                assert controller.descriptor == initial
                await server.aclose()
                async with asyncio.timeout(RPC_TIMEOUT):
                    while controller.descriptor is not None:
                        await asyncio.sleep(0.02)

    asyncio.run(scenario())
