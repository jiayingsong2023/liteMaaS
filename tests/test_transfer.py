"""M4 integration tests using two executors and real loopback TCP KV transfer."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Never

import grpc
import pytest
import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from mini_pd_engine import executor as executor_module
from mini_pd_engine.executor import CapacityError
from mini_pd_engine.paged_cache import PagedCache
from mini_pd_engine.remote import runtime_pb2 as pb
from mini_pd_engine.remote.distributed import DeviceBudget, DistributedController
from mini_pd_engine.remote.runtime_pb2_grpc import ExecutorStub, KVTransferStub
from mini_pd_engine.remote.service import Attempt, ExecutorService, serve


RPC_TIMEOUT = 5
PROMPT = (1, 5, 7)
OUTPUT_LIMIT = 4
BYTES_PER_TOKEN = 2 * 1 * 1 * 8 * 4
PAYLOAD_BYTES = len(PROMPT) * BYTES_PER_TOKEN
RESERVATION_BYTES = (len(PROMPT) + OUTPUT_LIMIT) * BYTES_PER_TOKEN


def tiny_model() -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=41,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2ForCausalLM(config).eval()


@torch.inference_mode()
def hf_reference(
    model: Qwen2ForCausalLM, limit: int = OUTPUT_LIMIT,
) -> tuple[tuple[int, ...], tuple[torch.Tensor, ...]]:
    prompt = torch.tensor([PROMPT])
    output = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        generation_config=GenerationConfig(
            do_sample=False, max_new_tokens=limit, pad_token_id=0,
            output_logits=True, return_dict_in_generate=True,
        ),
    )
    return tuple(output.sequences[0, len(PROMPT):].tolist()), output.logits


async def describe(stub: ExecutorStub) -> pb.Descriptor:
    return await stub.Describe(pb.DescribeRequest(protocol_version=1), timeout=RPC_TIMEOUT)


def assert_idle(desc: pb.Descriptor) -> None:
    assert (desc.active_requests, desc.active_caches, desc.reserved_kv_bytes) == (0, 0, 0)


async def await_idle(*stubs: ExecutorStub) -> list[pb.Descriptor]:
    async with asyncio.timeout(RPC_TIMEOUT):
        while True:
            descs = await asyncio.gather(*(describe(stub) for stub in stubs))
            if all((desc.active_requests, desc.active_caches, desc.reserved_kv_bytes) == (0, 0, 0)
                   for desc in descs):
                return descs
            await asyncio.sleep(0.01)


STAGING_BYTES = 8 * 1024 * 1024


def budget_for(
    prefill: int = 8 * RESERVATION_BYTES, decode: int = 8 * RESERVATION_BYTES,
    staging: int = STAGING_BYTES,
) -> DeviceBudget:
    fixed = 1024
    return DeviceBudget(fixed + prefill + decode + staging, fixed, prefill, decode, staging)


@asynccontextmanager
async def endpoints(
    source_model: Qwen2ForCausalLM,
    target_model: Qwen2ForCausalLM,
    budget: DeviceBudget,
    eos_ids: tuple[int, ...] = (),
    *,
    block_sizes: tuple[int, int] = (1, 1),
) -> AsyncIterator[tuple[str, str, ExecutorStub, ExecutorStub, KVTransferStub]]:
    async with AsyncExitStack() as stack:
        source = await stack.enter_async_context(serve(
            "127.0.0.1:0", lambda: (source_model, eos_ids),
            model_revision="test", role="prefill", executor_id="p",
            data_address="127.0.0.1:0", cache_budget_bytes=budget.prefill_kv_bytes,
            staging_limit_bytes=budget.staging_bytes,
            kv_block_size=block_sizes[0],
        ))
        target = await stack.enter_async_context(serve(
            "127.0.0.1:0", lambda: (target_model, eos_ids),
            model_revision="test", role="decode", executor_id="d",
            data_address="127.0.0.1:0", cache_budget_bytes=budget.decode_kv_bytes,
            staging_limit_bytes=budget.staging_bytes,
            kv_block_size=block_sizes[1],
        ))
        source_channel = await stack.enter_async_context(grpc.aio.insecure_channel(source.address))
        target_channel = await stack.enter_async_context(grpc.aio.insecure_channel(target.address))
        yield (source.address, target.address, ExecutorStub(source_channel),
               ExecutorStub(target_channel), KVTransferStub(target_channel))


async def generate_remote(
    controller: DistributedController, limit: int = OUTPUT_LIMIT,
) -> list[pb.TokenEvent]:
    return [
        event
        async for event in controller.generate(list(PROMPT), max_new_tokens=limit, timeout=RPC_TIMEOUT)
    ]


def test_failed_paged_commit_releases_partial_pages_and_allows_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    append = PagedCache.append_layer

    def fail_after_copy(cache: PagedCache, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        append(cache, layer, keys, values)
        raise RuntimeError("injected destination page write failure")

    async def run() -> None:
        source_model, target_model = tiny_model(), tiny_model()
        budget = budget_for()
        async with endpoints(source_model, target_model, budget, block_sizes=(2, 3)) as pair:
            p_addr, d_addr, source, target, _ = pair
            start_p, start_d = await await_idle(source, target)
            async with DistributedController(p_addr, d_addr, budget=budget) as controller:
                with monkeypatch.context() as failure:
                    failure.setattr(PagedCache, "append_layer", fail_after_copy)
                    with pytest.raises(grpc.aio.AioRpcError) as error:
                        await generate_remote(controller)
                    assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
                end_p, end_d = await await_idle(source, target)
                assert (end_p.free_kv_blocks, end_d.free_kv_blocks) == (
                    start_p.free_kv_blocks, start_d.free_kv_blocks,
                )
                assert end_d.decode_steps == 0
                events = await generate_remote(controller)
                expected, _ = hf_reference(source_model)
                assert tuple(event.token_id for event in events) == expected
                end_p, end_d = await await_idle(source, target)
                assert (end_p.free_kv_blocks, end_d.free_kv_blocks) == (
                    start_p.free_kv_blocks, start_d.free_kv_blocks,
                )

    asyncio.run(run())


@pytest.mark.parametrize("block_sizes", [(16, 16), (2, 3), (16, 2), (2, 16)])
def test_commit_ack_loss_recovers_target_handle_and_decodes_once(
    block_sizes: tuple[int, int], monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_model, target_model = tiny_model(), tiny_model()
    expected, reference_logits = hf_reference(source_model)
    target_inputs: list[tuple[int, int]] = []
    target_logits: list[torch.Tensor] = []
    paged_decode = executor_module.paged_decode_step

    def record_target(
        model: Qwen2ForCausalLM, input_ids: torch.Tensor, cache: PagedCache, start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token, logits = paged_decode(model, input_ids, cache, start)
        if model is target_model:
            assert isinstance(cache, PagedCache)
            target_inputs.append((int(input_ids.item()), start))
            target_logits.append(logits.detach().clone())
        return token, logits

    monkeypatch.setattr(executor_module, "paged_decode_step", record_target)

    def reject_target_hf_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> Never:
        pytest.fail("the target must decode directly from imported pages")

    async def scenario() -> None:
        budget = budget_for()
        async with endpoints(source_model, target_model, budget, block_sizes=block_sizes) as pair:
            p_addr, d_addr, source, target, target_kv = pair
            commits: list[tuple[pb.CommitImportRequest, pb.TransferStatus]] = []

            class DroppedAckController(DistributedController):
                async def _commit(
                    self, request: pb.CommitImportRequest, timeout: float,
                ) -> pb.TransferStatus:
                    committed = await super()._commit(request, timeout)
                    commits.append((request, committed))
                    assert committed.status == "COMMITTED"
                    assert committed.payload_bytes == PAYLOAD_BYTES
                    queried = await target_kv.QueryTransfer(
                        pb.TransferQuery(key=request.key, transfer_id=request.transfer_id),
                        timeout=RPC_TIMEOUT,
                    )
                    duplicate = await target_kv.CommitImport(request, timeout=RPC_TIMEOUT)
                    assert queried == duplicate == committed
                    conflict = pb.CommitImportRequest()
                    conflict.CopyFrom(request)
                    conflict.first_token_id += 1
                    with pytest.raises(grpc.aio.AioRpcError) as error:
                        await target_kv.CommitImport(conflict, timeout=RPC_TIMEOUT)
                    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                    assert committed.cache_ref.executor_epoch == request.key.executor_epoch
                    assert committed.cache_ref.owner == "decode"
                    raise TimeoutError("lost commit response after the destination committed")

            async with DroppedAckController(p_addr, d_addr, budget=budget) as controller:
                events = await generate_remote(controller)

            assert len(commits) == 1
            request, committed = commits[0]
            duplicate_decode = pb.DecodeRequest(
                key=request.key, cache_ref=committed.cache_ref, first_token_id=request.first_token_id,
            )
            replay = [event async for event in target.SubmitDecode(duplicate_decode, timeout=RPC_TIMEOUT)]
            assert [event.status for event in replay] == ["finished"]
            assert [event.token_index for event in events] == [1, 2, 3, 4]
            assert tuple(event.token_id for event in events) == expected
            assert events[-1].finish_reason == "length"
            p_desc, d_desc = await await_idle(source, target)
            assert (p_desc.prefill_steps, p_desc.decode_steps) == (1, 0)
            assert (d_desc.prefill_steps, d_desc.decode_steps) == (0, 3)
            assert d_desc.paged_decode_steps == d_desc.decode_steps
            assert p_desc.network_kv_bytes == d_desc.network_kv_bytes == PAYLOAD_BYTES
            for desc, width, quota in zip(
                (p_desc, d_desc), block_sizes, (budget.prefill_kv_bytes, budget.decode_kv_bytes), strict=True,
            ):
                assert desc.kv_block_size == width
                assert desc.free_kv_blocks == quota // (BYTES_PER_TOKEN * width)

        async with endpoints(source_model, target_model, budget) as restarted:
            _, _, _, new_target, _ = restarted
            assert (await describe(new_target)).executor_epoch != duplicate_decode.key.executor_epoch
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await new_target.SubmitDecode(duplicate_decode, timeout=RPC_TIMEOUT).read()
            assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert_idle(await describe(new_target))

    with target_model.register_forward_pre_hook(reject_target_hf_forward):
        asyncio.run(scenario())
    assert target_inputs == [
        (token, len(PROMPT) + offset)
        for offset, token in enumerate(expected[:-1])
    ]
    for actual, expected_logits in zip(target_logits, reference_logits[1:], strict=True):
        torch.testing.assert_close(actual, expected_logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("limit", "force_eos"), [(1, False), (OUTPUT_LIMIT, True)])
def test_terminal_first_token_skips_tcp(limit: int, force_eos: bool) -> None:
    source_model, target_model = tiny_model(), tiny_model()
    expected, _ = hf_reference(source_model, limit=1)
    eos = expected if force_eos else ()

    async def scenario() -> None:
        # A known single-token request needs no destination reservation, even if its quota
        # can only hold one token and therefore cannot import this prompt.
        budget = budget_for() if force_eos else budget_for(decode=BYTES_PER_TOKEN)
        async with endpoints(source_model, target_model, budget, eos) as pair:
            p_addr, d_addr, source, target, _ = pair
            async with DistributedController(p_addr, d_addr, budget=budget) as controller:
                events = await generate_remote(controller, limit)
            assert [(e.token_id, e.token_index, e.finish_reason) for e in events] == [
                (expected[0], 1, "stop" if force_eos else "length"),
            ]
            p_desc, d_desc = await await_idle(source, target)
            assert (p_desc.prefill_steps, d_desc.prefill_steps, d_desc.decode_steps) == (1, 0, 0)
            assert p_desc.network_kv_bytes == d_desc.network_kv_bytes == 0

    asyncio.run(scenario())


def test_cancellation_during_transfer_releases_source_and_target_reservations() -> None:
    async def scenario() -> None:
        budget = budget_for()
        async with endpoints(tiny_model(), tiny_model(), budget) as pair:
            p_addr, d_addr, source, target, _ = pair
            reached_commit = asyncio.Event()

            class PausedController(DistributedController):
                async def _commit(
                    self, request: pb.CommitImportRequest, timeout: float,
                ) -> pb.TransferStatus:
                    reached_commit.set()
                    await asyncio.Future()
                    raise AssertionError("commit should be cancelled while paused")

            async with PausedController(p_addr, d_addr, budget=budget) as controller:
                request = asyncio.create_task(generate_remote(controller))
                try:
                    await asyncio.wait_for(reached_commit.wait(), timeout=RPC_TIMEOUT)
                    p_desc, d_desc = await asyncio.gather(describe(source), describe(target))
                    assert p_desc.reserved_kv_bytes == d_desc.reserved_kv_bytes == RESERVATION_BYTES
                    assert p_desc.network_kv_bytes == PAYLOAD_BYTES
                finally:
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                p_desc, d_desc = await await_idle(source, target)
                assert (p_desc.prefill_steps, d_desc.prefill_steps, d_desc.decode_steps) == (1, 0, 0)

    asyncio.run(scenario())


def test_successful_source_release_uses_remaining_request_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ExecutorService._cancel_rpc

    async def contended_release(service: ExecutorService, attempt: Attempt) -> None:
        if service.role == "prefill":
            await asyncio.sleep(2.1)
        await original(service, attempt)

    monkeypatch.setattr(ExecutorService, "_cancel_rpc", contended_release)

    async def scenario() -> None:
        budget = budget_for()
        async with endpoints(tiny_model(), tiny_model(), budget) as pair:
            p_addr, d_addr, source, target, _ = pair
            async with DistributedController(p_addr, d_addr, budget=budget) as controller:
                assert len(await generate_remote(controller)) == OUTPUT_LIMIT
                await await_idle(source, target)

    asyncio.run(scenario())


@pytest.mark.parametrize("mismatch", ["source model", "layout", "target epoch"])
def test_prepare_rejects_incompatible_or_stale_transfer(mismatch: str) -> None:
    async def scenario() -> None:
        async with endpoints(tiny_model(), tiny_model(), budget_for()) as pair:
            _, _, source, target, target_kv = pair
            p_desc, d_desc = await asyncio.gather(describe(source), describe(target))
            request = pb.PrepareImportRequest(
                key=pb.AttemptKey(
                    protocol_version=1, executor_epoch=d_desc.executor_epoch,
                    request_id="request", attempt_id="attempt",
                ),
                transfer_id="transfer", source_epoch=p_desc.executor_epoch,
                model_revision=p_desc.model_revision, layout_id=p_desc.layout_id,
                prompt_len=len(PROMPT), max_new_tokens=OUTPUT_LIMIT,
                budget_ms=10_000, deadline_unix_ms=int(time.time() * 1000) + 10_000,
            )
            if mismatch == "source model":
                request.model_revision = "another revision"
            elif mismatch == "layout":
                request.layout_id = "another layout"
            else:
                request.key.executor_epoch = "old epoch"

            with pytest.raises(grpc.aio.AioRpcError) as error:
                await target_kv.PrepareImport(request, timeout=RPC_TIMEOUT)
            assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            assert_idle(await describe(source))
            assert_idle(await describe(target))

    asyncio.run(scenario())


@pytest.mark.parametrize("limiting_stage", ["prefill", "decode", "staging"])
def test_dual_admission_rejects_before_prefill_and_reclaims_capacity(limiting_stage: str) -> None:
    async def scenario() -> None:
        budget = budget_for(
            prefill=RESERVATION_BYTES * (1 if limiting_stage == "prefill" else 2),
            decode=RESERVATION_BYTES * (1 if limiting_stage == "decode" else 2),
            staging=3 * 1024 * 1024 if limiting_stage == "staging" else STAGING_BYTES,
        )
        async with endpoints(tiny_model(), tiny_model(), budget) as pair:
            p_addr, d_addr, source, target, _ = pair
            reached_commit = asyncio.Event()
            resume_commit = asyncio.Event()

            class PauseFirstCommit(DistributedController):
                async def _commit(
                    self, request: pb.CommitImportRequest, timeout: float,
                ) -> pb.TransferStatus:
                    if not reached_commit.is_set():
                        reached_commit.set()
                        await asyncio.wait_for(resume_commit.wait(), timeout=RPC_TIMEOUT)
                    return await super()._commit(request, timeout)

            async with PauseFirstCommit(p_addr, d_addr, budget=budget) as controller:
                first = asyncio.create_task(generate_remote(controller))
                try:
                    await asyncio.wait_for(reached_commit.wait(), timeout=RPC_TIMEOUT)
                    expected_capacity_error = (
                        "staging capacity exceeded" if limiting_stage == "staging"
                        else "KV cache budget would be exceeded"
                    )
                    with pytest.raises(CapacityError, match=expected_capacity_error):
                        await generate_remote(controller)
                    p_desc, d_desc = await asyncio.gather(describe(source), describe(target))
                    assert p_desc.prefill_steps == 1
                    assert p_desc.reserved_kv_bytes == d_desc.reserved_kv_bytes == RESERVATION_BYTES
                finally:
                    resume_commit.set()
                    assert len(await first) == OUTPUT_LIMIT

                await await_idle(source, target)
                assert len(await generate_remote(controller)) == OUTPUT_LIMIT
                p_desc, d_desc = await await_idle(source, target)
                assert (p_desc.prefill_steps, d_desc.prefill_steps, d_desc.decode_steps) == (2, 0, 6)
                assert controller.staging_used == 0

    asyncio.run(scenario())


def test_partial_tcp_frame_aborts_import_and_restores_quota() -> None:
    import struct

    async def scenario() -> None:
        async with endpoints(tiny_model(), tiny_model(), budget_for(decode=RESERVATION_BYTES)) as pair:
            p_addr, d_addr, source, target, kv = pair
            p_desc, d_desc = await asyncio.gather(describe(source), describe(target))
            key = pb.AttemptKey(
                protocol_version=1, executor_epoch=d_desc.executor_epoch,
                request_id="partial", attempt_id="test",
            )
            ready = await kv.PrepareImport(pb.PrepareImportRequest(
                key=key, transfer_id="partial-frame", source_epoch=p_desc.executor_epoch,
                model_revision=p_desc.model_revision, layout_id=p_desc.layout_id,
                prompt_len=len(PROMPT), max_new_tokens=OUTPUT_LIMIT,
                budget_ms=10_000, deadline_unix_ms=int(time.time() * 1000) + 10_000,
            ), timeout=RPC_TIMEOUT)
            host, port = ready.data_address.rsplit(":", 1)
            _, writer = await asyncio.open_connection(host, int(port))
            identity, secret = ready.transfer_id.encode(), ready.secret.encode()
            writer.write(struct.pack("!4sBHH", b"PDKV", 1, len(identity), len(secret)) + identity + secret)
            writer.write(b"BH")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            async with asyncio.timeout(RPC_TIMEOUT):
                while (await kv.QueryTransfer(
                    pb.TransferQuery(key=key, transfer_id=ready.transfer_id), timeout=RPC_TIMEOUT,
                )).status != "ABORTED":
                    await asyncio.sleep(0.01)
            assert_idle(await describe(target))
            async with DistributedController(
                p_addr, d_addr, budget=budget_for(decode=RESERVATION_BYTES)
            ) as controller:
                assert len(await generate_remote(controller)) == OUTPUT_LIMIT

    asyncio.run(scenario())
