"""Exercise live page recovery from inside the K3d Gateway Pod."""

import argparse
import asyncio
import json
import sys
from time import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import grpc

from mini_pd_engine.remote import runtime_pb2 as pb
from mini_pd_engine.remote.controller import Controller, VERSION
from mini_pd_engine.tokenizer import MODEL_ID


def snapshot(desc: pb.Descriptor) -> dict[str, int | bool]:
    fields = (
        "active_requests", "active_caches", "reserved_kv_bytes", "prefill_steps", "prefill_chunks",
        "decode_steps", "paged_decode_steps", "kv_block_size", "free_kv_blocks", "paged_decode_enabled",
    )
    return {name: getattr(desc, name) for name in fields}


def rejected_http(endpoint: str, text: str) -> dict:
    body = json.dumps({
        "model": MODEL_ID, "messages": [{"role": "user", "content": text}], "max_tokens": 32, "stream": True,
    }).encode()
    request = Request(endpoint.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=5):
            raise RuntimeError("a fifth active request was admitted")
    except HTTPError as error:
        with error:
            result = {"status": error.code, "body": json.load(error)}
    if result["status"] != 429 or "active request limit" not in result["body"].get("detail", ""):
        raise RuntimeError(f"unexpected overload response: {result}")
    return result


async def verify(executor: str, endpoint: str, prompts: dict) -> dict:
    async with Controller(executor) as controller:
        stub = controller.stub

        async def describe() -> pb.Descriptor:
            return await stub.Describe(pb.DescribeRequest(protocol_version=VERSION), timeout=3)

        initial = await describe()
        assert initial.paged_decode_enabled and initial.kv_block_size == 16 and initial.free_kv_blocks > 0

        def idle(desc: pb.Descriptor) -> None:
            assert (desc.active_requests, desc.active_caches, desc.reserved_kv_bytes) == (0, 0, 0)
            assert desc.free_kv_blocks == initial.free_kv_blocks

        def key() -> pb.AttemptKey:
            return pb.AttemptKey(
                protocol_version=VERSION, executor_epoch=initial.executor_epoch,
                request_id=uuid4().hex, attempt_id=uuid4().hex,
            )

        def prefill(attempt: pb.AttemptKey, length: str, limit: int):
            budget_ms = 20000
            return stub.SubmitPrefill(pb.PrefillRequest(
                key=attempt, prompt_ids=prompts[length]["input_ids"], max_new_tokens=limit,
                budget_ms=budget_ms, deadline_unix_ms=int(time() * 1000) + budget_ms,
            ), timeout=20)

        async def cancel(attempt: pb.AttemptKey) -> pb.CancelResult:
            return await stub.Cancel(pb.CancelRequest(key=attempt), timeout=5)

        idle(initial)
        long = key()
        pending = prefill(long, "3968", 128)
        try:
            async with asyncio.timeout(5):
                while True:
                    partial = await describe()
                    if partial.prefill_chunks > initial.prefill_chunks:
                        break
                    await asyncio.sleep(0.01)
            assert partial.prefill_steps == initial.prefill_steps and partial.active_caches == 1
            assert partial.free_kv_blocks < initial.free_kv_blocks
            assert (await cancel(long)).status == "cancelled"
            try:
                await pending
            except grpc.aio.AioRpcError as error:
                assert error.code() == grpc.StatusCode.CANCELLED
            else:
                raise RuntimeError("Prefill returned a token after cancellation")
        finally:
            pending.cancel()
        after_prefill_cancel = await describe()
        idle(after_prefill_cancel)
        assert after_prefill_cancel.prefill_steps == initial.prefill_steps

        decoding = key()
        first = await prefill(decoding, "1024", 128)
        stream = stub.SubmitDecode(pb.DecodeRequest(
            key=decoding, cache_ref=first.cache_ref, first_token_id=first.first_token.token_id,
        ), timeout=10)
        try:
            assert (await stream.read()).token_index == 2
            assert (await cancel(decoding)).status == "cancelled"
        finally:
            stream.cancel()
        after_decode_cancel = await describe()
        idle(after_decode_cancel)
        assert after_decode_cancel.paged_decode_steps > after_prefill_cancel.paged_decode_steps
        assert after_decode_cancel.paged_decode_steps == after_decode_cancel.decode_steps

        parked = [key() for _ in range(4)]
        try:
            results = await asyncio.gather(*(prefill(attempt, "128", 32) for attempt in parked))
            assert all(item.HasField("cache_ref") for item in results)
            saturated = await describe()
            assert saturated.active_requests == saturated.active_caches == 4
            denied = await asyncio.to_thread(rejected_http, endpoint, prompts["128"]["text"])
        finally:
            await asyncio.gather(*(cancel(item) for item in parked), return_exceptions=True)
        after_overload = await describe()
        idle(after_overload)
        recovered = [event async for event in controller.generate(prompts["128"]["input_ids"], max_new_tokens=4)]
        assert len(recovered) == 4 and recovered[-1].finish_reason == "length"
        near_tie = {}
        for length in ("128", "512"):
            events = [event async for event in controller.generate(prompts[length]["input_ids"], max_new_tokens=128)]
            near_tie[length] = {
                "token_ids": [event.token_id for event in events], "finish": events[-1].finish_reason,
            }
        final = await describe()
        idle(final)
        return {
            "initial": snapshot(initial), "partial_prefill": snapshot(partial),
            "after_prefill_cancel": snapshot(after_prefill_cancel),
            "after_decode_cancel": snapshot(after_decode_cancel), "saturated": snapshot(saturated),
            "overload_http": denied, "after_overload": snapshot(after_overload),
            "recovered_token_ids": [event.token_id for event in recovered],
            "near_tie_live_tokens": near_tie, "final": snapshot(final),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor", default="mini-pd-engine-executor:50051")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(verify(args.executor, args.endpoint, json.load(sys.stdin))), indent=2))
