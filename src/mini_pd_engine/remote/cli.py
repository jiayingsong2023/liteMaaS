import argparse
import asyncio
import gc
import os
import signal
import sys
from contextlib import aclosing

import grpc
import torch
from transformers import Qwen2ForCausalLM

from ..engine import generate
from ..model import MODEL_REVISION, encode_prompt, load_model, load_tokenizer
from .controller import Controller
from .distributed import DeviceBudget, DistributedController
from . import VERSION, runtime_pb2 as pb, runtime_pb2_grpc as rpc
from .service import serve
from ..paged_cache import DEFAULT_BLOCK_SIZE
from ..weight_ipc import WeightSlabs


async def _serve(args: argparse.Namespace) -> None:
    weights = None
    if args.weight_manifest_fd is not None:
        if args.device != "rocm" or args.role == "hybrid" or args.allow_pod_ingress:
            raise ValueError("shared weights require a supervised split ROCm executor")
        weights = WeightSlabs(torch.device("cuda", 0))
        os.set_inheritable(args.weight_manifest_fd, False)
    if args.device == "rocm":
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm requires a HIP-enabled PyTorch build and a visible GPU")
        # Match direct inference's HIP initialization before starting the model worker.
        torch.cuda.init()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    def loader() -> tuple[Qwen2ForCausalLM, tuple[int, ...]]:
        if weights is None:
            model, tokenizer = load_model(args.model_dir, args.device)
        else:
            model = weights.load(args.model_dir, args.weight_manifest_fd)
            print(f"{args.role} mapped {weights.nbytes} shared weight bytes", flush=True)
        eos = tuple(model.generation_config.eos_token_id)
        if args.allow_pod_ingress:
            prompt = encode_prompt(tokenizer, "Hello", model.device)
            generate(model, prompt, max_new_tokens=1, eos_token_ids=eos)
        return model, eos

    try:
        async with serve(
            args.listen, loader, model_revision=MODEL_REVISION, role=args.role,
            executor_id=args.executor_id or args.role, data_address=args.data_listen,
            cache_budget_bytes=None if args.kv_mib is None else args.kv_mib * 1024**2,
            staging_limit_bytes=args.staging_mib * 1024**2, allow_pod_ingress=args.allow_pod_ingress,
            prefill_chunk_tokens=args.prefill_chunk_tokens, token_budget=args.token_budget,
            kv_block_size=args.kv_block_size,
            kv_transport=args.kv_transport,
        ) as endpoint:
            print(endpoint.address, flush=True)
            await stop.wait()
    finally:
        if weights is not None:
            os.close(args.weight_manifest_fd)
            # Collect service references after gRPC and the model worker have stopped.
            gc.collect()
            failure = sys.exception()
            try:
                weights.close()
            except RuntimeError as error:
                if failure is None:
                    raise
                failure.add_note(f"IPC mapping will retire with the worker: {error}")


async def _serve_pair(args: argparse.Namespace) -> None:
    if not args.model_dir or args.kv_mib is None or args.kv_mib < 1:
        raise ValueError("pair requires a model directory and a positive per-worker KV budget")
    if (not 1 <= args.prefill_port <= 65535 or not 1 <= args.decode_port <= 65535
            or args.prefill_port == args.decode_port):
        raise ValueError("pair requires two distinct loopback ports")
    if (args.share_weights or args.kv_transport == "hip-ipc") and args.device != "rocm":
        raise ValueError("HIP IPC requires ROCm")
    common = [sys.executable, "-m", "mini_pd_engine.remote.cli",
              "--model-dir", args.model_dir, "serve", "--device", args.device, "--kv-mib", str(args.kv_mib),
              "--staging-mib", str(args.staging_mib), "--kv-block-size", str(args.kv_block_size),
              "--kv-transport", args.kv_transport]
    for flag in ("prefill_chunk_tokens", "token_budget"):
        value = getattr(args, flag)
        if value is not None:
            common.extend(("--" + flag.replace("_", "-"), str(value)))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    children: list[asyncio.subprocess.Process] = []
    channels: list[grpc.aio.Channel] = []
    query = pb.DescribeRequest(protocol_version=VERSION)
    weights = None
    manifest_fd = None
    try:
        if args.share_weights:
            torch.cuda.init()
            weights = WeightSlabs(torch.device("cuda", 0))
            manifest_fd = weights.publish(args.model_dir)
            common.extend(("--weight-manifest-fd", str(manifest_fd)))
            print(f"owner published {weights.nbytes} shared weight bytes in {len(weights.slabs)} slabs", flush=True)
        for role, port in (("prefill", args.prefill_port), ("decode", args.decode_port)):
            address = f"127.0.0.1:{port}"
            children.append(await asyncio.create_subprocess_exec(
                *common, "--role", role, "--listen", address,
                pass_fds=() if manifest_fd is None else (manifest_fd,),
            ))
            channels.append(grpc.aio.insecure_channel(address))
        while not stop.is_set():
            if any(child.returncode is not None for child in children):
                raise RuntimeError("resident Executor exited; retiring the pair")
            states = await asyncio.gather(*(rpc.ExecutorStub(ch).Describe(query, timeout=0.5) for ch in channels),
                                          return_exceptions=True)
            if any(isinstance(state, pb.Descriptor) and state.ipc_poisoned for state in states):
                raise RuntimeError("unconfirmed HIP IPC lease; retiring the pair")
            try:
                await asyncio.wait_for(stop.wait(), 0.5)
            except TimeoutError:
                pass
    finally:
        # The importer must finish or exit before its exporter context goes away.
        for child in reversed(children):
            if child.returncode is None:
                try:
                    child.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(child.wait(), 10)
                except TimeoutError:
                    try:
                        child.kill()
                    except ProcessLookupError:
                        pass
                    await child.wait()
        if manifest_fd is not None:
            os.close(manifest_fd)
        if weights is not None:
            weights.close()
        await asyncio.gather(*(ch.close() for ch in channels))


async def _generate(args: argparse.Namespace) -> None:
    tokenizer = await asyncio.to_thread(load_tokenizer, args.model_dir)
    prompt_ids = encode_prompt(tokenizer, args.prompt, torch.device("cpu"))[0].tolist()
    tokens = []
    if args.command == "distribute":
        budget = DeviceBudget(*(value * 1024**2 for value in (
            args.total_mib, args.fixed_mib, args.prefill_kv_mib, args.decode_kv_mib, args.staging_mib,
        )))
        runtime = DistributedController(args.prefill, args.decode, budget=budget, model_revision=MODEL_REVISION)
    else:
        runtime = Controller(args.endpoint)
    async with runtime as controller:
        if isinstance(controller, Controller) and (
            controller.descriptor is None or controller.descriptor.model_revision != MODEL_REVISION
        ):
            raise RuntimeError("executor model revision does not match the controller tokenizer")
        async with aclosing(
            controller.generate(prompt_ids, max_new_tokens=args.max_new_tokens, timeout=args.timeout)
        ) as events:
            async for event in events:
                tokens.append(event.token_id)
    print(tokenizer.decode(tokens, skip_special_tokens=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 gRPC executor and controller")
    parser.add_argument("--model-dir", default=os.environ.get("MINI_PD_MODEL_DIR"))
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    pair = commands.add_parser("serve-pair")
    pair.add_argument("--prefill-port", default=50051, type=int)
    pair.add_argument("--decode-port", default=50052, type=int)
    pair.add_argument("--share-weights", action="store_true", help="share Qwen BF16 GPU weights via HIP IPC")
    server.add_argument("--listen", default="127.0.0.1:50051")
    server.add_argument("--allow-pod-ingress", action="store_true")
    client = commands.add_parser("generate")
    server.add_argument("--role", choices=("hybrid", "prefill", "decode"), default="hybrid")
    server.add_argument("--executor-id")
    server.add_argument("--data-listen", default="127.0.0.1:0")
    server.add_argument("--weight-manifest-fd", type=int, help=argparse.SUPPRESS)
    for command in (server, pair):
        command.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
        command.add_argument("--kv-mib", type=int)
        command.add_argument("--staging-mib", type=int, default=64)
        command.add_argument("--prefill-chunk-tokens", type=int)
        command.add_argument("--token-budget", type=int)
        command.add_argument("--kv-block-size", type=int, default=DEFAULT_BLOCK_SIZE)
        command.add_argument("--kv-transport", choices=("tcp", "hip-ipc"), default="tcp")
    client.add_argument("--endpoint", default="127.0.0.1:50051")
    distributed = commands.add_parser("distribute")
    distributed.add_argument("--prefill", required=True)
    distributed.add_argument("--decode", required=True)
    for budget in ("total", "fixed", "prefill-kv", "decode-kv", "staging"):
        distributed.add_argument(f"--{budget}-mib", type=int, required=True)
    for command in (client, distributed):
        command.add_argument("--prompt", required=True)
        command.add_argument("--max-new-tokens", type=int, default=16)
        command.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        entry = {"serve": _serve, "serve-pair": _serve_pair}.get(args.command, _generate)
        asyncio.run(entry(args))
    except (ValueError, OSError, RuntimeError, TimeoutError, grpc.RpcError) as error:
        print(f"mini-pd-remote: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
