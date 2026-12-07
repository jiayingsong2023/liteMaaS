# mini-pd-engine

V0.0.3 interleaves chat requests on a single device through separate local Prefill and Decode queues. The model is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The default backend uses BF16 on ROCm. The explicit CPU mode uses FP32.

## Run on Linux x86-64

Install Python 3.12 and ROCm on a supported AMD device, then run from this repository.

```bash
uv sync
uv run mini-pd-engine --prompt "Hello" --max-new-tokens 16
```

The CLI downloads the pinned model on first use if needed. Pass `--model-dir /path/to/Qwen2.5-0.5B-Instruct` or set `MINI_PD_MODEL_DIR` to use a local copy. The loader checks the weights, tokenizer, and configuration against the pinned SHA-256 digests. The CLI accepts up to 128 output tokens and a total context budget of 4,096 tokens after chat templating.

## M2 Shared Runtime

The CLI uses one `SharedExecutor`. Library callers can submit multiple requests, call `step()` to receive one token event at a time, and cancel queued or decoding requests by ID. The executor is driven from one thread. It keeps separate FIFO Prefill and Decode queues, with at most two Decode steps before serving a waiting Prefill by default. Decode requests rotate after each token.

The default mode returns the first token after Handle commit. Set `eager_first_token=True` to receive it before the handoff, which then commits immediately before the first Decode step. An EOS, a request stop predicate, or a one-token limit can complete directly after Prefill in either mode. `TokenEvent` contains raw token IDs and a finish reason. The CLI detokenizes the completed response.

Admission bounds active requests and reserves estimated KV payload bytes from the prompt plus output limit. This accounts for live and queued requests. Physical memory headroom for model weights, workspaces, and DynamicCache growth remains a deployment budget. Check `stats()` for reservations, handoffs, and cleanup.

## M3 gRPC control plane

Run the Executor and the Controller in separate terminals. Both commands accept the same local snapshot path.

```bash
uv run mini-pd-remote --model-dir /path/to/Qwen2.5-0.5B-Instruct serve --device rocm
```

```bash
uv run mini-pd-remote --model-dir /path/to/Qwen2.5-0.5B-Instruct generate --prompt "Hello"
```

The Controller loads the pinned tokenizer and watches the known Executor endpoint with a leased heartbeat. `SubmitPrefill` returns T1 and, when there is more to generate, the committed Handle. `SubmitDecode` claims that attempt and streams T2 onward in one RPC. The Python `Controller.generate()` async iterator exposes the token events. The CLI prints the completed text. The Executor holds all tensors and runs the model on one dedicated thread.

Protocol v1 binds calls to an Executor epoch and a request/attempt ID. Retries of a live Decode receive `ALREADY_EXISTS`. Finished or cancelled Decode retries receive the recorded state. The attempt table has 256 slots and retains terminal records through the request deadline plus five seconds. RPCs are loopback-only. KV tensor transfer and multi-host discovery are separate milestones.

To regenerate checked-in gRPC bindings after editing the schema:

```bash
uv run --with grpcio-tools==1.78.0 python -m grpc_tools.protoc -Isrc \
  --python_out=src --grpc_python_out=src src/mini_pd_engine/remote/runtime.proto
```

## Verify

```bash
uv run pytest -q
uv run python tests/verify_reference.py --device rocm --output /tmp/mini-pd-rocm.json
```

The unit tests use a seeded model with small random weights. The reference script compares the pinned pretrained model against Hugging Face on each generated token and records the raw logits errors and the reference configuration.

[Design v1.2](docs/design.md)
[M0 and M1 verification](docs/verification.md)
