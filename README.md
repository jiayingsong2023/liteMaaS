# mini-pd-engine

V0.0.5 interleaves chat requests on a single device through separate local Prefill and Decode queues. The model is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The default backend uses BF16 on ROCm. The explicit CPU mode uses FP32.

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

## M4 TCP KV transfer

Run a Prefill Executor, a Decode Executor, and one Controller on the same host. The verified workstation settings below use one Radeon 8060S, with two model copies and a combined physical-device budget of 8,192 MiB. The service uses loopback for both gRPC and TCP. Adjust the budget and device limits for the machine before running.

```bash
export MINI_PD_MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct

# Terminal 1
uv run mini-pd-remote serve --role prefill --listen 127.0.0.1:50051 --kv-mib 128
# Terminal 2
uv run mini-pd-remote serve --role decode --listen 127.0.0.1:50052 --kv-mib 128
# Terminal 3
uv run mini-pd-remote distribute --prefill 127.0.0.1:50051 \
  --decode 127.0.0.1:50052 --total-mib 8192 --fixed-mib 5120 \
  --prefill-kv-mib 128 --decode-kv-mib 128 --staging-mib 128 --prompt "Hello"
```

The Controller checks both endpoints' device, model revision and layout, then reserves destination and staging capacity before submitting Prefill. The source holds its local cache while streaming 64 KiB chunks. The destination checks the raw bytes using CRC32C and SHA-256, then commits a new destination-bound reference. A lost Commit ACK triggers a status query. After confirming the commit, the Controller releases the source and starts Decode from T1. The Controller and the destination enforce independent staging limits. The destination currently stages the full received cache in CPU memory before moving it to the device.

## M5 Docker and K3d

The HTTP Gateway accepts greedy, single-choice text requests at `POST /v1/chat/completions`. Set `stream: true` for SSE. The Gateway exposes `/healthz`, `/readyz` and `/metrics`. The deployment exposes the Gateway through a ClusterIP Service. The Executor uses a separate ClusterIP Service, and its ingress policy permits gRPC from this release's Gateway Pods.

Build the two images with Docker. The Gateway image runs tokenization and HTTP on CPU without PyTorch. The Executor image installs the pinned ROCm runtime packages and requires additional build disk space.

```bash
docker build -f deploy/docker/Dockerfile -t mini-pd-engine:m5-rocm .
docker build -f deploy/docker/Dockerfile.gateway -t mini-pd-engine:m5-cpu .
```

If the AMD mirror is unreliable, download the pinned ROCm APT archives separately and pass `--build-context rocm_packages=/path/to/debs` to the Executor build. The Dockerfile checks each archive against SHA-256 from the signed APT index before installation. Pass `--build-context rocm_wheels=/path/to/wheels` to use downloaded AMD PyTorch and Triton wheels. The build checks their hashes against `uv.lock`.

On a Radeon 8060S lab host, export the path to a verified local model snapshot. The cluster script creates either two or four nodes and keeps a separate kubeconfig. Only the GPU agent receives the device mounts. The device plugin exposes one AMD GPU for the Executor to request.

```bash
export MINI_PD_MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct
export KUBECONFIG=/tmp/mini-pd-demo.kubeconfig
deploy/k3d/create.sh mini-pd-demo "$MINI_PD_MODEL_DIR" "$KUBECONFIG" 2 32952

# Import only into the nodes that run each workload.
docker save mini-pd-engine:m5-rocm | docker exec -i k3d-mini-pd-demo-agent-0 ctr -n k8s.io images import -
docker save mini-pd-engine:m5-cpu | docker exec -i k3d-mini-pd-demo-server-0 ctr -n k8s.io images import -

helm upgrade --install mini-pd-engine deploy/helm/mini-pd-engine \
  --namespace mini-pd --wait --timeout 180s
kubectl -n mini-pd port-forward service/mini-pd-engine-gateway 8080:8080
```

In a second terminal run `python3 deploy/k3d/verify_http.py` to check health, JSON completion and SSE parity. Match the Executor supplemental group in Helm values to the group owning your AMD device nodes. For four-node placement, use node count `4`, import the CPU image into `agent-1`, and apply `values-k3d-four-node.yaml` when installing the chart.

## Verify

```bash
uv run pytest -q
uv run python tests/verify_reference.py --device rocm --output /tmp/mini-pd-rocm.json
```

The unit tests use a seeded model with small random weights. The reference script compares the pinned pretrained model against Hugging Face on each generated token and records the raw logits errors and the reference configuration.

[Design v1.2](docs/design.md)
[M0 and M1 verification](docs/verification.md)
