# liteMaaS

liteMaaS is a single-GPU inference project for AMD ROCm. It includes a Qwen2.5 chat service and an experimental Qwen4-35B-A3B Q4_K_M runtime with paged KV, continuous batching and tenant-scoped prefix reuse. The Qwen4 runtime has been tested on a Radeon 8060S. Its [mixed-load results](docs/verification.md#m135-mixed-service-replay) cover in-process requests. Qwen4 gateway integration is planned for M14.

The default CLI runs Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775` with separate Prefill and Decode queues. It uses BF16 on ROCm and FP32 in explicit CPU mode.

[liteMaaS 实施路线图 M9–M25（中文）](docs/maas-roadmap.zh-CN.md) · [M9 验收](docs/verification.md#m9-qwen4-runtime) · [M10 分页 KV](docs/verification.md#m10-qwen4-paged-memory) · [M11 连续批处理](docs/verification.md#m11-batched-decode) · [M12 并发引擎验收](docs/maas-roadmap.zh-CN.md#m12) · [统一验收](docs/maas-roadmap.zh-CN.md#统一验收)

推理性能优化复盘与方法论（中文） · [Markdown](docs/inference-performance-retrospective.zh-CN.md) · [Interactive HTML](docs/inference-performance-retrospective.zh-CN.html)

The retrospective covers the service and Qwen4 experiments, rejected changes, measurement boundaries and correctness checks.

## Run on Linux x86-64

Install Python 3.12 and ROCm on a supported AMD device, then run from this repository.

```bash
git clone https://github.com/jiayingsong2023/liteMaaS.git
cd liteMaaS
uv sync --locked
uv run litemaas --prompt "Hello" --max-new-tokens 16
```

The CLI downloads the pinned model on first use if needed. Pass `--model-dir /path/to/Qwen2.5-0.5B-Instruct` or set `LITEMAAS_MODEL_DIR` to use a local copy. The loader checks the weights, tokenizer, and configuration against the pinned SHA-256 digests. The CLI accepts up to 128 output tokens and a total context budget of 4,096 tokens after chat templating.

### Upgrading an existing checkout

Run `uv sync --locked` from the repository root. Use `import litemaas` in Python and the commands `litemaas`, `litemaas-remote` and `litemaas-openai`. Update model configuration to `LITEMAAS_MODEL_DIR`, monitoring queries to the `litemaas_` metric prefix, and deployment manifests to the [renamed Helm chart](deploy/helm/litemaas) and `litemaas.io/role` node label. Existing clusters are unchanged. The gRPC service keeps its original `mini_pd.v1.Executor` wire name for compatibility. Historical benchmark files retain the names used at measurement time.

## M2 Shared Runtime

The CLI uses one `SharedExecutor`. Library callers can submit multiple requests, call `step()` to receive one token event at a time, and cancel queued or decoding requests by ID. The executor is driven from one thread. It keeps separate FIFO Prefill and Decode queues, with at most two Decode steps before serving a waiting Prefill by default. Decode requests rotate after each token.

The default mode returns the first token after Handle commit. Set `eager_first_token=True` to receive it before the handoff, which then commits immediately before the first Decode step. An EOS, a request stop predicate, or a one-token limit can complete directly after Prefill in either mode. `TokenEvent` contains raw token IDs and a finish reason. The CLI detokenizes the completed response.

Admission bounds active requests and reserves estimated KV payload bytes from the prompt plus output limit. This accounts for live and queued requests. Physical memory headroom for model weights, workspaces, and DynamicCache growth remains a deployment budget. Check `stats()` for reservations, handoffs, and cleanup.

## M3 gRPC control plane

Run the Executor and the Controller in separate terminals. Both commands accept the same local snapshot path.

```bash
uv run litemaas-remote --model-dir /path/to/Qwen2.5-0.5B-Instruct serve --device rocm
```

```bash
uv run litemaas-remote --model-dir /path/to/Qwen2.5-0.5B-Instruct generate --prompt "Hello"
```

The Controller loads the pinned tokenizer and watches the known Executor endpoint with a leased heartbeat. `SubmitPrefill` returns T1 and, when there is more to generate, the committed Handle. `SubmitDecode` claims that attempt and streams T2 onward in one RPC. The Python `Controller.generate()` async iterator exposes the token events. The CLI prints the completed text. The Executor holds all tensors and runs the model on one dedicated thread.

Protocol v1 binds calls to an Executor epoch and a request/attempt ID. Retries of a live Decode receive `ALREADY_EXISTS`. Finished or cancelled Decode retries receive the recorded state. The attempt table has 256 slots and retains terminal records through the request deadline plus five seconds. RPCs are loopback-only. KV tensor transfer and multi-host discovery are separate milestones.

To regenerate checked-in gRPC bindings after editing the schema:

```bash
uv run --with grpcio-tools==1.78.0 python -m grpc_tools.protoc -Isrc \
  --python_out=src --grpc_python_out=src src/litemaas/remote/runtime.proto
```

## M4 TCP KV transfer

Run a Prefill Executor, a Decode Executor, and one Controller on the same host. The verified workstation settings below use one Radeon 8060S, with two model copies and a combined physical-device budget of 8,192 MiB. The service uses loopback for both gRPC and TCP. Adjust the budget and device limits for the machine before running.

```bash
export LITEMAAS_MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct

# Terminal 1
uv run litemaas-remote serve --role prefill --listen 127.0.0.1:50051 --kv-mib 128
# Terminal 2
uv run litemaas-remote serve --role decode --listen 127.0.0.1:50052 --kv-mib 128
# Terminal 3
uv run litemaas-remote distribute --prefill 127.0.0.1:50051 \
  --decode 127.0.0.1:50052 --total-mib 8192 --fixed-mib 5120 \
  --prefill-kv-mib 128 --decode-kv-mib 128 --staging-mib 128 --prompt "Hello"
```

The Controller checks both endpoints' device, model revision and layout, then reserves destination and staging capacity before submitting Prefill. The source holds its local cache while streaming 64 KiB chunks. The destination checks the raw bytes using CRC32C and SHA-256, then commits a new destination-bound reference. A lost Commit ACK triggers a status query. After confirming the commit, the Controller releases the source and starts Decode from T1. The Controller and the destination enforce independent staging limits. The destination currently stages the full received cache in CPU memory before moving it to the device.

## M5 Docker and K3d

The HTTP Gateway accepts greedy, single-choice text requests at `POST /v1/chat/completions`. Set `stream: true` for SSE. The Gateway exposes `/healthz`, `/readyz` and `/metrics`. The deployment exposes the Gateway through a ClusterIP Service. The Executor uses a separate ClusterIP Service, and its ingress policy permits gRPC from this release's Gateway Pods.

Build the two images with Docker. The Gateway image runs tokenization and HTTP on CPU without PyTorch. The Executor image installs the pinned ROCm runtime packages and requires additional build disk space.

```bash
docker build -f deploy/docker/Dockerfile -t litemaas:m5-rocm .
docker build -f deploy/docker/Dockerfile.gateway -t litemaas:m5-cpu .
```

If the AMD mirror is unreliable, download the pinned ROCm APT archives separately and pass `--build-context rocm_packages=/path/to/debs` to the Executor build. The Dockerfile checks each archive against SHA-256 from the signed APT index before installation. Pass `--build-context rocm_wheels=/path/to/wheels` to use downloaded AMD PyTorch and Triton wheels. The build checks their hashes against `uv.lock`.

On a Radeon 8060S lab host, export the path to a verified local model snapshot. The cluster script creates either two or four nodes and keeps a separate kubeconfig. Only the GPU agent receives the device mounts. The device plugin exposes one AMD GPU for the Executor to request.

```bash
export LITEMAAS_MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct
export KUBECONFIG=/tmp/litemaas-demo.kubeconfig
deploy/k3d/create.sh litemaas-demo "$LITEMAAS_MODEL_DIR" "$KUBECONFIG" 2 32952

# Import only into the nodes that run each workload.
docker save litemaas:m5-rocm | docker exec -i k3d-litemaas-demo-agent-0 ctr -n k8s.io images import -
docker save litemaas:m5-cpu | docker exec -i k3d-litemaas-demo-server-0 ctr -n k8s.io images import -

helm upgrade --install litemaas deploy/helm/litemaas \
  --namespace litemaas --wait --timeout 180s
kubectl -n litemaas port-forward service/litemaas-gateway 8080:8080
```

In a second terminal run `python3 deploy/k3d/verify_http.py` to check health, JSON completion and SSE parity. Match the Executor supplemental group in Helm values to the group owning your AMD device nodes. For four-node placement, use node count `4`, import the CPU image into `agent-1`, and apply `values-k3d-four-node.yaml` when installing the chart.

## M6 baseline benchmark

Run the same fixed closed-loop workload through the K3d Gateway and the local Shared Executor. Use the pinned model snapshot on both paths. Run the two backends sequentially on the same GPU, with no other inference clients during measurement. The local run leaves the K3d model resident and idle.

```bash
MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct
VRAM_FILE=/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_used

# In a separate terminal, start forwarding the HTTP Gateway.
kubectl -n litemaas port-forward service/litemaas-gateway 38890:8080

uv run --locked --offline python benchmarks/run_baseline.py gateway \
  --model-dir "$MODEL_DIR" --output /tmp/m6-gateway.json --vram-file "$VRAM_FILE"
```

For the direct Executor baseline, run in the same ROCm image as the deployed Executor. From the repository root, set `MODEL_DIR` and `VRAM_FILE` as above, using an absolute model path. Set the image and render node to match the deployment and select the PCI VRAM file for that device.

```bash
IMAGE=litemaas:m5-rocm-clean
RENDER_NODE=/dev/dri/renderD128
RESULT_DIR=$(mktemp -d)
docker run --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$RENDER_NODE")" \
  --device /dev/kfd --device "$RENDER_NODE" \
  --mount "type=bind,src=$PWD,dst=/bench/repo,readonly" \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/qwen,readonly" \
  --mount "type=bind,src=$RESULT_DIR,dst=/results" \
  -w /bench/repo "$IMAGE" python benchmarks/run_baseline.py local \
  --source-commit "$(git rev-parse HEAD)" --model-dir /models/qwen \
  --output /results/local-container.json --vram-file "$VRAM_FILE"
```

The host ROCm environment can also run the direct Executor with its pinned Python dependencies.

```bash
uv run --locked --offline python benchmarks/run_baseline.py local \
  --model-dir "$MODEL_DIR" --output /tmp/m6-local-native.json --vram-file "$VRAM_FILE"
```

The defaults use seed `261209`, two rounds, and one request per slot per round. Use `--profile smoke --rounds 1` for a short check. The recorded workloads include prompt token IDs after chat templating, fixed generation limits and the actual finish reason. EOS may end generation early. The long-context concurrency-4 probe exercises the existing 128 MiB Executor KV budget. Capacity and context rejections run outside the performance matrix.

TTFT measures the first nonempty text increment in both backends. The Gateway reports SSE text-chunk intervals. The local path also records model token IDs, token ITL, T1→T2 and TPOT. Throughput counts model-generated tokens, including EOS, from executor counter deltas after clean trials. Results include raw monotonic timestamps and 50 ms AMD VRAM samples when `--vram-file` is supplied. Those samples describe the whole device. A run produces a complete JSON report with warmup records, raw requests, resource counters and separate trial summaries.

[M6 baseline results and raw data](docs/verification.md#m6-baseline-verification)

### Chunked Prefill and stability

The local CLI and `litemaas-remote serve` accept `--prefill-chunk-tokens` and `--token-budget`. The runtime keeps one KV allocation per prompt. It rotates unfinished Prefill requests between slices and samples T1 when the final slice completes. The budget caps input tokens per Forward and also caps the Decode burst while Prefill is waiting. Full-prompt Prefill is the default when both flags are omitted.

In Helm, set `executor.prefillChunkTokens=512,executor.tokenBudget=512` on an Executor image built with M6 support. Use an M6 Gateway image to expose the effective limits and Prefill slice count in `/metrics`. The benchmark's corresponding flags configure the local Executor and verify the running settings for a Gateway run. Run the closed-loop benchmark for each configuration and execution path in isolation.

```bash
uv run --locked --offline python benchmarks/run_baseline.py gateway \
  --model-dir "$MODEL_DIR" --output /tmp/m6-gateway-chunked.json --vram-file "$VRAM_FILE" \
  --prefill-chunk-tokens 512 --token-budget 512
uv run --locked --offline python benchmarks/run_stability.py \
  --model-dir "$MODEL_DIR" --output /tmp/m6-gateway-open-loop.json --vram-file "$VRAM_FILE" \
  --requests 1000 --rate 3.5
```

The open-loop run sends a seeded mix independently of request completion. It records planned and actual dispatch times, responses, resource counters and device VRAM samples. Run it against an idle Gateway with the M6 metrics enabled. The strict completion check records rejections in the report and exits nonzero if a request is rejected.

## M7 Paged Cache

The local CLI and `litemaas-remote serve` use 16-token KV pages by default. Use `--kv-block-size` or the Helm override `executor.kvBlockSize` to change the page width. The Gateway exposes the configured page width and the number of free physical blocks in `/metrics`.

```bash
uv run --locked --offline python benchmarks/run_baseline.py local \
  --model-dir "$MODEL_DIR" --prefill-chunk-tokens 512 --token-budget 512 \
  --output /tmp/m7-paged.json
```

The page pool allocates a slab on first use and reserves capacity in whole pages. The HF Prefill adapter gathers contiguous layer tensors for SDPA. TCP v1 keeps canonical BHSD frames, and the receiver stages the verified payload in host memory before copying it into destination pages. Peers can use different page widths.

[M7 verification and raw results](docs/verification.md#m7-paged-cache-verification)

### Direct-page Decode on ROCm

Decode reads the page table directly. The ROCm runtime uses the Triton kernel for single-token, unpadded Qwen2 BF16 Decode with 64 channels per head and up to 4096 tokens. CPU inference uses PyTorch attention over individual pages. Prefill uses the existing PyTorch attention adapter.

```bash
uv run --locked --offline python benchmarks/profile_paged_decode.py --direct --output /tmp/paged-decode-layer.json
uv run --locked --offline python benchmarks/check_paged_decode.py \
  --model-dir "$MODEL_DIR" --forced --output /tmp/paged-decode-logits.json
uv run --locked --offline python benchmarks/run_baseline.py local \
  --model-dir "$MODEL_DIR" --prefill-chunk-tokens 512 --token-budget 512 \
  --output /tmp/paged-decode-matrix.json
```

The layer profiler times gather and SDPA separately, and the model checker compares greedy IDs and raw logits against Hugging Face. The Gateway exposes the number of paged Decode steps. See the verification report for the measured BF16 logit drift.

[Direct-page Decode profiling](docs/verification.md#direct-page-decode-on-rocm) · [K3d deployment acceptance](docs/verification.md#m7-k3d-default-paged-decode-acceptance)

## M8 same-GPU HIP IPC experiment

The one-request ROCm experiment starts two local processes and gives the request a dedicated paged KV allocation. The importer maps the same allocation and runs the existing paged Decode kernel on it. The supervisor transports an opaque HIP handle and request metadata over private process pipes. This entrypoint is separate from the Gateway and the regular distributed TCP controller.

```bash
uv run --locked --offline python benchmarks/run_hip_ipc.py \
  --model-dir "$MODEL_DIR" --length 1024 --limit 32 --output /tmp/m8-ipc.json
uv run --locked --offline python benchmarks/run_hip_ipc.py \
  --model-dir "$MODEL_DIR" --transport tcp --length 1024 --limit 32 --output /tmp/m8-tcp.json
```

Both commands can record device-wide memory samples using `--vram-file "$VRAM_FILE"`. The IPC command also supports `--action cancel`, `cancel-after-t2`, `kill-importer`, and `lose-close-ack`. [HIP IPC evidence and experiment bounds](docs/verification.md#m8-single-gpu-hip-ipc-kv-handoff)

Use `--transport paired --rounds 6 --warmup-pairs 1 --tcp-kv-mib 13` for the 1024-token comparison with a smaller TCP KV pool. The K3d test ran this comparison in one GPU Job with both workers in the same container. [K3d paired timings](docs/verification.md#k3d-single-pod-hip-ipc-comparison)

### Resident Prefill and Decode service

Run the pair and Gateway in separate terminals in the same Pod or host loopback namespace. Start the Gateway after both Executor addresses are printed. The pair keeps both models loaded and supervises shutdown in Decode-then-Prefill order. Set `--kv-transport hip-ipc` to enable same-GPU IPC with BF16 paged KV. The default pair transport is TCP.

```bash
uv run --locked --offline litemaas-remote --model-dir "$MODEL_DIR" serve-pair \
  --kv-transport hip-ipc --kv-mib 256 --staging-mib 256 \
  --prefill-chunk-tokens 512 --token-budget 512

uv run --locked --offline litemaas-openai --model-dir "$MODEL_DIR" \
  --prefill 127.0.0.1:50051 --decode 127.0.0.1:50052 \
  --total-mib 8192 --fixed-mib 5120 --prefill-kv-mib 256 --decode-kv-mib 256 --staging-mib 256 \
  --request-timeout 120
```

The split Gateway serves `/v1/chat/completions` and exposes per-role `/metrics`, including active IPC slabs and their bytes. Each request owns a separate slab. Decode imports the initialized pages and appends directly into them. Prefill frees the allocation after its local reference and the Decode mapping have both closed. A missing mapping-close acknowledgement retains the allocation and retires the supervised pair. Configure the process or Pod restart policy to start a fresh pair after a failure.

This deployment uses trusted local processes and one physical ROCm GPU. The default is one model weight copy per worker. The cluster's existing hybrid Helm deployment uses its normal transport settings.

```bash
uv run --locked --offline python benchmarks/run_resident_ipc.py \
  --model-dir "$MODEL_DIR" --source-commit "$(git rev-parse HEAD)" \
  --pairs 2 --requests 12 --output /tmp/m8-resident-ipc.json
```

The runner starts the same split HTTP service for both transports, alternates transport order, warms each worker pair, and reports end-to-end request throughput, generated-token throughput, P95 latency, and KV recovery after completions and cancellation. [Resident service results](docs/verification.md#k3d-resident-split-service-with-hip-ipc)

### Shared model weights on one GPU

Add `--share-weights` to `serve-pair` to load one BF16 weight copy for the pinned Qwen2.5-0.5B-Instruct snapshot. This option works independently of `--kv-transport`. The supervisor owns the allocation. Both workers bind their parameters to imported views, including the tied input embedding and output head. Each worker initializes its own RoPE buffers and retains its own execution state. Mount the existing model snapshot so the owner can read the verified safetensors file and each worker can load its model configuration.

```bash
uv run --locked --offline litemaas-remote --model-dir "$MODEL_DIR" serve-pair \
  --share-weights --kv-transport hip-ipc --kv-mib 192 \
  --prefill-chunk-tokens 512 --token-budget 512
```

The shared mapping is read-only by inference convention. Keep the supervisor alive while the workers use it. A worker failure retires the pair. Ordered shutdown waits for both workers before freeing shared weights. Abrupt loss of the allocation owner is outside the verified lifecycle.

```bash
uv run --locked --offline python benchmarks/run_shared_weights.py \
  --model-dir "$MODEL_DIR" --vram-file "$VRAM_FILE" \
  --source-commit "$(git rev-parse HEAD)" --output /tmp/m8-shared-weights.json
```

[Weight sharing verification](docs/verification.md#same-gpu-model-weight-sharing)

## M9 Qwen4 Shared Runtime

Use the [Qwen4 overlay and model](#qwen4-q4_k_m-text-reference) below. The Qwen4 runtime is a Python API for a resident model. Each call to `advance()` runs one Prefill turn or one Decode token. Drive it from the creating thread on the same GPU stream. Keep the checkpoint open for the lifetime of the model.

```python
from litemaas.qwen4_runtime import Qwen4Runtime

# model is a Qwen4 ReferenceModel from load_reference().
runtime = Qwen4Runtime(model, context_tokens=4096, max_active=2, token_budget=8192)
attempt_a = runtime.submit("a", [101, 102], 8, tenant="example")
attempt_b = runtime.submit("b", [201, 202, 203], 12, tenant="example")
while runtime.next_request is not None:
    event = runtime.advance()
    if event is not None:
        print(event.request_id, event.token_index, event.token_id, event.finish_reason)
print(runtime.stats())
```

Use `cancel(request_id, attempt_id)` to cancel a live attempt. Timeouts are checked at work-item boundaries. A timeout event has no token. The caller supplies authenticated tenant IDs and consumes events at its own pace. This stage interleaves requests with no cross-request prefix reuse.

### M10 paged KV

The BF16 GPU runtime with indexed QSA now uses 16-token pages by default. Each request reserves its maximum sequence length and a private state slot at admission. It draws pages from the preallocated arena as tokens arrive. Set `paged=False` to reproduce the M9 control. The standalone generator remains an independent reference.

Use `token_budget` to size the aggregate pool for the intended mix. For example, set `context_tokens=32768, max_active=2, token_budget=36864` for one 4K and one 32K request. The optional `memory_budget_bytes` limits managed capacity after allowances for state, page tables and Graph workspaces. Reserve separate headroom for weights, transient allocations, transport buffers and the allocator. Monitor `stats()` for page capacity, high-water marks, tail waste, rejections and active leases. See [M10 measurements and reproduction](docs/verification.md#m10-qwen4-paged-memory).

The [M9 reproduction guide and measurements](docs/verification.md#m9-qwen4-runtime) cover mixed-length requests, cancellation, the trusted local TCP and HIP IPC experiments, and shared Q4_K routed experts. The existing M8 Qwen2.5 service remains separate.

### M11 batched Decode

Use `advance_batch()` on the same owner thread to run one Prefill turn, one scalar step or one joint Decode step. Consume all returned events before the next dispatch. An unfinished prompt chunk returns an empty tuple. Use `next_request` to tell when the runtime is idle. The scalar `advance()` API remains available for comparison.

```python
# Same loaded model and settings as benchmarks/m9_baseline.py.
runtime = Qwen4Runtime(model, context_tokens=4096, max_active=2, max_waiting=4)
for request_id, tenant, prompt_ids in arrivals:
    runtime.submit(request_id, prompt_ids, 128, tenant=tenant)
while runtime.next_request is not None:
    for event in runtime.advance_batch():
        print(event.request_id, event.attempt_id, event.token_index, event.token_id)
```

The M11 joint path requires two active slots and two eligible sparse requests on the paged Qwen4-35B-A3B Q4_K_M configuration. With a 2,048-token index budget and compression ratio four, each prompt needs at least 2,051 tokens and the full generation must fit the Graph. Short or incompatible requests run on the scalar path. No speculative decoding or prefix sharing is enabled.

New arrivals can be submitted between dispatches. By default a full runtime raises `CapacityError`. Set `max_waiting` to allow bounded FIFO queueing without reserving GPU pages for waiters. A request that cannot fit even on an idle runtime is rejected. The timeout includes queue time. A new occupant can enter after a finish or cancellation. `stats()["paired_steps"]` counts successful two-row steps. See [measurements and limitations](docs/verification.md#m11-batched-decode).

### M12 streaming during long Prefill

For a live stream sharing the GPU with a long prompt, enable layer slicing on the paged Qwen4 runtime.

```python
runtime = Qwen4Runtime(model, context_tokens=32768, token_budget=36864,
                        max_active=2, chunk_tokens=2048, prefill_slice_layers=4)
```

Keep driving `advance_batch()` as above. While Decode is ready, a Prefill turn runs up to four complete layers. Each intermediate pause gives Decode one step. At whole chunk boundaries the normal `decode_burst` applies. Without a waiting Decode the model runs through the rest of the chunk. `stats()["prefill_yields"]` counts intermediate pauses separately from completed chunks. A turn has no hard time limit.

The [mixed 4K and 32K measurements](docs/verification.md#m12-prefill-slicing) show shorter worst-case gaps and a higher whole-stream P95. The long prompt reaches its first token later. The default `prefill_slice_layers=0` retains M11 scheduling for throughput and TTFT. Unpaged requests always run whole chunks.

### M12 four- and eight-slot Decode

The [scalar rotation baseline](docs/verification.md#m12-multi-stream-decode) remains the default at four and eight slots. To prioritize streams already generating tokens, enable a full round after each intermediate Prefill slice. To batch compatible requests on the resident sparse Q4_K_M configuration, also enable wide Decode and consume every event from `advance_batch()`.

```python
runtime = Qwen4Runtime(model, context_tokens=32768, token_budget=61440,
                       max_active=8, max_waiting=8, prefill_slice_layers=4,
                       slice_round=True, wide_decode=True)
```

With four slots the eligible widths are three and four. With eight they are seven and eight. Other groups run scalar steps. Graphs are retained by physical slot group. Track `wide_steps`, `wide_rows`, `wide_captures` and `retained_wide_graphs` in `stats()`. The [policy and endurance tests](docs/verification.md#m12-decode-rounds-and-wide-batches) measured shorter tail gaps at a cost to long-prompt TTFT. The flags are independent and opt-in.

The [fixed-arrival benchmark and APU telemetry](docs/verification.md#m12-fixed-arrivals-and-apu-telemetry) measure the same ten-request burst at both capacities and a delayed 32K document. The four-slot configuration batched a larger fraction of Decode rows on the burst. The telemetry collector requires the tested Linux GPU metrics v3.0 layout and a calibrated idle baseline.

### M12 adaptive Decode

For mixed workloads on the resident paged Qwen4 configuration, the following opt-in settings enable two through eight compatible rows at eight slots, or two through four at four slots. As above, process every event returned by `advance_batch()`.

```python
runtime = Qwen4Runtime(model, context_tokens=32768, token_budget=61440,
                       max_active=8, max_waiting=8, prefill_slice_layers=4,
                       slice_round=True, chunk_round=True,
                       adaptive_decode=True, stable_slots=True)
```

`adaptive_decode` enables wide execution and advances the compatible FIFO prefix. An incompatible or expired head takes a scalar turn. With slicing and `slice_round` enabled, `chunk_round` snapshots the ready Decode attempts at each whole chunk boundary, including the last queued chunk. A replacement Prefill waits for those attempts to get a turn. `stable_slots` restores the free-slot order after a drain to improve reuse across similar bursts. It leaves active slots and the physical page order untouched.

The runtime retains at most 24 joint Graph groups. Check `joint_groups`, `joint_evictions` and `wide_captures` in `stats()`. Two-row steps in a four- or eight-slot runtime count toward `wide_rows`. The original two-slot path keeps its paired counters. New groups can be expensive on first use. See the [three-way comparison, cold costs and memory limits](docs/verification.md#m12-adaptive-decode-and-chunk-boundaries).

For workloads with frequent slot replacement, add `reuse_graph_warmup=True` to the example above. After a successful joint step, the executor can skip two eager warmup passes per segment when capturing another group of the same width on its dedicated stream. New groups still capture their own addresses. Failed bindings clear the warmup history. The option defaults to off. See `joint_warmup_reuses` in `stats()` and the [continuous refill benchmark](docs/verification.md#m12-continuous-adaptive-decode).

For cold, scattered PLE reads, pass `prefetch_ple=True` to `load_reference` or `--prefetch-ple` to the Qwen4 runner. This opt-in Linux file-page hint uses the actual sorted PLE row IDs. Already resident rows can cost extra system calls. See [PLE measurements and refill ordering](docs/verification.md#m12-ple-page-prefetch-and-refill-ordering).

### M13 LiteCache private prefix snapshots

On the resident paged Qwen4 path, enable exact prefix reuse within one runtime and one trusted tenant domain per request. The default capacity is zero. Supply a deployment revision identifying the immutable model shards, tokenizer, template, position configuration and execution path. Start a fresh runtime when any of these change.

```python
runtime = Qwen4Runtime(model, context_tokens=32768, max_active=2,
                       litecache_bytes=2 << 30, litecache_revision=deployment_revision)
runtime.submit("first", common_prefix + suffix_a, 512, tenant=authorized_tenant)
while runtime.next_request:
    for event in runtime.advance_batch():
        consume(event)
runtime.submit("second", common_prefix + suffix_b, 512, tenant=authorized_tenant)
while runtime.next_request:
    for event in runtime.advance_batch():
        consume(event)
print(runtime.stats()["prefix_skipped_tokens"])
runtime.clear_litecache()
```

Only complete 2,048-token chunks are eligible. A full hit uses the saved last logits for the first output. Partial hits resume at the longest saved boundary. Each hit restores private KV pages and independent recurrent state. Capacity covers retained packed snapshots and their metadata, separately from the M10 pool, allocator overhead, temporary buffers and weights. Long entries duplicate earlier KV. Check `prefix_bytes`, `prefix_evictions`, `prefix_restore_ns` and `prefix_publish_ns`. The [M13 audits and measurements](docs/verification.md#m13-litecache-private-prefix-snapshots) include both hot hits and the cost of cold misses.

### M13.3 shared KV pages

Add `litecache_shared_pages=True` to the preceding runtime configuration to enable read-only prefix pages. Keep the same deployment revision and trusted tenant rules. GDN, PLE history, QSA index buffers and tails remain private. The default 16-token pages align with every checkpoint. A larger partial page is copied on the first append while another owner still references it.

The `litecache_bytes` limit charges packed state and distinct pinned pages. The latter already belong to the M10 arena. Avoid adding `pinned_bytes` to the arena size again. The scheduler keeps the original worst-case private reservation for each admitted request. It can evict cached prefixes when an append needs space.

Use `active_physical_pages` and `saved_active_pages` to measure live sharing. An idle runtime can retain `pinned_pages`. After `clear_litecache()` and the last request release, all pages must return. See the [shared-page and copy-on-write audits](docs/verification.md#m133-shared-kv-pages).

### M13.4 checkpoint spacing and protected prefixes

The original defaults remain `litecache_checkpoint_tokens=2048` and `litecache_policy="lru"`. For a service with recurring prefixes and one-pass traffic, try the following configuration with the same authorization and revision rules as above.

```python
runtime = Qwen4Runtime(model, context_tokens=32768, max_active=2,
                       litecache_bytes=2 << 30, litecache_revision=deployment_revision,
                       litecache_shared_pages=True, litecache_checkpoint_tokens=4096,
                       litecache_policy="slru")
```

The interval is a positive multiple of 2,048 tokens. Prefill still executes in 2,048-token chunks. Save a complete checkpoint at the first block, every interval from position zero and the last complete block. Missing boundaries require recomputation from the nearest earlier checkpoint. Reducing checkpoint frequency saves GDN state at the cost of possible extra Prefill.

Segmented LRU promotes a checkpoint after a validated restore, with at most half the cache byte cap protected. It can demote old entries or evict a protected entry under pressure. Physical page pressure favors entries that actually release pages. Check `prefix_recurrent_bytes`, `prefix_omitted`, `prefix_hot_hits`, `prefix_byte_evictions` and `prefix_page_evictions` alongside skipped tokens and latency. See the [M13.4 comparisons](docs/verification.md#m134-checkpoint-spacing-and-eviction).

### M13.5 mixed service replay

Keep LiteCache off by default. On the [four- and eight-slot M12 replays](docs/verification.md#m135-mixed-service-replay), shared pages with 4K checkpoints and segmented LRU skipped 29.49% of burst inputs and raised output throughput by 14.29% and 15.45%. At eight slots, TTFT P95 fell 21.77% while inter-token P99 rose 6.00%. Long documents with zero reuse lost 5.40% and 4.63% throughput. Measure tenant-local reuse and both latency distributions before enabling this option. These synthetic measurements include runtime queueing and exclude HTTP and tokenization.

## Qwen4 Q4_K_M text reference

The experimental single-process runner accepts the `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M split set and raw text token IDs. It uses its own GGUF reader and Torch dequantization with the Transformers Qwen4 forward. It memory-maps PLE and reads the requested rows. Routed experts are decoded on demand and held in a bounded device cache. Non-expert tensors are dequantized during loading. The runner supports text-only greedy generation up to 4,096 tokens.

Keep the three model shards together. Overlay the Qwen4-capable Transformers version in a separate directory so the existing locked Qwen2 environment continues to work.

```bash
uv pip install --target "$QWEN4_OVERLAY" -r \
  benchmarks/results/2026-12-11/qwen4-q4km/transformers-overlay.txt

PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -m litemaas.qwen4 \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --token-ids 100,1200,456,25 --max-new-tokens 8 --expert-cache-mib 1024

PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_comparison.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --llama-server "$LLAMA_SERVER" --vram-file "$VRAM_FILE" --output /tmp/qwen4-comparison.json
```

The comparison uses llama.cpp with Qwen4 support, a 4,096-token context, and MTP disabled. See the model and configuration revisions and the raw observations in the verification report. [Qwen4 reference verification](docs/verification.md#qwen4-q4_k_m-reference-comparison)

Pass `--packed-expert-decode` to the Qwen4 runner for batch-one single-token inference on GPU BF16. The Triton path uses a budgeted Q4_K device cache and stages missing experts from GGUF when routed. Multi-token Prefill uses the Torch reference without retaining dequantized experts. The default runner keeps the Torch expert path.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --vram-file "$VRAM_FILE" --expert-cache-mib 4096 --packed-expert-decode \
  --output /tmp/qwen4-decode.json
```

Run the same command with the Torch BF16 control by omitting `--packed-expert-decode`. Add `--trace-decode /tmp/qwen4-trace.json` to collect a separate CPU/GPU trace after the throughput trials. [Qwen4 Decode verification](docs/verification.md#qwen4-packed-expert-decode)

Use `--q8-projections all --fused-gdn-decode` to enable packed Q8_0 Gated DeltaNet projections and vocabulary head, plus the fused single-token recurrent update. Use `gdn` or `head` in place of `all` to measure each projection group independently. Both switches require GPU BF16. Multi-token calls use the Torch path, with bounded Q8_0 weight expansion. These modes are opt-in. One repeat-pattern 1,024-token prompt diverged from the BF16 control, so use the reference path when exact greedy parity is required.

```bash
uv run --locked --offline python benchmarks/run_qwen4_projections.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --output /tmp/qwen4-projections.json

PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --vram-file "$VRAM_FILE" --expert-cache-mib 4096 --packed-expert-decode \
  --q8-projections all --fused-gdn-decode --output /tmp/qwen4-q8-decode.json
```

The same benchmark accepts `--prompt-tokens 4088 --output-tokens 8` for a full 4,096-token context budget. [Qwen4 Q8 projections and recurrence results](docs/verification.md#qwen4-q8-projections-and-fused-recurrence)

For unpadded batch-one generation, add `--qsa-decode indexed-q8` to read selected KV rows directly with Triton and use Q8_0 Q/K/V/O projections. Use `--qsa-decode indexed` to keep the BF16 projection weights. Both options maintain the compressed index history and skip index scoring when all KV rows are eligible. Multi-token Prefill uses the Transformers attention path.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" --vram-file "$VRAM_FILE" \
  --expert-cache-mib 4096 --packed-expert-decode --q8-projections all --fused-gdn-decode \
  --qsa-decode indexed-q8 --warmup-rounds 1 --output /tmp/qwen4-qsa-decode.json
```

Append `--prompt-tokens 4088 --output-tokens 8 --rounds 1` for the near-limit workload. [QSA Decode measurements](docs/verification.md#qwen4-indexed-qsa-decode)

Use `--resident-expert-routing gpu` to load all routed experts into fixed GPU slots and prepare routing on-device, or `--resident-expert-routing cpu` for host routing against the same slots. Both options imply packed expert Decode and require 16.875 GiB for the expert slab with the tested checkpoint. The expert-cache budget controls the on-demand path.

For the 4 GiB on-demand path, add `--q8-shared-experts --graph-decode-blocks`. The shared experts use Q8_0 weights with a joined gate/up Decode projection. HIP Graphs replay the fixed-shape Hyper-Connection and shared-expert blocks. Graph replay is opt-in for single-stream inference.

The Decode benchmark accepts `--llama-server "$LLAMA_SERVER"` to run the same prompt, output budget and warmup against llama.cpp. [Resident routing and Decode results](docs/verification.md#qwen4-resident-routing-and-decode-blocks)

For a separate Decode check, pass `--compare-llama-history /tmp/qwen4-llama.json` to the native sparse graph runner. It verifies the stored prompt and output stability, then alternates greedy generation with replay of llama.cpp's token history. Use `--reuse-prefill` only for this Decode comparison. [Matched 32K benchmark](docs/verification.md#matched-32k-llamacpp-and-native-decode)

For continuous Gated DeltaNet segments, use `--decode-segments graph` with `--resident-expert-routing gpu --fused-gdn-decode`. The runner reuses fixed recurrent buffers across sequential requests. QSA, PLE and Prefill use their respective existing paths. Use `--decode-segments eager` for a control with the same segment boundaries and direct dispatch.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" --vram-file "$VRAM_FILE" \
  --resident-expert-routing gpu --q8-projections all --fused-gdn-decode --qsa-decode indexed-q8 \
  --q8-shared-experts --graph-decode-blocks --decode-segments graph --warmup-rounds 1 \
  --output /tmp/qwen4-segments.json
```

[Continuous Decode segment measurements](docs/verification.md#qwen4-continuous-recurrent-decode-segments)

The experimental gfx1151 integer Decode path uses a signed Q8 activation group for packed expert dot products. Use `--expert-activation gate-up` to test the input projection alone or `--expert-activation all` for both expert projections. To reproduce the combined result, add the following switches to the continuous segment benchmark above.

```bash
--expert-activation all --integer-q8-projections --fused-hyper-connection \
  --fused-gdn-conv --direct-qsa-index --joined-quantized-projections \
  --short-qsa-graph --host-ple --bf16-hyper-gemv
```

The short QSA graph applies to batch-one requests with an input plus output budget of at most 128 tokens. By default longer requests use the recurrent segment graphs and dynamic QSA. See numerical and performance limits in the [integer Decode report](docs/verification.md#qwen4-integer-decode-and-static-qsa).

For a 32K run, add `--context-tokens 32768 --prompt-tokens 32744 --output-tokens 24 --prefill-chunk-tokens 2048` to the native benchmark. Pass the same context, prompt and output lengths to the `--llama-server` invocation and omit the native Prefill chunk option.

On gfx1151, add `--packed-expert-prefill --indexed-qsa-prefill` to the native runner to reuse the GPU-resident experts and attend directly to QSA's selected KV rows during Prefill. Both switches also work with the native `litemaas.qwen4` runner. [Prefill measurements](docs/verification.md#optimized-qwen4-prefill)

For eight-route BF16 Prefill on gfx1151, `--packed-expert-prefill` now processes two experts at a time for chunks of 2–2,048 tokens. Add `--fused-q8-prefill-dequant` for the tested Q8 path. The benchmark's `--compare-prefill` option runs a fresh Prefill for every request and checks first-token logits, cache state, Decode logits and ordered QSA selections before timing. [Paired expert results and reproduction](docs/verification.md#paired-resident-expert-prefill)

The experimental `--fused-gdn-prefill` option fuses Q/K head expansion, FP32 layout conversion and padding in one kernel. Add `--gdn-prefill-scan paired-updates` to combine the local output and recurrent state update matmuls. On the tested Radeon 8060S, paired updates reduced time to first token by about 2% compared with the fused path's reference scan and matched every output ID on the fixed 4K and 32K prompts. Both options are opt-in. [Repeated GDN Prefill measurements](docs/verification.md#repeated-gdn-prefill-comparison)

On ROCm, use `--fused-gdn-decode --fused-gdn-prefill --gdn-prefill-scan paired-updates-graph` to replay the paired-update scan for eligible 2,048-token padded chunks. The model shares the capture across layers on one stream. [Scan replay measurements](docs/verification.md#gdn-prefill-scan-replay)

With indexed QSA and segmented Decode, `--reserve-qsa-kv` reserves request-local key and value buffers and appends one row per token. The option is experimental. [Long Decode measurements](docs/verification.md#qwen4-long-decode-with-reserved-qsa-kv)

With `--qsa-decode indexed-q8 --integer-q8-projections`, use `--qsa-shared-q8` to share input quantization across Q, K and V and project K/V together on the supported Qwen4-35B shapes. [Shared Q8 Decode measurements](docs/verification.md#qwen4-qsa-shared-q8-input)

With `--direct-qsa-index --decode-segments graph`, use `--optimize-qsa-index` to try a request-local FP32 copy of completed index groups and a fused expansion of the selected groups into KV rows. The benchmark's `--compare-qsa-index` verifies the ordered KV selections while comparing the two modes. [32K QSA index measurements](docs/verification.md#qwen4-32k-qsa-index-decode)

The Qwen4 ROCm CLI and long Decode benchmark select rocBLAS at startup for repeatability. Use `--blas-policy inherit` to use the process's existing PyTorch policy. For a dedicated process using the Python API, call `configure_qwen4_blas(device)` before the first GPU BLAS operation. [First-token reproducibility](docs/verification.md#qwen4-rocblas-startup-policy)

On gfx1151, use `--gdn-q8-global-cache` to experiment with the `.cg` weight-read hint for grouped GDN Q8 Decode. Run the native benchmark with `--compare-gdn-q8-cache` to compare the two modes after warming their HIP graphs. [GDN Q8 Decode measurements](docs/verification.md#qwen4-gdn-q8-decode-profiling-and-weight-reads)

On gfx1151, `--tune-expert-rows` specializes the integer MoE projections for the full gate/up and down row tiles. `--fuse-gdn-output-norm` fuses the gated BF16 normalization before the GDN output projection. Use `--compare-projection-kernels both` to test the two options together with independent warmed graph captures. [MoE and GDN Decode measurements](docs/verification.md#qwen4-moe-projections-and-gdn-output-normalization)

For sequential batch-one Qwen4-35B Decode on gfx1151, add `--sparse-qsa-graph` to the [long Decode configuration](docs/verification.md#qwen4-sparse-decode-graphs-on-gfx1151). This requires rocBLAS, graph segments, direct QSA indexing, host PLE and fused hyper-connections. Omit `--graph-decode-blocks` to avoid nested capture. Generation uses the new graphs if the first Decode step already requires sparse selection (at least 2,051 prompt tokens for this checkpoint). The runner reserves graph storage up to `--context-tokens`. The benchmark accepts `--compare-sparse-qsa-graph` for alternating A/B and ordered KV checks. Its optional `--reuse-prefill` only measures Decode.

On gfx1151 the sparse graph runner uses a single wave per row for small integer Q8 projections. With resident GPU routing, integer expert activations and Q8 shared experts, both expert branches reuse the same input quantization. Use `--compare-scalar-kernels wave` with `--sparse-qsa-graph` to measure these changes against the previous single-token kernels. The runner compares full Decode logits and ordered QSA selections separately from timing. [Single-token results on varied output](docs/verification.md#qwen4-single-token-decode-on-varied-output)

Sparse single-token Decode also processes consecutive GDN state columns within one head and computes QSA mean squares in Torch reduction order. Use `--compare-scalar-kernels state` for these two changes or `--compare-scalar-kernels all` for the combined comparison against the original scalar path. [GDN and QSA results](docs/verification.md#single-token-gdn-traversal-and-qsa-normalization)

The scalar sparse graph now uses one wave per 4,096-input GDN and QSA output row and fuses both residual updates around MoE. On the varied 32K workload, median Decode rose from 32.50 to 33.46 tok/s without speculation. Use `--compare-scalar-kernels traffic` to isolate this change and `--profile-projection-traffic` separately to measure packed weight throughput. [Projection and residual measurements](docs/verification.md#single-token-attention-output-and-moe-residual-fusion)

For greedy output with recurring spans, add `--verify-tokens 4` to the native [sparse Qwen4 configuration](docs/verification.md#qwen4-greedy-suffix-verification-on-gfx1151). The target model verifies three guesses from the output history. An accepted block delivers four tokens together. Without a match the runner advances one token. The benchmark uses `--compare-verify-tokens 4` to compare against scalar sparse graphs and check output IDs, full Decode logits and ordered QSA selections. This option increases the gap between streamed chunks on repetitive text.

Use `--fused-q8-prefill-dequant` with Q8 projections to materialize the same BF16 weights in one kernel per row tile. It preserves the projection's existing GEMM sizes and works with the reference GDN and QSA Prefill paths. [Q8 Prefill parity measurements](docs/verification.md#qwen4-bitwise-q8-prefill-materialization)

## Verify

```bash
uv run pytest -q
uv run python tests/verify_reference.py --device rocm --output /tmp/litemaas-rocm.json
```

The unit tests use a seeded model with small random weights. The reference script compares the pinned pretrained model against Hugging Face on each generated token and records the raw logits errors and the reference configuration.

[Design v1.1](Greenfield_PD_Inference_Engine_Design_v1.1.md) · [Design v1.2](Greenfield_PD_Inference_Engine_Design_v1.2.md) ·
[Milestone verification](docs/verification.md)
