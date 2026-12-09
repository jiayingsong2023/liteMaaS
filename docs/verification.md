# M0 and M1 verification

The initial implementation ran on Ubuntu 24.04.4 with Linux `7.0.0-44-generic`, Python 3.12.3, PyTorch `2.9.1+rocm7.1.0.git351ff442`, HIP `7.1.25424-4179531dcd` and Transformers 4.57.3. The Radeon 8060S reported architecture `gfx1151` and 96 GiB of device memory. The driver-reported total is recorded as environment metadata. T2 needs its own measured admission budget.

| Check | Observed result |
|---|---|
| Host ROCm | BF16 matrix product verified with a known result |
| Docker GPU smoke | Passed with a local ROCm/PyTorch image, read-only source and model mounts, network disabled, and access to only `/dev/kfd` and `/dev/dri/renderD128` |
| Unit tests | Nine passed using a seeded random Qwen2 model |
| Pretrained model reference | Two prompts, 13 generated tokens per backend, identical token IDs and raw logits within each comparison |
| CLI | `Hello` produced `Hello! How can I assist you today?` on the Radeon 8060S |

The unit tests, CLI, and both pretrained comparisons passed again in the new project’s own environment installed from the committed uv lockfile. The model was loaded from the existing verified snapshot.

The Docker smoke used image ID `sha256:84795f8262248b416febbef53f9ec3eb515d9c17029202959e91c91ce04e2f7f`. Its BF16 matrix product and Qwen prefill and decode passed. The image was used as an existing runtime for the M0 device check. A project-owned deployment image is scheduled for M5.

The AMD attention backends that PyTorch marked experimental were left at their default settings. The recorded comparisons apply to this model snapshot, these prompts, and the tested software stack.

[ROCm BF16 reference](m1-reference-rocm.json) · [CPU FP32 reference](m1-reference-cpu.json)

## M2 Shared Runtime verification

The locked environment passed 26 regression tests. They check bounded Decode priority, same-model execution, preservation of the original KV Tensor storage through Handle commit, old reference rejection, termination under both first-token policies, and admission and cache cleanup after cancellation or a forward failure.

On Radeon 8060S, a single Shared Executor interleaved two prompts with the pinned BF16 Qwen model and a maximum of eight output tokens per prompt. All 15 generated tokens matched the Hugging Face reference. The largest observed raw-logit absolute difference was zero for both prompts. The run executed two Prefill steps, two Handle commits, and 13 Decode steps. The first four events belonged to requests A, A, A, and B. At completion there were zero active requests, zero active caches, zero KV bytes reserved, and zero KV bytes transferred over a network.

## M3 Remote Runtime verification

The locked environment passed 45 tests. The gRPC tests cover phase and token parity, first-token termination, repeat Prefill, competing Decode submissions after T2, conflicting T1, explicit cancel, stream disconnect, parked-cache deadline, stale epoch, and Controller lease expiry after shutdown.

A standalone loopback ROCm Executor and an independent Controller process ran the two archived BF16 Qwen reference prompts. All 13 token IDs and both finish reasons matched the saved Hugging Face reference. After both streams drained, the active request count, live cache count, reserved KV bytes, and network KV bytes were all zero. The remote CLI returned `Hello! How can I assist you today?` for `Hello`.

## M4 TCP KV transfer verification

The locked environment passed 74 tests. CPU tests verified real loopback TCP, byte-level BF16/FP16/FP32 round trips, logits and token parity, zero destination Prefill, a stable destination handle after lost Commit ACK, duplicate Decode rejection, cancellation, a truncated frame, and Prefill, Decode and staging quota exhaustion and recovery.

Two independently launched ROCm Executor processes used Radeon 8060S device UUID `58580000-0000-0000-0000-000000000000` and the pinned BF16 Qwen model. The two archived reference prompts produced 10 and 3 tokens with the original token IDs and finish reasons. The sender and receiver each counted the same 897,024 payload bytes for those transfers. One Commit ACK was discarded after commit and recovered through status query. The destination ran zero Prompt Prefill steps and 11 Decode steps for these two requests. Both executors reported zero active requests, zero caches and zero reserved KV bytes after draining.

Before generation, AMD DRM fdinfo reported about 1.11 GiB resident VRAM and 8 MiB resident GTT per worker. The host reported about 24 GiB available RAM at the preflight. The run used an 8 GiB combined admission budget, a 5 GiB allowance for the two runtimes, workspaces and margin, 128 MiB KV per executor, and 128 MiB shared staging. Those settings are experiment limits. The measurements cover this model and the tested workload.

## M5 Docker and K3d verification

All 78 tests passed in the locked host environment. Helm lint passed for the two- and four-node values. The CPU Gateway image built from `Dockerfile.gateway` with local Docker image ID `sha256:849fdd5137742062791f11d9f6f4dc5dbdd1f2fb923f11605dab9faae32268fb`. The Executor image used for the smoke tests had local Docker image ID `sha256:34e2396c5de48c24107f2318274e914f5a3508a85a35bb53fdae54b15c2717bc`. It was assembled from the lock-installed runtime, the project wheel, and cached ROCm 7.2 libraries. The fresh Executor Dockerfile resolved the pinned AMD packages. That first installation was interrupted because the added packages and image uploads put the lab disk under pressure. The later clean build is recorded below.

Ordinary Docker passed a BF16 matrix check and a one-token Forward using the pinned Qwen snapshot. Two-node K3d placed the Gateway on the control node and the Executor on the GPU agent. Four-node K3d placed them on separate agents, and only the GPU agent advertised one `amd.com/gpu`. The Executor Pod ran the startup Forward and a BF16 matrix on Radeon 8060S. The Gateway Pod had no PyTorch installation or GPU device.

Both Helm deployments returned `Hello! How can I assist you today?` through the JSON endpoint and through 11 SSE JSON chunks followed by `[DONE]`, with finish reason `stop`. The four-node Gateway reached the Executor Pod IP, while an ordinary Pod on the same Gateway node received a refused connection to the same address. After the four-node checks, `/metrics` reported zero active requests, active caches, KV bytes reserved, and network KV bytes. The two-node lab was stopped after verification. The four-node lab remains deployed in namespace `mini-pd`. The dedicated lab nodes used a 15 GiB disk-eviction floor after transient image imports hit default DiskPressure. Host Docker settings and other clusters were outside that change.

### M5 clean Executor image acceptance

The Executor Dockerfile was rebuilt from the pinned upstream ROCm dev image and the project source. It installed all 14 pinned ROCm runtime packages after checking the downloaded archives against the signed APT index. The AMD PyTorch and Triton wheel hashes matched `uv.lock`. Refreshing the linker cache in the image made the ROCm libraries visible to the non-root inference process.

The clean Docker image ID is `sha256:03300986470c92ce083ffa1245e014a6078670157d689bce9be3416ad878b1cd`. The four-node cluster imported manifest `sha256:09eb1f074abab812cd14ca2c76fdb5a97d4f215bff89b430e111e5eb5d98b35e` as `mini-pd-engine:m5-rocm-clean`. Helm revision 2 rolled out that image.

Ordinary Docker reproduced BF16 matrix multiplication and the pinned model's first token `9707` on Radeon 8060S. The new Executor Pod also passed BF16 matrix multiplication and readiness. Through the separate Gateway Pod, JSON and 11 SSE chunks produced the same reference answer and finish reason `stop`; SSE ended with `[DONE]`. After those requests, active requests, active caches, KV reservation bytes, and network KV bytes were all zero.

## M6 baseline verification

On 2026-12-09, the pinned BF16 Qwen2.5-0.5B-Instruct snapshot ran on one Radeon 8060S through the four-node K3d Gateway (E4), through a direct Shared Executor in the deployed ROCm image (E1), and through a direct Shared Executor in the host ROCm environment. The runs were sequential. K3d remained resident and its Executor counters stayed constant during both direct runs. The Gateway Pod tokenizer reproduced all six archived input token sequences.

Each run used seed `261209` and two closed-loop rounds with one request per concurrent slot. All 24 scenarios passed on each path. The 21 performance scenarios accounted for 98 completed requests per path, plus two warmup requests. The two context-limit probes ran without a model forward and received HTTP 400 on the Gateway. The 3968+128 concurrency-4 capacity probe admitted four requests and rejected four under the 128 MiB KV budget, with HTTP 429 on the Gateway. Both kinds of probe are excluded from the performance figures. All rounds drained their active requests, caches, and KV reservations.

The two direct runs each agreed with the Gateway on visible text, finish reason and total model tokens for eight of the 21 performance scenarios. These are the six 1024-token prompt scenarios and the two homogeneous 3968-token prompt scenarios. The 128- and 512-token prompts and the mixed scenario produced different output lengths. For example, at 128+32 with concurrency 1 the Gateway produced 64 tokens across two requests, while the direct Executor produced 42. The discrepancy persisted in the same ROCm image. Its cause is unresolved. Compare throughput across paths for the eight matched scenarios. Use the other results as individual baselines for each path.

| Matched workload | Direct container P95 TTFT (ms) | K3d P95 TTFT (ms) | Direct container P95 visible chunk ITL (ms) | K3d P95 visible chunk ITL (ms) | Direct container tokens/s | K3d tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 1024+128, concurrency 1 | 199.38 | 187.02 | 27.60 | 27.10 | 29.38 | 30.11 |
| 1024+128, concurrency 4 | 1088.19 | 934.47 | 294.64 | 273.93 | 26.63 | 27.09 |
| 3968+128, concurrency 2 | 5278.41 | 4301.45 | 1244.12 | 1069.23 | 3.35 | 3.95 |

The table uses client-observed text increments and model counters that include EOS. HTTP chunk timing and local model token timing are recorded separately. These percentiles summarize two small rounds per scenario. The whole-device sampled VRAM peaks were 4.67 GiB for K3d, 8.17 GiB for the direct container and 8.20 GiB for the direct host process. Both direct measurements include the idle K3d deployment. PyTorch peak allocated and reserved memory for each direct process reached 3.09 GiB and 3.25 GiB, respectively.

The reports include full request traces, prompt IDs, warmups, counters, VRAM samples and deployment metadata. The Gateway and host runs used runner commit `74b53a4`. The direct container used `0ef2586`, which adds a source revision argument for images that omit Git. The locked test suite passed 82 tests.

[K3d Gateway raw report](../benchmarks/results/2026-12-09/gateway.json) · [Direct container raw report](../benchmarks/results/2026-12-09/local-container.json) · [Direct host raw report](../benchmarks/results/2026-12-09/local-native.json)
