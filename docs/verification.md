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

### M6 scheduling acceptance

The Shared Executor now runs bounded Prefill slices and alternates queued Prefill requests at slice boundaries. The Decode burst remains bounded while Prefill is waiting. A prompt keeps one Prefill-owned KV cache and a reservation for its full admitted length. Only the final slice samples T1 and can hand the cache to Decode.

The locked suite passed 92 tests. The scheduler and loopback gRPC cases verify KV identity and accumulated positions, one T1, greedy token parity on the seeded CPU reference, bounded Decode priority, cancellation during partial Prefill, release after an injected model failure, and recovery after a blocked stream exhausts its output queue. Helm lint passed with both the default and four-node settings.

The K3d matrix used one GPU, the same M6 Executor and Gateway images, and sequential runs with the default full-prompt limit and a 512-token Prefill chunk and budget. Both matrices passed all 24 scenarios. All 21 performance scenarios agreed on visible text, finish reason and model token totals with the switch off and on. The 102 admitted requests, including four in the capacity probe, used 102 and 228 Prefill forwards, respectively. The two invalid contexts were rejected without a model forward.

| K3d workload | P95 TTFT, full / chunked (ms) | P95 visible chunk ITL, full / chunked (ms) | Output tokens/s, full / chunked |
|---|---:|---:|---:|
| 1024+128, concurrency 4 | 959.03 / 1045.16 | 281.70 / 183.14 | 26.42 / 27.37 |
| 3968+128, concurrency 2 | 4340.39 / 2830.48 | 1081.58 / 218.31 | 3.91 / 5.57 |
| Mixed, concurrency 4 | 4496.62 / 4152.38 | 2225.43 / 353.88 | 12.29 / 14.72 |

The whole-device sampled VRAM peaks were 4.67 GiB with full Prefill and 3.38 GiB with 512-token chunks. The closed-loop figures are two measured rounds per scenario and describe this deployment and load.

The direct Shared Executor ran both configurations in the same ROCm image while K3d was resident and idle. All 24 scenarios passed in both runs. All 21 performance scenarios had identical token ID sequences and finish reasons across the toggle. In the direct mixed concurrency-4 workload, P95 model-token ITL fell from 2667.06 to 399.56 ms and throughput increased from 8.76 to 11.24 tokens/s. Peak PyTorch allocated memory fell from 3.09 to 1.35 GiB.

The 13 previously observed direct-versus-K3d differences persisted for both scheduling settings. The first short-prompt difference arises at token 21, where the K3d Executor picks the space token `220` and direct execution picks EOS `151645`. Controlled BF16 measurements found these logits tied or separated by one representable step. In a fresh loopback server in the Executor Pod, main-thread HIP initialization changed the result from space to EOS. The deployed Executor already initializes HIP on its main thread, and the live service still produced space. Both Docker worker variants in the saved logit probe also produced space. The source of the remaining difference is unresolved. The performance comparisons above are within each execution path.

All closed-loop reports used source commit `5991824`. The lab images were built by installing that wheel on the verified M5 runtime images without changing their locked dependencies. The Executor config digest was `sha256:13cad13ff371b4640f316352de624317f099de22c3e5755eb3b1a174d1d66828` and the Gateway config digest was `sha256:f01bc3c4af1f63b9a0d2f88dfceedfd1e746fff8e97666f85dcbc66e56e3a134`. Helm revision 4 left the four-node lab running with a 512-token chunk and budget.

[K3d full Prefill](../benchmarks/results/2026-12-09/m6-acceptance/gateway-unchunked.json) · [K3d chunked Prefill](../benchmarks/results/2026-12-09/m6-acceptance/gateway-chunked.json) · [Direct full Prefill](../benchmarks/results/2026-12-09/m6-acceptance/local-unchunked.json) · [Direct chunked Prefill](../benchmarks/results/2026-12-09/m6-acceptance/local-chunked.json)

The open-loop stability run paced 1,000 mixed requests at 3.5 requests/s. All completed, generating 5,972 tokens in 285.58 seconds. P95 dispatch delay was 0.97 ms, P95 TTFT was 71.96 ms, and P95 completion latency was 269.13 ms. With the same mix at 5 requests/s, 973 completed and 27 received HTTP 429 from the four-request admission limit. Both runs finished with zero active requests, zero live KV caches and zero reserved KV bytes. The open-loop workload used 128- and 512-token prompts and output caps of 4 and 8. The closed-loop matrix measured long-prompt interference separately.

[3.5 requests/s stability trace](../benchmarks/results/2026-12-09/m6-acceptance/gateway-open-loop-3.5rps.json) · [5 requests/s backpressure trace](../benchmarks/results/2026-12-09/m6-acceptance/gateway-open-loop-5rps.json)

A live gRPC probe from the Gateway Pod cancelled a 3968-token prompt after its first Prefill slice. The request was holding a 48 MiB KV reservation. Prefill returned `CANCELLED`, the completed-prompt counter did not advance, and the Executor returned to zero active requests, live caches and KV reservation. Seven subsequent serial requests completed. The probe captured their exact token IDs and finish reasons. [Live gRPC trace](../benchmarks/results/2026-12-09/m6-acceptance/gateway-grpc-probe.json)

## M7 Paged Cache verification

The first paged backend uses an executor-local pool of fixed-width KV blocks, with one ordered logical block table per request. Admission rounds each reservation up to a whole block. A Shared Executor handoff keeps the same block table and invalidates the old Prefill reference. The original contiguous backend remains the default. Page tables have one owner and each configured pool allocates its backing slab on first write.

The locked test suite passed 104 tests, including 250 seeded allocation and release operations, fragmented multi-layer reads, rejection of stale references, and resource recovery after cancellation or a failed copy. The transfer suite compares the entire v1 wire stream from contiguous and fragmented paged sources byte for byte. It also covers both mixed backend combinations, differing page sizes, and lost Commit ACK recovery. Helm lint passed for the default and four-node values.

On 2026-12-10, the pinned BF16 Qwen2.5-0.5B-Instruct snapshot ran on Radeon 8060S with 16-token KV blocks and 512-token Prefill slices. For the four archived cases with prompt lengths of 128, 512, 1024, and 3968 tokens, the paged and contiguous paths returned identical greedy token IDs and finish reasons. The largest absolute logit difference was zero across those cases. A ROCm loopback TCP run used distinct executor workers and model instances in one process. It transferred 12,582,912 bytes from a 16-token source pool to a 32-token destination pool. The destination ran zero Prefill steps and 20 Decode steps. Both executors drained their KV reservations and restored all 682 and 341 physical blocks, respectively.

The attention adapter gathers contiguous tensors from the pages for each forward, so the gather cost grows with context length. TCP v1 exports only the real logical token bytes and receives the full checked payload into host staging before filling destination pages. These checks establish storage, transfer and output parity for the exercised workloads. They include single-run timing observations for reproducibility.

[ROCm parity and TCP report](../benchmarks/results/2026-12-10/m7-paged/rocm.json) · [Paged benchmark smoke report](../benchmarks/results/2026-12-10/m7-paged/smoke.json)

## Direct-page Decode on ROCm

The first measurement profiled the M7 implementation before adding the kernel. Radeon 8060S ran one BF16 attention layer with 14 query heads, two KV heads and 64 channels per head. Each reported HIP-event median uses five rounds of 32 calls after warmup. Each length includes the newly appended token. These figures describe amortized one-layer operation time.

| KV tokens | Tail tokens | Append µs | Gather µs | SDPA µs | Gather + SDPA µs |
|---:|---:|---:|---:|---:|---:|
| 1024 | 16 | 13.46 | 13.10 | 761.65 | 780.71 |
| 1025 | 1 | 15.09 | 19.95 | 762.19 | 776.59 |
| 3968 | 16 | 12.90 | 42.12 | 758.83 | 782.26 |
| 3969 | 1 | 13.07 | 58.40 | 758.00 | 806.12 |

Gather accounted for 1.7% to 7.2% of the joint timings. The direct path therefore replaces the attention operation as well as the explicit KV gather. The Triton kernel reads physical pages through the table, computes parallel FP32 softmax partials over token ranges, and merges them before returning BF16. The executor selects this path for Decode steps. Prefill uses the existing Qwen adapter.

| KV tokens | Same-run gather + SDPA µs | Direct-page attention µs |
|---:|---:|---:|
| 1024 | 747.89 | 33.14 |
| 1025 | 759.20 | 56.08 |
| 3968 | 790.05 | 72.16 |
| 3969 | 801.91 | 71.95 |

The result is specific to the pinned PyTorch ROCm SDPA path and these synthetic single-layer inputs. The GPU tests compare fragmented pages and masked tails against an independent FP32 PyTorch reference and assert that the real executor goes through Prefill and then completes Decode without gathering. With pretrained BF16 Qwen, all four sampled prompts preserved greedy IDs and finish reasons. The largest raw-logit difference was 0.4375 and some logits exceeded the existing M1 tolerance. These measurements were taken when the kernel was opt-in. The current runtime uses paged Decode by default on ROCm and CPU.

On the local closed-loop ROCm matrix, both modes passed all 24 scenarios. All 21 performance scenarios preserved exact greedy token IDs and finish reasons across the two modes. The direct kernel handled every Decode step of its matrix, and all rounds returned the 682 physical pages to the pool. Peak PyTorch allocated memory was 1.39 GiB in both runs. The examples below report actual model token timing.

| Workload | P95 token ITL, gather / direct (ms) | Output tokens/s, gather / direct |
|---|---:|---:|
| 1024+128, concurrency 4 | 208.83 / 190.18 | 20.41 / 33.14 |
| 3968+128, concurrency 2 | 172.91 / 123.52 | 4.72 / 5.15 |
| Mixed, concurrency 4 | 428.78 / 385.37 | 10.53 / 12.52 |

A two-executor ROCm loopback transferred 12 MiB of KV and completed 20 direct Decode steps on the destination, with zero destination Prefill steps. It matched the reference sequence and returned all pages on both sides. The tested gfx1151 kernel variants reported at most 42 vector registers and zero spills. The full locked suite passed 117 tests.

[Pre-kernel gather baseline](../benchmarks/results/2026-12-10/direct-paged-decode/pre-kernel-gather.json) · [Paired layer profile](../benchmarks/results/2026-12-10/direct-paged-decode/micro.json) · [Pretrained logit comparison](../benchmarks/results/2026-12-10/direct-paged-decode/model.json)

[Gather matrix](../benchmarks/results/2026-12-10/direct-paged-decode/matrix-gather.json) · [Direct matrix](../benchmarks/results/2026-12-10/direct-paged-decode/matrix-direct.json) · [ROCm loopback transfer](../benchmarks/results/2026-12-10/direct-paged-decode/tcp.json)

## M7 K3d default paged Decode acceptance

On 2026-12-10, Helm revision 5 deployed the paged-only runtime from `464e761` in the existing four-node lab. The GPU Executor and CPU Gateway ran on different nodes. The images were built by installing the committed project wheel over the M6 runtime images with the existing dependency lock. The running pod image IDs and Executor arguments were checked against the build. The chart left the page width at the binary default of 16 tokens and used the established 512-token Prefill chunk and token budget. HTTP JSON and SSE produced the same smoke response, and the paged Decode counter advanced.

The closed-loop run passed all 24 scenarios, with 98 completed performance requests. The 3968+128 capacity probe admitted four requests and rejected four under the 128 MiB KV budget. The two out-of-context requests received HTTP 400 before model execution. All 2,504 Decode steps across the matrix used the paged kernel. The Executor returned all 682 physical pages after each round. Device-wide sampled VRAM peaked at 3.64 GiB.

Fifteen of the 21 performance scenarios matched the archived M6 K3d run in visible output, finish reason, and token count. All six differing scenarios used 512-token prompts. The performance examples below use workloads with matching outputs across releases. The tests ran on different dates with the same four-node topology and workload settings.

| K3d workload | M6 / M7 P95 visible text interval (ms) | M6 / M7 output tokens/s |
|---|---:|---:|
| 1024+128, concurrency 4 | 183.14 / 144.86 | 27.37 / 44.51 |
| 3968+128, concurrency 2 | 218.31 / 164.79 | 5.57 / 5.98 |
| Mixed, concurrency 4 | 353.88 / 318.58 | 14.72 / 19.78 |

At 3.5 requests/s the open-loop run completed all 1,000 mixed requests, generated 5,972 tokens, and returned all 682 pages. P95 time to first visible text was 118.76 ms and P95 completion latency was 294.82 ms. The historical M6 run of this load reported P95 first visible text of 71.96 ms. This open-loop run measures completion and resource recovery at a fixed arrival rate. The closed-loop throughput figures use a separate workload.

The live recovery probe cancelled a 3968-token request after allocating 256 pages during partial Prefill. It separately cancelled a stream after paged Decode began. Four parked requests then held all admission slots, and the fifth request received HTTP 429 from the Gateway. The next request completed after the four slots were released. Each case returned all 682 pages and zero active requests, caches, and KV reservation bytes. The locked suite passed 120 tests.

The live Executor selected space at step 21 for the 128-token prompt and EOS for the 512-token prompt. The archived M6 service selected space for both. An independent process on the host and a second independent process inside the running Executor Pod compared the same token histories. In those controlled runs, both paths selected EOS at step 21 for both prompts. All four free-running fixtures matched Hugging Face in token IDs and finish reasons. The long forced trace kept identical inputs through KV length 4095, with zero argmax disagreements across its 128 positions and a maximum absolute logit difference of 0.8125. Some logits still exceed the original M1 elementwise tolerance. The reports retain the observed logits, margins, and the live service token sequences so that placement-related variation remains visible.

[Deployment](../benchmarks/results/2026-12-10/m7-k3d-closeout/deployment.json) · [Closed-loop matrix](../benchmarks/results/2026-12-10/m7-k3d-closeout/matrix.json) · [Open-loop stability](../benchmarks/results/2026-12-10/m7-k3d-closeout/soak.json) · [Cancellation and backpressure](../benchmarks/results/2026-12-10/m7-k3d-closeout/recovery.json)

[Host numerical comparison](../benchmarks/results/2026-12-10/m7-k3d-closeout/numeric.json) · [Executor Pod numerical comparison](../benchmarks/results/2026-12-10/m7-k3d-closeout/numeric-pod.json)

### M8 prerequisites by capability

The current paged-only build passed T2 on the Radeon GPU using two independent Executor processes. The TCP transfer sent 12 MiB, the destination performed zero Prefill and 20 paged Decode steps, and each process returned 682 free pages. This closes the single-device data-plane check before attempting T3 on two GPUs. [Independent-process T2 trace](../benchmarks/results/2026-12-10/m7-k3d-closeout/t2.json)

| Capability | Evidence and remaining prerequisite |
|---|---|
| Same-GPU HIP IPC | Passed on the host and between two processes inside one Executor Pod. The importer mapped the original allocation, updated it with a GPU kernel, synchronized and closed the mapping. The exporter observed 42 and freed the allocation after the importer exited. Tensor ownership integration and cross-Pod mapping remain separate experiments. |
| Dual-GPU T3, P2P and multi-GPU TP | This host exposes one KFD GPU and one render node. Real peer access, device isolation, and multi-rank collectives require a second physical GPU and a suitable peer topology. |
| RDMA | Host RDMA link enumeration returned an empty list. Transfer and bandwidth validation require RDMA-capable endpoints. |

[Host and Pod capability probe results](../benchmarks/results/2026-12-10/m7-k3d-closeout/capabilities.json)

## M8 single-GPU HIP IPC KV handoff

The host experiment spawned independent Prefill and Decode processes on the same Radeon 8060S. Both loaded the pinned BF16 Qwen snapshot. The exporter allocated one request's full KV reservation with `hipMalloc`, wrote the prompt with the existing paged Prefill path, synchronized, and published its 64-byte HIP handle and bounded layout. The importer checked the model revision, physical GPU, request epoch and page layout before mapping. Each side made a DLPack view that aliases its local pointer. The importer adopted the initialized sequence length, ran the existing paged Decode kernel, and appended KV to the original allocation. Exporter readback confirmed that the first Decode slot was modified in place. The IPC handoff moved zero KV tensor bytes through host staging.

The importer drained GPU work and dropped all Torch storage aliases before explicitly closing its mapping. The exporter waited on a Linux pidfd for importer exit and required an explicit close acknowledgement before calling `hipFree`. Missing acknowledgements retired the allocation with the exporter process after importer exit. The experiment uses a dedicated slab, a single supervised borrower and private processes on one host. This stage covers importer cancellation, death and acknowledgement loss. External termination of a live exporter and cross-Pod ownership are outside this experiment's lifetime protocol.

The two paths produced identical token IDs and finish reasons for both tested requests. The 1024-token prompt generated 21 tokens through EOS, and the 3968-token prompt generated 10. Cancellation before Decode left the first writable KV slot unchanged. Cancellation after T2 updated the slot and closed the mapping. Importer SIGKILL and a deliberately dropped close acknowledgement took the retirement path. Fresh workers completed the successful comparisons afterward. The locked test suite passed 128 tests.

| Workload | IPC handle publication to T2 | TCP ExportCache start to T2 | KV bytes through host, IPC / TCP | Sampled device peak, IPC / TCP |
|---|---:|---:|---:|---:|
| 1024 prompt, 32 output limit | 478.57 ms | 1419.43 ms | 0 / 12 MiB | 6.21 / 6.45 GiB |
| 3968 prompt, 16 output limit | 478.16 ms | 4074.26 ms | 0 / 46.5 MiB | 6.93 / 7.13 GiB |

The 1024-token latency is a median across three fresh-process trials. The 3968-token values are single observations. Worker startup and Prefill are outside the latency window. The first Decode step and per-process kernel loading are inside it. IPC mapped the handle in 0.76 to 1.24 ms in these trials. The whole-device memory peaks include other resident allocations, the dedicated IPC slab, and the TCP baseline's configured 128 MiB KV pool per worker. These measurements describe the experimental launcher and the existing T2 TCP path at these settings.

[1024-token IPC](../benchmarks/results/2026-12-10/m8-hip-ipc/ipc-1024.json) · [1024-token TCP](../benchmarks/results/2026-12-10/m8-hip-ipc/tcp-1024.json) · [3968-token IPC](../benchmarks/results/2026-12-10/m8-hip-ipc/ipc-3968.json) · [3968-token TCP](../benchmarks/results/2026-12-10/m8-hip-ipc/tcp-3968.json)

[Pre-Decode cancellation](../benchmarks/results/2026-12-10/m8-hip-ipc/cancel.json) · [Cancellation after T2](../benchmarks/results/2026-12-10/m8-hip-ipc/cancel-after-t2.json) · [Importer death](../benchmarks/results/2026-12-10/m8-hip-ipc/kill-importer.json) · [Lost close acknowledgement](../benchmarks/results/2026-12-10/m8-hip-ipc/lose-close-ack.json)

### K3d single-Pod HIP IPC comparison

An isolated Kubernetes Job requested one `amd.com/gpu` and ran one container on the Radeon 8060S node. Both Prefill and Decode were fresh child processes inside that container for every trial. The Job used the existing M7 ROCm image and loaded the M8 project wheel and benchmark scripts from its read-only input volume. The regular Executor's replica count was temporarily set to zero to give the Job the only GPU allocation.

Each prompt length ran one warmup pair and six measured IPC/TCP pairs, alternating which transport ran first. Both transports used identical token IDs, model revision, BF16 precision, 512-token Prefill chunks and a 16-token page size. IPC used one dedicated slab of 66 or 249 pages. TCP used per-worker pools of 69 or 250 pages with the CLI budgets rounded to 13 or 47 MiB.

The latency clock is in the controller for both paths. It starts when the IPC supervisor sends the sealed offer or when the TCP controller invokes `ExportCache`, and stops when the controller receives T2. It includes the handoff's control messages and the first Decode execution in each fresh worker. IPC handle export and mapping are recorded separately. Model startup and Prefill are outside the latency window. Peak VRAM samples cover the full trial, including model loading and the transport's allocated pools.

| Prompt tokens | IPC median to T2 | TCP median to T2 | Median speedup across pairs | Sampled VRAM peak, IPC / TCP |
|---|---:|---:|---:|---:|
| 1024 | 517.85 ms | 1452.80 ms | 2.81× | 4.061 / 4.075 GiB |
| 3968 | 518.22 ms | 4177.54 ms | 8.00× | 4.763 / 4.806 GiB |

IPC reached T2 sooner in all 12 measured pairs. The 1024-token requests generated 21 tokens, and the 3968-token requests generated 10. Both transports agreed on every token ID and the EOS finish. IPC moved zero KV payload bytes through host memory. TCP moved 12 MiB and 46.5 MiB for the two lengths. Median handle mapping took approximately 1 ms. These latency measurements cover the handoff in the one-request experiment.

The Job also passed cooperative cancellation after T2 and SIGKILL of a mapped importer. The exporter freed after a confirmed close and retired the allocation after peer exit when the importer was killed. After the Job released the GPU, the original M7 Executor and Gateway were restored and passed JSON/SSE smoke checks. The Executor reported 682 free pages and zero active requests, caches and reserved KV. The locked suite passed 128 tests.

[Paired timing summary and deployment identity](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/summary.json) · [1024-token raw trials](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/paired-1024.json) · [3968-token raw trials](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/paired-3968.json)

[Cancellation after T2](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/cancel-after-t2.json) · [Killed importer](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/kill-importer.json) · [Job manifest](../benchmarks/results/2026-12-10/m8-hip-ipc-k3d/job.json)

### K3d resident split service with HIP IPC

The split Gateway used one resident Prefill process and one resident Decode process in a single container on the Radeon 8060S. Both transports used the pinned BF16 Qwen2.5-0.5B-Instruct model, 16-token KV pages, 512-token Prefill chunks, and the same 256 MiB KV reservation per worker. The TCP staging limit was 256 MiB. Neither transport shared model weights across workers.

The runner warmed all three prompt shapes before measuring each resident pair. It ran two blocks in TCP/IPC and IPC/TCP order. Each transport completed 12 requests per scenario in each block. The client timed the loopback JSON chat completion from HTTP dispatch through the last response byte, including tokenization, Prefill, KV handoff and Decode. The P95 uses nearest rank on the 24 observations per scenario. Throughput divides the completed requests or generated tokens by the sum of the two block wall times. Model startup and warmup are outside the measurement window.

The TCP pilot exposed a fixed two-second deadline on the source release RPC. At four-way concurrency it could queue behind another export. The source release now uses the remaining request deadline. Both measured modes use the same 120-second HTTP request budget. The split service still defaults to 30 seconds when this setting is omitted.

A pilot using the 128-token prompt in the mixed case produced different completion lengths across resident worker restarts. The measured mixed case alternates 1024+32 and 3968+16, and the 128+32 case remains in a separately recorded diagnostic. The older [M7 numerical acceptance](#m7-k3d-default-paged-decode-acceptance) also observed space versus EOS at step 21 on this prompt. The cause of the resident short-fixture variation has yet to be isolated.

| Prompt + output cap | Concurrency | TCP requests/s | IPC requests/s | TCP tokens/s | IPC tokens/s | TCP P95 | IPC P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 + 32 | 1 | 0.599 | 1.655 | 12.58 | 34.76 | 1.767 s | 0.640 s |
| 1024 + 32 | 2 | 0.630 | 1.751 | 13.24 | 36.78 | 3.314 s | 1.266 s |
| 1024 + 32 | 4 | 0.677 | 1.848 | 14.21 | 38.80 | 7.527 s | 2.628 s |
| 3968 + 16 | 4 | 0.182 | 0.559 | 1.82 | 5.59 | 26.534 s | 8.162 s |
| 1024 + 32 and 3968 + 16 | 4 | 0.301 | 0.950 | 4.66 | 14.72 | 20.133 s | 5.688 s |

The 120 paired timed responses agreed on text, completion token count and finish reason. The separately recorded 128+32 diagnostic produced 32 tokens and finished by length in all four TCP observations. All four IPC observations stopped after 21 tokens. The equal-output performance table excludes that diagnostic.

The Decode workers took the same number of paged Decode steps as implied by the measured output token counts and performed zero Prefill. TCP moved 2,812,280,832 bytes of KV payload at each endpoint over the measured workloads. IPC imported 120 slabs and moved zero KV tensor payload bytes through the socket. The socket still carries the handle and lifetime messages.

The two roles returned to 1,365 free pages each after all ten IPC workload blocks and all four concurrent cancellation probes. Active requests, caches, reserved bytes, IPC slab counts and slab bytes all reached zero. Cancelled requests stopped after T1 or T2 while a second request finished normally. The slowest IPC post-workload poll took 3.98 ms, and the slowest IPC post-cancellation poll took 2.98 ms. These windows start after the batch or probe has ended and include the descriptor RPCs.

The Job also killed a resident Decode worker with one mapping live on each role. The supervisor retired the old pair and a restarted pair with fresh epochs produced the expected 21 tokens and drained both roles. Unexpected loss of the exporting Prefill process while Decode holds a mapping remains outside the validated lifecycle.

The Job ran source `54d5e53` on `k3d-mini-pd-m5-four-agent-0`. It used the existing M7 ROCm dependency image with a read-only mounted project wheel. The archive records the GPU UUID, wheel digest and raw HTTP timestamps. [Summary](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/summary.json) · [Raw requests and recovery observations](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/paired.json) · [Killed Decode probe](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/fault.json) · [Job manifest](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/job.json)

After the Job, the regular M7 Executor returned to one replica. The existing Gateway stayed unready with its old gRPC channel after the Executor endpoint recovered. Recreating the stateless Gateway Pod restored readiness without changing its Deployment spec. JSON and SSE smoke checks passed, and the Executor reported 682 free pages again. The locked test suite passed 133 tests. [Restored HTTP smoke](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/restored-http.json) · [Restored Executor metrics](../benchmarks/results/2026-12-10/m8-resident-ipc-k3d/restored-metrics.txt)

### Same-GPU model weight sharing

The supervisor owns two `hipMalloc` slabs totaling 988,065,536 bytes (942.29 MiB) for the pinned Qwen2.5-0.5B-Instruct checkpoint. It validates the checkpoint and publishes a sealed, inherited manifest after the BF16 upload completes. The two Executors independently validate the model revision, physical GPU UUID and deterministic parameter layout before opening the handles. Each imported `Parameter.data_ptr()` is checked against its local slab plus the expected offset. The input embedding and output head share the same `Parameter` object in each worker. The workers retain private FP32 RoPE buffers, execution state and request KV.

The board-level VRAM and GTT counters were sampled 12 times at 50 ms intervals before startup, after both Executors reported ready, after warmup and a four-way run had drained, and after teardown. Each comparison used one private→shared and one shared→private pair. Both modes used identical 192 MiB per-worker KV limits, 512-token Prefill chunks and HIP IPC KV handoffs. Savings subtract each trial's pre-start VRAM median from that trial's idle median before comparing modes. K3d requested one GPU for one container and ran the same committed wheel (`a531665`) over the existing ROCm image.

| Execution environment | VRAM saved before warmup | VRAM saved after warmup |
|---|---:|---:|
| Linux host | 822.25 MiB | 882.68 MiB |
| K3d single Pod | 867.23 MiB | 879.18 MiB |

The two K3d warm VRAM savings were 923.38 and 834.97 MiB. Warm GTT increased by a median 24.84 MiB in the K3d comparisons. The device counters also include process contexts and runtime allocations. The 942.29 MiB figure measures the unique raw weight payload.

Both modes agreed on every token ID and finish reason for the 1024- and 3968-token prompts, including the concurrent four-request batch. The fault probe used SIGKILL on Decode after requests drained while the weight mappings were still live. The supervisor reaped the weight consumers and retired the pair. A fresh shared pair returned the same outputs, and both roles returned all 1,024 KV pages. The lifetime test covers unexpected consumer exit and orderly owner shutdown. Abrupt owner loss remains unvalidated. The regular K3d service returned to one ready replica per role and passed JSON and SSE smoke tests. [Raw host observations](../benchmarks/results/2026-12-11/m8-shared-weights/host.json) · [Raw K3d observations](../benchmarks/results/2026-12-11/m8-shared-weights/k3d.json) · [Summary](../benchmarks/results/2026-12-11/m8-shared-weights/summary.json)

### Qwen4 Q4_K_M reference comparison

Both engines used all three Q4_K_M GGUF shards from revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`. The local SHA-256 of each shard matched the upstream LFS object. The files total 32,897,838,496 bytes. The reference runner used the Qwen4 text configuration from `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` and a Transformers 5.27.0 overlay, while the normal Qwen2 service continued to use its pinned runtime. The GGUF loader and expert staging are implemented in this repository. The reference model uses Transformers for Gated DeltaNet, Qwen Sparse Attention and the rest of the Qwen4 text forward. [Checkpoint files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11) · [Pinned text configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json)

The Qwen4 runner uses the GGUF metadata for the n-gram hash. It fetches the selected PLE rows through a file mapping. Each routed expert comes from its packed GGUF slice and dequantizes to the compute dtype on demand. A bounded LRU retains dequantized expert projections. The other text weights are materialized during startup. The current execution path is single-process, batch one, text-only and greedy. The Qwen2 PD service, its paged kernel and HIP IPC are separate entry points.

The Radeon 8060S comparison used llama.cpp build b12973 on Vulkan and the reference runner on ROCm with BF16 compute. Both evaluated three fixed token prompts of 4, 6 and 32 tokens twice, with a fixed budget of eight generated tokens, MTP disabled for the llama.cpp server, and no reused llama.cpp prompt state. This is a single-request baseline. The runs follow one another on the same host. OS file caches were not flushed between runs.

| Expert cache in reference | Device VRAM peak, llama.cpp / reference | 32-token Prefill, llama.cpp | 32-token first token, reference | 32-token Decode, llama.cpp / reference |
|---|---:|---:|---:|---:|
| 1 GiB | 22.48 / 9.75 GiB | 159 ms | 3.05 s | 41.17 / 1.38 tok/s |
| 4 GiB | 22.45 / 12.70 GiB | 160 ms | 2.62 s | 42.20 / 2.08 tok/s |

The device peaks come from AMD PCI sysfs samples at 50 ms intervals and include the approximately 2.74–2.77 GiB already allocated by the host. llama.cpp reports server-side prompt evaluation time. The reference first-token time includes Prefill, greedy selection and any on-demand weight staging. The reference Decode rate uses the seven inter-token intervals after the first token. These columns have different timer boundaries. Raw loopback HTTP wall times and in-process reference wall times are also recorded. With the 32-token prompt the reference 1 GiB cache had zero hits in these repetitions. The 4 GiB cache had 2,793 hits and 4,999 misses.

Two of the three prompts had exact greedy token parity in both trials at each cache size. The 6-token fixture agreed at T1 and diverged at T2, with token ID 13 from the reference and 48 from llama.cpp. FP32 compute did not restore agreement. With the same forced T1 input, the reference selected 13 both with its Decode cache and with a recomputed prefix. llama.cpp selected 48 in both forms. The recorded diagnostic therefore leaves the underlying numerical difference unresolved. The comparison has not established general output equivalence. The locked default test suite passed 171 tests.

[Summary and hashes](../benchmarks/results/2026-12-11/qwen4-q4km/summary.json) · [1 GiB raw comparison](../benchmarks/results/2026-12-11/qwen4-q4km/comparison-1g.json) · [4 GiB raw comparison](../benchmarks/results/2026-12-11/qwen4-q4km/comparison-4g.json) · [llama-bench raw samples](../benchmarks/results/2026-12-11/qwen4-q4km/llama-bench.json)

### Qwen4 packed expert Decode

The opt-in Q4_K Decode path keeps routed experts packed in a bounded device slab. Each miss stages one expert from the GGUF memory mapping. The two Triton projections process all eight selected experts and decode Q4_K blocks inside the dot product. The packed path uses a host LRU lookup for each layer and single-stream execution. Multi-token Prefill uses the Torch reference with a zero-byte cache for dequantized experts in packed mode. PLE continues to read requested rows from the mapped GGUF.

The same Radeon 8060S ran a fixed 32-token prompt and generated 24 tokens twice per configuration in the same process. Decode excludes the first token, leaving 23 intervals per trial. Round two used fresh KV with the expert cache carried over from round one. The peak is whole-device VRAM across both rounds, including the host's existing allocations. Packed GGUF bytes count staging by the runner and include PLE reads.

| Expert budget | Torch Decode R1 / R2 | Packed Decode R1 / R2 | Torch / packed device VRAM peak | Torch / packed R2 expert hit rate |
|---|---:|---:|---:|---:|
| 4 GiB | 2.25 / 2.16 tok/s | 4.53 / 5.02 tok/s | 12.70 / 12.70 GiB | 64.1% / 100% |
| 8 GiB | 3.45 / 3.60 tok/s | 4.77 / 5.10 tok/s | 16.70 / 16.70 GiB | 89.9% / 100% |
| 16 GiB | 3.30 / 3.55 tok/s | 4.86 / 5.10 tok/s | 20.55 / 24.70 GiB | 100% / 100% |

At 4 GiB, second-round P95 Decode interval fell from 503.6 to 206.8 ms. At 16 GiB, both second rounds hit on all expert requests and the packed path was 1.44× faster. All six configurations generated the same 24 tokens in both trials for this prompt. The earlier six-token fixture still has an unresolved difference against llama.cpp. The 24-token results measure the two native expert paths under the same workload.

With real GGUF weights from layer 0, a seeded input and fixed routing, the median of 50 warmed expert forwards including device completion fell from 2.10 to 0.411 ms. Maximum BF16 output absolute error was 0.00390625 and RMSE was 0.000269. The locked suite passed 174 tests, including small and checkpoint-sized Q4_K projection cases against Torch.

In a separate 4 GiB packed trace, `rocprofv3` measured one warmed Decode step after a 32-token prompt. GPU kernel time summed by its corresponding HIP launch inside the ROCTx module ranges was 69.7 ms in Gated DeltaNet, 25.8 ms in sparse attention and 19.9 ms in routed experts, of which 18.8 ms was Q4_K matvec. The expert scopes called `hipMemcpyWithStream` 80 times. The profiled step took 269.1 ms with tracing enabled. The module GPU times are sums of dispatch durations and host scopes can overlap asynchronous device execution. The low-register projection variants reported 48 and 64 allocated VGPRs in the driver trace.

[Raw Decode trials](../benchmarks/results/2026-12-11/qwen4-decode/) · [Fixed-route layer samples](../benchmarks/results/2026-12-11/qwen4-decode/fixed-route-layer0.json) · [ROCm trace summary](../benchmarks/results/2026-12-11/qwen4-decode/rocprof-packed-4096.json)

Reproduce the fixed-route comparison with the local checkpoint.

```bash
uv run --locked --offline python benchmarks/run_qwen4_expert.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --output /tmp/qwen4-expert.json
```

### Qwen4 Q8 projections and fused recurrence

The Q8_0 path applies to the Gated DeltaNet `qkv`, `z` and output projections and the vocabulary head. Weight loading restores the GGUF value-head order while preserving Q8_0 scale and code blocks. The resident tensors keep int8 codes and FP16 scales in separate arrays. The single-token GEMV rounds each expanded weight to BF16 before FP32 accumulation. Multi-token execution uses bounded Torch BF16 expansion. The independent fused Gated DeltaNet path updates the FP32 recurrent state and computes the output in one Triton kernel per layer. It delegates uncached and multi-token calls to the Transformers forward. The integration uses separate Q8 projections for `qkv` and `z`.

The fixed-input layer-0 microbenchmark used the verified Q4_K_M GGUF checkpoint and 30 synchronized samples per configuration on Radeon 8060S.

| Workload | Torch BF16 | Q8_0 Triton |
|---|---:|---:|
| `qkv` and `z`, separate projections | 1.176 ms | 0.253 ms |
| `qkv + z`, joined microbenchmark | 0.914 ms | 0.222 ms |
| Gated DeltaNet output | 0.273 ms | 0.113 ms |
| Vocabulary head | 9.609 ms | 3.005 ms |

The largest absolute error in this microbenchmark was 0.0078125. The isolated vocabulary projection agreed on greedy selection and all 10 top candidate IDs for the fixed input. The recurrent unit test compares outputs and FP32 state after each of 36 consecutive updates against Torch. All 181 tests passed.

The 32-token workload kept both runners on the previous packed Q4_K expert path with the same 4 GiB budget. The measurements cover 23 Decode intervals per trial. Both rounds use fresh KV and the second round retains the expert cache.

| Projection and recurrence path | Decode R1 / R2 | R2 P95 token interval | Whole-device peak |
|---|---:|---:|---:|
| Torch reference | 4.75 / 5.89 tok/s | 209.2 ms | 12.70 GiB |
| Q8_0 vocabulary head | 5.25 / 5.37 tok/s | 198.7 ms | 12.26 GiB |
| Q8_0 Gated DeltaNet projections | 6.17 / 6.42 tok/s | 161.5 ms | 12.12 GiB |
| All Q8_0 projections | 6.46 / 7.12 tok/s | 158.6 ms | 11.45 GiB |
| All Q8_0 projections with fused recurrence | 7.42 / 7.52 tok/s | 144.5 ms | 11.45 GiB |

All five configurations produced identical 24-token sequences in both short-context trials. The optimized path can be enabled with `--q8-projections all --fused-gdn-decode`. The reference configuration remains the default.

At 4,088 input tokens plus eight output tokens, both the Torch reference and the combined optimized path produced the same greedy sequence. Decode improved from 3.52 to 5.12 tok/s and the whole-device peak fell from 16.02 to 14.63 GiB. At 1,024 input tokens, the natural greedy runs differed beginning at the second output token. A separate replay forced the same input tokens and found that all three paths selected the same IDs at the recorded positions, with differing logit values. The replay did not reproduce the free-running difference. Exact long-context greedy parity remains unverified.

In a separate warmed 32-token Decode trace, the ROCm kernel time attributed to Gated DeltaNet fell from 68.75 ms to 25.07 ms and the vocabulary head from 12.59 ms to 3.94 ms. Gated DeltaNet kernel launches dropped from 1,830 to 960. The combined trace recorded 30 fused recurrent kernel launches and a peak of 64 allocated VGPRs for Q8_0 GEMV. Sparse attention still accounted for 21.98 ms of cumulative GPU kernel time and 67.00 ms of host range time on that trace. Host ranges can include asynchronous GPU work and are not additive with GPU kernel times.

[Projection microbenchmark](../benchmarks/results/2026-12-11/qwen4-q8-decode/projections.json) · [Raw Decode trials](../benchmarks/results/2026-12-11/qwen4-q8-decode/) · [ROCm trace](../benchmarks/results/2026-12-11/qwen4-q8-decode/rocprof-all-fused.json) · [1,024-token replay](../benchmarks/results/2026-12-11/qwen4-q8-decode/1024-logit-probe.json)

### Qwen4 indexed QSA Decode

The opt-in QSA path consumes the physical token indices produced by the Qwen4 indexer. A split Triton kernel reads selected K/V rows in place and reduces softmax partials. Invalid indices contribute zero. With unpadded single-token input, all rows are eligible until the completed compression groups exceed the 2,048-token budget. The runner skips index scoring and selection at those lengths while maintaining the raw tail and completed compressed keys. The first pruned length for ratio four is 2,052 KV tokens. Q8 mode reuses the resident Q8_0 projection kernel for Q/K/V/O. Prefill expands one of those weights at a time and keeps the BF16 projection shape.

The control retained packed experts, Q8 Gated DeltaNet and vocabulary projections, and fused recurrence, with a 4 GiB expert budget. ROCTx markers distinguish QSA indexer, mask construction, KV append and the attention operator that reads the KV cache. Kernel times are assigned by correlated HIP launch. Nested markers count the same dispatch in both parent and child totals.

Baseline cumulative GPU kernel time across all ten QSA layers for one Decode step follows. Context lengths are the prompts before the warmup and profiled steps.

| Prompt | Indexer | Top-k and rank translation within indexer | Dense mask | KV append | KV read and attention | Q and O projection |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 3.92 ms | 1.15 ms | 0.36 ms | 0.11 ms | 0.77 ms | 11.94 ms |
| 1,024 | 6.33 ms | 1.90 ms | 0.51 ms | 0.48 ms | 2.14 ms | 13.66 ms |
| 4,088 | 4.94 ms | 1.66 ms | 0.42 ms | 1.28 ms | 4.52 ms | 15.02 ms |

The profile can be repeated from the ROCm environment. Omit `--qsa-decode indexed-q8` for the control.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline /opt/rocm/bin/rocprofv3 \
  --runtime-trace --output-format csv --output-directory /tmp/qsa-profile -- \
  python benchmarks/profile_qwen4_qsa.py --model "$QWEN4_GGUF_FIRST_SHARD" \
  --config "$QWEN4_CONFIG" --context 4088 --qsa-decode indexed-q8
uv run --locked --offline python benchmarks/summarize_qsa_trace.py /tmp/qsa-profile
```

The final indexed Q8 trace reduced the ten layers' cumulative attention GPU time from 19.10 to 4.11 ms at 32 tokens and from 28.68 to 7.82 ms at 4,088 tokens. At 4,088 tokens, Q/O projection dropped from 15.02 to 2.34 ms and the KV-consuming attention operator from 4.52 to 0.55 ms. Dense mask construction was eliminated. The indexed kernel still uses the long-context QSA Top-k selection. GPU profiling reported up to 48 allocated VGPRs with the smaller long-context merge tile. KV head strides are runtime arguments so growing the dynamic cache does not require recompiling the kernel.

Each throughput process completed one unmeasured warmup request with the same prompt and output budget before timings. It then ran with a fresh sequence cache and reused the expert cache. The 32-token workload generated 24 output tokens per measured round. Both longer workloads generated eight output tokens.

At 32 input tokens, warmed Decode throughput was 7.30–7.34 tok/s for the control, 8.46–8.72 tok/s for indexed attention with BF16 Q/K/V/O, and 9.07–9.11 tok/s when the Q8_0 projections were enabled. The combined path reduced P95 from 141.1 to 113.8–114.9 ms and peak device VRAM from 11.37 to 11.18 GiB. All three modes generated the same 24 IDs in both measured trials.

The 1,024-token greedy runs diverged at output token two. A fixed-token replay feeds the control's seven Decode input IDs to both modes while recording each mode's own predictions. It measured 7.39 tok/s for the control, 8.79 tok/s for indexed attention with BF16 projections, and 9.20 tok/s with Q8 projections along the same input trajectory. The indexed BF16 path matched every control prediction. The Q8 projection path differed on the second prediction. Optimized QSA remains opt-in.

At 4,088 prompt tokens, the combined path improved warmed Decode from 6.82 to 7.51 tok/s and P95 from 158.4 to 139.2 ms. Whole-device peak fell from 14.56 to 14.32 GiB. The eight output token IDs matched. The locked test suite passed 187 tests with one overlay-dependent test skipped. That test passed separately with the Qwen4 overlay and covers compressed state and index agreement when crossing 2,052 KV tokens.

[Warmed trials and phase breakdowns](../benchmarks/results/2026-12-11/qwen4-qsa-decode/) · [Long-context baseline trace](../benchmarks/results/2026-12-11/qwen4-qsa-decode/profile-control-4088.json) · [Long-context optimized trace](../benchmarks/results/2026-12-11/qwen4-qsa-decode/profile-indexed-q8-4088.json)

### Qwen4 resident routing and Decode blocks

The resident modes load the same 16.875 GiB Q4_K expert slab in bounded groups. Device addresses use the fixed slot equation `layer * num_experts + expert_id`. CPU mode reads the expert IDs and sends the slot map. GPU mode sorts the route IDs and retains their original score positions on-device. Both accumulate in the same expert order. Packed expert residency applies to the single-token path. Multi-token Prefill uses the Torch expert path.

The shorter test used a 32-token prompt and 24 output tokens with two measured requests. The longer test used a 4,088-token prompt and eight output tokens with one measured request. Each configuration did one unmeasured warmup with the same prompt and output budget. KV was recomputed for each request. The native variants use the previous indexed-Q8 attention, fused Gated DeltaNet and packed projections. The llama.cpp b12973 Vulkan comparison used the same GGUF revision, batch one, a 4,096-token context, greedy sampling, MTP disabled and prompt-cache reuse disabled. Throughput uses the output-token intervals after T1. Native timings include returning the token ID to the host. llama.cpp timings come from the server. VRAM peaks are whole-device samples.

| Mode | 32-token Decode | 32-token peak | 4,088-token Decode | 4,088-token peak |
|---|---:|---:|---:|---:|
| 4 GiB on demand | 8.64–8.68 tok/s | 10.65 GiB | 7.18 tok/s | 13.79 GiB |
| Resident CPU routing | 8.07–8.52 tok/s | 23.52 GiB | 6.91 tok/s | 26.67 GiB |
| Resident GPU routing | 8.30–9.02 tok/s | 23.55 GiB | 7.31 tok/s | 26.66 GiB |
| 4 GiB on demand with joined Q8 shared experts | 8.66–8.91 tok/s | 10.56 GiB | | |
| 4 GiB on demand with graph blocks | 10.43–10.53 tok/s | 10.98 GiB | | |
| 4 GiB on demand with both | 10.78–10.83 tok/s | 10.90 GiB | 8.41 tok/s | 14.10 GiB |
| llama.cpp | 43.65–44.96 tok/s | 21.96 GiB | 39.45 tok/s | 21.90 GiB |

Every measured configuration produced the same token IDs within each prompt length. All warmed native trials had zero routed-expert misses on these prompts. The separate ROCm trace of one short Decode step showed 80 `hipMemcpyWithStream` calls inside the 40 expert scopes with CPU routing and zero with GPU routing. The two trace runs showed 280 and 240 GPU dispatches in the same scopes, respectively. The measured advantage of residency was small, with overlapping short-context throughput ranges and roughly 13 GiB more device memory than the on-demand reference.

The graph mode captures only the fixed-shape Hyper-Connection and shared-expert blocks. Stateful attention and expert dispatch run through their existing calls. The joined shared-expert option uses one Q8_0 GEMV for gate and up in Decode. Opening both options reduced short-context token interval P95 from 120.9–122.5 to 97.1–97.6 ms and long-context P95 from 147.7 to 123.4 ms. The locked suite passed 192 tests with one overlay-dependent case skipped. The Qwen4 overlay case passed in a separate run.

[Raw benchmark and traces](../benchmarks/results/2026-12-11/qwen4-resident-decode/) · [CPU routing trace](../benchmarks/results/2026-12-11/qwen4-resident-decode/profile-cpu.json) · [GPU routing trace](../benchmarks/results/2026-12-11/qwen4-resident-decode/profile-gpu.json)

### Qwen4 continuous recurrent Decode segments

The native runner captures eleven recurrent segments on the tested checkpoint. Nine span three consecutive Gated DeltaNet layers and two span one layer each. In total, 29 of 40 decoder layers execute inside these graphs. QSA layers and the PLE layer remain outside the segment graphs. The segments require GPU-resident expert routing and the fused GDN path. The `eager` control runs the same recurrent spans and GPU expert routing with direct dispatch. The `block` control uses the previous fine-grained graphs for Hyper-Connection and shared experts across every layer. All three modes run the same projections, expert weights and attention algorithms.

The first Decode call captures using the initialized convolution, recurrence and sequence-count buffers. Capture warmups snapshot and restore all three tensors. A subsequent request seeds the same working addresses from its own Prefill cache once, before any graph replay. The model runner processes requests sequentially on one stream. The 16.875 GiB resident expert slab is common to the three modes.

All performance trials used one warmup request before measurement on Radeon 8060S. The short workload uses a 32-token prompt and 24 output tokens over three measured rounds. The long workload uses 4,088 input and eight output tokens over one measured round. Throughput excludes the first token. VRAM peaks include all device allocations during the measured process.

| Mode | Short Decode | Short P95 token interval | Short peak | Long Decode | Long P95 token interval | Long peak |
|---|---:|---:|---:|---:|---:|---:|
| Direct dispatch for recurrent segments | 8.56–9.56 tok/s | 109.1–124.8 ms | 23.86 GiB | 7.72 tok/s | 133.7 ms | 27.05 GiB |
| Fine-grained graph control | 12.41–12.76 tok/s | 82.1–86.7 ms | 24.05 GiB | 9.31 tok/s | 111.2 ms | 27.19 GiB |
| Continuous recurrent graphs | 13.67–13.82 tok/s | 74.4–75.0 ms | 25.10 GiB | 12.39 tok/s | 82.0 ms | 28.26 GiB |

The three modes produced identical token IDs in both workloads. Compared with fine-grained graph replay, the continuous segments improved the median short-context Decode throughput by 8.7% and the measured long-context Decode throughput by 33%. Whole-device peak rose by approximately 1.05 GiB and 1.08 GiB, respectively.

In a separate ROCm trace of one warmed short-context step, direct host kernel launch calls fell from 3,788 to 859 while HIP Graph launches rose from 34 to 45. GPU dispatch counts were 4,416 and 4,427. The tracing run is used to count submissions. The timing table uses uninstrumented trials because tracing graph replay changed the observed step duration.

A fixed-token replay check reused the same eleven graphs across five successive requests with prompt lengths 1, 32, 6, 1,024 and 1. All eight predictions per request and all phase counters matched the reference route on the same loaded weights. The locked suite passed 194 tests, with one Qwen4 overlay test skipped. That test passed with the overlay loaded.

[Raw Decode trials and ROCm traces](../benchmarks/results/2026-12-11/qwen4-segment-decode/) · [Cross-request fixed-token replay](../benchmarks/results/2026-12-11/qwen4-segment-decode/mixed-request-parity.json)

### Qwen4 integer Decode and static QSA

The tested gfx1151 uses an aligned four-lane integer dot product with unsigned Q4_K codes and signed Q8 activation bytes. The kernel accounts for the Q4_K group minimum in the accumulator. Gate/up quantizes the input once for all eight selected experts. Optional down quantizes the activated vector once per expert. The 32-value quantization groups use symmetric rounding with a scale per group. The Q8_0 projection path applies signed dot products to the resident Q8 weight bytes and Q8 activation bytes. All of these paths are opt-in.

On the fixed real layer-0 input, the median packed-expert forward was 345.6 µs with BF16 activation, 257.7 µs with integer gate/up, and 218.0 µs with both integer projections. Timings include activation quantization and GPU completion. Integer gate/up differed from the packed BF16 output by 0.00417 RMSE and 0.0234375 maximum absolute error. Integer gate/up/down differed by 0.00563 RMSE and 0.0390625 maximum absolute error. Unit tests compare integer dot products with a dequantized reference, including half-step rounding and zero input.

The combined path also fuses Hyper-Connection normalization and mixing, joins GDN QKV and Z, uses packed GGUF Q8 projections where supported, fuses GDN convolution with its in-place history update, and uses direct physical-index translation for unpadded QSA. PLE computes the signed hash on the host from the known token history and stages the same GGUF rows on demand.

When the complete input plus output budget is at most 128 tokens, the optional short QSA graph uses fixed KV storage seeded once from the request's Prefill cache. A device position controls which rows may participate in attention. The complete request fits below the index pruning budget and its cache is private to generation. GDN and QSA share two replay segments, with PLE outside. Longer requests use the dynamic QSA path.

The final Q8_0 kernel sums the eight integer dot products in each 32-value group before applying both quantization scales for the large GDN and vocabulary shapes. On synthetic inputs with the same widths and row counts as the model, the median synchronized GEMV moved from 318 to 251 µs for 12,288 × 2,048 and from 222 to 137 µs for 2,048 × 4,096. The selected variants used 26 and 35 VGPRs per thread as reported by Triton. A separate tiling candidate changed the fifth greedy prediction at 4,088 input tokens and was discarded.

The following trials use the same Qwen4 Q4_K_M shards and Radeon 8060S as the continuous-segment tests. The native runner and llama.cpp b12973 on Vulkan used greedy batch-one generation and a 4,096-token context limit. MTP and llama.cpp prompt-cache reuse were disabled. Each runner did one warmup request. Throughput excludes time to first token. The short workload generated 24 tokens per trial and the long workload generated eight. VRAM is the sampled whole-device peak. The native measurement includes copying the greedy token ID to the host, while llama.cpp throughput comes from server timings.

| Mode | 32-token Decode | Short P95 | Short peak | 4,088-token Decode | Long P95 | Long peak |
|---|---:|---:|---:|---:|---:|---:|
| Native recurrent graphs with BF16 expert activations | 13.73–13.86 tok/s | 73.19–74.98 ms | 25.07 GiB | 12.39 tok/s | 81.47 ms | 28.32 GiB |
| Native early integer rounding and grouped Q8 | 22.16–22.56 tok/s | 45.72–46.66 ms | 24.48 GiB | 20.01 tok/s | 52.30 ms | 28.53 GiB |
| Native exact half-step rounding and grouped Q8 | 21.97–23.54 tok/s | 44.92–46.56 ms | 24.48 GiB | 20.31 tok/s | 51.47 ms | 28.52 GiB |
| llama.cpp Vulkan | 43.65–44.96 tok/s | | 21.96 GiB | 39.45 tok/s | | 21.90 GiB |

The early grouped run produced the same greedy token IDs as both controls at both lengths. A dequantized reference test then identified an activation whose magnitude rounded down at a half step with the reciprocal approximation. The revised encoder uses the normalized magnitude, applies round-to-nearest with ties away from zero, and passes the check at 512, 2,048 and 4,096 channels. With exact half-step rounding, the short prompt still matched both baselines and the long prompt's fifth output changed from token 100 to token 17317. Eight mixed requests also check fixed-token replay and phase counters with graph reuse. Their request budgets include both 128 and 129 tokens.

In a separate instrumented Decode step at 4,088 prompt tokens, the combined kernels before grouped Q8 tiling accumulated about 42.15 ms of GPU execution with eager segment dispatch. Q8 GEMVs accounted for 16.29 ms, rocBLAS GEMMs for 9.59 ms and integer Q4_K expert GEMVs for 4.50 ms. These are aggregated kernel durations for an instrumented configuration. Full ROCm kernel tracing crashed during optimized graph replay on this machine. The lighter HIP API trace completed and recorded 115 direct kernel submissions and six graph launches for one short step. The throughput table uses uninstrumented runs.

#### Paired Q4 expert reads and same-session Vulkan comparison

The Q4_K GEMV now loads each packed word once and uses its low and high nibbles in two dot products. It applies each 32-value scale and minimum after reducing the integer products. The down path fuses SwiGLU with activation quantization and preserves the BF16 intermediate roundings. The combined runner also fuses the GDN gate projections and Hyper-Connection residual additions, and uses a single-vector router projection. An in-place GDN state experiment and a fused Hyper-Connection up-projection experiment were reverted. Their runs remain available in the raw results.

In the Q4 synthetic kernel comparison with the same dimensions and eight experts, the 1,024 × 2,048 expert gate/up matrix went from 163 to 112 µs and the 2,048 × 512 down matrix went from 114 to 75 µs. The paired kernels reported 49 and 26 VGPRs per thread. The end-to-end paired Q4 runs reached 19.34–19.81 tok/s at 32 input tokens and 17.80 tok/s at 4,088 input tokens. The preceding configuration in the same session reached 17.78–19.58 and 15.98 tok/s, respectively.

A separate llama.cpp b12973 Vulkan trace used a 32-token prompt and 12 output tokens. The median per-Decode aggregate was 20.90 ms across 22 single-token trace groups. The two large GDN Q8 projection families accounted for 4.00 and 1.74 ms of median aggregate device time. In the native eager trace before paired Q4, those families accounted for 4.72 and 3.10 ms across one step, and the expert GEMVs for 9.81 ms. Operator timing counts and durations include profiler effects. The uninstrumented rerun of llama.cpp recorded 44.05–44.19 tok/s short and 36.12 tok/s long.

With Torch Top-k, the combined Decode path measured 20.35–20.52 tok/s short with 50.23–50.87 ms P95, and 17.55 tok/s long with 61.36 ms P95. Device peaks were 24.79 and 28.81 GiB, respectively. Three additional long trials measured 17.35–17.49 tok/s and 59.90–62.35 ms P95. A standalone microbenchmark on real weights measured 416.8 µs with BF16 activations, 257.2 µs with integer gate/up and 157.5 µs after also enabling the integer down path with fused SwiGLU.

An eager HIP trace at 32 prompt tokens after pairing the Q4 reads and fusing the GDN gates recorded 2,740 GPU dispatches totaling 46.66 ms. Q4 expert projections took 6.20 ms, the two large GDN Q8 projection families took 4.92 and 3.13 ms, and the Q8 vocabulary projection took 2.88 ms. This trace used Torch Top-k and direct dispatch instead of replay. It measures operator costs under tracing, and the throughput measurements below use uninstrumented graph replay.

Re-running the earlier native BF16 expert path in the same session measured 10.19–10.47 tok/s short and 8.69 tok/s long. Earlier native trials were faster in absolute terms, including a 23.54 tok/s short trial and a 20.31 tok/s long trial with a different rounding result. Use the same-session controls for the speedup comparison.

For single-token routing with 256 experts, a single Triton kernel now performs FP32 softmax, Top-k selection and optional renormalization. Tied probabilities are ordered by expert ID. The kernel matched the selected expert sets and BF16 scores of the Torch control across 4,096 synthetic rows. Its event microbenchmark measured 16.1 µs compared with 95.3 µs for the unfused Torch operations, and Triton reported 34 VGPRs.

With fused Top-k, the eager HIP trace recorded 2,500 dispatches totaling 44.77 ms. The 40 Top-k launches totaled 0.26 ms. The expert GEMVs, the two large GDN Q8 projection families and the Q8 vocabulary projection still contributed 5.39, 4.84, 3.08 and 2.96 ms, respectively.

| Same-session mode | 32-token Decode | Short P95 | 4,088-token Decode | Long P95 |
|---|---:|---:|---:|---:|
| Native BF16 expert control | 10.19–10.47 tok/s | 99.48–100.93 ms | 8.69 tok/s | 118.65 ms |
| Native combined path with fused Top-k | 21.50–21.80 tok/s | 46.74–48.59 ms | 18.57 tok/s | 55.57 ms |
| llama.cpp Vulkan | 44.05–44.19 tok/s | | 36.12 tok/s | |

The fused Top-k configuration reached 49% and 51% of llama.cpp throughput with 24.81 and 28.86 GiB of peak device memory. It matched the greedy token IDs on both fixed prompts and all timed Decode trials had zero routed-expert cache misses. On eight additional mixed-length requests, fixed-token replay reproduced the same-weight, same-precision eager predictions and phase counters. The locked suite passed 208 tests and skipped two overlay-dependent cases, which passed separately with the overlay loaded.

[Raw native trials and traces](../benchmarks/results/2026-12-11/qwen4-int8-decode/) · [Cross-request replay](../benchmarks/results/2026-12-11/qwen4-int8-decode/mixed-request-parity-topk.json) · [Same-model Vulkan profile](../benchmarks/results/2026-12-11/qwen4-int8-decode/profile-llama-vulkan-32.json)

### Qwen4 32K context comparison

The Radeon 8060S ran the same Q4_K_M shards with the optimized native Decode path and llama.cpp b12973 on Vulkan. Each engine ran batch-one greedy generation with 24 output tokens and one full-length warmup per context. The timed sample counts were one for native and two for llama.cpp. The prompt used the benchmark's fixed token pattern, with 4,072 input tokens at 4K and 32,744 at 32K. llama.cpp used no prompt caching or MTP. Native Prefill used 2,048-token chunks and carried the cache across chunks. At both lengths the native timed Decode had zero routed-expert cache misses.

| Context | Native Decode | llama.cpp Decode | Native time to first token | llama.cpp prompt eval | Native peak device memory | llama.cpp peak device memory |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 21.43 tok/s | 33.59–33.76 tok/s | 18.91 s | 6.27–6.53 s | 27.36 GiB | 22.26 GiB |
| 32,768 | 14.68 tok/s | 34.10–37.14 tok/s | 393.90 s | 43.59–44.58 s | 93.58 GiB | 23.20 GiB |

Decode throughput uses the 23 token intervals after the first token. Native time to first token includes the generation path's first-token selection and host transfer. llama.cpp prompt eval comes from the server timing. Peak memory samples cover the whole device across model load, warmup, Prefill and Decode. The native 32K token interval P95 was 71.17 ms. All 24 greedy output IDs matched within each context length.

Native Decode throughput fell by 31.5% from 4K to 32K, reaching 41.2% of the median 32K llama.cpp rate. Native time to first token grew by about 21×. The multi-token native Prefill path still materializes individual experts for Torch and builds a dense attention mask from the selected indices. The 32K Prefill counted 49,066 expert cache misses and about 80.86 GiB of logical packed weight reads. The memory sample includes temporary and reserved allocations throughout the run.

[Raw 4K and 32K comparison](../benchmarks/results/2026-12-12/qwen4-context-32k/)

### Optimized Qwen4 Prefill

The native runner can unpack routed experts directly from the GPU-resident Q4_K slab. It sorts the routes once per layer, dequantizes up to eight experts into BF16 at a time and accumulates tokens in expert-ID order. The indexed QSA Prefill path uses the reference indexer's physical KV selections and reads those rows directly. It shares a tile across the query heads in a KV group and merges split softmax states. The probability-weighted value product uses a BF16 high part and a BF16 residual with FP32 accumulation.

For a fixed 8,192-token instrumented prompt, resident expert Prefill reduced the expert stream intervals from 17.55 to 8.24 seconds and removed 13,092 expert cache misses. Adding tiled indexed QSA reduced the complete Prefill from 36.93 to 21.04 seconds against the control, with the same first predicted token. Module events measure elapsed intervals on the GPU stream and can include idle gaps while the host prepares work. The profiles include first-use compilation.

On gfx1151, the selected QSA tile of 64 rows used 216 VGPRs in the synthetic production-shape test. The lower-pressure tile of 16 rows with eight warps used 79 VGPRs, with device time of 6.04 ms versus 3.28 ms for the selected variant. The implementation bounds query tiles to 2,048 rows and slices earlier for the split-merge offset limit.

The full benchmark reused the prompts, model revision, native Decode configuration and 2,048-token Prefill chunks from the 32K comparison. The optimized native configuration completed one full warmup and one measured run per context. Memory peaks cover load, warmup, Prefill and Decode on the whole device.

| Context | Previous native first token | Optimized native first token | Optimized Decode | Previous → optimized peak memory |
|---|---:|---:|---:|---:|
| 4,096 | 18.91 s | 10.45 s | 22.49 tok/s | 27.36 → 26.85 GiB |
| 32,768 | 393.90 s | 83.09 s | 20.44 tok/s | 93.58 → 27.86 GiB |

At 32K the optimization reduced first-token latency by 78.9%, reproduced all 24 greedy output IDs from the previous native and llama.cpp runs, and recorded zero expert cache misses in both phases. Logical packed weight reads counted during Prefill fell from 80.86 GiB to 75,456 bytes. The resident slab is staged at load time before those counters. At 4K, the combined path changed the first greedy token from 17317 to 100, with the remaining 23 tokens matching.

The 4K ablation measured 11.35 seconds with resident expert Prefill alone and matched all 24 tokens. Indexed QSA alone measured 17.71 seconds and produced the same first-token difference as the combined path. The locked suite passed 212 tests and skipped two overlay-dependent cases, which passed separately with the overlay loaded.

[Raw optimized trials and phase profiles](../benchmarks/results/2026-12-12/qwen4-prefill-opt/)

### Qwen4 Gated DeltaNet Prefill

The multi-token GDN path fuses four-tap causal convolution with SiLU and prepares grouped Q/K normalization, Q scaling, beta scaling and the head-major FP32 layout in one kernel. The convolution continues to use the model's cache update API. The recurrent scan pairs the reads of the previous state in one FP32 GEMM per chunk. A second GEMM pairs the local output and the state correction. It writes the final FP32 recurrent state to the existing cache. The path applies to unpadded BF16 batch-one inference with a cache and does not enter when recurrent rollback is recording intermediate states.

A merged right-hand side for the two triangular solves raised `HIPBLAS_STATUS_ALLOC_FAILED` at the 2,048-token layer shape. Splitting the batch into groups of 256 solved the allocation issue, but raised the isolated solve interval from about 3.7 to about 16 ms. The selected path retains the separate solves and 64-token scan chunks.

On one real-weight layer at 2,048 input tokens, the paired-scan experiment reduced the median scan interval from 15.88 to 7.49 ms starting empty and from 13.71 to 7.38 ms starting with cached state. The integrated path with the convolution and Q/K/V preparation reduced median whole-layer time from about 52.7 to 38.3 ms starting empty and from 45.2 to 33.5 ms with cached state. The layer probe used sampled activations and four measured runs after warmup. Maximum absolute FP32 state differences were below 1.8e-7, and output RMSE was below 2.8e-5.

The end-to-end runs use the same 2,048-token Prefill chunks, 24-output greedy budget and one full warmup as the preceding results. The 4K control uses resident expert Prefill, while the 32K control also enables indexed QSA Prefill.

| Context | Previous first token | GDN first token | GDN Decode | Previous → GDN peak device memory |
|---|---:|---:|---:|---:|
| 4,096 | 11.35 s | 10.59 s | 18.37 tok/s | 27.30 → 27.34 GiB |
| 32,768 | 83.09 s | 68.61 s | 20.02 tok/s | 27.86 → 27.88 GiB |

In the 8K instrumented A/B, total Prefill moved from 21.56 to 18.01 seconds and GDN stream intervals moved from 10.05 to 6.47 seconds. Both produced token 100 first. The profiler includes first-use compilation and stream gaps.

The 32K run matched all 24 output IDs from the preceding native and llama.cpp runs. In the first 4K run and two timed repeats at 10.00–10.06 seconds, 18 of 24 positions matched the resident-expert control. In a separate direct-Prefill probe, both paths selected the same first token, with the two highest BF16 logits separated by 0.125 in the control and 0.25 in the optimized path. The new path is opt-in. The locked suite passed 214 tests with three overlay-dependent cases skipped. Those cases passed with the overlay, including a test comparing output, convolution state and FP32 recurrence through two Prefill chunks and the following Decode step.

A same-process 4K replay supplied the control's 23 Decode input IDs to both modes. The control reproduced all 24 predictions. In two trials the optimized mode chose token 100 instead of 17317 at the Prefill-to-Decode boundary, then matched all 23 subsequent predictions on the supplied trajectory. The free-running tests diverged at positions 1, 5, 9, 13, 17 and 21. These fixed-prompt results establish a greedy-output discrepancy and localize it on the tested replay. The GDN state tests validate numerical tolerance for their tested inputs. Exact greedy compatibility for this prompt requires retaining the reference GDN Prefill path.

[Raw GDN benchmarks and layer measurements](../benchmarks/results/2026-12-12/qwen4-gdn-prefill/) · [4K fixed replay](../benchmarks/results/2026-12-12/qwen4-gdn-prefill/fixed-replay-4096.json)

### Qwen4 GDN exact input packing experiment

The earlier `fused_gdn_prefill` measurements above used a kernel that changed GDN arithmetic and failed the 4K token-parity check. The current experimental implementation replaces that arithmetic fusion with data movement only: one Triton kernel expands grouped Q/K heads, casts Q/K/V/beta/decay to contiguous FP32, and pads the sequence. The reference normalization, scaling, beta products, chunk matmuls, triangular solves and recurrent scan then run in the same operation order. The four-tap convolution also stays on the Transformers reference path.

The packed inputs were bitwise equal to the reference tensors at a non-aligned 65/128 boundary. Layer-level output and both cache states were bitwise equal across 129, 65, 64 and one-token continuation calls.

The `paired-updates` scan mode combines the local output matrix and transposed key matrix into one batched row set, runs one matrix multiplication, then splits the result for output and state correction. It retains the reference read matmuls and triangular solves. Both the original and transposed paired-read GEMMs changed the 4K generated sequence (the first token changed from 17317 to 100), so those variants were rejected and removed. The transposed attempt measured 10.185 s TTFT versus 11.285 s for the reference in one sample, but its token mismatch makes that speed unusable. With `paired-updates`, every one of the 24 generated IDs matched the reference on the fixed real-model 4K and 32K prompts.

| Context | Reference | Exact input pack | Paired updates | Paired-update token IDs |
|---|---:|---:|---:|---|
| 4,096 | 11.285 s | 11.216 s | 10.467 s | identical |
| 32,768 | 83.258 s | 81.458 s | 79.782 s | identical |

Each figure is one timed request after a full warmup. Paired updates measured 7.2% and 4.2% lower TTFT than the reference at 4K and 32K in these initial samples. The exact input-pack microbenchmark measured 7.16 ms for the reference layout conversions and padding versus 2.89 ms for the fused kernel (median of 20 runs after warmup).

[Raw reference and packed trials](../benchmarks/results/2026-12-12/qwen4-gdn-pack-prefill/)

#### Repeated GDN Prefill comparison

Each context ran on one loaded Qwen4-35B-A3B Q4_K_M model on the Radeon 8060S. Every request started with a fresh sequence cache, used 2,048-token Prefill chunks, and generated 24 tokens greedily. Each path completed one full warmup. The 4K comparison used all six orders of the three paths and the 32K comparison used three cyclic orders. The 4K runs used reference QSA Prefill. The 32K runs held indexed QSA Prefill fixed across paths.

The three paths were Transformers reference GDN, fused GDN input packing and pairwise mask with the reference scan, and the same fused path with paired updates. Comparing the last two isolates the scan change. The percentage reduction is calculated within each block before taking its median. Decode throughput uses the 23 token intervals after the first token.

| Context | Timed blocks | Reference median TTFT | Packed median TTFT | Paired updates median TTFT | Scan-only reduction (median, range) | Reduction vs Transformers (median, range) |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 6 | 11.168 s | 10.917 s | 10.724 s | 1.92% (1.32–2.48%) | 4.19% (3.37–4.73%) |
| 32K | 3 | 83.617 s | 82.069 s | 80.474 s | 1.97% (1.94–2.05%) | 3.74% (3.65–3.94%) |

Paired updates had lower TTFT than both controls in all nine blocks. The scan alone saved a median of 0.209 s at 4K and 1.613 s at 32K. Decode medians for reference, packed, and paired updates were 19.50, 19.43, and 19.32 tok/s at 4K and 19.14, 19.16, and 19.18 tok/s at 32K.

All 27 timed requests and all six warmups matched the recorded reference sequence at their context length. Expert cache misses were zero. The parity result covers the fixed prompts and this hardware configuration. The candidate remains opt-in.

Run the same comparison for each context using the Qwen4 Transformers overlay, the first GGUF shard, and the pinned text config.

```bash
PYTHONPATH="$QWEN4_HF_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_gdn_prefill_ab.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --context 4096 --blocks 6 --output /tmp/qwen4-gdn-ab-4096.json

PYTHONPATH="$QWEN4_HF_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_gdn_prefill_ab.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --context 32768 --blocks 3 --output /tmp/qwen4-gdn-ab-32768.json
```

[Raw ordered trials and output IDs](../benchmarks/results/2026-12-12/qwen4-gdn-prefill-ab/)

#### Warm 32K Prefill stage profile

The profiler used the same Radeon 8060S, Q4_K_M weights, prompt and options as the repeated 32K paired-update run. One full warmup preceded the uninstrumented control and the instrumented request. TTFT was 80.465 s for the control and 81.526 s with instrumentation. All three requests matched the 24 output IDs from the Transformers GDN reference in the repeated comparison.

| Stage | Cumulative stream time | Breakdown |
|---|---:|---|
| GDN layers | 36.114 s | Chunk core 27.637 s, input projections 3.143 s, convolution 2.999 s, norm and output projection 2.276 s |
| MoE blocks | 19.114 s | Routed experts 18.120 s, including 1.825 s of weight unpacking |
| Sparse attention (QSA) | 17.136 s | Indexed attention 11.147 s, indexer 4.178 s |

GPU events enclose each stage on the stream and can include idle time between launches. The breakdowns are nested within the parent rows. Inside the GDN core, triangular solves took 1.794 s, input packing 0.594 s, and pairwise mask generation 0.023 s. The other 25.226 s include normalization, decay preparation, matrix products, the recurrent scan and output materialization.

```bash
PYTHONPATH="$QWEN4_HF_OVERLAY" uv run --locked --offline python benchmarks/profile_qwen4_prefill.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" --output /tmp/qwen4-prefill-profile.json
```

[Per-chunk stream timings and generated IDs](../benchmarks/results/2026-12-12/qwen4-gdn-prefill-ab/profile-32768.json)

#### GDN Prefill scan replay

An additional warmed 32K profile measured 21.394 s inside the recurrent scan, out of 27.184 s in the GDN core. The scan span includes GPU execution and time between launches. A pointwise fusion preserved the tested bits but split the 4K timing comparisons three to three, with median TTFT of 11.259 s for paired updates and 11.262 s with the fusion.

A 2,048-token synthetic scan probe with 32 heads and width 128 measured median device times of 34.088 ms for eager paired updates, 34.070 ms for the pointwise fusion, and 10.474 ms for graph replay including staging and output copies. The probe rotated order across 15 measured iterations, with bitwise equality on the checked FP32 outputs and final state.

The opt-in `--gdn-prefill-scan paired-updates-graph` option captures the existing paired-update scan on ROCm. It shares one capture across GDN layers with the same padded shape and layout on the capture's calling stream. The original implementation copies inputs with their original strides. The [optimized gfx1151 path](#gdn-prefill-state-traffic-on-gfx1151) can write directly into the graph buffers. The output and final state have request-owned storage. Other shapes or streams use the eager scan. The capture stays resident in the model after warmup.

| Context | Matched blocks | Eager median TTFT | Graph median TTFT | Paired TTFT reduction |
|---|---:|---:|---:|---:|
| 4K | 6 | 10.377 s | 8.272 s | 20.19% (14.89–22.35%) |
| 32K | 3 | 79.930 s | 66.467 s | 17.23% (16.84–17.99%) |

Graph replay was faster in all nine blocks and saved a paired median of 2.094 s at 4K and 13.893 s at 32K. All 18 measured requests and four warmups matched the historical Transformers GDN reference's 24 IDs on the fixed prompts. Graph requests replayed 60 scans at 4K and 480 at 32K. Decode medians were 19.96 → 20.09 tok/s at 4K and 19.75 → 19.69 tok/s at 32K.

After capture, the Torch allocator reported 257 MiB more live allocations than before the graph warmup. This is a process allocator measurement. Both timed arms share the graph pool because they run on one loaded model.

```bash
PYTHONPATH="$QWEN4_HF_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_gdn_prefill_ab.py \
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" \
  --context 32768 --blocks 3 --compare-graph --output /tmp/qwen4-gdn-scan-32768.json
```

[Raw scan profiles and paired requests](../benchmarks/results/2026-12-12/qwen4-gdn-scan/)

### Qwen4 long Decode with reserved QSA KV

The dynamic QSA cache normally concatenates the full key and value histories on every Decode token. At 32K, ten layers with two BF16 KV heads of width 256 copy about 640 MiB of history per token, or roughly 1.25 GiB of read and write traffic. The opt-in `--reserve-qsa-kv` path copies each layer's Prefill prefix once on its first Decode step and then writes new rows into a buffer sized to the generation budget. The QSA layer continues to expose only its live prefix. The indexer and attention kernels use the same inputs and arithmetic. The request owns the buffers, and the existing short-QSA workspace handles its own requests.

The 512-token benchmark used the same Q4_K_M model on Radeon 8060S and the same configuration on both sides of the A/B, including graph GDN Prefill, graph recurrent Decode and resident experts. It used 3,584-token and 32,256-token prompts, full warmups, and alternating measurement order. The 4K path used reference QSA Prefill. The 32K path used indexed QSA Prefill. Decode throughput and P95 use the intervals after the first token. A 4K run used a separate seeded prompt and a 1,024-token output.

| Context / output | Pairs | Concat → reserved Decode | Concat → reserved P95 |
|---|---:|---:|---:|
| 4K / 512 | 2 | 19.80 → 19.19 tok/s | 55.45 → 56.67 ms |
| 4K / 1,024, seed 77 | 1 | 20.06 → 19.61 tok/s | 55.58 → 55.97 ms |
| 32K / 512 | 2 | 19.71 → 19.42 tok/s | 55.87 → 56.81 ms |

All 10 timed outputs matched their in-process controls at every position. The independent 4K baseline process selected token 17317 first, whereas both arms in the paired 4K run selected 100. The first token comes from Prefill, before reservation can append a row. The reported parity compares the two arms of the same loaded model.

Across the final 32 instrumented Decode steps at 32K, the mean KV update stream interval across ten QSA layers dropped from 6.77 to 0.21 ms per token. Total QSA fell from 17.47 to 15.04 ms, with higher index and attention intervals in the reserved trace. The full step did not improve. A separate indexed-attention probe at 32K compared several head strides and token-major storage and found bitwise equality with overlapping timing ranges. Reservation remains an opt-in experiment.

The reproducible native runner accepts `--compare-reserved-qsa-kv --warmup-rounds 1 --rounds 2 --output-tokens 512` with indexed QSA and segmented Decode. At 32K use `--context-tokens 32768 --prompt-tokens 32256 --prefill-chunk-tokens 2048 --indexed-qsa-prefill`. Add `--profile-qsa-steps 32` to capture stream event timings for the final 32 Decode steps in separate requests.

[Raw baselines, paired requests and Decode profiles](../benchmarks/results/2026-12-12/qwen4-long-decode/)

### Qwen4 QSA shared Q8 input

The opt-in `--qsa-shared-q8` path quantizes the single-token hidden vector once for three QSA projections. The large Q projection uses the existing grouped GEMV. Joined K/V uses the same four-row ungrouped kernel and a row boundary aligned to its tile. The projections retain the original activation rounding and per-row reduction. This path accepts the Qwen4-35B Q/K/V row counts of 8,192/512/512 at width 2,048 and leaves the multi-token projection calls in their original order.

The production-shape synthetic probe measured median Q/K/V stream time of 71.64 µs for separate quantization and projections and 44.80 µs for shared quantization with joined K/V. The probe used 40 alternating measurement blocks of eight calls per mode. Unit tests compared BF16 outputs bitwise across the three projections.

The same 512-token free-running prompts were used for the model comparison, with one warmup per mode, the default KV concatenation path and the same Prefill and Decode settings in both arms. All 512 IDs matched across both 4K pairs and the 32K pair.

| Context | Pairs | Separate → shared Decode | Separate → shared P95 |
|---|---:|---:|---:|
| 4K | 2 | 19.34 → 20.04 tok/s | 55.90 → 54.28 ms |
| 32K | 1 | 19.02 → 19.47 tok/s | 56.77 → 55.11 ms |

The two 4K pairs both improved Decode throughput. The 32K result is a single pair. Run the long Decode benchmark with `--compare-qsa-shared-q8` to reproduce this comparison. [Raw shared Q8 trials](../benchmarks/results/2026-12-12/qwen4-long-decode/)

### Qwen4 4K first-token divergence

The same 3,584-token prompt produced different first logits in independent processes with identical Prefill settings. The divergence appeared on each process's first request, before Decode or its warmup history. One recorded process split was:

| Process result | Logit for token 100 | Logit for token 17317 |
|---|---:|---:|
| Token 100 | 17.875 | 17.750 |
| Token 17317 | 17.750 | 18.250 |

Embedding and rotary outputs matched bitwise. The first decoder-layer mismatch appeared in layer 0 on the first 2,048-token chunk. Layer 0's input projections, causal convolution, GDN packing and decay mask did match. The earliest differing operation was GDN's FP32 `k_beta @ key.transpose(-1, -2)`, which produces the Gram matrix used in the triangular system. The triangular solve's matrix already differed at its input while its value RHS matched.

The Gram multiply lowers to 1,024 batched products of (64 × 128) by (128 × 64). Saved operands had identical bits, layouts and strides. Across two resulting matrices, 1,798,840 of 4,194,304 values differed numerically and the maximum absolute difference was (4.77 × 10^{-7}). Both matched an FP64 computation of 64 sampled products within (4.93 × 10^{-7}). On the same saved operands, separate hipBLASLt replays dispatched `MT8x8x8` and `MT16x16x8` GEMM kernels and reproduced the two model output hashes. A layer-0 trace also reproduced the second hash with the `MT16x16x16` kernel. These results locate the divergence at GEMM kernel selection and its associated FP32 rounding. They do not identify which input to the library's heuristic changes across processes.

The probe pinned PyTorch's `cublas` preference, which uses rocBLAS on this ROCm build, with `ROCBLAS_USE_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT_BATCHED=0`. Four fresh processes then matched the full first-logit tensor bitwise and all selected token 17317, with logits 17.375 and 17.750 for tokens 100 and 17317 respectively. This uses a different numeric path from either default result. It is a diagnostic control for this prompt.

For a focused reproduction, use the native flags from the 4K long Decode benchmark with `--prompt-tokens 3584 --context-tokens 4096 --prefill-chunk-tokens 2048` and invoke:

```bash
uv run --locked --offline python benchmarks/diagnose_qwen4_first_token.py \
  --logits-output /tmp/qwen4-logits.json --scope model.layers.0 --operator-limit 1 \
  --operator-inputs --operators torch:Tensor.__matmul__ -- "${native_flags[@]}" \
  --blas-policy inherit --output-tokens 2 --rounds 1 --output /tmp/qwen4-run.json
```

Repeat in separate processes. For the rocBLAS control, set the two environment variables above and add `--blas cublas` before `--`. Use `--dump-first torch:Tensor.__matmul__ /tmp/qwen4-gram.pt` to save the operator tensors. With rocprofv3, use `--mark-first torch:Tensor.__matmul__` to exit after that operator, before GPU graph replay.

[Process logits, layer fingerprints and GEMM kernel traces](../benchmarks/results/2026-12-12/qwen4-first-token/)

### Qwen4 rocBLAS startup policy

The Qwen4 CLI and long Decode benchmark now select rocBLAS by default on ROCm, before loading the model or creating a GPU BLAS handle. They disable rocBLAS forwarding to hipBLASLt for regular and batched GEMMs. The returned JSON includes the effective `blas_policy`. Use `--blas-policy inherit` for the previous PyTorch policy or when a launcher owns BLAS configuration. The setting applies to the dedicated process, including graph capture. Programmatic callers can call `configure_qwen4_blas(device)` at startup, before the first GPU BLAS operation. Other callers inherit their process settings.

The narrower controls bracketed either the two GDN Gram/QK products or the entire packed GDN core. Both still produced multiple first-logit hashes across fresh processes. The latter still selected both token 100 and token 17317 on the fixed prompt. A startup policy applies a single backend preference to all stages that use PyTorch BLAS.

The 4K regression used the original 3,584-token prompt and generated 512 tokens. Each process ran one full warmup and one measured request. All six Prefill results from three independent default-policy processes shared the full first-logit SHA-256 and chose token 17317. All three measured sequences matched at every output position. The native CLI also selected `rocblas` without an explicit policy flag and reproduced the first eight IDs.

| 4K process policy | Independent runs | Median TTFT | Median Decode throughput | Median P95 token interval |
|---|---:|---:|---:|---:|
| Inherit | 2 | 8.816 s | 19.064 tok/s | 56.852 ms |
| rocBLAS | 3 | 7.221 s | 21.968 tok/s | 47.194 ms |

Both policies used the same first-logit probe and the same inference flags. The two inherited-policy runs in this comparison happened to agree with each other and used a different first-logit fingerprint from rocBLAS. The cases that split under the inherited policy are retained in the preceding diagnosis.

At 32K, one rocBLAS process ran the 32,256-token prompt with the same graph paths and a 512-token output. The warmup and timed request had identical first-logit hashes. The full timed output also matched the historical 32K sequence. Its TTFT was 67.123 s and Decode throughput was 18.296 tok/s, compared with 65.585 s and 19.193 tok/s in the earlier inherited-policy run. This single historical comparison does not establish a repeatable 32K performance difference.

[Independent process results and narrower controls](../benchmarks/results/2026-12-12/qwen4-rocblas-policy/)

### Qwen4 GDN Q8 Decode profiling and weight reads

The fixed rocBLAS runner generated 512 tokens from the 3,584-token and 32,256-token prompts on the Radeon 8060S. Both contexts used 2,048-token Prefill chunks, graph GDN Prefill, recurrent Decode graphs and GPU resident experts. The 4K run used reference QSA Prefill and the 32K run used indexed QSA Prefill. Each baseline had one full warmup and one uninstrumented request. The separate profiled request used graph replay for the first 24 steps of the last 32-step window and eager recurrence for the last eight. Both profiled requests reproduced their baseline's 512 output IDs.

| Context | Baseline TTFT | Baseline Decode | P95 Decode interval | Complete graph step | Recurrent graph spans | Eager GDN input Q8 | Eager GDN output Q8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 7.175 s | 22.00 tok/s | 47.27 ms | 46.01 ms | 23.79 ms | 4.59 ms | 2.66 ms |
| 32K | 68.046 s | 18.21 tok/s | 56.87 ms | 55.60 ms | 25.24 ms | 5.17 ms | 3.20 ms |

Stream intervals in the last four columns are per-step means. The recurrent graph spans include routed expert and Hyper-Connection work on captured layers. Eager Q8 intervals quantify the two large projections in the eager sample. The profiler sees routed experts outside the graphs and all routed experts in the eager sample. Across the mixed 32-step windows, the ten QSA layers used 10.57 ms per step at 4K and 17.87 ms at 32K.

Several row-tile and warp-count changes altered the FP32 reduction result. Row padding, interleaving pairs of weight rows and alternate thread layouts with the existing FP32 reduction did not show a clear gain. In the cache and row-order sweep with 16 rotating weight buffers, applying the `.cg` hint to packed weight reads preserved all sampled FP32 and BF16 bits. The input projection (12,288 × 2,048) went from 120.46 to 116.51 µs. The output projection (2,048 × 4,096) went from 64.10 to 55.17 µs. A follow-up restricted to the two production kernel variants measured 119.41 → 116.55 µs and 61.76 → 58.54 µs. The candidate retained two rows per CTA, the same reduction order and the same register counts of 26 and 34 per thread on the measured shapes.

The model A/B applied the hint to the joined GDN input and GDN output projections. Each mode had its own warmed recurrent graphs on the same loaded model. Timed requests alternated which mode ran first. All ten timed requests reproduced every one of their context's 512 baseline IDs. Each arm replayed 22,484 spans at 4K and 16,863 at 32K across its warmup and timed requests.

| Context | Pairs | Median Decode throughput | Paired throughput change | Median P95 Decode interval |
|---|---:|---:|---:|---:|
| 4K | 3 | 21.83 → 21.94 tok/s | +0.50% (+0.15% to +0.91%) | 47.37 → 47.26 ms |
| 32K | 2 | 18.02 → 18.21 tok/s | +1.05% (+0.93% to +1.17%) | 57.35 → 56.79 ms |

The measured effect is small on one GPU and one prompt per context. The runner exposes it as the opt-in `--gdn-q8-global-cache` option.

Four fresh 4K processes, two per mode, produced the same full first-logit SHA-256 as the pinned rocBLAS baseline and selected token 17317. The first 24 greedy IDs also matched across all four runs. The native CLI reproduced those 24 IDs with the hint enabled and recorded 253 graph replays. The locked suite passed 225 tests with three overlay-dependent skips. The Qwen4 suite passed all 48 tests with the overlay, including FP32 and BF16 projection parity on the two tested shapes.

Run the same workload with separate uninstrumented and profiled requests.

```bash
native_flags=(
  --model "$QWEN4_GGUF_FIRST_SHARD" --config "$QWEN4_CONFIG" --vram-file "$VRAM_FILE"
  --expert-cache-mib 4096 --packed-expert-prefill --q8-projections all
  --fused-gdn-decode --fused-gdn-prefill --gdn-prefill-scan paired-updates-graph
  --qsa-decode indexed-q8 --resident-expert-routing gpu --q8-shared-experts
  --decode-segments graph --expert-activation all --fused-hyper-connection
  --integer-q8-projections --fused-gdn-conv --direct-qsa-index
  --joined-quantized-projections --host-ple --bf16-hyper-gemv
  --prefill-chunk-tokens 2048 --output-tokens 512 --warmup-rounds 1
)
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${native_flags[@]}" --context-tokens 4096 --prompt-tokens 3584 --rounds 1 \
  --profile-qsa-steps 32 --profile-eager-gdn-steps 8 --output /tmp/qwen4-gdn-profile-4096.json
```

For the 32K profile use `--context-tokens 32768 --prompt-tokens 32256 --indexed-qsa-prefill`. The saved measurements retain prompt and output IDs, individual token timestamps and stream event totals. Memory traces are summarized by sample count and extrema.

For the weight-cache A/B, use the same workload with `--compare-gdn-q8-cache` in place of the profiling flags. Use `--rounds 3` at 4K and `--rounds 2` at 32K. Each mode has its own recurrent graph captures and warmup. To repeat the 16-buffer projection probe with the production kernel, run `uv run --locked --offline python benchmarks/run_qwen4_gdn_q8_cache.py --output /tmp/qwen4-gdn-cache-probe.json`.

[Profiles and projection measurements](../benchmarks/results/2026-12-12/qwen4-gdn-decode-q8/)

### Qwen4 32K QSA index Decode

The opt-in `--optimize-qsa-index` option keeps a request-local FP32 copy of completed QSA index groups. The first scored token seeds the copy from the existing BF16 index cache. Later steps copy only new completed groups. The matrix keeps the original score input's visible shape and inner strides. The score matmul, normalization, Top-k and incomplete-group sentinel use the existing Torch operations. One Triton kernel expands the ranked groups into KV rows and writes the padded tail, preserving their order. The FP32 buffers total approximately 40 MiB across ten QSA layers at 32K. The request releases them when generation returns.

The Radeon 8060S used the native rocBLAS workload above with 32,256 prompt tokens, 512 output tokens and one warmup per arm. Each experiment ran two timed pairs in alternating order. The laptop was on battery during the monitored runs. The two experiments use their own controls.

| Experiment | Median Decode throughput | Paired throughput change | Median P95 Decode interval |
|---|---:|---:|---:|
| FP32 index reuse and fused KV row expansion | 15.07 → 15.19 tok/s | +0.76% (+0.72% to +0.81%) | 69.23 → 68.45 ms |
| Shared Q8 input projections | 14.75 → 15.02 tok/s | +1.81% (+1.01% to +2.61%) | 71.13 → 70.52 ms |

Separate profiling requests measured the last 32 Decode steps with graph replay. The entries are mean stream intervals per token across ten QSA layers. The index total also includes query/key projection and query normalization and rotation. The rank interval includes Top-k.

| Index stage | Reference | Optimized |
|---|---:|---:|
| BF16 history update | 0.812 ms | 0.810 ms |
| FP32 history conversion or reuse | 0.369 ms | 0.091 ms |
| Score matmul | 0.434 ms | 0.630 ms |
| Rank including Top-k | 1.229 ms | 1.226 ms |
| KV row expansion | 0.900 ms | 0.146 ms |
| Complete index selection | 7.148 ms | 6.267 ms |
| Complete QSA | 22.795 ms | 21.802 ms |

Both index profiles recorded 5,110 ordered selections with the same SHA-256. Every timed and profiled request, including the separate shared Q8 comparison, matched the archived rocBLAS 32K run at all 512 output positions. The GPU regression test verified bitwise-equal FP32 score matrices on production dimensions, all four tail lengths, and ordered KV rows with tied scores. The native CLI also matched the first eight IDs of the archived 4K request with the optimization enabled. The locked suite passed 227 tests with three overlay-dependent skips. All 63 Qwen4 and QSA tests passed with the overlay.

To reproduce the index A/B, reuse `native_flags` above.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${native_flags[@]}" --context-tokens 32768 --prompt-tokens 32256 --indexed-qsa-prefill --rounds 2 \
  --compare-qsa-index --profile-qsa-steps 32 --profile-qsa-index-details --output /tmp/qwen4-qsa-index-32768.json
```

For the shared Q8 experiment, replace the comparison and profiling flags with `--compare-qsa-shared-q8`. The archived reports include the complete output IDs, token timestamps, ordered-selection hashes and sampled power state. Memory samples are summarized by count and extrema.

[32K index A/B and shared Q8 rerun](../benchmarks/results/2026-12-12/qwen4-qsa-index-decode/)

### Qwen4 MoE projections and GDN output normalization

The Radeon 8060S ran the pinned rocBLAS workload with 512 output tokens at 4K and 32K. One uninstrumented request followed each warmup. A separate profile request replayed recurrent graphs for 24 steps and executed the last eight steps eagerly to expose their internal operations. Both profile requests produced the same 512 IDs as their uninstrumented controls. The table gives aggregate stream intervals per token. Eager event intervals can include host dispatch gaps.

| Operation | 4K mean | 32K median |
|---|---:|---:|
| Recurrent spans with graph replay | 32.18 ms | 27.77 ms |
| GDN Q8 input projection | 5.00 ms | 5.22 ms |
| GDN gate projections | 0.40 ms | 0.34 ms |
| GDN convolution | 0.51 ms | 0.32 ms |
| GDN recurrence | 1.80 ms | 1.66 ms |
| GDN state copy | 0.56 ms | 0.51 ms |
| GDN gated output normalization | 5.56 ms | 3.89 ms |
| GDN Q8 output projection | 2.66 ms | 2.60 ms |
| MoE router | 2.27 ms | 1.57 ms |
| Resident expert slot mapping | 1.13 ms | 0.78 ms |
| Routed experts gate/up quantization | 1.16 ms | 0.59 ms |
| Routed experts gate/up matvec | 3.53 ms | 3.08 ms |
| Routed experts down SwiGLU and quantization | 0.75 ms | 0.43 ms |
| Routed experts down matvec | 2.73 ms | 2.40 ms |
| Routed expert output combine | 0.60 ms | 0.42 ms |

The tuned Q4_K projections use four rows per gate/up block and eight rows per down block for the Qwen4-35B integer shapes. The GPU grid covers whole output row blocks, allowing those loads and stores to omit a row mask. Activation quantization and FP32 accumulation keep their existing order. In the 16-bank probe, the gate/up matvec went from 52.87 to 49.21 µs and the down matvec from 45.02 to 34.71 µs. Both passed FP32 and BF16 bit comparisons. Several alternate tile shapes changed the FP32 results. The selected blocks used 55 and 37 VGPRs per thread.

The fused GDN output normalization performs the 128-channel RMS reduction, BF16 scale and weight roundings, FP32 gate activation, and final BF16 store in one kernel. The Qwen4-35B checkpoint uses a Sigmoid output gate. The OCML exponential and rounded division form matched all 262,144 sampled BF16 outputs for each of Sigmoid and SiLU. The production Sigmoid kernel used 38 VGPRs per thread and measured 57.17 → 3.30 µs in a 16-bank graph probe. The initial SiLU graph probe measured 84.83 → 5.15 µs in a separate run.

The initial 4K A/B exercised the tuned MoE projections and the reference Sigmoid norm. Its two 512-token pairs matched every control ID, with median throughput of 16.52 → 17.06 tok/s and median P95 of 64.34 → 61.28 ms. The paired median gain was 3.26%. This run caught the checkpoint's gate type before the fused Sigmoid integration was measured.

The combined 4K profile recorded the fused normalization on all 240 sampled GDN calls and full row tiles on all 320 sampled calls of each expert matvec. The median eager stream interval for gated normalization fell from 4.91 to 0.81 ms per token. The median recurrent graph span interval went from 33.63 to 28.88 ms per token in the preceding 24 graph steps.

The combined A/B used two alternating pairs at each length and produced the archived rocBLAS sequence at all 512 positions in every timed and profiled request. The 4K pairs ran on battery. The 32K system switched to AC during warmup and both measured pairs ran on AC. Each context uses its own same-session control.

| Context | Median Decode throughput | Paired throughput change | Median P95 Decode interval |
|---|---:|---:|---:|
| 4K | 16.72 → 17.76 tok/s | +6.22% (+6.14% to +6.30%) | 63.84 → 59.38 ms |
| 32K | 18.08 → 19.02 tok/s | +5.22% (+4.59% to +5.84%) | 57.30 → 54.46 ms |

The native CLI reproduced the archived first eight 4K IDs with both optimizations enabled. The locked suite passed 230 tests with three overlay-dependent skips. All 66 Qwen4 and QSA tests passed with the overlay.

Use `--profile-qsa-steps 32 --profile-eager-gdn-steps 8` with `native_flags` above for the standalone profile. To measure the two optimizations on the same loaded model, add `--compare-projection-kernels both --rounds 2`. Use `expert-rows` or `gdn-output-norm` for a single experiment. Each arm warms and replays its own recurrent graph captures.

[Profiles, projection probes and paired requests](../benchmarks/results/2026-12-12/qwen4-moe-gdn-decode/)

### Qwen4 sparse Decode graphs on gfx1151

The target is a 50% increase in batch-one Decode throughput at 32K with the previous expert row tiles and fused GDN output norm enabled. A 19.02 tok/s historical reference gives a target of 28.53 tok/s, or 35.05 ms per interval. Acceptance uses the median of **paired** throughput changes against a freshly measured control, plus exact free-running output IDs, ordered QSA selections, and expert/cache counters. The benchmarks use Qwen4-35B-A3B Q4_K_M on a Radeon 8060S with rocBLAS.

1. Remove the growing K/V concatenation and capture fixed operations on either side of QSA ranking. Keep the FP32 score matrix at the original length, including the unfinished-group sentinel for Top-k. Seed K/V, the partial group and the completed FP32 groups once per request. The first Decode step must already use sparse attention.
2. Keep PLE table reads on the host and stage each embedding before replay. Include PLE convolutions in the captured recurrent spans, restore their states on capture and copy fresh state when binding the next request. Use in-place GDN updates on disjoint value columns and the grouped Q8 global cache hint.
3. Replace the 40 single-output shared expert GEMMs with an ordered FP32 dot product over BF16 weights and inputs packed four per word. Preserve the Torch RMS reduction and reciprocal square root when fusing QSA scaling and rotary operations. Retain BF16 roundings at the intermediate products.
4. Run alternating A/B trials, then separate instrumented requests to compare every ordered QSA index tensor. Check short, incomplete-tail and varied input cases. Keep the feature opt-in and preserve dynamic Decode outside the supported range.

| Workload | A/B pairs | Control | Sparse graphs | Median paired gain | Control / sparse P95 |
|---|---:|---:|---:|---:|---:|
| 32K, 32,256 prompt tokens, 512 output | 3 | 19.10 tok/s | 29.48 tok/s | **54.36%** | 54.28 / 35.25 ms |
| 4K, 3,583 varied prompt tokens, 512 output | 2 | 22.97 tok/s | 30.06 tok/s | 30.90% | 45.05 / 34.69 ms |
| 32K, 32,253 varied prompt tokens, 512 output | 1 | 19.40 tok/s | 29.68 tok/s | 52.99% | 53.49 / 35.12 ms |

The 32K paired gains were 53.05%, 54.36% and 55.16% on AC power. Every timed trial and separate profiling request reproduced its workload's 512 greedy output IDs. Each workload compared 5,110 ordered QSA selections per arm. The varied 32K run generated 220 distinct token IDs. Packed weight bytes read and expert cache hit and miss counters also agreed.

In the separate 24-step profile, the baseline spent a median 6.87 ms per step concatenating K/V. The sparse path used fixed buffers and performed zero growing K/V concatenations during Decode. Its variable-length ranking and index history update took 1.52 ms per step. The complete profiled Decode step fell from 52.88 to 34.43 ms. Before fusing the shared-expert Sigmoid, multiply and add, the earlier 32K candidate gave a 49.71% median paired gain.

In the fresh-Prefill boundary check, a 4,097-token varied prompt left one token in the final 2,048-token Prefill chunk. Both arms matched 64 greedy outputs and all 630 Decode selections. The native CLI also matched all eight outputs and phase counters at the 2,051-token pruning boundary, with 70 sparse layer replays. The locked test suite passed 236 tests with four overlay-dependent skips. With the Transformers 5.27.0 overlay, all 73 Qwen4 and QSA tests passed.

A separate 40-layer projection probe reduced shared gate time from 4.61 to 0.54–0.56 ms. The ordered gate matched 8,192 BF16 outputs from rocBLAS. Fusing the activation and add matched 16,777,216 BF16 outputs from Torch. The compiled gate, add, and rotary kernels used 2, 10, and 23–43 vector registers per thread, respectively, with zero spills.

Each benchmark arm warms its own Decode graphs. Timed trials alternate the starting arm. From the 512 generated tokens, the 511 intervals after the first token contribute to throughput and P95 latency. With `--reuse-prefill`, both arms clone the same already computed Prefill cache before each Decode trial. The clone finishes before the measured intervals. Use a run with fresh Prefill to measure time to first token.

The 32K sparse graphs retain 640 MiB of BF16 K/V and 40 MiB of FP32 completed groups before accounting for graph scratch and allocator overhead. Buffers are reseeded from Prefill at the start of each request. The runner uses one stream and handles one request at a time. Shared-process memory samples include both arms and, with Prefill reuse, the seed cache.

To reproduce the main benchmark, start with `native_flags` from the [GDN profiling command](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and keep the overlay in `PYTHONPATH`.

```bash
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --indexed-qsa-prefill \
  --prompt-tokens 32256 --context-tokens 32768 --rounds 3 \
  --compare-sparse-qsa-graph --reuse-prefill --profile-qsa-steps 24 \
  --output /tmp/qwen4-sparse-32768.json
```

For the 4K varied prompt, use `--prompt-tokens 3583 --context-tokens 4096 --prompt-seed 113 --rounds 2` and omit `--indexed-qsa-prefill`. For the varied 32K check, use `--prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 1`. The comparison exits with an error on any output ID, ordered index, or phase-counter disagreement.

[Raw Decode trials and checks](../benchmarks/results/2026-12-13/qwen4-sparse-graph/)

### Qwen4 single-token Decode on varied output

The main workload uses seed 113, a 32,253-token prompt and 512 greedy output tokens on a single Radeon 8060S. The 512 outputs contain 220 distinct IDs. Both arms process exactly one pending token per step. Suffix proposals, MTP, replay IDs and EOS stopping are disabled. All 511 intervals after the first token count toward throughput. This measures warmed Decode and excludes Prefill and graph capture.

| Prompt / output | Pairs | Scalar control | New kernels | Median paired gain | P95 interval, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 30.07 tok/s | 31.75 tok/s | +5.46% | 34.79 / 32.71 ms |
| 3,583 / 512 | 1 | 30.78 tok/s | 32.60 tok/s | +5.91% | 33.86 / 31.96 ms |

**What changed.** In the small Q8 projections the old four-row kernel converted between weight and scale layouts inside the accumulation loop. The new gfx1151 path assigns a 32-lane wave to each output row. It keeps the original FP32 multiply and fused multiply-add order. A final lane permutation reproduces the old reduction tree. The grouped projections for GDN and the language model head retain their existing kernels.

For the resident MoE path, the Q4_K gate/up projection returns its activation codes and scales for the Q8 shared expert. The ordered scalar gate runs alongside the shared projection. The shared expert reuses the input buffers for its 512-channel SwiGLU quantization. The final routed sum includes the shared contribution with its original BF16 roundings. The fused gate used 49 vector registers per thread with eight-way loop unrolling. A trial with sixteen-way unrolling used 66 and was dropped.

**Accuracy and remaining cost.** The three paired 32K gains were 5.26%, 6.27% and 5.46%. Each timed sequence matched the 512 archived IDs from commit `3f47fb3`. The separate checks matched both the control and the archived SHA-256 digests of 511 full-vocabulary logit rows and 5,110 ordered QSA selections. Packed bytes read and expert cache hits and misses matched in both arms. The locked suite passed 257 tests with four overlay-dependent skips. All 94 Qwen4 tests passed with the Transformers overlay.

The 32K result still needs a reduction from 31.49 to 25.00 ms per token to reach 40 tok/s. The median of the last 24 profiled steps fell from 33.04 to 31.12 ms. Recurrent graph segments fell from 18.92 to 17.70 ms and sparse layers from 10.32 to 9.73 ms. These segments include hyper-connections and MoE. Ranking and history updates accounted for 1.40 ms within the sparse layers. Individual stage medians need not sum to the median step time. These diagnostic HIP events are separate from the throughput trials.

**Reproduction.** Start with the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads). Use the same model and all three GGUF shards.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --indexed-qsa-prefill \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3 \
  --sparse-qsa-graph --compare-scalar-kernels wave --reuse-prefill --profile-qsa-steps 24 \
  --output /tmp/qwen4-scalar-32768.json
```

Both arms clone the same Prefill state and capture independent graphs. After one warmup per arm, the starting arm alternates. The profiling requests run separately after all timed trials. The 4K check uses 3,583 input tokens, a 4,096-token capacity and one pair, omitting `--indexed-qsa-prefill` and `--profile-qsa-steps`. The archived reports store one prompt hash in place of the repeated input arrays.

[Raw single-token measurements](../benchmarks/results/2026-12-13/qwen4-scalar-kernels/)

### Single-token GDN traversal and QSA normalization

The second round uses the same model and seed as the [single-token tests](#qwen4-single-token-decode-on-varied-output). The main 32K case contains 220 distinct IDs among 512 generated tokens. The 4K case contains 14 and checks a different cache length. Every trial uses batch one, a single pending token, a cloned Prefill state and 511 timed Decode intervals.

| Changes under test | Prompt length | Pairs | Control tok/s | Candidate tok/s | Median paired gain | P95 interval in ms, control / new |
|---|---:|---:|---:|---:|---:|---:|
| GDN and QSA | 32,253 | 3 | 31.71 | 32.52 | +2.63% | 33.03 / 32.24 |
| GDN and QSA | 3,583 | 1 | 32.77 | 33.12 | +1.06% | 32.10 / 31.67 |
| Both rounds | 32,253 | 2 | 30.43 | 32.53 | +6.93% | 34.75 / 32.10 |

The GDN and QSA comparison uses commit `2b78157` as the control. The combined comparison also disables the Q8 and MoE optimizations in its control, reproducing the scalar path of `3f47fb3`. Both comparisons alternate arm order. The combined result is measured directly without adding the percentages from separate runs.

At 32.53 tok/s, the combined version took 30.74 ms per token. Reaching 40 tok/s requires saving another 5.74 ms per token. In the separate 24-step profile the recurrent segments, including MoE and hyper-connections, took a median 17.81 ms. Sparse layers took 9.61 ms, including 1.48 ms for ranking and history maintenance. These stage medians come from the state comparison only.

**GDN.** The state uses contiguous value columns. Assigning adjacent workgroups to consecutive columns in the same head improved locality without changing the 128 by 8 reduction tile. In an isolated probe across 30 layers, the recurrent step took 0.90 ms versus 1.42 ms. Larger tiles changed FP32 state values and were discarded.

**QSA.** For the three gfx1151 Decode layouts, each wave computes a head's mean square and adds epsilon. The kernel matches the HIP Torch accumulation order for 16 query heads of width 256, two key heads of width 256 and four index heads of width 128. The query projection includes a gate in its row stride. Keep Torch's reciprocal square root, since substituting Triton's intrinsic changed FP32 results in the isolated comparison. The generic reduction remains available for other shapes.

**Checks.** All timed outputs matched the 512 original archived IDs. Each separate check matched the archived digests of 511 full logit rows and 5,110 ordered QSA selections. Packed read and expert hit/miss counters matched. The locked suite passed 260 tests with four skips. All 97 Qwen4 tests passed with the Transformers overlay.

Reproduce with the [single-token benchmark command](#qwen4-single-token-decode-on-varied-output). Change `--compare-scalar-kernels wave` to `--compare-scalar-kernels state` for the GDN and QSA pair. The historical combined test used `--compare-scalar-kernels all --rounds 2` at commit `faf66bc` without `--profile-qsa-steps`. The current `all` mode also includes the attention output and residual changes below. The state comparison retains three pairs at 32K and one pair at 4K. The 4K command uses 3,583 input tokens and omits indexed Prefill and the stage profiler.

[Raw state and combined measurements](../benchmarks/results/2026-12-13/qwen4-state-kernels/)

### Single-token attention output and MoE residual fusion

On the Radeon 8060S, the sparse graph processes one pending token per step. The control uses the wave and state improvements through `faf66bc`. The candidate adds a Q8 output kernel for GDN and QSA, and fuses both residual updates around the MoE block. Both arms use the same cloned Prefill state, a separate graph per arm and 512 greedy outputs with no suffix proposals or MTP.

| Prompt / output | Pairs | Control tok/s | Candidate tok/s | Median paired gain | P95 interval in ms, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 32.50 | 33.46 | +2.94% | 32.29 / 31.26 |
| 3,583 / 512 | 1 | 34.28 | 34.60 | +0.96% | 31.26 / 30.61 |

The 32K gains were 2.94%, 3.06% and 2.85%. Each timed output matched the corresponding archived 512 IDs. The separate checks matched the digests of all 511 full-vocabulary logit rows and 5,110 ordered QSA selections per request, along with the timed phase counters. The 32K output contained 220 distinct IDs. The 4K check covered a different cache length with 14 distinct IDs.

The 32K candidate needed 29.89 ms per token on average, leaving 4.89 ms to save for 40 tok/s. In the separate 24-step profile, the median recurrent graph segment total fell from 18.05 to 17.24 ms and sparse layers from 9.69 to 9.43 ms. These totals include MoE and hyper-connections. QSA ranking and history maintenance within the sparse layers stayed near 1.48 ms.

**Weights and activation traffic.** One 32-lane wave now computes a 4,096-input Q8 output row. Each lane accumulates groups 64 positions apart. Two independent 32-group reductions preserve the previous last FP32 addition. In the generated gfx1151 code this removes cross-wave barriers. The kernel uses 77 VGPRs per thread and no scratch. For lower register pressure, `wave=False` selects the four-wave grouped kernel, previously [measured at 34 VGPRs](../benchmarks/results/2026-12-12/qwen4-gdn-decode-q8/production-kernel-micro.json). Multi-row calls still use that path.

The fused normalization kernel writes the updated attention residual and reuses its rounded value for RMS normalization. The MoE kernel combines the routed and shared expert contributions, rounds to BF16 and applies the four residual weights before storing the branches. These changes remove two separate residual kernels per layer, or 80 per token. The Q4_K storage order, expert choice and accumulation order are unchanged. Alternate Q4_K row tiles, a global weight cache hint and broadcasting the activation loads across rows gave no consistent gain.

The following times are medians of five sweeps of 17 warmed HIP graph replays each. Paired sweeps alternate order.

| Sweep per token | Packed MB | Control ms | Candidate ms | Effective GB/s, control / new |
|---|---:|---:|---:|---:|
| GDN input | 802.2 | 3.643 | unchanged | 220.2 |
| GDN output | 267.4 | 1.863 | 1.350 | 143.6 / 198.1 |
| QSA output | 89.1 | 0.662 | 0.459 | 134.6 / 194.0 |
| Routed MoE gate/up | 377.5 | 2.131 | unchanged | 177.2 |
| Routed MoE down | 188.7 | 1.339 | unchanged | 140.9 |
| MLP with both residuals | — | 10.463 | 9.956 | — |

Each sweep uses actual weights from all layers with fixed synthetic BF16 inputs and eight routes selected by each layer's router. Projection times include activation quantization. The effective rates divide the packed weight payload including scales and metadata by elapsed time. They do not measure physical DRAM traffic. The MLP sweep includes its hyper-connection and both residual updates, so its time overlaps the expert rows in the table. The isolated runs check raw FP32 output bits for both attention projections and BF16 bits for the complete MLP sweep.

**Reproduction.** Set the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and use the same three GGUF shards.

```bash
export PYTHONPATH="$QWEN4_OVERLAY"
flags=("${native_flags[@]}" --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph)
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${flags[@]}" \
  --profile-projection-traffic --rounds 5 --output /tmp/qwen4-sweep.json
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${flags[@]}" \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --indexed-qsa-prefill \
  --compare-scalar-kernels traffic --reuse-prefill --rounds 3 --profile-qsa-steps 24 \
  --output /tmp/qwen4-traffic-32768.json
```

The 4K check uses 3,583 prompt tokens, a 4,096-token context and one pair. Omit indexed Prefill and the 24-step profile. The benchmark still checks every Decode logit row and ordered QSA selection in separate requests. The reports replace repeated input arrays with their shared SHA-256 digest.

[Raw traffic measurements and Decode checks](../benchmarks/results/2026-12-13/qwen4-traffic/)

### Matched 32K llama.cpp and native Decode

On a single Radeon 8060S, llama.cpp b12973 (Vulkan) and the native engine at `a2a3e61` (ROCm) used the same three Qwen4-35B-A3B Q4_K_M shards. Each runner processed the same 32,253 input IDs from seed 113 and generated 512 greedy tokens, ignoring EOS. The context capacity was 32,768. Both ran batch one without speculative decoding, MTP or cross-request prompt reuse. They ran sequentially, llama.cpp first. Each had one full warmup followed by three measured requests with fresh Prefill. The numbers below are medians, excluding model load.

| Metric | llama.cpp | Native |
|---|---:|---:|
| Decode throughput | 39.00 tok/s | 33.03 tok/s |
| Decode rate range | 38.91–39.25 tok/s | 32.96–33.64 tok/s |
| Mean time per Decode interval | 25.64 ms | 30.28 ms |
| Prompt evaluation / native first token | 43.98 s | 78.45 s |
| Remaining 511 outputs | 13.10 s | 15.47 s |
| Complete request | 57.10 s | 93.93 s |
| Peak device memory | 22.96 GiB | 27.53 GiB |

Native reached 84.7% of llama.cpp Decode throughput. Of the 36.84 s difference in median request times, approximately 34.48 s occurred before Decode. With a prompt this long, reducing Prefill time has a larger effect on total latency than closing the 2.37 s Decode gap.

Decode uses the 511 intervals after the first output. For llama.cpp we verified `511000 / predicted_ms` against the server's reported rate. The server's prompt evaluation time approximates time to first token. The non-streaming client cannot report time of first arrival or per-token P95. Native time starts after preparing input IDs and includes the first GPU argmax and token transfer. The request totals use local HTTP wall time for llama.cpp and elapsed time through the last host-visible token for native. The peak device memory samples cover the whole device during model load, warmup and timed trials, sampled every 50 ms.

**Generated histories.** The input was a synthetic sequence of vocabulary IDs. Both engines reproduced their own sequence in all three requests. Both selected ID 13 first. At position two llama.cpp selected 197 while native selected 987. llama.cpp repeated the four-token pattern `13 197 197 320` throughout. Native emitted 220 distinct IDs and matched the [previous native run](#single-token-attention-output-and-moe-residual-fusion) at all 512 positions. Different generated histories can change expert routing and attention. This experiment cannot establish which predictions are more accurate or how the gap transfers to natural text.

**History control.** A separate native comparison alternated greedy generation and replay of the first 511 llama.cpp outputs as the next input at each step. Both arms still computed every layer, the full vocabulary, argmax and the host token copy. The replay arm supplied the corresponding history to PLE. The two arms cloned one common Prefill state for each request, so only Decode is meaningful. This controls the input history but does not force matching hidden states, selected experts or kernel implementations.

Across three pairs, native greedy Decode reached 33.01 tok/s and native replay reached 33.31 tok/s. The paired changes were -0.05%, +0.94% and +2.31%. The replay rate was 85.4% of llama.cpp's free-running rate. These paired measurements exclude Prefill and cannot be used for end-to-end latency.

With the llama.cpp history, native agreed with 510 of 512 predictions in every trial. The two exceptions were position 2 (llama.cpp ID 197, native 987) and position 4 (320, 510). This agreement reflects a highly repetitive sequence and should not be interpreted as task accuracy.

**Reproduction.** Set the [native flags and overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and point `LLAMA_SERVER` to the Vulkan b12973 executable with its shared libraries on the loader path.

```bash
export PYTHONPATH="$QWEN4_OVERLAY"
workload=(--prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3)
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${workload[@]}" \
  --model "$QWEN4_GGUF_FIRST_SHARD" --vram-file "$VRAM_FILE" --llama-server "$LLAMA_SERVER" \
  --port 18796 --output-tokens 512 --warmup-rounds 1 --output /tmp/qwen4-llama.json
native=("${native_flags[@]}" "${workload[@]}" --indexed-qsa-prefill --sparse-qsa-graph \
  --tune-expert-rows --fuse-gdn-output-norm)
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native[@]}" \
  --output /tmp/qwen4-native.json
uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native[@]}" \
  --compare-llama-history /tmp/qwen4-llama.json --reuse-prefill --output /tmp/qwen4-replay.json
```

The archived [llama.cpp](../benchmarks/results/2026-12-13/qwen4-matched-32768/llama.json), [native](../benchmarks/results/2026-12-13/qwen4-matched-32768/native.json) and [history comparison](../benchmarks/results/2026-12-13/qwen4-matched-32768/replay.json) reports keep memory extrema and sample counts. The native reports replace repeated input arrays with a shared SHA-256 digest. The llama.cpp report retains the input IDs for replay.

### Paired resident expert Prefill

The native engine loads the same Q4_K_M shards on one Radeon 8060S. The control uses the [matched 32K configuration](#matched-32k-llamacpp-and-native-decode) at `6cc619e`. The candidate unpacks two routed experts together and uses the existing fused Q8 dequantization option for Prefill. Both arms use the pinned rocBLAS policy, batch one, greedy generation, seed 113, 2,048-token chunks and 512 outputs. All timed requests start with empty sequence caches. One instrumented warmup per arm precedes alternating timed pairs. Speculation and forced histories are disabled.

| Prompt / output | Pairs | First token, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 78.03 / 62.26 s | 20.35% | 92.86 / 77.72 s | 34.06 / 33.13 |
| 3,583 / 512 | 1 | 8.49 / 6.43 s | 24.27% | 23.21 / 21.02 s | 34.70 / 35.03 |

With AC power throughout the formal comparison, the three 32K time-to-first-token reductions were 20.35%, 19.85% and 20.42%. The median first token arrived 15.77 s earlier. Another 12.26 s would be needed to reach 50 s. This A/B measures both changes together. The 4K pair is a regression check. At 32K, Decode throughput was lower in all three candidate requests, with a 2.72% drop in the median despite the unchanged Decode implementation. The median total request time still fell by 15.14 s.

**Expert order and memory.** One expert has 3,145,728 weights. Its expanded BF16 matrix occupies 6 MiB. The new path expands at most 12 MiB in each batch, down from 48 MiB. Both versions use the same resident packed slab. Those sizes describe only the dense weights in one batch.

The paired path leaves the number of input rows for each matrix product unchanged. It concatenates the two projected row ranges for one SwiGLU activation. Once the projections have consumed their inputs, each down projection can overwrite those private rows. Inverting the stable router sort gives the rows for each token in expert ID order. A Triton kernel reads the eight contributions and explicitly rounds both the weighted value and every running sum to BF16. The kernel used 23 VGPRs per thread and no scratch space. The reference implementation handles other route counts, incompatible layouts and chunks over 2,048 tokens.

**Correctness gate.** The warmups hash the complete first-token logits and the Prefill cache before Decode can modify it. They also hash physical QSA indices used by indexed Prefill, all 511 subsequent full-vocabulary logit rows and 5,110 ordered Decode QSA selections. Each timed request must reproduce all 512 greedy output IDs and phase counters from the audit. The checks run before interpreting timing results. These are regression checks against the native engine. They do not establish answer quality on natural-language prompts.

Both 32K warmups matched on all 132 cached tensors, 160 indexed Prefill calls, the first-token logits and the full Decode checks. The output IDs and Decode logit and selection hashes in each context also matched the corresponding [previous measurements](../benchmarks/results/2026-12-13/qwen4-traffic/).

**Isolated checks.** Nine layers used their actual routed inputs from the first 2,048 tokens on AC power. The median of the per-layer time reductions was 51.56% for the paired path compared with the eight-expert reference. All four alternatives in the sweep produced identical BF16 outputs. The locked suite passed 281 tests with four skips. All 118 Qwen4 tests passed with the Transformers overlay. The layer timings cover only routed experts.

In the instrumented candidate, cumulative stream intervals were 18.69 s in QSA, 16.78 s in MoE, 16.57 s in GDN and 7.55 s in hyper-connections. Inside QSA, indexed attention took 10.59 s and the indexer 6.60 s. The initial control profile ran on battery and is retained only for diagnosis. Use the uninstrumented AC pairs above for speed comparisons.

**Reproduction.** Set the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads). The `--compare-prefill` option keeps all Decode paths fixed. Including `--fused-q8-prefill-dequant` enables the Q8 change in the candidate only. Omit it to isolate expert scheduling.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph --indexed-qsa-prefill \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3 \
  --compare-prefill --fused-q8-prefill-dequant --output /tmp/qwen4-paired-32768.json
```

For the shorter regression, set `--prompt-tokens 3583 --context-tokens 4096 --rounds 1` and omit `--indexed-qsa-prefill`. The archived trials retain token timestamps, IDs, phase counts, audit results and memory extrema. They replace repeated prompt IDs with the SHA-256 of the compact JSON array.

[Paired Prefill measurements and audit hashes](../benchmarks/results/2026-12-13/qwen4-paired-prefill/)

### QSA Prefill with shared index keys and channel-first merging

On gfx1151 the indexed Prefill path now scores a chunk with one FP32 matrix product. Each query head uses the same compressed keys. Flattening the token and head dimensions gives a `[tokens × 4, 128]` matrix. The product is reshaped before the original ReLU, head sum and scaling. The reference code still prepares compression groups, updates the cache and selects physical indices. The unfinished group remains in the candidate tensor so that tied scores retain their Top-k ordering.

The native CLI selects this indexer for unpadded batch-one BF16 requests with `--indexed-qsa-prefill`, pinned rocBLAS, four 128-channel index heads, one index KV head, 2–2,048 queries and up to 32,768 cached tokens including the current chunk. In a fresh process with inherited BLAS, flattening changed FP32 scores and some selected positions. The inherited policy therefore keeps the reference indexer. Applications calling `load_reference` directly should pass the result of `configure_qwen4_blas` called at process startup. The loader defaults to the inherited policy.

For the merge, adjacent workgroups now read neighboring 16-channel slices from the same query head. The split width, scratch layout, reduction tree and high and low BF16 probability products are unchanged. Decode retains its original grid. In isolated tests, changing warp count or padding the partial rows changed some BF16 outputs, so both changes were excluded.

**Measured on one Radeon 8060S.** The native Qwen4-35B-A3B Q4_K_M workload uses seed 113, fresh sequence caches, 2,048-token chunks, batch one and greedy decoding without speculation. The 32K order was control/candidate, candidate/control, control/candidate.

| Prompt / output | Pairs | First token, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 62.25 / 54.88 s | 11.41% | 77.68 / 70.21 s | 33.10 / 33.33 |
| 3,583 / 512 | 1 | 6.45 / 6.15 s | 4.61% | 21.54 / 21.30 s | 33.87 / 33.73 |

The three paired reductions at 32K were 11.41%, 11.84% and 9.83%. The difference between the two median first-token times was 7.37 s (11.84%). The optimized median is still 4.88 s above 50 s. Median Decode P95 per token was 31.36 ms before and 31.28 ms after. The 4K pair is a shorter regression check.

**Correctness.** Each arm starts with one audited request. The audits compare all first-token logits, all 132 Prefill cache tensors, the physical QSA indices in order, all 511 subsequent full-vocabulary logit rows, 5,110 ordered Decode selections, phase counters and all 512 greedy output IDs. The 32K run covers 160 indexed Prefill calls, the 4K run covers 20. Each timed request uses a fresh cache and must match the audited IDs and phase counts. The 32K audit also matched the archived paired-expert audit. The shorter run uses indexed Prefill on both sides, unlike the previous 4K expert comparison. These tests check reproducibility against native inference on synthetic inputs.

**Separate 32K profiles.** A 3,581-token warmup precedes each instrumented Prefill. GPU stream events include gaps while the host prepares work. The nested stage intervals below are diagnostic. The table above uses fresh requests without these events.

| Cumulative interval | Control | Optimized |
|---|---:|---:|
| QSA overall | 18.71 s | 11.57 s |
| Indexer | 6.49 s | 1.91 s |
| Indexed KV reads and split attention | 7.01 s | 7.12 s |
| Split merge | 3.65 s | 0.96 s |

The QSA interval decreased by 38.2%. In the optimized path, scoring took 1.03 s and selection took 0.66 s within the indexer. Split attention remains the largest QSA cost. The merge used 36 VGPRs per thread with zero spills. The existing 64-row split kernel used 216 VGPRs with zero spills, above the 64-register target. Its 16-row alternative changes the reduction order and requires its own accuracy check before use.

The stage profiler in `benchmarks/profile_qwen4_prefill.py` exposes the same QSA stage boundaries on its own repeated prompt. Use `--qsa-control` to profile the original grid and broadcast scoring.

**Regression tests.** The locked suite passed 284 tests with five skips. Under the Qwen4 Transformers overlay, all 122 Qwen4 tests passed. The tests run the FP32 score comparison in a fresh process with pinned rocBLAS and cover empty inputs, 8,192 groups, tied scores, partial groups across chunks, cache contents and both merge grids.

**Reproduction.** Use the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads). The `qsa` comparison keeps paired experts and Q8 Prefill dequantization fixed. Bare `--compare-prefill` still runs the previous expert comparison with both QSA changes disabled.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph --indexed-qsa-prefill \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3 \
  --compare-prefill qsa --fused-q8-prefill-dequant --output /tmp/qwen4-qsa-32768.json
```

For the shorter regression, set `--prompt-tokens 3583 --context-tokens 4096 --rounds 1`. Both runs use the same prompt hashing and memory sample compaction as the preceding expert comparison.

[QSA Prefill timings, stage profiles and audit hashes](../benchmarks/results/2026-12-13/qwen4-qsa-prefill/)

### QSA Prefill vectorized KV splits

The comparison uses the [previous optimized indexer and channel-first merge](#qsa-prefill-with-shared-index-keys-and-channel-first-merging) in both arms. The control uses 32-channel steps. The candidate changes the KV loads, split scheduling and temporary storage together. The same Qwen4-35B-A3B Q4_K_M model runs on a single Radeon 8060S with pinned rocBLAS, seed 113, batch one, fresh caches and 512 greedy outputs. Speculation is disabled.

| Prompt / output | Pairs | First token, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 54.86 / 50.04 s | 8.37% | 70.26 / 65.39 s | 33.17 / 33.29 |
| 3,583 / 512 | 1 | 6.04 / 5.70 s | 5.61% | 21.13 / 20.87 s | 33.85 / 33.69 |

The three 32K pairs ran in control/candidate, candidate/control and control/candidate order. First-token latency fell by 7.80%, 8.78% and 8.37%. The difference between the two medians was 4.82 s (8.78%). The three candidate times were 49.832, 50.042 and 50.383 s. One trial met the 50 s target. The median remained 42 ms above it. The 4K pair is a regression check.

Both audited warmups at each context reproduced the corresponding [previous native audit](../benchmarks/results/2026-12-13/qwen4-qsa-prefill/). This covers the full first-token logits, 132 cached tensors, 160 ordered Prefill selections at 32K or 20 at 4K, 511 full-vocabulary Decode logit rows, 5,110 ordered Decode selections, phase counters and 512 output IDs. All eight timed requests reproduced their audited tokens and counters. The checks establish regression parity on these synthetic prompts.

**Kernel layout.** For aligned BF16 inputs and 2,051 ordered int32 positions, the optimized kernel receives head strides in units of 16 elements. Triton can emit 128-bit vector loads without specializing on the increasing cache length. The three grid dimensions are query, split and KV head. Each workgroup still reads 64 selected token positions, bounds-checks every physical index and preserves the original FP32 softmax and high/low BF16 probability products. It processes 64 channels per iteration with one pipeline stage. The previous kernel handles incompatible strides, offsets, shapes and index types.

The temporary FP32 row holds 256 values, the log2 mass and three unused floats. The merge reads four floats per lane across 64 channels, keeping the original 16 lanes along the channel axis. Up to 512 queries reuse this buffer within each 2,048-token Prefill chunk. Peak split workspace for a full chunk fell from 1,060.125 MiB to 268.125 MiB. This is the size of the partials alone. Persistent KV capacity is unchanged.

**Isolated GPU checks.** The first QSA layer supplied six sets of actual queries, keys, values and ordered indices from the 32K input. Each duration below is the median of three five-sample GPU-event medians for split plus merge. All initialized FP32 partials, including log2 masses, and all final BF16 results matched the original kernel bit for bit at all six positions.

| Visible tokens | Queries | Original 32 channels | Optimized 64 channels | Lower register use, 16 channels |
|---:|---:|---:|---:|---:|
| 2,048 | 2,048 | 42.03 ms | 19.77 ms | 33.96 ms |
| 16,384 | 2,048 | 53.13 ms | 23.80 ms | 40.00 ms |
| 32,253 | 1,533 | 41.62 ms | 18.74 ms | 30.57 ms |

The original, optimized and lower-parallelism split kernels used 216, 158 and 124 VGPRs per thread, respectively, with zero spills. All three exceed the 64-register target. The optimized split's compiled assembly contained 24 vector `global_load_b128` instructions and no `global_load_u16` instructions. The original contained 100 `global_load_u16` instructions. Static instruction counts do not measure memory bandwidth.

**Separate 32K profiles.** After a 3,581-token warmup, GPU events measured the following cumulative stream intervals. They include possible host-side gaps. The end-to-end pairs above use uninstrumented requests.

| Stage | Control | Optimized |
|---|---:|---:|
| Indexed KV reads and split attention | 7.03 s | 2.35 s |
| Merge | 0.91 s | 0.87 s |
| Indexer | 1.93 s | 1.91 s |
| QSA overall | 11.43 s | 6.70 s |

Split attention took 66.5% less time and QSA overall took 41.4% less. The candidate used 620 launches with a `(512, 33, 2)` grid and ten with a `(509, 33, 2)` grid, covering all 32,253 queries at all ten QSA layers. Its MoE and GDN intervals were 16.89 and 16.73 s. The locked suite passed 287 tests with five skips. All 125 Qwen4 tests passed under the Transformers overlay. Tests include misalignment fallback, fully masked splits, out-of-bounds indices, workspace reuse, FP32 partials and comparison with PyTorch SDPA.

**Reproduction.** Use the [native flags](#qwen4-gdn-q8-decode-profiling-and-weight-reads) with the same Transformers overlay. The previous `--compare-prefill qsa` comparison retains the original 32-channel split in both arms.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph --indexed-qsa-prefill \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3 \
  --compare-prefill split --fused-q8-prefill-dequant --output /tmp/qwen4-kv-split-32768.json
```

For the shorter check, use `--prompt-tokens 3583 --context-tokens 4096 --rounds 1`. The standalone `benchmarks/profile_qwen4_prefill.py` profiler also accepts `--qsa-split-channels 16`, `32` or `64` for its repeated prompt.

[KV split timings, stage profiles, layer sweep and correctness hashes](../benchmarks/results/2026-12-13/qwen4-kv-split/)

### Grouped Q4_K expert projections during Prefill

The Radeon 8060S runner groups the two MoE projections for experts with up to 383 routes in a chunk. Each Triton workgroup reads Q4_K codes and scaling metadata directly from the resident slab, rounds each decoded weight to BF16 and accumulates its matrix product in FP32 in increasing K order. This avoids materializing a 6 MiB BF16 weight matrix for every small expert. The packed model and persistent KV layout are unchanged.

**Dispatch and arithmetic.** This path runs under `--packed-expert-prefill` with GPU-resident experts on gfx1151 and the pinned rocBLAS policy. It requires 2–2,048 BF16 tokens, eight routes per token, width 2,048 and intermediate size 512. The previous implementation handles other layouts. In an isolated projection test, gate/up first diverged from the pinned rocBLAS result at 384 rows. Experts with 384 or more rows keep their original paired materialization and individual unpadded rocBLAS matrix products.

Within a layer, stable sorting by expert ID determines each token's accumulation order. A second small permutation groups expert IDs by route count. Experts with 1–32 routes use 32-row tiles and those with 33–383 use 64-row tiles. Gate/up writes only the selected rows to a compact buffer. The existing BF16 SiLU and multiplication run before down writes back to the private, expert-ordered input rows. The merge retains the same BF16 roundings after every weighting and addition.

**Route distribution.** In the 32,253-token input, the first two groups covered 77,134 of 83,608 active expert instances across 40 layers and 16 chunks. They accounted for 92.26% of expert instances but only 31.09% of the 10,320,960 routed rows. An expert instance here means one expert receiving at least one row in one layer and chunk. These percentages depend on the input. The large experts still processed most of the rows.

**End-to-end timing.** The Qwen4-35B-A3B Q4_K_M runner used a single Radeon 8060S with seed 113, 2,048-token chunks, batch one and 512 greedy output tokens. Each arm completed one audited warmup, then alternating requests with fresh caches. No draft tokens or replayed histories were used.

| Prompt / output | Pairs | First token, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 50.07 / 42.43 s | 14.83% | 65.47 / 57.82 s | 33.19 / 33.19 |
| 3,583 / 512 | 1 | 5.61 / 4.61 s | 17.70% | 20.50 / 19.56 s | 34.32 / 34.18 |

At 32K, first-token latency fell by 14.73%, 15.44% and 14.83% in the three pairs. The difference between the two arm medians was 7.64 s (15.26%). The three candidate times were 42.425, 42.433 and 42.649 s. Median Decode P95 was 31.26 ms before and 31.28 ms after. The single 4K pair serves as a regression check.

**Stage measurements.** Separate 32K stream profiles used a 3,581-token warmup. The following intervals are nested and can include gaps while the host submits work. Use the uninstrumented pairs above for end-to-end latency.

| Stage | Paired control | Grouped |
|---|---:|---:|
| Entire MoE layer set | 17.21 s | 9.24 s |
| Routed expert computation | 16.16 s | 8.15 s |
| Separate BF16 weight materialization | 3.60 s | 1.01 s |
| Shared expert | 0.44 s | 0.44 s |

The MoE interval fell by 46.34%. Direct grouped projections, including in-kernel dequantization, took 2.44 s inside the 2.74 s small-expert interval. The 1.01 s materialization figure covers only experts left on the paired path. GDN accounted for 16.85 s in the candidate profile. In a separate sweep of nine layers from each of the first and last chunks, the median per-sample routed-expert reduction was 56.89%. Each arm used three five-sample GPU-event medians per layer and chunk.

The default grouped kernels used 145 and 171 VGPRs per thread with zero spills. Both exceed the 64-register target. The internal `_project_group(..., low_registers=True)` variant uses 32×32 tiles with 32-channel steps and measured 62 VGPRs with zero spills. Tests check both projections at the bucket boundaries for this alternative. The end-to-end results use the default kernels.

**Bitwise checks.** All 640 layer/chunk outputs matched the paired implementation on the same routed inputs. A separate test compares gate/up and down independently with PyTorch after GGUF decoding at every row count from 1 through 383. It also covers interleaved expert IDs, the 383/384 transition, empty inputs and 2,048-token chunks in a process configured before its first GPU BLAS call.

The two audited arms matched one another and the [previous native audits](../benchmarks/results/2026-12-13/qwen4-kv-split/) in both contexts. Each audit covers the first-token logits, 132 cache tensors, 160 ordered Prefill QSA selections at 32K or 20 at 4K, all 511 subsequent full-vocabulary logit rows, 5,110 ordered Decode QSA selections, phase counters and 512 token IDs. All eight timed requests matched the corresponding tokens and counters. This verifies parity on these synthetic inputs. Performance and routing distributions on natural-language workloads remain unmeasured here.

The locked suite passed 288 tests with five skips. All 126 Qwen4 tests passed with the Transformers overlay. Both suites reported the PyTorch warnings for experimental AMD attention backends.

**Reproduction.** Use the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads). Both arms keep the previous QSA indexer, 64-channel KV split, Q8 Prefill dequantization, GDN and Decode settings. The older Prefill comparisons disable grouped expert projections in both arms.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph --indexed-qsa-prefill \
  --prompt-tokens 32253 --context-tokens 32768 --prompt-seed 113 --rounds 3 \
  --compare-prefill grouped --fused-q8-prefill-dequant --output /tmp/qwen4-grouped-32768.json
```

For the shorter regression, set `--prompt-tokens 3583 --context-tokens 4096 --rounds 1`. The separate `benchmarks/profile_qwen4_prefill.py` profiler records grouped projection and unpacking intervals for its repeated prompt. Use `--paired-experts` there for the control.

[Grouped projection timings, route counts, profiles and audit hashes](../benchmarks/results/2026-12-14/qwen4-grouped-prefill/)

### GDN Prefill state traffic on gfx1151

The 32K benchmark reserves 32,768 positions, uses 32,253 seeded input IDs and generates 512 greedy tokens. Each trial starts with a fresh request cache on a warm Radeon 8060S. The model is Qwen4-35B-A3B Q4_K_M, batch one. Both arms use the same grouped Q4_K experts, Q8 Prefill dequantization, QSA indexing and 64-channel split. No speculative decoding, token replay or Prefill reuse was enabled.

**End-to-end measurements.** Each arm completed a separate audited warmup. The timed requests alternated in AB, BA, AB order at 32K.

| Prompt / output | Pairs | Median TTFT, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 42.577 / 38.300 s | 9.51% | 58.04 / 53.72 s | 33.09 / 33.13 |
| 3,583 / 512 | 1 | 4.579 / 4.156 s | 9.23% | 19.21 / 19.08 s | 34.93 / 34.24 |

The three 32K control TTFTs were 42.073 / 42.577 / 42.688 s. The candidate took 38.097 / 38.300 / 38.626 s in the corresponding pairs. The difference between arm medians was 4.277 s (10.05%). Median Decode P95 was 31.34 ms in the control and 31.27 ms in the candidate. The 4K run is a single regression pair.

The [first experiment](../benchmarks/results/2026-12-14/qwen4-gdn-flow/first/) kept the original scan arithmetic kernels while optimizing data movement and normalization. Its three TTFTs were 39.117, 39.181 and 40.004 s. The final experiment adds fused per-step stores. Each experiment compares against the original baseline. Differences between experiments are subject to run-to-run noise.

**What changed.** On gfx1151 with pinned rocBLAS and `paired-updates-graph`, chunks of 64–2,048 tokens with the 16/32-head GDN layout use the following operations.

- Transpose the BF16 projection into consecutive channel histories before appending the cache. The original PyTorch convolution, activation, history and counters stay in place. A four-tap Triton replacement produced three BF16 differences in a 2,048-token layer sample and was discarded.
- Use the same 32-lane FP32 reduction order as HIP Torch and keep `torch.rsqrt`. One pass writes scaled queries, normalized keys and both beta products. The sigmoid gate preserves the BF16 rounding after normalization and again after the weight multiply.
- For a warmed 2,048-token graph on its owning stream, write both triangular solutions, scaled queries and the update matrix straight into the captured buffers. Keep the GEMM shapes, solve layouts and 64-token update order. Convert the graph output directly to contiguous token-major BF16 and clone the FP32 state while holding the graph lock. Initial capture, shorter chunks and other streams retain the staged or eager scan as appropriate.
- Within each captured step, one kernel writes the local output and fresh FP32 state from the existing paired product. FP contraction stays disabled so the state multiply rounds before the correction is added. The new output buffer is fully overwritten in row-major order.

**HIP event profile.** A separate run measured 30 GDN layers over 15 full chunks and a 1,533-token tail. The last three rows are included in the core. These are nested stream intervals, so use the independent trials above for end-to-end latency.

| Stage | Control (s) | Candidate (s) |
|---|---:|---:|
| All GDN layers | 17.108 | 12.862 |
| Input projections | 2.464 | 2.456 |
| Layout, cache update, convolution and activation | 3.097 | 1.770 |
| Packed GDN core | 9.431 | 7.541 |
| Gated normalization | 1.192 | 0.126 |
| Output projection | 0.867 | 0.911 |
| Within core — triangular solves | 1.816 | 1.826 |
| Within core — graph replay | 2.929 | 2.470 |
| Within core — eager tail scan | 0.145 | 0.151 |

The GDN interval decreased by 24.82%. The candidate transpose consumed 0.391 s. Convolution and activation inside the cache wrapper took 1.295 s in the control and 1.149 s in the candidate.

The isolated 2,048-token control scan copied 146 MiB plus 4 KiB in and 34 MiB out per layer. Ten-sample medians were 1.465 ms for staging, 6.573 ms for replay and 0.341 ms for copying results. Candidate replay alone took 6.088 ms. Direct production of the two solve outputs, query and update matrix eliminates 144 MiB of staging per full layer call. Direct BF16 conversion removes the 32 MiB FP32 output copy. The state, decay and request-owned outputs still require writes. The candidate probe also times the old copies on candidate buffers for diagnostics, outside its active path.

The masked transpose initially used 83 VGPRs per thread with four waves per workgroup. The selected eight-wave tail uses 52, and the aligned four-wave tile uses 28. The ordered reduction, input scaling and gate used 10, 29 and 34 VGPRs respectively. The fused output and state update used 12 VGPRs per thread at 512 elements per tile in the standalone scan. These variants reported zero spills.

**Correctness.** At 32K and 4K, both audited arms in each experiment matched the [previous grouped expert audits](../benchmarks/results/2026-12-14/qwen4-grouped-prefill/). The comparisons included the complete first logit row, 132 cache tensors, 160 ordered Prefill QSA selections at 32K or 20 at 4K, all 511 subsequent logit rows, 5,110 ordered Decode QSA selections, all 512 output IDs and phase counters. Each timed request rechecked output IDs and counters. Unit tests compare the new operations byte for byte with PyTorch, including zero-length inputs, partial tiles, a padded replay, full 2,048-token chunks, cross-stream fallback and output ownership after later replays. These measurements cover synthetic token IDs on this software and GPU configuration. They do not bound latency for natural-language prompts, cold starts or concurrent requests.

The locked suite passed 299 tests with six skips. All 138 Qwen4 tests passed with the Transformers overlay. Both suites emitted PyTorch warnings about the experimental AMD attention backends. The profiling regression calls an additional convolution outside GDN and verifies that only the GDN calls are counted.

**Reproduction.** Use the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads). Earlier `--compare-prefill` modes disable the new GDN operations in both arms to preserve their baselines.

```bash
gdn_flags=("${native_flags[@]}" --tune-expert-rows --fuse-gdn-output-norm --sparse-qsa-graph
  --indexed-qsa-prefill --fused-q8-prefill-dequant --prompt-seed 113)
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 3 \
  --compare-prefill gdn --output /tmp/qwen4-gdn-32768.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 \
  --profile-gdn-prefill --output /tmp/qwen4-gdn-stages.json
```

For the short regression use `--prompt-tokens 3583 --context-tokens 4096 --rounds 1` in the comparison command.

[Raw token timestamps, audits and HIP stage measurements](../benchmarks/results/2026-12-14/qwen4-gdn-flow/)

### Full Prefill breakdown after the GDN changes

The largest 32K stage on the Radeon 8060S is still GDN. Between QSA and Hyper-Connection (HC), the strongest first experiment is grouped RMS normalization inside HC. It costs **4.206 s** per 32K profile, more than the entire selected-KV attention path (3.394 s). A separate long-context target is QSA index scoring. Its cost rises with history even though the number of selected tokens is bounded.

**Workload and measurement.** This profile uses the optimized path from `a910e9b`, Qwen4-35B-A3B Q4_K_M, batch one, AC power and synthetic prompt IDs with seed 113. The 32K budget has 32,253 input IDs and the 4K budget has 3,583. The 512-token output budget matches the previous comparison. Timing here stops after Prefill returns the last logit row and the GPU synchronizes. It excludes sampling, Decode, loading and the subsequent byte checks.

Each context ran one audited warmup and three pairs in clean/profiled, profiled/clean, clean/profiled order, with fresh caches. Median clean versus instrumented wall time was **38.784 versus 39.039 s** at 32K (+0.66%) and **4.133 versus 4.134 s** at 4K (+0.02%). These differences include normal run-to-run variation.

**Time distribution.** The tables use mean exclusive stream intervals from the three profiled passes. Each HIP event ends one interval and starts another. The share is the sum of the stage intervals divided by the sum of all recorded intervals for that context. Dispatch gaps and waits can appear in these intervals. They are not kernel-only device times. Rows are rounded independently.

| Stage | 32K (s) | 32K share | 4K (s) | 4K share |
|---|---:|---:|---:|---:|
| GDN | 12.915 | 33.07% | 1.482 | 35.48% |
| MoE | 9.086 | 23.26% | 0.983 | 23.53% |
| Hyper-Connection modules | 7.782 | 19.93% | 0.864 | 20.70% |
| QSA | 7.104 | 18.19% | 0.600 | 14.37% |
| Residual injection intervals | 1.076 | 2.75% | 0.118 | 2.83% |
| PLE | 1.028 | 2.63% | 0.121 | 2.89% |
| Embedding, LM head and other model work | 0.065 | 0.17% | 0.009 | 0.20% |
| All measured intervals | 39.055 | 100.00% | 4.176 | 100.00% |

**Hyper-Connection.** The multi-token path enters the reference module. Each of 16 chunks executes 80 layer mixers plus the final mixer. Only the 80 layer mixers project injection weights. The module total is 7.782 s. The 1.076 s residual row covers two external intervals per layer, from attention to the MLP mixer and from the MLP to layer return, including nearby dispatch. Together they account for **8.858 s (22.68%)**. The table below covers the module alone.

| Stage | 32K (s) | Within HC | 4K (s) |
|---|---:|---:|---:|
| FP32 grouped RMS calculation and normalization | 2.248 | 28.88% | 0.253 |
| Casts, learned scale and norm dispatch | 1.959 | 25.17% | 0.216 |
| Rank down and up projections | 1.487 | 19.11% | 0.159 |
| Rank scaling and SiLU | 0.030 | 0.39% | 0.004 |
| Mix sigmoid | 0.490 | 6.29% | 0.053 |
| Branch weighting and mean | 0.907 | 11.66% | 0.101 |
| Injection projection and gate | 0.646 | 8.30% | 0.076 |
| Other module work | 0.015 | 0.20% | 0.002 |

The normalization cost splits between FP32 work on four 2,048-channel branches and the surrounding type conversions and scaling. The next candidate should keep the HIP reduction order, epsilon, `rsqrt`, learned scale and BF16 conversion points. Test the intermediate normalized branches as well as the final logits and cache before evaluating speed. The measured 4.206 s covers the whole current operation. A replacement still needs to read, normalize and write the data.

**QSA.** The index path including scoring, masks, group selection and physical indices took 2.069 s (29.13%). Partial attention and merging including scheduling took 3.394 s (47.77%). The split kernel includes KV loads, score math and partial outputs. This timing cannot isolate memory reads alone. All 160 layer/chunk calls used the optimized index path and collectively issued 630 splits and 630 merges.

| Stage | 32K (s) | Within QSA | 4K (s) |
|---|---:|---:|---:|
| Selected KV tiles and partial attention | 2.514 | 35.38% | 0.236 |
| Merge partial outputs | 0.871 | 12.27% | 0.101 |
| KV scheduling and workspace | 0.009 | 0.12% | 0.001 |
| Index projection, compression and history | 0.234 | 3.29% | 0.025 |
| Index scores and head reduction | 1.100 | 15.48% | 0.018 |
| Causal group mask | 0.183 | 2.58% | 0.006 |
| Top-k and invalid entries | 0.314 | 4.42% | 0.017 |
| Expand groups, append tail and adjust offsets | 0.174 | 2.45% | 0.020 |
| Map token ranks to physical positions | 0.065 | 0.91% | 0.006 |
| QKV and output projections | 1.056 | 14.87% | 0.115 |
| Q/K normalization and RoPE | 0.405 | 5.70% | 0.044 |
| Append KV | 0.086 | 1.21% | 0.002 |
| Gate and remaining operations | 0.094 | 1.32% | 0.009 |

**Context growth.** Compare chunks 1–4 with chunks 12–15 to keep each chunk at 2,048 tokens. The final 1,533-token tail is excluded from this comparison. QSA grew from 372.7 to 514.8 ms per chunk. The index path grew from 65.0 to 184.4 ms and explains 84% of that increase. Scores alone rose from 21.3 to 112.0 ms, while selected KV attention rose from 208.2 to 220.9 ms. HC modules stayed near 494 ms in both windows. For longer histories, first investigate the materialized FP32 score tensor and its ReLU and head reduction. Any change must also preserve the order of tied indices.

<details>
<summary>32K mean intervals by chunk, in milliseconds</summary>

Index and KV attention are subsets of QSA. The total also includes PLE and model overhead.

| Chunk | End token | Total | QSA | Index | KV attention | HC | Residual | GDN | MoE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,048 | 2415.1 | 351.1 | 52.6 | 199.2 | 494.3 | 68.3 | 857.7 | 575.6 |
| 2 | 4,096 | 2367.2 | 366.3 | 59.9 | 208.3 | 493.6 | 67.6 | 811.7 | 558.4 |
| 3 | 6,144 | 2405.5 | 380.9 | 68.9 | 212.0 | 496.4 | 67.8 | 822.7 | 569.4 |
| 4 | 8,192 | 2609.0 | 392.5 | 78.8 | 213.3 | 492.2 | 67.9 | 807.7 | 778.8 |
| 5 | 10,240 | 2398.8 | 403.7 | 89.9 | 213.2 | 492.0 | 67.7 | 810.2 | 556.2 |
| 6 | 12,288 | 2419.9 | 417.9 | 101.4 | 214.5 | 491.3 | 67.7 | 811.8 | 562.3 |
| 7 | 14,336 | 2427.6 | 427.2 | 110.7 | 214.3 | 493.1 | 67.9 | 812.6 | 556.5 |
| 8 | 16,384 | 2440.2 | 441.6 | 123.9 | 215.0 | 492.9 | 67.8 | 815.3 | 554.3 |
| 9 | 18,432 | 2458.8 | 455.5 | 135.2 | 216.7 | 493.1 | 68.1 | 815.4 | 557.2 |
| 10 | 20,480 | 2541.5 | 522.3 | 197.2 | 219.6 | 493.9 | 69.0 | 820.6 | 566.0 |
| 11 | 22,528 | 2488.3 | 479.0 | 156.8 | 218.2 | 492.0 | 68.3 | 819.5 | 560.6 |
| 12 | 24,576 | 2500.5 | 493.4 | 169.3 | 219.2 | 493.3 | 68.0 | 813.9 | 562.8 |
| 13 | 26,624 | 2509.1 | 503.5 | 177.7 | 219.9 | 493.4 | 68.3 | 814.7 | 560.5 |
| 14 | 28,672 | 2524.5 | 517.3 | 189.8 | 220.4 | 493.1 | 68.4 | 814.3 | 562.2 |
| 15 | 30,720 | 2560.8 | 544.9 | 200.8 | 224.2 | 497.3 | 70.2 | 817.0 | 562.0 |
| 16 | 32,253 | 1988.5 | 406.9 | 156.6 | 165.9 | 380.2 | 52.7 | 650.0 | 443.0 |

</details>

**Variation.** All trials are retained. In chunk 4, the shared expert interval was 689.5, 29.6 and 30.0 ms. In chunk 10, the Top-k interval was 21.0, 166.7 and 20.4 ms. These isolated spikes have no established cause. The aggregate QSA range was 7.011–7.218 s and HC modules were 7.779–7.784 s.

**Correctness and reproduction.** The warmup checks the archived first logits, all 132 cache tensors and the ordered index digest for 160 QSA calls at 32K or 20 at 4K. Each timed pass checks its complete first logit row and all cache tensors outside the timer. The profile enforces coverage of the full model, mixers, indexer and attention tiles. This experiment leaves the model code and kernel dispatch unchanged.

Use the [native flags](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and the additional `gdn_flags` from the [GDN experiment](#gdn-prefill-state-traffic-on-gfx1151).

```bash
baseline=benchmarks/results/2026-12-14/qwen4-gdn-flow
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 3 \
  --profile-prefill "$baseline/varied-32768.json" --output /tmp/prefill-32768.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 3583 --context-tokens 4096 --rounds 3 \
  --profile-prefill "$baseline/ab-4096.json" --output /tmp/prefill-4096.json
```

[32K and 4K profiles with per-chunk intervals, call counts and hashes](../benchmarks/results/2026-12-14/qwen4-prefill-breakdown/)

### Hyper-Connection Prefill RMSNorm on gfx1151

The [full Prefill profile](#full-prefill-breakdown-after-the-gdn-changes) measured 4.206 s in HC normalization. This change fuses the work on either side of PyTorch's FP32 reciprocal square root. The rank, mixing and injection projections, activation functions, branch combination and residual updates keep their original code.

**Dispatch.** Loading with `--fused-hyper-connection` enables this optimization automatically on gfx1151 with pinned rocBLAS. It applies to contiguous batch-one BF16 inputs of 4–2,048 tokens and four 2,048-channel branches. Each decoder layer has two such mixers and there is one final mixer. Two- and three-token inputs use a different Torch reduction tree and retain the reference norm. Decode and verification retain their existing kernels.

**Numerics.** One wave per token and branch converts BF16 inputs to FP32, squares them and accumulates four independent sums per lane across sixteen tiles. The kernel preserves the HIP Torch folding and lane order, adds epsilon and writes a single FP32 scalar per branch. A direct Triton reciprocal square root changed 22 BF16 elements in a synthetic 2,048-token probe. Keeping Torch's `rsqrt` on the small scalar buffer eliminated the differences. A second kernel rereads BF16 input tiles and applies normalization and learned scaling with one final BF16 cast. This avoids full-width FP32 intermediates.

**End-to-end results.** The Radeon 8060S ran Qwen4-35B-A3B Q4_K_M on AC power with batch one, 2,048-token chunks and seeded synthetic prompt IDs. Each arm ran a full audited warmup. Every trial started with a fresh request cache and generated 512 tokens greedily without speculative decoding or history replay.

| Input / output | Pairs | Median TTFT, control / new | Median paired reduction | Whole request, control / new | Decode tok/s, control / new |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 39.126 / 35.877 s | 7.54% | 54.20 / 51.19 s | 33.89 / 33.37 |
| 3,583 / 512 | 1 | 4.142 / 3.893 s | 6.01% | 19.09 / 18.77 s | 34.19 / 34.34 |

At 32K, control TTFTs were 38.805, 39.126 and 39.148 s. The corresponding candidate times were 35.877, 35.827 and 36.228 s, with execution order AB, BA, AB. The difference between arm medians was **3.248 s (8.30%)**. All three trials were above the proposed 35 s target. Decode throughput was lower in all three pairs, down 1.53% between medians, while median Decode P95 rose from 31.37 to 31.45 ms. The implementation leaves single-token math unchanged. These measurements do not establish the cause of the Decode difference. The 4K run is a single regression pair.

**Stage measurements.** A separate profile and two repeats captured 1,296 fused calls each. The three normalization totals were 1.531, 0.679 and 0.678 s. The first pass included an 894.6 ms interval in chunk 2. In the repeats that chunk took 42.9 and 43.3 ms. All samples are retained. The cause of the spike is unknown. HIP event intervals can include scheduling gaps.

| Stage | Earlier mean | Fused mean | Earlier median | Fused median |
|---|---:|---:|---:|---:|
| Grouped normalization | 4.206 s | 0.963 s | 4.204 s | 0.679 s |
| HC modules including normalization | 7.782 s | 4.720 s | 7.783 s | 4.525 s |

The earlier measurements come from the [three previous profiles](../benchmarks/results/2026-12-14/qwen4-prefill-breakdown/varied-32768.json). Both sets exclude residual injection from the HC module totals. Use the alternating A/B above for the overall request comparison.

The isolated Torch and fused normalization medians were 3.229 and 0.614 ms for 2,048 tokens, 2.457 and 0.300 ms for 1,533 tokens, and 2.484 and 0.300 ms for 1,535 tokens. The synthetic probe used random BF16 inputs and weights, five warmups and 20 timed calls per implementation. Full unrolling used 72 VGPRs for the reduction. The selected eight-way unroll used 40 and the scaling kernel used 11, with zero spills.

**Bitwise checks.** The candidate warmup also recomputes the reference normalization for each mixer on the same inputs. All 1,296 calls at 32K and 162 at 4K returned identical BF16 bits. Both arms matched the [previous GDN audits](../benchmarks/results/2026-12-14/qwen4-gdn-flow/) for first logits, 132 cache tensors, ordered Prefill QSA selections, 511 full Decode logit rows, 5,110 ordered Decode QSA selections, phase counters and 512 generated IDs. Timed trials recheck the counters and token IDs. These tests cover the recorded prompts and hardware.

The locked suite passed 320 tests with eight skips. With the Qwen4 Transformers overlay, all 161 Qwen4 tests passed. Both suites reported PyTorch warnings about experimental AMD attention backends. Tests include FP32 variance bits, BF16 mixer outputs, a deliberate one-bit fault, empty and short inputs, exact maximum chunks, odd tails, strided fallback, and mixers with and without injection weights.

**Reproduction.** Use the [native flags](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and [gdn_flags](#gdn-prefill-state-traffic-on-gfx1151). The HC comparison keeps optimized GDN, grouped Q4_K experts, Q8 Prefill dequantization, indexed QSA with a 64-channel split and the same Decode configuration in both arms. Earlier Prefill comparisons disable HC norm fusion on both sides.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 3 \
  --compare-prefill hc --output /tmp/hc-32768.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 3583 --context-tokens 4096 --rounds 1 \
  --compare-prefill hc --output /tmp/hc-4096.json
```

For a separate stage profile, run the [full Prefill profile command](#full-prefill-breakdown-after-the-gdn-changes) at 32K with `--rounds 1` and repeat with `--rounds 2`.

[Token timestamps, audit hashes, stage profile and normalization probes](../benchmarks/results/2026-12-14/qwen4-hc-rms/)

### Hyper-Connection Prefill branch mixing and residual injection on gfx1151

Both arms of this comparison keep the [fused grouped RMSNorm](#hyper-connection-prefill-rmsnorm-on-gfx1151). The new path uses two separate Triton kernels because attention or the MLP must run between mixing and injection. The projections and rank activation retain the reference arithmetic.

* **Branch mixing** reads a 128-channel tile from each of the four normalized branches and their projection scores. The kernel rounds the sigmoid and the product separately to BF16, sums the four products in order in FP32 and scales by 0.25. Starting the sum at positive zero matters when all four products are negative zero. The final mixer also uses this path.
* **Residual injection** loads 256 block output channels once and reuses them across four branches. The kernel rounds each weighted product to BF16 before adding the residual. It avoids writing and rereading an 8,192-channel injection tensor. If an attention or MLP output has an incompatible layout, the layer uses Torch for that addition without repeating the cache update.

With `--fused-hyper-connection`, pinned rocBLAS and gfx1151, both optimizations run on contiguous batch-one BF16 chunks of 4–2,048 tokens and four branches of width 2,048. The optional nested Decode block graph configuration keeps the reference layer for injection. Single-token Decode and suffix verification retain their previous kernels.

**End-to-end results.** The Radeon 8060S ran Qwen4-35B-A3B Q4_K_M on AC power. Each request used fresh Prefill with 2,048-token chunks and 512 greedy output tokens. The benchmark used synthetic prompts with seed 113, one audited warmup per arm, no speculation and no history replay. The table reports medians within each arm.

| Prompt / output | Pairs | TTFT, control / fused | Whole request, control / fused | Decode tok/s, control / fused | Decode P95 ms, control / fused |
|---|---:|---:|---:|---:|---:|
| 32,253 / 512 | 3 | 36.794 / 35.380 s | 52.280 / 50.855 s | 32.98 / 33.02 | 31.59 / 31.68 |
| 3,583 / 512 | 1 | 3.731 / 3.634 s | 18.484 / 18.241 s | 34.64 / 34.98 | 30.53 / 30.42 |

The 32K pairs ran in AB, BA, AB order. Control TTFTs were 35.888, 36.794 and 36.917 s. The corresponding fused times were 35.363, 35.380 and 35.620 s. All three improved, by 1.47%, 3.84% and 3.51%. The difference between medians was **1.414 s (3.84%)**. No measured trial reached 35 s. The 4K pair is a regression check. These measurements show no clear Decode gain.

**32K stage measurements.** The stage comparison uses three [previous RMSNorm traces](../benchmarks/results/2026-12-14/qwen4-hc-rms/) and three new traces. It includes the gaps between projection and injection gate computation for mixing, and the gaps after attention and MLP for injection. Medians are computed independently for each row.

| Stage | Previous median | Fused median |
|---|---:|---:|
| Branch mixing including dispatch | 1.398 s | 1.457 s |
| Residual injection after attention and MLP | 1.106 s | 0.472 s |
| Mixing and residual injection combined | 2.501 s | 1.928 s |

The three mixing totals were 1.457, 1.558 and 0.645 s. In chunk 2 the intervals outside the fused helper accounted for 813.4, 913.3 and 1.1 ms respectively. The fused helper itself took 39.7, 39.9 and 39.9 ms in that chunk and 0.630, 0.630 and 0.629 s over the full prompt. HIP event intervals may include scheduling gaps. A [follow-up diagnosis](#diagnosing-the-second-prefill-chunk-wait-on-gfx1151) reproduced the delay during profiler allocation. All samples are retained, so these profiles do not establish a reduction in the full mixing stage alone. The separate clean Prefill passes took 34.409, 34.280 and 35.603 s. Use the alternating request measurements above for TTFT.

**Isolated kernels.** For 2,048 synthetic tokens the median mixing time fell from 0.944 to 0.363 ms and injection from 0.772 to 0.347 ms. The probe used five warmups and 20 HIP event intervals per implementation. The 512- and 1,024-channel mixing prototypes used 87 and 92 VGPRs per thread, exceeding the 64-register budget. The selected mixing and injection kernels used 28 and 15 VGPRs respectively, with zero spills.

**Bitwise checks.** The candidate warmup recomputed every mixed activation and injected residual in Torch on the same inputs. All 1,296 mixes and 1,280 injections at 32K and all 162 mixes and 160 injections at 4K matched bit for bit. Both arms matched the [RMSNorm archive](../benchmarks/results/2026-12-14/qwen4-hc-rms/) for first logits, 132 cache tensors, ordered Prefill QSA selections (160 at 32K and 20 at 4K), 511 full Decode logit rows, 5,110 ordered Decode QSA selections, phase counters and 512 output IDs. The timed requests rechecked the IDs and phase counters. These checks cover the recorded prompts and environment.

The locked suite passed 330 tests with 10 skips. The Qwen4 overlay suite passed all 173 tests. Both emitted the existing experimental AMD attention backend warnings. Coverage includes all finite BF16 gate inputs, signed zero, cancellation, empty and maximum chunks, odd tails, noncontiguous fallback, a one-bit fault, and both attention paths against the overlay layer with a cache update counter.

**Reproduction.** Use the [native flags](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and [gdn_flags](#gdn-prefill-state-traffic-on-gfx1151). The earlier `--compare-prefill hc` still isolates normalization. Only `hc-flow` toggles the two new kernels together.

```bash
baseline=benchmarks/results/2026-12-14/qwen4-hc-rms/varied-32768.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 3 \
  --compare-prefill hc-flow --output /tmp/hc-flow-32768.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 3583 --context-tokens 4096 --rounds 1 \
  --compare-prefill hc-flow --output /tmp/hc-flow-4096.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 1 \
  --profile-prefill "$baseline" --output /tmp/hc-flow-stages.json
```

Repeat the last command with `--rounds 2` and a separate output file for the second pair of traces.

[Token timestamps, audits, stage profiles and isolated probes](../benchmarks/results/2026-12-14/qwen4-hc-flow/)

### Diagnosing the second Prefill chunk wait on gfx1151

**Cause.** The 32K profiler allocated Python timing markers while the host submitted GPU work. This triggered a generation-2 CPython garbage collection on the main thread. The collector scanned pages that the OS had swapped out. While the host waited for pages to return, the GPU could drain its queue. The profiler attributed the remaining gap to the preceding stream interval. Moving Python marker allocation to setup moved the collection with it.

The [earlier HC traces](#hyper-connection-prefill-branch-mixing-and-residual-injection-on-gfx1151) recorded 813.4 and 913.3 ms in the second chunk outside the mixing helper. They have no host timestamps. Across [five archived profiles](../benchmarks/results/2026-12-14/qwen4-prefill-gap/history.json), the first traced pass had one stage 660–912 ms above its median across chunks. The affected stage varied among HC mixing, HC normalization, QSA masking and a shared expert in chunks 2–4. None of the four subsequent traced passes exceeded its stage median by more than 152 ms. The new measurements explain this pattern. The old files alone cannot identify the exact pause in each historical run.

**Direct observation.** With host clocks around the original profiler at `75da1f8`, the gap moved to chunk 3 during QSA expansion. After 3,737 events, submitting the next marker took 936.44 ms. A full GC occupied 935.91 ms, including 247.29 ms of thread CPU time, 14,484 major faults and 15,319 voluntary context switches. The adjacent stream interval was 914.32 ms. Around the pause, 50 ms samples showed process `VmSwap` falling from 610,716 to 478,236 KiB as anonymous RSS rose. The [host sample excerpt](../benchmarks/results/2026-12-14/qwen4-prefill-gap/original-host.json) includes column names for the [original event gaps](../benchmarks/results/2026-12-14/qwen4-prefill-gap/original.json).

**Controlled check.** Two fresh processes used the same 32,253 prompt IDs, seed 113, 2,048-token chunks, Radeon 8060S and Qwen4-35B-A3B Q4_K_M. Each ran an audited warmup, a clean Prefill and an instrumented Prefill. Both recorded 27,448 events with identical stage counts. Only the Python allocation policy changed. HIP events still initialize on first record. No collection was forced or disabled.

| Measurement | [On demand](../benchmarks/results/2026-12-14/qwen4-prefill-gap/lazy.json) | [Reserved](../benchmarks/results/2026-12-14/qwen4-prefill-gap/reserve.json) |
|---|---:|---:|
| Clean Prefill | 33.443 s | 33.649 s |
| Trace setup | 9.1 ms | 844.6 ms |
| Traced Prefill | 34.566 s | 33.791 s |
| Trace setup plus traced Prefill | 34.575 s | 34.635 s |
| Full GC in traced Prefill | 895.6 ms | None |
| Full GC in setup | None | 814.3 ms |
| Major faults during full GC | 14,719 | 14,835 |
| Longest stream interval | 878.0 ms | 119.9 ms |
| Chunk 2 QSA mask total | 881.2 ms | 3.4 ms |

With on-demand allocation, the longest stream interval occurred in chunk 2 after 3,037 markers. The host spent 0.41 ms between marks and 896.82 ms recording the next mark. The full GC used 244.85 ms of thread CPU time and reduced process `VmSwap` by 135.15 MiB. With reservation, the collection occurred before the first mark and reduced `VmSwap` by 138.45 MiB. Neither clean pass recorded a full GC. The setup-inclusive times show that the wait moved outside the stage measurements. One pair does not establish a latency improvement.

The benchmark now reserves 2,048 Python markers per chunk before the timer starts and grows the list if required. It reports setup separately, the longest individual stream interval, host time between marks, time spent issuing the next mark and full GC activity. The clean pass uses the same GC observer without per-stage markers. The added diagnostics apply only to the profiler. These runs measure Prefill and provide no new end-to-end TTFT or Decode speedup claim.

**Correctness.** All three processes matched the [HC flow archive](../benchmarks/results/2026-12-14/qwen4-hc-flow/varied-32768.json) for the first logits, 132 cache tensors and 160 ordered QSA selections during warmup. Each clean and traced run rechecked the logits and cache bits outside timing.

**Reproduction.** Use the [native flags](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and [gdn_flags](#gdn-prefill-state-traffic-on-gfx1151). Run each arm in a fresh process. The exact trigger depends on heap state and paging pressure.

```bash
gap_flags=("${gdn_flags[@]}" --prompt-tokens 32253 --context-tokens 32768 --rounds 1
  --profile-prefill benchmarks/results/2026-12-14/qwen4-hc-flow/varied-32768.json)
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gap_flags[@]}" --profile-lazy-events --output /tmp/prefill-lazy.json
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py \
  "${gap_flags[@]}" --output /tmp/prefill-reserve.json
```

### Qwen4 greedy suffix verification on gfx1151

The batch-one 32K Decode target was **40 tok/s** on the Radeon 8060S, starting from sparse graphs at commit `9e4e02c`. The throughput improvement depends on repeated output. The fixed benchmark cycles through just four IDs. A second 32K prompt produced 220 distinct output IDs.

| Prompt / output | Pairs | Scalar sparse | Verification enabled | Accepted / attempted blocks | P95 interval, scalar / enabled |
|---|---:|---:|---:|---:|---:|
| 32,256 repeated / 512 | 3 | 29.37 tok/s | **54.41 tok/s** | 125 / 125 per trial | 35.25 / 72.69 ms |
| 3,583 varied / 512 | 1 | 30.36 tok/s | 54.95 tok/s | 121 / 121 | 34.50 / 70.26 ms |
| 32,253 varied / 512 | 1 | 29.37 tok/s | 29.48 tok/s | 0 / 0 | 35.28 / 35.31 ms |

The three 32K paired changes were +86.79%, +85.29% and +82.50%. The median paired gain was **85.29%**. The 4K output eventually repeated as well. On a miss, the scalar path continues to pay the cost of the suffix lookup. A rejected proposal also pays for the block and rollback. Keep the default scalar path for smoother streaming.

**Method.** Each free-running trial generates 512 greedy tokens with EOS stopping disabled. Throughput uses the 511 intervals after the first token. The benchmark warms the graph paths, alternates their order and clones the same Prefill cache before each request. The measurements exclude model loading, Prefill and initial graph capture. Each group of four tokens becomes available together. Identical arrival timestamps give three zero intervals per accepted block and a longer gap before the next block. The P95 column uses the actual gaps. The mean cost per token on the primary workload fell from 34.05 to 18.38 ms.

**Execution.** The proposer matches the last eight generated IDs within the preceding 256 positions, allowing overlapping matches. It suggests three IDs. The real target consumes the pending ID plus those three guesses. If the first three greedy predictions agree, the runner emits all four target predictions. If any prediction differs, it discards the whole block, retries from the same position and suppresses new proposals for eight scalar steps. The runner skips drafts containing a stop ID when EOS is enabled, and finishes short tails one token at a time.

The Q8 and BF16 projections interleave token programs for each output row tile so that the GPU can reuse weight reads. Each program retains the single-vector reduction order. The tested kernels used 8–34 vector registers per thread without spilling. QSA ranking keeps the per-token score width and compression history. PLE convolutions and GDN recurrence advance in token order. The verifier shares the scalar graph's fixed state addresses and K/V buffers. Rollback restores the convolution and token history, recurrent state, counters and incomplete compression groups in place. A rejected K/V or pooled row is beyond the next visible prefix and is overwritten before reuse. Physical work counters include rejected work.

**Accuracy checks.** Compare all timed outputs against the scalar control and the archived sparse-graph IDs. In separate runs, hash the committed QSA indices in token-major, layer-major order and all bytes of every Decode logit row. The extra audit uses the scalar sequence solely to construct test inputs. It deliberately changes one guess in each combination of three slots and four compression alignments, then supplies correct guesses to exercise verification on diverse tokens. None of those supplied guesses enter the timed trials. The audit checks the final committed sequence after retries. The archives retain output IDs, intervals, cache counters, selection digests and the prompt hash.

A separate 32K process measured 29.55 tok/s for the control and 54.48 tok/s for verification on the repeated prompt and added full logit checks to the original three-pair ID and QSA comparison. The repeated 32K, varied 32K and 4K audits each rejected 12 deliberately wrong blocks and accepted the remaining 98. All 511 full-vocabulary logit rows, 512 output IDs and 5,110 ordered QSA selections matched their respective scalar controls. All timed arms also matched the archived output IDs and the phase counters from their paired controls. The native CLI also repeated a 2,052-token prompt twice with fresh Prefill. Both requests returned the same 40 IDs and accepted all six proposals. The locked suite passed 250 tests with four overlay-dependent skips. All 87 Qwen4 tests passed with the Transformers 5.27.0 overlay.

The varied 32K generator never found a matching eight-token suffix. The 0.36% difference between its two arms is a single-pair observation without any block acceleration. This checkpoint exposes 40 GGUF blocks and contains no separate MTP or next-token prediction layer tensors. The verifier has no learned draft model.

Use the [native flags and Transformers overlay](#qwen4-gdn-q8-decode-profiling-and-weight-reads) and run the following command.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/run_qwen4_decode.py "${native_flags[@]}" \
  --tune-expert-rows --fuse-gdn-output-norm --indexed-qsa-prefill \
  --prompt-tokens 32256 --context-tokens 32768 --rounds 3 \
  --sparse-qsa-graph --compare-verify-tokens 4 --reuse-prefill \
  --output /tmp/qwen4-verify-32768.json
```

For varied prompts, add `--prompt-seed 113` and set the prompt length to 32,253 or 3,583. Use one pair and a 4,096-token budget without `--indexed-qsa-prefill` for the shorter workload. In the native CLI use `--verify-tokens 4` with the same sparse Decode configuration. This feature is opt-in, requires host PLE and resident GPU expert routing, and applies to sequential greedy requests.

[Paired trials and separate correctness checks](../benchmarks/results/2026-12-13/qwen4-suffix-verify/)

### Qwen4 bitwise Q8 Prefill materialization

The fused kernel reads the existing Q8_0 codes and FP16 scales, multiplies in FP32, and stores each result in BF16. The Prefill path keeps the existing output-row partitions and runs the same `F.linear` calls. The single-token Q8 path keeps its existing dispatch. The new option also works with the reference GDN and attention implementations.

The GPU test enumerates all 63,488 finite FP16 bit patterns and all 256 signed int8 values, including both zeros and FP16 subnormals. Each of the 16,252,928 BF16 results matched the reference Torch multiply and cast at the bit level. A second test checks the BF16 matrix and projection output with an incomplete final row tile.

The real-weight projection probe used one GDN layer and 2,048 input rows. Fusing dequantization and the BF16 cast reduced QKV time from 4.69 to 3.74 ms, Z from 2.31 to 1.76 ms, and the output projection from 2.38 to 1.64 ms. All projection outputs matched exactly. The persistent BF16 copy was slower than the fused version in this probe and would require retaining another set of weights.

| Context | Reference first token | Fused dequant first token | Peak memory, both paths | Greedy outputs |
|---|---:|---:|---:|---:|
| 4,096 | 11.37 s | 10.96 s | 27.32 GiB | 24 / 24 |
| 32,768 | 83.96 s | 81.51 s | 27.91 GiB | 24 / 24 |

Each configuration performed one full warmup and one timed request. Both sides used reference GDN Prefill. The 4K comparison used reference QSA Prefill, and the 32K comparison used the same indexed QSA Prefill on both sides. The A/B isolates the Q8 materialization option within each configuration.

The locked suite passed 216 tests and skipped three overlay-dependent cases, which passed separately with the Qwen4 overlay. The real-model parity checker found bitwise-identical last logits and 132 bitwise-identical cache tensors at every checkpoint. This covered a varied 259-token prompt with a five-token tail and the 4,072- and 32,744-token benchmark prompts. It held the GDN and QSA implementations fixed for each comparison.

[Raw Q8 Prefill A/B measurements](../benchmarks/results/2026-12-12/qwen4-q8-prefill-parity/)

## M9 Qwen4 Runtime

M9 runs the Qwen4-35B-A3B Q4_K_M text model on one Radeon 8060S. The single-process default has two queues, a single owner thread and one active work item per step. Prefill appends at most 2,048 prompt tokens. After a chunk, at most two Decode steps run before another waiting chunk. A completed Prefill produces T1. For continuing requests the Handle advances exactly once and the first Decode call consumes T1 at the original prompt length. EOS or a one-token cap can finish without a handoff. Continuous batching, paged Qwen4 KV and the public MaaS endpoint are later milestones.

### Ownership and capacity

| State | Allocator and writer | Lifetime and release |
|---|---|---|
| Token IDs, attempt, tenant, deadline, output | Runtime snapshots the prompt at admission. Decode appends the pending token to PLE history once. | Admission reserves prompt plus output limit. Finish, cancellation, timeout or exception release the reservation. A stale attempt cannot cancel a new occupant. |
| Dynamic KV, QSA compressed groups and open tails | Model Prefill creates private tensors for each request. Decode seeds its own QSA workspace. | Local ownership moves through CacheManager. Remote workers reconstruct the cache before binding. Private request tensors can be dropped at termination. |
| GDN recurrence, convolution, counters, PLE staging | Prefill initializes the layers. Each Decode slot owns its captured buffers and writes them in place. | Rebinding copies the incoming state once per new request. Imported GDN state is detached from the bulk transfer buffer. Failure discards the affected slot. |
| Graph pools | One lazy SegmentedDecode per slot and selected path, with its own fixed buffers. Model modules and weights are shared on one stream. | Idle captures remain allocated for reuse. Zero active handles and reservations do not imply zero VRAM. Budget graph storage separately. |
| Packed routed experts | Prefill owner stages the complete Q4_K expert matrix once. The spawned Decode worker validates shard file identities, layout, Torch version and device before binding the imported tensor. | Both processes treat weights as read-only. Keep the owner alive until the child exits. Other projections, PLE mappings and execution workspaces stay private. |

Only trusted sibling processes use the split prototype. A private spawn pipe carries metadata, including Python serialization and IPC descriptors. TCP carries raw tensor bytes on loopback. HIP IPC exports dedicated slabs of at most 512 MiB. The receiver copies into private storage, closes the mappings and acknowledges the transfer before exporter release. A lost or stale ACK quarantines the allocation and requires retiring the pair. No raw Graph pointers cross processes. The input token history excludes T1. This protocol is for the local experiment only.

### Reproduction

Use the [Qwen4 overlay setup](../README.md#qwen4-q4_k_m-text-reference). Set `MODEL` to shard 1 and `CONFIG` to the matching Qwen4 config JSON. Keep the locked environment for the Qwen2.5 suite. Use the overlay only on Qwen4 commands. The [shard checksums](../benchmarks/results/2026-12-14/m9/model.sha256) refer to all three sibling files.

```bash
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py
out=$(mktemp -d)
common=(--model "$MODEL" --config "$CONFIG")
for size in 4096 32768; do
  PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/m9_baseline.py \
    "${common[@]}" --context-tokens "$size" --output "$out/baseline-$size.json"
done
for mode in compare interleave regression; do
  size=4096
  if [ "$mode" = interleave ]; then size=32768; fi
  PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m9.py \
    "${common[@]}" --mode "$mode" --context-tokens "$size" --baselines "$out" \
    --output "$out/$mode-$size.json"
done
```

### Independent controls and audit

[4K](../benchmarks/results/2026-12-14/m9/baseline-4096.json) and [32K](../benchmarks/results/2026-12-14/m9/baseline-32768.json) each ran the original generator in a fresh process with pinned rocBLAS, seed 113, respectively 3,583 and 32,253 prompt tokens, and 512 greedy outputs ignoring EOS. Each reproduced the archived HC candidate including phase counters. One timed run after each audit measured 4.742 s / 25.44 tok/s and 37.114 s / 33.64 tok/s respectively. Treat these as separate observations. The Torch CK availability warning and Transformers convolution fallback were present on this host.

The audit compares first logits, 132 logical Prefill tensor shapes, dtypes and byte digests, ordered Prefill QSA selections (20 or 160), all 511 subsequent logit rows, 5,110 ordered Decode QSA selections and 512 generated IDs. The split audit additionally hashes the imported cache before Decode mutates it. For timed rows, only the output IDs are compared. Each benchmark writes its report after the checks pass. These controls establish parity with a fixed execution path for the recorded inputs.

### Same-card transport experiment

[Three-path 4K results](../benchmarks/results/2026-12-14/m9/compare-4096.json) use a resident pair. Both split transports use the same shared expert slab of 18,119,393,280 bytes (16.875 GiB). A 394-byte descriptor was passed over the trusted pipe. The local arm runs on the owner while the other worker is idle. Each split handoff transferred 140,722,432 logical tensor bytes, padded to 140,723,168 bytes, excluding control messages. Local handoff transfers zero tensor bytes between workers. Graph initialization can still copy tensors within the process.

| Path | T1 to state bound, ms | Request elapsed, s | Decode tok/s |
|---|---|---|---|
| Shared | Included in first event | 18.903 / 19.124 | 33.68 / 33.34 |
| TCP | 209.08 / 117.84 | 19.153 / 19.253 | 33.66 / 33.35 |
| HIP IPC | 17.13 / 15.76 | 18.813 / 19.110 | 34.03 / 33.40 |

After a full audit per path the two timed rounds used opposite orders. The split timing starts before Prefill and ends at the last generated ID on Decode. The handoff interval includes packing, transfer, private restoration, initial rebinding and device synchronization. It excludes first-use Graph capture inside the next Decode step. IPC reduced handoff time in both pairs. Two rounds do not establish a stable total latency advantage. This is a same-host prototype with serialized requests, no HTTP overhead and no cross-request prefix reuse. Recheck after M10 changes the layout.

### Mixed requests and cancellation

[4K and 32K overlap](../benchmarks/results/2026-12-14/m9/interleave-32768.json) used two separate Graph slots on one model. Both requests matched their independent audits through 512 tokens each. The two synthetic prompts share 3,583 IDs, which would permit one aligned 2,048-token checkpoint. No tokens were reused. This single pair does not predict production hit rates.

| Request | TTFT | End-to-end | Per-request Decode rate including waits |
|---|---:|---:|---:|
| 3,583 + 512 | 6.027 s | 69.282 s | 8.08 tok/s |
| 32,253 + 512 | 40.264 s | 70.241 s | 17.05 tok/s |

The timed pair took 70.241 s for 1,024 outputs (14.58 output tok/s including Prefill). The scheduler recorded 993 switches, with 2.527 ms total host selection time, about 2.54 µs per switch. This interval covers queue dispatch only. A switch keeps the existing slot and copies no state by design. It excludes initial Graph binding, model work and queueing. Long Prefill chunks can block already decoding requests. Use the short request's completion time as a scheduling baseline for M11.

A second test cancelled a different-seed request immediately after T2 with both slots occupied. The replacement reused its ID with a new attempt, rejected a stale cancel and matched eight reference IDs. The uninterrupted request passed the full 512-token audit. Active handles, slot occupancy, reservations and live requests returned to zero with two Graph paths retained.

### Single-request overhead and tests

[Paired 4K runs](../benchmarks/results/2026-12-14/m9/regression-4096.json) compared the original generator and the shared runtime on one loaded model. Exclude trial 0, which warms both paths. The two measured orders were generator first, then shared first. Every output matched the independent control.

| Pair | Original elapsed | Shared elapsed | Change | Original / shared Decode |
|---|---:|---:|---:|---:|
| 1 | 18.509 s | 18.952 s | +2.39% | 34.64 / 33.69 tok/s |
| 2 | 19.001 s | 19.075 s | +0.39% | 33.72 / 33.45 tok/s |

The shared path was slower in both pairs. Two observations cannot isolate scheduler cost from device variation. The original generator starts its internal first-token timer after input staging, whereas the shared timer includes admission. Elapsed time uses an outer wall clock for both arms.

The locked suite passed 357 tests with 10 overlay-dependent skips. The Qwen4 overlay suite passed 200 tests including the skipped cases. Both runs reported two PyTorch warnings about experimental AMD attention backends. GPU tests include a spawned expert importer and reading restored state after the source releases multiple HIP allocations. CPU fault tests cover admission, attempt reuse, timeout, binding failure, truncated transfers and stale mapping acknowledgements.

## M10 Qwen4 paged memory

The [page allocator](../src/mini_pd_engine/qwen4_memory.py) backs all ten QSA layers with one logical block map per request. One BF16 token costs 20 KiB for two KV heads of width 256 across ten layers. A default page holds 16 tokens and costs 320 KiB. The arena is allocated at startup. Admission reserves page credits for the maximum request length, including the last output, and a state slot. Physical IDs are assigned on append. The allocator can use any free page, including isolated pages. Each live request can waste up to 15 rows in its final page. Full pages can be inspected through the lease while it is live. No prefix is published or shared.

The [QSA kernels](../src/mini_pd_engine/qwen4_qsa.py) preserve logical positions, RoPE, compression groups and selection order. Only KV loads translate selected indices through the table. The [sparse Graph](../src/mini_pd_engine/qwen4_sparse_graph.py) writes the new row at the physical position supplied by the slot. It retains the same table and arena addresses across requests. The local handoff keeps these buffers in place. The [cache adapter](../src/mini_pd_engine/qwen4_paged.py) gathers logical rows for audits, the reference fallback and remote transfers. TCP and HIP IPC pack only the live request. Decode restores those rows into private pages. The M9 expert-weight mapping is unchanged.

The single owner drives a single stream. On release, an event fences the GPU work before the pages or slot become available again. An exception drops the affected cache and Graph captures. Normal termination keeps idle GDN, QSA index buffers and Graph workspaces for reuse. Each new occupant resets the GDN state and index visibility. Capacity checks include page rounding, one table and write position per slot, GDN and PLE state, BF16 and FP32 indices, both index tails and a configurable workspace allowance (512 MiB per slot by default). This is an admission estimate. Actual device usage also depends on the captured shapes, transient Prefill tensors, model weights, Torch allocator and any IPC staging. Size the allowance and headroom using measurements on the target device.

### Reproduction on Radeon 8060S

Use the [M9 environment and model](#m9-qwen4-runtime) with the archived independent bit controls. Run each GPU command in isolation. A report is written only after all its checks succeed.

```bash
base=benchmarks/results/2026-12-14/m9
out=$(mktemp -d)
common=(--model "$MODEL" --config "$CONFIG" --baselines "$base")
for size in 32768 4096; do
  PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m10.py \
    "${common[@]}" --context-tokens "$size" --pairs 2 --output "$out/ab-$size.json"
done
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m10.py \
  "${common[@]}" --mixed --output "$out/mixed.json"
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m9.py \
  "${common[@]}" --mode compare --paged --context-tokens 4096 --pairs 2 --output "$out/compare-4096.json"
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m10.py \
  "${common[@]}" --context-tokens 4096 --pairs 1 --boundaries --output "$out/repeat-4096.json"
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m10.py \
  "${common[@]}" --context-tokens 32768 --pairs 1 --output "$out/repeat-32768.json"
```

### Correctness and reuse

The full checks use the [M9 bit controls](../benchmarks/results/2026-12-14/m9/) for the same Qwen4-35B-A3B Q4_K_M checkpoint, seed 113 and rocBLAS configuration. For each length, both arms check first logits, all 132 logical Prefill tensors, 20 or 160 ordered Prefill selections, 511 subsequent logit rows, 5,110 ordered Decode selections and all 512 IDs. The timed rounds compare every ID and check final resource counters. This establishes parity for the measured inputs.

The [4K repeat](../benchmarks/results/2026-12-14/m10/repeat-4096.json) also alternates prompt lengths 1, 15, 16, 17, 2,049, 2,051, 4,088 and 15 in one reused slot. These eight cases compare against a live contiguous control with different seeds. Each matched 132 state tensors, first logits, captured selections, seven subsequent logit rows and eight IDs. The final short request followed a 4,096-token reservation. Every run returned all 256 pages.

The locked suite passed 369 tests with 12 overlay-dependent skips. The Qwen4 overlay suite passed 214 tests. Each reported two experimental PyTorch AMD attention backend warnings. The model logs also report the unsupported CK backend and reference convolution fallback. CPU tests include 2,000 randomized pool operations, allocation failure after a partial acquisition, expiry, byte and token limits, cancellation, exceptions after writes and a two-tenant packing check. GPU tests compare permuted pages with contiguous attention by bits and with PyTorch SDPA by tolerance.

### Single-request performance and memory

Both engines share one resident model and have one state slot each. In each process trial 0 runs the full audit and warms both paths. Two alternating timed pairs use contiguous then paged and paged then contiguous. A fresh process repeats the audit and measures the third pair in contiguous then paged order. Each timing starts before admission. Decode rate counts the 511 steps after T1.

The raw [4K pairs](../benchmarks/results/2026-12-14/m10/ab-4096.json), [32K pairs](../benchmarks/results/2026-12-14/m10/ab-32768.json), [4K repeat](../benchmarks/results/2026-12-14/m10/repeat-4096.json) and [32K repeat](../benchmarks/results/2026-12-14/m10/repeat-32768.json) retain individual observations. The original 32K pairs and mixed run predate the final bounds checks and accounting for an additional eight-byte write position per slot. The independent repeats use the final engine.

The table gives medians over three timed requests per arm. Each prompt generates 512 IDs.

| Context | Runtime | TTFT, s | Elapsed, s | Decode tok/s | Extra peak, MiB |
|---|---|---:|---:|---:|---:|
| 4K | M9 contiguous | 3.658 | 18.753 | 33.84 | 533.47 |
| 4K | M10 paged | 3.717 | 19.066 | 33.33 | 423.33 |
| 32K | M9 contiguous | 34.269 | 49.782 | 32.94 | 1,325.73 |
| 32K | M10 paged | 34.350 | 50.004 | 32.64 | 643.80 |

Decode slowed in all six pairs. The changes were −1.51%, −0.35%, −0.50% at 4K and −0.90%, −0.55%, −2.01% at 32K. The median within-pair change in total elapsed time was +0.14% and +0.45% respectively. Three pairs give limited evidence about timing variation. Paging is enabled to support bounded KV capacity and scheduling.

The extra peak is Torch's maximum allocated bytes during a warm request minus the allocation immediately before it. It fell by 20.6% at 4K and 51.4% at 32K. This excludes resident arenas (80 MiB at 4K and 640 MiB at 32K), warm Graph storage and weights. It also excludes memory outside the Torch allocator. The two cold increments are order dependent because the first arm initializes shared resources. They cannot establish a total device memory saving. The main change is that the paged sparse Graph can read and append to the same KV storage as Prefill.

**Register pressure warning.** The repeats reported 158 VGPRs per thread in the Prefill split kernel, above the project target of 64. Decode used 36–37. Both reported zero spills. The lower-parallelism `split_channels=16` variant of `indexed_prefill_attention` passed the permuted-page bit checks. The full model measurements use the existing 64-channel setting.

### Mixed 4K and 32K requests

The [mixed run](../benchmarks/results/2026-12-14/m10/mixed.json) used 36,864 token credits and two slots. The KV arena held 2,305 pages (720.3125 MiB, including rounding headroom). M9's two 32K Graph KV buffers alone required 1,280 MiB, with dynamic Prefill KV stored separately. The smaller M10 budget fits this mix and cannot admit two full 32K reservations. Matching that larger workload would require 4,096 pages (1,280 MiB).

Peak live use was 2,302 pages. Maximum tail waste was 30 tokens (600 KiB). Both requests passed the independent 512-token audits. Cancelling a different-seed request after T2, reusing its ID with a new attempt and rejecting a stale cancel preserved the survivor's full audit and the replacement's first eight IDs. All 2,305 pages were free with zero live handles, reservations and occupied slots after each test.

| Prompt + output | TTFT | Elapsed | Decode including waits |
|---|---:|---:|---:|
| 3,583 + 512 | 5.773 s | 67.801 s | 8.24 tok/s |
| 32,253 + 512 | 38.816 s | 68.751 s | 17.07 tok/s |

Host selection took 2.455 ms over 993 switches. The measured run produced 1,024 IDs in 68.751 s with no prefix reuse. The 32K rate remained close to M9's 17.05 tok/s. Both runs alternate single-request model calls. M11 targets the waits from serialized Decode and long Prefill chunks.

### Paged process handoff

The [4K three-path repeat](../benchmarks/results/2026-12-14/m10/compare-4096.json) used the same 16.875 GiB shared expert slab as M9. Each remote transfer carried 140,722,432 logical bytes (140,723,168 padded) for 3,583 prompt tokens. This matches M9 despite the preallocated physical arenas. The receiving worker verified all 132 tensors after scattering into its own pages and before the first Decode mutation. Each path passed the full bit audit. All timed IDs matched. Both workers reported 256 of 256 free pages after each split request.

| Path | T1 to state bound, ms | Request elapsed, s | Decode tok/s |
|---|---:|---:|---:|
| Shared | Included in first event | 18.887 / 19.221 | 33.53 / 33.04 |
| TCP | 117.37 / 108.24 | 19.013 / 19.207 | 33.57 / 33.28 |
| HIP IPC | 18.17 / 16.39 | 19.031 / 19.145 | 33.41 / 33.21 |

The two orders were Shared → TCP → IPC and IPC → TCP → Shared. Handoff includes packing, transfer, private restoration, Graph binding and synchronization. The IPC handoff was faster in both rounds. The overall latency ordering changed between rounds. The default remains single-process. The split prototype uses trusted local workers with serialized requests and a private Decode copy.

## M11 Batched Decode

The [runtime](../src/mini_pd_engine/qwen4_runtime.py) offers `advance_batch()` alongside the original scalar `advance()`. It returns a tuple of events in dispatch order. Each event retains its request, attempt and token index. An unfinished Prefill chunk returns no event. Decode consumes exactly one pending ID from each participating request. One selected chunk can add at most 2,048 prompt IDs in this setup. With Prefill waiting, the default permits up to two Decode dispatches before the next chunk. A chunk already running is indivisible.

**Scope.** One GPU, two active slots, BF16 paged cache and the pinned resident Qwen4-35B-A3B Q4_K_M configuration. Both requests must already qualify for sparse Decode at T1. The first Decode position must have more than 512 completed compression groups of four. Short prompts, a single ready request and unsupported layouts keep scalar execution. Higher active-slot counts also use the scalar scheduler to bound Graph residency. The caller selects the batch API. All traffic uses one owner stream. There is no speculative decoding, cross-request prefix reuse or remote state transfer in these trials.

### What actually runs together

The [paired path](../src/mini_pd_engine/qwen4_batch.py) orders rows by physical slot for Graph reuse, then maps results back to queue order. It captures recurrent spans and QSA output stages for that slot pair. Each slot keeps its M10 scalar and QSA input graphs. Initial warmup snapshots and restores both sets of recurrent tensors. Reuse requires the same slot objects and state addresses. An exception during the joint step retires both affected attempts and discards the paired capture. Normal retirement fences each lease and allows new work to enter.

| Component | Joint work | Per-request work |
|---|---|---|
| GDN | Integer Q8 QKV+Z and output projections | Gates, convolution, recurrence, PLE history, counters and normalization |
| QSA | Split attention grid over request × head with its own table, logical length and indices per row, followed by the shared output projection | RoPE, physical KV append, group tail, scoring and ordered Top-k at the original score width |
| MoE | One gate/up and one down projection over 16 request-major routes, plus the shared expert down projection | Routing, sorting, shared gate, BF16 combination order and residual injection |
| Output | One integer vocabulary projection for two rows and one batched argmax | Final Hyper-Connection mix, token index, EOS, deadline and handle ownership |

The integer projection flag named `verify` selects the existing multirow reduction order. The two rows carry independent sequences. In particular, each GDN row advances its own cache once. A Q4_K gate/up route reads activation row `route // 8`, and each down route reads its own intermediate. The kernel still issues a projection for each route even when two rows select the same expert.

### Reproduction

Use the [M9 environment](#m9-qwen4-runtime) and its archived independent controls. Keep GPU runs separate. The benchmark driver is [run_m11.py](../benchmarks/run_m11.py). The [operator probe](../benchmarks/profile_m11.py) uses seeded synthetic tensors.

```bash
out=$(mktemp -d)
for size in 32768 4096; do
  PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m11.py \
    --model "$MODEL" --config "$CONFIG" --context-tokens "$size" --pairs 3 --output "$out/ab-$size.json"
done
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/profile_m11.py \
  --output "$out/operators.json"
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py
```

The audit wrapper observes the two-row logits directly, hashes each participant's selected indices in layer order and checks the final per-request reports. Scalar steps and Prefill use the M9 capture hooks. A paired run fails if no two-row step occurred, if its observed count differs from execution or event counts, if IDs differ or if live resources remain. Timed trials keep the ID and lifecycle checks. They exclude model loading, Graph capture and state hashing.

The timer starts before both submissions. Queue delay ends at first dispatch, TTFT at the first event and elapsed time at the last ID. Total throughput includes Prefill. Overlap throughput counts outputs after both first events through the earlier completion, divided by that interval. The per-request Decode rate includes waits after T1. The comparison alternates scalar then paired, paired then scalar and scalar then paired on the same loaded model. The results are a three-pair screen. Tail-latency and saturation tests belong to M12.

### Mixed 4K and 32K on Radeon 8060S

The [mixed measurements](../benchmarks/results/2026-12-15/m11/ab-32768.json) replay the M10 workload of 3,583 and 32,253 prompt IDs, each generating 512 IDs. Seed 113, 2,048-token chunks, 36,864 total credits and two slots match M10. No prefix was reused. The independent [4K](../benchmarks/results/2026-12-14/m9/baseline-4096.json) and [32K](../benchmarks/results/2026-12-14/m9/baseline-32768.json) controls matched first logits, 132 logical Prefill tensors per request, 20 and 160 Prefill selections, 511 subsequent logit rows, 5,110 ordered Decode selections per request and both output sequences.

Each paired trial ran 481 joint calls and 60 singleton steps for 1,022 Decode rows. The audit directly observed 481 two-row logit tensors. One paired capture set served the run. All 2,305 pages returned to the pool after each trial. The mixed measurements preceded the final eligibility checks for unsupported shapes, waiting timeouts and the additional retained-Graph counter. Both slots were eligible throughout the overlap and neither request used a timeout or overflow queue.

| Pair | Scalar / joint overlap tok/s | Scalar / joint total tok/s | Total gain |
|---|---:|---:|---:|
| 1 | 33.02 / 40.64 | 14.83 / 16.02 | +8.03% |
| 2 | 32.79 / 40.08 | 14.68 / 15.90 | +8.30% |
| 3 | 32.70 / 39.86 | 14.61 / 15.78 | +8.00% |

Median elapsed time for 1,024 outputs fell from 69.762 to 64.413 seconds. Aggregate throughput during overlapping Decode rose 22.3% by the ratio of medians. The rate belongs to two simultaneous requests. The following medians describe individual requests.

| Mode | Prompt | First dispatch, ms | TTFT, s | Elapsed, s | Decode tok/s | Max gap, ms |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 3,583 | 2.69 | 5.973 | 68.805 | 8.13 | 2,318.02 |
| Paired | 3,583 | 2.75 | 5.959 | 63.490 | 8.88 | 2,306.51 |
| Scalar | 32,253 | 2,151.38 | 39.495 | 69.762 | 16.88 | 63.94 |
| Paired | 32,253 | 2,156.31 | 39.490 | 64.413 | 20.50 | 53.73 |

The gains came during Decode. TTFT barely moved. A long Prefill chunk still interrupted the shorter request for roughly 2.3 seconds. This limits streaming responsiveness even with full recovery and deterministic outputs. Smaller chunks require their own bit audit.

### Two 4K slots, cancellation and refill

The [4K run](../benchmarks/results/2026-12-15/m11/ab-4096.json) used 3,583 and 2,717 prompt IDs with seeds 113 and 114, generating 128 IDs each. Independent scalar runs provided live per-request controls. Each ordinary joint trial executed 125 two-row steps and four singleton steps. The median overlap rate rose from 33.07 to 40.42 tok/s. With Prefill included, the median rose from 17.65 to 19.57 tok/s (+10.9%). All three paired trials had higher total throughput.

| Mode | Prompt | First dispatch, ms | TTFT, s | Elapsed, s | Decode tok/s | Max gap, ms |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 3,583 | 0.58 | 5.959 | 14.411 | 15.09 | 855.88 |
| Paired | 3,583 | 0.60 | 5.945 | 13.022 | 17.94 | 878.76 |
| Scalar | 2,717 | 2,151.29 | 6.862 | 14.502 | 16.67 | 63.61 |
| Paired | 2,717 | 2,144.61 | 6.837 | 13.081 | 20.34 | 52.00 |

The extra replacement audit started a third-seed request, admitted the survivor after the first event and queued the other request. After two joint steps the test cancelled the initial occupant, rejected a stale cancellation, admitted the queued request and resumed the pair with reversed slot order. The two completed requests matched their independent Prefill, selection, logit and ID controls. At output counts 8 and 64, byte digests of GDN and PLE state, committed logical KV, complete FP32 index groups and valid tail rows also matched. The session retained one pair of slots with 20 paired graph segments. All 512 pages returned and the waiting queue drained. Extra captures consume device memory while idle. The M10 workspace allowance remains an estimate.

### Operator measurements

The [synthetic probe](../benchmarks/results/2026-12-15/m11/operators.json) compares one Graph containing two scalar operations with a Graph performing the joint operation. Each result matched its scalar output by bits. Each of 12 alternating rounds measured 50 replays with HIP events after five warmups. The medians below cover both rows and exclude host scheduling.

| Operation | Two scalar calls, µs | Joint, µs | Time change |
|---|---:|---:|---:|
| GDN input Q8 2,048 → 12,288 | 234.69 | 124.29 | −47.0% |
| GDN output Q8 4,096 → 2,048 | 82.09 | 57.78 | −29.6% |
| Q4_K routed projections, eight identical routes | 102.68 | 86.76 | −15.5% |
| Q4_K routed projections, eight disjoint routes | 105.13 | 86.75 | −17.5% |
| Paged attention with supplied selections | 286.99 | 281.85 | −1.8% |

The strongest benefit was in GDN projections. Identical and disjoint experts had nearly equal joint times. There is no evidence of an extra benefit specific to identical expert IDs in this probe. Measuring actual weight traffic would require hardware counters. Attention timing excludes selection, KV append and the output projection. The sampled Q4_K, grouped Q8 and QSA split variants reported 26–55 VGPRs per thread with zero spills.

### Regression coverage

The locked suite passed 380 tests with 12 Qwen4 overlay-dependent skips. The Qwen4 overlay suite passed 225 tests. Both suites reported two warnings from the PyTorch SDPA reference for experimental AMD attention backends. Model loading retained M10's CK warning and reference convolution fallback. GPU tests cover differing positions, invalid pages, noncontiguous KV, overlapping and disjoint routes, comparisons against PyTorch and captured operator parity. Scheduler tests cover early EOS, the scalar fallback, deadlines during a pair and in the queue, cancellation, slot and page credits, and an injected partial write. Both changed rows are retired on failure and a waiting request can progress. The EOS and fault cases use controlled fixtures. The real model trials fix output lengths and ignore EOS.

## M12 Prefill slicing

### Scope and reproduction

This first M12 experiment isolates GPU scheduling on one Radeon 8060S. Use the same Qwen4-35B-A3B Q4_K_M checkpoint, Transformers overlay and environment variables as [M11](#m11-batched-decode). Both arms use the same resident model, paged arena, two-slot joint Decode, greedy generation and no cross-request reuse. Submit A (3,583 prompt IDs) then B (32,253) before the first dispatch, under different tenants. Both synthetic prompts use seed 113, so A is a prefix of B. Each request generates 512 IDs, ignoring EOS.

```bash
out=$(mktemp -d)
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m12.py \
  --model "$MODEL" --config "$CONFIG" --layers 4 --pairs 3 --output "$out/ab-32768.json"
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python benchmarks/check_m12.py \
  --model "$MODEL" --config "$CONFIG" --output "$out/interruptions.json"
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py
```

### Scheduling and state ownership

A reaches its first token after three complete Prefill turns (A, B, A). B still has 15 chunks left. In M11 each such turn occupies the stream for all 40 layers. In timed control 1, the gap between A's 29th and 30th tokens was 2,336.91 ms. The dispatch for B at zero-based offset 28,672 took 2,303.70 ms inside that gap. This includes host and device work through stream synchronization.

The only scheduling parameter varied was `prefill_slice_layers`. Zero keeps M11. Four preserves the same 2,048-token chunk shapes, position IDs, masks, PLE inputs, operator order and final mixer. Under contention the engine pauses after each group of four layers, runs one waiting Decode step and resumes the same chunk first. The regular burst of two Decode steps applies at whole chunk boundaries. The partially processed chunk finishes in one turn if the peer has left. This is cooperative scheduling on one stream. It cannot preempt a running kernel or guarantee a deadline.

Each paused request retains its own activations, rotary embeddings, masks and next layer. Only one chunk can be suspended. The full BF16 hidden tensor occupies 32 MiB (2,048 × 2,048 × 4 × 2 bytes) within the existing workspace estimate. Page allocation advances once per chunk. The committed offset and exportable full pages stay at the previous boundary until the final layer and output projection finish. The runtime refuses to rebind, export or hand off a partial cache. Aborting a paused request retires its cache and affected graph bindings before slot reuse.

### Audit and timing protocol

Both arms ran the M9 bit audit before timing. Each request matched its independent archive for first logits, all 132 logical Prefill tensors, ordered Prefill and Decode QSA indices, 511 full-vocabulary Decode rows and all 512 output IDs. The [raw trials](../benchmarks/results/2026-12-15/m12/ab-32768.json) include SHA-256 digests of the sorted JSON audit objects from M9. Sliced execution added 15 × 9 = 135 intermediate yields. A advanced 165 Decode steps before B's first token, up from 30. The remaining joint steps fell from 481 to 346. Both paths completed 18 Prefill chunks and 1,022 Decode rows.

Timed runs alternate control/sliced, sliced/control and control/sliced. They check ordered IDs, attempt IDs, terminal events and resource release. Each trace stores per-request token delivery times in nanoseconds since before submission. Each Prefill record contains request ID, zero-based prompt offset, first layer, exclusive stop layer, start ns and end ns. The contention window includes every A interval starting before B's first token, including the interval crossing that event. Whole-stream distributions use all 511 intervals per request. TPOT divides time after the first token by 511. Percentiles use nearest rank within each trial. The three paired runs are a screening experiment. They provide no service-level tail guarantee.

### Paired results

Each column shows the median of three trials. The short stream has 31 intervals in the contention window under M11 and 166 with slicing. Its full distribution has identical sample size in both arms.

| Metric | Whole chunks | Four layers |
|---|---:|---:|
| Contended Prefill dispatches | 15 | 150 |
| Contended turn P50 / P95 / maximum, ms | 2,208 / 2,294 / 2,294 | 210 / 286 / 300 |
| A interval P50 / P95 / P99 during contention, ms | 32.5 / 2,294.1 / 2,327.3 | 240.7 / 319.4 / 328.5 |
| A interval P50 / P95 / P99 over all 511 intervals, ms | 49.9 / 52.2 / 2,269.8 | 50.4 / 256.0 / 322.7 |
| A longest interval, ms | 2,327.3 | 335.7 |
| A TTFT / completion, s | 5.991 / 63.325 | 5.956 / 60.656 |
| B TTFT / completion, s | 39.645 / 64.209 | 43.604 / 65.734 |
| A / B TPOT, ms | 112.26 / 48.28 | 107.06 / 43.73 |
| B interval P99, ms | 52.3 | 51.6 |
| Aggregate output including Prefill, tok/s | 15.95 | 15.58 |
| Peak PyTorch allocated memory including model, GiB | 22.749 | 22.741 |

The short stream's maximum gap fell in every pair (2,337 → 356, 2,327 → 336 and 2,295 → 328 ms). The median maximum fell 85.6% and A finished 2.67 s sooner. The control concentrated the stalls in 15 of 511 intervals, below the 5% cutoff. Spreading the work across 150 intervals raised A's overall P95. B waited 3.96 s longer for its first token (+10.0%). More singleton steps left less joint work and aggregate throughput dropped 2.3%. Use four layers when avoiding long pauses matters most. Keep the default whole chunks for throughput and long-prompt TTFT.

All eight runs returned all 2,305 pages and drained requests, handles, reservations and state slots. The shared pool reached 2,302 assigned pages and 30 unused tail positions across the session. Pool high-water marks accumulate across arms. The PyTorch peak was reset per run and excludes external allocations. The allocator numbers alone do not establish a memory saving.

### Interrupted Prefill

The [separate GPU audit](../benchmarks/results/2026-12-15/m12/interruptions.json) admitted three 32,253-token attempts under the same ID after a 3,583-token request emitted eight tokens. Each occupied slot 1. The first was cancelled after four layers. The second had its deadline explicitly expired after 36 layers. In the second chunk of the third attempt, the test injected an application exception after resuming from layer 12 and writing four more layers. The runtime rejected three excess submissions and stale cancellations. Each interruption released the affected cache and left one active handle. The survivor passed all M9 comparisons through 512 IDs. A third tenant reused the ID and slot for a one-token generation with matching Prefill tensors, indices, logits and first ID. All 2,305 pages returned.

The locked suite passed 383 tests with 18 overlay-dependent skips. With the Qwen4 overlay, 234 tests passed. Both suites reported two experimental AMD SDPA warnings. The model runs retained the CK backend warning and reference convolution fallback seen in M11. The initial M12 measurements cover two slots and deterministic interruptions. Broader concurrency, sustained randomized load, device utilization and bandwidth measurements remain open.

## M12 multi-stream Decode

### Workloads and correctness

The [4-slot trace](../benchmarks/results/2026-12-15/m12/multi/slots-4.json) and [8-slot trace](../benchmarks/results/2026-12-15/m12/multi/slots-8.json) use the same Radeon 8060S and Qwen4-35B-A3B Q4_K_M settings as the [two-slot experiment](#m12-prefill-slicing). Each configuration runs in its own process with one resident model. Each uses four-layer Prefill slices, 2,048-token chunks, a Decode burst of two, 16-token pages and a token budget of 32,768 plus 4,096 per additional slot. Both larger configurations in this baseline run scalar Decode in FIFO rotation, even when only two requests remain. Paired steps, speculative decoding and cross-request KV reuse were all zero.

- **Mixed arrival.** Start three or seven short prompts together. As soon as each has emitted at least eight IDs, submit the 32,253-token prompt under a separate tenant. The trigger is based on output progress so both configurations have live streams at arrival. Measure the long TTFT from its own submission.
- **Sustained backlog.** Submit four times as many short requests as slots, all at the start. The first group enters immediately. Three groups wait in FIFO order and replenish individual slots as soon as capacity opens. Group labels describe submission order. There is no drain or barrier between groups. Tenant IDs follow the column within each group. Seeds rotate across columns each group. Queue delay includes the time before the first dispatch, and TTFT includes that delay.
- **Controls.** A separate process generated [nine single-request references](../benchmarks/results/2026-12-15/m12/multi/controls.json) without paging. Short prompts have 2,113 IDs and seeds 201–208. The long prompt has seed 113. Each generates 128 greedy IDs with EOS ignored. This exercises sparse QSA on every Decode step.

At each capacity, run a full mixed audit and a two-group refill audit before the two timed runs. The 36 concurrent audit requests matched their controls for first logits, all 132 logical Prefill tensors, 20 or 160 Prefill QSA selections, 127 full Decode logit rows, 1,270 ordered Decode QSA selections and 128 IDs each. The 60 timed requests also checked all 7,680 IDs, event order, attempts, termination and resource release. The last two groups of the timed backlog have ID checks only. This is one timed trace per workload and capacity. It measures these request schedules and does not establish a production percentile or a speedup over whole chunks.

### Reproduction

Use the overlay, model and config from the preceding section. Run the GPU jobs sequentially. The final command replays saved event times offline. Each Prefill record gives request ID, zero-based chunk offset, first layer, dispatch start and dispatch end. Times are in nanoseconds relative to the start of that run.

```bash
out=$(mktemp -d)
export PYTHONPATH="$QWEN4_OVERLAY"
uv run --locked --offline python benchmarks/m12_controls.py \
  --model "$MODEL" --config "$CONFIG" --output "$out/controls.json"
for n in 4 8; do
  uv run --locked --offline python -u benchmarks/run_m12_multi.py \
    --model "$MODEL" --config "$CONFIG" --slots "$n" --layers 4 --waves 4 \
    --controls "$out/controls.json" --output "$out/slots-$n.json"
done
uv run --locked --offline python benchmarks/report_m12_multi.py "$out"
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py tests/test_m12_multi.py
```

### Fairness and latency

The [4-slot report](../benchmarks/results/2026-12-15/m12/multi/report-4.json) and [8-slot report](../benchmarks/results/2026-12-15/m12/multi/report-8.json) include per-request metrics. Offline replay enqueues a stream after T1, checks that every later event serves the head and rotates it until completion. All 7,620 timed Decode events followed this order. The maximum number of other Decode steps between two outputs was three and seven respectively. This service-order bound excludes Prefill time.

For a common window, count tokens delivered strictly after the start through the end and compute Jain's index as the squared sum of counts divided by the number of streams times the sum of squared counts. A value of one means equal service. Use only periods when the chosen streams were all ready. Comparing final counts would guarantee a tie by construction. All interval distributions below use nearest rank across individual adjacent token pairs, never across request boundaries.

| Delayed 32K arrival | 4 slots | 8 slots |
|---|---:|---:|
| Active short streams | 3 | 7 |
| Short Decode steps per stream before long T1, from submission | 58 each | 24–25 |
| Jain's index during long Prefill | 1.00000 | 0.99980 |
| Long TTFT, s | 39.14 | 39.56 |
| Short intervals overlapping long Prefill, count | 177 | 181 |
| Short interval P50 / P95 / P99 / max, ms | 697 / 790 / 827 / 830 | 1,564 / 1,745 / 1,804 / 1,805 |
| Whole mixed run P99 without intervening Prefill, ms | 125 | 248 |
| All streams ready, from last T1 to first completion, tok/s | 33.19 | 32.99 |

The long Prefill window includes intervals crossing either boundary. At eight slots the 1,805.21 ms gap after output 45 of request `0.1` contained seven four-layer Prefill dispatches at offset 26,624 totaling 1,577.18 ms (87.4%). At four slots the analogous worst gap contained three dispatches totaling 735.26 of 829.59 ms. With one Decode step per intermediate yield, the same total of 174 short Decode steps was divided among more streams. Fair rotation still leaves long wall-clock gaps.

| Sustained FIFO backlog | 4 slots | 8 slots |
|---|---:|---:|
| Timed requests / adjacent token pairs | 16 / 2,032 | 32 / 4,064 |
| Elapsed, s | 98.78 | 201.69 |
| Total output including queueing and Prefill, tok/s | 20.73 | 20.31 |
| Queue P95 / TTFT P95, s | 82.74 / 85.73 | 168.19 / 171.25 |
| Full interval P50 / P95 / P99 / max, ms | 120 / 492 / 705 / 844 | 243 / 1,167 / 1,649 / 1,809 |
| Intervals containing Prefill | 306 | 687 |
| P99 without intervening Prefill, ms | 125 | 249 |
| Lowest Jain's index in the four common group windows | 0.99997 | 0.99997 |

Groups had at most one token of service skew during each common window. The backlog doubles with capacity in this experiment, so queue percentiles include the effect of doubling submitted work. Eight slots showed no aggregate throughput advantage on this scalar path. A future test can give every ready stream a Decode turn between Prefill slices and check the extra cost to long TTFT against these traces.

### Memory stability

No allocator flush, model reload or graph discard occurred between runs at a given capacity. The benchmark samples memory at outputs 1, 65 and 128 and checks the pool after each drain. The table uses GiB and includes resident weights in PyTorch totals.

| Measure | 4 slots | 8 slots |
|---|---:|---:|
| Allocated after each of four drains | 22.555 | 23.482 |
| Peak allocated in timed mixed / backlog | 23.176 / 22.968 | 24.103 / 23.894 |
| Reserved after audits → timed mixed → backlog | 24.561 → 25.873 → 25.873 | 26.479 → 27.791 → 27.791 |
| Retained slot caches / Graph segments | 4 / 80 | 8 / 160 |
| Peak assigned pages / capacity | 2,438 / 2,819 | 2,995 / 3,847 |
| Peak unused tail positions | 53 | 87 |

All 48 backlog samples at output 65 had the same allocated and reserved byte counts within their respective capacity. The allocator retained 1.3125 GiB more after the timed mixed run than after the audits, then held steady through the backlog. Device-wide VRAM usage and process RSS are recorded separately in the traces. All eight drains returned every page and every slot exactly once, cleared page tables, live handles, queues and reservations. Peak page and tail counts accumulate over the lifetime of each pool. These minute-scale tests found no ongoing allocation growth during replenishment. They do not establish stability over hours, with arbitrary cancellations or across different Graph templates.

The locked test suite passed 387 tests and skipped 19 overlay-dependent cases. The Qwen4 overlay suite passed 239 tests, including replay of both archives, a synthetic out-of-order stream, an invalid control digest, a corrupted free list and an incomplete event stream. Both suites retained two AMD SDPA experimental backend warnings. The GPU runs retained the earlier CK backend warning and reference convolution fallback.

## M12 Decode rounds and wide batches

### Scheduling options and numerical checks

The default whole-chunk policy and the optional single Decode step between four-layer slices remain available. With `slice_round=True`, each intermediate pause snapshots the attempt IDs currently ready to decode. Each can advance once before Prefill resumes. Cancellation and expiry retire the attempt from this set. New occupants cannot inherit its turn. A whole 2,048-token chunk boundary still serves the normal two-step burst. This means some output intervals can still span two Prefill dispatches.

With `wide_decode=True`, `advance_batch()` can jointly advance four or eight eligible paged requests and also supports the corresponding three- or seven-row group when one slot is unavailable. During Prefill a joint step requires the exact pending round. Ordinary chunk boundaries preserve their scalar budget. The existing two-slot joint path is independent. Unsupported shapes, smaller groups and expired heads retain scalar execution. The caller must consume every event before dispatching again.

A joint step orders the rows by physical slot for capture and restores FIFO order on delivery. Each request owns its paged KV, QSA selection, PLE history and GDN state. The existing integer projections, resident expert grouping and paged QSA run across rows. The runtime checks active bindings and recurrent addresses before replay. A partial execution failure retires every affected slot and discards all dependent captures. The retained sets are bounded by the full group and one per possible missing slot, at most five or nine groups. They consume extra GPU memory and are retained across successful completions. Each set holds 20 Graph segments.

The [earlier multi-stream controls](../benchmarks/results/2026-12-15/m12/multi/controls.json) and arrival trigger are unchanged. Every audit compares Prefill logits, 132 logical tensors, Prefill and Decode QSA selection order, 127 subsequent full-vocabulary logit rows and all 128 IDs per request. The joint audit reads logits and selections by physical row. Timed requests check all IDs and terminal events. Replay uses recorded dispatch membership to break timestamp ties in FIFO order. Fairness is measured from long submission until the first short completion or long T1, whichever comes first. The short-stream gap distribution includes intervals that overlap long Prefill. Total throughput includes Prefill and queueing.

### Reproduction

Run one job at a time, using the same model, pinned Qwen4 overlay and config as the earlier experiment. To use fresh controls, run the preceding section's control command first. Model loading and bit audits are excluded from reported timing. The two-arm runs alternate AB, BA, AB. The eight-slot session rotates the three mixed arms and alternates the two refill arms. Each arm is audited first. Refill submits two groups at the start and admits a queued request on every release.

```bash
export PYTHONPATH="$QWEN4_OVERLAY"
out=$(mktemp -d)
controls=benchmarks/results/2026-12-15/m12/multi/controls.json
for experiment in round refill; do
  uv run --locked --offline python -u benchmarks/run_m12_policy.py \
    --model "$MODEL" --config "$CONFIG" --controls "$controls" --experiment "$experiment" \
    --slots 4 --pairs 3 --output "$out/$experiment-4.json"
done
uv run --locked --offline python -u benchmarks/run_m12_policy.py \
  --model "$MODEL" --config "$CONFIG" --controls "$controls" --experiment endurance \
  --slots 8 --pairs 3 --seed 1215 --seconds 3600 --output "$out/endurance-8.json"
uv run --locked --offline python benchmarks/report_m12_policy.py --controls "$controls" \
  "$out/round-4.json" "$out/refill-4.json" "$out/endurance-8.json"
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py tests/test_m12_multi.py
```

### Delayed long prompt

The [four-slot comparison](../benchmarks/results/2026-12-15/m12/policy/round-4.report.json) and [eight-slot comparison](../benchmarks/results/2026-12-15/m12/policy/endurance-8.report.json) used Qwen4-35B-A3B Q4_K_M on one Radeon 8060S. Three or seven independent 2,113-token synthetic prompts start first. Once each has emitted at least eight tokens, a 32,253-token prompt arrives. All requests generate 128 greedy IDs with EOS ignored. There is no speculative decoding or prefix reuse. The trigger fixes progress, so the long prompt arrived at different wall times, from 20.65 to 24.80 s for eight slots. TTFT starts at that request's submission.

All arms use four-layer slices. Single serves one Decode step per intermediate pause. Round serves every ready request individually. Wide adds joint execution to Round. Values are medians of three timed trials per arm, including the first timed trial. These small samples describe the measured traces and do not establish a service guarantee.

| Slots and policy | Short interval P95 / P99 during long Prefill (ms) | Short max (ms) | Last short completes (s) | Long TTFT (s) | Total tok/s |
|---|---:|---:|---:|---:|---:|
| 4 Single | 812.71 / 832.26 | 843.58 | 55.11 | 39.72 | 8.96 |
| 4 Round | 379.42 / 585.95 | 595.14 | 45.07 | 44.10 | 9.01 |
| 8 Single | 1769.93 / 1842.44 | 1848.68 | 82.30 | 40.31 | 12.29 |
| 8 Round | 683.70 / 715.79 | 721.95 | 71.90 | 54.58 | 12.29 |
| 8 Wide | 683.49 / 701.03 | 709.91 | 66.70 | 49.96 | 13.10 |

The round accounts for most of the short-stream P99 improvement. On eight slots Wide recovered 4.63 s of long TTFT relative to Round, leaving a 9.64 s penalty relative to Single. With the round enabled all short requests finished before long T1. None finished that early with Single. The median Jain index of short-stream progress was at least 0.9998 in each arm. FIFO replay found no skipped turns. Each eight-slot mixed Wide trial ran 66 seven-row steps. Full eight-row execution was measured separately under refill.

### Continuous refill and Graph reuse

Both arms serve complete rounds. All 2N requests arrive together, with N active slots and N waiters. Each prompt has 2,113 tokens. Full overlap measures aggregate generation between the last first token and the first completion of one cohort. Four slots had two such windows per run. Eight slots had only one because the second cohort staggered too far apart. The report omits missing windows. Use total tok/s for end-to-end comparisons.

| Slots and policy | Total tok/s | Full overlap tok/s | Queue P95 (s) | TTFT P95 (s) | Median TPOT (ms) | Interval P99 / max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 4 Round | 20.39 | 33.01 | 33.13 | 37.79 | 127.74 | 330.08 / 417.91 |
| 4 Wide | 24.01 | 47.68 | 28.99 | 33.50 | 98.33 | 353.19 / 424.78 |
| 8 Round | 20.23 | 32.71 | 72.80 | 83.33 | 236.75 | 509.70 / 692.02 |
| 8 Wide | 22.29 | 52.25 | 65.68 | 75.94 | 199.03 | 438.97 / 688.00 |

The [four-slot run](../benchmarks/results/2026-12-15/m12/policy/refill-cached-4.report.json) advanced 832 of 1,016 Decode rows jointly per Wide trial (163 × 4 and 60 × 3). Eight slots advanced 800 of 2,032 rows jointly (58 × 8 and 48 × 7). End-to-end gains were 17.8% and 10.2%. Four-slot P99 rose 7.0% even though queueing fell. Eight-slot P99 fell 13.9%. The highest aggregate full-overlap rate, 52.25 tok/s, applies only to the shared window.

The [initial four-slot prototype](../benchmarks/results/2026-12-15/m12/policy/refill-4.report.json) at `de0da5e` retained one capture per width. Changing the missing slot triggered four new captures per timed Wide run. Its median maximum gap reached 698.58 ms against 421.77 ms for its own scalar control. The repeat used a separate process with the bounded physical-slot cache. After the audit warmed four groups, the timed runs added one, zero and zero captures. Their maximum gaps were 690.45, 424.78 and 424.07 ms. Cold groups still have a first-use cost. All 15 eight-slot timed runs reused the audited groups without further captures.

### Eight-slot recovery and memory

The [raw session](../benchmarks/results/2026-12-15/m12/policy/endurance-8.json) and [report](../benchmarks/results/2026-12-15/m12/policy/endurance-8.report.json) cover one model load. The five audits checked 56 requests bit for bit against the independent controls. The 15 timed runs verified 21,504 output IDs across 168 requests. They supplied 1,314.33 s of work. Another 2,318.60 s came from 27 interruption cycles with 16 requests each. The 3,632.92 s total excludes audits and idle time. The engine drained between cycles, so the hour covers repeated load and recovery with the same allocator. It does not measure an uninterrupted hour at saturation.

Seed 1215 shuffled cancellation, forced deadline expiry and an application exception after a real eight-row step, nine of each. Each cycle also rejected one additional request at capacity. The exception path retired all eight affected requests. Across 90 interrupted and 342 completed requests, 47,484 emitted IDs including partial prefixes matched the controls. No device reset was simulated. All 47 drains returned all 3,847 pages, cleared page tables and left zero live handles, state slots, reservations and queued requests.

After each timed run the allocator held 25,233,123,840 allocated bytes and 30,633,099,264 reserved bytes. Recovery initially raised the allocation at equal Graph count. The first two post-exception drains at 220 segments held 25,398,929,920 and 25,442,970,112 allocated bytes. The final seven at 220 segments all held 25,478,621,696 allocated and 28,535,947,264 reserved bytes. From cycle eight onward, drains with equal segment counts had identical allocated and reserved bytes. Up to eight of nine possible wide groups were retained. Peak allocated and reserved memory across the session reached 24.162 and 28.531 GiB. This observation is limited to the recorded inputs, occupancy and recovery patterns.

The locked suite passed 409 tests and skipped 19 cases requiring the Qwen4 overlay. The overlay suite passed 261 tests. Both emitted two AMD experimental SDPA warnings. Model runs retained the CK warning and reference convolution fallback. The offline tests replay all [four policy archives](../benchmarks/results/2026-12-15/m12/policy/) and reject missing audit rows, incomplete trials and leaked reservations. Fixed wall-clock arrivals, 16 slots, hardware utilization and bandwidth remain open.

## M12 fixed arrivals and APU telemetry

### Replay protocol

This comparison changes only `wide_decode` within each slot count. Round and Wide both use four-layer Prefill slices, `slice_round=True`, 2,048-token chunks, a waiting capacity of eight, greedy generation ignoring EOS, and no speculation or cross-request prefix reuse. Each slot count runs in a fresh process with one resident Radeon 8060S model. First audit each arm against independent nonpaged controls. Then run Round/Wide, Wide/Round, Round/Wide. Audit overhead changes wall-clock scheduling and is excluded from timed results. Every timed request checks ID order, length and termination. The report verifies per-request output digests, replays FIFO order and checks every drain.

- **Late document.** Start three or seven distinct 2,113-token requests at zero. Offer the 32,253-token document at 9 s with four slots and 26 s with eight. Generate 128 IDs each. Each arrival offset is fixed across its A/B pair. The two slot counts carry different loads here.
- **Burst.** Use the same ten requests and four tenants for both capacities. Four arrive at zero and four at 1.5 s. They share the first 2,048 synthetic IDs and have independent suffixes, totalling 2,113–3,583 input tokens. A 1,024-token request and a 4,096-token request arrive together at 12 s. Outputs range from 64 to 192 IDs, totalling 1,248. Every request executes its full prompt. These synthetic traces measure system behavior and numerical consistency.

The owner submits all due requests in order between dispatches and sleeps only if idle. Arrival times are relative to each trial's monotonic start. Queue time includes the delay from scheduled arrival to actual submission plus waiting for first dispatch. TTFT and completion likewise start at scheduled arrival. The trace records all three timestamps. A long GPU dispatch can delay submission. This protocol measures in-process latency without network transport. Percentiles use nearest ranks, then medians across trials. In these small request groups TTFT P95 and P99 both select the slowest request. Inter-token percentiles pool the actual adjacent output intervals within a trial.

### How bandwidth was measured

An independent parent reads the GPU's [Linux 7.0 gpu_metrics v3.0 fields](https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/amd/include/kgd_pp_interface.h#L1623-L1705) with a 40 ms sleep between reads. The collector records the read duration, completion time on the same monotonic clock as the runner, filtered GFX activity, DRAM read and write rates, and filter time constant. All rates use decimal GB/s. These counters include other work on the APU, including the CPU and display. GFX activity measures busy time and cannot establish compute occupancy. The firmware smooths over one second, so intervals of individual kernels and Prefill slices cannot be resolved. The report integrates linearly interpolated samples over complete runs and longer windows. The Decode tail begins three seconds after the last Prefill dispatch and can include declining concurrency. The main measurements retain background traffic.

On this machine the two unsigned 16-bit MB/s fields wrapped repeatedly during streaming transfers. The reader starts at an idle bookend, reconstructs each channel separately by the closest 65,536 MB/s branch and checks the final idle bookend. It rejects implausible values and ambiguous gaps, assuming a one-second exponential filter and a conservative 300 GB/s input bound for this device. The CSV keeps raw fields so that this assumption can be revisited. The reconstruction is specific to this machine and firmware.

The [calibration](../benchmarks/results/2026-12-15/m12/arrival/calibration.report.json) uses 512 MiB FP32 arrays with synchronized groups of 25 operations. Compare known logical bytes per elapsed second against the filtered traffic after five seconds of each seven-second run, subtracting the preceding two-second idle mean. Reduction reads one array, negation reads one and writes one, addition reads two and writes one, and clearing writes one. These are empirical streaming rates for comparison, without a claim about peak theoretical bandwidth.

| Operation | Logical GB/s | Reconstructed GB/s above idle | Difference |
|---|---:|---:|---:|
| Reduction | 225.59 | 227.76 | +0.97% |
| Negation | 225.70 | 224.36 | −0.59% |
| Addition | 225.10 | 223.31 | −0.79% |
| Clear | 229.70 | 228.36 | −0.59% |

### Reproduction

Use the pinned model and overlay from the previous section. Run the following commands sequentially on an otherwise idle machine with one compatible APU. Use the archived base controls or regenerate them with `m12_controls.py`. Separate model processes produce the additional controls and each slot-count trace. Files in the output directory include the raw time series and the report for every experiment.

```bash
export PYTHONPATH="$QWEN4_OVERLAY"
out=$(mktemp -d)
controls=benchmarks/results/2026-12-15/m12/multi/controls.json
uv run --locked --offline python benchmarks/m12_arrivals.py \
  --model "$MODEL" --config "$CONFIG" --output "$out/extra.json"
uv run --locked --offline python benchmarks/m12_meter.py --output "$out/calibration.csv" -- \
  benchmarks/m12_meter.py --calibrate --output "$out/calibration.json"
uv run --locked --offline python benchmarks/report_m12_meter.py "$out/calibration.json"
for n in 4 8; do
  uv run --locked --offline python benchmarks/m12_meter.py --output "$out/slots-$n.csv" -- \
    benchmarks/run_m12_arrivals.py --slots "$n" --pairs 3 --model "$MODEL" --config "$CONFIG" \
    --controls "$controls" --extra "$out/extra.json" --output "$out/slots-$n.json"
done
uv run --locked --offline python benchmarks/report_m12_arrivals.py --controls "$controls" \
  "$out/slots-4.json" "$out/slots-8.json"
```

### Fixed-arrival results

See the [four-slot report](../benchmarks/results/2026-12-15/m12/arrival/slots-4.report.json), [eight-slot report](../benchmarks/results/2026-12-15/m12/arrival/slots-8.report.json) and [raw records](../benchmarks/results/2026-12-15/m12/arrival/). Each table cell is the median of three timed runs. Components are aggregated independently. The archived base environment describes the original 128-output controls. The additional controls bind the exact token sequence and output limit in each recipe digest. Individual trial limits are stored in `limits`.

**Identical burst.** The same 1,248 outputs include 1,238 Decode rows and ten first tokens. The dispatch durations measure host wall time in the single owner thread. They include GPU execution, synchronization, scheduling inside the dispatch and any new Graph captures.

| Slots and policy | Total tok/s | Prefill / Decode (s) | Queue / TTFT P95 (s) | TPOT P50 (ms) | Interval P95 / P99 (ms) | Joint rows |
|---|---:|---:|---:|---:|---:|---:|
| 4 Round | 18.33 | 29.71 / 38.29 | 44.48 / 50.59 | 155.84 | 301.55 / 388.32 | 0 |
| 4 Wide | 20.92 | 29.68 / 29.90 | 36.07 / 42.16 | 132.68 | 299.13 / 377.37 | 888 |
| 8 Round | 18.28 | 29.83 / 38.35 | 39.80 / 47.82 | 248.64 | 422.27 / 479.55 | 0 |
| 8 Wide | 19.83 | 30.65 / 32.21 | 34.34 / 42.43 | 206.14 | 421.35 / 578.16 | 590 |

Round took almost the same time at both capacities. Wide increased throughput by 14.1% at four slots and 8.5% at eight. Joint steps took 21.05 and 19.69 ms per row respectively. Coverage fell from 71.7% to 47.7%. At eight slots, 571 of the 648 scalar rows ran with fewer than seven ready streams, 75 with sufficient width but a 1,024-token stream in the group, and two in other conditions. At four slots those counts were 123, 213 and 14. This is an observed classification, with insufficient width checked first. Eight slots spent 20.59 s on scalar steps versus 11.35 s for four. This explains the scaling loss on this trace despite the higher per-row efficiency of eight-slot joint dispatches. The maximum submission delay per run had a median of 661 ms at four slots and 721 ms at eight for Wide. The 1.5 s arrival falls inside a long initial Prefill dispatch.

For eight-slot Wide, the first two burst trials each captured one new slot group. Their longest gaps included seven-row dispatches of 646 and 627 ms. With no new capture in trial three, the maximum gap fell from over a second to 709 ms. P99 still reached 535 ms, spanning two Prefill turns, four scalar steps and a joint step. The first two trials' actual P99 intervals spanned one Prefill turn and eight scalar steps each. In the reports, `gaps` lists each interval's contributing dispatch widths and milliseconds. Width zero denotes Prefill. Prewarming alone cannot address all of this tail latency.

**Late document.** All short streams were ready at the planned arrival in every timed trial. Short P99 includes intervals intersecting the planned arrival through document T1. The short-stream Jain index uses the common interval ending at the earliest short completion or document T1. Its median exceeded 0.9999 in every arm.

| Slots and policy | Total tok/s | Long TTFT (s) | Last short completes (s) | Short interval P95 / P99 (ms) |
|---|---:|---:|---:|---:|
| 4 Round | 8.66 | 46.21 | 47.29 | 395.26 / 605.90 |
| 4 Wide | 9.10 | 43.34 | 42.73 | 396.24 / 637.63 |
| 8 Round | 12.41 | 52.58 | 69.78 | 659.46 / 705.83 |
| 8 Wide | 13.23 | 47.50 | 62.67 | 672.32 / 687.05 |

Wide reduced long TTFT at both capacities. The four-slot short P99 rose 5.2%. Each of the 12 timed short P99 intervals spanned two Prefill dispatches, accounting for roughly 0.48–0.51 s per interval. Comparing different slot counts here also changes the number of short streams.

### Utilization and bandwidth interpretation

| Workload | Policy | GFX busy (%) | Read / write (GB/s) | Total (GB/s) | GB per output including Prefill |
|---|---|---:|---:|---:|---:|
| Burst 4 | Round | 96.83 | 81.77 / 17.99 | 99.92 | 5.43 |
| Burst 4 | Wide | 96.68 | 64.45 / 20.34 | 84.77 | 4.05 |
| Burst 8 | Round | 96.90 | 81.13 / 17.39 | 98.51 | 5.39 |
| Burst 8 | Wide | 96.54 | 66.80 / 19.30 | 86.25 | 4.33 |
| Late 4 | Round | 97.20 | 65.32 / 27.67 | 92.99 | 10.74 |
| Late 4 | Wide | 97.11 | 59.41 / 28.82 | 88.23 | 9.70 |
| Late 8 | Round | 97.17 | 71.90 / 23.67 | 95.41 | 7.69 |
| Late 8 | Wide | 97.11 | 62.72 / 25.03 | 87.78 | 6.66 |

Across the two sessions, 25,000 and 30,285 usable samples had maximum inter-sample gaps of 143 and 169 ms. Final idle means were 3.81 and 1.61 GB/s. Whole-run means of 85–100 GB/s were about 38–44% of the measured streaming reference. The burst's final Decode-only windows averaged 110–112 GB/s. These observations give no evidence of sustained whole-device bandwidth saturation. They cannot exclude short saturation, poor access locality, synchronization or a compute bottleneck in a specific kernel. Joint execution reduced total traffic per output alongside higher throughput. This result supports testing smaller eligible groups when only a subset is ready. Any such change needs bounded Graph storage, FIFO validation and the same independent numerical gate.

Across eight audits 64 request comparisons passed bitwise. The 24 timed runs verified 24,192 IDs on 192 requests. All 32 drains returned every page and cleared active state. Peak assigned pages were 2,024 at both capacities, out of 2,819 and 3,847. Peak tail waste was 50 and 81 token positions. The largest median allocated peaks were 23.54 and 24.36 GiB. No 16-slot configuration was tested.

The locked suite passed 416 tests with 19 overlay-dependent skips. With the Qwen4 overlay, the Qwen4, M9 baseline and M12 suites passed 268 tests. Both runs reported two AMD experimental SDPA warnings. The full model runs retained the CK warning and reference convolution fallback.

## M12 adaptive Decode and chunk boundaries

### What changes

The same fixed-arrival workloads, independent controls, model, page budgets, four-layer slicing, telemetry and greedy policies from the previous section are used. Each slot count has its own process. All three arms keep `slice_round=True` and `stable_slots=True`. The original engine defaults are unchanged.

| Arm | Eligible Decode group | When more Prefill is queued after a whole chunk |
|---|---|---|
| Wide | All slots or all but one | Up to two scalar rows |
| Adaptive | Longest compatible FIFO prefix of at least two, up to configured capacity | Up to two scalar rows |
| Boundary | Same as Adaptive | Each ready attempt gets one turn |

Adaptive execution stops at an incompatible row, an expired deadline or a request already served in the current round. It never skips a head. Successful events return in FIFO order and only selected attempts leave the pending set. A failed group retires the selected rows and invalidates their dependent captures. The suffix remains queued. At a chunk boundary the snapshot is taken after delivering any newly ready first token. The benchmark checks the dispatch history between each pair of consecutive outputs.

Graph replay retains the sorted physical-slot key, cache identity and recurrent address checks. An LRU limit of 24 joint groups bounds the 247 possible subsets of sizes 2–8 on eight slots. Each group owns 20 segments in this model. The cap applies to groups, not allocator bytes. When the runtime becomes idle, stable assignment makes the next admissions start at slot zero. This affects neither page order nor live state. Continuous replacement without a drain can still generate unseen combinations. The implementation adds no new numerical kernel.

### Reproduction

After creating the controls and calibration in the preceding section, keep that directory as `base`. Each arm is audited before timing. The three timed repetitions rotate Boundary/Wide/Adaptive, Wide/Adaptive/Boundary and Adaptive/Boundary/Wide. Each arm occupies each position once per scenario. Model load and audits are excluded. First use of an unseen group during timing is included. Throughput includes Prefill and scheduled arrival delays. Values below use medians of the three trials.

```bash
base=benchmarks/results/2026-12-15/m12/arrival
controls=benchmarks/results/2026-12-15/m12/multi/controls.json
export PYTHONPATH="$QWEN4_OVERLAY"
out=$(mktemp -d)
for n in 8 4; do
  uv run --locked --offline python benchmarks/m12_meter.py --output "$out/slots-$n.csv" -- \
    benchmarks/run_m12_arrivals.py --adaptive --slots "$n" --pairs 3 \
    --model "$MODEL" --config "$CONFIG" --controls "$controls" --extra "$base/extra.json" \
    --output "$out/slots-$n.json"
done
uv run --locked --offline python benchmarks/report_m12_arrivals.py --controls "$controls" \
  --arrival-dir "$base" "$out/slots-8.json" "$out/slots-4.json"
env -u PYTHONPATH uv run --locked --offline pytest -q -rs
uv run --locked --offline pytest -q -rs tests/test_qwen4*.py tests/test_m9_baseline.py tests/test_m12*.py
```

### Measured results

The [four-slot report](../benchmarks/results/2026-12-15/m12/adaptive/slots-4.report.json), [eight-slot report](../benchmarks/results/2026-12-15/m12/adaptive/slots-8.report.json) and [raw traces and APU samples](../benchmarks/results/2026-12-15/m12/adaptive/) use the controls from the fixed-arrival comparison. Compare against Wide **in the same process**. The earlier Wide experiment used different slot allocation and had cold captures in timed runs.

**Ten-request burst.** Both capacities replayed the same arrivals and produced 1,248 IDs, including ten first tokens. Joint coverage counts Decode rows only. Time in scalar and joint dispatches includes host work. The APU bandwidth column includes background traffic.

| Slots and arm | Total tok/s | Joint rows / 1,238 | Scalar / joint seconds | Interval P99 (ms) | GFX busy (%) | DRAM GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 4 Wide | 20.88 | 888 | 11.22 / 18.74 | 384.64 | 96.79 | 84.02 |
| 4 Adaptive | 21.27 | 1,065 | 5.90 / 22.94 | 378.62 | 96.76 | 81.05 |
| 4 Boundary | 21.38 | 1,103 | 4.74 / 23.77 | 362.32 | 96.69 | 80.76 |
| 8 Wide | 20.32 | 590 | 20.37 / 11.15 | 527.68 | 96.89 | 86.48 |
| 8 Adaptive | 21.94 | 1,056 | 6.23 / 20.77 | 456.86 | 96.78 | 77.27 |
| 8 Boundary | 22.05 | 1,083 | 5.42 / 21.23 | 432.58 | 96.73 | 76.46 |

At eight slots, Adaptive supplied most of the throughput gain. Boundary increased coverage from Wide's 47.7% to 87.5%, raised throughput 8.5% and reduced interval P99 by 18.0%. Estimated whole-APU traffic per output fell from 4.25 to 3.47 GB. Prefill still occupied about 30 of 57 seconds. At four slots the throughput gain was 2.4%. Boundary's worst interval fell from 593 to 402 ms at four slots and from 710 to 469 ms at eight.

**Delayed 32K arrival.** The three or seven short streams were all generating at their respective 9 or 26 second trigger. The last column counts all adjacent output intervals crossing more than one Prefill dispatch per trial, reported as a median.

| Slots and arm | Total tok/s | Long TTFT (s) | Last short completion (s) | Competing short P99 (ms) | Multiple Prefill turns |
|---|---:|---:|---:|---:|---:|
| 4 Wide | 9.35 | 42.02 | 41.84 | 622.69 | 9 |
| 4 Adaptive | 9.32 | 42.00 | 41.37 | 624.75 | 9 |
| 4 Boundary | 9.38 | 41.68 | 40.34 | 357.59 | 0 |
| 8 Wide | 13.24 | 47.42 | 62.60 | 685.52 | 40 |
| 8 Adaptive | 13.90 | 43.77 | 55.70 | 689.74 | 31 |
| 8 Boundary | 13.96 | 43.44 | 54.71 | 431.33 | 0 |

Adaptive alone left the long-prompt competition P99 slightly higher at both capacities. Extending the round to whole chunks eliminated every observed double Prefill wait in both workloads across all 12 timed Boundary runs. Short-stream competition P99 fell 42.6% at four slots and 37.1% at eight relative to Wide. The eight-slot document reached T1 3.98 s sooner. Four-slot TTFT varied, with Boundary 0.83 s slower than Wide on the third trial. The small four-slot median TTFT difference is inconclusive. Each timed Boundary competition window had a short-stream Jain index of 1.0. These fixed traces do not establish a latency bound for arbitrary arrivals.

### Graph accounting and correctness

The first Adaptive burst audit captured eight groups at four slots and 15 at eight. The 8-slot first audit had a 1.77 s P99 including audit overhead and initial captures. Later arms shared the warm cache. Across all audits the runtime retained 9 and 22 groups respectively. None of the 36 timed runs added or evicted a group. Offline replay of each ordered slot tuple reproduced every capture and eviction. Replaying the recorded execution order with the previous last-released-first allocation **simulates** one timed miss at four slots and 118 at eight. This counterfactual keeps dispatches fixed and cannot predict actual timing with those misses. No cold-start latency improvement is claimed.

Each capacity had identical allocated and reserved byte counts across its 18 timed drains. Four slots held 24,569,653,760 allocated and 30,532,435,968 reserved bytes. Eight held 25,509,931,520 and 35,137,781,760 bytes. The eight-slot reserved footprint reached 32.73 GiB with the additional groups. This is a shared warmed footprint across arms. The prior hour-long fault test used a different scheduling policy. New CPU tests cover failed prefixes, deadlines, suffix survival, eviction and invalidation. A long run with continuously changing group membership remains open.

All 96 audited requests passed the independent bit comparison. All eligible widths from two through eight were exercised. The 288 timed requests matched all 36,288 expected IDs. All 48 drains passed page, reservation, slot, handle and queue checks. The locked suite passed 431 tests with 21 overlay-dependent skips. The overlay suite passed 285 tests, with two AMD experimental SDPA warnings in each suite. Model runs retained the existing CK warning and reference convolution fallback.

## M12 continuous adaptive Decode

### Reproduction and measurement

Use the [Qwen4 controls and overlay](#m12-fixed-arrivals-and-apu-telemetry) from the Radeon 8060S runs. Each invocation loads Qwen4-35B-A3B Q4_K_M in a fresh process. All arms use the Boundary policy above, eight active slots, eight waiting positions, a 61,440-token budget and no prefix reuse. The context limit is 32,768. The closed-loop trace repeats 46 requests from four tenants with 1,024–4,096 prompt IDs and 64–192 outputs. It includes shared-prefix forks and short scalar streams. The earlier delayed 32K experiment measures a different workload.

```bash
set -e
export PYTHONPATH="$QWEN4_OVERLAY"
base=benchmarks/results/2026-12-15/m12
controls="$base/multi/controls.json"
extra="$base/arrival/extra.json"
out=$(mktemp -d)
run_continuous() {
  local name=$1
  shift
  uv run --locked --offline python -u benchmarks/run_m12_continuous.py \
    --model "$MODEL" --config "$CONFIG" --controls "$controls" --extra "$extra" \
    --output "$out/$name.json" "$@"
}
run_continuous lru-audit --audit
run_continuous reuse-audit --audit --reuse-graph-warmup
run_continuous fault-audit --audit --faults --reuse-graph-warmup
for trial in lru-1 reuse-1 reuse-2 lru-2 lru-3 reuse-3; do
  case "$trial" in
    reuse-*) run_continuous "$trial" --reuse-graph-warmup ;;
    *) run_continuous "$trial" ;;
  esac
done
run_continuous hour --seconds 3600 --faults --reuse-graph-warmup
env -u PYTHONPATH uv run --locked --offline python benchmarks/report_m12_continuous.py \
  --controls "$controls" --extra "$extra" --compare "$out" \
  "$out"/{lru,reuse,fault}-audit.json "$out"/{lru,reuse}-{1,2,3}.json "$out/hour.json"
```

The timer starts before the initial submissions, after model loading. Each retirement triggers immediate replacement until the final submission for a 48-request run or the first dispatch boundary at or after the requested duration. Then the engine drains. End-to-end throughput includes Prefill, cold captures, queue maintenance and the drain. Saturated throughput stops at the cutoff. Both count emitted IDs, including first tokens and any prefixes delivered before an interruption. TTFT includes waiting and uses completed requests only. Inter-token intervals use adjacent emissions of each request. An interval includes a capture if any joint capture occurs after its previous event and through its current event. Cold seconds sum the entire successful joint dispatches with a capture, including execution and host synchronization.

The reporter replays admission, physical slot ownership, Decode FIFO order, LRU eviction, fault invalidation and output digests against both control files. It matches both clean audits and all six timed runs on arrivals, terminal reasons, outputs and every dispatch field except timestamps. Each raw record contains start and end in ns, operation, ordered request numbers, physical slots, emitted count, new captures, evictions, retained groups and active count before dispatch. Memory samples follow retirements and any immediate replacements.

### Correctness and recovery

The [baseline](../benchmarks/results/2026-12-15/m12/continuous/lru-audit.report.json) and [warmup reuse](../benchmarks/results/2026-12-15/m12/continuous/reuse-audit.report.json) audits each verified 48 completions including 5,202 joint Decode rows. For completed requests the audit checks first logits, logical Prefill state, ordered QSA selections, subsequent logits and output IDs against independent nonpaged controls. Each trace exercised 62 physical combinations across widths 2–8. The 24-group LRU recorded 67 captures, 43 evictions, five recaptures after eviction and 60 subsequent hits on recaptured groups. The candidate skipped repeated warmup for 60 captures. It retains per-group capture, state snapshots, rollback and replay.

The initial fault pilot failed its coverage gate and is excluded. The revised collector requires a surviving FIFO suffix only for the injected joint exception. Cancellation and deadline expiry target a live Decode head independently. The [fault audit](../benchmarks/results/2026-12-15/m12/continuous/fault-audit.json) raised after executing six selected rows and before publishing events. It invalidated nine dependent groups. Request 8 stayed queued and requests 10–15 replaced the failed rows. One later cancellation and one timeout left 40 completed requests, all bit-exact. All 5,476 emitted IDs matched, including interrupted prefixes. Interrupted requests have no full-state audit. These faults exercise application-level recovery and exclude GPU resets.

### Three cold-start pairs

All 288 timed requests matched all 35,328 expected IDs. Each run completed 32 requests under sustained admission and drained 16. The [paired summary](../benchmarks/results/2026-12-15/m12/continuous/comparison.json) reports the median of each metric over three fresh processes per arm, with percentage changes relative to the LRU median. The LRU policy and limit were identical. Only the warmup policy changed.

| Metric | Original warmup | Reuse by width | Change |
|---|---:|---:|---:|
| End-to-end tok/s | 20.13 | 21.16 | +5.1% |
| Saturated tok/s | 18.35 | 19.25 | +4.9% |
| Dispatches with new captures, total s | 31.90 | 17.39 | −45.5% |
| Warm joint dispatch P50, ms | 108.91 | 108.73 | −0.2% |
| Output interval P95, ms | 594.43 | 442.73 | −25.5% |
| Output interval P99, ms | 913.78 | 788.19 | −13.7% |
| Interval P99 with a capture, ms | 1,727.34 | 1,497.07 | −13.3% |
| Interval P99 without a capture, ms | 619.30 | 619.65 | +0.1% |
| Longest interval, ms | 2,010.12 | 2,039.83 | +1.5% |
| TTFT P95, s | 97.93 | 95.10 | −2.9% |

Each trial improved throughput, P95 and P99 relative to its pair. TTFT P95 and the maximum interval moved in both directions. Peak allocator reservations were within 2 MiB across arms. Each run had 373 intervals containing a capture. Five of six worst intervals contained a 1.95–2.01 s Prefill dispatch and no new joint capture. The recorded wall time cannot isolate the source of that Prefill cost. Warmup reuse remains opt-in.

FIFO replay found at most seven intervening Decode rows. Two of 5,840 intervals per clean run crossed two Prefill turns. In records 1052–1054 the last queued Prefill finished, a partial Decode group released a slot and the replacement started Prefill while the suffix was still ready. The round snapshot currently requires another queued Prefill at the previous boundary. This case warrants a separate scheduling comparison.

### One hour without a drain

The [raw trace](../benchmarks/results/2026-12-15/m12/continuous/hour.json) and [report](../benchmarks/results/2026-12-15/m12/continuous/hour.report.json) use the run start date. The test ended on 2026-12-16 local time. One process maintained 8 active and 8 waiting requests for 3,600.09 s, then drained the final 16 in 55.32 s. During saturation it emitted 71,875 IDs at 19.96 tok/s with interval P95/P99 of 411/606 ms. The full run emitted 73,373 IDs at 20.07 tok/s. Every emitted ID matched the independent control prefix. The timed run did not hash intermediate states. Including queueing, completed requests had TTFT P95 of 74.82 s. The forced interruptions change the mix and work per request, so compare performance using the clean pairs above.

Of 732 admitted requests, 495 completed, 31 were cancelled, 31 expired and 175 were in the 31 injected failing prefixes. All 94 overflow probes were rejected. Of 39 suffix requests, 28 completed and 11 were later cancelled. Of 175 immediate replacements, 155 completed, 11 were later cancelled and nine expired. No unplanned retirement occurred. At most seven Decode rows intervened between emissions. Four intervals crossed two Prefill turns. The longest interval of 2.02 s included 1.95 s in Prefill.

The workload used 227 distinct slot combinations. The engine captured 895 groups, reused warmup 676 times, evicted 196 groups and invalidated 675 on failure, leaving 24. After 144 recaptures of evicted groups, replay found 2,207 subsequent hits. The table compares retirement samples with eight active, eight waiting and exactly 24 retained groups. Each memory column is a median in GiB. Device usage includes other processes.

| Minutes | Samples | Allocated | Reserved | Device used | Process RSS |
|---|---:|---:|---:|---:|---:|
| 0–15 | 34 | 23.781 | 32.07 | 36.99 | 21.13 |
| 15–30 | 27 | 23.775 | 31.91 | 36.23 | 20.67 |
| 30–45 | 21 | 23.785 | 32.08 | 36.59 | 20.56 |
| 45–60 | 26 | 23.783 | 31.80 | 36.34 | 20.35 |

There was no sustained increase across these windows. Peak PyTorch allocations and reservations reached 24.20 and 32.97 GiB. After drain the allocator retained 31.78 GiB with the model, arena and Graphs still resident. All ten runs returned all 3,847 pages and cleared request slots, handles, reservations, waiting queues and page tables. Peak live KV use in the hour was 1,483 pages. This evidence is limited to one GPU, the tested request distribution and application-level faults. Sixteen active slots remain deferred.

The locked suite passed 438 tests with 22 overlay-dependent skips. With the Qwen4 overlay, the Qwen4, M9 baseline and M12 suites passed 293 tests. Each suite reported two experimental AMD SDPA warnings. The model runs retained the existing CK warning and reference convolution fallback.

## M12 PLE page prefetch and refill ordering

### Two independent changes

**Refill.** With four-layer slicing, `slice_round` and `chunk_round`, the old scheduler took a snapshot at the end of a chunk only if more Prefill was already queued. A partial Decode group could free a slot, admit another Prefill and consume the burst budget before the remaining rows got their turn. The scheduler now records the ready attempt IDs immediately after the chunk, including any new T1. Completion, cancellation, expiry and failure remove attempts from this set. Replacements cannot inherit a previous attempt's turn.

Compare zero-based dispatches 1052–1057 in the [old trace](../benchmarks/results/2026-12-15/m12/continuous/reuse-audit.json) and [new trace](../benchmarks/results/2026-12-16/m12/round-audit.json). After the five-row group, requests 23, 22 and 24 now get a turn before request 25 starts Prefill. The old clean trace had two intervals that crossed two Prefill turns. The two new clean audits had zero. A CPU test also replays the previous 732-request workload and fault seed with synthetic logits and ten turns per sliced chunk. Against the old scheduler at `81b39f6` it reproduced all four double waits in the prior hour. With the new scheduler it saw none. Dispatch membership and the number of failed rows may change with ordering. This is a scheduling check. The new GPU tests below use 48-request traces.

**PLE.** The second chunk can spend most of its first four-layer turn fetching the layer-2 n-gram table. The slow request changes with file-page residency. A separate pair of bit audits times `GGUFWeights.gather` on the submission thread and counts major faults and input blocks using `getrusage(RUSAGE_THREAD)`. The wall time includes index materialization, mapped reads and device submissions. It does not measure GPU kernel duration. During the [baseline audit](../benchmarks/results/2026-12-16/m12/round-audit.report.json), dispatch 228 took 3,976 ms. The gather occupied 3,732 ms of wall time, 595 ms of thread CPU and incurred 22,412 major faults. The [prefetch audit](../benchmarks/results/2026-12-16/m12/hint-audit.json) measured 161 ms and zero major faults in that same gather.

The optional path issues `MADV_WILLNEED` for the pages covered by the current sorted, unique PLE IDs, including rows that span pages and the final partial file page. It suppresses duplicate page hints within a gather. The usual read-only row views, inverse permutation and dequantization perform the actual read. Unsupported or rejected advice falls back to ordinary mapped reads. There is no new persistent page buffer or worker holding a request lease.

Across the 80 gathers with Decode waiting, wall time fell from 20.52 to 4.67 s, thread CPU changed from 4.47 to 4.65 s and major faults fell from 133,185 to zero. Input blocks fell from 21,698,016 to 3,335,352. Zero major faults can still involve storage I/O. The seven immediate repeats of the initial shared 2,048-token prefix cost a median 51.8 ms without hints and 78.7 ms with hints. The option defaults to off. These are observations on this host with its normal OS file cache. The test never flushes the system cache.

### Reproduction

Use the same overlay, model, hardware and [controls](#m12-continuous-adaptive-decode) as the continuous runs. The following commands keep the corrected scheduler and warmup reuse enabled throughout. Three pairs alternate the order of independent processes. Only the first two bit audits time individual gathers. All other timing comes from the ordinary dispatch records.

```bash
set -e
export PYTHONPATH="$QWEN4_OVERLAY"
base=benchmarks/results/2026-12-15/m12
controls="$base/multi/controls.json"
extra="$base/arrival/extra.json"
out=$(mktemp -d)
run_tail_trial() {
  local name=$1
  shift
  uv run --locked --offline python -u benchmarks/run_m12_continuous.py \
    --model "$MODEL" --config "$CONFIG" --controls "$controls" --extra "$extra" \
    --reuse-graph-warmup --output "$out/$name.json" "$@"
}
run_tail_trial round-audit --audit --trace-ple
run_tail_trial hint-audit --audit --trace-ple --prefetch-ple
run_tail_trial hint-fault --audit --faults --prefetch-ple
for trial in round-1 hint-1 hint-2 round-2 round-3 hint-3; do
  case "$trial" in
    hint-*) run_tail_trial "$trial" --prefetch-ple ;;
    *) run_tail_trial "$trial" ;;
  esac
done
env -u PYTHONPATH uv run --locked --offline python benchmarks/report_m12_continuous.py \
  --controls "$controls" --extra "$extra" --compare "$out" --ple \
  "$out"/{round,hint}-audit.json "$out/hint-fault.json" "$out"/{round,hint}-{1,2,3}.json
```

### Normal file cache

The [six fresh-process timings](../benchmarks/results/2026-12-16/m12/comparison.json) include all 48 requests per run. Each row gives the median of three runs. Competing Prefill times cover dispatches starting with at least one request ready for Decode. The maximum interval is the median of the three individual maxima. The reporter checks identical scheduling, Graph captures, outputs and retirement across the timed and bit-audited arms.

| Metric | Corrected rounds | Corrected rounds with hints | Change |
|---|---:|---:|---:|
| End-to-end tok/s | 21.83 | 22.24 | +1.8% |
| Saturated tok/s | 20.01 | 20.56 | +2.7% |
| Longest competing Prefill, ms | 1,883 | 367 | −80.5% |
| Competing Prefill P99, ms | 684 | 336 | −50.9% |
| Interval P95, ms | 414 | 435 | +5.1% |
| Interval P99, ms | 816 | 628 | −23.0% |
| Longest interval, ms | 2,030 | 964 | −52.5% |
| TTFT P95, s | 88.86 | 82.20 | −7.5% |

The baseline's longest competing Prefill took 316, 1,883 and 1,997 ms. With hints it took 365, 367 and 395 ms. In the first pair the baseline had higher throughput and lower P99. Interval P95 increased in all three pairs. Peak PyTorch reservations were identical across arms. In the first two hinted trials the longest interval included 780 and 843 ms respectively in a joint Decode dispatch with a new capture. The third included an 832 ms scalar Decode and no Prefill. The trace cannot isolate the source of that scalar delay.

### Controlled cold reads

To reduce cross-trial file-cache effects, the [cold benchmark](../benchmarks/run_m12_cold_ple.py) uses one loaded model with a fresh runtime for each 24-request trial. It copies only the 11,520,258,048 PLE bytes to an unlinked temporary file on the output filesystem, retaining the original page alignment. It verifies the copy by SHA-256, requests eviction of that private file before each trial and reopens a read-only mapping. The original model files and global cache settings are untouched. The temporary file is released on exit. Budget at least 11 GiB of extra disk space. The OS treats eviction and prefetch as advisory. Compare arms within this experiment. The smaller request count and shared model change the timing relative to the 48-request runs.

```bash
cold="$out/cold"
uv run --locked --offline python -u benchmarks/run_m12_cold_ple.py \
  --model "$MODEL" --config "$CONFIG" --controls "$controls" --extra "$extra" --output "$cold"
env -u PYTHONPATH uv run --locked --offline python benchmarks/report_m12_continuous.py \
  --controls "$controls" --extra "$extra" --compare "$cold" --ple "$cold"/{round,hint}-{audit,1,2,3}.json
```

In the cold [control](../benchmarks/results/2026-12-16/m12/cold/round-audit.json) and [candidate](../benchmarks/results/2026-12-16/m12/cold/hint-audit.json) audits, dispatch 30 is the first four layers of request 2's second chunk. It fetched 24,560 PLE rows. Gather time fell from 1,552 to 129 ms, major faults from 12,808 to zero and the complete dispatch from 1,721 to 310 ms. Across 35 competing gathers the total host wall time fell from 10.96 to 2.80 s while CPU time increased from 2.14 to 2.74 s. The reduction in waiting accounts for the benefit.

[Cold median results](../benchmarks/results/2026-12-16/m12/cold/comparison.json) across three alternating pairs follow. All six timed runs start with the same private table digest. The longest competing Prefill fell in each pair, from 1,832–1,838 ms to 403–407 ms.

| Metric | Corrected rounds | Corrected rounds with hints | Change |
|---|---:|---:|---:|
| End-to-end tok/s | 20.04 | 21.43 | +6.9% |
| Longest competing Prefill, ms | 1,837 | 404 | −78.0% |
| Interval P95, ms | 474 | 434 | −8.4% |
| Interval P99, ms | 1,055 | 640 | −39.3% |
| Longest interval, ms | 1,886 | 900 | −52.3% |
| TTFT P95, s | 96.20 | 86.02 | −10.6% |

### Correctness and scope

In the two experiments together, 184 complete audited requests matched the independent reference bit for bit. The 432 timed requests matched all 52,800 output IDs. The [separate fault audit](../benchmarks/results/2026-12-16/m12/hint-fault.report.json) contributes 40 of the 184 complete audits. It checked 5,476 emitted IDs including prefixes before a six-row injected exception, one cancellation and one timeout. All 17 GPU runs saw at most one Prefill turn and seven other Decode rows between successive emissions. Every run returned all 3,847 pages. No new 16-slot run or hour-long GPU run was performed.

The locked suite passed 444 tests with 25 overlay-dependent skips. With the Qwen4 overlay, the Qwen4, M9 baseline, M12 and GGUF suites passed 313 tests. Each suite reported the existing two AMD SDPA warnings. Model runs retained the CK warning and reference convolution fallback.

## M13 LiteCache private prefix snapshots

### Scope and reproduction

[LiteCache v0.1](../src/mini_pd_engine/qwen4_litecache.py) runs inside one single-owner [Qwen4Runtime](../src/mini_pd_engine/qwen4_runtime.py). The default is off. The in-memory index belongs to one fixed model instance. Each key chains the deployment revision, trusted tenant and actual token blocks. The benchmark passes the config digest for its single fixed checkpoint and synthetic IDs. Production callers must version the full deployment and must obtain tenant identity from authorization. Replacing weights in place or importing external snapshot metadata is unsupported.

A committed boundary requires all 40 layers at the same multiple of 2,048, including the GDN lengths, PLE history, QSA index and tail. A layer yield cannot publish. The [connector codec](../src/mini_pd_engine/qwen4_connector.py) packs logical KV, mutable layer state and the last logits into independent storage. SHA-256 covers the key, trusted internal metadata and packed bytes. Streaming the payload to the CPU in 8 MiB pieces fences publication and costs time on both publication and lookup. Old layouts or digest mismatches cause eviction and full recomputation before page allocation. Restored GDN, PLE and logits are cloned. The paged adapter scatters KV and copies QSA state into private storage. Decode rebinds Graph addresses through the ordinary handoff. A full hit uses the normal first-token callback, stopping policy and event path. No T1 is appended to the cached prefix.

Use the [Qwen4 overlay](../README.md#qwen4-q4_k_m-text-reference), the same three Q4_K_M shards and configuration as M12. Each command loads the model in a separate process. The first creates independent nonpaged controls. The others require matching metadata and prompt digests.

```bash
out=$(mktemp -d)
run_m13() {
  PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m13.py \
    --model "$MODEL" --config "$CONFIG" "$@"
}
run_m13 --output "$out/controls.json"
run_m13 --controls "$out/controls.json" --output "$out/copy.json"
run_m13 --controls "$out/controls.json" --fork --output "$out/fork.json"
uv run --locked --offline pytest -q -rs
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline pytest -q -rs \
  tests/test_qwen4*.py tests/test_m9_baseline.py tests/test_m12*.py tests/test_gguf*.py
```

### Numerical checks and ownership

The [runner](../benchmarks/run_m13.py) compares each audit to [independent full recomputation](../benchmarks/results/2026-12-16/m13/controls.json). Checks cover first logits, all 132 logical cache tensors, ordered QSA selections in the executed suffix, subsequent full-vocabulary logits, Decode selections and emitted IDs. One-token suffixes can take a different path from multi-token Prefill. The runner checks the executed chunk count and skipped input count separately. Audit durations include tensor transfers and hashing.

- [Single-slot replay](../benchmarks/results/2026-12-16/m13/copy.json) ran A → B → A with 3,583 inputs each, the same first 2,048 IDs, different suffixes and 512 greedy outputs. B and the returning A each executed one chunk. Each matched 511 Decode logit rows and 5,110 selections. Eight-output cases exercised 2,047/2,048/2,049 and 4,095/4,096/4,097. Both aligned full hits ran zero chunks. The 16,384-token case reused 4,096. The 32,760-token case reused 16,384, generated eight IDs to the exact context limit and evicted 12 entries. Peak retained bytes were 2,122,127,116 under a 2 GiB cap. After clearing, retained bytes and entries were zero and all 2,048 runtime pages were free.
- [Two concurrent forks](../benchmarks/results/2026-12-16/m13/fork.json) first submitted the same 2,048 IDs under two tenants. Both missed and published independent snapshots. Two local requests then restored the same prefix into disjoint pages under M12 four-layer slicing. The runtime cleared the index before their first paired step. Both 512-ID audits passed through 501 paired steps and all 513 pages returned. There was no physical KV sharing.
- [Tests](../tests/test_qwen4_litecache.py) also exercise cancellation with a surviving fork, first-token EOS policy, byte limits, eviction, rejection of incomplete state, corrupt payloads, identity mismatches and stale versions. The archived audit hashes can be checked without a model.

### Warm 4,096-token repeat

The three timed blocks in the single-slot replay each use 4,096 input and eight output IDs. Orders were off/cold/hit, hit/cold/off and cold/off/hit. The off and enabled runtimes share one loaded model. Cold clears only LiteCache. All nine timed requests matched the reference IDs and event checks. Each table entry is the median of three trials.

| Mode | Skipped inputs | Executed chunks | TTFT, ms | Request, ms | Publish, ms | Restore, ms |
|---|---:|---:|---:|---:|---:|---:|
| Disabled | 0 | 2 | 4,175.16 | 4,384.01 | 0 | 0 |
| Empty index | 0 | 2 | 4,384.61 | 4,591.66 | 208.64 | <0.01 |
| Full hit | 4,096 | 0 | 94.28 | 303.32 | 0 | 92.64 |

Full-hit TTFT fell 97.7% relative to disabled. Cold TTFT rose 5.0%. The two entries retain 260,868,998 bytes because each stores a complete prefix. The byte limit excludes temporary gathering, active pages, Python overhead and allocator reserves. Both runtimes remain resident during the timing blocks, so their process peaks cannot establish savings. This is a repeated-prompt screen on one Radeon 8060S. It does not estimate a service hit rate, sustained throughput, or Decode speedup. Keep reuse opt-in pending physical page sharing and the M12 mixed-workload comparison.

The locked suite passed 447 tests with 33 overlay-dependent skips. The targeted overlay suite passed 345 tests. Both reported the two existing experimental AMD SDPA warnings. GPU model runs retained the CK warning and reference convolution fallback. The fork run was repeated after tightening the snapshot device and metadata checks. The single-slot timing screen preceded that guard change.

## M13.3 shared KV pages

Enable `litecache_shared_pages=True` together with a positive LiteCache budget and a deployment revision. The default remains off. Use the [M13 setup](#m13-litecache-private-prefix-snapshots) above with its independent controls and shell function.

```bash
run_m13 --controls "$out/controls.json" --shared-pages --fork --output "$out/shared-fork.json"
run_m13 --controls "$out/controls.json" --shared-pages --output "$out/shared.json"
run_m13 --controls "$out/controls.json" --shared-pages --fork --page-size 4096 --output "$out/shared-cow.json"
```

### Page ownership

[Qwen4Memory](../src/mini_pd_engine/qwen4_memory.py) counts every active lease and every retained snapshot separately. A pin is local to its issuing arena. On a hit the [paged adapter](../src/mini_pd_engine/qwen4_paged.py) binds the same physical KV through the request's stable table. Compressed indices, compression tails, GDN, PLE and logits remain private. The integrity check still reads all committed KV rows in logical order, staged one layer and up to 2,048 rows at a time. A hit avoids a second persistent KV copy. It still incurs hashing and synchronization costs.

Before appending, the lease checks whether the last page is partial and has other owners. If so, it copies only the committed rows of both K and V across all attention layers. The new mapping is in place before forming Prefill rows or the Decode write position. Full pages never need this copy. Release fences the request's stream. Clearing the index only drops snapshot references. Pages return to the free list on the final release. On allocation pressure the lease evicts LRU entries and rechecks whether the tail has become private. Admission still reserves worst-case private capacity.

`prefix_bytes` includes packed state plus the union of pinned page IDs. `active_physical_pages` counts the union of live requests' IDs. A page may count toward both. `assigned_pages` counts their union once. The fixed arena stays allocated, so fewer occupied pages do not imply a smaller process allocation.

### Measurements on Radeon 8060S

The [shared fork](../benchmarks/results/2026-12-16/m13/shared-fork.json) uses the two 3,583-token prompts from the [private fork](../benchmarks/results/2026-12-16/m13/fork.json). Both reuse 2,048 inputs under the same tenant. The separate tenant's warmup missed. At the first paired step, the two leases had 449 logical pages and 321 distinct active physical pages. They shared exactly 128 ordered prefix pages, saving 40 MiB at 320 KiB per page. Clearing the cache released the other tenant's 128 pages and left both live references on each shared page. No tail copy was needed. Both 512-output branches passed the original full bit audits through 501 paired steps. All 513 pages returned.

The [single-slot replay](../benchmarks/results/2026-12-16/m13/shared.json) exercised partial and full restoration, one-token suffixes, A → B → A, and the 32,760 + 8 limit. At 16,384 input tokens both modes retained eight complete checkpoints. The [private snapshots](../benchmarks/results/2026-12-16/m13/copy.json) occupied 2,081,566,232 bytes. Shared snapshots charged 571,612,952 packed bytes plus 1,024 unique pages (335,544,320 bytes), totaling 907,157,272 bytes. The longer prompt reused 16,384 inputs. A subsequent different-tenant miss evicted 15 entries under pressure. The final clear returned all 2,048 pages.

The three same-process 4,096 + 8 timing blocks had median TTFT of 4,166.26 ms disabled, 4,391.03 ms cold and 96.05 ms fully matched. The cold penalty was 5.4%. These measurements cover one repeated input. Compare shared and copied storage at equal checkpoint counts. The earlier private timing run was a different process. A controlled throughput comparison on M12 traces remains open.

### Forced partial page and pressure

The [COW replay](../benchmarks/results/2026-12-16/m13/shared-cow.json) sets 4,096 tokens per page so the 2,048-token checkpoint ends halfway through a page. This is a correctness stress case. Each of the two warmup requests published a partial page and then started Decode, producing two COW operations. Each hot fork copied its own 2,048 committed rows before suffix Prefill, producing two more. The three-page arena evicted one snapshot under pressure. Both concurrent 512-output audits matched the independent references, including 501 joint steps. All three pages returned.

The initial benchmark assertion compared cumulative copies with just the two fork copies. The corrected gate checks both the warmup totals and the fork deltas, in pages and tokens. [Allocator tests](../tests/test_qwen4_memory.py) exercise interrupted allocation, multi-layer copying, stale pins and randomized ownership. [Runtime tests](../tests/test_qwen4_litecache.py) cover cancellation, failed callbacks, corrupt KV, publication and unpack allocation failures, cache eviction and a one-page arena that must drop the last snapshot reference before appending in place. Fault injection and cancellation use CPU fixtures. No device reset was simulated. The single-slot and standard fork runs preceded the defensive unpack allocation fallback. The large-page run includes it.

The locked suite passed 451 tests with 40 overlay-dependent skips. The Qwen4, M9, M12 and GGUF overlay suite passed 356 tests. Both suites emitted the existing two experimental AMD SDPA warnings. Model runs retained the existing CK warning and reference convolution fallback.

## M13.4 checkpoint spacing and eviction

The [LiteCache selector](../src/mini_pd_engine/qwen4_litecache.py) chooses complete state snapshots only at existing 2,048-token boundaries. It never interpolates GDN recurrence or changes the shape of a Prefill chunk. Keep the first and the last complete block of each prompt, including prompts with an incomplete suffix. Select intermediate blocks by absolute position modulo `litecache_checkpoint_tokens`. The lookup still probes every aligned prefix because an earlier request may have ended at an intermediate boundary. Different schedules can therefore reuse the same numerical state.

With `litecache_policy="slru"`, insertions start unprotected. Only a successful restore can promote an entry. The protected segment has a half-cap budget counting packed state and the union of its pinned pages. A single entry larger than that stays unprotected. Demote the least recently used protected entry when necessary. Under byte pressure evict unprotected entries first. Under physical page pressure prioritize an entry that can actually release a page, favoring unprotected entries among equivalent candidates. Shared parents can have no immediately reclaimable page. A protected entry can still be evicted. The original 2,048-token LRU configuration remains the default when LiteCache is enabled.

### Reproduction

Use the [M13 environment and shell function](#m13-litecache-private-prefix-snapshots) and the [independent nonpaged controls](../benchmarks/results/2026-12-16/m13/controls.json). The [runner](../benchmarks/m13_policy.py) starts each trace with an empty shared-page runtime on one loaded Qwen4 model. The fork runs in a separate process. The [reporter](../benchmarks/report_m13_policy.py) checks audit hashes, skipped work, page counts, capacity bounds, timing order and post-clear ownership. To check just the stored results, run the final command with `out=benchmarks/results/2026-12-16/m13`.

```bash
run_m13 --controls "$out/controls.json" --policies --output "$out/policies.json"
run_m13 --controls "$out/controls.json" --policies --fork --output "$out/policy-fork.json"
uv run --locked --offline python benchmarks/report_m13_policy.py "$out/policies.json" "$out/controls.json"
```

### GDN checkpoint cost

Each snapshot stores 30 FP32 recurrent matrices of shape [1, 32, 128, 128], totaling 60 MiB. The recurrent counter measures these tensors alone. Convolution and PLE history, counters, QSA indices and tails, logits and metadata also contribute to packed bytes. Distinct physical KV pages are charged once. The [interval traces](../benchmarks/results/2026-12-16/m13/policies.json) submitted 16,384 → 4,096 → 4,097 → 16,384 input IDs under the same tenant using the same synthetic prefix and eight outputs each. The first three storage columns describe the first request immediately after retirement. Every variant retained 1,024 KV pages (320 MiB) at that point.

| Interval | Checkpoints | Recurrent MiB | Charged MiB | Reused on 4,096 | Reused across trace |
|---|---:|---:|---:|---:|---:|
| 2,048 | 8 | 480 | 865.13 | 4,096 | 24,576 |
| 4,096 | 5 | 300 | 658.83 | 4,096 | 24,576 |
| 8,192 | 3 | 180 | 523.80 | 2,048 | 22,528 |

The 4,096 interval saved 37.5% of recurrent bytes and 23.8% of charged bytes. The 8,192 interval initially saved more, then computed an extra block and published the missing 4,096 boundary. A branch at 6,144 would also cost the 4,096 policy a block relative to 2,048. These are storage and work comparisons. The interval traces include audit transfers and ran once per configuration.

### Separate resource limits

With 257 physical pages, first store 2,048 and 4,096 boundaries for tenant A. Submit 2,048 under tenant B, then return to A's 2,048 prefix. Ordinary LRU evicted both entries. Dropping the parent alone freed zero pages because the child held all 128 of them. SLRU evicted the child, freed 128 pages and preserved the full return hit. The byte cap was 2 GiB, so only arena pressure forced eviction.

The byte-pressure screen fixed 4,096 spacing, 360 MiB of cache budget and ample physical pages. Tenant A submitted the same 4,096 IDs twice. B, C and D each submitted 2,048 IDs once. A then returned to its 4,096 prompt. All tenants used the same leading tokens with separate authorization domains. The six requests were serial with eight outputs each. Each pair used fresh runtimes and the same resident model. The [raw rows](../benchmarks/results/2026-12-16/m13/policies.json) distinguish the initial bit audits from the three timing blocks. Timed rows check IDs and completion. Sums cover submission through the last event for each request, excluding runtime construction and between-request bookkeeping.

| Order | LRU sum, s | SLRU sum, s | Returning A TTFT, LRU / SLRU, ms |
|---|---:|---:|---:|
| LRU first | 17.549 | 13.126 | 4,500 / 96.57 |
| SLRU first | 17.665 | 13.135 | 4,515 / 96.91 |
| LRU first | 17.588 | 13.171 | 4,540 / 96.30 |

SLRU retained the hot prefix through the scan, skipping 8,192 inputs versus 4,096. The ratio of median sums gives a 25.3% reduction. A workload with little repetition may gain nothing. Stale protected entries can also displace newer prefixes. This synthetic test does not measure M12 concurrent service throughput.

### Publication and isolation

Two overlapping 4,096 inputs under the same tenant produced three executed chunks and one 2,048-token restore. The second producer of the 4,096 boundary found the key already published. The index kept two distinct boundaries with two pins covering 256 unique physical pages. Duplicate publication adds no hit, promotion or skipped tokens. This deduplicates retained objects while both requests may still perform the same computation.

The policy run audited 32 requests against independent full recomputation and checked all 288 timed output IDs across 36 requests. The [two-slot fork](../benchmarks/results/2026-12-16/m13/policy-fork.json) adds two tenants' warmups and two different 512-output suffix branches. The first local restore promoted the shared 2,048-token prefix and the second hit the protected entry. The fork checks numerical isolation under the candidate configuration. Its prompt length does not exercise intermediate checkpoint omission.

The two branches matched the original reference through 501 joint steps and returned all 513 pages. The locked suite passed 457 tests with 52 overlay-dependent skips. The Qwen4, M9, M12, M13 and GGUF overlay suite passed 374 tests. Both emitted the existing AMD SDPA warnings. Model runs retained the CK warning and reference convolution fallback.

## M13.5 mixed service replay

### Protocol and reproduction

Use the same Qwen4-35B-A3B Q4_K_M checkpoint, configuration and Transformers overlay as [M13](#m13-litecache-private-prefix-snapshots). The [runner](../benchmarks/run_m13_mixed.py) uses the [M12 service loop](../benchmarks/run_m12_multi.py), [fixed arrival plans](../benchmarks/m12_arrivals.py) and independent nonpaged controls. Run the four processes serially on an otherwise idle device. The reporting command also works offline under the locked dependencies with the saved JSON files.

```bash
base=benchmarks/results/2026-12-15/m12
out=benchmarks/results/2026-12-16/m13
for trace in burst late; do
  for n in 4 8; do
    raw="$out/$trace-$n.json"
    PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m13_mixed.py \
      --model "$MODEL" --config "$CONFIG" --slots "$n" --scenario "$trace" --rounds 4 \
      --controls "$base/multi/controls.json" --extra "$base/arrival/extra.json" --output "$raw"
    uv run --locked --offline python benchmarks/report_m13_mixed.py \
      "$raw" "$base/multi/controls.json" "$base/arrival/extra.json"
  done
done
```

Each process owns a resident model, paged arena and warmed Decode graphs. All modes use 16-token pages, 2,048-token Prefill chunks, four-layer slicing, chunk-boundary rotation, stable slots, adaptive joint Decode, eight waiting positions and a token budget of 32,768 + (slots − 1) × 4,096. Each replay begins with an empty prefix index. Off disables prefix reuse. Private stores copies of KV. Shared pins physical pages. Both use 2K checkpoints and LRU. SLRU uses the same shared pages, the M13.4 4K stride with first and final complete blocks retained, and a protected segment. Each enabled mode has a 2 GiB charge limit.

One untimed audit of every mode precedes four timed rounds. In those rounds each mode occupies each position once and follows each other mode once within rounds. All requests have fixed output lengths. Publication, lookup, validation, recomputation and scheduler delays are inside the timed window. Clearing the index between runs is outside. Throughput divides all output IDs including first tokens by time from replay start to the last emission. TTFT and request latency start at scheduled arrival. ITL measures adjacent emissions within one request. The [reporter](../benchmarks/report_m13_mixed.py) gives per-round nearest-rank percentiles, their medians, pooled percentiles and paired changes versus off. At 4–10 requests per replay, request P95 is the slowest request in that replay. ITL has many more samples. These are synthetic in-process service measurements. HTTP, tokenization, network buffering, client cancellation and live traffic distributions remain outside this test.

### Correctness and ownership

The first private restore exposed a stale GDN binding during joint graph capture. Resetting a previously used slot clears the per-stream history flags. Rebinding tensor contents alone left the previous state inaccessible through the cache API. [Paged restore](../src/mini_pd_engine/qwen4_paged.py) now copies compatible layers into the existing private slot. [Graph binding](../src/mini_pd_engine/qwen4_graph.py) also restores the flags. [Regression tests](../tests/test_qwen4_litecache.py) check the addresses, state and history for both restore paths. All reported arms were restarted after the fix.

The off audit compares all Prefill and Decode hashes with the original M12 controls and records individual QSA selection hashes. Each restored audit compares the ordered executed suffix against this verified sequence, removing ten calls per skipped block. First logits, 132 logical cache tensors, all subsequent logits, Decode selections and IDs still have to match full recomputation. Every timed replay checks attempts, token indices, termination and IDs. The archive preserves scheduled and actual arrival times, dispatches, per-request restores, token timestamps, charge before clear and ownership after clear. Offline validation also reconstructs FIFO rotation, checks that at most one Prefill turn intervenes in a stream gap, and rejects incomplete or mismatched rounds.

### Control for graph interference

The first [8-slot burst comparison](../benchmarks/results/2026-12-16/m13/burst-8.json) alternates modes inside one runtime. The default limit of 24 joint graph groups is enough for either scheduling pattern alone. The two patterns together exceeded it. During the first audit, off captured 15 groups, private captured 12 more and three were evicted. In timed trials off incurred 13 captures every time. Private, shared and SLRU each incurred either zero or 12, depending on the preceding arm. Their respective median throughputs of 20.24, 25.52, 25.55 and 24.50 output tokens/s therefore include a mode-switching penalty. This exaggerates the steady-state benefit of caching and distorts ITL.

For the primary eight-slot burst comparison, give each mode its own runtime and graph cache on the same loaded model. Keep the same 24-group limit, order and empty prefix starts. Only one runtime executes at a time. Absolute allocated bytes include all four resident runtimes in this follow-up. Use the single-runtime experiment for absolute memory comparisons.

```bash
PYTHONPATH="$QWEN4_OVERLAY" uv run --locked --offline python -u benchmarks/run_m13_mixed.py \
  --model "$MODEL" --config "$CONFIG" --slots 8 --scenario burst --rounds 4 --isolate-modes \
  --controls "$base/multi/controls.json" --extra "$base/arrival/extra.json" --output "$out/isolated-8.json"
uv run --locked --offline python benchmarks/report_m13_mixed.py \
  "$out/isolated-8.json" "$base/multi/controls.json" "$base/arrival/extra.json"
```

### Reusable burst

[Four slots](../benchmarks/results/2026-12-16/m13/burst-4.json) and [eight isolated slots](../benchmarks/results/2026-12-16/m13/isolated-8.json) replay the same ten requests, 27,780 inputs and 1,248 outputs. Four tenants each submit one branch at zero and another at 1.5 s. A chat and an unrelated document arrive at 12 s. Only the four returning branches hit. Each reuses exactly 2,048 tokens. In all enabled arms 8,192 inputs (29.49%) were skipped and 15 chunks ran instead of 19. Each ITL distribution contains 1,238 intervals per replay. All primary timed runs had zero joint graph captures.

Values below are medians of four rounds. The request columns are in seconds. ITL is in milliseconds. Percent changes below use ratios of unrounded medians. The reporter also returns every paired delta.

| Slots | Mode | Output tok/s | TTFT P50 | TTFT P95 | Request P95 | ITL P95 | ITL P99 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Off | 21.44 | 24.46 | 41.29 | 54.83 | 286 | 358 |
| 4 | Private | 24.64 | 22.41 | 33.97 | 46.76 | 285 | 350 |
| 4 | Shared | 24.50 | 22.54 | 34.27 | 47.05 | 285 | 357 |
| 4 | 4K + SLRU | 24.50 | 22.58 | 34.30 | 47.05 | 284 | 356 |
| 8 | Off | 22.03 | 24.12 | 37.90 | 53.90 | 357 | 437 |
| 8 | Private | 25.47 | 14.50 | 29.55 | 48.03 | 365 | 462 |
| 8 | Shared | 25.41 | 14.61 | 29.71 | 48.14 | 364 | 461 |
| 8 | 4K + SLRU | 25.43 | 14.57 | 29.65 | 48.10 | 363 | 463 |

With 4K + SLRU, paired throughput improves in all four rounds by 13.7–14.6% at four slots and 15.1–16.0% at eight. Aggregate Prefill dispatch time falls from 29.61 to 22.54 s and 29.91 to 22.73 s respectively. Decode dispatch time changes from 28.51 to 28.32 s and 26.67 to 26.25 s. At four slots median first-wave TTFT increases from 10.27 to 10.91 s while returning-branch TTFT falls from 28.19 to 23.79 s. At eight slots the corresponding changes are 20.13 to 18.25 s and 25.40 to 10.46 s. Returning requests can now start while the first wave is still active. Eight-slot ITL P99 increases in every pair by 5.1–6.5%. A shorter wait for the first token does not guarantee smoother streaming.

Private and shared restore have similar throughput. Sharing saves up to 128 / 512 active physical pages (40 / 160 MiB) at the first-dispatch observations, in addition to avoiding packed KV copies. The fixed arena remains allocated. Peak cache charges are 663.85 MiB private and 623.85 MiB shared. All three enabled arms retain 360 MiB of GDN matrices. Neither shared mode omits checkpoints or evicts entries on this trace. SLRU promotes four prefixes but sees zero subsequent hot hits. There is no evidence here for an incremental speedup from SLRU. On the 4K + SLRU arm, lookup and restore total 319 / 323 ms per replay, and publication totals 598 / 596 ms.

### Zero-reuse long document

[Four slots](../benchmarks/results/2026-12-16/m13/late-4.json) start three independent 2,113-token prompts, followed at 9 s by a 32,253-token document. [Eight slots](../benchmarks/results/2026-12-16/m13/late-8.json) start seven, followed at 26 s by the document. The arrival plans differ across widths and are identical across arms within each width. All requests generate 128 outputs, giving 512 / 1,024 outputs and 508 / 1,016 ITLs. All modes run 22 / 30 chunks and skip zero tokens. The long request sets TTFT P95.

| Slots | Mode | Output tok/s | TTFT P50 s | TTFT P95 s | Request P95 s | ITL P95 ms | ITL P99 ms | Publish s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Off | 9.35 | 7.33 | 41.81 | 45.73 | 347 | 360 | 0 |
| 4 | Private | 8.63 | 7.64 | 46.39 | 50.32 | 373 | 532 | 4.01 |
| 4 | Shared | 8.63 | 7.68 | 46.40 | 50.31 | 370 | 522 | 3.89 |
| 4 | 4K + SLRU | 8.85 | 7.70 | 44.78 | 48.86 | 364 | 481 | 2.44 |
| 8 | Off | 13.88 | 17.65 | 43.86 | 55.48 | 358 | 420 | 0 |
| 8 | Private | 12.92 | 18.65 | 49.35 | 60.45 | 441 | 494 | 4.39 |
| 8 | Shared | 12.94 | 18.66 | 49.26 | 60.45 | 446 | 489 | 4.28 |
| 8 | 4K + SLRU | 13.24 | 18.70 | 47.47 | 59.38 | 424 | 485 | 2.84 |

The 4K stride omits six intermediate checkpoints. Four-slot shared peak charge falls from 1,999 to 1,564 MiB. At eight slots it falls from 1,999 to 1,979 MiB and evictions fall from four to zero. Despite less publication work, throughput still falls by 5.40% / 4.63% against off. ITL P99 rises by 33.79% / 15.49%.

### Memory and deployment decision

Median per-replay PyTorch peak allocated GiB in the single-runtime runs, including the resident model, arena and graphs. This differs from both cache charge and allocator reservations.

| Trace | Off | Private | Shared | 4K + SLRU |
|---|---:|---:|---:|---:|
| Burst 4 | 23.32 | 23.82 | 23.63 | 23.63 |
| Burst 8, switching | 24.18 | 24.68 | 24.48 | 24.48 |
| Late 4 | 23.44 | 25.31 | 24.61 | 24.18 |
| Late 8 | 24.36 | 26.22 | 25.59 | 25.35 |

Across all five archives, including the switching diagnostic, 168 requests passed full audits. All 84,480 output IDs from 672 timed requests matched. All 100 replays drained and returned 2,819 / 3,847 physical pages after clear. Keep prefix reuse off by default. For verified tenant-local reuse, shared pages and 4K + SLRU offer a bounded opt-in with lower cold publication costs than 2K shared. A production choice still needs actual reuse distributions and sustained client-side tails at the gateway.
