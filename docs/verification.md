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
