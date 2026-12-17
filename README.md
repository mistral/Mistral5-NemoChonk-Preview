# Mistral 5 Nano and Mistral 5 Flash on vLLM (Mistral AI)

This branch is a fork of [vLLM](https://github.com/vllm-project/vllm) maintained by
Mistral AI. It adds the model code, quantization support and attention kernels
needed to serve **Mistral 5 Nano** and **Mistral 5 Flash** with an
OpenAI-compatible API.

This guide covers what you need to run the models: hardware and software
requirements, downloading the weights, building this branch, serving, querying, and
known limitations.

## Contents

- [Requirements](#requirements)
- [Download the weights](#download-the-weights)
- [Build vLLM from this branch](#build-vllm-from-this-branch)
- [Serve the models](#serve-the-models)
- [Query the server](#query-the-server)
- [Reference results](#reference-results)
- [Known limitations](#known-limitations)
- [License](#license)

## Requirements

### Hardware

| Model           | GPUs | Parallelism            |
|-----------------|------|------------------------|
| Mistral 5 Nano  | 1    | tensor parallel 1      |
| Mistral 5 Flash | 4    | tensor parallel 4      |

- **NVIDIA Blackwell only** (SM100 / SM103: B200, GB200, B300, GB300). The routed
  experts of these checkpoints are stored in MXFP4 and run with the FlashInfer
  CuTe-DSL W4A8 kernel (MXFP4 weights, MXFP8 activations), which needs Blackwell.
- Hopper (H100 / H200) is **not supported** for these checkpoints yet.

### Software

- CUDA 13.x toolchain (tested with `nvcc` 13.2).
- PyTorch 2.14 and FlashInfer 0.7.6.post1 (the versions this branch was tested with).
- `git` (CMake fetches FlashMLA and CUTLASS during the build).
- `mistral-common` >= 1.13.0 (installed with vLLM; tested with 1.13.1). The
  released `tekken.json` uses tokenizer version v15 and keeps its image settings
  under `"image"`.
- `aria2c` and `curl` to download the weights.

## Download the weights

Mistral AI distributes the weights through **signed download manifests**. The
manifest URLs are time-limited and are sent to you separately; below they are
written as `<SIGNED_MANIFEST_URL>`.

Each manifest is a list of file URLs that `aria2c` downloads in parallel.

**Mistral 5 Nano** (~57 GB, MXFP4-packed):

```bash
curl -fsSL '<SIGNED_MANIFEST_URL>' -o nano-mxfp4-urls.txt && \
  aria2c -i nano-mxfp4-urls.txt -d ./mistral-5-nano-mxfp4 \
    -j 1 -x 4 -s 4 -k 64M --file-allocation=none --auto-file-renaming=false
```

**Mistral 5 Flash** (~258 GB in 13 shards, MXFP4-packed experts, manifest
`mistral-5-flash-mxfp4.aria2.txt`):

```bash
curl -fsSL '<SIGNED_MANIFEST_URL>' -o flash-mxfp4-urls.txt && \
  aria2c -i flash-mxfp4-urls.txt -d ./mistral-5-flash-mxfp4 \
    -j 1 -x 4 -s 4 -k 64M --file-allocation=none --auto-file-renaming=false
```

The checkpoints use Mistral's consolidated format:

- `consolidated-*-of-*.safetensors` and `consolidated.safetensors.index.json`: the
  weights, in shards
- `params.json`: the model configuration
- `tekken.json`: the tokenizer

Manifest URLs expire. If a download fails after the URLs have expired, request a
fresh manifest from Mistral AI.

## Build vLLM from this branch

Build vLLM **from source**. This branch pins FlashMLA
(`cmake/external_projects/flashmla.cmake`) to a commit with optimized SM100
sparse-MQA attention kernels used by these models, and those kernels are only
compiled in a full source build.

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview

# Build tools (cmake, ninja, setuptools<81, setuptools-rust, torch, ...).
# --no-build-isolation below builds against this environment, so install them first.
pip install -r requirements/build/cuda.txt

# Compile for Blackwell only (B200/GB200 = 10.0, B300/GB300 = 10.3): much faster
# than the default list of architectures.
export TORCH_CUDA_ARCH_LIST="10.0;10.3"

# Full CUDA build, with the Run:ai model streamer used to load Flash quickly.
pip install -e '.[runai]' --no-build-isolation
```

`uv pip install` works for both steps too, as long as the second one stays a
source build. The CUDA build takes a while; set `MAX_JOBS` to limit parallel
compile jobs if the machine runs out of memory. A Rust toolchain is optional.

> **Precompiled wheels.** With a precompiled vLLM build
> (`VLLM_USE_PRECOMPILED=1`), the models still run correctly but fall back to
> slower Triton attention kernels. Check the server log at startup:
>
> - optimized: `SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.`
> - fallback: `This vLLM build's FlashMLA has no sparse-MQA kernels; SPARSE_MQA runs its Triton kernels on SM100.`

## Serve the models

**Mistral 5 Nano** (1 GPU):

```bash
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 vllm serve ./mistral-5-nano-mxfp4 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --quantization mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --max-model-len 1048576
```

**Mistral 5 Flash** (4 GPUs):

```bash
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 vllm serve ./mistral-5-flash-mxfp4 \
  --tokenizer-mode mistral --config-format mistral \
  --load-format runai_streamer --model-loader-extra-config '{"distributed": true}' \
  --quantization mistral_bf16_mxfp4_mxfp8_routed_experts \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --tensor-parallel-size 4 \
  --max-model-len 1048576
```

`--load-format runai_streamer` with `{"distributed": true}` speeds up loading large
checkpoints across several GPUs.

Notes:

- **KV cache:** defaults to `fp8_ds_mla` for these models. Override it with
  `--kv-cache-dtype`.
- **Context length:** the commands above serve the full 1M-token context
  (`--max-model-len 1048576`). `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` lets vLLM accept
  a context longer than the one recorded in the checkpoint's `params.json`. At
  1M, one GB300 holds the KV cache of about 27 full-length Nano requests, and
  four hold about 19 Flash requests. Lower `--max-model-len` to save memory
  for shorter workloads.
- **MTP:** multi-token prediction (3 speculative tokens) is built into the
  checkpoint and recommended.
- **Expected startup messages:** lines like `Error parsing config ... model_type`
  are harmless. vLLM prints them before falling back to `params.json`.

The server listens on `http://localhost:8000` by default.

## Query the server

The server exposes the OpenAI-compatible API. The model name is the path passed
to `vllm serve` unless you set `--served-model-name`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

- `reasoning_effort` accepts `low`, `high` and `max`; without it the model uses
  `low`.
- **Sampling:** use `temperature` 1.0 and `top_p` 1.0, which are also the server
  defaults. Lower `top_p` values such as 0.95 make endless generations more
  likely.
- Unless a reasoning parser is configured, the model's reasoning appears inside
  `content`, between `[THINK]` and `[/THINK]`, followed by the final answer.

**Image input** (Pixtral vision encoder):

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "Describe this image."},
      {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
    ]}]
  }'
```

## Reference results

Indicative results with this branch, on GB300, tensor parallelism only,
temperature 1.0, top_p 0.95 (before the `top_p` 1.0 recommendation), `reasoning_effort` high, MTP with 3 speculative
tokens. The evaluation harness differs from the one behind Mistral AI's official
numbers, so expect small differences.

| Model           | GSM8K (avg@4) | AIME25 (avg@8) | AIME24 (avg@8) |
|-----------------|---------------|----------------|----------------|
| Mistral 5 Nano  | 97.0          | 94.2           | 96.7           |
| Mistral 5 Flash | 97.6          | 93.8           | 99.2           |

## Known limitations

- **Blackwell only:** the MXFP4 checkpoints need SM100 / SM103 GPUs. Hopper is not
  supported yet.
- **Tensor parallelism only:** decode-context, data and expert parallelism have not
  been validated with these models.
- **Performance:** performance tuning is ongoing. Build from source to get the
  optimized attention kernels (see [Build](#build-vllm-from-this-branch)).

## License

This fork, like upstream [vLLM](https://github.com/vllm-project/vllm), is licensed
under the Apache License 2.0. See [LICENSE](LICENSE).
