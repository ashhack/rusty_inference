# rusty_inference

A small, asynchronous Rust API gateway in front of [vLLM](https://docs.vllm.ai/). vLLM runs the model on the GPU and provides its OpenAI-compatible inference API; Rust handles the client-facing HTTP API, health checks, optional bearer-key protection, and streaming proxy without buffering generated tokens.

> vLLM is the inference engine, not a Rust library. Its CUDA/Python runtime is packaged as the official vLLM container; the gateway and API layer are Rust.

## What is included

- OpenAI-compatible `/v1/*` passthrough, including chat completions, completions, embeddings, and other endpoints enabled by the vLLM version/model.
- Streaming responses (for example `stream: true`) are forwarded as they arrive.
- `/health` checks the Rust process; `/ready` checks the vLLM backend; `/metrics` proxies vLLM's Prometheus metrics.
- Optional `API_KEY` bearer-token protection on `/v1/*` and `/metrics`.
- Docker Compose deployment with persistent Hugging Face cache, local model mounts, GPU reservation, and vLLM health checks.
- Tests covering proxying, streaming headers, readiness, backend failures, and API-key enforcement.

## Architecture

```mermaid
flowchart LR
  subgraph Serving["Docker Compose: API serving"]
    Client["API client"] -->|"OpenAI-compatible HTTP /v1"| Gateway["Rust gateway<br/>Axum + async reqwest"]
    Gateway -->|"request and streamed response"| VLLM["vLLM OpenAI server"]
    HF["Hugging Face model ID<br/>or local model folder"] -->|"download/load weights"| VLLM
    VLLM -->|"GPU inference"| GPU["NVIDIA GPU"]
  end

  subgraph Local["Direct local inference: no server"]
    Cargo["cargo run --release --bin infer"] --> CLI["Rust inference CLI<br/>Candle + tokenizer"]
    Model["models/SmolLM2-135M-Instruct<br/>local safetensors"] --> CLI
    CLI -->|"decode and flush generated text"| Terminal["Terminal"]
    CLI -->|"default or CUDA unavailable"| CPU["Host CPU and RAM"]
    CLI -->|"optional CUDA build + working driver"| GPU
  end
```

The serving path and direct local path are separate ways to run inference. In the serving path, Rust accepts and streams API requests while vLLM performs model inference. In the local path, the Rust `infer` executable loads the local model itself with Candle and runs one prompt on the CPU by default, or on CUDA when built with the CUDA feature and explicitly selected/available.

For educational examples of conventional, looped, mixture-of-experts, and adaptive-halting Transformers, see [`examples/looped_transformer`](examples/looped_transformer/README.md). They are separate from the pretrained-model inference paths described here.

For a visual walkthrough of CUDA execution, CMOS transistor examples, and the RTX 3050 Laptop GPU, A100, H100, and B300 architectures, open the self-contained [GPU architecture guide](examples/gpu_architecture/index.html).

## Requirements

- Docker Engine with Docker Compose v2.
- NVIDIA GPU, compatible host driver, and NVIDIA Container Toolkit for GPU inference.
- A model that fits the available GPU memory. CPU-only use is possible with a separately configured vLLM image/runtime, but is not the default deployment.

## Run with Docker Compose

```bash
cp .env.example .env
# Edit MODEL and other settings in .env if needed.
docker compose up --build
```

By default, the stack downloads `Qwen/Qwen3-0.6B` from Hugging Face into the persistent `hf-cache` volume and serves it as `assistant` on `http://localhost:8080`. First startup can take several minutes while model files download and load. Choose a model or quantized variant that fits your GPU.

### Use a Hugging Face model ID

Set `MODEL` in `.env` to a model repo ID, for example:

```dotenv
MODEL=Qwen/Qwen3-0.6B
SERVED_MODEL_NAME=assistant
HF_TOKEN=
```

For gated/private repositories, set `HF_TOKEN` to a Hugging Face access token with permission to download that model. Keep `.env` private; it is ignored by git.

### Use a model already downloaded locally

Set `MODEL_DIR` to the host directory containing the model folder and `MODEL` to its path inside the container:

```dotenv
MODEL_DIR=/absolute/path/to/models
MODEL=/models/my-local-model
SERVED_MODEL_NAME=assistant
```

The model directory is mounted read-only. The model folder should contain the standard Hugging Face model files (configuration, tokenizer, and weights). For example, `/absolute/path/to/models/my-local-model/config.json` must exist on the host.

Set `TENSOR_PARALLEL_SIZE` to the number of GPUs across which the model should be sharded. Ensure that the model and vLLM configuration support the selected number.

## API examples

Without a configured gateway key:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "assistant",
    "messages": [{"role": "user", "content": "Explain Rust ownership in one sentence."}],
    "temperature": 0.2,
    "max_tokens": 128,
    "stream": true
  }'
```

With `API_KEY` set in `.env`, add:

```bash
set -a
. ./.env
set +a
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer ${API_KEY}" \
  -d '{"model":"assistant","messages":[{"role":"user","content":"Hi"}]}'
```

The exact model name in requests is the `SERVED_MODEL_NAME` value. Other supported endpoints are forwarded unchanged, for example:

```bash
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"assistant","input":"A short example sentence."}'
curl http://localhost:8080/health
curl http://localhost:8080/ready
curl http://localhost:8080/metrics
```

Availability of embeddings, audio, pooling, reranking, and other vLLM endpoints depends on the selected vLLM release and model. This gateway forwards `/v1/*` requests without changing their JSON schema.

## Run the Rust gateway locally

If vLLM is already running on port `8000`, install Rust (edition 2024 support) and run:

```bash
VLLM_BASE_URL=http://127.0.0.1:8000 cargo run --release
```

Configuration:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8080` | Rust gateway listen port |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | Base URL of the vLLM OpenAI-compatible server |
| `API_KEY` | unset | Optional bearer token required by the gateway |
| `CONNECT_TIMEOUT_SECS` | `5` | Timeout for establishing backend connections |

Inference response bodies do not have a total-duration timeout, so long generations and SSE streams can complete normally.

## How Rust, Cargo, and concurrent requests work

Rust is the language used for both the gateway and the direct inference CLI. Cargo is Rust's build, dependency, and run tool; it is not a hosting or deployment service:

- `cargo run --release --bin infer -- ...` compiles and runs the standalone inference executable locally.
- `cargo run --release` compiles and runs the gateway locally, assuming vLLM is already reachable.
- `docker compose up --build` builds a Rust gateway image and starts it with the vLLM container. This is the provided deployment setup; it only becomes deployed/running when you execute it on a machine with Docker and the required inference hardware.

The Axum gateway can handle multiple HTTP requests concurrently, and its shared async HTTP client streams each request to vLLM without buffering the full response. The gateway currently has **no explicit inference concurrency limit or queue**. `pool_max_idle_per_host(128)` configures how many idle backend connections may be reused; it is not a limit of 128 active inference requests.

For the API path, vLLM schedules and batches simultaneous inference requests. How many it can serve efficiently depends on its version/configuration, model size and precision, prompt/context lengths, generation limits, GPU compute, and GPU memory—especially the KV cache used to retain attention state for active sequences. This repository leaves vLLM's scheduling limits at its defaults; `TENSOR_PARALLEL_SIZE` controls how a model is split across GPUs, not the number of concurrent requests. For production traffic, configure vLLM's sequence/token limits for the deployed version and consider adding gateway admission control or a request queue.

The direct `infer` CLI is different: it handles one prompt per process, token by token. On CPU, host RAM and CPU compute are the limits; on CUDA, GPU RAM, GPU compute, model weights, context size, and the KV cache matter. Starting multiple CLI processes can run multiple prompts, but each process loads its own model and cache and competes for the corresponding system resources.

## GPU setup and troubleshooting

The API deployment uses vLLM's GPU-enabled container. The native Rust CLI uses Candle's optional CUDA backend, which must be compiled explicitly:

1. Install a supported NVIDIA driver and CUDA Toolkit (including `nvcc`) for your operating system, plus a C++ compiler. Verify `nvidia-smi` and `nvcc --version` both work.
2. Build and run the native CLI with `--features cuda --device cuda` as shown above. Use `--device auto` to attempt CUDA and fall back to CPU if unavailable. If compiling in a container where the GPU is not exposed at build time, set Candle's `CUDA_COMPUTE_CAP` to the GPU's compute capability (for example `86` for an RTX 3050) during compilation.
3. For Docker/vLLM, install and configure NVIDIA Container Toolkit, then verify the GPU is visible inside a container before starting Compose:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```

`nvidia-smi` must work on the host first. If it reports a driver/library version mismatch, the loaded kernel module and installed NVIDIA user-space libraries are out of sync; reinstall/complete the matching driver update and reboot before building or running CUDA inference. Docker must also be able to enumerate the GPU; otherwise the vLLM container cannot use it.

### Run the local model directly in Rust

The local SmolLM2 model can run directly in Rust with Candle. The default build uses CPU; build with `--features cuda` to enable GPU execution. With a CUDA-enabled binary, `--device auto` selects CUDA GPU 0 when available and otherwise falls back to CPU:

```bash
cargo run --release --bin infer -- \
  --model models/SmolLM2-135M-Instruct \
  --prompt "What is 2 + 2? Reply with only the number." \
  --max-new-tokens 24 \
  --device auto
```

To build the native CUDA backend, install the NVIDIA driver, CUDA Toolkit (including `nvcc`), and a C++ compiler, then build with Candle's CUDA feature:

```bash
cargo run --release --features cuda --bin infer -- \
  --model models/SmolLM2-135M-Instruct \
  --prompt "What is 2 + 2? Reply with only the number." \
  --max-new-tokens 24 \
  --device cuda
```

Use `--device cpu` to force CPU, `--device cuda` to require CUDA, or `--device auto` (the default) to try CUDA and fall back to CPU. The model path defaults to the repository's `models/SmolLM2-135M-Instruct` folder. Tokens are decoded and flushed to the terminal as generation proceeds; the final incomplete word/punctuation is flushed when generation ends. Rust dependencies are downloaded and compiled on the first run; the tokenizer dependency requires a C++ compiler. The downloaded weights stay local and Git-ignored.

### Run the local streaming chat app

The local chat server loads SmolLM2 once, serves the frontend at `http://127.0.0.1:8081`, and streams generated text to the browser. The CPU/GPU selector switches the resident model when changed; normal chat requests reuse the loaded model and only create per-request generation state. GPU selection is available when the server is built with CUDA support. The sidebar reports browser-measured time to first visible token and full response time, backend decode tokens/second, and live GPU utilization, VRAM, and temperature from `nvidia-smi`:

See the [local chat architecture guide](docs/local-chat-architecture.md) for the frontend/backend diagram, request and streaming flow, device switching, concurrency, and language breakdown.

```bash
cargo run --release --bin local_chat -- --device cpu
```

The server defaults to `--device auto`; `--device cpu` is reliable on a CPU-only build. To run inference on CUDA, install the CUDA Toolkit (including `nvcc`) and build with `--features cuda`, then launch with `--device cuda`:

```bash
cargo run --release --features cuda --bin local_chat -- --device cuda
```

GPU telemetry is independent of the inference device. If the app says inference is on CPU, GPU utilization may remain low even though the sidebar continues to report the host GPU's actual usage.

## Local Hugging Face inference (CPU or CUDA)

For a lightweight local smoke test that does not require vLLM, the repository can use the `HuggingFaceTB/SmolLM2-135M-Instruct` model (135 million parameters). The Python Conda environment is named `rusty_inference`. Install the CUDA 12.8 PyTorch wheel to enable NVIDIA GPU inference; PyTorch includes its CUDA runtime, so `nvcc` is not required for this Python example. The NVIDIA driver must be installed and `nvidia-smi` must work:

```bash
conda create --override-channels -c conda-forge -n rusty_inference python=3.11 pip -y
conda run -n rusty_inference python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
conda run -n rusty_inference python -m pip install transformers huggingface_hub safetensors
conda run -n rusty_inference python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Download the model into the Git-ignored `models/` directory:

```bash
conda run -n rusty_inference hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  config.json generation_config.json model.safetensors special_tokens_map.json \
  tokenizer.json tokenizer_config.json vocab.json merges.txt \
  --local-dir models/SmolLM2-135M-Instruct
```

Run local inference using the downloaded model:

```bash
conda run -n rusty_inference python scripts/infer.py \
  --device auto \
  --prompt "What is 2 + 2? Reply with only the number."
```

The script loads only from the local model folder, uses CUDA when available, and otherwise falls back to CPU. Pass `--device cuda` to require the GPU or `--device cpu` to force CPU. The first download and inference require internet only for downloading model files; subsequent runs can use the local copy. Model files are excluded from Git by `.gitignore`.

## Tests

```bash
cargo fmt --check
cargo test
```

Tests use a local mock HTTP backend and do not download a model or require a GPU.

## Deployment notes

- Only the Rust gateway port is published by Compose; vLLM is reachable only on the private Compose network.
- Set a strong `API_KEY` before exposing the gateway beyond a trusted local network. Terminate TLS at a reverse proxy/load balancer for remote clients.
- Pin `VLLM_IMAGE` to a tested version for reproducible production deployments instead of tracking `latest`.
- Model performance depends on GPU, vLLM version, model, quantization, context length, and concurrency; the gateway does not claim a fixed throughput.
