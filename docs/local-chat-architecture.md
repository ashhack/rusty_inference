# Local Chat Architecture

This document describes the native `local_chat` application: the browser UI and
the Rust server that loads SmolLM2 directly with Candle. It is separate from the
Docker/vLLM API gateway described in the main README and does not send inference
requests to a Python service.

## Components and languages

| Component | Language / format | Responsibility |
|---|---|---|
| Browser UI | HTML, CSS, vanilla JavaScript | Renders chat, collects input, streams replies, switches devices, and displays metrics. |
| Local HTTP server | Rust (edition 2024), Axum, Tokio | Serves the UI and JSON endpoints, validates requests, manages shared model state, and streams responses. |
| Model execution | Rust using Candle and tokenizers | Formats and tokenizes chat history, runs SmolLM2, samples tokens, decodes text, and measures generation. |
| HTTP request/response data | JSON over HTTP | Carries chat messages, device selection, health, and GPU metrics. |
| Chat response stream | Server-Sent Events (SSE), `text/event-stream` | Delivers generated text chunks, generation metrics, completion, and errors without buffering the whole reply. |
| Model assets | JSON and Safetensors files | Provide model configuration, tokenizer, and weights from the local model directory. |
| GPU execution | Candle CUDA feature plus NVIDIA CUDA runtime/driver | Executes Candle operations on CUDA GPU 0 when the binary has CUDA support and CUDA initializes. The project does not contain handwritten CUDA kernels. |
| GPU telemetry | `nvidia-smi` command output | Supplies host GPU name, utilization, VRAM use, and temperature; these are GPU-wide measurements. |

The UI is a single `frontend/index.html` file. Rust embeds it at compile time
with `include_str!`, so the chat app does not need a separate frontend server,
JavaScript package manager, or asset build step.

## Runtime architecture

```mermaid
flowchart LR
    Browser["Browser<br/>HTML + CSS + JavaScript"]
    Router["Rust local_chat<br/>Axum routes + Tokio runtime"]
    State["Shared AppState<br/>resident model + device state"]
    Inference["Rust inference<br/>tokenizer + Candle Llama + KV cache"]
    Assets["Local model files<br/>config.json + tokenizer.json + model.safetensors"]
    CPU["Host CPU / RAM"]
    CUDA["CUDA GPU 0<br/>NVIDIA driver + CUDA runtime"]
    Nvsmi["nvidia-smi<br/>host telemetry command"]

    Browser -->|"GET /"| Router
    Router -->|"embedded index.html"| Browser
    Browser -->|"/health, GET /api/device"| Router
    Router -->|"health + device JSON"| Browser
    Browser -->|"POST /api/device"| Router
    Browser -->|"POST /v1/chat/completions<br/>JSON, stream=true"| Router
    Router --> State
    State --> Inference
    Assets -->|"tokenizer + config + mmap weights"| Inference
    Inference -->|"CPU build or selected CPU"| CPU
    Inference -->|"CUDA feature + selected CUDA"| CUDA
    Router -->|"GET /api/gpu"| Nvsmi
    Nvsmi -->|"JSON metrics"| Router
    Router -->|"GPU metrics JSON"| Browser
    Router -->|"SSE text, metrics, [DONE]"| Browser
    Router -->|"SSE error if generation fails"| Browser
```

### Startup and resident model

1. `local_chat` parses `--model`, `--listen`, and `--device`. The defaults are
   the repository's SmolLM2 model directory, `127.0.0.1:8081`, and `auto`.
2. Before opening the HTTP listener, Rust loads the tokenizer, model
   configuration, and Safetensors weights. Candle constructs the Llama model
   on the selected device. With `auto`, CUDA GPU 0 is attempted first and CPU
   is used if CUDA initialization fails. Explicit `--device cuda` requires a
   CUDA-enabled build and a working CUDA device.
3. The loaded model is retained in shared server state. Ordinary chat requests
   reuse it; each generation creates its own KV cache and sampling state.
   Neither the model weights nor tokenizer are reloaded for every message.
4. The UI requests `/health` and `/api/device` on startup. It polls `/api/gpu`
   every two seconds independently of the inference device.

### Chat request and streaming path

1. The browser sends the full conversation history as JSON to
   `POST /v1/chat/completions`. It requests streaming and supports `system`,
   `user`, and `assistant` roles; the server accepts 1 through 512 output
   tokens.
2. Axum validates the request. Tokio moves synchronous model work to
   `spawn_blocking`, keeping inference off the async request executor.
3. Rust formats the conversation using the model's chat tokens, tokenizes it,
   and creates a per-request Candle KV cache on the same device as the model.
4. Candle runs the prompt and autoregressive decode loop. Each iteration
   computes logits, samples the next token, checks for an end-of-sequence
   token, and decodes stable text. The cache is reused within that generation.
5. As stable text becomes available, Rust writes SSE `data:` events to a
   bounded Tokio channel. Axum turns the channel receiver into a streamed HTTP
   response. The stream ends with a metrics event, a stop marker, and
   `data: [DONE]`; generation errors are sent as SSE error data.
6. JavaScript reads the response body incrementally with the Fetch API,
   `ReadableStream`, and `TextDecoder`, parses each SSE block, and appends text
   to the chat without waiting for the full completion.

```mermaid
sequenceDiagram
    participant UI as Browser JavaScript
    participant HTTP as Axum / Tokio
    participant Model as Resident Rust model
    participant Device as Candle CPU or CUDA

    UI->>HTTP: POST /v1/chat/completions (JSON, stream=true)
    HTTP->>HTTP: Validate roles and token limit
    HTTP->>Model: spawn_blocking; acquire model mutex
    Model->>Model: Format history and tokenize prompt
    Model->>Model: Create per-request KV cache
    loop Prompt and token-by-token decode
        Model->>Device: Tensor forward pass
        Device-->>Model: Logits
        Model->>Model: Sample token and decode stable text
        Model-->>HTTP: Text through bounded channel
        HTTP-->>UI: SSE content chunk
    end
    Model-->>HTTP: Generation metrics
    HTTP-->>UI: SSE metrics, stop marker, [DONE]
```

## Device selection and concurrency

- The UI sends `POST /api/device` with `{"device":"cpu"}` or
  `{"device":"cuda"}`. `auto` is a startup choice, not a switch target.
- CUDA switching is reported as unavailable when the server was compiled
  without the `cuda` Cargo feature.
- A device switch is serialized. The server loads a candidate model on the
  requested device in a blocking task, then replaces the resident model only
  after loading succeeds. A failed load leaves the current model active.
- The model is protected by a synchronous mutex. Generation holds that lock,
  so requests to this process share one resident model and inference runs one
  generation at a time. Device switching also waits to replace the model until
  any generation using it releases the lock.
- Loading a replacement before swapping can temporarily require memory for
  both the existing model and the candidate. This is a device-switch cost, not
  a per-request cost.

## Metrics and their source

| Displayed value | Source |
|---|---|
| Time to first visible token | Browser `performance.now()`, measured from submit to the first streamed content. Includes local HTTP and browser handling time. |
| Complete response time | Browser elapsed time from submit until the SSE response completes. |
| Decode speed and output token count | Rust generation metrics sent in the SSE `metrics` event. |
| GPU utilization, VRAM, temperature, GPU name | `/api/gpu` executes `nvidia-smi`; the values describe the GPU as a whole, not only this process. |
| Active inference device | `/api/device` and `/health` report the device selected for the resident model. |

GPU telemetry is independent from model placement: `/api/gpu` can report a
visible NVIDIA GPU even when inference is running on the CPU.

## Local API map

| Method and path | Purpose |
|---|---|
| `GET /` | Return the embedded chat page. |
| `GET /health` | Report server readiness, model name, and active device. |
| `GET /api/device` | Report active device and whether this binary includes CUDA support. |
| `POST /api/device` | Load and activate the model on CPU or CUDA GPU 0. |
| `GET /api/gpu` | Return parsed `nvidia-smi` telemetry. |
| `POST /v1/chat/completions` | Validate a chat request and stream generated text and metrics as SSE. |

## Build and run

CPU:

```bash
cargo run --release --bin local_chat -- --device cpu
```

CUDA-enabled build and run:

```bash
cargo run --release --features cuda --bin local_chat -- --device cuda
```

The CUDA build needs a supported NVIDIA driver and CUDA Toolkit. The active
device shown by the app is the source of truth for where model inference runs;
GPU telemetry alone does not establish that inference uses CUDA.
