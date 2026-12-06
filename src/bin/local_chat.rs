use std::{
    convert::Infallible,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use anyhow::{Context, anyhow, bail};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::{Response, StatusCode, header},
    response::IntoResponse,
    routing::{get, post},
};
use clap::Parser;
use futures_util::stream;
use rusty_inference::local_inference::{ChatMessage, DeviceChoice, LocalSmolModel};
use serde::{Deserialize, Serialize};
use tokio::{
    process::Command,
    sync::{Mutex as AsyncMutex, RwLock, mpsc},
};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

const DEFAULT_MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/SmolLM2-135M-Instruct");
const MAX_OUTPUT_TOKENS: usize = 512;

#[derive(Debug, Parser)]
#[command(about = "Serve a local SmolLM2 streaming chat application")]
struct Args {
    #[arg(long, default_value = DEFAULT_MODEL)]
    model: PathBuf,

    #[arg(long, default_value = "127.0.0.1:8081")]
    listen: SocketAddr,

    #[arg(long, value_enum, default_value_t = DeviceChoice::Auto)]
    device: DeviceChoice,
}

#[derive(Clone)]
struct AppState {
    model: Arc<Mutex<LocalSmolModel>>,
    model_dir: Arc<PathBuf>,
    device: Arc<RwLock<DeviceChoice>>,
    switch_lock: Arc<AsyncMutex<()>>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_stream")]
    stream: bool,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: &'static str,
    device: &'static str,
}

#[derive(Deserialize)]
struct DeviceSwitchRequest {
    device: DeviceChoice,
}

#[derive(Serialize)]
struct DeviceStatus {
    device: DeviceChoice,
    device_name: &'static str,
    cuda_enabled: bool,
}

#[derive(Serialize)]
struct GpuMetrics {
    name: String,
    utilization_percent: Option<u32>,
    memory_used_mib: Option<u64>,
    memory_total_mib: Option<u64>,
    temperature_c: Option<u32>,
}

#[derive(Serialize)]
struct GenerationSummary {
    output_tokens: usize,
    ttft_ms: Option<f64>,
    tokens_per_second: Option<f64>,
    total_ms: f64,
}

fn default_max_tokens() -> usize {
    128
}

fn default_stream() -> bool {
    true
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let model = LocalSmolModel::load(&args.model, args.device)
        .with_context(|| format!("failed to load model from {}", args.model.display()))?;
    let active_device = if model.is_cuda() {
        DeviceChoice::Cuda
    } else {
        DeviceChoice::Cpu
    };
    let device_name = model.device_name();
    let state = AppState {
        model: Arc::new(Mutex::new(model)),
        model_dir: Arc::new(args.model),
        device: Arc::new(RwLock::new(active_device)),
        switch_lock: Arc::new(AsyncMutex::new(())),
    };
    let app = Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/api/device", get(device_status).post(switch_device))
        .route("/api/gpu", get(gpu_metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("could not bind to {}", args.listen))?;

    info!(listen_addr = %args.listen, device = device_name, "local chat app ready");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("local chat server failed")
}

async fn shutdown_signal() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::error!(%error, "failed to listen for shutdown signal");
    }
}

async fn index() -> axum::response::Html<&'static str> {
    axum::response::Html(include_str!("../../frontend/index.html"))
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let device = *state.device.read().await;
    Json(HealthResponse {
        status: "ok",
        model: "SmolLM2-135M-Instruct",
        device: device_name(device),
    })
}

async fn device_status(State(state): State<AppState>) -> Json<DeviceStatus> {
    Json(device_status_for(*state.device.read().await))
}

async fn switch_device(
    State(state): State<AppState>,
    Json(request): Json<DeviceSwitchRequest>,
) -> Response<Body> {
    if request.device == DeviceChoice::Auto {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "Choose either cpu or cuda"})),
        )
            .into_response();
    }
    if request.device == DeviceChoice::Cuda && !cfg!(feature = "cuda") {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(serde_json::json!({
                "error": "GPU inference is unavailable because this server was built without CUDA. Rebuild with --features cuda."
            })),
        )
            .into_response();
    }

    let _switch_guard = state.switch_lock.lock().await;
    if *state.device.read().await == request.device {
        return Json(device_status_for(request.device)).into_response();
    }

    let model_dir = Arc::clone(&state.model_dir);
    let requested_device = request.device;
    let candidate = match tokio::task::spawn_blocking(move || {
        LocalSmolModel::load(model_dir.as_path(), requested_device)
    })
    .await
    {
        Ok(Ok(model)) => model,
        Ok(Err(error)) => {
            warn!(%error, "could not move local model to requested device");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": format!("Could not activate {}: {error:#}", device_name(request.device))})),
            )
                .into_response();
        }
        Err(error) => {
            warn!(%error, "device-switch model loading task failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "Model loading task failed"})),
            )
                .into_response();
        }
    };

    let model = Arc::clone(&state.model);
    let replace_result = tokio::task::spawn_blocking(move || {
        let mut active_model = model
            .lock()
            .map_err(|error| anyhow!("model lock was poisoned: {error}"))?;
        *active_model = candidate;
        Ok::<(), anyhow::Error>(())
    })
    .await;
    match replace_result {
        Ok(Ok(())) => {
            *state.device.write().await = request.device;
            Json(device_status_for(request.device)).into_response()
        }
        Ok(Err(error)) => {
            warn!(%error, "could not activate model on requested device");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "Could not activate the loaded model"})),
            )
                .into_response()
        }
        Err(error) => {
            warn!(%error, "device-switch model replacement task failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "Model activation task failed"})),
            )
                .into_response()
        }
    }
}

fn device_status_for(device: DeviceChoice) -> DeviceStatus {
    DeviceStatus {
        device,
        device_name: device_name(device),
        cuda_enabled: cfg!(feature = "cuda"),
    }
}

fn device_name(device: DeviceChoice) -> &'static str {
    match device {
        DeviceChoice::Cpu => "CPU",
        DeviceChoice::Cuda => "CUDA GPU 0",
        DeviceChoice::Auto => "automatic",
    }
}

async fn gpu_metrics() -> impl IntoResponse {
    let output = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .await
    {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            warn!(
                stderr = %String::from_utf8_lossy(&output.stderr).trim(),
                "nvidia-smi returned an error"
            );
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": "nvidia-smi could not read GPU metrics"})),
            )
                .into_response();
        }
        Err(error) => {
            warn!(%error, "could not run nvidia-smi");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": "nvidia-smi is unavailable"})),
            )
                .into_response();
        }
    };

    match parse_gpu_metrics(&String::from_utf8_lossy(&output.stdout)) {
        Ok(metrics) => (StatusCode::OK, Json(metrics)).into_response(),
        Err(error) => {
            warn!(%error, "could not parse nvidia-smi output");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": "could not parse GPU metrics"})),
            )
                .into_response()
        }
    }
}

fn parse_gpu_metrics(output: &str) -> anyhow::Result<GpuMetrics> {
    let line = output
        .lines()
        .next()
        .ok_or_else(|| anyhow!("nvidia-smi returned no GPU rows"))?;
    let fields = line.split(',').map(str::trim).collect::<Vec<_>>();
    if fields.len() != 5 {
        bail!("expected five GPU metric fields, received {}", fields.len());
    }
    Ok(GpuMetrics {
        name: fields[0].to_owned(),
        utilization_percent: fields[1].parse().ok(),
        memory_used_mib: fields[2].parse().ok(),
        memory_total_mib: fields[3].parse().ok(),
        temperature_c: fields[4].parse().ok(),
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Response<Body> {
    if !request.stream {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "stream must be true"})),
        )
            .into_response();
    }
    if request.messages.is_empty()
        || request
            .messages
            .iter()
            .any(|message| !matches!(message.role.as_str(), "system" | "user" | "assistant"))
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(
                serde_json::json!({"error": "messages must use system, user, or assistant roles"}),
            ),
        )
            .into_response();
    }
    if request.max_tokens == 0 || request.max_tokens > MAX_OUTPUT_TOKENS {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("max_tokens must be between 1 and {MAX_OUTPUT_TOKENS}")
            })),
        )
            .into_response();
    }

    let (sender, receiver) = mpsc::channel::<Bytes>(32);
    let model = state.model;
    tokio::task::spawn_blocking(move || {
        let result = model
            .lock()
            .map_err(|error| anyhow!("model lock was poisoned: {error}"))
            .and_then(|model| {
                let mut send_content = |content: &str| {
                    let chunk = serde_json::json!({
                        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]
                    });
                    send_sse(&sender, &format!("data: {chunk}\n\n"))
                };
                model.generate(&request.messages, request.max_tokens, 42, &mut send_content)
            });

        match result {
            Ok(metrics) => {
                let summary = GenerationSummary {
                    output_tokens: metrics.output_tokens,
                    ttft_ms: metrics.ttft.map(|value| value.as_secs_f64() * 1000.0),
                    tokens_per_second: metrics.tokens_per_second,
                    total_ms: metrics.total_time.as_secs_f64() * 1000.0,
                };
                if let Ok(json) = serde_json::to_string(&summary) {
                    let _ = send_sse(&sender, &format!("event: metrics\ndata: {json}\n\n"));
                }
                let _ = send_sse(
                    &sender,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                );
            }
            Err(error) => {
                warn!(%error, "local chat generation failed");
                let payload = serde_json::json!({"error": error.to_string()});
                let _ = send_sse(&sender, &format!("data: {payload}\n\n"));
            }
        }
        let _ = send_sse(&sender, "data: [DONE]\n\n");
    });

    let body = Body::from_stream(stream::unfold(receiver, |mut receiver| async move {
        receiver
            .recv()
            .await
            .map(|bytes| (Ok::<Bytes, Infallible>(bytes), receiver))
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache, no-transform")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(body)
        .unwrap_or_else(|error| {
            warn!(%error, "failed to construct chat stream response");
            Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Body::empty())
                .expect("static response builder is valid")
        })
}

fn send_sse(sender: &mpsc::Sender<Bytes>, event: &str) -> anyhow::Result<()> {
    sender
        .blocking_send(Bytes::from(event.to_owned()))
        .map_err(|_| anyhow!("chat client disconnected"))
}

#[cfg(test)]
mod tests {
    use super::parse_gpu_metrics;

    #[test]
    fn parses_gpu_metrics_and_unavailable_fields() {
        let metrics = parse_gpu_metrics("NVIDIA RTX 3050, 7, 120, 4096, N/A\n").unwrap();
        assert_eq!(metrics.name, "NVIDIA RTX 3050");
        assert_eq!(metrics.utilization_percent, Some(7));
        assert_eq!(metrics.memory_used_mib, Some(120));
        assert_eq!(metrics.memory_total_mib, Some(4096));
        assert_eq!(metrics.temperature_c, None);
    }

    #[test]
    fn rejects_incomplete_gpu_metrics() {
        assert!(parse_gpu_metrics("GPU, 2, 100\n").is_err());
    }
}
