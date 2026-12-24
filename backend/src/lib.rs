pub mod capture;
pub mod cv;
pub mod db;
pub mod detectors;
pub mod models_dto;
pub mod nlp;
pub mod recognizers;
pub mod routes;
pub mod state;

use axum::{
    extract::DefaultBodyLimit,
    routing::{get, post, put},
    Router,
};
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use tower_http::cors::{Any, CorsLayer};

pub use state::{AppState, BackendConfig};

pub fn ort_env() -> Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| {
        ort::init()
            .build()
            .map_err(|e| format!("Không khởi tạo được ONNX Runtime Environment: {e}"))
    }) {
        Ok(env) => Ok(env),
        Err(msg) => Err(msg.clone()),
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/health", get(routes::health))
        .route("/api/models", get(routes::list_models))
        .route("/api/detect-region", post(routes::detect_region))
        .route("/api/detect-image", post(routes::detect_image))
        .route("/api/ocr-crop", post(routes::ocr_crop))
        .route("/api/rerecognize-boxes", post(routes::rerecognize_boxes))
        .route("/api/inspect-svtr", post(routes::inspect_svtr))
        .route("/api/notebooks", get(routes::get_notebooks).post(routes::create_notebook))
        .route(
            "/api/notebooks/{notebook_id}",
            put(routes::update_notebook).delete(routes::delete_notebook),
        )
        .route(
            "/api/notebooks/{notebook_id}/words",
            get(routes::get_notebook_words).post(routes::add_notebook_word),
        )
        .route(
            "/api/notebooks/words/{word_id}",
            put(routes::update_notebook_word).delete(routes::delete_notebook_word),
        )
        .route("/api/furigana", post(routes::generate_furigana))
        .route("/api/jlpt", post(routes::lookup_jlpt_levels))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024)) // 64 MB for high-res base64 images
        .layer(cors)
        .with_state(state)
}

pub async fn serve(cfg: BackendConfig) -> Result<(), String> {
    let state = AppState::init(&cfg)?;
    let router = build_router(state);
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .map_err(|e| format!("Địa chỉ bind không hợp lệ: {e}"))?;

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("Không thể bind port {addr}: {e}"))?;

    eprintln!(
        "[OCR Notebook Rust Backend] Listening on http://{} (models={}, data={})",
        addr,
        cfg.models_dir.display(),
        cfg.data_dir.display()
    );

    axum::serve(listener, router)
        .await
        .map_err(|e| format!("Axum server error: {e}"))
}

/// Spawn the Pure Rust Axum backend on a dedicated background Tokio runtime thread
/// (ideal for embedding directly inside Tauri so 1 click launches the entire app!).
pub fn spawn_embedded_server(cfg: BackendConfig) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                eprintln!("[OCR Notebook Rust Backend] Failed to create Tokio runtime: {e}");
                return;
            }
        };
        rt.block_on(async move {
            if let Err(e) = serve(cfg).await {
                eprintln!("[OCR Notebook Rust Backend] Server exited with error: {e}");
            }
        });
    });
}
