use ocr_notebook_backend::{serve, BackendConfig};

#[tokio::main]
async fn main() {
    let cfg = BackendConfig::discover(None, None);
    if let Err(e) = serve(cfg).await {
        eprintln!("Fatal backend error: {e}");
        std::process::exit(1);
    }
}
