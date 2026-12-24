use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::db::NotebookStore;
use crate::detectors::DetectorManager;
use crate::nlp::furigana::FuriganaService;
use crate::nlp::ja_corrector::JaCorrectorService;
use crate::nlp::jlpt::JlptService;
use crate::recognizers::ModelManager;

#[derive(Debug, Clone)]
pub struct BackendConfig {
    pub host: String,
    pub port: u16,
    pub models_dir: PathBuf,
    pub data_dir: PathBuf,
}

impl BackendConfig {
    /// Resolve `models_dir` and `data_dir` from env vars, explicit hints, or sensible workspace defaults.
    pub fn discover(resource_dir: Option<&Path>, app_data_dir: Option<&Path>) -> Self {
        let host = std::env::var("OCR_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = std::env::var("OCR_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(8765);

        let models_dir = std::env::var("OCR_MODELS_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let mut candidates: Vec<PathBuf> = Vec::new();
                if let Some(res) = resource_dir {
                    candidates.push(res.join("models"));
                }
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        candidates.push(dir.join("models"));
                    }
                }
                if let Ok(cwd) = std::env::current_dir() {
                    candidates.push(cwd.join("models"));
                    candidates.push(cwd.join("backend").join("models"));
                    candidates.push(cwd.join("..").join("backend").join("models"));
                    candidates.push(cwd.join("..").join("..").join("backend").join("models"));
                    candidates.push(
                        cwd.join("..")
                            .join("..")
                            .join("CV-Project")
                            .join("backend")
                            .join("models"),
                    );
                    candidates.push(
                        cwd.join("..")
                            .join("..")
                            .join("..")
                            .join("CV-Project")
                            .join("backend")
                            .join("models"),
                    );
                }
                candidates.into_iter().find(|p| p.join("jap").is_dir() || p.join("craft").is_dir())
            })
            .unwrap_or_else(|| PathBuf::from("models"));

        let data_dir = std::env::var("OCR_DATA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| app_data_dir.map(|p| p.join("data")))
            .unwrap_or_else(|| PathBuf::from("data"));

        Self {
            host,
            port,
            models_dir,
            data_dir,
        }
    }
}

pub struct AppState {
    pub models_dir: PathBuf,
    pub data_dir: PathBuf,
    pub detectors: DetectorManager,
    pub recognizers: ModelManager,
    pub notebooks: NotebookStore,
    pub furigana: Arc<FuriganaService>,
    pub ja_corrector: Arc<JaCorrectorService>,
    pub jlpt: Arc<JlptService>,
}

impl AppState {
    pub fn init(cfg: &BackendConfig) -> Result<Arc<Self>, String> {
        std::fs::create_dir_all(&cfg.data_dir)
            .map_err(|e| format!("Không tạo được data_dir ({}): {e}", cfg.data_dir.display()))?;

        // Seed jlpt_cache.json if present next to models/data and target does not exist yet
        let target_jlpt = cfg.data_dir.join("jlpt_cache.json");
        if !target_jlpt.is_file() {
            if let Some(parent) = cfg.models_dir.parent() {
                let bundled_jlpt = parent.join("data").join("jlpt_cache.json");
                if bundled_jlpt.is_file() {
                    let _ = std::fs::copy(&bundled_jlpt, &target_jlpt);
                }
            }
        }

        let notebooks = NotebookStore::open(&cfg.data_dir.join("notebooks.db"))?;
        let detectors = DetectorManager::new(&cfg.models_dir);
        let recognizers = ModelManager::new(&cfg.models_dir);
        let furigana = Arc::new(FuriganaService::new());
        let ja_corrector = Arc::new(JaCorrectorService::new(&cfg.models_dir));
        let jlpt = Arc::new(JlptService::new(&target_jlpt));

        Ok(Arc::new(Self {
            models_dir: cfg.models_dir.clone(),
            data_dir: cfg.data_dir.clone(),
            detectors,
            recognizers,
            notebooks,
            furigana,
            ja_corrector,
            jlpt,
        }))
    }
}
