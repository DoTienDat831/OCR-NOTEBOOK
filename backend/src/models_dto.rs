use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfoDto {
    pub id: String,
    pub name: String,
    pub arch: String,
    pub lang_key: String,
    pub onnx_file: String,
    pub charset_file: String,
    pub img_height: usize,
    pub max_width: usize,
    pub line_level: bool,
    pub size_mb: f64,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: String,
    pub ocr_available: bool,
    pub ocr_engine: String,
    pub available_models: HashMap<String, bool>,
    pub models_by_language: HashMap<String, Vec<ModelInfoDto>>,
    pub default_models: HashMap<String, Option<String>>,
    pub craft_jap_available: bool,
    pub dbnet_novel_available: bool,
    pub yolo_manga_available: bool,
    pub onnxruntime_installed: bool,
    pub modes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsResponse {
    pub models: HashMap<String, Vec<ModelInfoDto>>,
    pub defaults: HashMap<String, Option<String>>,
    pub craft_jap_available: bool,
    pub dbnet_novel_available: bool,
}

fn default_lang() -> String {
    "ja".to_string()
}
fn default_scan_mode() -> String {
    "craft_jap".to_string()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetectRegionRequest {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default = "default_scan_mode")]
    pub scan_mode: String,
    #[serde(default)]
    pub min_confidence: f32,
    #[serde(default = "default_true")]
    pub include_stages: bool,
    #[serde(default = "default_true")]
    pub run_ocr: bool,
    #[serde(default)]
    pub coarse_to_fine: bool,
    #[serde(default)]
    pub classical_cv: bool,
    #[serde(default = "default_true")]
    pub auto_correct: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetectImageRequest {
    pub image_base64: String,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default = "default_scan_mode")]
    pub scan_mode: String,
    #[serde(default)]
    pub min_confidence: f32,
    #[serde(default = "default_true")]
    pub include_stages: bool,
    #[serde(default = "default_true")]
    pub run_ocr: bool,
    #[serde(default)]
    pub coarse_to_fine: bool,
    #[serde(default)]
    pub classical_cv: bool,
    #[serde(default = "default_true")]
    pub auto_correct: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OcrCropRequest {
    pub image_base64: String,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default = "default_scan_mode")]
    pub scan_mode: String,
    #[serde(default)]
    pub is_vertical: Option<bool>,
    #[serde(default)]
    pub classical_cv: bool,
    #[serde(default = "default_true")]
    pub auto_correct: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BoxCoordInput {
    pub id: String,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerecognizeBoxesRequest {
    pub image_base64: String,
    pub boxes: Vec<BoxCoordInput>,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default = "default_scan_mode")]
    pub scan_mode: String,
    #[serde(default)]
    pub min_confidence: f32,
    #[serde(default)]
    pub coarse_to_fine: bool,
    #[serde(default)]
    pub classical_cv: bool,
    #[serde(default = "default_true")]
    pub auto_correct: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RawBoxDto {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrBoxDto {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub text: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageImageDto {
    pub key: String,
    pub label: String,
    pub image_base64: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CvMetricsDto {
    pub enabled: bool,
    pub sharpness_before: f64,
    pub sharpness_after: f64,
    pub unsharp_amount: f64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DetectResponse {
    pub boxes: Vec<OcrBoxDto>,
    pub detected_boxes: Vec<RawBoxDto>,
    pub image_width: u32,
    pub image_height: u32,
    pub image_base64: Option<String>,
    pub stages: Vec<StageImageDto>,
    pub cv_stages: Vec<StageImageDto>,
    pub cv_metrics: CvMetricsDto,
    pub elapsed_ms: f64,
    pub resolved_mode: String,
    pub ocr_enabled: bool,
    pub ocr_engine: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrCropResponse {
    pub text: String,
    pub confidence: f64,
    pub elapsed_ms: f64,
    pub ocr_engine: String,
    pub resolved_mode: String,
    pub sub_box_count: usize,
    pub is_vertical: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RerecognizeResponse {
    pub boxes: Vec<OcrBoxDto>,
    pub cv_stages: Vec<StageImageDto>,
    pub cv_metrics: CvMetricsDto,
    pub elapsed_ms: f64,
    pub ocr_engine: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FuriganaRequest {
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FuriganaPartDto {
    pub text: String,
    pub ruby: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FuriganaTokenDto {
    pub surface: String,
    pub reading: String,
    pub has_kanji: bool,
    pub pos: String,
    pub clickable: bool,
    pub parts: Vec<FuriganaPartDto>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FuriganaResponse {
    pub tokens: Vec<FuriganaTokenDto>,
    pub reading: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JlptBatchRequest {
    pub words: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JlptBatchResponse {
    pub levels: HashMap<String, Option<i32>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NotebookDto {
    pub id: i64,
    pub title: String,
    pub description: String,
    pub created_at: String,
    pub updated_at: String,
    pub word_count: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VocabItemDto {
    pub id: i64,
    pub notebook_id: i64,
    pub word: String,
    pub kind: String,
    pub meaning: String,
    pub reading: String,
    pub note: String,
    pub source_sentence: String,
    pub jlpt: Option<i32>,
    pub created_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NotebookCreateRequest {
    pub title: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NotebookUpdateRequest {
    pub title: String,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VocabCreateRequest {
    pub word: String,
    #[serde(default)]
    pub meaning: String,
    #[serde(default = "default_vocab_kind")]
    pub kind: String,
    #[serde(default)]
    pub reading: String,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub source_sentence: String,
    #[serde(default)]
    pub jlpt: Option<i32>,
}

fn default_vocab_kind() -> String {
    "vocab".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct VocabUpdateRequest {
    #[serde(default)]
    pub word: Option<String>,
    #[serde(default)]
    pub meaning: Option<String>,
    #[serde(default)]
    pub reading: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub jlpt: Option<Option<i32>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InspectSvtrRequest {
    pub image_base64: String,
    pub boxes: Vec<BoxCoordInput>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default = "default_scan_mode")]
    pub scan_mode: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectSvtrStepDto {
    pub step: usize,
    pub token: String,
    pub is_blank: bool,
    pub is_duplicate: bool,
    pub is_emitted: bool,
    pub prob: f64,
    pub second_token: String,
    pub second_prob: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectSvtrBoxDto {
    pub id: String,
    pub index: usize,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub orig_width: u32,
    pub orig_height: u32,
    pub rotated_vertical: bool,
    pub bg_median: f64,
    pub is_dark_bg: bool,
    pub used_invert: bool,
    pub used_fallback: bool,
    pub tensor_channels: usize,
    pub tensor_height: usize,
    pub tensor_width: usize,
    pub t_steps: usize,
    pub text: String,
    pub confidence: f64,
    pub crop_base64: String,
    pub preprocessed_base64: String,
    pub timeline_overlay_base64: String,
    pub steps: Vec<InspectSvtrStepDto>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectSvtrResponse {
    pub model_id: String,
    pub vocab_size: usize,
    pub img_height: usize,
    pub max_width: usize,
    pub elapsed_ms: f64,
    pub items: Vec<InspectSvtrBoxDto>,
}
