use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use image::RgbImage;
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::capture::grab_screen_region;
use crate::cv::{
    decode_base64_to_rgb, encode_rgb_to_png_base64, enhance_image_classical_cv, measure_sharpness,
};
use crate::detectors::{crop_text_regions, Box4};
use crate::models_dto::*;
use crate::recognizers::Recognizer;
use crate::state::AppState;

pub struct ApiError {
    status: StatusCode,
    detail: String,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            detail: msg.into(),
        }
    }
    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            detail: msg.into(),
        }
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            detail: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "detail": self.detail }))).into_response()
    }
}

pub async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let avail = state.recognizers.available_models();
    let all_models = state.recognizers.list_all_models();
    let defaults = state.recognizers.get_default_models();
    let ready = avail.values().any(|&v| v);
    let engines: Vec<String> = defaults
        .values()
        .flatten()
        .map(|mid| format!("{mid}_onnx"))
        .collect();

    Json(HealthResponse {
        status: "ok".to_string(),
        ocr_available: ready,
        ocr_engine: if engines.is_empty() {
            "none".to_string()
        } else {
            engines.join(",")
        },
        available_models: avail,
        models_by_language: all_models,
        default_models: defaults,
        craft_jap_available: state.detectors.is_craft_available(),
        dbnet_novel_available: state.detectors.is_dbnet_available(),
        yolo_manga_available: state.detectors.is_yolo_available(),
        onnxruntime_installed: true,
        modes: state.detectors.modes(),
    })
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        models: state.recognizers.list_all_models(),
        defaults: state.recognizers.get_default_models(),
        craft_jap_available: state.detectors.is_craft_available(),
        dbnet_novel_available: state.detectors.is_dbnet_available(),
    })
}

fn recognize_single_crop_refined(
    state: &AppState,
    crop: &RgbImage,
    rec_arc: &Arc<Mutex<Recognizer>>,
    scan_mode: &str,
    is_vertical: bool,
) -> Result<(String, f32), String> {
    let is_2d = rec_arc
        .lock()
        .map_err(|e| e.to_string())?
        .is_2d_manga();
    if is_2d {
        return rec_arc
            .lock()
            .map_err(|e| e.to_string())?
            .recognize_crop(crop);
    }

    if is_vertical {
        let mut guard = rec_arc.lock().map_err(|e| e.to_string())?;
        let (mut text, mut conf) = guard.recognize_region(crop, true)?;
        if text.is_empty() {
            (text, conf) = guard.recognize_crop(crop)?;
        }
        return Ok((text.trim().to_string(), conf));
    }

    let refine_mode = if state.detectors.is_craft_available() {
        "craft_jap"
    } else {
        scan_mode
    };
    let (sub_boxes, _, _) = state
        .detectors
        .detect_by_mode(crop, refine_mode, false)
        .unwrap_or_else(|_| (Vec::new(), Vec::new(), refine_mode.to_string()));

    let mut parts = Vec::new();
    let mut confs = Vec::new();
    let mut guard = rec_arc.lock().map_err(|e| e.to_string())?;

    if !sub_boxes.is_empty() {
        let sub_crops = crop_text_regions(crop, &sub_boxes, 6);
        for sc in &sub_crops {
            let (mut pt, mut pc) = guard.recognize_region(sc, is_vertical)?;
            if pt.is_empty() {
                (pt, pc) = guard.recognize_crop(sc)?;
            }
            if !pt.trim().is_empty() {
                parts.push(pt.trim().to_string());
                confs.push(pc);
            }
        }
    }

    if parts.is_empty() {
        let (mut ft, mut fc) = guard.recognize_region(crop, is_vertical)?;
        if ft.is_empty() {
            (ft, fc) = guard.recognize_crop(crop)?;
        }
        if !ft.trim().is_empty() {
            parts.push(ft.trim().to_string());
            confs.push(fc);
        }
    }

    if parts.is_empty() {
        return Ok((String::new(), 0.0));
    }
    let text = parts.join("").trim().to_string();
    let conf = confs.iter().sum::<f32>() / confs.len() as f32;
    Ok((text, conf))
}

#[allow(clippy::too_many_arguments)]
fn process_image_sync(
    state: &AppState,
    img: &RgbImage,
    scan_mode: &str,
    min_confidence: f32,
    language: &str,
    model_name: Option<&str>,
    include_base64: bool,
    include_stages: bool,
    run_ocr: bool,
    coarse_to_fine: bool,
    classical_cv: bool,
    auto_correct: bool,
) -> Result<DetectResponse, ApiError> {
    let t0 = Instant::now();
    let (w, h) = img.dimensions();

    let (ocr_source_img, cv_stages, cv_metrics) = if classical_cv {
        enhance_image_classical_cv(img, include_stages)
    } else {
        let orig_sharp = (measure_sharpness(img) * 10.0).round() / 10.0;
        (
            img.clone(),
            Vec::new(),
            CvMetricsDto {
                enabled: false,
                sharpness_before: orig_sharp,
                sharpness_after: orig_sharp,
                unsharp_amount: 0.0,
                elapsed_ms: 0.0,
            },
        )
    };

    let (boxes, stages, resolved_mode) = state
        .detectors
        .detect_by_mode(img, scan_mode, include_stages)
        .map_err(ApiError::internal)?;
    let is_vertical = resolved_mode == "dbnet_novel";

    let detected_boxes: Vec<RawBoxDto> = boxes
        .iter()
        .map(|&[x1, y1, x2, y2]| RawBoxDto { x1, y1, x2, y2 })
        .collect();

    let mut output_boxes: Vec<OcrBoxDto> = Vec::new();
    let mut ocr_engine = "none".to_string();

    if run_ocr {
        let (rec_arc, eng) = state
            .recognizers
            .get_recognizer(language, model_name)
            .map_err(|e| {
                ApiError::internal(format!(
                    "Không nạp được model OCR ONNX ({language}/{}): {e}",
                    model_name.unwrap_or("default")
                ))
            })?;
        ocr_engine = eng;

        let is_2d = rec_arc
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?
            .is_2d_manga();
        let use_refine = coarse_to_fine && !is_2d;
        let outer_pad = if use_refine { 10 } else { 6 };
        let crops = crop_text_regions(&ocr_source_img, &boxes, outer_pad);

        for (&[x1, y1, x2, y2], crop) in boxes.iter().zip(crops.iter()) {
            let (text, conf) = if use_refine {
                recognize_single_crop_refined(state, crop, &rec_arc, scan_mode, is_vertical)
                    .map_err(ApiError::internal)?
            } else {
                let mut guard = rec_arc
                    .lock()
                    .map_err(|e| ApiError::internal(e.to_string()))?;
                let (mut t, mut c) = guard
                    .recognize_region(crop, is_vertical)
                    .map_err(ApiError::internal)?;
                if t.is_empty() {
                    (t, c) = guard.recognize_crop(crop).map_err(ApiError::internal)?;
                }
                (t, c)
            };

            let cleaned = text.trim().to_string();
            if cleaned.is_empty() || conf < min_confidence {
                continue;
            }
            let final_text = if auto_correct {
                state.ja_corrector.correct_line(&cleaned)
            } else {
                cleaned
            };
            output_boxes.push(OcrBoxDto {
                id: None,
                x1,
                y1,
                x2,
                y2,
                text: final_text,
                confidence: ((conf as f64) * 10000.0).round() / 10000.0,
            });
        }
    } else {
        for b in &detected_boxes {
            output_boxes.push(OcrBoxDto {
                id: None,
                x1: b.x1,
                y1: b.y1,
                x2: b.x2,
                y2: b.y2,
                text: String::new(),
                confidence: 1.0,
            });
        }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    Ok(DetectResponse {
        boxes: output_boxes,
        detected_boxes,
        image_width: w,
        image_height: h,
        image_base64: if include_base64 {
            Some(encode_rgb_to_png_base64(img))
        } else {
            None
        },
        stages: if include_stages { stages } else { Vec::new() },
        cv_stages: if include_stages { cv_stages } else { Vec::new() },
        cv_metrics,
        elapsed_ms,
        resolved_mode,
        ocr_enabled: ocr_engine != "none",
        ocr_engine,
    })
}

pub async fn detect_region(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetectRegionRequest>,
) -> Result<Json<DetectResponse>, ApiError> {
    if req.width == 0 || req.height == 0 {
        return Err(ApiError::bad_request("Kích thước vùng chụp không hợp lệ."));
    }
    let res = tokio::task::spawn_blocking(move || {
        let img = grab_screen_region(req.x, req.y, req.width, req.height)
            .map_err(ApiError::bad_request)?;
        process_image_sync(
            &state,
            &img,
            &req.scan_mode,
            req.min_confidence,
            &req.language,
            req.model_name.as_deref(),
            true,
            req.include_stages,
            req.run_ocr,
            req.coarse_to_fine,
            req.classical_cv,
            req.auto_correct,
        )
    })
    .await
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    Ok(Json(res))
}

pub async fn detect_image(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetectImageRequest>,
) -> Result<Json<DetectResponse>, ApiError> {
    let res = tokio::task::spawn_blocking(move || {
        let img = decode_base64_to_rgb(&req.image_base64).map_err(ApiError::bad_request)?;
        process_image_sync(
            &state,
            &img,
            &req.scan_mode,
            req.min_confidence,
            &req.language,
            req.model_name.as_deref(),
            false,
            req.include_stages,
            req.run_ocr,
            req.coarse_to_fine,
            req.classical_cv,
            req.auto_correct,
        )
    })
    .await
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    Ok(Json(res))
}

pub async fn ocr_crop(
    State(state): State<Arc<AppState>>,
    Json(req): Json<OcrCropRequest>,
) -> Result<Json<OcrCropResponse>, ApiError> {
    let res = tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let img = decode_base64_to_rgb(&req.image_base64).map_err(ApiError::bad_request)?;
        let (w, h) = img.dimensions();
        let ocr_img = if req.classical_cv {
            enhance_image_classical_cv(&img, false).0
        } else {
            img.clone()
        };

        let (rec_arc, ocr_engine) = state
            .recognizers
            .get_recognizer(&req.language, req.model_name.as_deref())
            .map_err(ApiError::internal)?;

        let is_2d = rec_arc
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?
            .is_2d_manga();
        if is_2d {
            let (raw_text, conf) = rec_arc
                .lock()
                .map_err(|e| ApiError::internal(e.to_string()))?
                .recognize_crop(&ocr_img)
                .map_err(ApiError::internal)?;
            let text = if req.auto_correct {
                state.ja_corrector.correct_line(raw_text.trim())
            } else {
                raw_text.trim().to_string()
            };
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            return Ok(OcrCropResponse {
                text,
                confidence: ((conf as f64) * 10000.0).round() / 10000.0,
                elapsed_ms,
                ocr_engine,
                resolved_mode: "manga_ocr_2d".to_string(),
                sub_box_count: 1,
                is_vertical: h > w,
            });
        }

        let (sub_boxes, _, resolved_mode) = state
            .detectors
            .detect_by_mode(&img, &req.scan_mode, false)
            .unwrap_or_else(|_| (Vec::new(), Vec::new(), req.scan_mode.clone()));

        let is_vertical = req
            .is_vertical
            .unwrap_or_else(|| resolved_mode == "dbnet_novel" || (h as f32 > w as f32 * 1.4));

        let mut parts = Vec::new();
        let mut confs = Vec::new();
        let mut guard = rec_arc
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?;

        if !sub_boxes.is_empty() {
            let sub_crops = crop_text_regions(&ocr_img, &sub_boxes, 6);
            for sc in &sub_crops {
                let (pt, pc) = guard
                    .recognize_region(sc, is_vertical)
                    .map_err(ApiError::internal)?;
                if !pt.trim().is_empty() {
                    parts.push(pt.trim().to_string());
                    confs.push(pc);
                }
            }
        }

        if parts.is_empty() {
            let (ft, fc) = guard
                .recognize_region(&ocr_img, is_vertical)
                .map_err(ApiError::internal)?;
            if !ft.trim().is_empty() {
                parts.push(ft.trim().to_string());
                confs.push(fc);
            }
        }

        let final_parts = if req.auto_correct {
            state.ja_corrector.correct_lines(&parts)
        } else {
            parts
        };
        let joiner = if is_vertical { "" } else { "\n" };
        let text = final_parts.join(joiner).trim().to_string();
        let conf = if confs.is_empty() {
            0.0
        } else {
            confs.iter().sum::<f32>() / confs.len() as f32
        };
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        Ok(OcrCropResponse {
            text,
            confidence: ((conf as f64) * 10000.0).round() / 10000.0,
            elapsed_ms,
            ocr_engine,
            resolved_mode,
            sub_box_count: sub_boxes.len(),
            is_vertical,
        })
    })
    .await
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    Ok(Json(res))
}

pub async fn rerecognize_boxes(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RerecognizeBoxesRequest>,
) -> Result<Json<RerecognizeResponse>, ApiError> {
    let res = tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let img = decode_base64_to_rgb(&req.image_base64).map_err(ApiError::bad_request)?;
        let (ocr_source_img, cv_stages, cv_metrics) = if req.classical_cv {
            enhance_image_classical_cv(&img, true)
        } else {
            let orig_sharp = (measure_sharpness(&img) * 10.0).round() / 10.0;
            (
                img.clone(),
                Vec::new(),
                CvMetricsDto {
                    enabled: false,
                    sharpness_before: orig_sharp,
                    sharpness_after: orig_sharp,
                    unsharp_amount: 0.0,
                    elapsed_ms: 0.0,
                },
            )
        };

        let (rec_arc, ocr_engine) = state
            .recognizers
            .get_recognizer(&req.language, req.model_name.as_deref())
            .map_err(ApiError::internal)?;

        let is_2d = rec_arc
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?
            .is_2d_manga();
        let use_refine = req.coarse_to_fine && !is_2d;
        let outer_pad = if use_refine { 10 } else { 6 };
        let is_vertical_mode = req.scan_mode == "dbnet_novel";

        let box_tuples: Vec<Box4> = req.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect();
        let crops = crop_text_regions(&ocr_source_img, &box_tuples, outer_pad);

        let mut output_boxes = Vec::new();
        for (meta, crop) in req.boxes.iter().zip(crops.iter()) {
            let bw = (meta.x2 - meta.x1).max(1) as f32;
            let bh = (meta.y2 - meta.y1).max(1) as f32;
            let is_vert = is_vertical_mode || bh > bw * 1.6;
            let (text, conf) = if use_refine {
                recognize_single_crop_refined(&state, crop, &rec_arc, &req.scan_mode, is_vert)
                    .map_err(ApiError::internal)?
            } else {
                let mut guard = rec_arc
                    .lock()
                    .map_err(|e| ApiError::internal(e.to_string()))?;
                let (mut t, mut c) = guard
                    .recognize_region(crop, is_vert)
                    .map_err(ApiError::internal)?;
                if t.is_empty() {
                    (t, c) = guard.recognize_crop(crop).map_err(ApiError::internal)?;
                }
                (t, c)
            };

            let cleaned = text.trim().to_string();
            if cleaned.is_empty() || conf < req.min_confidence {
                continue;
            }
            let final_text = if req.auto_correct {
                state.ja_corrector.correct_line(&cleaned)
            } else {
                cleaned
            };
            output_boxes.push(OcrBoxDto {
                id: Some(meta.id.clone()),
                x1: meta.x1,
                y1: meta.y1,
                x2: meta.x2,
                y2: meta.y2,
                text: final_text,
                confidence: ((conf as f64) * 10000.0).round() / 10000.0,
            });
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok(RerecognizeResponse {
            boxes: output_boxes,
            cv_stages,
            cv_metrics,
            elapsed_ms,
            ocr_engine,
        })
    })
    .await
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    Ok(Json(res))
}

// ==================== NOTEBOOK & VOCABULARY ENDPOINTS ====================

pub async fn get_notebooks(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let list = state.notebooks.list_notebooks().map_err(ApiError::internal)?;
    Ok(Json(json!({ "notebooks": list })))
}

pub async fn create_notebook(
    State(state): State<Arc<AppState>>,
    Json(req): Json<NotebookCreateRequest>,
) -> Result<Json<NotebookDto>, ApiError> {
    let created = state
        .notebooks
        .create_notebook(&req.title, &req.description)
        .map_err(ApiError::bad_request)?;
    Ok(Json(created))
}

pub async fn update_notebook(
    State(state): State<Arc<AppState>>,
    Path(notebook_id): Path<i64>,
    Json(req): Json<NotebookUpdateRequest>,
) -> Result<Json<NotebookDto>, ApiError> {
    let updated = state
        .notebooks
        .update_notebook(notebook_id, &req.title, req.description.as_deref())
        .map_err(ApiError::bad_request)?;
    match updated {
        Some(nb) => Ok(Json(nb)),
        None => Err(ApiError::not_found("Không tìm thấy notebook.")),
    }
}

pub async fn delete_notebook(
    State(state): State<Arc<AppState>>,
    Path(notebook_id): Path<i64>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let ok = state
        .notebooks
        .delete_notebook(notebook_id)
        .map_err(ApiError::internal)?;
    if !ok {
        return Err(ApiError::not_found("Không tìm thấy notebook."));
    }
    Ok(Json(json!({ "deleted": true, "id": notebook_id })))
}

pub async fn get_notebook_words(
    State(state): State<Arc<AppState>>,
    Path(notebook_id): Path<i64>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let words = state
        .notebooks
        .list_words(notebook_id)
        .map_err(ApiError::internal)?;
    Ok(Json(json!({ "words": words })))
}

pub async fn add_notebook_word(
    State(state): State<Arc<AppState>>,
    Path(notebook_id): Path<i64>,
    Json(req): Json<VocabCreateRequest>,
) -> Result<Json<VocabItemDto>, ApiError> {
    let res = state
        .notebooks
        .add_word(
            notebook_id,
            &req.word,
            &req.meaning,
            &req.kind,
            &req.reading,
            &req.note,
            &req.source_sentence,
            req.jlpt,
        )
        .map_err(ApiError::bad_request)?;
    match res {
        Ok(item) => Ok(Json(item)),
        Err(not_found_msg) => Err(ApiError::not_found(not_found_msg)),
    }
}

pub async fn update_notebook_word(
    State(state): State<Arc<AppState>>,
    Path(word_id): Path<i64>,
    Json(req): Json<VocabUpdateRequest>,
) -> Result<Json<VocabItemDto>, ApiError> {
    let updated = state
        .notebooks
        .update_word(
            word_id,
            req.word.as_deref(),
            req.meaning.as_deref(),
            req.reading.as_deref(),
            req.note.as_deref(),
            req.jlpt,
        )
        .map_err(ApiError::internal)?;
    match updated {
        Some(item) => Ok(Json(item)),
        None => Err(ApiError::not_found("Không tìm thấy từ vựng.")),
    }
}

pub async fn delete_notebook_word(
    State(state): State<Arc<AppState>>,
    Path(word_id): Path<i64>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let ok = state
        .notebooks
        .delete_word(word_id)
        .map_err(ApiError::internal)?;
    if !ok {
        return Err(ApiError::not_found("Không tìm thấy từ vựng."));
    }
    Ok(Json(json!({ "deleted": true, "id": word_id })))
}

// ==================== FURIGANA & JLPT ENDPOINTS ====================

pub async fn generate_furigana(
    State(state): State<Arc<AppState>>,
    Json(req): Json<FuriganaRequest>,
) -> Result<Json<FuriganaResponse>, ApiError> {
    if req.text.trim().is_empty() {
        return Err(ApiError::bad_request("Văn bản đầu vào trống."));
    }
    let res = state
        .furigana
        .annotate(&req.text)
        .map_err(ApiError::internal)?;
    Ok(Json(res))
}

pub async fn lookup_jlpt_levels(
    State(state): State<Arc<AppState>>,
    Json(req): Json<JlptBatchRequest>,
) -> Result<Json<JlptBatchResponse>, ApiError> {
    let levels = state
        .jlpt
        .lookup_batch(&req.words, Arc::clone(&state.furigana))
        .await;
    Ok(Json(JlptBatchResponse { levels }))
}

// ==================== SVTR VN INSPECTION ENDPOINT ====================

pub async fn inspect_svtr(
    State(state): State<Arc<AppState>>,
    Json(req): Json<InspectSvtrRequest>,
) -> Result<Json<InspectSvtrResponse>, ApiError> {
    let res = tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let img = decode_base64_to_rgb(&req.image_base64).map_err(ApiError::bad_request)?;
        if req.boxes.is_empty() {
            return Ok(InspectSvtrResponse {
                model_id: req
                    .model_name
                    .unwrap_or_else(|| "svtrv2_ja_vn_finetuned".to_string()),
                vocab_size: 0,
                img_height: 0,
                max_width: 0,
                elapsed_ms: 0.0,
                items: Vec::new(),
            });
        }

        let target_model = req
            .model_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("svtrv2_ja_vn_finetuned");

        let (rec_arc, resolved_id) = state
            .recognizers
            .get_recognizer("ja", Some(target_model))
            .map_err(|e| {
                ApiError::internal(format!(
                    "Không nạp được model SVTR VN ({target_model}): {e}"
                ))
            })?;

        let raw_coords: Vec<Box4> = req
            .boxes
            .iter()
            .map(|b| [b.x1, b.y1, b.x2, b.y2])
            .collect();
        let crops = crop_text_regions(&img, &raw_coords, 6);
        let is_vertical_mode = req.scan_mode == "dbnet_novel";

        let mut guard = rec_arc
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?;

        let mut vocab_size = 0usize;
        let mut img_height = 0usize;
        let mut max_width = 0usize;
        let mut items = Vec::with_capacity(req.boxes.len());

        for (idx, (box_in, crop)) in req.boxes.iter().zip(crops.iter()).enumerate() {
            let (cw, ch) = crop.dimensions();
            if cw < 4 || ch < 4 {
                continue;
            }
            let (work_crop, rotated_vertical) = if is_vertical_mode && ch > cw {
                (image::imageops::rotate270(crop), true)
            } else {
                (crop.clone(), false)
            };

            let (insp, vs, ih, mw) = guard
                .inspect_crop_svtr(&work_crop)
                .map_err(ApiError::internal)?;
            vocab_size = vs;
            img_height = ih;
            max_width = mw;

            let steps: Vec<InspectSvtrStepDto> = insp
                .decoded
                .steps
                .into_iter()
                .map(|s| InspectSvtrStepDto {
                    step: s.step,
                    token: s.token,
                    is_blank: s.is_blank,
                    is_duplicate: s.is_duplicate,
                    is_emitted: s.is_emitted,
                    prob: ((s.prob as f64) * 10000.0).round() / 10000.0,
                    second_token: s.second_token,
                    second_prob: ((s.second_prob as f64) * 10000.0).round() / 10000.0,
                })
                .collect();

            items.push(InspectSvtrBoxDto {
                id: box_in.id.clone(),
                index: idx + 1,
                x1: box_in.x1,
                y1: box_in.y1,
                x2: box_in.x2,
                y2: box_in.y2,
                orig_width: insp.orig_w,
                orig_height: insp.orig_h,
                rotated_vertical,
                bg_median: ((insp.bg_median as f64) * 10.0).round() / 10.0,
                is_dark_bg: insp.is_dark_bg,
                used_invert: insp.used_invert,
                used_fallback: insp.used_fallback,
                tensor_channels: insp.tensor_channels,
                tensor_height: insp.tensor_height,
                tensor_width: insp.tensor_width,
                t_steps: insp.decoded.t_steps,
                text: insp.decoded.text,
                confidence: ((insp.decoded.confidence as f64) * 10000.0).round() / 10000.0,
                crop_base64: insp.crop_base64,
                preprocessed_base64: insp.preprocessed_base64,
                timeline_overlay_base64: insp.timeline_overlay_base64,
                steps,
            });
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok(InspectSvtrResponse {
            model_id: resolved_id,
            vocab_size,
            img_height,
            max_width,
            elapsed_ms,
            items,
        })
    })
    .await
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    Ok(Json(res))
}
