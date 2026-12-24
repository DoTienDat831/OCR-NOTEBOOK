use image::{imageops, Rgb, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::path::Path;

use crate::cv::encode_rgb_to_png_base64;
use crate::detectors::Box4;
use crate::models_dto::StageImageDto;

#[derive(Debug, Deserialize)]
struct YoloConfig {
    #[serde(default = "default_imgsz")]
    imgsz: u32,
    #[serde(default = "default_conf")]
    conf_threshold: f32,
    #[serde(default = "default_iou")]
    iou_threshold: f32,
}

fn default_imgsz() -> u32 {
    1024
}
fn default_conf() -> f32 {
    0.25
}
fn default_iou() -> f32 {
    0.45
}

pub struct YoloMangaDetector {
    session: Session,
    input_name: String,
    imgsz: u32,
    conf_threshold: f32,
    iou_threshold: f32,
}

impl YoloMangaDetector {
    pub fn load(model_path: &Path, cfg_path: &Path) -> Result<Self, String> {
        let cfg: YoloConfig = std::fs::read_to_string(cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(YoloConfig {
                imgsz: 1024,
                conf_threshold: 0.25,
                iou_threshold: 0.45,
            });
        let session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("YOLO session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("YOLO intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Không nạp được YOLO ONNX ({}): {e}", model_path.display()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "images".to_string());
        Ok(Self {
            session,
            input_name,
            imgsz: cfg.imgsz,
            conf_threshold: cfg.conf_threshold,
            iou_threshold: cfg.iou_threshold,
        })
    }

    pub fn detect(
        &mut self,
        img: &RgbImage,
        include_stages: bool,
    ) -> Result<(Vec<Box4>, Vec<StageImageDto>), String> {
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let sz = self.imgsz;
        let scale = (sz as f32 / orig_h.max(1) as f32).min(sz as f32 / orig_w.max(1) as f32);
        let new_w = ((orig_w as f32 * scale).round() as u32).max(1).min(sz);
        let new_h = ((orig_h as f32 * scale).round() as u32).max(1).min(sz);

        let resized = imageops::resize(img, new_w, new_h, imageops::FilterType::Triangle);
        let dw = (sz as f32 - new_w as f32) * 0.5;
        let dh = (sz as f32 - new_h as f32) * 0.5;
        let pad_x = (dw - 0.1).round().max(0.0) as u32;
        let pad_y = (dh - 0.1).round().max(0.0) as u32;

        let mut input = Array4::<f32>::from_elem((1, 3, sz as usize, sz as usize), 114.0 / 255.0);
        for y in 0..new_h {
            let dy = (y + pad_y).min(sz - 1) as usize;
            for x in 0..new_w {
                let dx = (x + pad_x).min(sz - 1) as usize;
                let p = resized.get_pixel(x, y);
                input[[0, 0, dy, dx]] = p[0] as f32 / 255.0;
                input[[0, 1, dy, dx]] = p[1] as f32 / 255.0;
                input[[0, 2, dy, dx]] = p[2] as f32 / 255.0;
            }
        }

        let tensor = Tensor::from_array(input).map_err(|e| format!("YOLO tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("YOLO run: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("YOLO extract: {e}"))?;

        // Expected [1, 4+nc, N] or [1, N, 4+nc]
        let (rows, cols) = (shape[1] as usize, shape[2] as usize);
        let transposed = rows < cols;
        let (n_preds, stride) = if transposed { (cols, rows) } else { (rows, cols) };

        let mut candidates: Vec<(Box4, f32)> = Vec::new();
        for i in 0..n_preds {
            let get = |f: usize| -> f32 {
                if transposed {
                    data[f * n_preds + i]
                } else {
                    data[i * stride + f]
                }
            };
            let mut score = 0.0f32;
            for c in 4..stride {
                score = score.max(get(c));
            }
            if score < self.conf_threshold {
                continue;
            }
            let cx = get(0);
            let cy = get(1);
            let bw = get(2);
            let bh = get(3);

            let x1 = ((cx - bw * 0.5 - pad_x as f32) / scale)
                .clamp(0.0, orig_w as f32)
                .round() as i32;
            let y1 = ((cy - bh * 0.5 - pad_y as f32) / scale)
                .clamp(0.0, orig_h as f32)
                .round() as i32;
            let x2 = ((cx + bw * 0.5 - pad_x as f32) / scale)
                .clamp(0.0, orig_w as f32)
                .round() as i32;
            let y2 = ((cy + bh * 0.5 - pad_y as f32) / scale)
                .clamp(0.0, orig_h as f32)
                .round() as i32;

            if (x2 - x1) >= 6 && (y2 - y1) >= 6 {
                candidates.push(([x1, y1, x2, y2], score));
            }
        }

        let kept = greedy_nms(candidates, self.iou_threshold);
        let sorted = sort_manga_reading_order(kept);

        let mut stages = Vec::new();
        if include_stages {
            let mut vis = img.clone();
            for &[x1, y1, x2, y2] in &sorted {
                draw_rect_outline(&mut vis, x1, y1, x2, y2, Rgb([26, 168, 88]));
            }
            stages.push(StageImageDto {
                key: "yolo_balloons".to_string(),
                label: "1. YOLO11 Manga Balloons (Khung thoại phát hiện)".to_string(),
                image_base64: encode_rgb_to_png_base64(&vis),
                description: None,
            });
        }

        Ok((sorted, stages))
    }
}

fn box_iou(a: Box4, b: Box4) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = ((ix2 - ix1).max(0) as f32) * ((iy2 - iy1).max(0) as f32);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = ((a[2] - a[0]).max(0) as f32) * ((a[3] - a[1]).max(0) as f32);
    let area_b = ((b[2] - b[0]).max(0) as f32) * ((b[3] - b[1]).max(0) as f32);
    inter / (area_a + area_b - inter).max(1e-6)
}

fn greedy_nms(mut candidates: Vec<(Box4, f32)>, iou_thresh: f32) -> Vec<Box4> {
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept = Vec::new();
    for (b, _) in candidates {
        if kept.iter().all(|&kb| box_iou(b, kb) <= iou_thresh) {
            kept.push(b);
        }
    }
    kept
}

fn sort_manga_reading_order(mut boxes: Vec<Box4>) -> Vec<Box4> {
    if boxes.is_empty() {
        return boxes;
    }
    boxes.sort_by(|a, b| {
        let ca = (a[1] + a[3]) as f32 * 0.5;
        let cb = (b[1] + b[3]) as f32 * 0.5;
        ca.total_cmp(&cb)
    });

    let mut tiers: Vec<Vec<Box4>> = Vec::new();
    for b in boxes {
        let mut placed = false;
        for tier in &mut tiers {
            let t_min_y = tier.iter().map(|x| x[1]).min().unwrap_or(0);
            let t_max_y = tier.iter().map(|x| x[3]).max().unwrap_or(0);
            let inter = (b[3].min(t_max_y) - b[1].max(t_min_y)).max(0) as f32;
            let min_h = ((b[3] - b[1]).min(t_max_y - t_min_y)).max(1) as f32;
            if inter >= min_h * 0.35 {
                tier.push(b);
                placed = true;
                break;
            }
        }
        if !placed {
            tiers.push(vec![b]);
        }
    }

    tiers.sort_by_key(|t| t.iter().map(|x| x[1]).min().unwrap_or(0));
    let mut out = Vec::new();
    for mut tier in tiers {
        tier.sort_by(|a, b| {
            let cxa = (a[0] + a[2]) as f32 * 0.5;
            let cxb = (b[0] + b[2]) as f32 * 0.5;
            cxb.total_cmp(&cxa).then_with(|| a[1].cmp(&b[1]))
        });
        out.extend(tier);
    }
    out
}

fn draw_rect_outline(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let x1 = x1.clamp(0, w as i32 - 1) as u32;
    let y1 = y1.clamp(0, h as i32 - 1) as u32;
    let x2 = x2.clamp(0, w as i32 - 1) as u32;
    let y2 = y2.clamp(0, h as i32 - 1) as u32;
    for t in 0..2u32 {
        let ty1 = (y1 + t).min(h - 1);
        let ty2 = y2.saturating_sub(t);
        for x in x1..=x2 {
            img.put_pixel(x, ty1, color);
            img.put_pixel(x, ty2, color);
        }
        let tx1 = (x1 + t).min(w - 1);
        let tx2 = x2.saturating_sub(t);
        for y in y1..=y2 {
            img.put_pixel(tx1, y, color);
            img.put_pixel(tx2, y, color);
        }
    }
}
