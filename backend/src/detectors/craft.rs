use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use crate::cv::{encode_rgb_to_png_base64, score_map_to_jet_rgb};
use crate::detectors::Box4;
use crate::models_dto::StageImageDto;

const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

pub struct CraftDetector {
    session: Session,
    input_name: String,
}

impl CraftDetector {
    pub fn load(model_path: &Path) -> Result<Self, String> {
        let session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("CRAFT session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("CRAFT intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Không nạp được CRAFT ONNX ({}): {e}", model_path.display()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());
        Ok(Self {
            session,
            input_name,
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

        let canvas_size = 1920.0f32;
        let mag_ratio = 2.0f32;
        let text_threshold = 0.55f32;
        let link_threshold = 0.25f32;
        let low_text = 0.30f32;

        let longest = orig_w.max(orig_h).max(1) as f32;
        let target_size = canvas_size.min(mag_ratio * longest);
        let ratio = target_size / longest;

        let target_w = ((orig_w as f32 * ratio).round() as u32).max(32);
        let target_h = ((orig_h as f32 * ratio).round() as u32).max(32);

        let filter = if ratio > 1.0 {
            imageops::FilterType::Lanczos3
        } else {
            imageops::FilterType::Triangle
        };
        let resized = imageops::resize(img, target_w, target_h, filter);

        let pad_w = target_w + (32 - target_w % 32) % 32;
        let pad_h = target_h + (32 - target_h % 32) % 32;

        // Build normalized NCHW tensor (zero-padded right & bottom BEFORE ImageNet normalization)
        let mut input = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
        for c in 0..3 {
            let zero_norm = -MEAN[c] / STD[c];
            input.slice_mut(ndarray::s![0, c, .., ..]).fill(zero_norm);
        }
        for y in 0..target_h as usize {
            for x in 0..target_w as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                input[[0, 0, y, x]] = (p[0] as f32 - MEAN[0]) / STD[0];
                input[[0, 1, y, x]] = (p[1] as f32 - MEAN[1]) / STD[1];
                input[[0, 2, y, x]] = (p[2] as f32 - MEAN[2]) / STD[2];
            }
        }

        let tensor = Tensor::from_array(input).map_err(|e| format!("CRAFT tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("CRAFT run: {e}"))?;

        let (out_shape, out_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("CRAFT extract: {e}"))?;
        let out_h = out_shape[1] as usize;
        let out_w = out_shape[2] as usize;

        let vh2 = ((target_h / 2) as usize).max(1).min(out_h);
        let vw2 = ((target_w / 2) as usize).max(1).min(out_w);

        let mut region = vec![0f32; vh2 * vw2];
        let mut affinity = vec![0f32; vh2 * vw2];
        let mut comb_img = GrayImage::new(vw2 as u32, vh2 as u32);

        for y in 0..vh2 {
            for x in 0..vw2 {
                let base = (y * out_w + x) * 2;
                let r = out_data[base].clamp(0.0, 1.0);
                let a = out_data[base + 1].clamp(0.0, 1.0);
                region[y * vw2 + x] = r;
                affinity[y * vw2 + x] = a;
                let fg = r > low_text || a > link_threshold;
                comb_img.put_pixel(x as u32, y as u32, Luma([if fg { 255 } else { 0 }]));
            }
        }

        let labels = connected_components(&comb_img, Connectivity::Four, Luma([0u8]));
        let max_label = labels.as_raw().iter().copied().max().unwrap_or(0) as usize;

        struct CompStats {
            area: u32,
            min_x: u32,
            min_y: u32,
            max_x: u32,
            max_y: u32,
            max_region: f32,
        }
        let mut stats: Vec<CompStats> = (0..=max_label)
            .map(|_| CompStats {
                area: 0,
                min_x: u32::MAX,
                min_y: u32::MAX,
                max_x: 0,
                max_y: 0,
                max_region: 0.0,
            })
            .collect();

        for y in 0..vh2 as u32 {
            for x in 0..vw2 as u32 {
                let lbl = labels.get_pixel(x, y)[0] as usize;
                if lbl == 0 {
                    continue;
                }
                let st = &mut stats[lbl];
                st.area += 1;
                if x < st.min_x {
                    st.min_x = x;
                }
                if y < st.min_y {
                    st.min_y = y;
                }
                if x > st.max_x {
                    st.max_x = x;
                }
                if y > st.max_y {
                    st.max_y = y;
                }
                let r = region[y as usize * vw2 + x as usize];
                if r > st.max_region {
                    st.max_region = r;
                }
            }
        }

        let scale = 2.0 / ratio.max(1e-6);
        let mut raw_boxes: Vec<Box4> = Vec::new();
        for st in stats.iter().skip(1) {
            if st.area < 10 || st.max_region < text_threshold {
                continue;
            }
            let bw = (st.max_x - st.min_x + 1) as i32;
            let bh = (st.max_y - st.min_y + 1) as i32;
            let niter = (((st.area as f32) * (bw.min(bh) as f32) / (bw * bh).max(1) as f32).sqrt()
                * 2.0) as i32;
            let pad = (niter / 2).clamp(1, 6);

            let bx1 = (st.min_x as i32 - pad).max(0);
            let by1 = (st.min_y as i32 - pad).max(0);
            let bx2 = (st.max_x as i32 + 1 + pad).min(vw2 as i32);
            let by2 = (st.max_y as i32 + 1 + pad).min(vh2 as i32);

            let x1 = ((bx1 as f32 * scale).round() as i32).clamp(0, orig_w as i32 - 1);
            let y1 = ((by1 as f32 * scale).round() as i32).clamp(0, orig_h as i32 - 1);
            let x2 = ((bx2 as f32 * scale).round() as i32).clamp(x1 + 1, orig_w as i32);
            let y2 = ((by2 as f32 * scale).round() as i32).clamp(y1 + 1, orig_h as i32);
            raw_boxes.push([x1, y1, x2, y2]);
        }

        let raw_boxes_vis = if include_stages {
            raw_boxes.clone()
        } else {
            Vec::new()
        };

        let sorted = sort_boxes_ltr(raw_boxes);
        let merged = merge_line_boxes(sorted, 1.6);

        let mut stages = Vec::new();
        if include_stages {
            let max_reg = region.iter().copied().fold(0.0f32, f32::max);
            let max_aff = affinity.iter().copied().fold(0.0f32, f32::max);
            let reg_above = region.iter().filter(|&&v| v >= text_threshold).count();
            let aff_above = affinity.iter().filter(|&&v| v >= link_threshold).count();

            let mut valid_comp = vec![false; max_label + 1];
            let mut valid_count = 0usize;
            for (lbl, st) in stats.iter().enumerate().skip(1) {
                if st.area >= 10 && st.max_region >= text_threshold {
                    valid_comp[lbl] = true;
                    valid_count += 1;
                }
            }
            let rejected_count = max_label.saturating_sub(valid_count);

            // Bước 1: Tiền xử lý (Resize giữ tỷ lệ + Zero-padding chia hết cho 32)
            let preproc_img = render_preprocess_stage(&resized, target_w, target_h, pad_w, pad_h);
            stages.push(StageImageDto {
                key: "craft_preprocess".to_string(),
                label: "1. Tiền xử lý: Resize & Padding (chia hết 32)".to_string(),
                image_base64: encode_rgb_to_png_base64(&preproc_img),
                description: Some(format!(
                    "Ảnh gốc {orig_w}×{orig_h}px → Resize theo tỷ lệ {ratio:.2}x thành {target_w}×{target_h}px (khung xanh lơ), sau đó thêm viền đệm (padding) phải/dưới thành {pad_w}×{pad_h}px để chia hết cho 32 trước khi chuẩn hóa ImageNet đưa vào mạng VGG16-BN + U-Net."
                )),
            });

            // Bước 2: Bản đồ Region Score (tâm từng ký tự)
            let reg_heat = score_map_to_jet_rgb(&region, vw2 as u32, vh2 as u32);
            stages.push(StageImageDto {
                key: "region_score".to_string(),
                label: "2. Region Score (Bản đồ xác suất tâm ký tự)".to_string(),
                image_base64: encode_rgb_to_png_base64(&reg_heat),
                description: Some(format!(
                    "Đầu ra kênh 0 kích thước {vw2}×{vh2} (1/2 ảnh resize). Mỗi đỉnh nóng (đỏ/vàng) biểu diễn phân phối Gaussian 2D tại tâm từng ký tự đơn lẻ. Đỉnh cao nhất: {max_reg:.2} · {reg_above} điểm ảnh vượt ngưỡng text_threshold ({text_threshold:.2})."
                )),
            });

            // Bước 3: Bản đồ Affinity Score (liên kết giữa 2 ký tự liền kề)
            let aff_heat = score_map_to_jet_rgb(&affinity, vw2 as u32, vh2 as u32);
            stages.push(StageImageDto {
                key: "affinity_score".to_string(),
                label: "3. Affinity Score (Bản đồ liên kết giữa 2 ký tự)".to_string(),
                image_base64: encode_rgb_to_png_base64(&aff_heat),
                description: Some(format!(
                    "Đầu ra kênh 1 kích thước {vw2}×{vh2}. Vùng sáng biểu diễn xác suất 2 ký tự liền kề thuộc cùng một từ/cụm chữ. Đỉnh cao nhất: {max_aff:.2} · {aff_above} điểm ảnh vượt ngưỡng link_threshold ({link_threshold:.2})."
                )),
            });

            // Bước 4: Chồng bản đồ nhiệt (Region + Affinity) lên ảnh gốc
            let overlay_img = render_heatmap_overlay(img, &region, &affinity, vw2 as u32, vh2 as u32);
            stages.push(StageImageDto {
                key: "craft_overlay".to_string(),
                label: "4. Heatmap Overlay (Chồng Region + Affinity lên ảnh gốc)".to_string(),
                image_base64: encode_rgb_to_png_base64(&overlay_img),
                description: Some(
                    "Phủ trực tiếp cường độ tổng hợp max(Region, Affinity) lên ảnh gốc giúp đối chiếu trực quan: vùng đỏ/vàng nằm đúng tâm từng ký tự và cầu nối giữa chúng, tách biệt rõ ràng với nền ảnh."
                        .to_string(),
                ),
            });

            // Bước 5: Nhị phân hóa & Phân cụm liên thông (tô màu từng cụm, lọc nhiễu)
            let cc_vis = render_connected_components(&labels, &valid_comp, vw2 as u32, vh2 as u32);
            stages.push(StageImageDto {
                key: "connected".to_string(),
                label: "5. Nhị phân hóa & Connected Components (Tách cụm, lọc nhiễu)".to_string(),
                image_base64: encode_rgb_to_png_base64(&cc_vis),
                description: Some(format!(
                    "Nhị phân hóa với điều kiện (Region > {low_text:.2} || Affinity > {link_threshold:.2}), sau đó gom nhóm liên thông 4 hướng. Tổng cộng {max_label} cụm: giữ lại {valid_count} cụm hợp lệ (tô màu riêng, area ≥ 10 & max_region ≥ {text_threshold:.2}) và loại {rejected_count} cụm nhiễu (màu xám tối)."
                )),
            });

            // Bước 6: Khung thô (Raw Boxes) -> Sắp xếp & Gộp dòng (Merged Boxes)
            let boxes_vis = render_boxes_merge_stage(img, &raw_boxes_vis, &merged);
            stages.push(StageImageDto {
                key: "craft_boxes_merge".to_string(),
                label: "6. Trích xuất Khung thô (Cam) → Gộp dòng cuối (Xanh lá)".to_string(),
                image_base64: encode_rgb_to_png_base64(&boxes_vis),
                description: Some(format!(
                    "Mỗi cụm hợp lệ được nới biên (dilation padding) và quy đổi về tọa độ ảnh gốc (scale = {scale:.2}x) tạo {} khung thô (viền cam). Sau bước sắp xếp Trái→Phải và gộp dòng theo khoảng cách ngang, thu được {} vùng chữ cuối cùng (viền xanh lá) đưa vào bộ nhận dạng OCR.",
                    raw_boxes_vis.len(),
                    merged.len()
                )),
            });
        }

        Ok((merged, stages))
    }
}

fn sort_boxes_ltr(mut boxes: Vec<Box4>) -> Vec<Box4> {
    if boxes.is_empty() {
        return boxes;
    }
    boxes.sort_by(|a, b| {
        let ca = (a[1] + a[3]) as f32 * 0.5;
        let cb = (b[1] + b[3]) as f32 * 0.5;
        ca.total_cmp(&cb)
    });

    let mut lines: Vec<Vec<Box4>> = Vec::new();
    for b in boxes {
        let cy = (b[1] + b[3]) as f32 * 0.5;
        let bh = (b[3] - b[1]).max(1) as f32;
        let mut placed = false;
        for line in &mut lines {
            let avg_cy = line.iter().map(|x| (x[1] + x[3]) as f32 * 0.5).sum::<f32>()
                / line.len() as f32;
            let avg_h = line.iter().map(|x| (x[3] - x[1]).max(1) as f32).sum::<f32>()
                / line.len() as f32;
            if (cy - avg_cy).abs() <= bh.max(avg_h) * 0.55 {
                line.push(b);
                placed = true;
                break;
            }
        }
        if !placed {
            lines.push(vec![b]);
        }
    }

    let mut out = Vec::new();
    for mut line in lines {
        line.sort_by_key(|b| b[0]);
        out.extend(line);
    }
    out
}

fn merge_line_boxes(boxes: Vec<Box4>, max_x_gap_ratio: f32) -> Vec<Box4> {
    let mut merged: Vec<Box4> = Vec::new();
    for b in boxes {
        if let Some(prev) = merged.last_mut() {
            let ph = (prev[3] - prev[1]).max(1) as f32;
            let ch = (b[3] - b[1]).max(1) as f32;
            let avg_h = (ph + ch) * 0.5;
            let pcy = (prev[1] + prev[3]) as f32 * 0.5;
            let ccy = (b[1] + b[3]) as f32 * 0.5;
            let x_gap = (b[0] - prev[2]) as f32;
            if (pcy - ccy).abs() <= avg_h * 0.5
                && x_gap <= avg_h * max_x_gap_ratio
                && (b[0] as f32) >= (prev[0] as f32) - avg_h * 0.3
            {
                prev[0] = prev[0].min(b[0]);
                prev[1] = prev[1].min(b[1]);
                prev[2] = prev[2].max(b[2]);
                prev[3] = prev[3].max(b[3]);
                continue;
            }
        }
        merged.push(b);
    }
    merged
}

fn downscale_preview_if_needed(img: RgbImage, max_side: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let longest = w.max(h);
    if longest <= max_side || longest == 0 {
        return img;
    }
    let scale = max_side as f32 / longest as f32;
    let nw = ((w as f32 * scale).round() as u32).max(1);
    let nh = ((h as f32 * scale).round() as u32).max(1);
    imageops::resize(&img, nw, nh, imageops::FilterType::Triangle)
}

fn draw_rect_outline(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>, thickness: i32) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let wi = w as i32;
    let hi = h as i32;
    let lx = x1.clamp(0, wi - 1);
    let rx = (x2 - 1).clamp(lx, wi - 1);
    let ty = y1.clamp(0, hi - 1);
    let by = (y2 - 1).clamp(ty, hi - 1);

    for t in 0..thickness.max(1) {
        let top = (ty + t).clamp(0, hi - 1);
        let bot = (by - t).clamp(0, hi - 1);
        for x in lx..=rx {
            img.put_pixel(x as u32, top as u32, color);
            img.put_pixel(x as u32, bot as u32, color);
        }
        let left = (lx + t).clamp(0, wi - 1);
        let right = (rx - t).clamp(0, wi - 1);
        for y in ty..=by {
            img.put_pixel(left as u32, y as u32, color);
            img.put_pixel(right as u32, y as u32, color);
        }
    }
}

fn render_preprocess_stage(
    resized: &RgbImage,
    target_w: u32,
    target_h: u32,
    pad_w: u32,
    pad_h: u32,
) -> RgbImage {
    let mut canvas = RgbImage::from_pixel(pad_w.max(1), pad_h.max(1), Rgb([28, 36, 48]));
    for y in 0..target_h.min(pad_h) {
        for x in 0..target_w.min(pad_w) {
            canvas.put_pixel(x, y, *resized.get_pixel(x, y));
        }
    }
    // Vẽ viền xanh lơ đánh dấu ranh giới vùng ảnh thật so với vùng zero-padding
    let border = ((pad_w.max(pad_h)) / 320).clamp(2, 5) as i32;
    draw_rect_outline(
        &mut canvas,
        0,
        0,
        target_w as i32,
        target_h as i32,
        Rgb([56, 189, 248]),
        border,
    );
    downscale_preview_if_needed(canvas, 960)
}

fn render_heatmap_overlay(
    orig: &RgbImage,
    region: &[f32],
    affinity: &[f32],
    map_w: u32,
    map_h: u32,
) -> RgbImage {
    let combined: Vec<f32> = region
        .iter()
        .zip(affinity.iter())
        .map(|(&r, &a)| r.max(a))
        .collect();
    let heat_small = score_map_to_jet_rgb(&combined, map_w, map_h);
    let base = downscale_preview_if_needed(orig.clone(), 960);
    let (bw, bh) = base.dimensions();
    let heat_full = imageops::resize(&heat_small, bw, bh, imageops::FilterType::Triangle);

    let mut out = RgbImage::new(bw, bh);
    for y in 0..bh {
        for x in 0..bw {
            let p_img = base.get_pixel(x, y);
            let p_heat = heat_full.get_pixel(x, y);
            // Alpha blending 55% ảnh gốc + 45% bản đồ nhiệt JET
            let r = (p_img[0] as f32 * 0.55 + p_heat[0] as f32 * 0.45).round().clamp(0.0, 255.0) as u8;
            let g = (p_img[1] as f32 * 0.55 + p_heat[1] as f32 * 0.45).round().clamp(0.0, 255.0) as u8;
            let b = (p_img[2] as f32 * 0.55 + p_heat[2] as f32 * 0.45).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    out
}

fn render_connected_components(
    labels: &image::ImageBuffer<Luma<u32>, Vec<u32>>,
    valid_comp: &[bool],
    w: u32,
    h: u32,
) -> RgbImage {
    const PALETTE: [[u8; 3]; 12] = [
        [239, 68, 68],   // red
        [34, 197, 94],   // green
        [59, 130, 246],  // blue
        [245, 158, 11],  // amber
        [168, 85, 247],  // purple
        [6, 182, 212],   // cyan
        [236, 72, 153],  // pink
        [132, 204, 22],  // lime
        [249, 115, 22],  // orange
        [20, 184, 166],  // teal
        [99, 102, 241],  // indigo
        [250, 204, 21],  // yellow
    ];

    let mut out = RgbImage::from_pixel(w, h, Rgb([12, 15, 22]));
    for y in 0..h {
        for x in 0..w {
            let lbl = labels.get_pixel(x, y)[0] as usize;
            if lbl == 0 {
                continue;
            }
            if valid_comp.get(lbl).copied().unwrap_or(false) {
                let c = PALETTE[(lbl - 1) % PALETTE.len()];
                out.put_pixel(x, y, Rgb(c));
            } else {
                // Cụm nhiễu bị lọc bỏ (area < 10 hoặc max_region < text_threshold)
                out.put_pixel(x, y, Rgb([82, 89, 102]));
            }
        }
    }
    out
}

fn render_boxes_merge_stage(orig: &RgbImage, raw_boxes: &[Box4], merged_boxes: &[Box4]) -> RgbImage {
    let mut vis = orig.clone();
    let (w, h) = vis.dimensions();
    let thin = ((w.max(h)) / 700).clamp(1, 3) as i32;
    let thick = ((w.max(h)) / 420).clamp(2, 4) as i32;

    // Khung cam: các cụm thô trước khi gộp dòng
    for &[x1, y1, x2, y2] in raw_boxes {
        draw_rect_outline(&mut vis, x1, y1, x2, y2, Rgb([251, 146, 60]), thin);
    }
    // Khung xanh lá: các dòng chữ sau khi sắp xếp & gộp dòng
    for &[x1, y1, x2, y2] in merged_boxes {
        draw_rect_outline(&mut vis, x1, y1, x2, y2, Rgb([34, 197, 94]), thick);
    }
    downscale_preview_if_needed(vis, 960)
}
