use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::filter::gaussian_blur_f32;
use imageproc::region_labelling::{connected_components, Connectivity};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use crate::cv::{
    encode_gray_to_png_base64, encode_rgb_to_png_base64, median_f32, median_u8, percentile_u8,
    rgb_to_gray, score_map_to_jet_rgb,
};
use crate::detectors::Box4;
use crate::models_dto::StageImageDto;

const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

pub struct DbnetNovelDetector {
    session: Session,
    input_name: String,
}

impl DbnetNovelDetector {
    pub fn load(model_path: &Path) -> Result<Self, String> {
        let session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("DBNet session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("DBNet intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Không nạp được DBNet ONNX ({}): {e}", model_path.display()))?;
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

        let work = enhance_novel_page_for_detection(img);
        let longest = orig_w.max(orig_h).max(1) as f32;
        let ratio = if longest > 1280.0 {
            1280.0 / longest
        } else if longest < 800.0 {
            800.0 / longest
        } else {
            1.0
        };

        let target_w = ((orig_w as f32 * ratio).round() as u32).max(32);
        let target_h = ((orig_h as f32 * ratio).round() as u32).max(32);
        let filter = if ratio > 1.0 {
            imageops::FilterType::CatmullRom
        } else {
            imageops::FilterType::Triangle
        };
        let resized = imageops::resize(&work, target_w, target_h, filter);

        let pad_w = target_w + (32 - target_w % 32) % 32;
        let pad_h = target_h + (32 - target_h % 32) % 32;

        // Per-channel median of top-left 10x10 corner for padding
        let cw = target_w.min(10);
        let ch = target_h.min(10);
        let mut r_vals = Vec::new();
        let mut g_vals = Vec::new();
        let mut b_vals = Vec::new();
        for y in 0..ch {
            for x in 0..cw {
                let p = resized.get_pixel(x, y);
                r_vals.push(p[0]);
                g_vals.push(p[1]);
                b_vals.push(p[2]);
            }
        }
        let pad_rgb = [
            median_u8(&r_vals) as f32,
            median_u8(&g_vals) as f32,
            median_u8(&b_vals) as f32,
        ];

        let mut input = Array4::<f32>::zeros((1, 3, pad_h as usize, pad_w as usize));
        for c in 0..3 {
            let norm_pad = (pad_rgb[c] - MEAN[c]) / STD[c];
            input.slice_mut(ndarray::s![0, c, .., ..]).fill(norm_pad);
        }
        for y in 0..target_h as usize {
            for x in 0..target_w as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                input[[0, 0, y, x]] = (p[0] as f32 - MEAN[0]) / STD[0];
                input[[0, 1, y, x]] = (p[1] as f32 - MEAN[1]) / STD[1];
                input[[0, 2, y, x]] = (p[2] as f32 - MEAN[2]) / STD[2];
            }
        }

        let tensor = Tensor::from_array(input).map_err(|e| format!("DBNet tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("DBNet run: {e}"))?;

        let (out_shape, out_data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("DBNet extract: {e}"))?;
        let out_h = out_shape[2] as usize;
        let out_w = out_shape[3] as usize;
        let th = (target_h as usize).min(out_h);
        let tw = (target_w as usize).min(out_w);

        let thresh = 0.22f32;
        let box_thresh = 0.38f32;
        let unclip_x = 1.25f32;
        let unclip_y = 1.65f32;

        let mut prob_map = vec![0f32; th * tw];
        let mut bitmap = GrayImage::new(tw as u32, th as u32);
        for y in 0..th {
            for x in 0..tw {
                let p = out_data[y * out_w + x].clamp(0.0, 1.0);
                prob_map[y * tw + x] = p;
                bitmap.put_pixel(x as u32, y as u32, Luma([if p > thresh { 255 } else { 0 }]));
            }
        }

        // Connected components decode (equivalent to contour bbox + interior prob mean + anisotropic unclip)
        let labels = connected_components(&bitmap, Connectivity::Eight, Luma([0u8]));
        let max_label = labels.as_raw().iter().copied().max().unwrap_or(0) as usize;

        struct Comp {
            area: u32,
            prob_sum: f32,
            min_x: u32,
            min_y: u32,
            max_x: u32,
            max_y: u32,
        }
        let mut comps: Vec<Comp> = (0..=max_label)
            .map(|_| Comp {
                area: 0,
                prob_sum: 0.0,
                min_x: u32::MAX,
                min_y: u32::MAX,
                max_x: 0,
                max_y: 0,
            })
            .collect();

        for y in 0..th as u32 {
            for x in 0..tw as u32 {
                let lbl = labels.get_pixel(x, y)[0] as usize;
                if lbl == 0 {
                    continue;
                }
                let c = &mut comps[lbl];
                c.area += 1;
                c.prob_sum += prob_map[y as usize * tw + x as usize];
                if x < c.min_x {
                    c.min_x = x;
                }
                if y < c.min_y {
                    c.min_y = y;
                }
                if x > c.max_x {
                    c.max_x = x;
                }
                if y > c.max_y {
                    c.max_y = y;
                }
            }
        }

        let mut scored_boxes: Vec<(Box4, f32)> = Vec::new();
        for c in comps.iter().skip(1).take(1000) {
            if c.area < 3 {
                continue;
            }
            let bw = (c.max_x - c.min_x + 1) as f32;
            let bh = (c.max_y - c.min_y + 1) as f32;
            if bw.max(bh) < 3.0 {
                continue;
            }
            let score = c.prob_sum / c.area as f32;
            if score < box_thresh {
                continue;
            }
            let area = c.area as f32;
            let peri = (2.0 * (bw + bh)).max(1.0);
            let dx = area * unclip_x / peri;
            let dy = area * unclip_y / peri;

            let x1 = ((c.min_x as f32 - dx).floor() as i32).max(0);
            let y1 = ((c.min_y as f32 - dy).floor() as i32).max(0);
            let x2 = ((c.max_x as f32 + 1.0 + dx).ceil() as i32).min(tw as i32);
            let y2 = ((c.max_y as f32 + 1.0 + dy).ceil() as i32).min(th as i32);
            if (x2 - x1) >= 3 && (y2 - y1) >= 3 {
                scored_boxes.push(([x1, y1, x2, y2], score));
            }
        }

        let filtered = filter_furigana_boxes(scored_boxes, 0.45);
        let merged = merge_vertical_columns(filtered, 0.42, 3.5);
        let sorted = sort_vertical_rtl(merged);

        let inv_scale = 1.0 / ratio.max(1e-6);
        let final_boxes: Vec<Box4> = sorted
            .into_iter()
            .map(|(b, _)| {
                let x1 = ((b[0] as f32 * inv_scale).round() as i32).clamp(0, orig_w as i32 - 1);
                let y1 = ((b[1] as f32 * inv_scale).round() as i32).clamp(0, orig_h as i32 - 1);
                let x2 = ((b[2] as f32 * inv_scale).round() as i32).clamp(x1 + 1, orig_w as i32);
                let y2 = ((b[3] as f32 * inv_scale).round() as i32).clamp(y1 + 1, orig_h as i32);
                [x1, y1, x2, y2]
            })
            .collect();

        let mut stages = Vec::new();
        if include_stages {
            let prob_heat = score_map_to_jet_rgb(&prob_map, tw as u32, th as u32);
            stages.push(StageImageDto {
                key: "dbnet_prob_map".to_string(),
                label: "1. DBNet Probability Map (Bản đồ xác suất chữ)".to_string(),
                image_base64: encode_rgb_to_png_base64(&prob_heat),
                description: None,
            });
            stages.push(StageImageDto {
                key: "dbnet_bitmap".to_string(),
                label: "2. DBNet Binary Mask (Ngưỡng nhị phân vùng chữ)".to_string(),
                image_base64: encode_gray_to_png_base64(&bitmap),
                description: None,
            });
        }

        Ok((final_boxes, stages))
    }
}

fn enhance_novel_page_for_detection(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let gray = rgb_to_gray(img);
    let p1 = percentile_u8(gray.as_raw(), 1.0) as f32;
    let p95 = percentile_u8(gray.as_raw(), 95.0) as f32;
    let is_faded = p1 > 35.0 || (p95 - p1) < 175.0;
    let is_low_res = w.min(h) < 700;

    if !is_faded && !is_low_res {
        return img.clone();
    }

    let mut work = img.clone();
    if is_faded && (p95 - p1) > 20.0 {
        let scale = 255.0 / (p95 - p1);
        for p in work.pixels_mut() {
            for c in 0..3 {
                p[c] = ((p[c] as f32 - p1) * scale).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    // Channel-wise unsharp mask (1.35 * orig - 0.35 * blur)
    let mut ch_imgs: [GrayImage; 3] = [
        GrayImage::new(w, h),
        GrayImage::new(w, h),
        GrayImage::new(w, h),
    ];
    for (x, y, p) in work.enumerate_pixels() {
        ch_imgs[0].put_pixel(x, y, Luma([p[0]]));
        ch_imgs[1].put_pixel(x, y, Luma([p[1]]));
        ch_imgs[2].put_pixel(x, y, Luma([p[2]]));
    }
    let blurred: [GrayImage; 3] = [
        gaussian_blur_f32(&ch_imgs[0], 1.0),
        gaussian_blur_f32(&ch_imgs[1], 1.0),
        gaussian_blur_f32(&ch_imgs[2], 1.0),
    ];
    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = work.get_pixel(x, y);
            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let v = 1.35 * p[c] as f32 - 0.35 * blurred[c].get_pixel(x, y)[0] as f32;
                rgb[c] = v.round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(x, y, Rgb(rgb));
        }
    }
    out
}

fn filter_furigana_boxes(boxes: Vec<(Box4, f32)>, width_ratio: f32) -> Vec<(Box4, f32)> {
    if boxes.len() < 3 {
        return boxes;
    }
    let mut heights: Vec<f32> = boxes.iter().map(|(b, _)| (b[3] - b[1]).max(1) as f32).collect();
    heights.sort_by(|a, b| a.total_cmp(b));
    let p40_idx = ((heights.len() - 1) as f32 * 0.40).round() as usize;
    let h_p40 = heights[p40_idx];

    let tall_widths: Vec<f32> = boxes
        .iter()
        .filter(|(b, _)| (b[3] - b[1]) as f32 >= h_p40)
        .map(|(b, _)| (b[2] - b[0]).max(1) as f32)
        .collect();
    let w_med = median_f32(&tall_widths);
    if w_med <= 1.0 {
        return boxes;
    }

    let mut kept = Vec::with_capacity(boxes.len());
    for (i, &(b, sc)) in boxes.iter().enumerate() {
        let bw = (b[2] - b[0]).max(1) as f32;
        let bh = (b[3] - b[1]).max(1) as f32;
        let mut is_ruby = false;
        if bw < w_med * width_ratio {
            for (j, &(ob, _)) in boxes.iter().enumerate() {
                if i == j {
                    continue;
                }
                let ow = (ob[2] - ob[0]).max(1) as f32;
                let oh = (ob[3] - ob[1]).max(1) as f32;
                if ow < w_med * 0.72 || bh >= oh * 0.55 {
                    continue;
                }
                let h_gap = (b[0] - ob[2]) as f32;
                if h_gap < -0.25 * ow || h_gap > 0.75 * ow {
                    continue;
                }
                let y_inter = (b[3].min(ob[3]) - b[1].max(ob[1])).max(0) as f32;
                if y_inter / bh.min(oh).max(1.0) >= 0.30 {
                    is_ruby = true;
                    break;
                }
            }
        }
        if !is_ruby {
            kept.push((b, sc));
        }
    }
    kept
}

fn merge_vertical_columns(
    mut boxes: Vec<(Box4, f32)>,
    x_overlap_thresh: f32,
    max_vgap_factor: f32,
) -> Vec<(Box4, f32)> {
    for _ in 0..3 {
        let before = boxes.len();
        boxes.sort_by(|a, b| a.0[1].cmp(&b.0[1]).then_with(|| b.0[0].cmp(&a.0[0])));
        let mut clusters: Vec<(Box4, f32)> = Vec::new();
        for (b, sc) in boxes {
            let bw = (b[2] - b[0]).max(1) as f32;
            let cx = (b[0] + b[2]) as f32 * 0.5;
            let mut best_idx: Option<usize> = None;
            let mut best_vgap = f32::MAX;
            for (idx, (mb, _)) in clusters.iter().enumerate() {
                let mw = (mb[2] - mb[0]).max(1) as f32;
                let mcx = (mb[0] + mb[2]) as f32 * 0.5;
                let x_inter = (b[2].min(mb[2]) - b[0].max(mb[0])).max(0) as f32;
                let x_ov = x_inter / bw.min(mw).max(1.0);
                let ref_w = bw.max(mw);
                let aligned = x_ov >= x_overlap_thresh || (cx - mcx).abs() <= 0.36 * ref_w;
                let v_gap = (b[1] - mb[3]) as f32;
                if aligned && v_gap >= -0.6 * ref_w && v_gap <= max_vgap_factor * ref_w {
                    if v_gap < best_vgap {
                        best_vgap = v_gap;
                        best_idx = Some(idx);
                    }
                }
            }
            if let Some(idx) = best_idx {
                let (ref mut mb, ref mut msc) = clusters[idx];
                mb[0] = mb[0].min(b[0]);
                mb[1] = mb[1].min(b[1]);
                mb[2] = mb[2].max(b[2]);
                mb[3] = mb[3].max(b[3]);
                *msc = 0.5 * (*msc + sc);
            } else {
                clusters.push((b, sc));
            }
        }
        boxes = clusters;
        if boxes.len() == before {
            break;
        }
    }
    boxes
}

fn sort_vertical_rtl(mut boxes: Vec<(Box4, f32)>) -> Vec<(Box4, f32)> {
    if boxes.is_empty() {
        return boxes;
    }
    let widths: Vec<f32> = boxes.iter().map(|(b, _)| (b[2] - b[0]).max(1) as f32).collect();
    let col_tol = (0.55 * median_f32(&widths)).max(8.0);

    boxes.sort_by(|a, b| {
        let cxa = (a.0[0] + a.0[2]) as f32 * 0.5;
        let cxb = (b.0[0] + b.0[2]) as f32 * 0.5;
        cxb.total_cmp(&cxa)
    });

    let mut cols: Vec<Vec<(Box4, f32)>> = Vec::new();
    for item in boxes {
        let cx = (item.0[0] + item.0[2]) as f32 * 0.5;
        let mut placed = false;
        for col in &mut cols {
            let mean_cx = col
                .iter()
                .map(|x| (x.0[0] + x.0[2]) as f32 * 0.5)
                .sum::<f32>()
                / col.len() as f32;
            if (cx - mean_cx).abs() <= col_tol {
                col.push(item);
                placed = true;
                break;
            }
        }
        if !placed {
            cols.push(vec![item]);
        }
    }

    cols.sort_by(|a, b| {
        let ma = a.iter().map(|x| (x.0[0] + x.0[2]) as f32 * 0.5).sum::<f32>() / a.len() as f32;
        let mb = b.iter().map(|x| (x.0[0] + x.0[2]) as f32 * 0.5).sum::<f32>() / b.len() as f32;
        mb.total_cmp(&ma)
    });

    let mut out = Vec::new();
    for mut col in cols {
        col.sort_by_key(|x| x.0[1]);
        out.extend(col);
    }
    out
}
