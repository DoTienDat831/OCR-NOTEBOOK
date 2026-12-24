use base64::Engine;
use image::{
    imageops::{self, FilterType},
    DynamicImage, GrayImage, ImageFormat, Luma, Rgb, RgbImage,
};
use imageproc::{contrast::otsu_level, filter::gaussian_blur_f32};
use std::io::Cursor;
use std::time::Instant;

use crate::models_dto::{CvMetricsDto, StageImageDto};

/// Decode a base64 image string (with optional `data:image/...;base64,` prefix) into `RgbImage`.
pub fn decode_base64_to_rgb(image_base64: &str) -> Result<RgbImage, String> {
    let b64 = image_base64
        .split_once(',')
        .map(|(_, rhs)| rhs)
        .unwrap_or(image_base64)
        .trim();
    if b64.is_empty() {
        return Err("Dữ liệu ảnh trống.".to_string());
    }
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|_| "Chuỗi base64 ảnh không hợp lệ.".to_string())?;
    if raw.is_empty() {
        return Err("Dữ liệu ảnh trống.".to_string());
    }
    let dyn_img = image::load_from_memory(&raw)
        .map_err(|e| format!("Không giải mã được file ảnh: {e}"))?;
    Ok(dyn_img.to_rgb8())
}

/// Encode `RgbImage` to PNG base64 string.
pub fn encode_rgb_to_png_base64(img: &RgbImage) -> String {
    let mut buf = Cursor::new(Vec::new());
    if DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .is_err()
    {
        return String::new();
    }
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

/// Encode `GrayImage` to PNG base64 string.
pub fn encode_gray_to_png_base64(img: &GrayImage) -> String {
    let mut buf = Cursor::new(Vec::new());
    if DynamicImage::ImageLuma8(img.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .is_err()
    {
        return String::new();
    }
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

/// Apply OpenCV-style `COLORMAP_JET` (blue -> cyan -> green -> yellow -> red) to a normalized `[0.0, 1.0]` score map.
pub fn score_map_to_jet_rgb(scores: &[f32], width: u32, height: u32) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (i, p) in out.pixels_mut().enumerate() {
        let v = scores.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let r = (1.5 - (4.0 * v - 3.0).abs()).clamp(0.0, 1.0);
        let g = (1.5 - (4.0 * v - 2.0).abs()).clamp(0.0, 1.0);
        let b = (1.5 - (4.0 * v - 1.0).abs()).clamp(0.0, 1.0);
        *p = Rgb([
            (r * 255.0).round() as u8,
            (g * 255.0).round() as u8,
            (b * 255.0).round() as u8,
        ]);
    }
    out
}

/// Standard OpenCV/BT.601 RGB -> Grayscale conversion (`0.299R + 0.587G + 0.114B`).
pub fn rgb_to_gray(img: &RgbImage) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut out = GrayImage::new(w, h);
    for (p_in, p_out) in img.pixels().zip(out.pixels_mut()) {
        let g = (0.299 * p_in[0] as f32 + 0.587 * p_in[1] as f32 + 0.114 * p_in[2] as f32)
            .round()
            .clamp(0.0, 255.0) as u8;
        *p_out = Luma([g]);
    }
    out
}

pub fn smart_resize_rgb(img: &RgbImage, new_w: u32, new_h: u32, prefer_lanczos: bool) -> RgbImage {
    let (w, h) = img.dimensions();
    let nw = new_w.max(1);
    let nh = new_h.max(1);
    let filter = if nh < h || nw < w {
        FilterType::Triangle
    } else if prefer_lanczos {
        FilterType::Lanczos3
    } else {
        FilterType::CatmullRom
    };
    imageops::resize(img, nw, nh, filter)
}

pub fn smart_resize_gray(img: &GrayImage, new_w: u32, new_h: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let nw = new_w.max(1);
    let nh = new_h.max(1);
    let filter = if nh < h || nw < w {
        FilterType::Triangle
    } else {
        FilterType::CatmullRom
    };
    imageops::resize(img, nw, nh, filter)
}

/// Compute percentile `p` in `0.0..=100.0` of a `u8` slice using a 256-bin histogram (O(N)).
pub fn percentile_u8(data: &[u8], p: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut hist = [0usize; 256];
    for &v in data {
        hist[v as usize] += 1;
    }
    let target = (p.clamp(0.0, 100.0) / 100.0) * (data.len().saturating_sub(1)) as f64;
    let lo_idx = target.floor() as usize;
    let hi_idx = target.ceil() as usize;
    let frac = target - lo_idx as f64;

    let mut acc = 0usize;
    let mut lo_val = 0u8;
    let mut hi_val = 0u8;
    let mut found_lo = false;
    for (v, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !found_lo && acc > lo_idx {
            lo_val = v as u8;
            found_lo = true;
        }
        if acc > hi_idx {
            hi_val = v as u8;
            break;
        }
    }
    lo_val as f64 + frac * (hi_val as f64 - lo_val as f64)
}

pub fn median_u8(data: &[u8]) -> f64 {
    percentile_u8(data, 50.0)
}

pub fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Border pixel median of a grayscale image (top, bottom, left, right edges).
pub fn border_median_gray(gray: &GrayImage) -> f64 {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return 128.0;
    }
    let mut edges = Vec::with_capacity((w as usize + h as usize) * 2);
    for x in 0..w {
        edges.push(gray.get_pixel(x, 0)[0]);
        edges.push(gray.get_pixel(x, h - 1)[0]);
    }
    for y in 0..h {
        edges.push(gray.get_pixel(0, y)[0]);
        edges.push(gray.get_pixel(w - 1, y)[0]);
    }
    median_u8(&edges)
}

/// Sharpness metric: `Var(Laplacian_3x3(gray))` matching OpenCV `cv2.Laplacian(..., cv2.CV_64F).var()`.
pub fn measure_sharpness(img: &RgbImage) -> f64 {
    let gray = rgb_to_gray(img);
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let buf = gray.as_raw();
    let wi = w as usize;
    let hi = h as usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;

    for y in 1..(hi - 1) {
        let row_prev = (y - 1) * wi;
        let row_curr = y * wi;
        let row_next = (y + 1) * wi;
        for x in 1..(wi - 1) {
            let lap = buf[row_prev + x] as f64
                + buf[row_next + x] as f64
                + buf[row_curr + x - 1] as f64
                + buf[row_curr + x + 1] as f64
                - 4.0 * buf[row_curr + x] as f64;
            sum += lap;
            sum_sq += lap * lap;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f64;
    (sum_sq / count as f64 - mean * mean).max(0.0)
}

/// Fast separable approximation of local background using a box filter of size `k`
/// (much faster than large-radius median blur in pure Rust and preserves dual-polarity thresholding).
fn box_blur_gray(gray: &GrayImage, k: usize) -> Vec<i16> {
    let (w, h) = gray.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    if wi == 0 || hi == 0 {
        return Vec::new();
    }
    let r = (k / 2) as isize;
    let raw = gray.as_raw();

    // Horizontal pass
    let mut horiz = vec![0f32; wi * hi];
    for y in 0..hi {
        let row = &raw[y * wi..(y + 1) * wi];
        let mut prefix = vec![0i32; wi + 1];
        for x in 0..wi {
            prefix[x + 1] = prefix[x] + row[x] as i32;
        }
        for x in 0..wi {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r + 1).min(wi as isize) as usize;
            horiz[y * wi + x] = (prefix[x1] - prefix[x0]) as f32 / (x1 - x0).max(1) as f32;
        }
    }

    // Vertical pass
    let mut out = vec![0i16; wi * hi];
    let mut col_prefix = vec![0f32; hi + 1];
    for x in 0..wi {
        col_prefix[0] = 0.0;
        for y in 0..hi {
            col_prefix[y + 1] = col_prefix[y] + horiz[y * wi + x];
        }
        for y in 0..hi {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r + 1).min(hi as isize) as usize;
            out[y * wi + x] = ((col_prefix[y1] - col_prefix[y0]) / (y1 - y0).max(1) as f32).round() as i16;
        }
    }
    out
}

/// Binarize text image (white text = 255 on black = 0), matching `detectors/common.py::binarize_text`.
pub fn binarize_text(img: &RgbImage, dual_polarity: bool) -> GrayImage {
    let gray = rgb_to_gray(img);
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return gray;
    }

    if dual_polarity {
        let k = ((w.min(h) / 14) | 1).clamp(15, 35) as usize;
        let local_bg = box_blur_gray(&gray, k);
        let mut out = GrayImage::new(w, h);
        for (i, (&g, p_out)) in gray.as_raw().iter().zip(out.pixels_mut()).enumerate() {
            let bg = local_bg[i];
            let gi = g as i16;
            let dark = bg >= 115 && (bg - gi) > 20;
            let light = bg < 195 && (gi - bg) > 20;
            *p_out = Luma([if dark || light { 255 } else { 0 }]);
        }
        out
    } else {
        let med = median_u8(gray.as_raw());
        let thr = otsu_level(&gray);
        let mut out = GrayImage::new(w, h);
        let invert = med >= 127.0;
        for (&g, p_out) in gray.as_raw().iter().zip(out.pixels_mut()) {
            let fg = if invert { g <= thr } else { g > thr };
            *p_out = Luma([if fg { 255 } else { 0 }]);
        }
        out
    }
}

// ==================== CIE Lab + Bilateral + CLAHE + Adaptive Unsharp Mask ====================

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const DELTA3: f32 = 0.0088564516;
    if t > DELTA3 {
        t.cbrt()
    } else {
        7.787037 * t + 16.0 / 116.0
    }
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        (t - 16.0 / 116.0) / 7.787037
    }
}

fn rgb_to_lab_channels(img: &RgbImage) -> (GrayImage, Vec<f32>, Vec<f32>) {
    let (w, h) = img.dimensions();
    let n = (w as usize) * (h as usize);
    let mut l_img = GrayImage::new(w, h);
    let mut a_ch = Vec::with_capacity(n);
    let mut b_ch = Vec::with_capacity(n);

    for (p, l_out) in img.pixels().zip(l_img.pixels_mut()) {
        let r = srgb_to_linear(p[0] as f32 / 255.0);
        let g = srgb_to_linear(p[1] as f32 / 255.0);
        let b = srgb_to_linear(p[2] as f32 / 255.0);

        let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.950456;
        let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
        let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.088754;

        let fx = lab_f(x);
        let fy = lab_f(y);
        let fz = lab_f(z);

        let l_star = (116.0 * fy - 16.0).clamp(0.0, 100.0);
        let a_star = 500.0 * (fx - fy);
        let b_star = 200.0 * (fy - fz);

        *l_out = Luma([(l_star * 2.55).round().clamp(0.0, 255.0) as u8]);
        a_ch.push(a_star);
        b_ch.push(b_star);
    }
    (l_img, a_ch, b_ch)
}

fn lab_channels_to_rgb(l_img: &GrayImage, a_ch: &[f32], b_ch: &[f32]) -> RgbImage {
    let (w, h) = l_img.dimensions();
    let mut out = RgbImage::new(w, h);
    for (i, (l_px, p_out)) in l_img.pixels().zip(out.pixels_mut()).enumerate() {
        let l_star = l_px[0] as f32 / 2.55;
        let a_star = a_ch[i];
        let b_star = b_ch[i];

        let fy = (l_star + 16.0) / 116.0;
        let fx = fy + a_star / 500.0;
        let fz = fy - b_star / 200.0;

        let x = 0.950456 * lab_f_inv(fx);
        let y = lab_f_inv(fy);
        let z = 1.088754 * lab_f_inv(fz);

        let r = linear_to_srgb(3.2404542 * x - 1.5371385 * y - 0.4985314 * z);
        let g = linear_to_srgb(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z);
        let b = linear_to_srgb(0.0556434 * x - 0.2040259 * y + 1.0572252 * z);

        *p_out = Rgb([
            (r * 255.0).round().clamp(0.0, 255.0) as u8,
            (g * 255.0).round().clamp(0.0, 255.0) as u8,
            (b * 255.0).round().clamp(0.0, 255.0) as u8,
        ]);
    }
    out
}

/// 5x5 Bilateral filter on a single 8-bit channel (`d=5`, `sigma_color=35`, `sigma_space=35`).
fn bilateral_filter_5x5(src: &GrayImage, sigma_color: f32, sigma_space: f32) -> GrayImage {
    let (w, h) = src.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    let raw = src.as_raw();
    let mut out = GrayImage::new(w, h);
    let out_raw = out.as_mut();

    let mut spatial = [0f32; 25];
    let inv_2ss = 1.0 / (2.0 * sigma_space * sigma_space);
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            let d2 = (dx * dx + dy * dy) as f32;
            spatial[((dy + 2) * 5 + (dx + 2)) as usize] = (-d2 * inv_2ss).exp();
        }
    }
    let mut range_lut = [0f32; 256];
    let inv_2sc = 1.0 / (2.0 * sigma_color * sigma_color);
    for d in 0..256 {
        range_lut[d] = (-(d as f32 * d as f32) * inv_2sc).exp();
    }

    for y in 0..hi {
        for x in 0..wi {
            let center = raw[y * wi + x] as i32;
            let mut w_sum = 0.0f32;
            let mut val_sum = 0.0f32;
            for dy in -2i32..=2 {
                let ny = (y as i32 + dy).clamp(0, hi as i32 - 1) as usize;
                let row_off = ny * wi;
                let sp_row = ((dy + 2) * 5) as usize;
                for dx in -2i32..=2 {
                    let nx = (x as i32 + dx).clamp(0, wi as i32 - 1) as usize;
                    let nb = raw[row_off + nx] as i32;
                    let diff = (center - nb).unsigned_abs() as usize;
                    let weight = spatial[sp_row + (dx + 2) as usize] * range_lut[diff];
                    w_sum += weight;
                    val_sum += weight * nb as f32;
                }
            }
            out_raw[y * wi + x] = (val_sum / w_sum.max(1e-6)).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// CLAHE (`clip_limit=2.0`, `tiles=8x8`) with bilinear tile interpolation.
fn clahe_gray(src: &GrayImage, clip_limit: f32, tiles_x: usize, tiles_y: usize) -> GrayImage {
    let (w, h) = src.dimensions();
    let wi = w as usize;
    let hi = h as usize;
    if wi < 8 || hi < 8 {
        return src.clone();
    }
    let tx = tiles_x.min(wi).max(1);
    let ty = tiles_y.min(hi).max(1);
    let raw = src.as_raw();

    let mut luts = vec![[0u8; 256]; tx * ty];
    for gy in 0..ty {
        let y0 = gy * hi / ty;
        let y1 = ((gy + 1) * hi / ty).max(y0 + 1);
        for gx in 0..tx {
            let x0 = gx * wi / tx;
            let x1 = ((gx + 1) * wi / tx).max(x0 + 1);
            let mut hist = [0usize; 256];
            let area = (y1 - y0) * (x1 - x0);
            for y in y0..y1 {
                let row = &raw[y * wi..];
                for x in x0..x1 {
                    hist[row[x] as usize] += 1;
                }
            }
            let limit = ((clip_limit * area as f32 / 256.0).round() as usize).max(1);
            let mut excess = 0usize;
            for h_bin in &mut hist {
                if *h_bin > limit {
                    excess += *h_bin - limit;
                    *h_bin = limit;
                }
            }
            let add_each = excess / 256;
            let rem = excess % 256;
            for (i, h_bin) in hist.iter_mut().enumerate() {
                *h_bin += add_each + usize::from(i < rem);
            }
            let mut cdf = 0usize;
            let mut lut = [0u8; 256];
            let denom = area.max(1) as f32;
            for i in 0..256 {
                cdf += hist[i];
                lut[i] = ((cdf as f32 / denom) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            luts[gy * tx + gx] = lut;
        }
    }

    let mut out = GrayImage::new(w, h);
    let out_raw = out.as_mut();
    let tile_w = wi as f32 / tx as f32;
    let tile_h = hi as f32 / ty as f32;

    for y in 0..hi {
        let fy = (y as f32 + 0.5) / tile_h - 0.5;
        let gy0 = (fy.floor() as isize).clamp(0, ty as isize - 1) as usize;
        let gy1 = (gy0 + 1).min(ty - 1);
        let wy = (fy - gy0 as f32).clamp(0.0, 1.0);

        for x in 0..wi {
            let fx = (x as f32 + 0.5) / tile_w - 0.5;
            let gx0 = (fx.floor() as isize).clamp(0, tx as isize - 1) as usize;
            let gx1 = (gx0 + 1).min(tx - 1);
            let wx = (fx - gx0 as f32).clamp(0.0, 1.0);

            let v = raw[y * wi + x] as usize;
            let c00 = luts[gy0 * tx + gx0][v] as f32;
            let c10 = luts[gy0 * tx + gx1][v] as f32;
            let c01 = luts[gy1 * tx + gx0][v] as f32;
            let c11 = luts[gy1 * tx + gx1][v] as f32;

            let top = c00 + wx * (c10 - c00);
            let bot = c01 + wx * (c11 - c01);
            out_raw[y * wi + x] = (top + wy * (bot - top)).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Classical CV image enhancement pipeline matching `backend/preprocessing/classical_cv.py`.
pub fn enhance_image_classical_cv(
    img: &RgbImage,
    return_stages: bool,
) -> (RgbImage, Vec<StageImageDto>, CvMetricsDto) {
    let t0 = Instant::now();
    let sharpness_before = measure_sharpness(img);

    let (l_orig, a_ch, b_ch) = rgb_to_lab_channels(img);
    let l_denoised = bilateral_filter_5x5(&l_orig, 35.0, 35.0);
    let l_clahe = clahe_gray(&l_denoised, 2.0, 8, 8);

    let mut amount = 0.85f32;
    if sharpness_before > 1200.0 {
        amount = amount.min(0.45);
    } else if sharpness_before < 120.0 {
        amount = amount.max(1.15);
    }
    let blurred = gaussian_blur_f32(&l_clahe, 1.0);
    let (w, h) = l_clahe.dimensions();
    let mut l_sharp = GrayImage::new(w, h);
    for ((&orig_v, &blur_v), out_px) in l_clahe
        .as_raw()
        .iter()
        .zip(blurred.as_raw().iter())
        .zip(l_sharp.pixels_mut())
    {
        let o = orig_v as f32;
        let diff = o - blur_v as f32;
        let v = if diff.abs() > 6.0 {
            (o + amount * diff).round().clamp(0.0, 255.0) as u8
        } else {
            orig_v
        };
        *out_px = Luma([v]);
    }

    let enhanced = lab_channels_to_rgb(&l_sharp, &a_ch, &b_ch);
    let sharpness_after = measure_sharpness(&enhanced);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut stages = Vec::new();
    if return_stages {
        let items: Vec<(&str, &str, String)> = vec![
            (
                "cv_l_orig",
                "1. Kênh sáng Lab-L gốc",
                encode_gray_to_png_base64(&l_orig),
            ),
            (
                "cv_bilateral",
                "2. Khử nhiễu Bilateral (giữ biên chữ)",
                encode_gray_to_png_base64(&l_denoised),
            ),
            (
                "cv_clahe",
                "3. Tăng tương phản cục bộ CLAHE",
                encode_gray_to_png_base64(&l_clahe),
            ),
            (
                "cv_unsharp",
                "4. Làm nét có ngưỡng (Thresholded Unsharp Mask)",
                encode_gray_to_png_base64(&l_sharp),
            ),
            (
                "cv_enhanced",
                "5. Ảnh đầu ra sau tiền xử lý Classical CV",
                encode_rgb_to_png_base64(&enhanced),
            ),
        ];
        for (key, label, b64) in items {
            if !b64.is_empty() {
                stages.push(StageImageDto {
                    key: key.to_string(),
                    label: label.to_string(),
                    image_base64: b64,
                    description: None,
                });
            }
        }
    }

    let metrics = CvMetricsDto {
        enabled: true,
        sharpness_before: (sharpness_before * 10.0).round() / 10.0,
        sharpness_after: (sharpness_after * 10.0).round() / 10.0,
        unsharp_amount: (amount as f64 * 100.0).round() / 100.0,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
    };

    (enhanced, stages, metrics)
}
