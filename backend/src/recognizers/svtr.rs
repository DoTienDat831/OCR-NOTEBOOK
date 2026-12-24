use image::{imageops, GrayImage, Luma, Rgb, RgbImage};
use imageproc::filter::gaussian_blur_f32;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

use crate::cv::{
    binarize_text, border_median_gray, encode_rgb_to_png_base64, median_u8, percentile_u8,
    rgb_to_gray, smart_resize_gray, smart_resize_rgb,
};
use crate::recognizers::ctc::{
    ctc_greedy_decode, ctc_greedy_decode_detailed, split_1d_runs, CtcDetailedDecode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvtrVariant {
    Crnn,
    Svtr,
    SvtrVn,
}

pub struct SvtrRecognizer {
    session: Session,
    input_name: String,
    expect_rgb: bool,
    chars: Vec<char>,
    img_height: usize,
    max_width: usize,
    variant: SvtrVariant,
}

impl SvtrRecognizer {
    pub fn load(
        onnx_path: &Path,
        chars: Vec<char>,
        img_height: usize,
        max_width: usize,
        variant: SvtrVariant,
    ) -> Result<Self, String> {
        let session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("SVTR session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("SVTR intra threads: {e}"))?
            .commit_from_file(onnx_path)
            .map_err(|e| format!("Không nạp được ONNX ({}): {e}", onnx_path.display()))?;

        let (input_name, expect_rgb) = if let Some(inp) = session.inputs().first() {
            let name = inp.name().to_string();
            let is_rgb = inp
                .dtype()
                .tensor_shape()
                .and_then(|s| s.get(1).copied())
                .is_some_and(|ch| ch == 3);
            (name, is_rgb)
        } else {
            ("input".to_string(), false)
        };

        Ok(Self {
            session,
            input_name,
            expect_rgb,
            chars,
            img_height,
            max_width,
            variant,
        })
    }

    fn run_tensor(&mut self, input: Array4<f32>) -> Result<(String, f32), String> {
        let tensor = Tensor::from_array(input).map_err(|e| format!("SVTR tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("SVTR run: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("SVTR extract: {e}"))?;

        if shape.len() != 3 {
            return Ok((String::new(), 0.0));
        }
        let d0 = shape[0] as usize;
        let d1 = shape[1] as usize;
        let d2 = shape[2] as usize;

        if d0 == 1 && d1 != 1 {
            // (1, T, C) PaddleOCR / SVTR format
            Ok(ctc_greedy_decode(data, d1, d2, &self.chars))
        } else {
            // (T, 1, C) PyTorch CRNN format -> contiguous (T, C)
            let mut flat = Vec::with_capacity(d0 * d2);
            for t in 0..d0 {
                let offset = t * d1 * d2;
                flat.extend_from_slice(&data[offset..offset + d2]);
            }
            Ok(ctc_greedy_decode(&flat, d0, d2, &self.chars))
        }
    }

    fn run_tensor_detailed(&mut self, input: Array4<f32>) -> Result<CtcDetailedDecode, String> {
        let tensor = Tensor::from_array(input).map_err(|e| format!("SVTR tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("SVTR run: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("SVTR extract: {e}"))?;

        if shape.len() != 3 {
            return Ok(CtcDetailedDecode {
                text: String::new(),
                confidence: 0.0,
                t_steps: 0,
                num_classes: self.chars.len() + 1,
                steps: Vec::new(),
            });
        }
        let d0 = shape[0] as usize;
        let d1 = shape[1] as usize;
        let d2 = shape[2] as usize;

        if d0 == 1 && d1 != 1 {
            Ok(ctc_greedy_decode_detailed(data, d1, d2, &self.chars))
        } else {
            let mut flat = Vec::with_capacity(d0 * d2);
            for t in 0..d0 {
                let offset = t * d1 * d2;
                flat.extend_from_slice(&data[offset..offset + d2]);
            }
            Ok(ctc_greedy_decode_detailed(&flat, d0, d2, &self.chars))
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.chars.len() + 1
    }

    pub fn img_height(&self) -> usize {
        self.img_height
    }

    pub fn max_width(&self) -> usize {
        self.max_width
    }

    pub fn inspect_crop(&mut self, crop: &RgbImage) -> Result<SvtrInspectResult, String> {
        let (orig_w, orig_h) = crop.dimensions();
        let gray = rgb_to_gray(crop);
        let bg_med = border_median_gray(&gray) as f32;
        let is_dark_bg = bg_med < 145.0;

        let primary_invert = match self.variant {
            SvtrVariant::SvtrVn => !is_dark_bg,
            _ => false,
        };

        let mut chosen_invert = primary_invert;
        let mut chosen_tensor = if self.expect_rgb {
            self.preprocess_rgb(crop, primary_invert)
        } else {
            self.preprocess_gray(crop, primary_invert)
        };
        let mut decoded = self.run_tensor_detailed(chosen_tensor.clone())?;
        let mut used_fallback = false;

        let alt_thresh = match self.variant {
            SvtrVariant::SvtrVn => {
                if is_dark_bg {
                    0.72
                } else {
                    0.85
                }
            }
            SvtrVariant::Svtr => 0.85,
            SvtrVariant::Crnn => 0.0,
        };

        if alt_thresh > 0.0 && (decoded.text.is_empty() || decoded.confidence < alt_thresh) {
            let alt_tensor = if self.expect_rgb {
                self.preprocess_rgb(crop, !primary_invert)
            } else {
                self.preprocess_gray(crop, !primary_invert)
            };
            let alt_decoded = self.run_tensor_detailed(alt_tensor.clone())?;
            if !alt_decoded.text.is_empty()
                && (alt_decoded.confidence > decoded.confidence || decoded.text.is_empty())
            {
                chosen_invert = !primary_invert;
                chosen_tensor = alt_tensor;
                decoded = alt_decoded;
                used_fallback = true;
            }
        }

        let tensor_channels = chosen_tensor.shape()[1];
        let tensor_height = chosen_tensor.shape()[2];
        let tensor_width = chosen_tensor.shape()[3];

        let preproc_rgb = tensor_to_rgb(&chosen_tensor);
        let timeline_rgb = render_ctc_timeline_overlay(&preproc_rgb, &decoded);

        Ok(SvtrInspectResult {
            orig_w,
            orig_h,
            bg_median: bg_med,
            is_dark_bg,
            used_invert: chosen_invert,
            used_fallback,
            tensor_channels,
            tensor_height,
            tensor_width,
            crop_base64: encode_rgb_to_png_base64(crop),
            preprocessed_base64: encode_rgb_to_png_base64(&preproc_rgb),
            timeline_overlay_base64: encode_rgb_to_png_base64(&timeline_rgb),
            decoded,
        })
    }

    fn to_best_gray(crop: &RgbImage) -> GrayImage {
        let std_gray = rgb_to_gray(crop);
        let std_val = channel_std(std_gray.as_raw());
        let (w, h) = crop.dimensions();
        let mut best = std_gray;
        let mut best_std = std_val * 1.15;

        for c in 0..3 {
            let mut ch_img = GrayImage::new(w, h);
            for (p, out) in crop.pixels().zip(ch_img.pixels_mut()) {
                *out = Luma([p[c]]);
            }
            let s = channel_std(ch_img.as_raw());
            if s > best_std {
                best_std = s;
                best = ch_img;
            }
        }
        best
    }

    fn preprocess_gray(&self, crop: &RgbImage, invert: bool) -> Array4<f32> {
        let h_target = self.img_height;
        let max_w = self.max_width;
        let (w, h) = crop.dimensions();
        if w == 0 || h == 0 {
            return Array4::<f32>::zeros((1, 1, h_target, 32));
        }

        let mut gray = match self.variant {
            SvtrVariant::Svtr => Self::to_best_gray(crop),
            SvtrVariant::Crnn | SvtrVariant::SvtrVn => rgb_to_gray(crop),
        };
        if invert {
            for p in gray.pixels_mut() {
                p[0] = 255 - p[0];
            }
        }

        if self.variant != SvtrVariant::Crnn {
            // Contrast stretch p1..p99
            let p1 = percentile_u8(gray.as_raw(), 1.0) as f32;
            let p99 = percentile_u8(gray.as_raw(), 99.0) as f32;
            if (p99 - p1) > 18.0 {
                let scale = 255.0 / (p99 - p1);
                for p in gray.pixels_mut() {
                    p[0] = ((p[0] as f32 - p1) * scale).round().clamp(0.0, 255.0) as u8;
                }
            }

            // Border pad
            let bg_pad = border_median_gray(&gray).round().clamp(0.0, 255.0) as u8;
            let (py_fac, px_fac) = if self.variant == SvtrVariant::SvtrVn {
                (0.10f32, 0.12f32)
            } else {
                (0.12f32, 0.15f32)
            };
            let pad_y = ((h as f32 * py_fac).round() as u32).max(3);
            let pad_x = ((h as f32 * px_fac).round() as u32).max(4);
            let mut padded = GrayImage::from_pixel(w + 2 * pad_x, h + 2 * pad_y, Luma([bg_pad]));
            imageops::overlay(&mut padded, &gray, pad_x as i64, pad_y as i64);

            let (pw, ph) = padded.dimensions();
            let new_w = ((pw as f32 * h_target as f32 / ph.max(1) as f32).round() as usize)
                .clamp(8, max_w);
            let mut resized = smart_resize_gray(&padded, new_w as u32, h_target as u32);

            // Mild unsharp for small crops
            let (thresh_h, max_s, denom, sigma) = if self.variant == SvtrVariant::SvtrVn {
                (28u32, 0.18f32, 14.0f32, 0.85f32)
            } else {
                (32u32, 0.22f32, 16.0f32, 0.90f32)
            };
            if h < thresh_h {
                let s = (max_s * (thresh_h - h) as f32 / denom).clamp(0.0, max_s);
                if s > 0.02 {
                    let blur = gaussian_blur_f32(&resized, sigma);
                    for (p, b) in resized.pixels_mut().zip(blur.pixels()) {
                        let v = (1.0 + s) * p[0] as f32 - s * b[0] as f32;
                        p[0] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }

            let target_w = (((new_w + 15) / 4) * 4).clamp(128.min(max_w), max_w);
            let bg_norm = ((bg_pad as f32 / 255.0) - 0.5) / 0.5;
            let mut arr = Array4::<f32>::from_elem((1, 1, h_target, target_w), bg_norm);
            for y in 0..h_target {
                for x in 0..new_w.min(target_w) {
                    let v = resized.get_pixel(x as u32, y as u32)[0] as f32 / 255.0;
                    arr[[0, 0, y, x]] = (v - 0.5) / 0.5;
                }
            }
            arr
        } else {
            let new_w = ((w as f32 * h_target as f32 / h.max(1) as f32).round() as usize)
                .clamp(8, max_w);
            let resized = smart_resize_gray(&gray, new_w as u32, h_target as u32);
            let med = median_u8(resized.as_raw()) as f32 / 255.0;
            let target_w = (((new_w + 15) / 4) * 4).clamp(32, max_w);
            let mut arr = Array4::<f32>::from_elem((1, 1, h_target, target_w), (med - 0.5) / 0.5);
            for y in 0..h_target {
                for x in 0..new_w.min(target_w) {
                    let v = resized.get_pixel(x as u32, y as u32)[0] as f32 / 255.0;
                    arr[[0, 0, y, x]] = (v - 0.5) / 0.5;
                }
            }
            arr
        }
    }

    fn preprocess_rgb(&self, crop: &RgbImage, invert: bool) -> Array4<f32> {
        let h_target = self.img_height;
        let max_w = self.max_width;
        let (w, h) = crop.dimensions();
        let new_w =
            ((w as f32 * h_target as f32 / h.max(1) as f32).round() as usize).clamp(8, max_w);
        let mut resized = smart_resize_rgb(crop, new_w as u32, h_target as u32, false);
        if invert {
            for p in resized.pixels_mut() {
                p[0] = 255 - p[0];
                p[1] = 255 - p[1];
                p[2] = 255 - p[2];
            }
        }
        let target_w = (((new_w + 15) / 4) * 4).clamp(32, max_w);
        let mut r_vals = Vec::with_capacity((new_w * h_target) as usize);
        let mut g_vals = Vec::with_capacity((new_w * h_target) as usize);
        let mut b_vals = Vec::with_capacity((new_w * h_target) as usize);
        for p in resized.pixels() {
            r_vals.push(p[0]);
            g_vals.push(p[1]);
            b_vals.push(p[2]);
        }
        let med_rgb = [
            ((median_u8(&r_vals) as f32 / 255.0) - 0.5) / 0.5,
            ((median_u8(&g_vals) as f32 / 255.0) - 0.5) / 0.5,
            ((median_u8(&b_vals) as f32 / 255.0) - 0.5) / 0.5,
        ];
        let mut arr = Array4::<f32>::zeros((1, 3, h_target, target_w));
        for c in 0..3 {
            arr.slice_mut(ndarray::s![0, c, .., ..]).fill(med_rgb[c]);
        }
        for y in 0..h_target {
            for x in 0..new_w.min(target_w) {
                let p = resized.get_pixel(x as u32, y as u32);
                arr[[0, 0, y, x]] = ((p[0] as f32 / 255.0) - 0.5) / 0.5;
                arr[[0, 1, y, x]] = ((p[1] as f32 / 255.0) - 0.5) / 0.5;
                arr[[0, 2, y, x]] = ((p[2] as f32 / 255.0) - 0.5) / 0.5;
            }
        }
        arr
    }

    fn recognize_single_pass(&mut self, crop: &RgbImage, invert: bool) -> Result<(String, f32), String> {
        let input = if self.expect_rgb {
            self.preprocess_rgb(crop, invert)
        } else {
            self.preprocess_gray(crop, invert)
        };
        self.run_tensor(input)
    }

    pub fn recognize_crop(&mut self, crop: &RgbImage) -> Result<(String, f32), String> {
        let (w, h) = crop.dimensions();
        if w < 4 || h < 4 {
            return Ok((String::new(), 0.0));
        }

        match self.variant {
            SvtrVariant::Crnn => self.recognize_single_pass(crop, false),
            SvtrVariant::Svtr => {
                let (mut text, mut conf) = self.recognize_single_pass(crop, false)?;
                let gray = Self::to_best_gray(crop);
                let bg_med = border_median_gray(&gray);
                let p2 = percentile_u8(gray.as_raw(), 2.0);
                let p98 = percentile_u8(gray.as_raw(), 98.0);
                let is_light_on_color =
                    bg_med < 145.0 || ((p98 - bg_med) > (bg_med - p2) * 1.15);

                if is_light_on_color || conf < 0.85 {
                    let (text_inv, conf_inv) = self.recognize_single_pass(crop, true)?;
                    if !text_inv.is_empty()
                        && (conf_inv > conf || (is_light_on_color && text.is_empty()))
                    {
                        text = text_inv;
                        conf = conf_inv;
                    }
                }
                Ok((text, conf))
            }
            SvtrVariant::SvtrVn => {
                let gray = rgb_to_gray(crop);
                let bg_med = border_median_gray(&gray);
                let is_dark_bg = bg_med < 145.0;
                let primary_invert = !is_dark_bg;

                let (mut text, mut conf) = self.recognize_single_pass(crop, primary_invert)?;
                let alt_thresh = if is_dark_bg { 0.72 } else { 0.85 };
                if text.is_empty() || conf < alt_thresh {
                    let (text_alt, conf_alt) = self.recognize_single_pass(crop, !primary_invert)?;
                    if !text_alt.is_empty() && (conf_alt > conf || text.is_empty()) {
                        text = text_alt;
                        conf = conf_alt;
                    }
                }
                Ok((text, conf))
            }
        }
    }

    pub fn recognize_region(
        &mut self,
        crop: &RgbImage,
        is_vertical: bool,
    ) -> Result<(String, f32), String> {
        let (w, h) = crop.dimensions();
        if w < 6 || h < 6 {
            return Ok((String::new(), 0.0));
        }

        // Rotate vertical crop 90° CCW for horizontal line recognizers if tall
        let work = if is_vertical && h > w {
            imageops::rotate270(crop)
        } else {
            crop.clone()
        };

        let (ww, wh) = work.dimensions();
        let bin = binarize_text(&work, true);

        let mut row_mask = vec![false; wh as usize];
        let row_thresh = ((ww as f32 * 0.005) as usize).max(2);
        for y in 0..wh as usize {
            let mut cnt = 0usize;
            for x in 0..ww as usize {
                if bin.get_pixel(x as u32, y as u32)[0] > 0 {
                    cnt += 1;
                }
            }
            row_mask[y] = cnt >= row_thresh;
        }
        let min_len = if self.variant == SvtrVariant::Crnn { 6 } else { 8 };
        let spans = split_1d_runs(&row_mask, 2, min_len);

        let should_split_lines = match self.variant {
            SvtrVariant::Crnn => spans.len() > 1,
            SvtrVariant::Svtr | SvtrVariant::SvtrVn => wh >= 56 && spans.len() > 1,
        };

        if !should_split_lines {
            return self.recognize_long_line(&work);
        }

        let mut texts = Vec::new();
        let mut confs = Vec::new();
        for (y1, y2) in spans {
            let lh = y2.saturating_sub(y1);
            let pad = if self.variant == SvtrVariant::Crnn {
                2usize
            } else {
                ((lh as f32 * 0.12).round() as usize).max(3)
            };
            let sy1 = y1.saturating_sub(pad) as u32;
            let sy2 = (y2 + pad).min(wh as usize) as u32;
            let line_img = imageops::crop_imm(&work, 0, sy1, ww, (sy2 - sy1).max(1)).to_image();
            let (t, c) = self.recognize_long_line(&line_img)?;
            if !t.trim().is_empty() {
                texts.push(t.trim().to_string());
                confs.push(c);
            }
        }

        if texts.is_empty() {
            return self.recognize_crop(&work);
        }
        let joiner = if is_vertical { "" } else { "\n" };
        let mean_conf = confs.iter().sum::<f32>() / confs.len() as f32;
        Ok((texts.join(joiner), mean_conf))
    }

    fn recognize_long_line(&mut self, line: &RgbImage) -> Result<(String, f32), String> {
        let (w, h) = line.dimensions();
        let scaled_w = (w as f32 * self.img_height as f32 / h.max(1) as f32).round() as usize;
        if scaled_w <= self.max_width {
            return self.recognize_crop(line);
        }

        let bin = binarize_text(line, true);
        let mut col_ink = vec![0usize; w as usize];
        for x in 0..w as usize {
            let mut cnt = 0usize;
            for y in 0..h as usize {
                if bin.get_pixel(x as u32, y as u32)[0] > 0 {
                    cnt += 1;
                }
            }
            col_ink[x] = cnt;
        }

        let max_chunk_px = ((self.max_width as f32 * 0.9 * h as f32 / self.img_height.max(1) as f32)
            as usize)
            .max(32);
        let search_start_ratio = if self.variant == SvtrVariant::Crnn { 0.65 } else { 0.55 };

        let mut parts = Vec::new();
        let mut confs = Vec::new();
        let mut cur = 0usize;
        let wi = w as usize;
        while cur < wi {
            let max_end = (cur + max_chunk_px).min(wi);
            let end = if max_end >= wi {
                wi
            } else {
                let s_start = (cur + (max_chunk_px as f32 * search_start_ratio) as usize).min(max_end);
                let mut best_x = max_end;
                let mut best_ink = usize::MAX;
                for x in s_start..max_end {
                    if col_ink[x] < best_ink {
                        best_ink = col_ink[x];
                        best_x = x;
                    }
                }
                if best_x <= cur + 8 {
                    max_end
                } else {
                    best_x
                }
            };

            let sub = imageops::crop_imm(line, cur as u32, 0, (end - cur).max(1) as u32, h).to_image();
            let (t, c) = self.recognize_crop(&sub)?;
            if !t.is_empty() {
                parts.push(t);
                confs.push(c);
            }
            cur = end;
        }

        if confs.is_empty() {
            Ok((String::new(), 0.0))
        } else {
            Ok((parts.join(""), confs.iter().sum::<f32>() / confs.len() as f32))
        }
    }
}

fn channel_std(data: &[u8]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let n = data.len() as f64;
    let mean = data.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = data
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt() as f32
}

#[derive(Debug, Clone)]
pub struct SvtrInspectResult {
    pub orig_w: u32,
    pub orig_h: u32,
    pub bg_median: f32,
    pub is_dark_bg: bool,
    pub used_invert: bool,
    pub used_fallback: bool,
    pub tensor_channels: usize,
    pub tensor_height: usize,
    pub tensor_width: usize,
    pub crop_base64: String,
    pub preprocessed_base64: String,
    pub timeline_overlay_base64: String,
    pub decoded: CtcDetailedDecode,
}

fn tensor_to_rgb(arr: &Array4<f32>) -> RgbImage {
    let c = arr.shape()[1];
    let h = arr.shape()[2];
    let w = arr.shape()[3];
    let mut out = RgbImage::new(w.max(1) as u32, h.max(1) as u32);
    for y in 0..h {
        for x in 0..w {
            let to_u8 = |v: f32| -> u8 { ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8 };
            if c >= 3 {
                let r = to_u8(arr[[0, 0, y, x]]);
                let g = to_u8(arr[[0, 1, y, x]]);
                let b = to_u8(arr[[0, 2, y, x]]);
                out.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            } else {
                let g = to_u8(arr[[0, 0, y, x]]);
                out.put_pixel(x as u32, y as u32, Rgb([g, g, g]));
            }
        }
    }
    out
}

/// Overlay CTC time-step columns (`T` steps) onto the preprocessed SVTR input image:
/// - Vertical grid lines show each SVTR horizontal token slice (`W / T` px).
/// - Bright emerald highlight marks emitted character timesteps (`is_emitted`).
/// - Warm amber highlight marks consecutive duplicate timesteps collapsed by CTC (`is_duplicate`).
fn render_ctc_timeline_overlay(preproc: &RgbImage, decoded: &CtcDetailedDecode) -> RgbImage {
    let (pw, ph) = preproc.dimensions();
    let scale = if ph < 96 { 2u32 } else { 1u32 };
    let vis_w = (pw * scale).max(1);
    let vis_h = (ph * scale).max(1);
    let mut vis = if scale > 1 {
        imageops::resize(preproc, vis_w, vis_h, imageops::FilterType::Nearest)
    } else {
        preproc.clone()
    };

    let t_steps = decoded.t_steps;
    if t_steps == 0 || decoded.steps.is_empty() {
        return vis;
    }

    for st in &decoded.steps {
        let x0 = ((st.step as f32 / t_steps as f32) * vis_w as f32).floor() as u32;
        let x1 = ((((st.step + 1) as f32 / t_steps as f32) * vis_w as f32).ceil() as u32)
            .min(vis_w);

        // Tô màu cột thời gian có phát sinh ký tự hoặc ký tự lặp bị CTC gộp
        if st.is_emitted || st.is_duplicate {
            let (tr, tg, tb, alpha) = if st.is_emitted {
                (16.0f32, 185.0f32, 129.0f32, 0.36f32) // Emerald: emitted char
            } else {
                (245.0f32, 158.0f32, 11.0f32, 0.24f32) // Amber: duplicate collapsed
            };
            for y in 0..vis_h {
                for x in x0..x1 {
                    let p = vis.get_pixel(x, y);
                    let r = (p[0] as f32 * (1.0 - alpha) + tr * alpha).round().clamp(0.0, 255.0) as u8;
                    let g = (p[1] as f32 * (1.0 - alpha) + tg * alpha).round().clamp(0.0, 255.0) as u8;
                    let b = (p[2] as f32 * (1.0 - alpha) + tb * alpha).round().clamp(0.0, 255.0) as u8;
                    vis.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
            // Vạch màu đậm ở mép trên cùng của cột để dễ đối chiếu
            let bar_h = (vis_h / 12).clamp(3, 6);
            let bar_col = if st.is_emitted {
                Rgb([16, 185, 129])
            } else {
                Rgb([245, 158, 11])
            };
            for y in 0..bar_h.min(vis_h) {
                for x in x0..x1 {
                    vis.put_pixel(x, y, bar_col);
                }
            }
        }

        // Đường chia cột lưới bước thời gian CTC (mờ nhẹ)
        if x0 > 0 && x0 < vis_w {
            for y in 0..vis_h {
                let p = vis.get_pixel(x0, y);
                let r = (p[0] as f32 * 0.72 + 56.0 * 0.28) as u8;
                let g = (p[1] as f32 * 0.72 + 189.0 * 0.28) as u8;
                let b = (p[2] as f32 * 0.72 + 248.0 * 0.28) as u8;
                vis.put_pixel(x0, y, Rgb([r, g, b]));
            }
        }
    }

    vis
}
