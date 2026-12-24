use image::{imageops, RgbImage};
use ndarray::{Array2, Array4, ArrayD, IxDyn};
use ort::session::Session;
use ort::value::Tensor;
use serde_json::Value;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

use crate::cv::rgb_to_gray;

pub struct MangaOcrRecognizer {
    enc_session: Session,
    dec_session: Session,
    enc_in_name: String,
    vocab: Vec<String>,
    bos_id: i64,
    eos_id: i64,
    max_length: usize,
}

impl MangaOcrRecognizer {
    pub fn load(
        enc_path: &Path,
        dec_path: &Path,
        vocab_path: &Path,
        config_path: Option<&Path>,
    ) -> Result<Self, String> {
        let enc_session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("MangaOCR enc builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("MangaOCR enc threads: {e}"))?
            .commit_from_file(enc_path)
            .map_err(|e| format!("Không nạp được MangaOCR encoder ({}): {e}", enc_path.display()))?;

        let dec_session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("MangaOCR dec builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("MangaOCR dec threads: {e}"))?
            .commit_from_file(dec_path)
            .map_err(|e| format!("Không nạp được MangaOCR decoder ({}): {e}", dec_path.display()))?;

        let enc_in_name = enc_session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());

        let vocab_str = std::fs::read_to_string(vocab_path)
            .map_err(|e| format!("Không đọc được vocab.txt ({}): {e}", vocab_path.display()))?;
        let vocab: Vec<String> = vocab_str
            .lines()
            .map(|l| l.trim_end_matches(&['\r', '\n'][..]).to_string())
            .collect();

        let mut bos_id = 2i64;
        let mut eos_id = 3i64;
        if let Some(cfg_p) = config_path {
            if let Ok(cfg_str) = std::fs::read_to_string(cfg_p) {
                if let Ok(v) = serde_json::from_str::<Value>(&cfg_str) {
                    if let Some(b) = v.get("decoder_start_token_id").and_then(|x| x.as_i64()) {
                        bos_id = b;
                    }
                    if let Some(e) = v.get("eos_token_id").and_then(|x| x.as_i64()) {
                        eos_id = e;
                    }
                }
            }
        }

        Ok(Self {
            enc_session,
            dec_session,
            enc_in_name,
            vocab,
            bos_id,
            eos_id,
            max_length: 96,
        })
    }

    fn preprocess(crop: &RgbImage) -> Array4<f32> {
        let gray = rgb_to_gray(crop);
        let resized = imageops::resize(&gray, 224, 224, imageops::FilterType::Triangle);
        let mut arr = Array4::<f32>::zeros((1, 3, 224, 224));
        for y in 0..224 {
            for x in 0..224 {
                let v = ((resized.get_pixel(x as u32, y as u32)[0] as f32 / 255.0) - 0.5) / 0.5;
                arr[[0, 0, y, x]] = v;
                arr[[0, 1, y, x]] = v;
                arr[[0, 2, y, x]] = v;
            }
        }
        arr
    }

    pub fn recognize_crop(&mut self, crop: &RgbImage) -> Result<(String, f32), String> {
        let (w, h) = crop.dimensions();
        if w < 6 || h < 6 {
            return Ok((String::new(), 0.0));
        }

        let pix = Self::preprocess(crop);
        let enc_tensor = Tensor::from_array(pix).map_err(|e| format!("MangaOCR enc tensor: {e}"))?;
        let enc_outputs = self
            .enc_session
            .run(ort::inputs![self.enc_in_name.as_str() => enc_tensor])
            .map_err(|e| format!("MangaOCR enc run: {e}"))?;
        let (enc_shape, enc_data) = enc_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("MangaOCR enc extract: {e}"))?;
        let enc_dims: Vec<usize> = enc_shape.iter().map(|&d| d as usize).collect();
        let enc_hidden = ArrayD::from_shape_vec(IxDyn(&enc_dims), enc_data.to_vec())
            .map_err(|e| format!("MangaOCR enc shape: {e}"))?;
        drop(enc_outputs);

        let mut token_ids: Vec<i64> = vec![self.bos_id];
        let mut token_probs: Vec<f32> = Vec::new();

        for _ in 0..self.max_length {
            let ids_arr = Array2::from_shape_vec((1, token_ids.len()), token_ids.clone())
                .map_err(|e| format!("MangaOCR ids shape: {e}"))?;
            let ids_tensor =
                Tensor::from_array(ids_arr).map_err(|e| format!("MangaOCR ids tensor: {e}"))?;
            let enc_t = Tensor::from_array(enc_hidden.clone())
                .map_err(|e| format!("MangaOCR enc clone tensor: {e}"))?;

            let dec_outputs = self
                .dec_session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "encoder_hidden_states" => enc_t
                ])
                .map_err(|e| format!("MangaOCR dec run: {e}"))?;

            let (logits_shape, logits_data) = dec_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("MangaOCR logits extract: {e}"))?;
            let seq_len = logits_shape[1] as usize;
            let vocab_size = logits_shape[2] as usize;
            let last_row = &logits_data[(seq_len - 1) * vocab_size..seq_len * vocab_size];

            let mut max_v = f32::NEG_INFINITY;
            let mut best_id = 0usize;
            for (idx, &v) in last_row.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    best_id = idx;
                }
            }
            if best_id as i64 == self.eos_id {
                break;
            }
            let sum_exp: f32 = last_row.iter().map(|&v| (v - max_v).exp()).sum();
            let prob = 1.0 / sum_exp.max(1e-12);
            token_ids.push(best_id as i64);
            token_probs.push(prob);
        }

        let text = self.decode_ids(&token_ids);
        if text.is_empty() {
            return Ok((String::new(), 0.0));
        }
        let conf = if token_probs.is_empty() {
            0.9
        } else {
            (token_probs.iter().sum::<f32>() / token_probs.len() as f32).clamp(0.0, 1.0)
        };
        Ok((text, conf))
    }

    fn decode_ids(&self, token_ids: &[i64]) -> String {
        let mut joined = String::new();
        for &tid in token_ids {
            if tid < 0 || (tid as usize) >= self.vocab.len() {
                continue;
            }
            let tok = &self.vocab[tid as usize];
            if matches!(tok.as_str(), "[PAD]" | "[UNK]" | "[CLS]" | "[SEP]" | "[MASK]") {
                continue;
            }
            if let Some(stripped) = tok.strip_prefix("##") {
                joined.push_str(stripped);
            } else {
                joined.push_str(tok);
            }
        }
        joined
            .nfkc()
            .collect::<String>()
            .split_whitespace()
            .collect::<String>()
    }
}
