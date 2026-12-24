pub mod ctc;
pub mod manga_ocr;
pub mod svtr;

use image::RgbImage;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::models_dto::ModelInfoDto;
use manga_ocr::MangaOcrRecognizer;
use svtr::{SvtrRecognizer, SvtrVariant};

pub struct SvtrHybridRecognizer {
    members: Vec<(String, Arc<Mutex<Recognizer>>)>,
}

impl SvtrHybridRecognizer {
    pub fn new(members: Vec<(String, Arc<Mutex<Recognizer>>)>) -> Self {
        Self { members }
    }

    fn run_ensemble<F>(&self, runner: F) -> Result<(String, f32), String>
    where
        F: Fn(&mut Recognizer) -> Result<(String, f32), String> + Sync,
    {
        if self.members.is_empty() {
            return Err("SVTRv2 Hybrid không có mô hình thành phần nào.".to_string());
        }

        // Chạy song song cả 3 mô hình SVTRv2 trên các luồng riêng để tối ưu tốc độ
        let results: Vec<Result<(String, f32), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .members
                .iter()
                .map(|(id, rec_arc)| {
                    let runner_ref = &runner;
                    s.spawn(move || {
                        let mut guard = rec_arc
                            .lock()
                            .map_err(|e| format!("Lock lỗi ({id}): {e}"))?;
                        runner_ref(&mut guard)
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err("SVTRv2 Hybrid worker thread panicked".to_string()),
                })
                .collect()
        });

        let mut best_text = String::new();
        let mut best_conf: f32 = -1.0;
        let mut last_err: Option<String> = None;

        for res in results {
            match res {
                Ok((text, conf)) => {
                    let cleaned = text.trim();
                    if cleaned.is_empty() {
                        continue;
                    }
                    let is_better = best_text.is_empty()
                        || conf > best_conf + 1e-4
                        || ((conf - best_conf).abs() <= 1e-4
                            && cleaned.chars().count() > best_text.chars().count());
                    if is_better {
                        best_text = cleaned.to_string();
                        best_conf = conf;
                    }
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }

        if best_text.is_empty() {
            if let Some(err) = last_err {
                return Err(err);
            }
            return Ok((String::new(), 0.0));
        }

        Ok((best_text, best_conf.clamp(0.0, 1.0)))
    }

    pub fn recognize_region(
        &mut self,
        crop: &RgbImage,
        is_vertical: bool,
    ) -> Result<(String, f32), String> {
        self.run_ensemble(|rec| {
            let (mut t, mut c) = rec.recognize_region(crop, is_vertical)?;
            if t.trim().is_empty() {
                (t, c) = rec.recognize_crop(crop)?;
            }
            Ok((t, c))
        })
    }

    pub fn recognize_crop(&mut self, crop: &RgbImage) -> Result<(String, f32), String> {
        self.run_ensemble(|rec| rec.recognize_crop(crop))
    }
}

pub enum Recognizer {
    Svtr(SvtrRecognizer),
    SvtrHybrid(SvtrHybridRecognizer),
    MangaOcr(MangaOcrRecognizer),
}

impl Recognizer {
    pub fn is_2d_manga(&self) -> bool {
        matches!(self, Recognizer::MangaOcr(_))
    }

    pub fn recognize_region(
        &mut self,
        crop: &RgbImage,
        is_vertical: bool,
    ) -> Result<(String, f32), String> {
        match self {
            Recognizer::Svtr(r) => r.recognize_region(crop, is_vertical),
            Recognizer::SvtrHybrid(r) => r.recognize_region(crop, is_vertical),
            Recognizer::MangaOcr(r) => r.recognize_crop(crop),
        }
    }

    pub fn recognize_crop(&mut self, crop: &RgbImage) -> Result<(String, f32), String> {
        match self {
            Recognizer::Svtr(r) => r.recognize_crop(crop),
            Recognizer::SvtrHybrid(r) => r.recognize_crop(crop),
            Recognizer::MangaOcr(r) => r.recognize_crop(crop),
        }
    }

    pub fn inspect_crop_svtr(
        &mut self,
        crop: &RgbImage,
    ) -> Result<(svtr::SvtrInspectResult, usize, usize, usize), String> {
        match self {
            Recognizer::Svtr(r) => {
                let res = r.inspect_crop(crop)?;
                Ok((res, r.vocab_size(), r.img_height(), r.max_width()))
            }
            Recognizer::SvtrHybrid(_) => {
                Err("Vui lòng chọn mô hình SVTR đơn lẻ (svtrv2_ja_vn_finetuned) để phân tích chi tiết.".to_string())
            }
            Recognizer::MangaOcr(_) => {
                Err("MangaOCR dùng kiến trúc ViT Encoder-Decoder, không phải SVTR CTC.".to_string())
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct CharsetMeta {
    chars: String,
    #[serde(default)]
    img_height: Option<usize>,
    #[serde(default)]
    max_width: Option<usize>,
    #[serde(default)]
    img_width: Option<usize>,
    #[serde(default)]
    line_level: Option<bool>,
    #[serde(default)]
    domain: Option<String>,
}

pub fn normalize_language_key(_lang: &str) -> &'static str {
    "jap"
}

fn resolve_alias(model_id: &str) -> String {
    let trimmed = model_id.trim();
    let stem = Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    match stem {
        "svtr2_ja_vn" => "svtrv2_ja_vn".to_string(),
        "stvr2_ja_vn_finetuned" | "svtr2_ja_vn_finetuned" => "svtrv2_ja_vn_finetuned".to_string(),
        "svtr2_hybrid" | "svtr_hybrid" => "svtrv2_hybrid".to_string(),
        other => other.to_string(),
    }
}

fn find_manga_ocr_files(dir: &Path) -> Option<(PathBuf, PathBuf, PathBuf, Option<PathBuf>)> {
    let enc = ["encoder_model_quantized.onnx", "encoder_model.onnx"]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file())?;
    let dec = ["decoder_model_quantized.onnx", "decoder_model.onnx"]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file())?;
    let vocab = dir.join("vocab.txt");
    if !vocab.is_file() {
        return None;
    }
    let cfg = dir.join("config.json");
    Some((enc, dec, vocab, if cfg.is_file() { Some(cfg) } else { None }))
}

fn find_charset_json(dir: &Path, stem: &str) -> Option<PathBuf> {
    let mut candidates = vec![
        dir.join(format!("{stem}.json")),
        dir.join(format!("charset_{stem}.json")),
    ];
    if let Some((_, suffix)) = stem.rsplit_once('_') {
        candidates.push(dir.join(format!("charset_{suffix}.json")));
    }
    candidates.push(dir.join("charset_ja.json"));
    candidates.push(dir.join("charset_jap.json"));
    candidates.push(dir.join("charset.json"));
    candidates.into_iter().find(|p| p.is_file())
}

pub struct ModelManager {
    models_dir: PathBuf,
    cache: Mutex<HashMap<String, Arc<Mutex<Recognizer>>>>,
}

impl ModelManager {
    pub fn new(models_dir: &Path) -> Self {
        Self {
            models_dir: models_dir.to_path_buf(),
            cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn list_jap_models(&self) -> Vec<ModelInfoDto> {
        let jap_dir = self.models_dir.join("jap");
        let Ok(read_dir) = std::fs::read_dir(&jap_dir) else {
            return Vec::new();
        };
        let mut names: Vec<String> = read_dir
            .filter_map(Result::ok)
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();

        let default_id = "svtrv2_ja_htr";
        let mut entries: Vec<ModelInfoDto> = Vec::new();

        for name in names {
            let path = jap_dir.join(&name);
            if path.is_dir() {
                if let Some((enc, dec, _, _)) = find_manga_ocr_files(&path) {
                    let bytes = std::fs::metadata(&enc).map(|m| m.len()).unwrap_or(0)
                        + std::fs::metadata(&dec).map(|m| m.len()).unwrap_or(0);
                    let size_mb = ((bytes as f64 / 1_048_576.0) * 10.0).round() / 10.0;
                    entries.push(ModelInfoDto {
                        id: name.clone(),
                        name: "MANGA-OCR ONNX (224x224 · 2D)".to_string(),
                        arch: "manga_ocr_onnx".to_string(),
                        lang_key: "jap".to_string(),
                        onnx_file: name.clone(),
                        charset_file: format!("{name}/vocab.txt"),
                        img_height: 224,
                        max_width: 224,
                        line_level: true,
                        size_mb,
                        is_default: name == default_id,
                    });
                }
                continue;
            }

            if !name.to_ascii_lowercase().ends_with(".onnx") {
                continue;
            }
            let stem = Path::new(&name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&name)
                .to_string();
            let Some(charset_path) = find_charset_json(&jap_dir, &stem) else {
                continue;
            };
            let Ok(meta_str) = std::fs::read_to_string(&charset_path) else {
                continue;
            };
            let Ok(meta) = serde_json::from_str::<CharsetMeta>(&meta_str) else {
                continue;
            };

            let img_h = meta.img_height.unwrap_or(48);
            let max_w = meta.max_width.or(meta.img_width).unwrap_or(384);
            let line_level = meta.line_level.unwrap_or(true);
            let stem_low = stem.to_ascii_lowercase();
            let dom_low = meta.domain.as_deref().unwrap_or("").to_ascii_lowercase();
            let mode_tag = if line_level { "line" } else { "word" };

            let (arch, display_name) = if (stem_low.starts_with("svtr")
                && (stem_low.contains("_vn")
                    || stem_low.contains("visual_novel")
                    || stem_low.contains("game")))
                || dom_low.contains("visual_novel")
                || dom_low.contains("white_on_black")
            {
                let dname = if stem_low.contains("finetuned") {
                    format!("SVTRv2 VN Finetuned ({img_h}x{max_w})")
                } else {
                    format!("SVTRv2 VN ({img_h}x{max_w} · GAME, VISUAL NOVEL)")
                };
                ("svtr_vn".to_string(), dname)
            } else if stem_low.starts_with("svtr") {
                (
                    "svtr".to_string(),
                    format!("SVTR · {stem} ({img_h}x{max_w} · {mode_tag})"),
                )
            } else {
                (
                    "crnn".to_string(),
                    format!("CRNN · {stem} ({img_h}x{max_w} · {mode_tag})"),
                )
            };

            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let size_mb = ((bytes as f64 / 1_048_576.0) * 10.0).round() / 10.0;
            let charset_file = charset_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            entries.push(ModelInfoDto {
                id: stem.clone(),
                name: display_name,
                arch,
                lang_key: "jap".to_string(),
                onnx_file: name,
                charset_file,
                img_height: img_h,
                max_width: max_w,
                line_level,
                size_mb,
                is_default: stem == default_id,
            });
        }

        // Tự động đăng ký mô hình SVTRv2 Hybrid nếu có từ 2 mô hình SVTRv2 trở lên
        let svtr_members: Vec<&ModelInfoDto> = entries
            .iter()
            .filter(|e| e.arch == "svtr" || e.arch == "svtr_vn")
            .collect();
        if svtr_members.len() >= 2 {
            let total_mb = (svtr_members.iter().map(|m| m.size_mb).sum::<f64>() * 10.0).round() / 10.0;
            let count = svtr_members.len();
            entries.push(ModelInfoDto {
                id: "svtrv2_hybrid".to_string(),
                name: format!("SVTRv2 Hybrid ({count}× SVTRv2 · Max Confidence)"),
                arch: "svtr_hybrid".to_string(),
                lang_key: "jap".to_string(),
                onnx_file: "svtrv2_hybrid".to_string(),
                charset_file: format!("ensemble({count})"),
                img_height: svtr_members[0].img_height,
                max_width: svtr_members[0].max_width,
                line_level: true,
                size_mb: total_mb,
                is_default: false,
            });
        }

        entries.sort_by(|a, b| (!a.is_default).cmp(&(!b.is_default)).then_with(|| a.id.cmp(&b.id)));
        if !entries.iter().any(|e| e.is_default) {
            if let Some(first) = entries.first_mut() {
                first.is_default = true;
            }
        }
        entries
    }

    pub fn list_all_models(&self) -> HashMap<String, Vec<ModelInfoDto>> {
        let mut map = HashMap::new();
        map.insert("jap".to_string(), self.list_jap_models());
        map
    }

    pub fn available_models(&self) -> HashMap<String, bool> {
        let mut map = HashMap::new();
        map.insert("jap".to_string(), !self.list_jap_models().is_empty());
        map
    }

    pub fn get_default_models(&self) -> HashMap<String, Option<String>> {
        let mut map = HashMap::new();
        let def = self
            .list_jap_models()
            .into_iter()
            .find(|m| m.is_default)
            .map(|m| m.id);
        map.insert("jap".to_string(), def);
        map
    }

    pub fn get_recognizer(
        &self,
        _language: &str,
        model_id: Option<&str>,
    ) -> Result<(Arc<Mutex<Recognizer>>, String), String> {
        let models = self.list_jap_models();
        if models.is_empty() {
            return Err(format!(
                "Không tìm thấy model OCR ONNX nào trong {}",
                self.models_dir.join("jap").display()
            ));
        }

        let target = if let Some(req_id) = model_id.filter(|s| !s.trim().is_empty()) {
            let resolved = resolve_alias(req_id);
            models
                .iter()
                .find(|m| m.id == resolved)
                .or_else(|| models.iter().find(|m| m.is_default))
                .unwrap_or(&models[0])
        } else {
            models
                .iter()
                .find(|m| m.is_default)
                .unwrap_or(&models[0])
        };

        let engine_name = format!("{}_onnx", target.id);
        {
            let guard = self.cache.lock().map_err(|e| e.to_string())?;
            if let Some(existing) = guard.get(&target.id) {
                return Ok((Arc::clone(existing), engine_name));
            }
        }

        let jap_dir = self.models_dir.join("jap");
        let rec = if target.arch == "svtr_hybrid" {
            let member_ids: Vec<String> = models
                .iter()
                .filter(|m| m.arch == "svtr" || m.arch == "svtr_vn")
                .map(|m| m.id.clone())
                .collect();
            if member_ids.is_empty() {
                return Err("Không tìm thấy mô hình SVTRv2 thành phần cho SVTRv2 Hybrid.".to_string());
            }
            let mut members = Vec::with_capacity(member_ids.len());
            for mid in member_ids {
                let (member_arc, _) = self.get_recognizer(_language, Some(&mid))?;
                members.push((mid, member_arc));
            }
            Recognizer::SvtrHybrid(SvtrHybridRecognizer::new(members))
        } else if target.arch == "manga_ocr_onnx" {
            let dir = jap_dir.join(&target.onnx_file);
            let (enc, dec, vocab, cfg) = find_manga_ocr_files(&dir)
                .ok_or_else(|| format!("Thiếu tệp MangaOCR ONNX trong {}", dir.display()))?;
            Recognizer::MangaOcr(MangaOcrRecognizer::load(&enc, &dec, &vocab, cfg.as_deref())?)
        } else {
            let onnx_path = jap_dir.join(&target.onnx_file);
            let charset_path = jap_dir.join(&target.charset_file);
            let meta_str = std::fs::read_to_string(&charset_path)
                .map_err(|e| format!("Không đọc được charset ({}): {e}", charset_path.display()))?;
            let meta: CharsetMeta = serde_json::from_str(&meta_str)
                .map_err(|e| format!("JSON charset không hợp lệ: {e}"))?;
            let chars: Vec<char> = meta.chars.chars().collect();

            match target.arch.as_str() {
                "svtr_vn" => Recognizer::Svtr(SvtrRecognizer::load(
                    &onnx_path,
                    chars,
                    target.img_height,
                    target.max_width,
                    SvtrVariant::SvtrVn,
                )?),
                "svtr" => Recognizer::Svtr(SvtrRecognizer::load(
                    &onnx_path,
                    chars,
                    target.img_height,
                    target.max_width,
                    SvtrVariant::Svtr,
                )?),
                _ => Recognizer::Svtr(SvtrRecognizer::load(
                    &onnx_path,
                    chars,
                    target.img_height,
                    target.max_width,
                    SvtrVariant::Crnn,
                )?),
            }
        };

        let arc = Arc::new(Mutex::new(rec));
        {
            let mut guard = self.cache.lock().map_err(|e| e.to_string())?;
            guard.insert(target.id.clone(), Arc::clone(&arc));
        }
        Ok((arc, engine_name))
    }
}
