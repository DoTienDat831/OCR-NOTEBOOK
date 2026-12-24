pub mod craft;
pub mod dbnet;
pub mod yolo;

use image::{imageops, RgbImage};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::models_dto::StageImageDto;
use craft::CraftDetector;
use dbnet::DbnetNovelDetector;
use yolo::YoloMangaDetector;

pub type Box4 = [i32; 4];

pub fn crop_text_regions(img: &RgbImage, boxes: &[Box4], pad: i32) -> Vec<RgbImage> {
    let (w, h) = img.dimensions();
    let wi = w as i32;
    let hi = h as i32;
    boxes
        .iter()
        .map(|&[x1, y1, x2, y2]| {
            let cx1 = (x1 - pad).clamp(0, (wi - 1).max(0)) as u32;
            let cy1 = (y1 - pad).clamp(0, (hi - 1).max(0)) as u32;
            let cx2 = (x2 + pad).clamp(cx1 as i32 + 1, wi.max(1)) as u32;
            let cy2 = (y2 + pad).clamp(cy1 as i32 + 1, hi.max(1)) as u32;
            let cw = (cx2 - cx1).max(1);
            let ch = (cy2 - cy1).max(1);
            imageops::crop_imm(img, cx1, cy1, cw, ch).to_image()
        })
        .collect()
}

pub struct DetectorManager {
    craft_path: PathBuf,
    dbnet_path: PathBuf,
    yolo_path: PathBuf,
    yolo_cfg_path: PathBuf,
    craft: Mutex<Option<CraftDetector>>,
    dbnet: Mutex<Option<DbnetNovelDetector>>,
    yolo: Mutex<Option<YoloMangaDetector>>,
}

impl DetectorManager {
    pub fn new(models_dir: &Path) -> Self {
        Self {
            craft_path: models_dir.join("craft").join("craft_jap.onnx"),
            dbnet_path: models_dir.join("dbnet").join("dbnet_jap_vertical_novel.onnx"),
            yolo_path: models_dir.join("yolo").join("yolo_manga_det.onnx"),
            yolo_cfg_path: models_dir.join("yolo").join("yolo_manga_det.json"),
            craft: Mutex::new(None),
            dbnet: Mutex::new(None),
            yolo: Mutex::new(None),
        }
    }

    pub fn is_craft_available(&self) -> bool {
        self.craft_path.is_file()
    }

    pub fn is_dbnet_available(&self) -> bool {
        self.dbnet_path.is_file()
    }

    pub fn is_yolo_available(&self) -> bool {
        self.yolo_path.is_file()
    }

    pub fn modes(&self) -> Vec<String> {
        vec![
            "craft_jap".to_string(),
            "dbnet_novel".to_string(),
            "yolo_manga".to_string(),
        ]
    }

    pub fn detect_by_mode(
        &self,
        img: &RgbImage,
        mode: &str,
        include_stages: bool,
    ) -> Result<(Vec<Box4>, Vec<StageImageDto>, String), String> {
        let resolved = match mode {
            "dbnet_novel" if self.is_dbnet_available() => "dbnet_novel",
            "yolo_manga" if self.is_yolo_available() => "yolo_manga",
            _ if self.is_craft_available() => "craft_jap",
            _ if self.is_dbnet_available() => "dbnet_novel",
            _ if self.is_yolo_available() => "yolo_manga",
            _ => {
                return Err(format!(
                    "Không tìm thấy model Text Detection ONNX nào trong thư mục models (craft/dbnet/yolo)."
                ));
            }
        };

        match resolved {
            "dbnet_novel" => {
                let mut guard = self.dbnet.lock().map_err(|e| e.to_string())?;
                if guard.is_none() {
                    *guard = Some(DbnetNovelDetector::load(&self.dbnet_path)?);
                }
                let (boxes, stages) = guard.as_mut().unwrap().detect(img, include_stages)?;
                Ok((boxes, stages, resolved.to_string()))
            }
            "yolo_manga" => {
                let mut guard = self.yolo.lock().map_err(|e| e.to_string())?;
                if guard.is_none() {
                    *guard = Some(YoloMangaDetector::load(&self.yolo_path, &self.yolo_cfg_path)?);
                }
                let (boxes, stages) = guard.as_mut().unwrap().detect(img, include_stages)?;
                Ok((boxes, stages, resolved.to_string()))
            }
            _ => {
                let mut guard = self.craft.lock().map_err(|e| e.to_string())?;
                if guard.is_none() {
                    *guard = Some(CraftDetector::load(&self.craft_path)?);
                }
                let (boxes, stages) = guard.as_mut().unwrap().detect(img, include_stages)?;
                Ok((boxes, stages, resolved.to_string()))
            }
        }
    }
}
