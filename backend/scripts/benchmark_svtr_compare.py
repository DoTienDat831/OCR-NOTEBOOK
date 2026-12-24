#!/usr/bin/env python3
"""
So sánh định lượng giữa SVTRv2 gốc (svtrv2_ja_vn.onnx) và SVTRv2 Finetuned
(svtrv2_ja_vn_finetuned.onnx) trên các shard CHƯA TỪNG SỬ DỤNG của tập dữ liệu
Hugging Face `nagohachi/japanese-str-dataset-v1`.

Cài thư viện cần thiết:
    pip install onnxruntime pillow numpy huggingface_hub tqdm
    # (Hoặc onnxruntime-gpu nếu chạy trên GPU NVIDIA)

Ví dụ chạy trên Windows (từ thư mục OCR Notebook):
    python backend/scripts/benchmark_svtr_compare.py --max-samples 5000 --start-shard 180 --num-shards 5

Ví dụ chạy trên Google Colab (GPU):
    python benchmark_svtr_compare.py --provider cuda --max-samples 10000 --start-shard 180 --num-shards 10
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import tarfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageFile, ImageFilter
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

DIGIT_RE = re.compile(r"[0-9０-９]")
PUNCT_RE = re.compile(r"[/.,。、・%¥￥「」『』()（）:：\-ー―]")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ==================== METRICS (LEVENSHTEIN / CER / NED) ====================

def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def normalize_label(text: str, use_nfkc: bool = True) -> str:
    if use_nfkc:
        text = unicodedata.normalize("NFKC", text)
    return text.strip()


# ==================== SVTR ONNX RUNNER (KHỚP svtr.rs) ====================

def border_median_gray(gray_arr: np.ndarray) -> float:
    h, w = gray_arr.shape
    if h == 0 or w == 0:
        return 255.0
    if h <= 2 or w <= 2:
        return float(np.median(gray_arr))
    border = np.concatenate([
        gray_arr[0, :],
        gray_arr[-1, :],
        gray_arr[1:-1, 0],
        gray_arr[1:-1, -1],
    ])
    return float(np.median(border))


class SvtrOnnxModel:
    """Wrapper ONNX khớp chính xác tiền xử lý SvtrVariant::SvtrVn trong backend Rust."""

    def __init__(self, onnx_path: Path, json_path: Path, provider: str = "cpu"):
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.name = onnx_path.stem
        self.chars: List[str] = list(meta["chars"])
        self.img_height: int = int(meta.get("img_height", 48))
        self.max_width: int = int(meta.get("max_width", 384))
        self.normalize_nfkc: bool = bool(meta.get("normalize_nfkc", True))

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if provider == "cuda"
            else ["CPUExecutionProvider"]
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.expect_rgb = len(shape) >= 2 and shape[1] == 3

    def _preprocess_gray(self, rgb_img: Image.Image, invert: bool) -> np.ndarray:
        gray_img = rgb_img.convert("L")
        arr = np.asarray(gray_img, dtype=np.uint8).copy()
        h, w = arr.shape
        if w == 0 or h == 0:
            return np.zeros((1, 1, self.img_height, 32), dtype=np.float32)

        if invert:
            arr = 255 - arr

        # Contrast stretch p1..p99
        p1 = float(np.percentile(arr, 1.0))
        p99 = float(np.percentile(arr, 99.0))
        if (p99 - p1) > 18.0:
            arr = np.clip((arr.astype(np.float32) - p1) * (255.0 / (p99 - p1)), 0, 255).astype(np.uint8)

        # Border pad (10% Y, 12% X cho SvtrVn)
        bg_pad = int(round(border_median_gray(arr)))
        pad_y = max(3, int(round(h * 0.10)))
        pad_x = max(4, int(round(w * 0.12)))
        padded = np.full((h + 2 * pad_y, w + 2 * pad_x), bg_pad, dtype=np.uint8)
        padded[pad_y : pad_y + h, pad_x : pad_x + w] = arr

        ph, pw = padded.shape
        new_w = max(8, min(self.max_width, int(round(pw * self.img_height / max(1, ph)))))
        resample = Image.Resampling.BILINEAR if self.img_height < ph or new_w < pw else Image.Resampling.BICUBIC
        resized_img = Image.fromarray(padded, mode="L").resize((new_w, self.img_height), resample=resample)

        # Mild unsharp cho ảnh nhỏ (h < 28)
        if h < 28:
            s = min(0.18, max(0.0, 0.18 * (28 - h) / 14.0))
            if s > 0.02:
                blur_img = resized_img.filter(ImageFilter.GaussianBlur(radius=0.85))
                r_arr = np.asarray(resized_img, dtype=np.float32)
                b_arr = np.asarray(blur_img, dtype=np.float32)
                resized_arr = np.clip((1.0 + s) * r_arr - s * b_arr, 0, 255)
            else:
                resized_arr = np.asarray(resized_img, dtype=np.float32)
        else:
            resized_arr = np.asarray(resized_img, dtype=np.float32)

        target_w = max(min(128, self.max_width), min(self.max_width, ((new_w + 15) // 4) * 4))
        bg_norm = ((bg_pad / 255.0) - 0.5) / 0.5
        tensor = np.full((1, 1, self.img_height, target_w), bg_norm, dtype=np.float32)
        w_copy = min(new_w, target_w)
        tensor[0, 0, :, :w_copy] = ((resized_arr[:, :w_copy] / 255.0) - 0.5) / 0.5
        return tensor

    def _preprocess_rgb(self, rgb_img: Image.Image, invert: bool) -> np.ndarray:
        w, h = rgb_img.size
        new_w = max(8, min(self.max_width, int(round(w * self.img_height / max(1, h)))))
        resized = rgb_img.resize((new_w, self.img_height), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.uint8).copy()
        if invert:
            arr = 255 - arr
        target_w = max(32, min(self.max_width, ((new_w + 15) // 4) * 4))
        med = np.median(arr.reshape(-1, 3), axis=0)
        med_norm = ((med / 255.0) - 0.5) / 0.5
        tensor = np.zeros((1, 3, self.img_height, target_w), dtype=np.float32)
        for c in range(3):
            tensor[0, c, :, :] = med_norm[c]
            tensor[0, c, :, : min(new_w, target_w)] = ((arr[:, : min(new_w, target_w), c] / 255.0) - 0.5) / 0.5
        return tensor

    def _ctc_greedy_decode(self, logits: np.ndarray) -> Tuple[str, float]:
        # Hỗ trợ cả (1, T, C) và (T, 1, C)
        if logits.ndim != 3:
            return "", 0.0
        if logits.shape[0] == 1 and logits.shape[1] != 1:
            mat = logits[0]  # (T, C)
        else:
            mat = logits[:, 0, :]  # (T, C)

        argmax = np.argmax(mat, axis=1)
        max_v = np.max(mat, axis=1, keepdims=True)
        exp_v = np.exp(mat - max_v)
        probs = 1.0 / np.maximum(np.sum(exp_v, axis=1), 1e-12)

        chars_out: List[str] = []
        confs: List[float] = []
        prev = 0
        for idx, prob in zip(argmax.tolist(), probs.tolist()):
            if idx != 0 and idx != prev:
                if 0 <= idx - 1 < len(self.chars):
                    chars_out.append(self.chars[idx - 1])
                    confs.append(prob)
            prev = idx
        if not confs:
            return "", 0.0
        return "".join(chars_out), float(sum(confs) / len(confs))

    def _run_pass(self, rgb_img: Image.Image, invert: bool) -> Tuple[str, float]:
        tensor = self._preprocess_rgb(rgb_img, invert) if self.expect_rgb else self._preprocess_gray(rgb_img, invert)
        out = self.session.run(None, {self.input_name: tensor})[0]
        return self._ctc_greedy_decode(out)

    def predict(self, rgb_img: Image.Image) -> Tuple[str, float]:
        gray_arr = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
        bg_med = border_median_gray(gray_arr)
        is_dark_bg = bg_med < 145.0
        primary_invert = not is_dark_bg

        text, conf = self._run_pass(rgb_img, primary_invert)
        alt_thresh = 0.72 if is_dark_bg else 0.85
        if not text or conf < alt_thresh:
            text_alt, conf_alt = self._run_pass(rgb_img, not primary_invert)
            if text_alt and (conf_alt > conf or not text):
                text, conf = text_alt, conf_alt
        return normalize_label(text, self.normalize_nfkc), conf


# ==================== TẢI & ĐỌC SHARDS CHƯA SỬ DỤNG ====================

def download_unused_shards(
    repo_id: str,
    cache_dir: Path,
    start_shard: int,
    num_shards: int,
    prefer_test: bool,
    hf_token: Optional[str],
) -> List[Path]:
    api = HfApi(token=hf_token)
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    test_tars = sorted(f for f in repo_files if re.match(r"^(test|val|validation)/.*\.tar$", f))
    train_tars = sorted(f for f in repo_files if re.match(r"^train/train-\d+\.tar$", f))

    if prefer_test and test_tars:
        selected = test_tars[:num_shards]
        print(f"[Dataset] Phát hiện split test/val riêng ({len(test_tars)} shards). Chọn {len(selected)} shards.")
    else:
        if not train_tars:
            raise RuntimeError(f"Không tìm thấy file .tar nào trong {repo_id}.")
        if start_shard >= len(train_tars):
            fallback_start = max(0, len(train_tars) - num_shards)
            print(
                f"[Cảnh báo] start_shard={start_shard} >= tổng số shards ({len(train_tars)}). "
                f"Tự động lấy {num_shards} shards cuối từ vị trí {fallback_start}."
            )
            start_shard = fallback_start
        selected = train_tars[start_shard : start_shard + num_shards]
        print(
            f"[Dataset] Tổng {len(train_tars)} train shards trên HF. "
            f"Bỏ qua shards 0..{start_shard - 1}, chọn {len(selected)} shards CHƯA SỬ DỤNG: "
            f"{selected[0]} -> {selected[-1]}"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_paths: List[Path] = []
    for rel_path in selected:
        p = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=rel_path,
            local_dir=str(cache_dir),
            token=hf_token,
        )
        local_paths.append(Path(p))
    return local_paths


def iter_samples_from_tars(tar_paths: List[Path], max_samples: int):
    """Đọc tuần tự cặp (PIL.Image RGB, label str) từ các WebDataset .tar shard."""
    yielded = 0
    for tar_path in tar_paths:
        if yielded >= max_samples:
            break
        pending_imgs: Dict[str, bytes] = {}
        pending_txts: Dict[str, str] = {}

        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                stem, ext = os.path.splitext(name)
                ext = ext.lower()

                f_obj = tf.extractfile(member)
                if f_obj is None:
                    continue
                raw = f_obj.read()

                if ext in IMG_EXTS:
                    pending_imgs[stem] = raw
                elif ext == ".txt":
                    pending_txts[stem] = raw.decode("utf-8", errors="ignore").strip()
                elif ext == ".json":
                    try:
                        meta = json.loads(raw.decode("utf-8", errors="ignore"))
                        for key in ("text", "label", "transcription", "gt"):
                            if isinstance(meta.get(key), str):
                                pending_txts[stem] = meta[key].strip()
                                break
                    except Exception:
                        pass

                if stem in pending_imgs and stem in pending_txts:
                    img_bytes = pending_imgs.pop(stem)
                    gt_text = pending_txts.pop(stem)
                    if not gt_text:
                        continue
                    try:
                        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    except Exception:
                        continue
                    yield f"{tar_path.name}:{stem}", img, gt_text
                    yielded += 1
                    if yielded >= max_samples:
                        return


# ==================== THỐNG KÊ & BÁO CÁO SO SÁNH ====================

@dataclass
class MetricBucket:
    samples: int = 0
    exact_matches: int = 0
    total_edit: int = 0
    total_ref_chars: int = 0
    sum_one_minus_ned: float = 0.0
    sum_conf: float = 0.0
    total_time_sec: float = 0.0

    def add(self, gt: str, pred: str, conf: float, dt: float):
        self.samples += 1
        dist = levenshtein_distance(gt, pred)
        if pred == gt:
            self.exact_matches += 1
        self.total_edit += dist
        self.total_ref_chars += max(1, len(gt))
        denom = max(1, len(gt), len(pred))
        self.sum_one_minus_ned += max(0.0, 1.0 - dist / denom)
        self.sum_conf += conf
        self.total_time_sec += dt

    def summary(self) -> Dict[str, float]:
        if self.samples == 0:
            return {
                "samples": 0,
                "cer_pct": 0.0,
                "acc_pct": 0.0,
                "ned_pct": 0.0,
                "mean_conf_pct": 0.0,
                "avg_ms": 0.0,
                "imgs_per_sec": 0.0,
            }
        return {
            "samples": self.samples,
            "cer_pct": round(100.0 * self.total_edit / max(1, self.total_ref_chars), 4),
            "acc_pct": round(100.0 * self.exact_matches / self.samples, 3),
            "ned_pct": round(100.0 * self.sum_one_minus_ned / self.samples, 4),
            "mean_conf_pct": round(100.0 * self.sum_conf / self.samples, 2),
            "avg_ms": round(1000.0 * self.total_time_sec / self.samples, 2),
            "imgs_per_sec": round(self.samples / max(1e-6, self.total_time_sec), 1),
        }


def main():
    script_dir = Path(__file__).resolve().parent
    default_models_dir = script_dir.parent / "models" / "jap"

    parser = argparse.ArgumentParser(
        description="So sánh SVTRv2 gốc và SVTRv2 Finetuned trên các shard chưa sử dụng của japanese-str-dataset-v1."
    )
    parser.add_argument(
        "--base-onnx",
        type=Path,
        default=default_models_dir / "svtrv2_ja_vn.onnx",
        help="Đường dẫn ONNX của SVTR gốc",
    )
    parser.add_argument(
        "--base-json",
        type=Path,
        default=default_models_dir / "svtrv2_ja_vn.json",
        help="Đường dẫn JSON charset của SVTR gốc",
    )
    parser.add_argument(
        "--ft-onnx",
        type=Path,
        default=default_models_dir / "svtrv2_ja_vn_finetuned.onnx",
        help="Đường dẫn ONNX của SVTR Finetuned",
    )
    parser.add_argument(
        "--ft-json",
        type=Path,
        default=default_models_dir / "svtrv2_ja_vn_finetuned.json",
        help="Đường dẫn JSON charset của SVTR Finetuned",
    )
    parser.add_argument("--repo-id", type=str, default="nagohachi/japanese-str-dataset-v1")
    parser.add_argument(
        "--start-shard",
        type=int,
        default=180,
        help="Chỉ số shard bắt đầu (mặc định 180 để bỏ qua toàn bộ shards 0..179 đã dùng train/finetune)",
    )
    parser.add_argument("--num-shards", type=int, default=5, help="Số shards tải về để test")
    parser.add_argument("--max-samples", type=int, default=3000, help="Số mẫu tối đa dùng để đánh giá")
    parser.add_argument("--prefer-test", action="store_true", help="Ưu tiên split test/val nếu repo có sẵn")
    parser.add_argument("--cache-dir", type=Path, default=Path("data_cache/japanese_str_unused_test"))
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out-json", type=Path, default=Path("svtr_compare_report.json"))
    args = parser.parse_args()

    for p in (args.base_onnx, args.base_json, args.ft_onnx, args.ft_json):
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {p}")

    print(f"[1/3] Đang nạp 2 mô hình ONNX (provider={args.provider})...")
    base_model = SvtrOnnxModel(args.base_onnx, args.base_json, provider=args.provider)
    ft_model = SvtrOnnxModel(args.ft_onnx, args.ft_json, provider=args.provider)
    print(f"  - Base     : {args.base_onnx.name} (vocab={len(base_model.chars)+1}, H={base_model.img_height})")
    print(f"  - Finetuned: {args.ft_onnx.name} (vocab={len(ft_model.chars)+1}, H={ft_model.img_height})")

    print(f"[2/3] Đang tải shards CHƯA SỬ DỤNG từ Hugging Face ({args.repo_id})...")
    hf_token = os.environ.get("HF_TOKEN")
    tar_paths = download_unused_shards(
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        start_shard=args.start_shard,
        num_shards=args.num_shards,
        prefer_test=args.prefer_test,
        hf_token=hf_token,
    )

    print(f"[3/3] Bắt đầu đánh giá tối đa {args.max_samples} mẫu...")
    base_all, base_digits, base_punct = MetricBucket(), MetricBucket(), MetricBucket()
    ft_all, ft_digits, ft_punct = MetricBucket(), MetricBucket(), MetricBucket()

    ft_wins: List[Dict[str, object]] = []
    base_wins: List[Dict[str, object]] = []
    both_correct = 0
    both_wrong = 0

    sample_iter = iter_samples_from_tars(tar_paths, args.max_samples)
    for sample_id, img, raw_gt in tqdm(sample_iter, total=args.max_samples, unit="img"):
        gt = normalize_label(raw_gt, base_model.normalize_nfkc)
        if not gt:
            continue

        t0 = time.perf_counter()
        pred_base, conf_base = base_model.predict(img)
        dt_base = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred_ft, conf_ft = ft_model.predict(img)
        dt_ft = time.perf_counter() - t1

        has_digit = bool(DIGIT_RE.search(gt))
        has_punct = bool(PUNCT_RE.search(gt))

        base_all.add(gt, pred_base, conf_base, dt_base)
        ft_all.add(gt, pred_ft, conf_ft, dt_ft)

        if has_digit:
            base_digits.add(gt, pred_base, conf_base, dt_base)
            ft_digits.add(gt, pred_ft, conf_ft, dt_ft)
        if has_punct:
            base_punct.add(gt, pred_base, conf_base, dt_base)
            ft_punct.add(gt, pred_ft, conf_ft, dt_ft)

        ok_base = pred_base == gt
        ok_ft = pred_ft == gt
        if ok_base and ok_ft:
            both_correct += 1
        elif ok_ft and not ok_base:
            ft_wins.append({
                "id": sample_id,
                "gt": gt,
                "base_pred": pred_base,
                "ft_pred": pred_ft,
                "base_conf": round(conf_base, 4),
                "ft_conf": round(conf_ft, 4),
            })
        elif ok_base and not ok_ft:
            base_wins.append({
                "id": sample_id,
                "gt": gt,
                "base_pred": pred_base,
                "ft_pred": pred_ft,
                "base_conf": round(conf_base, 4),
                "ft_conf": round(conf_ft, 4),
            })
        else:
            both_wrong += 1

    # ==================== IN BẢNG SO SÁNH ====================
    b_all, f_all = base_all.summary(), ft_all.summary()
    b_dig, f_dig = base_digits.summary(), ft_digits.summary()
    b_pun, f_pun = base_punct.summary(), ft_punct.summary()

    print("\n" + "=" * 78)
    print(f"KẾT QUẢ SO SÁNH SVTRv2 GỐC vs SVTRv2 FINETUNED (N = {b_all['samples']} mẫu chưa dùng)")
    print("=" * 78)
    print(f"| {'Nhóm kiểm thử':<22} | {'Model':<11} | {'CER (%) ↓':>10} | {'Acc (%) ↑':>10} | {'NED (%) ↑':>10} | {'ms/ảnh':>8} |")
    print(f"|{'-'*24}|{'-'*13}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*10}|")
    for title, bs, fs in [
        (f"Tổng thể ({b_all['samples']})", b_all, f_all),
        (f"Có chữ số ({b_dig['samples']})", b_dig, f_dig),
        (f"Có dấu câu ({b_pun['samples']})", b_pun, f_pun),
    ]:
        print(f"| {title:<22} | {'SVTR gốc':<11} | {bs['cer_pct']:>10.4f} | {bs['acc_pct']:>10.3f} | {bs['ned_pct']:>10.4f} | {bs['avg_ms']:>8.2f} |")
        print(f"| {'':<22} | {'Finetuned':<11} | {fs['cer_pct']:>10.4f} | {fs['acc_pct']:>10.3f} | {fs['ned_pct']:>10.4f} | {fs['avg_ms']:>8.2f} |")

    print("\n--- Đối đầu trực tiếp (Head-to-Head) ---")
    print(f"  • Cả 2 cùng đúng             : {both_correct}")
    print(f"  • Finetuned thắng (sửa đúng) : {len(ft_wins)}")
    print(f"  • SVTR gốc thắng (hồi quy)   : {len(base_wins)}")
    print(f"  • Cả 2 cùng sai              : {both_wrong}")

    if ft_wins:
        print("\n--- Ví dụ Finetuned sửa đúng (tối đa 10 mẫu) ---")
        for ex in ft_wins[:10]:
            print(f"  GT: {ex['gt']} | Gốc: {ex['base_pred']} | FT: {ex['ft_pred']}")

    if base_wins:
        print("\n--- Ví dụ hồi quy - SVTR gốc đúng, FT sai (tối đa 5 mẫu) ---")
        for ex in base_wins[:5]:
            print(f"  GT: {ex['gt']} | Gốc: {ex['base_pred']} | FT: {ex['ft_pred']}")

    report = {
        "repo_id": args.repo_id,
        "shards_used": [p.name for p in tar_paths],
        "base_model": str(args.base_onnx.name),
        "finetuned_model": str(args.ft_onnx.name),
        "metrics": {
            "all": {"base": b_all, "finetuned": f_all},
            "digits": {"base": b_dig, "finetuned": f_dig},
            "punctuation": {"base": b_pun, "finetuned": f_pun},
        },
        "head_to_head": {
            "both_correct": both_correct,
            "ft_wins": len(ft_wins),
            "base_wins": len(base_wins),
            "both_wrong": both_wrong,
        },
        "ft_win_examples": ft_wins[:30],
        "base_win_examples": base_wins[:30],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu báo cáo chi tiết tại: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()
