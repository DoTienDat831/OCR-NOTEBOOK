"""
Export & INT8-quantize `ku-nlp/deberta-v2-tiny-japanese-char-wwm` to ONNX
for pure-Rust inference via `ort` in OCR Notebook.

Output directory:
    backend/models/nlp/deberta_ja_char_wwm/
      ├── model_int8.onnx
      ├── vocab.json
      └── config.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL_ID = "ku-nlp/deberta-v2-tiny-japanese-char-wwm"
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent / "models" / "nlp" / "deberta_ja_char_wwm"


class MlmWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"

    print(f"[1/5] Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_ID)
    model.eval()

    # Inspect how the tokenizer handles raw Japanese text
    sample = "毎朝パンをたべまち。"
    sample_enc = tokenizer(sample, return_tensors="pt")
    sample_tokens = tokenizer.convert_ids_to_tokens(sample_enc["input_ids"][0].tolist())
    print(f"Sample '{sample}' -> tokens: {sample_tokens}")
    print(f"Sample IDs: {sample_enc['input_ids'][0].tolist()}")
    print(
        f"Special IDs: cls={tokenizer.cls_token_id}, sep={tokenizer.sep_token_id}, "
        f"mask={tokenizer.mask_token_id}, unk={tokenizer.unk_token_id}, pad={tokenizer.pad_token_id}"
    )

    # Save vocab.json (id -> token list + token -> id map) and config.json
    vocab = tokenizer.get_vocab()
    id_to_token = [""] * len(vocab)
    for tok, idx in vocab.items():
        if 0 <= idx < len(id_to_token):
            id_to_token[idx] = tok

    config_data = {
        "model_id": MODEL_ID,
        "vocab_size": len(id_to_token),
        "cls_token_id": int(tokenizer.cls_token_id),
        "sep_token_id": int(tokenizer.sep_token_id),
        "mask_token_id": int(tokenizer.mask_token_id),
        "unk_token_id": int(tokenizer.unk_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "max_position_embeddings": int(getattr(model.config, "max_position_embeddings", 512)),
        "uses_sp_space_prefix": any(t.startswith("\u2581") for t in id_to_token[:500]),
    }
    (OUT_DIR / "config.json").write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "vocab.json").write_text(
        json.dumps(id_to_token, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[2/5] Saved config.json and vocab.json ({len(id_to_token)} tokens).")

    # Export ONNX (dynamic batch & sequence length)
    print(f"[3/5] Exporting FP32 ONNX to {fp32_path} ...")
    wrapper = MlmWrapper(model)
    wrapper.eval()
    dummy_ids = sample_enc["input_ids"].to(torch.int64)
    dummy_mask = sample_enc["attention_mask"].to(torch.int64)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 ONNX: {fp32_mb:.1f} MB")

    # Dynamic INT8 quantization
    print(f"[4/5] Quantizing to INT8 -> {int8_path} ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 ONNX: {int8_mb:.1f} MB")

    # Remove FP32 intermediate file (and any external data file if created)
    fp32_path.unlink(missing_ok=True)
    for extra in OUT_DIR.glob("model_fp32.onnx*"):
        extra.unlink(missing_ok=True)

    # Verify with ONNX Runtime
    print("[5/5] Verifying INT8 ONNX inference ...")
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    test_sentence = "毎朝パンをたべま[MASK]。"
    enc = tokenizer(test_sentence, return_tensors="np")
    ids_np = enc["input_ids"].astype(np.int64)
    mask_np = enc["attention_mask"].astype(np.int64)
    mask_pos = int(np.where(ids_np[0] == tokenizer.mask_token_id)[0][0])

    t0 = time.perf_counter()
    logits = sess.run(["logits"], {"input_ids": ids_np, "attention_mask": mask_np})[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    pos_logits = logits[0, mask_pos]
    shifted = pos_logits - np.max(pos_logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    top5 = np.argsort(probs)[::-1][:5]
    print(f"Inference time: {dt_ms:.1f} ms | Top-5 for '{test_sentence}':")
    for idx in top5:
        print(f"  {id_to_token[int(idx)]!r} (id={int(idx)}): {probs[int(idx)]:.4f}")


if __name__ == "__main__":
    main()
