"""15-second probe: 2-stage Hybrid Scene OCR (EasyOCR CRAFT bbox crops @ full res -> PaddleOCR-VL-1.6-Bangla OCR:)."""

import json
import os
import re
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import easyocr
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
EASY_DIR = Path(r"d:\Ruet\local_lab\models\easyocr_models")
PADDLE_DIR = Path(r"d:\Ruet\local_lab\models\PaddleOCR-VL-1.6-Bangla")
VAL_PATH = Path(r"d:\Ruet\local_lab\splits\split_30pct_val.jsonl")

SPECIAL_RE = re.compile(r"<\|[^|]+\|>")
WS_RE = re.compile(r"\s+")


def load_rgb(path: Path, max_side: int = 2048) -> Image.Image:
    with Image.open(path) as f:
        img = ImageOps.exif_transpose(f)
        if img.mode in ("P", "PA", "LA", "RGBA"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")
        else:
            img = img.copy()
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def main() -> None:
    va = {r["id"]: r for r in [json.loads(l) for l in VAL_PATH.open(encoding="utf-8")]}
    probes = ["train_00735", "train_00665", "train_00501", "train_01728", "train_01045", "train_00303"]

    # Stage 1: EasyOCR CRAFT detector @ 2048px (returns ALL candidate horizontal text boxes!)
    reader = easyocr.Reader(
        ["bn", "en"], gpu=True,
        model_storage_directory=str(EASY_DIR),
        user_network_directory=str(EASY_DIR / "user_network"),
        download_enabled=False, verbose=False,
    )
    crops_by_id = {}
    for rid in probes:
        img = load_rgb(DATA_DIR / va[rid]["image"], max_side=2048)
        arr = np.array(img)
        h_list, free_list = reader.detect(arr, text_threshold=0.55, low_text=0.32, link_threshold=0.35)
        boxes = h_list[0] if h_list else []
        W, H = img.size
        crops = []
        for x1, x2, y1, y2 in boxes:
            bw, bh = x2 - x1, y2 - y1
            if bw < 16 or bh < 10:
                continue
            pad_x = max(4, int(bw * 0.08))
            pad_y = max(4, int(bh * 0.15))
            cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
            cx2, cy2 = min(W, int(x2) + pad_x), min(H, int(y2) + pad_y)
            crops.append((cy1, cx1, img.crop((cx1, cy1, cx2, cy2))))
        crops.sort(key=lambda t: (t[0] // 28, t[1]))
        crops_by_id[rid] = [c[2] for c in crops[:12]]
        print(f"[CRAFT @ {W}x{H}] {rid}: {len(boxes)} raw boxes -> {len(crops_by_id[rid])} crops", flush=True)
    del reader
    torch.cuda.empty_cache()

    # Stage 2: PaddleOCR-VL-1.6-Bangla ("OCR:") on every CRAFT crop!
    processor = AutoProcessor.from_pretrained(str(PADDLE_DIR), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(PADDLE_DIR), local_files_only=True, dtype=torch.bfloat16, use_kernels=False
    ).to("cuda:0").eval()

    print("\n=== 2-STAGE HYBRID (CRAFT -> PaddleOCR-VL-1.6-Bangla) RESULTS ===")
    for rid in probes:
        r = va[rid]
        gold = r["options_bn"]["ABCDE".index(r["answer"])]
        t0 = time.monotonic()
        texts = []
        for crop in crops_by_id[rid]:
            # Upscale tiny crops gently so PaddleOCR-VL sees crisp glyphs
            if crop.height < 48:
                scale = 48.0 / max(1, crop.height)
                crop = crop.resize((max(16, int(crop.width * scale)), 48), Image.Resampling.BICUBIC)
            messages = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": "OCR:"}]}]
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to("cuda:0")
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True)
            txt = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
            txt = WS_RE.sub(" ", SPECIAL_RE.sub(" ", txt)).replace("</s>", "").strip()
            if len(txt) >= 2:
                texts.append(txt)
        print(f"\n[{rid}] Q: {r['question_bn']} | GOLD: {gold} ({time.monotonic()-t0:.2f}s)")
        print(f"  Hybrid OCR ({len(texts)} boxes): {' | '.join(texts)}")


if __name__ == "__main__":
    main()
