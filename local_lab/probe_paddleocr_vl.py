"""Probe hasanmdsadadul/PaddleOCR-VL-1.6-Bangla on 6 hardest Bangla OCR validation images vs EasyOCR."""

import json
import os
import re
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
MODEL_DIR = Path(r"d:\Ruet\local_lab\models\PaddleOCR-VL-1.6-Bangla")
VAL_PATH = Path(r"d:\Ruet\local_lab\splits\split_30pct_val.jsonl")
EASYOCR_PATH = Path(r"d:\Ruet\local_lab\cache\ocr_30pct.json")

LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")
SPECIAL_RE = re.compile(r"<\|[^|]+\|>")
WS_RE = re.compile(r"\s+")


def load_img(path: Path, max_side: int = 1280) -> Image.Image:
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


def clean_spotting_text(raw: str) -> str:
    # Strip location tokens & special tokens, keep readable lines joined by ' | '
    lines = []
    seen = set()
    for part in raw.splitlines():
        txt = WS_RE.sub(" ", SPECIAL_RE.sub(" ", part)).strip()
        if len(txt) >= 2 and txt.lower() not in seen:
            seen.add(txt.lower())
            lines.append(txt)
    return " | ".join(lines)


def main() -> None:
    va = {r["id"]: r for r in [json.loads(l) for l in VAL_PATH.open(encoding="utf-8")]}
    easy = json.loads(EASYOCR_PATH.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    load_kwargs = dict(
        local_files_only=True,
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    try:
        model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), **load_kwargs).to("cuda:0").eval()
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), **load_kwargs).to("cuda:0").eval()
    print(f"Loaded PaddleOCR-VL-1.6-Bangla in {time.monotonic()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB\n", flush=True)

    def ask(img: Image.Image, task: str, max_new: int = 256) -> tuple[str, float]:
        t1 = time.monotonic()
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": task}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to("cuda:0")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, use_cache=True)
        txt = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return txt, time.monotonic() - t1

    probes = ["train_00735", "train_00665", "train_00501", "train_01728", "train_01045", "train_00303"]
    for rid in probes:
        r = va[rid]
        gold_opt = r["options_bn"]["ABCDE".index(r["answer"])]
        img = load_img(DATA_DIR / r["image"], max_side=1280)
        spot_raw, ts = ask(img, "Spotting:", max_new=256)
        ocr_raw, to = ask(img, "OCR:", max_new=192)
        print(f"=== {rid} | Q: {r['question_bn']} | GOLD: {gold_opt} ===")
        print(f"  EasyOCR  : {easy.get(rid, '(none)')}")
        print(f"  Spotting ({ts:.2f}s): {clean_spotting_text(spot_raw)[:240]}")
        print(f"  OCR      ({to:.2f}s): {clean_spotting_text(ocr_raw)[:240]}\n", flush=True)


if __name__ == "__main__":
    main()
