"""
Extract 2-Stage EasyOCR CRAFT -> PaddleOCR-VL-1.6-Bangla + Surgical Cultural Bangla Wikipedia RAG
on ALL 3,947 competition test rows (reusing any cached preview/partial rows, saving every 250 rows).
"""

import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import easyocr
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import (
    BN_CHAR_RE, DATA_DIR, EASY_DIR, LAB_DIR, PADDLE_DIR, SPECIAL_RE,
    WIKI_DB_PATH, SurgicalVisualRAG, load_jsonl, load_rgb_image, norm_bn, tag_category,
)

CACHE_DIR = LAB_DIR / "cache"
OCR_100_PATH = CACHE_DIR / "hybrid_paddle_ocr_100pct.json"
OCR_TEST_PATH = CACHE_DIR / "hybrid_paddle_ocr_test_full.json"
RAG_TEST_PATH = CACHE_DIR / "rag_surgical_test_full.json"


def main() -> None:
    t0 = time.monotonic()
    test_rows = load_jsonl(DATA_DIR / "test.jsonl")
    for r in test_rows:
        r["id"] = str(r["id"])
        r["category"] = tag_category(r)
    assert len(test_rows) == 3947, f"Expected 3947 test rows, got {len(test_rows)}"

    # Load any existing cached test OCR entries (from 100pct preview + partial test cache)
    ocr_test: dict[str, str] = {}
    for p in [OCR_100_PATH, OCR_TEST_PATH]:
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for r in test_rows:
                if r["id"] in raw:
                    ocr_test[r["id"]] = raw[r["id"]]

    todo = [r for r in test_rows if r["id"] not in ocr_test]
    print(f"[Test OCR] Reusing {len(ocr_test):,}/3,947 cached test rows; extracting CRAFT->PaddleOCR-VL on {len(todo):,} NEW rows...", flush=True)

    if todo:
        t1 = time.monotonic()
        reader = easyocr.Reader(
            ["bn", "en"], gpu=True,
            model_storage_directory=str(EASY_DIR),
            user_network_directory=str(EASY_DIR / "user_network"),
            download_enabled=False, verbose=False,
        )
        boxes_by_id, easy_bn_by_id = {}, {}
        total_crops = 0
        for i, row in enumerate(todo, start=1):
            rid = row["id"]
            is_ocr = (row["category"] == "ocr")
            t_th = 0.50 if is_ocr else 0.62
            l_th = 0.32 if is_ocr else 0.38
            try:
                img = load_rgb_image(row["image"], max_side=1600)
                W, H = img.size
                arr = np.array(img)
                h_list, _ = reader.detect(arr, text_threshold=t_th, low_text=l_th, link_threshold=0.35)
                raw_boxes = h_list[0] if h_list else []
                cand = []
                for x1, x2, y1, y2 in raw_boxes:
                    bw, bh = int(x2 - x1), int(y2 - y1)
                    if bw < 16 or bh < 10:
                        continue
                    px, py = max(4, int(bw * 0.08)), max(4, int(bh * 0.15))
                    cx1, cy1 = max(0, int(x1) - px), max(0, int(y1) - py)
                    cx2, cy2 = min(W, int(x2) + px), min(H, int(y2) + py)
                    cand.append(((cx2 - cx1) * (cy2 - cy1), cy1, cx1, cx2, cy2))
                max_b = 14 if is_ocr else 6
                cand.sort(key=lambda x: -x[0])
                top_c = sorted(cand[:max_b], key=lambda x: (x[1] // 28, x[2]))
                boxes_by_id[rid] = [(c[2], c[1], c[3], c[4]) for c in top_c]
                total_crops += len(boxes_by_id[rid])
                if is_ocr and top_c:
                    res = reader.readtext(arr, detail=1, paragraph=False)
                    easy_bn_by_id[rid] = [
                        norm_bn(t) for _, t, cf in res
                        if len(norm_bn(t)) >= 3 and BN_CHAR_RE.search(t) and float(cf) >= 0.30
                    ]
            except Exception as exc:
                print(f"  [WARN] CRAFT error {rid}: {exc}", flush=True)
                boxes_by_id[rid] = []
            if i % 400 == 0 or i == len(todo):
                print(f"  [CRAFT] {i:,}/{len(todo):,} ({(time.monotonic()-t1)/60:.1f}m) | crops={total_crops:,}", flush=True)
        del reader
        gc.collect()
        torch.cuda.empty_cache()

        t2 = time.monotonic()
        processor = AutoProcessor.from_pretrained(str(PADDLE_DIR), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(PADDLE_DIR), local_files_only=True, dtype=torch.bfloat16, use_kernels=False
        ).to("cuda:0").eval()
        done_crops = 0
        for i, row in enumerate(todo, start=1):
            rid = row["id"]
            boxes = boxes_by_id.get(rid, [])
            texts, seen = [], set()
            if boxes:
                img = load_rgb_image(row["image"], max_side=1600)
                for cx1, cy1, cx2, cy2 in boxes:
                    try:
                        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                            continue
                        crop = img.crop((cx1, cy1, cx2, cy2))
                        if crop.height < 48:
                            sc = 48.0 / max(1, crop.height)
                            crop = crop.resize((max(16, int(crop.width * sc)), 48), Image.Resampling.BICUBIC)
                        if max(crop.size) > 768:
                            crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
                        msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": "OCR:"}]}]
                        inp = processor.apply_chat_template(
                            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                        ).to("cuda:0")
                        with torch.inference_mode():
                            out = model.generate(**inp, max_new_tokens=48, do_sample=False, use_cache=True)
                        txt = norm_bn(
                            SPECIAL_RE.sub(" ", processor.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)).replace("</s>", "")
                        )
                        done_crops += 1
                        if len(txt) >= 2 and re.search(r"[\w\u0980-\u09FF]", txt) and txt.lower() not in seen:
                            seen.add(txt.lower())
                            texts.append(txt)
                    except Exception as exc:
                        print(f"  [WARN] PaddleOCR crop error {rid}: {exc}", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
            for seg in easy_bn_by_id.get(rid, []):
                if seg.lower() not in seen:
                    seen.add(seg.lower())
                    texts.append(seg)
            joined = " | ".join(texts)
            if len(joined) > 320:
                joined = joined[:320].rsplit(" ", 1)[0]
            ocr_test[rid] = joined
            if i % 300 == 0 or i == len(todo):
                OCR_TEST_PATH.write_text(json.dumps(ocr_test, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [PaddleOCR-VL] {i:,}/{len(todo):,} ({(time.monotonic()-t2)/60:.1f}m, {done_crops:,} crops) [saved]", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    OCR_TEST_PATH.write_text(json.dumps(ocr_test, ensure_ascii=False, indent=2), encoding="utf-8")

    # Surgical Cultural Bangla Wiki RAG for all 3,947 test rows (~3s)
    rag = SurgicalVisualRAG(WIKI_DB_PATH, max_chars=860)
    rag_test = {r["id"]: rag.retrieve(r) for r in test_rows}
    rag.close()
    RAG_TEST_PATH.write_text(json.dumps(rag_test, ensure_ascii=False, indent=2), encoding="utf-8")

    nz_ocr = sum(bool(ocr_test.get(r["id"])) for r in test_rows)
    nz_rag = sum(bool(rag_test.get(r["id"])) for r in test_rows)
    print(f"\nALL 3,947 TEST OCR+RAG CACHES READY in {(time.monotonic()-t0)/60:.2f} min!")
    print(f"  OCR ({OCR_TEST_PATH}): {nz_ocr:,}/3,947 non-empty ({100*nz_ocr/len(test_rows):.1f}%)")
    print(f"  RAG ({RAG_TEST_PATH}): {nz_rag:,}/3,947 surgical hits ({100*nz_rag/len(test_rows):.1f}%)")


if __name__ == "__main__":
    main()

