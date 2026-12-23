"""
Build 100% Fold-0 SHA-256 leakage-free split (2,380 train + 596 val = 2,976 = 100.0% of train.jsonl)
+ 30-row local test preview split, and incrementally extract 2-Stage CRAFT -> PaddleOCR-VL-1.6-Bangla
ONLY on the NEW images (reusing all 1,488 cached rows from hybrid_paddle_ocr_50pct.json) + Surgical Cultural RAG!
"""

import gc
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import easyocr
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import (
    BN_CHAR_RE, DATA_DIR, EASY_DIR, LAB_DIR, PADDLE_DIR, SPECIAL_RE, SPLITS_DIR,
    WIKI_DB_PATH, SurgicalVisualRAG, load_jsonl, load_rgb_image, norm_bn, save_jsonl, tag_category,
)

CACHE_DIR = LAB_DIR / "cache"
OCR_50_PATH = CACHE_DIR / "hybrid_paddle_ocr_50pct.json"
OCR_100_PATH = CACHE_DIR / "hybrid_paddle_ocr_100pct.json"
RAG_100_PATH = CACHE_DIR / "rag_surgical_100pct.json"
SEED = 42
PREVIEW_TEST_N = 30


def main() -> None:
    t0 = time.monotonic()

    # Exact 100% Fold-0 SHA-256 leakage-free split (identical to Kaggle v5 Fold-0!)
    all_train = load_jsonl(DATA_DIR / "train.jsonl")
    img_hashes: dict[str, str] = {}
    for r in all_train:
        r["id"] = str(r["id"])
        r["category"] = tag_category(r)
        rel = r["image"]
        if rel not in img_hashes:
            img_hashes[rel] = hashlib.sha256((DATA_DIR / rel).read_bytes()).hexdigest()

    groups = [img_hashes[r["image"]] for r in all_train]
    joint = [f"{r['category']}_{r['answer']}" for r in all_train]
    strata = joint if min(Counter(joint).values()) >= 5 else [r["answer"] for r in all_train]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold0_tr_idx, fold0_va_idx = next(sgkf.split(all_train, strata, groups))

    tr_100 = [all_train[int(i)] for i in fold0_tr_idx]
    va_100 = [all_train[int(i)] for i in fold0_va_idx]
    assert len(tr_100) == 2380 and len(va_100) == 596
    assert not ({img_hashes[r["image"]] for r in tr_100} & {img_hashes[r["image"]] for r in va_100}), "Image hash leakage!"

    # Verify our fixed 298-row 30%/50% val split is a strict subset of Fold-0 val (596)
    va_50 = load_jsonl(SPLITS_DIR / "split_50pct_val.jsonl")
    va50_ids = {str(r["id"]) for r in va_50}
    va100_ids = {str(r["id"]) for r in va_100}
    overlap_298 = len(va50_ids & va100_ids)
    print(f"Overlap between fixed 298 val and 100% Fold-0 val (596): {overlap_298}/298")

    # Also build 30-row preview test split for local_test_preview.csv
    all_test = load_jsonl(DATA_DIR / "test.jsonl")
    preview_test = all_test[:PREVIEW_TEST_N]
    for r in preview_test:
        r["id"] = str(r["id"])
        r["category"] = tag_category(r)

    save_jsonl(SPLITS_DIR / "split_100pct_train.jsonl", tr_100)
    save_jsonl(SPLITS_DIR / "split_100pct_val.jsonl", va_100)
    save_jsonl(SPLITS_DIR / "split_100pct_test_preview.jsonl", preview_test)

    print(f"Saved 100% Fold-0 split: train={len(tr_100):,} (80.0%), val={len(va_100):,} (20.0%) | total={len(tr_100)+len(va_100):,} (100% of train.jsonl)")
    print("  100% Train answers:", dict(sorted(Counter(r["answer"] for r in tr_100).items())))
    print("  100% Val   answers:", dict(sorted(Counter(r["answer"] for r in va_100).items())))
    print("  100% Val   cats   :", dict(sorted(Counter(r["category"] for r in va_100).items())), flush=True)

    # Load existing OCR caches (50% + any prior partial 100% cache)
    ocr_100: dict[str, str] = {}
    for p in [OCR_50_PATH, OCR_100_PATH]:
        if p.is_file():
            ocr_100.update(json.loads(p.read_text(encoding="utf-8")))

    all_needed = tr_100 + va_100 + preview_test
    todo = [r for r in all_needed if r["id"] not in ocr_100]
    print(f"\n[Incremental Hybrid OCR] Reusing {len(all_needed) - len(todo):,} cached rows; running CRAFT->PaddleOCR-VL on {len(todo):,} NEW rows...", flush=True)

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
            if i % 250 == 0 or i == len(todo):
                print(f"  [CRAFT] {i:,}/{len(todo):,} ({time.monotonic()-t1:.1f}s) | crops={total_crops:,}", flush=True)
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
            ocr_100[rid] = joined
            if i % 250 == 0 or i == len(todo):
                OCR_100_PATH.write_text(json.dumps(ocr_100, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [PaddleOCR-VL] {i:,}/{len(todo):,} ({(time.monotonic()-t2)/60:.1f}m, {done_crops:,} crops) [saved]", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    OCR_100_PATH.write_text(json.dumps(ocr_100, ensure_ascii=False, indent=2), encoding="utf-8")

    # Surgical Cultural Bangla Wiki RAG for all 2,976 + 30 rows (~2 seconds!)
    rag = SurgicalVisualRAG(WIKI_DB_PATH, max_chars=860)
    rag_100 = {r["id"]: rag.retrieve(r) for r in all_needed}
    rag.close()
    RAG_100_PATH.write_text(json.dumps(rag_100, ensure_ascii=False, indent=2), encoding="utf-8")

    nz_ocr_tr = sum(bool(ocr_100.get(r["id"])) for r in tr_100)
    nz_ocr_va = sum(bool(ocr_100.get(r["id"])) for r in va_100)
    nz_rag_tr = sum(bool(rag_100.get(r["id"])) for r in tr_100)
    nz_rag_va = sum(bool(rag_100.get(r["id"])) for r in va_100)
    print(f"\n100% Caches READY in {(time.monotonic()-t0)/60:.2f} min!")
    print(f"  OCR ({OCR_100_PATH}): train={nz_ocr_tr:,}/{len(tr_100):,} ({100*nz_ocr_tr/len(tr_100):.1f}%) | val={nz_ocr_va:,}/{len(va_100):,} ({100*nz_ocr_va/len(va_100):.1f}%)")
    print(f"  RAG ({RAG_100_PATH}): train={nz_rag_tr:,}/{len(tr_100):,} ({100*nz_rag_tr/len(tr_100):.1f}%) | val={nz_rag_va:,}/{len(va_100):,} ({100*nz_rag_va/len(va_100):.1f}%)")


if __name__ == "__main__":
    main()
