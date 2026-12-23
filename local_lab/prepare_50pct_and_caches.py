"""
Build 50% stratified split (1,190 train + exact same 298 val = 1,488 = 50.0% of 2,976)
and incrementally extract 2-Stage CRAFT -> PaddleOCR-VL-1.6-Bangla ONLY on the 595 NEW train images!
"""

import gc
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import easyocr
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from transformers import AutoModelForImageTextToText, AutoProcessor

import sys
sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import (
    BN_CHAR_RE, DATA_DIR, EASY_DIR, LAB_DIR, PADDLE_DIR, SPECIAL_RE, SPLITS_DIR,
    WIKI_DB_PATH, SurgicalVisualRAG, load_jsonl, load_rgb_image, norm_bn, save_jsonl, tag_category,
)

CACHE_DIR = LAB_DIR / "cache"
OCR_30_PATH = CACHE_DIR / "hybrid_paddle_ocr_30pct.json"
OCR_50_PATH = CACHE_DIR / "hybrid_paddle_ocr_50pct.json"
RAG_50_PATH = CACHE_DIR / "rag_surgical_50pct.json"
SEED = 42


def main() -> None:
    t0 = time.monotonic()
    tr_30 = load_jsonl(SPLITS_DIR / "split_30pct_train.jsonl")
    va_30 = load_jsonl(SPLITS_DIR / "split_30pct_val.jsonl")
    tr30_ids = {str(r["id"]) for r in tr_30}
    va30_ids = {str(r["id"]) for r in va_30}

    # Reconstruct exact Fold 0 train pool (2,380 rows, strictly disjoint from Fold 0 val!)
    all_train = load_jsonl(DATA_DIR / "train.jsonl")
    img_hashes = {}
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
    fold0_tr_idx, _ = next(sgkf.split(all_train, strata, groups))
    fold0_train = [all_train[i] for i in fold0_tr_idx]

    # Pick 595 additional stratified rows from Fold 0 train NOT already in tr_30 -> total 1,190 train!
    remaining = [r for r in fold0_train if r["id"] not in tr30_ids and r["id"] not in va30_ids]
    rem_strata = [f"{r['category']}_{r['answer']}" for r in remaining]
    if min(Counter(rem_strata).values()) < 2:
        rem_strata = [r["category"] for r in remaining]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=595, random_state=SEED + 50)
    extra_idx, _ = next(sss.split(remaining, rem_strata))
    extra_rows = [remaining[int(i)] for i in sorted(extra_idx)]

    tr_50 = tr_30 + extra_rows
    va_50 = va_30  # Exact same 298 fixed val rows for 100% apples-to-apples comparison!
    assert len(tr_50) == 1190 and len(va_50) == 298
    assert not ({r["id"] for r in tr_50} & {r["id"] for r in va_50}), "Leakage!"

    save_jsonl(SPLITS_DIR / "split_50pct_train.jsonl", tr_50)
    save_jsonl(SPLITS_DIR / "split_50pct_val.jsonl", va_50)
    print(f"Saved 50% split: train={len(tr_50)} (40.0%), val={len(va_50)} (10.0%, identical to 30% val) | total=1,488 (50.0% of 2,976)")
    print("  50% Train answers:", dict(sorted(Counter(r["answer"] for r in tr_50).items())))
    print("  50% Train cats   :", dict(sorted(Counter(r["category"] for r in tr_50).items())), flush=True)

    # Incremental 2-Stage CRAFT -> PaddleOCR-VL-1.6-Bangla ONLY on the 595 NEW train rows!
    ocr_50 = json.loads(OCR_30_PATH.read_text(encoding="utf-8"))
    todo = [r for r in tr_50 + va_50 if r["id"] not in ocr_50]
    print(f"\n[Incremental Hybrid OCR] Reusing {len(ocr_50)} cached rows; running CRAFT->PaddleOCR-VL on {len(todo)} NEW rows...", flush=True)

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
                    easy_bn_by_id[rid] = [norm_bn(t) for _, t, cf in res if len(norm_bn(t)) >= 3 and BN_CHAR_RE.search(t) and float(cf) >= 0.30]
            except Exception as exc:
                print(f"  [WARN] CRAFT error {rid}: {exc}", flush=True)
                boxes_by_id[rid] = []
            if i % 200 == 0 or i == len(todo):
                print(f"  [CRAFT] {i}/{len(todo)} ({time.monotonic()-t1:.1f}s) | crops={total_crops}", flush=True)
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
                    crop = img.crop((cx1, cy1, cx2, cy2))
                    if crop.height < 48:
                        sc = 48.0 / max(1, crop.height)
                        crop = crop.resize((max(16, int(crop.width * sc)), 48), Image.Resampling.BICUBIC)
                    elif max(crop.size) > 768:
                        crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
                    msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": "OCR:"}]}]
                    inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
                    with torch.inference_mode():
                        out = model.generate(**inp, max_new_tokens=48, do_sample=False, use_cache=True)
                    txt = norm_bn(SPECIAL_RE.sub(" ", processor.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)).replace("</s>", ""))
                    done_crops += 1
                    if len(txt) >= 2 and re.search(r"[\w\u0980-\u09FF]", txt) and txt.lower() not in seen:
                        seen.add(txt.lower())
                        texts.append(txt)
            for seg in easy_bn_by_id.get(rid, []):
                if seg.lower() not in seen:
                    seen.add(seg.lower())
                    texts.append(seg)
            joined = " | ".join(texts)
            if len(joined) > 320:
                joined = joined[:320].rsplit(" ", 1)[0]
            ocr_50[rid] = joined
            if i % 200 == 0 or i == len(todo):
                print(f"  [PaddleOCR-VL] {i}/{len(todo)} ({time.monotonic()-t2:.1f}s, {done_crops} crops)", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    OCR_50_PATH.write_text(json.dumps(ocr_50, ensure_ascii=False, indent=2), encoding="utf-8")

    # Surgical Cultural RAG for all 1,488 rows (~1 second!)
    rag = SurgicalVisualRAG(WIKI_DB_PATH, max_chars=860)
    rag_50 = {r["id"]: rag.retrieve(r) for r in tr_50 + va_50}
    rag.close()
    RAG_50_PATH.write_text(json.dumps(rag_50, ensure_ascii=False, indent=2), encoding="utf-8")

    nz_ocr = sum(bool(ocr_50.get(r["id"])) for r in tr_50)
    nz_rag = sum(bool(rag_50.get(r["id"])) for r in tr_50)
    print(f"\n50% Caches READY in {time.monotonic()-t0:.1f}s!")
    print(f"  OCR ({OCR_50_PATH}): {nz_ocr}/{len(tr_50)} train non-empty ({100*nz_ocr/len(tr_50):.1f}%)")
    print(f"  RAG ({RAG_50_PATH}): {nz_rag}/{len(tr_50)} train hits ({100*nz_rag/len(tr_50):.1f}%)")


if __name__ == "__main__":
    main()
