"""
Step 2: Build frozen, leakage-free 20% and 30% stratified local splits
and pre-resized 560px image cache for fast RTX 5060 Ti (8 GB) prototyping.

RULEBOOK REMINDER: Local experiments are strictly for prototyping & validation.
Never upload locally trained weights to Kaggle; always re-train on Kaggle.
"""

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
IMG_CACHE_DIR = LAB_DIR / "img_cache_560"

SEED = 42
CACHE_MAX_SIDE = 560
LETTERS = "ABCDE"

# Exact same 6-category Bangla regex tagger as notebookefea991688.ipynb (v4)
CATEGORY_PATTERNS = [
    ("ocr",         re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")),
    ("spatial_lr",  re.compile(r"বাম|বাঁ|ডান|বামপাশ|ডানপাশ|বামদিক|ডানদিক|বাঁয়ে|বাঁয়ে|ডানে|মাঝখানে|সামনের সারি|পেছনের সারি")),
    ("people",      re.compile(r"অভিনেতা|অভিনেত্রী|গায়ক|গায়ক|শিল্পী|কবি|লেখক|বিজ্ঞানী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|ব্যক্তিটি কে|ইনি কে|ভাস্কর|স্থপতি|চিত্রশিল্পী|বীরশ্রেষ্ঠ")),
    ("geo_culture", re.compile(r"জেলা|বিভাগ|উপজেলা|ঝরনা|জলপ্রপাত|নদী|পাহাড়|পাহাড়|স্মৃতিসৌধ|মন্দির|মসজিদ|প্রাসাদ|দুর্গ|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়|উৎসব|ধর্মীয়|ধর্মীয়|মুক্তিযুদ্ধ|জাতীয়|জাতীয়|ঐতিহ্য|ইতিহাস")),
    ("flora_fauna", re.compile(r"পাখি|মাছ|গাছ|ফুল|ফল|শাক|সবজি|ফসল|পিঠা|মিষ্টি|খাবার|জাল|নৌকা|প্রাণী|সাপ|উদ্ভিদ")),
]


def tag_category(row: dict) -> str:
    text = row["question_bn"] + " " + " ".join(row["options_bn"])
    for name, pat in CATEGORY_PATTERNS:
        if pat.search(text):
            return name
    return "general"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stratified_subsample(rows: list[dict], target_n: int, seed: int) -> list[dict]:
    if target_n >= len(rows):
        return list(rows)
    joint = [f"{r['category']}_{r['answer']}" for r in rows]
    counts = Counter(joint)
    if min(counts.values()) < 2:
        strata = [r["category"] for r in rows]
    else:
        strata = joint
    sss = StratifiedShuffleSplit(n_splits=1, train_size=target_n, random_state=seed)
    idx, _ = next(sss.split(rows, strata))
    return [rows[int(i)] for i in sorted(idx)]


def cache_image_rgb(src: Path, dst: Path, max_side: int) -> None:
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as f:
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
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(dst, format="JPEG", quality=95, optimize=True)


def summarize_split(name: str, tr: list[dict], va: list[dict], total: int) -> None:
    pct = 100.0 * (len(tr) + len(va)) / total
    tr_ans = dict(sorted(Counter(r["answer"] for r in tr).items()))
    va_ans = dict(sorted(Counter(r["answer"] for r in va).items()))
    va_cats = dict(sorted(Counter(r["category"] for r in va).items()))
    print(f"\n[{name}] total={len(tr) + len(va)} ({pct:.1f}% of {total}) -> train={len(tr)}, val={len(va)}")
    print(f"  Train answers : {tr_ans}")
    print(f"  Val   answers : {va_ans}")
    print(f"  Val categories: {va_cats}")


def main() -> None:
    t0 = time.monotonic()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    IMG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    total_n = len(train_rows)
    print(f"Loaded {total_n:,} rows from {DATA_DIR / 'train.jsonl'}")

    # 1. Tag categories + exact SHA-256 image hashes (matches Kaggle Cell 2)
    img_hashes = {}
    for row in train_rows:
        row["id"] = str(row["id"])
        row["category"] = tag_category(row)
        rel = row["image"]
        if rel not in img_hashes:
            img_hashes[rel] = hashlib.sha256((DATA_DIR / rel).read_bytes()).hexdigest()

    groups = [img_hashes[r["image"]] for r in train_rows]
    joint_strata = [f"{r['category']}_{r['answer']}" for r in train_rows]
    strata = joint_strata if min(Counter(joint_strata).values()) >= 5 else [r["answer"] for r in train_rows]

    # 2. Exact Kaggle Fold 0 train/val pool (guarantees zero train/val leakage)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold0_tr_idx, fold0_va_idx = next(sgkf.split(train_rows, strata, groups))
    assert not ({groups[i] for i in fold0_tr_idx} & {groups[i] for i in fold0_va_idx}), "Group leakage!"

    fold0_train = [train_rows[i] for i in fold0_tr_idx]
    fold0_val = [train_rows[i] for i in fold0_va_idx]

    # 3. Build nested 30% (595 train + 298 val = 893) and 20% (446 train + 149 val = 595) splits
    tr_30 = stratified_subsample(fold0_train, target_n=595, seed=SEED)
    va_30 = stratified_subsample(fold0_val, target_n=298, seed=SEED + 1)

    tr_20 = stratified_subsample(tr_30, target_n=446, seed=SEED + 2)
    va_20 = stratified_subsample(va_30, target_n=149, seed=SEED + 3)

    # Sanity-check zero overlap
    assert not ({r["id"] for r in tr_30} & {r["id"] for r in va_30})
    assert not ({r["id"] for r in tr_20} & {r["id"] for r in va_20})

    # 4. Pre-resize & cache all 893 unique images (30% superset covers 20% too!)
    all_selected = tr_30 + va_30
    cached_count = 0
    total_bytes = 0
    for row in all_selected:
        src = DATA_DIR / row["image"]
        cache_name = f"{row['id']}.jpg"
        dst = IMG_CACHE_DIR / cache_name
        cache_image_rgb(src, dst, max_side=CACHE_MAX_SIDE)
        row["cached_image"] = str(Path("img_cache_560") / cache_name)
        cached_count += 1
        total_bytes += dst.stat().st_size

    # Propagate cached_image into nested 20% dicts (same objects or lookup)
    cache_lookup = {r["id"]: r["cached_image"] for r in all_selected}
    for r in tr_20 + va_20:
        r["cached_image"] = cache_lookup[r["id"]]

    save_jsonl(SPLITS_DIR / "split_30pct_train.jsonl", tr_30)
    save_jsonl(SPLITS_DIR / "split_30pct_val.jsonl", va_30)
    save_jsonl(SPLITS_DIR / "split_20pct_train.jsonl", tr_20)
    save_jsonl(SPLITS_DIR / "split_20pct_val.jsonl", va_20)

    meta = {
        "source_train_rows": total_n,
        "seed": SEED,
        "cache_max_side": CACHE_MAX_SIDE,
        "splits": {
            "30": {"train": len(tr_30), "val": len(va_30), "total": len(tr_30) + len(va_30)},
            "20": {"train": len(tr_20), "val": len(va_20), "total": len(tr_20) + len(va_20)},
        },
        "cached_images": cached_count,
        "cache_mb": round(total_bytes / (1024 ** 2), 2),
    }
    (SPLITS_DIR / "splits_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summarize_split("30% Split", tr_30, va_30, total_n)
    summarize_split("20% Split", tr_20, va_20, total_n)
    print(f"\nCached {cached_count} RGB images (@ max {CACHE_MAX_SIDE}px, {meta['cache_mb']:.1f} MB) in {IMG_CACHE_DIR}")
    print(f"Done in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()
