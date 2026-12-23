"""
Build:
  1. 2-Stage Hybrid Scene OCR (EasyOCR CRAFT bbox crops -> PaddleOCR-VL-1.6-Bangla 'OCR:' reader)
     merged cleanly with high-confidence EasyOCR Bangla tokens -> hybrid_paddle_ocr_30pct.json
  2. Surgical Visual-Attribute Bangla Wiki RAG (strictly flora_fauna + rare geo_culture entities,
     ZERO noise on ocr/spatial_lr/people/colors/sports/countries/common animals) -> rag_surgical_30pct.json
"""

import gc
import json
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import easyocr
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
EASY_DIR = LAB_DIR / "models" / "easyocr_models"
PADDLE_DIR = LAB_DIR / "models" / "PaddleOCR-VL-1.6-Bangla"

EASY_CACHE_PATH = CACHE_DIR / "ocr_30pct.json"
HYBRID_OCR_PATH = CACHE_DIR / "hybrid_paddle_ocr_30pct.json"
WIKI_DB_PATH = CACHE_DIR / "bnwiki_hybrid_fts5.db"
SURGICAL_RAG_PATH = CACHE_DIR / "rag_surgical_30pct.json"

WS_RE = re.compile(r"\s+")
SPECIAL_RE = re.compile(r"<\|[^|]+\|>")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")
DIGIT_ONLY_RE = re.compile(
    r"^[\d০-৯\s.,/%+-]+(?:টি|জন|টা|টাকা|সাল|সালে|মিনিট|ঘণ্টা|কিমি|মিটার|ফুট|ইঞ্চি|কেজি|বছর)?$"
)

# Common everyday nouns / colors / sports / countries / basic farm animals that NEVER need Wikipedia essays
SKIP_COMMON_ENTITIES = {
    "লাল", "নীল", "সবুজ", "হলুদ", "সাদা", "কালো", "কমলা", "গোলাপি", "বাদামি", "বেগুনি", "ধূসর", "আকাশি", "খয়েরি", "খয়েরি",
    "গাঢ় সবুজ", "গাঢ় সবুজ", "গাঢ় নীল", "গাঢ় নীল", "হালকা সবুজ", "হালকা নীল",
    "হ্যাঁ", "না", "বাম", "বাঁ", "ডান", "উপরে", "নিচে", "সামনে", "পেছনে", "মাঝখানে", "পাশে",
    "সকাল", "দুপুর", "বিকেল", "সন্ধ্যা", "রাত", "দিন", "কোনটিই নয়", "কোনোটিই নয়",
    "বাহির", "প্রবেশ", "খোলা", "বন্ধ", "সাবধান", "নির্গমন", "ভিতরে", "বাইরে", "উত্তর", "দক্ষিণ", "পূর্ব", "পশ্চিম",
    # Common animals / sports / countries / everyday objects that VLM already knows visually
    "কুকুর", "গরু", "ভেড়া", "ভেড়া", "শূকর", "ছাগল", "বিড়াল", "বিড়াল", "মুরগি", "হাঁস", "ঘোড়া", "ঘোড়া", "হাতি", "সিংহ", "বাঘ",
    "ফুটবল", "ক্রিকেট", "ব্যাডমিন্টন", "কাবাডি", "হকি", "আর্চারি", "টেনিস", "ভলিবল",
    "বাংলাদেশ", "ভারত", "পাকিস্তান", "ফ্রান্স", "ব্রাজিল", "পর্তুগাল", "আর্জেন্টিনা", "জার্মানি", "ইংল্যান্ড", "স্পেন", "ইতালি",
    "গ্রামীণফোন", "রবি", "টেলিটক", "এয়ারটেল", "এয়ারটেল", "বাংলালিংক",
    "চেয়ার", "চেয়ার", "টেবিল", "ছাতা", "ব্যাগ", "শার্ট", "প্যান্ট", "জুতা", "গাড়ি", "গাড়ি", "বাস", "রিকশা", "নৌকা",
}
ACTION_ENDINGS = ("ছেন", "ছে", "করা", "হচ্ছে", "রয়েছে", "রয়েছে", "যাচ্ছে", "আছে", "হয়", "হয়", "নয়", "নয়", "হিসেবে", "জন্য", "উদ্দেশ্যে")
TRAILING_NOUN_SUFFIXES = (
    " জেলা", " বিভাগ", " উপজেলা", " শহর", " নগরী", " নদী", " বিল", " হাওর", " পাহাড়", " পাহাড়",
    " ফুল", " ফল", " মাছ", " শাক", " গাছ", " পাখি", " সাপ", " পিঠা", " মিষ্টি", " খাবার",
    " মসজিদ", " মন্দির", " প্রাসাদ", " দুর্গ", " সেতু", " উৎসব",
)
TRAILING_INFLECTIONS = ("গুলোর", "গুলি", "গুলো", "টির", "টার", "টি", "টা", "দের", "এর", "কে", "তে")


def norm_bn(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rgb(path: Path, max_side: int = 1600) -> Image.Image:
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


def build_hybrid_paddle_ocr(all_rows: list[dict], max_chars: int = 320) -> dict[str, str]:
    if HYBRID_OCR_PATH.is_file():
        existing = json.loads(HYBRID_OCR_PATH.read_text(encoding="utf-8"))
        if len(existing) == len(all_rows):
            nz = sum(1 for v in existing.values() if v)
            print(f"[HYBRID-OCR] Reusing {HYBRID_OCR_PATH} ({nz}/{len(existing)} non-empty)", flush=True)
            return existing

    easy_cache = json.loads(EASY_CACHE_PATH.read_text(encoding="utf-8")) if EASY_CACHE_PATH.is_file() else {}

    # Stage 1: Fast CRAFT scene-text box detection on GPU across all 893 images
    t0 = time.monotonic()
    print(f"[Stage 1/2] Running EasyOCR CRAFT box detection on {len(all_rows)} images...", flush=True)
    reader = easyocr.Reader(
        ["bn", "en"], gpu=True,
        model_storage_directory=str(EASY_DIR),
        user_network_directory=str(EASY_DIR / "user_network"),
        download_enabled=False, verbose=False,
    )

    boxes_by_id: dict[str, list[tuple[int, int, int, int]]] = {}
    total_boxes = 0
    for i, row in enumerate(all_rows, start=1):
        rid = str(row["id"])
        is_ocr_cat = (row.get("category") == "ocr")
        # Slightly higher recall threshold on OCR-tagged rows, stricter on non-OCR rows to avoid background noise
        t_thresh = 0.50 if is_ocr_cat else 0.62
        l_thresh = 0.32 if is_ocr_cat else 0.38
        try:
            img = load_rgb(DATA_DIR / row["image"], max_side=1600)
            W, H = img.size
            h_list, _ = reader.detect(np.array(img), text_threshold=t_thresh, low_text=l_thresh, link_threshold=0.35)
            raw_boxes = h_list[0] if h_list else []
            cand = []
            for x1, x2, y1, y2 in raw_boxes:
                bw, bh = int(x2 - x1), int(y2 - y1)
                if bw < 16 or bh < 10:
                    continue
                pad_x = max(4, int(bw * 0.08))
                pad_y = max(4, int(bh * 0.15))
                cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
                cx2, cy2 = min(W, int(x2) + pad_x), min(H, int(y2) + pad_y)
                area = (cx2 - cx1) * (cy2 - cy1)
                cand.append((area, cy1, cx1, cx2, cy2))
            # Prioritize largest/most prominent headline boxes (up to 14 on OCR rows, 6 on non-OCR rows), then reading order
            max_b = 14 if is_ocr_cat else 6
            cand.sort(key=lambda x: -x[0])
            top_cand = sorted(cand[:max_b], key=lambda x: (x[1] // 28, x[2]))
            boxes_by_id[rid] = [(c[2], c[1], c[3], c[4]) for c in top_cand]
            total_boxes += len(boxes_by_id[rid])
        except Exception as exc:
            print(f"  [WARN] CRAFT failed on {rid}: {exc}", flush=True)
            boxes_by_id[rid] = []
        if i % 200 == 0 or i == len(all_rows):
            n_with = sum(1 for v in boxes_by_id.values() if v)
            print(f"  [CRAFT] {i}/{len(all_rows)} ({time.monotonic()-t0:.1f}s) | images_with_boxes={n_with} | total_crops={total_boxes}", flush=True)

    del reader
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: PaddleOCR-VL-1.6-Bangla ('OCR:') on every detected crop!
    t1 = time.monotonic()
    print(f"\n[Stage 2/2] Running PaddleOCR-VL-1.6-Bangla on {total_boxes} detected crops...", flush=True)
    processor = AutoProcessor.from_pretrained(str(PADDLE_DIR), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(PADDLE_DIR), local_files_only=True, dtype=torch.bfloat16, use_kernels=False
    ).to("cuda:0").eval()

    hybrid_map: dict[str, str] = {}
    crops_done = 0
    for i, row in enumerate(all_rows, start=1):
        rid = str(row["id"])
        boxes = boxes_by_id.get(rid, [])
        texts = []
        seen = set()

        if boxes:
            img = load_rgb(DATA_DIR / row["image"], max_side=1600)
            for cx1, cy1, cx2, cy2 in boxes:
                crop = img.crop((cx1, cy1, cx2, cy2))
                if crop.height < 48:
                    scale = 48.0 / max(1, crop.height)
                    crop = crop.resize((max(16, int(crop.width * scale)), 48), Image.Resampling.BICUBIC)
                elif max(crop.size) > 768:
                    crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
                messages = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": "OCR:"}]}]
                inputs = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                ).to("cuda:0")
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=48, do_sample=False, use_cache=True)
                txt = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
                txt = norm_bn(SPECIAL_RE.sub(" ", txt).replace("</s>", ""))
                crops_done += 1
                if len(txt) < 2 or not re.search(r"[\w\u0980-\u09FF]", txt):
                    continue
                tl = txt.lower()
                if tl not in seen:
                    seen.add(tl)
                    texts.append(txt)

        # Merge any clean Bangla EasyOCR fragments not already covered (gives best of both worlds on multi-line banners!)
        e_txt = easy_cache.get(rid, "")
        if e_txt and BN_CHAR_RE.search(e_txt):
            for seg in [norm_bn(x) for x in e_txt.split("|")]:
                if len(seg) >= 3 and BN_CHAR_RE.search(seg) and seg.lower() not in seen:
                    seen.add(seg.lower())
                    texts.append(seg)

        joined = " | ".join(texts)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rsplit(" ", 1)[0]
        hybrid_map[rid] = joined

        if i % 150 == 0 or i == len(all_rows):
            el = time.monotonic() - t1
            nz = sum(1 for v in hybrid_map.values() if v)
            print(f"  [PaddleOCR-VL] {i}/{len(all_rows)} ({el:.1f}s, {crops_done} crops) | non-empty={nz}/{i} ({100*nz/i:.1f}%)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    HYBRID_OCR_PATH.write_text(json.dumps(hybrid_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[HYBRID-OCR] Saved {HYBRID_OCR_PATH} in {time.monotonic()-t0:.1f}s total!", flush=True)
    return hybrid_map


class SurgicalVisualRAG:
    """
    Strictly precision-gated Visual-Attribute RAG:
      - Fires ONLY on flora_fauna and geo_culture (ZERO distraction on ocr/spatial_lr/general/people!)
      - Exact + canonical Bangla title lookup ONLY (no fuzzy lead: hits like 'গাঢ় সবুজ' -> 'পান্না')
      - Skips common everyday nouns (colors, dogs/cows/goats, sports, countries, telecom brands)
      - Requires >= 2 genuine matched candidate options for Cyclic-TTA balance!
    """

    ALLOWED_CATEGORIES = {"flora_fauna", "geo_culture"}

    def __init__(self, db_path: Path, max_chars: int = 860):
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        self.max_chars = max_chars
        self._exact_id: dict[str, int] = {}
        self._canon_id: dict[str, int] = {}
        for doc_id, title_norm in self.conn.execute("SELECT doc_id, title_norm FROM articles"):
            if title_norm not in self._exact_id:
                self._exact_id[title_norm] = doc_id
            ck = self._canon_bn(title_norm)
            if ck and ck not in self._canon_id:
                self._canon_id[ck] = doc_id
        self._cache: dict[str, tuple[str, str, str] | None] = {}

    @staticmethod
    def _canon_bn(s: str) -> str:
        s = norm_bn(s).lower()
        s = (
            s.replace("ী", "ি").replace("ূ", "ু")
             .replace("য়", "য").replace("য়", "য")
             .replace("ড়", "ড").replace("ড়", "ড")
             .replace("ঢ়", "ঢ").replace("ঢ়", "ঢ")
             .replace("ং", "ঙ").replace("ঁ", "")
             .replace("ৎ", "ত").replace("ো", "")
        )
        return PUNCT_CLEAN_RE.sub(" ", s).strip()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _is_entity_option(opt: str) -> bool:
        s = norm_bn(opt).strip(" '\"\u2018\u2019\u201c\u201d।?!,;:()")
        if len(s) < 3 or len(s) > 45:
            return False
        if s in SKIP_COMMON_ENTITIES or DIGIT_ONLY_RE.match(s):
            return False
        words = s.split()
        if len(words) > 4:
            return False
        if any(s.endswith(e) for e in ACTION_ENDINGS):
            return False
        if " ও " in s and len(words) == 3 and (words[0] in SKIP_COMMON_ENTITIES or words[2] in SKIP_COMMON_ENTITIES):
            return False
        return True

    def _lookup(self, phrase: str) -> tuple[str, str, str] | None:
        raw_k = norm_bn(phrase).strip(" '\"\u2018\u2019\u201c\u201d।?!,;:()").lower()
        if not raw_k:
            return None
        if raw_k in self._cache:
            return self._cache[raw_k]
        cands = [raw_k]
        if "(" in raw_k:
            p0 = raw_k.split("(")[0].strip()
            if len(p0) >= 3:
                cands.append(p0)
        for suf in TRAILING_NOUN_SUFFIXES:
            if raw_k.endswith(suf):
                b = raw_k[:-len(suf)].strip()
                if len(b) >= 3:
                    cands.append(b)
        for inf in TRAILING_INFLECTIONS:
            if raw_k.endswith(inf) and len(raw_k) - len(inf) >= 3:
                cands.append(raw_k[:-len(inf)].strip())

        doc_id = None
        for c in cands:
            if c in self._exact_id:
                doc_id = self._exact_id[c]
                break
        if doc_id is None:
            for c in cands:
                ck = self._canon_bn(c)
                if len(ck) >= 3 and ck in self._canon_id:
                    doc_id = self._canon_id[ck]
                    break
        hit = None
        if doc_id is not None:
            row = self.conn.execute("SELECT title, lead, visual_facts FROM articles WHERE doc_id = ? LIMIT 1", (doc_id,)).fetchone()
            if row:
                hit = (row[0], row[1], row[2])
        self._cache[raw_k] = hit
        return hit

    @staticmethod
    def _clip(text: str, limit: int) -> str:
        s = norm_bn(text)
        if len(s) <= limit:
            return s
        cut = s[:limit]
        dari = cut.rfind("।")
        if dari >= int(limit * 0.42):
            return cut[:dari + 1]
        sp = cut.rfind(" ")
        return (cut[:sp] if sp > 20 else cut) + "..."

    def retrieve(self, row: dict) -> str:
        if row.get("category") not in self.ALLOWED_CATEGORIES:
            return ""
        matched = []
        seen = set()
        for opt in row["options_bn"]:
            if not self._is_entity_option(opt):
                continue
            hit = self._lookup(opt)
            if hit and hit[0] not in seen:
                seen.add(hit[0])
                matched.append((norm_bn(opt), hit[0], hit[1], hit[2]))
        if len(matched) < 2:
            return ""
        per_budget = max(135, (self.max_chars - 16 * len(matched)) // len(matched))
        lines = []
        for opt, t, l, v in matched:
            hdr = t if t.lower() == opt.lower() else f"{opt} ({t})"
            if v and per_budget >= 140:
                l_lim = int(per_budget * 0.46)
                v_lim = per_budget - l_lim - 4
                lines.append(f"- {hdr}: {self._clip(l, l_lim)} [বৈশিষ্ট্য: {self._clip(v, v_lim)}]")
            else:
                lines.append(f"- {hdr}: {self._clip(l, per_budget)}")
        out = "\n".join(lines)
        return out[:self.max_chars] if len(out) > self.max_chars else out


def main() -> None:
    tr_rows = load_jsonl(SPLITS_DIR / "split_30pct_train.jsonl")
    va_rows = load_jsonl(SPLITS_DIR / "split_30pct_val.jsonl")
    all_rows = tr_rows + va_rows

    hybrid_ocr = build_hybrid_paddle_ocr(all_rows)

    rag = SurgicalVisualRAG(WIKI_DB_PATH, max_chars=860)
    rag_map = {str(r["id"]): rag.retrieve(r) for r in all_rows}
    rag.close()
    SURGICAL_RAG_PATH.write_text(json.dumps(rag_map, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SURGICAL COVERAGE ON 30% VAL SET (n=298) ===")
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        sub = [r for r in va_rows if r.get("category") == cat]
        if not sub:
            continue
        o_cov = 100.0 * sum(bool(hybrid_ocr.get(r["id"])) for r in sub) / len(sub)
        r_cov = 100.0 * sum(bool(rag_map.get(r["id"])) for r in sub) / len(sub)
        print(f"  {cat:<12} (n={len(sub):3d}) | Hybrid Paddle-OCR: {o_cov:5.1f}% | Surgical RAG: {r_cov:5.1f}%")

    print("\n=== HARD OCR PROBE CHECKS ===")
    for rid in ["train_00735", "train_00665", "train_01728", "train_01045", "train_00501"]:
        print(f"  {rid}: OCR='{hybrid_ocr.get(rid, '')[:140]}' | RAG={len(rag_map.get(rid, ''))}c")


if __name__ == "__main__":
    main()
