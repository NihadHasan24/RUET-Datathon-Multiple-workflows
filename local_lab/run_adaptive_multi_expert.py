"""
Qwen3.5-4B-Centric Adaptive Multi-Expert VQA (Local 8 GB RTX 5060 Ti Edition)
=============================================================================
Exact 1-to-1 implementation of the Adaptive Multi-Expert VQA architecture:
  1. Primary Multimodal Backbone : Fine-tuned Qwen3.5-4B (QLoRA Pure-Vision @ 672px, shift=0)
  2. Adaptive Uncertainty Router : Confidence + Entropy + Margin + Expected Expert Benefit
       -> Reliable  : Direct Answer (retain Primary Backbone prediction)
       -> Uncertain : Expert Pathway (4 Expert Modules)
  3. Four Specialized Expert Modules (all verified <= 5.5 GB VRAM on RTX 5060 Ti):
       - Expert 1: Complementary Reasoning Specialist (Evidence-trained Qwen3.5-4B LoRA)
       - Expert 2: Bengali OCR Expert (2-Stage EasyOCR CRAFT -> PaddleOCR-VL-1.6-Bangla)
       - Expert 3: High-Resolution Vision Expert (896px + Adaptive Prob-Cyclic TTA [0, 2, 4])
       - Expert 4: Cultural RAG Expert (Offline Bangla Wikipedia FTS5 Surgical Visual-Attribute RAG)
  4. Adaptive Evidence Fusion    : 5-fold OOF cross-validated temperature & simplex probability fusion
  5. Final Constrained Selection : argmax over P(A)..P(E) -> local dry-run test_30pct_preview.csv

RULEBOOK COMPLIANCE:
  Strictly local architecture evaluation & dry-run on 30% train/val (595/298) + 30% test (1,184).
  NEVER submit local weights or local CSVs to Kaggle — port only verified architecture/code to Kaggle.
"""

import csv
import gc
import json
import math
import os
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Avoid expandable_segments:True on Windows WDDM (triggers cuMemSetAccess OOM during 9B bnb dispatch)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import easyocr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import PeftModel
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
OUT_DIR = LAB_DIR / "adaptive_multi_expert"

QWEN_DIR = LAB_DIR / "models" / "Qwen3.5-4B"
EASY_DIR = LAB_DIR / "models" / "easyocr_models"
PADDLE_DIR = LAB_DIR / "models" / "PaddleOCR-VL-1.6-Bangla"
WIKI_DB_PATH = CACHE_DIR / "bnwiki_hybrid_fts5.db"

ADAPTER_PRIMARY = LAB_DIR / "runs" / "qwen4b_30pct_672px_ep2_r32_tta024" / "best_adapter"
ADAPTER_EVIDENCE = LAB_DIR / "runs" / "qwen4b_30pct_672px_ep2_r32_tta024_paddleocr_surgicalrag" / "best_adapter"

VAL_OCR_CACHE = CACHE_DIR / "hybrid_paddle_ocr_30pct.json"
VAL_RAG_CACHE = CACHE_DIR / "rag_surgical_30pct.json"

LETTERS = "ABCDE"
SYSTEM_PROMPT = (
    "আপনি একজন বাংলাদেশি সংস্কৃতি, ইতিহাস, ভূগোল, দৈনন্দিন জীবন ও দৃশ্য-বিশ্লেষণে দক্ষ এআই সহায়ক। "
    "ছবির সূক্ষ্ম দৃশ্যমান উপাদান, বাম-ডান ও অবস্থানগত সম্পর্ক, যেকোনো বাংলা বা ইংরেজি লেখা/সাইনবোর্ড/ব্যানার "
    "এবং বাংলাদেশি সাংস্কৃতিক প্রেক্ষাপট মনোযোগ দিয়ে বিশ্লেষণ করুন। "
    "প্রদত্ত অফলাইন OCR লেখা বা উইকিপিডিয়া তথ্যকোষ সহায়ক সূত্র হিসেবে ব্যবহার করুন, তবে সর্বদা ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে সবচেয়ে সঠিক উত্তর বেছে নিন।"
)

CATEGORY_PATTERNS = [
    ("ocr",         re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")),
    ("spatial_lr",  re.compile(r"বাম|বাঁ|ডান|বামপাশ|ডানপাশ|বামদিক|ডানদিক|বাঁয়ে|বাঁয়ে|ডানে|মাঝখানে|সামনের সারি|পেছনের সারি")),
    ("people",      re.compile(r"অভিনেতা|অভিনেত্রী|গায়ক|গায়ক|শিল্পী|কবি|লেখক|বিজ্ঞানী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|ব্যক্তিটি কে|ইনি কে|ভাস্কর|স্থপতি|চিত্রশিল্পী|বীরশ্রেষ্ঠ")),
    ("geo_culture", re.compile(r"জেলা|বিভাগ|উপজেলা|ঝরনা|জলপ্রপাত|নদী|পাহাড়|পাহাড়|স্মৃতিসৌধ|মন্দির|মসজিদ|প্রাসাদ|দুর্গ|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়|উৎসব|ধর্মীয়|ধর্মীয়|মুক্তিযুদ্ধ|জাতীয়|জাতীয়|ঐতিহ্য|ইতিহাস")),
    ("flora_fauna", re.compile(r"পাখি|মাছ|গাছ|ফুল|ফল|শাক|সবজি|ফসল|পিঠা|মিষ্টি|খাবার|জাল|নৌকা|প্রাণী|সাপ|উদ্ভিদ")),
]

WS_RE = re.compile(r"\s+")
SPECIAL_RE = re.compile(r"<\|[^|]+\|>")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")
DIGIT_ONLY_RE = re.compile(
    r"^[\d০-৯\s.,/%+-]+(?:টি|জন|টা|টাকা|সাল|সালে|মিনিট|ঘণ্টা|কিমি|মিটার|ফুট|ইঞ্চি|কেজি|বছর)?$"
)
SKIP_COMMON_ENTITIES = {
    "লাল", "নীল", "সবুজ", "হলুদ", "সাদা", "কালো", "কমলা", "গোলাপি", "বাদামি", "বেগুনি", "ধূসর", "আকাশি", "খয়েরি", "খয়েরি",
    "গাঢ় সবুজ", "গাঢ় সবুজ", "গাঢ় নীল", "গাঢ় নীল", "হালকা সবুজ", "হালকা নীল",
    "হ্যাঁ", "না", "বাম", "বাঁ", "ডান", "উপরে", "নিচে", "সামনে", "পেছনে", "মাঝখানে", "পাশে",
    "সকাল", "দুপুর", "বিকেল", "সন্ধ্যা", "রাত", "দিন", "কোনটিই নয়", "কোনোটিই নয়",
    "বাহির", "প্রবেশ", "খোলা", "বন্ধ", "সাবধান", "নির্গমন", "ভিতরে", "বাইরে", "উত্তর", "দক্ষিণ", "পূর্ব", "পশ্চিম",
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


def load_rgb_image(rel_path: str, max_side: int) -> Image.Image:
    with Image.open(DATA_DIR / rel_path) as f:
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


def shift_row_options(row: dict, shift: int) -> dict:
    s = shift % 5
    if s == 0:
        return row
    return {**row, "options_bn": [row["options_bn"][(p + s) % 5] for p in range(5)]}


def unpermute_cyclic_logits(logits_np: np.ndarray, shift: int) -> np.ndarray:
    s = shift % 5
    if s == 0:
        return logits_np
    return logits_np[..., [(j - s) % 5 for j in range(5)]]


def center_logits_np(z: np.ndarray) -> np.ndarray:
    return z - z.mean(axis=-1, keepdims=True)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z_s = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z_s)
    return e / e.sum(axis=-1, keepdims=True)


def prompt_for(row: dict, ocr_text: str = "", rag_context: str = "") -> str:
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, row["options_bn"], strict=True))
    ctx_lines = []
    if ocr_text:
        ctx_lines.append(f"ছবিতে শনাক্তকৃত সম্ভাব্য লেখা (OCR): {ocr_text}")
    if rag_context:
        ctx_lines.append(f"প্রাসঙ্গিক তথ্যকোষ (উইকিপিডিয়া):\n{rag_context}")
    ctx_block = ("\n" + "\n".join(ctx_lines) + "\n") if ctx_lines else "\n"
    user_text = (
        "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "
        "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"প্রশ্ন: {row['question_bn']}"
        f"{ctx_block}"
        f"{options}"
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        f"{user_text.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


# ============================================================
# EXPERT 4: SURGICAL CULTURAL VISUAL-ATTRIBUTE RAG
# ============================================================

class SurgicalVisualRAG:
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
        if len(s) < 3 or len(s) > 45 or s in SKIP_COMMON_ENTITIES or DIGIT_ONLY_RE.match(s):
            return False
        words = s.split()
        if len(words) > 4 or any(s.endswith(e) for e in ACTION_ENDINGS):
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
        matched, seen = [], set()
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


# ============================================================
# EXPERT 2: 2-STAGE CRAFT -> PADDLEOCR-VL-1.6-BANGLA (ROUTED ONLY)
# ============================================================

def run_routed_hybrid_paddle_ocr(rows: list[dict], out_path: Path, max_chars: int = 320) -> dict[str, str]:
    if out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if all(str(r["id"]) in existing for r in rows):
            print(f"[Expert-2 OCR] Reusing cached routed OCR for {len(rows)} rows -> {out_path}", flush=True)
            return existing

    t0 = time.monotonic()
    print(f"\n[Expert-2 Bengali OCR] Stage 1/2: CRAFT detection on {len(rows)} routed test images...", flush=True)
    reader = easyocr.Reader(
        ["bn", "en"], gpu=True,
        model_storage_directory=str(EASY_DIR),
        user_network_directory=str(EASY_DIR / "user_network"),
        download_enabled=False, verbose=False,
    )
    boxes_by_id: dict[str, list[tuple[int, int, int, int]]] = {}
    easy_bn_by_id: dict[str, list[str]] = {}
    total_boxes = 0
    for i, row in enumerate(rows, start=1):
        rid = str(row["id"])
        is_ocr = (row.get("category") == "ocr")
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
            total_boxes += len(boxes_by_id[rid])
            # Also collect high-conf EasyOCR Bangla lines on OCR-category images with detected text
            if is_ocr and top_c:
                res = reader.readtext(arr, detail=1, paragraph=False)
                bn_segs = [norm_bn(t) for _, t, cf in res if len(norm_bn(t)) >= 3 and BN_CHAR_RE.search(t) and float(cf) >= 0.30]
                easy_bn_by_id[rid] = bn_segs
        except Exception as exc:
            print(f"  [WARN] CRAFT error on {rid}: {exc}", flush=True)
            boxes_by_id[rid] = []
        if i % 150 == 0 or i == len(rows):
            print(f"  [CRAFT] {i}/{len(rows)} ({time.monotonic()-t0:.1f}s) | total_crops={total_boxes}", flush=True)

    del reader
    gc.collect()
    torch.cuda.empty_cache()

    t1 = time.monotonic()
    print(f"[Expert-2 Bengali OCR] Stage 2/2: PaddleOCR-VL-1.6-Bangla on {total_boxes} crops...", flush=True)
    processor = AutoProcessor.from_pretrained(str(PADDLE_DIR), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(PADDLE_DIR), local_files_only=True, dtype=torch.bfloat16, use_kernels=False
    ).to("cuda:0").eval()

    ocr_map: dict[str, str] = {}
    crops_done = 0
    for i, row in enumerate(rows, start=1):
        rid = str(row["id"])
        boxes = boxes_by_id.get(rid, [])
        texts, seen = [], set()
        if boxes:
            img = load_rgb_image(row["image"], max_side=1600)
            for cx1, cy1, cx2, cy2 in boxes:
                crop = img.crop((cx1, cy1, cx2, cy2))
                if crop.height < 48:
                    scale = 48.0 / max(1, crop.height)
                    crop = crop.resize((max(16, int(crop.width * scale)), 48), Image.Resampling.BICUBIC)
                elif max(crop.size) > 768:
                    crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
                msgs = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": "OCR:"}]}]
                inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    out = model.generate(**inp, max_new_tokens=48, do_sample=False, use_cache=True)
                txt = norm_bn(SPECIAL_RE.sub(" ", processor.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)).replace("</s>", ""))
                crops_done += 1
                if len(txt) >= 2 and re.search(r"[\w\u0980-\u09FF]", txt) and txt.lower() not in seen:
                    seen.add(txt.lower())
                    texts.append(txt)
        for seg in easy_bn_by_id.get(rid, []):
            if seg.lower() not in seen:
                seen.add(seg.lower())
                texts.append(seg)
        joined = " | ".join(texts)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rsplit(" ", 1)[0]
        ocr_map[rid] = joined
        if i % 150 == 0 or i == len(rows):
            nz = sum(1 for v in ocr_map.values() if v)
            print(f"  [PaddleOCR-VL] {i}/{len(rows)} ({time.monotonic()-t1:.1f}s, {crops_done} crops) | non-empty={nz}/{i}", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    out_path.write_text(json.dumps(ocr_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Expert-2 Bengali OCR] Done in {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)
    return ocr_map


# ============================================================
# QWEN3.5-4B LOADER & IN-PLACE ADAPTER SWAPPER (8 GB VRAM SAFE)
# ============================================================

def load_qwen_with_adapter(adapter_dir: Path):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(str(QWEN_DIR), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head"],
    )
    load_kwargs = dict(
        local_files_only=True,
        quantization_config=quant_cfg,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map={"": 0},
        use_kernels=False,
    )
    try:
        base = AutoModelForImageTextToText.from_pretrained(str(QWEN_DIR), **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        base = AutoModelForImageTextToText.from_pretrained(str(QWEN_DIR), **load_kwargs)
    for param in base.parameters():
        param.requires_grad = False
        if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
            param.data = param.data.to(torch.float32)

    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False).eval()
    opt_toks = [processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    option_ids = torch.tensor([t[0] for t in opt_toks], dtype=torch.long, device="cuda:0")
    return model, processor, option_ids, compute_dtype


def swap_adapter_weights(model, adapter_dir: Path) -> None:
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, state)
    model.eval()


@torch.inference_mode()
def score_single_row(model, processor, row: dict, option_ids: torch.Tensor, max_side: int, compute_dtype, ocr_text: str = "", rag_ctx: str = "") -> np.ndarray:
    prompt = prompt_for(row, ocr_text=ocr_text, rag_context=rag_ctx)
    for side in [max_side, min(672, max_side), 448]:
        try:
            img = load_rgb_image(row["image"], max_side=side)
            batch = processor(text=[prompt], images=[img], padding=True, return_tensors="pt")
            inputs = {k: (v.to("cuda:0", dtype=compute_dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else (v.to("cuda:0") if isinstance(v, torch.Tensor) else v)) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=compute_dtype):
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            return out.logits[0, -1, :].index_select(0, option_ids).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
    return np.zeros(5, dtype=np.float32)


@torch.inference_mode()
def score_rows_tta(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shifts: list[int], tta_temp: float = 1.35, ocr_map: dict | None = None, rag_map: dict | None = None, tag: str = "Eval",
) -> tuple[np.ndarray, float]:
    """Score rows across all requested shifts with Calibrated Probability Cyclic TTA (returns log-probs)."""
    n = len(rows)
    t0 = time.monotonic()
    raw0 = np.zeros((n, 5), dtype=np.float32)
    for i, r in enumerate(rows):
        rid = str(r["id"])
        raw0[i] = score_single_row(
            model, processor, r, option_ids, max_side, compute_dtype,
            ocr_text=(ocr_map.get(rid, "") if ocr_map else ""),
            rag_ctx=(rag_map.get(rid, "") if rag_map else ""),
        )
        if (i + 1) % 100 == 0 or (i + 1) == n:
            el = time.monotonic() - t0
            print(f"  [{tag} shift=0 @ {max_side}px] {i+1}/{n} ({el:.1f}s, {(i+1)/max(el,1e-6):.2f} samp/s)", flush=True)

    c0 = center_logits_np(raw0)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        return c0, time.monotonic() - t0

    accum_p = softmax_np(c0 / tta_temp).astype(np.float64)
    counts = np.ones(n, dtype=np.float64)
    for s in extra:
        ts = time.monotonic()
        for i, r in enumerate(rows):
            rid = str(r["id"])
            sr = shift_row_options(r, s)
            sc = score_single_row(
                model, processor, sr, option_ids, max_side, compute_dtype,
                ocr_text=(ocr_map.get(rid, "") if ocr_map else ""),
                rag_ctx=(rag_map.get(rid, "") if rag_map else ""),
            )
            unp = center_logits_np(unpermute_cyclic_logits(sc, s))
            accum_p[i] += softmax_np(unp / tta_temp)
            counts[i] += 1.0
        print(f"  [{tag} shift={s} @ {max_side}px] {n}/{n} ({time.monotonic()-ts:.1f}s)", flush=True)

    avg_p = np.clip(accum_p / counts[:, None], 1e-7, 1.0)
    return np.log(avg_p).astype(np.float32), time.monotonic() - t0


# ============================================================
# ADAPTIVE UNCERTAINTY ROUTER & OOF EVIDENCE FUSION
# ============================================================

def compute_router_signals(z0: np.ndarray, rows: list[dict], rag_map: dict[str, str]) -> dict[str, np.ndarray]:
    probs = softmax_np(center_logits_np(z0))
    part = np.sort(probs, axis=1)
    conf = part[:, -1]
    margin = part[:, -1] - part[:, -2]
    entropy = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1) / math.log(5.0)
    exp_benefit = np.array([
        (r.get("category") == "ocr") or bool(rag_map.get(str(r["id"]), ""))
        for r in rows
    ], dtype=bool)
    return {"conf": conf, "entropy": entropy, "margin": margin, "benefit": exp_benefit}


def route_mask(sig: dict[str, np.ndarray], tau_c: float, tau_h: float, tau_m: float, benefit_cap: float) -> np.ndarray:
    return (
        (sig["conf"] < tau_c)
        | (sig["entropy"] > tau_h)
        | (sig["margin"] < tau_m)
        | (sig["benefit"] & (sig["conf"] < benefit_cap))
    )


def fit_temp(logits: np.ndarray, labels: np.ndarray) -> float:
    tl = torch.from_numpy(logits.astype(np.float32))
    ty = torch.from_numpy(labels.astype(np.int64))
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.35, 3.0, 107):
        nll = float(F.cross_entropy(tl / float(t), ty).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def fit_fusion_params(z_list: list[np.ndarray], labels: np.ndarray) -> tuple[list[float], list[float]]:
    temps = [fit_temp(z, labels) for z in z_list]
    cal_probs = [softmax_np(z / t) for z, t in zip(z_list, temps)]
    m = len(cal_probs)

    def obj(w):
        w = np.clip(w, 0.0, 1.0)
        w = w / max(w.sum(), 1e-12)
        p = sum(wi * pi for wi, pi in zip(w, cal_probs))
        p = np.clip(p, 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))

    res = minimize(
        obj,
        x0=np.ones(m) / m,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = (w / max(w.sum(), 1e-12)).tolist()
    return temps, w


def apply_fusion(z_list: list[np.ndarray], temps: list[float], weights: list[float]) -> np.ndarray:
    cal_p = [softmax_np(z / t) for z, t in zip(z_list, temps)]
    fused_p = sum(wi * pi for wi, pi in zip(weights, cal_p))
    return np.log(np.clip(fused_p, 1e-7, 1.0)).astype(np.float32)


def eval_metrics(logits: np.ndarray, rows: list[dict], title: str) -> tuple[float, float, dict]:
    labels = np.array([LETTERS.index(r["answer"]) for r in rows], dtype=np.int64)
    preds = logits.argmax(axis=1)
    acc = float((preds == labels).mean())
    nll = float(F.cross_entropy(torch.from_numpy(logits.astype(np.float32)), torch.from_numpy(labels)).item())
    cats = {}
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        idx = [i for i, r in enumerate(rows) if r.get("category") == cat]
        if idx:
            cats[cat] = float((preds[idx] == labels[idx]).mean())
    print(f"  {title:<46} | Acc={acc*100:6.2f}% | NLL={nll:.4f} | "
          f"ocr={cats.get('ocr',0)*100:5.1f}% spa={cats.get('spatial_lr',0)*100:5.1f}% "
          f"flo={cats.get('flora_fauna',0)*100:5.1f}% geo={cats.get('geo_culture',0)*100:5.1f}% "
          f"ppl={cats.get('people',0)*100:5.1f}% gen={cats.get('general',0)*100:5.1f}%", flush=True)
    return acc, nll, cats


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    print("=" * 74)
    print("QWEN3.5-4B-CENTRIC ADAPTIVE MULTI-EXPERT VQA (30% VAL + 30% TEST DRY-RUN)")
    print("LOCAL ARCHITECTURE BENCHMARK — NEVER UPLOAD LOCAL WEIGHTS/CSVs TO KAGGLE")
    print("=" * 74, flush=True)

    # 1. Load 30% Val (298 rows) and build frozen Stratified 30% Test (1,184 rows)
    va_rows = load_jsonl(SPLITS_DIR / "split_30pct_val.jsonl")
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_ocr = json.loads(VAL_OCR_CACHE.read_text(encoding="utf-8"))
    val_rag = json.loads(VAL_RAG_CACHE.read_text(encoding="utf-8"))

    test_split_path = SPLITS_DIR / "split_30pct_test.jsonl"
    if test_split_path.is_file():
        te_rows = load_jsonl(test_split_path)
    else:
        full_test = load_jsonl(DATA_DIR / "test.jsonl")
        for r in full_test:
            r["id"] = str(r["id"])
            r["category"] = tag_category(r)
        target_n = round(len(full_test) * 0.30)  # 1,184 of 3,947
        sss = StratifiedShuffleSplit(n_splits=1, train_size=target_n, random_state=42)
        idx, _ = next(sss.split(full_test, [r["category"] for r in full_test]))
        te_rows = [full_test[int(i)] for i in sorted(idx)]
        save_jsonl(test_split_path, te_rows)
    print(f"Loaded 30% Val: {len(va_rows)} rows | 30% Test: {len(te_rows)} rows ({dict(Counter(r['category'] for r in te_rows))})", flush=True)

    # Precompute Surgical Cultural RAG for 30% Test (~1 second!)
    rag_engine = SurgicalVisualRAG(WIKI_DB_PATH, max_chars=860)
    te_rag = {str(r["id"]): rag_engine.retrieve(r) for r in te_rows}
    rag_engine.close()
    print(f"Computed Surgical Cultural RAG for {len(te_rows)} test rows ({sum(bool(v) for v in te_rag.values())} entity hits).", flush=True)

    # ============================================================
    # PHASE 1: RUN ALL ARCHITECTURE BRANCHES ON 30% VAL (n=298)
    # ============================================================
    print("\n=== PHASE 1: EVALUATING PRIMARY + ALL 4 EXPERT MODULES ON 30% VAL (n=298) ===", flush=True)
    val_z0_p = OUT_DIR / "val_z0_primary.npy"
    val_hr_p = OUT_DIR / "val_z_highres896.npy"
    val_ev_p = OUT_DIR / "val_z_evidence.npy"
    te_z0_p = OUT_DIR / "test30_z0_primary.npy"

    model, processor, option_ids, compute_dtype = load_qwen_with_adapter(ADAPTER_PRIMARY)
    print(f"Loaded Qwen3.5-4B Primary Backbone | VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB", flush=True)

    if val_z0_p.is_file():
        val_z0 = np.load(val_z0_p)
        t_val0 = 0.0
    else:
        val_z0, t_val0 = score_rows_tta(model, processor, va_rows, option_ids, 672, compute_dtype, shifts=[0], tag="Val Primary 672px")
        np.save(val_z0_p, val_z0)

    if val_hr_p.is_file():
        val_z_hr = np.load(val_hr_p)
        t_val_hr = 0.0
    else:
        val_z_hr, t_val_hr = score_rows_tta(model, processor, va_rows, option_ids, 896, compute_dtype, shifts=[0, 2, 4], tag="Val Expert-3 HighRes 896px")
        np.save(val_hr_p, val_z_hr)

    # Also run Primary Backbone (672px, shift=0) on ALL 1,184 30% Test rows right now while Primary adapter is loaded!
    print(f"\n=== PHASE 3A (EARLY): PRIMARY BACKBONE ON 30% TEST ({len(te_rows)} rows @ 672px, shift=0) ===", flush=True)
    if te_z0_p.is_file():
        te_z0 = np.load(te_z0_p)
        t_te0 = 0.0
    else:
        te_z0, t_te0 = score_rows_tta(model, processor, te_rows, option_ids, 672, compute_dtype, shifts=[0], tag="Test30 Primary 672px")
        np.save(te_z0_p, te_z0)

    # Swap in-place to Evidence Specialist adapter for Val Expert 1+2+4
    if val_ev_p.is_file():
        val_z_ev = np.load(val_ev_p)
        t_val_ev = 0.0
    else:
        swap_adapter_weights(model, ADAPTER_EVIDENCE)
        val_z_ev, t_val_ev = score_rows_tta(
            model, processor, va_rows, option_ids, 672, compute_dtype, shifts=[0, 2, 4],
            ocr_map=val_ocr, rag_map=val_rag, tag="Val Expert-1+2+4 Evidence",
        )
        np.save(val_ev_p, val_z_ev)

    vram_phase1 = torch.cuda.max_memory_allocated() / (1024 ** 3)
    # Free Qwen cleanly before Stage 2 CRAFT + PaddleOCR-VL on routed test rows
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    # ============================================================
    # PHASE 2: STRICT 5-FOLD OOF ROUTER + ADAPTIVE EVIDENCE FUSION
    # ============================================================
    print("\n=== PHASE 2: 5-FOLD OOF ADAPTIVE UNCERTAINTY ROUTER & EVIDENCE FUSION (n=298) ===", flush=True)
    eval_metrics(val_z0, va_rows, "1. Primary Backbone Only (672px, shift=0)")
    eval_metrics(val_z_hr, va_rows, "2. Expert-3 Alone (High-Res 896px + TTA)")
    eval_metrics(val_z_ev, va_rows, "3. Expert-1+2+4 Alone (PaddleOCR+RAG+TTA)")

    val_sig = compute_router_signals(val_z0, va_rows, val_rag)
    router_presets = [
        ("Conservative (~35% routed)",  0.76, 0.56, 0.45, 0.84),
        ("Balanced (~50% routed)",      0.86, 0.44, 0.60, 0.92),
        ("High-Recall (~65% routed)",   0.93, 0.32, 0.75, 0.96),
        ("Full Fusion (100% routed)",   1.01, -1.0, 1.01, 1.01),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    oof_results = []
    print("\n--- 5-Fold Out-of-Fold Cross-Validated Operating Points ---")
    for pname, tc, th, tm, bcap in router_presets:
        rmask = route_mask(val_sig, tc, th, tm, bcap)
        oof_logits = np.zeros_like(val_z0)
        for tr_i, va_i in cv_splits:
            t0_fold = fit_temp(val_z0[tr_i], val_labels[tr_i])
            tr_routed = tr_i[rmask[tr_i]]
            if len(tr_routed) < 15:
                tr_routed = tr_i
            temps_f, weights_f = fit_fusion_params(
                [val_z0[tr_routed], val_z_hr[tr_routed], val_z_ev[tr_routed]],
                val_labels[tr_routed],
            )
            # Apply strictly out-of-fold to va_i
            va_direct = va_i[~rmask[va_i]]
            va_routed = va_i[rmask[va_i]]
            if len(va_direct):
                oof_logits[va_direct] = np.log(np.clip(softmax_np(val_z0[va_direct] / t0_fold), 1e-7, 1.0))
            if len(va_routed):
                oof_logits[va_routed] = apply_fusion(
                    [val_z0[va_routed], val_z_hr[va_routed], val_z_ev[va_routed]], temps_f, weights_f
                )

        acc, nll, cats = eval_metrics(oof_logits, va_rows, f"OOF Router: {pname} ({100*rmask.mean():.1f}%)")
        dir_acc = float((oof_logits[~rmask].argmax(1) == val_labels[~rmask]).mean()) if (~rmask).any() else 0.0
        exp_before = float((val_z0[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        exp_after = float((oof_logits[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        print(f"       -> Direct ({(~rmask).sum():3d} rows): {dir_acc*100:.2f}% | "
              f"Routed ({rmask.sum():3d} rows): {exp_before*100:.2f}% -> {exp_after*100:.2f}% (+{(exp_after-exp_before)*100:.2f}%)", flush=True)
        oof_results.append({
            "name": pname, "tau_c": tc, "tau_h": th, "tau_m": tm, "benefit_cap": bcap,
            "routed_pct": round(100.0 * float(rmask.mean()), 2),
            "oof_acc": round(acc * 100.0, 2), "oof_nll": round(nll, 4),
            "direct_n": int((~rmask).sum()), "direct_acc": round(dir_acc * 100.0, 2),
            "routed_n": int(rmask.sum()), "routed_before_acc": round(exp_before * 100.0, 2),
            "routed_after_acc": round(exp_after * 100.0, 2),
            "cats": {k: round(v * 100.0, 2) for k, v in cats.items()},
        })

    # Select best true adaptive-routing operating point (routed_pct < 75%) by (oof_acc, -oof_nll)
    adaptive_cands = [r for r in oof_results if r["routed_pct"] < 75.0]
    chosen = max(adaptive_cands, key=lambda r: (r["oof_acc"], -r["oof_nll"]))
    chosen_mask = route_mask(val_sig, chosen["tau_c"], chosen["tau_h"], chosen["tau_m"], chosen["benefit_cap"])

    # Fit final calibrated parameters on all 298 val rows for the test dry-run
    t0_final = fit_temp(val_z0, val_labels)
    final_temps, final_weights = fit_fusion_params(
        [val_z0[chosen_mask], val_z_hr[chosen_mask], val_z_ev[chosen_mask]],
        val_labels[chosen_mask],
    )
    router_cfg = {
        "selected_preset": chosen,
        "all_oof_operating_points": oof_results,
        "direct_temp": round(t0_final, 4),
        "fusion_temps": [round(x, 4) for x in final_temps],
        "fusion_weights": {
            "primary_672": round(final_weights[0], 4),
            "highres_896_tta": round(final_weights[1], 4),
            "evidence_paddleocr_rag_tta": round(final_weights[2], 4),
        },
        "peak_vram_phase1_gb": round(vram_phase1, 2),
    }
    (OUT_DIR / "router_fusion_config.json").write_text(json.dumps(router_cfg, indent=2), encoding="utf-8")
    print(f"\nSELECTED ADAPTIVE ROUTER: {chosen['name']} (OOF Acc={chosen['oof_acc']:.2f}%, NLL={chosen['oof_nll']:.4f}, Routed={chosen['routed_pct']:.1f}%)")
    print(f"Fitted Fusion Weights: {router_cfg['fusion_weights']} | Temps: {router_cfg['fusion_temps']}", flush=True)

    # ============================================================
    # PHASE 3B-E: TRUE ROUTED END-TO-END 30% TEST DRY-RUN (1,184 ROWS)
    # ============================================================
    te_sig = compute_router_signals(te_z0, te_rows, te_rag)
    te_rmask = route_mask(te_sig, chosen["tau_c"], chosen["tau_h"], chosen["tau_m"], chosen["benefit_cap"])
    routed_idx = np.where(te_rmask)[0].tolist()
    direct_idx = np.where(~te_rmask)[0].tolist()
    routed_rows = [te_rows[i] for i in routed_idx]

    print(f"\n=== PHASE 3B: ADAPTIVE ROUTER ON 30% TEST ({len(te_rows)} rows) ===", flush=True)
    print(f"  Direct Answer (fast path): {len(direct_idx):4d} ({100*len(direct_idx)/len(te_rows):.1f}%)")
    print(f"  Expert Pathway (routed)  : {len(routed_idx):4d} ({100*len(routed_idx)/len(te_rows):.1f}%)")
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        c_all = [i for i, r in enumerate(te_rows) if r["category"] == cat]
        if c_all:
            c_rt = sum(bool(te_rmask[i]) for i in c_all)
            print(f"    {cat:<12}: routed {c_rt:3d}/{len(c_all):3d} ({100*c_rt/len(c_all):5.1f}%)")

    # Stage 3C: Run Expert-2 (2-Stage CRAFT -> PaddleOCR-VL-1.6-Bangla) ONLY on routed test rows!
    t_ocr0 = time.monotonic()
    te_routed_ocr = run_routed_hybrid_paddle_ocr(routed_rows, OUT_DIR / "test30_routed_paddle_ocr.json")
    t_te_ocr = time.monotonic() - t_ocr0

    # Stage 3D: Reload Qwen3.5-4B once -> Run Expert-3 (896px TTA) + Expert-1+2+4 (Evidence TTA) ONLY on routed rows!
    model, processor, option_ids, compute_dtype = load_qwen_with_adapter(ADAPTER_PRIMARY)
    te_hr_routed, t_te_hr = score_rows_tta(
        model, processor, routed_rows, option_ids, 896, compute_dtype, shifts=[0, 2, 4], tag="Test30 Routed HighRes 896px"
    )
    swap_adapter_weights(model, ADAPTER_EVIDENCE)
    te_ev_routed, t_te_ev = score_rows_tta(
        model, processor, routed_rows, option_ids, 672, compute_dtype, shifts=[0, 2, 4],
        ocr_map=te_routed_ocr, rag_map=te_rag, tag="Test30 Routed Evidence",
    )
    vram_peak = max(vram_phase1, torch.cuda.max_memory_allocated() / (1024 ** 3))
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3E: Adaptive Evidence Fusion + Final Constrained A-E Selection
    te_final_logits = np.zeros_like(te_z0)
    if direct_idx:
        te_final_logits[direct_idx] = np.log(np.clip(softmax_np(te_z0[direct_idx] / t0_final), 1e-7, 1.0))
    if routed_idx:
        te_final_logits[routed_idx] = apply_fusion(
            [te_z0[routed_idx], te_hr_routed, te_ev_routed], final_temps, final_weights
        )

    primary_preds = te_z0.argmax(axis=1)
    final_preds = te_final_logits.argmax(axis=1)
    flips = int((primary_preds != final_preds).sum())
    dist = Counter(LETTERS[int(p)] for p in final_preds)

    csv_path = OUT_DIR / "test_30pct_preview.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r, p in zip(te_rows, final_preds):
            w.writerow([r["id"], LETTERS[int(p)]])

    total_min = (time.monotonic() - t_all) / 60.0
    test_min = (t_te0 + t_te_ocr + t_te_hr + t_te_ev) / 60.0
    diag = {
        "test_rows": len(te_rows),
        "direct_rows": len(direct_idx),
        "routed_rows": len(routed_idx),
        "routed_pct": round(100.0 * len(routed_idx) / len(te_rows), 2),
        "predictions_refined_by_experts": flips,
        "refined_pct_of_routed": round(100.0 * flips / max(1, len(routed_idx)), 2),
        "pred_distribution": {c: dist.get(c, 0) for c in LETTERS},
        "pred_distribution_pct": {c: round(100.0 * dist.get(c, 0) / len(te_rows), 2) for c in LETTERS},
        "timings_min": {
            "test_primary_672": round(t_te0 / 60.0, 2),
            "test_routed_paddleocr": round(t_te_ocr / 60.0, 2),
            "test_routed_highres896_tta": round(t_te_hr / 60.0, 2),
            "test_routed_evidence_tta": round(t_te_ev / 60.0, 2),
            "test_total_end_to_end": round(test_min, 2),
            "script_total": round(total_min, 2),
        },
        "peak_vram_gb": round(vram_peak, 2),
        "preview_csv": str(csv_path),
    }
    (OUT_DIR / "test_30pct_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"ALL DONE in {total_min:.2f} min | Peak VRAM = {vram_peak:.2f} / 8.00 GB")
    print(f"30% Test End-to-End ({len(te_rows)} rows): {test_min:.2f} min | Routed={diag['routed_pct']}% | Refined={flips} predictions")
    print(f"30% Test A-E dist: {diag['pred_distribution_pct']}")
    print(f"Saved local preview -> {csv_path}")
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
