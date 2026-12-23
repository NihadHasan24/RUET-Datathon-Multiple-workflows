"""
Upgraded 3-Source Offline Multimodal RAG v3 Engine (Local Windows RTX 5060 Ti 8GB-Safe)
=======================================================================================
Combines THREE 100% offline local knowledge sources into one unified cache reused across
EVERY trained session model:

  Source 1 — Multimodal Cultural Visual KB (`local_lab/multimodal_kb_v2`):
             10,576 leakage-filtered images / 6,222 Bangladeshi entities from
             CulturalGround-BD + ShilpoBangla, queried via DINOv2-Large + SigLIP-2-SO400M
             FAISS (Global + Option-Constrained Visual Entity Matching).

  Source 2 — Leakage-Free In-Domain `train.jsonl` Visual+Text Reference Bank:
             Encodes competition train images ONCE with DINOv2-Large + SigLIP-2-SO400M
             (for Val-596: strictly ONLY the 2,380 Fold-0 train rows + SHA-256 exclusion;
              for Test-3947: all 2,976 train.jsonl rows).
             Surfaces high-precision visual precedents AND calibrated option-aligned
             visual k-NN support logits (`z_train_knn_v3.npy`).

  Source 3 — Upgraded Surgical Cultural Bangla Wikipedia v3 (`bnwiki_hybrid_fts5.db`):
             142,629 Bangla Wikipedia articles with:
               - Exact + canonical Bangla title lookup + suffix stripping
               - River/entity suffix probes (+ নদী/নদ/জেলা/মাছ/পাখি/ফুল/ফল/গাছ/ভাস্কর্য)
               - SQLite FTS5 Latin scientific-name resolution (e.g. Borassus flabellifer -> তাল)
               - Wikidata Bangla description fallback from `entity_kb.db`
               - Noise-filtered, question-intent-aware fact extraction (removes off-topic
                 medical/childcare sentences and prioritizes geographic/architectural/biological
                 sentences matching the question!)

  Bonus    — SigLIP-2 Bilingual Option Image-to-Text (`z_siglip_i2t_v3.npy`):
             Computes 5-way zero-shot bilingual Image-to-Text alignment logits for every row.

Outputs (saved ONCE in d:/Ruet/local_lab/cache/ and reused by every trained session):
  - rag_v3_val596.json            / rag_v3_test_full.json
  - val_z_visrag_v3.npy           / test_z_visrag_v3.npy
  - val_z_train_knn_v3.npy        / test_z_train_knn_v3.npy
  - val_z_siglip_i2t_v3.npy       / test_z_siglip_i2t_v3.npy
  - rag_v3_val596_stats.json      / rag_v3_test_full_stats.json

Usage:
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_offline_rag_v3.py --split val
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_offline_rag_v3.py --split test
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/upgrade_offline_rag_v3.py --split val --limit 25  # smoke
"""

import argparse
import gc
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel, AutoProcessor
import transformers.modeling_utils as _tmu

_tmu.caching_allocator_warmup = lambda *a, **kw: None

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
KB_DIR = LAB_DIR / "multimodal_kb_v2"
MODELS_DIR = LAB_DIR / "models"
DINO_DIR = MODELS_DIR / "dinov2-large"
SIGLIP_DIR = MODELS_DIR / "siglip2-so400m-patch14-384"
WIKI_DB_PATH = CACHE_DIR / "bnwiki_hybrid_fts5.db"

TRAIN_ALL_PATH = DATA_DIR / "train.jsonl"
TRAIN_FOLD0_PATH = SPLITS_DIR / "split_100pct_train.jsonl"
VAL_596_PATH = SPLITS_DIR / "split_100pct_val.jsonl"
TEST_JSONL_PATH = DATA_DIR / "test.jsonl"

LETTERS = "ABCDE"
WS_RE = re.compile(r"\s+")
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")
LATIN_PAREN_RE = re.compile(r"\(([A-Za-z][A-Za-z\s.\-]{3,50})\)")
LATIN_ONLY_RE = re.compile(r"^[A-Za-z][A-Za-z\s.\-]{3,60}$")
DIGIT_ONLY_RE = re.compile(
    r"^[\d০-৯\s.,/%+-]+(?:টি|জন|টা|টাকা|সাল|সালে|মিনিট|ঘণ্টা|কিমি|মিটার|ফুট|ইঞ্চি|কেজি|বছর)?$"
)

CATEGORY_PATTERNS = [
    ("ocr",         re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")),
    ("spatial_lr",  re.compile(r"বাম|বাঁ|ডান|বামপাশ|ডানপাশ|বামদিক|ডানদিক|বাঁয়ে|বাঁয়ে|ডানে|মাঝখানে|সামনের সারি|পেছনের সারি")),
    ("geo_culture", re.compile(r"জেলা|বিভাগ|উপজেলা|ঝরনা|জলপ্রপাত|নদী|পাহাড়|পাহাড়|স্মৃতিসৌধ|ভাস্কর্য|মন্দির|মসজিদ|প্রাসাদ|দুর্গ|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়|উৎসব|ধর্মীয়|ধর্মীয়|মুক্তিযুদ্ধ|জাতীয়|জাতীয়|ঐতিহ্য|ইতিহাস")),
    ("people",      re.compile(r"অভিনেতা|অভিনেত্রী|গায়ক|গায়ক|শিল্পী|কবি|লেখক|বিজ্ঞানী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|ব্যক্তিটি কে|ইনি কে|চিত্রশিল্পী|বীরশ্রেষ্ঠ|সংগীতশিল্পী")),
    ("flora_fauna", re.compile(r"পাখি|মাছ|গাছ|ফুল|ফল|শাক|সবজি|ফসল|পিঠা|মিষ্টি|খাবার|জাল|নৌকা|প্রাণী|সাপ|উদ্ভিদ|বৈজ্ঞানিক নাম")),
]

INDIRECT_Q_RE = re.compile(
    r"কোন জেলা|কোন বিভাগ|কোন উপজেলা|কোন নদীর তীরে|উৎপাদন|বিখ্যাত|স্থপতি|প্রতিষ্ঠাতা|"
    r"কোন সাল|কোন দেশে|জাতীয় পতাকা|জাতীয় পতাকা|সাইনবোর্ড|লেখা|ব্যানার|বাম|ডান|কয়টি|কয়টি|কতটি"
)
DIRECT_VISUAL_Q_RE = re.compile(
    r"ব্যক্তিটি কে|ইনি কে|সংগীতশিল্পী কে|অভিনেতা|অভিনেত্রী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|কবি কে|"
    r"ভাস্কর্যটি|মসজিদটি|মন্দিরটি|প্রাসাদটি|দুর্গটি|স্মৃতিসৌধ|স্থাপনাটি|ভবনটি|সেতুটি|জলপ্রপাত|ঝরনা|"
    r"বাদ্যযন্ত্র|নৌকা|পিঠা|মিষ্টি|শাড়ি|শাড়ি|পোশাক|পাখি|মাছ|ফুল|ফল|গাছ|প্রাণী|এটি কী|এটি কোন"
)

# Noise filter for off-topic medical/recipe/citation fragments inside Wiki visual_facts
FACT_NOISE_RE = re.compile(
    r"জন্মের পর|মায়ের বুকে|স্তন্যপান|গর্ভবতী|চিকিৎসকের পরামর্শ|পার্শ্বপ্রতিক্রিয়া|"
    r"ক্যান্সার প্রতিরোধ|ডায়াবেটিস|কোলেস্টেরল|রোগ প্রতিরোধ ক্ষমতা|তথ্যসূত্র|বহিঃসংযোগ"
)
GEO_Q_RE = re.compile(r"জেলা|বিভাগ|উপজেলা|অবস্থিত|নদী|তীরে|পাহাড়|পাহাড়|ঝরনা|জলপ্রপাত|স্থপতি|প্রতিষ্ঠাতা|সাল|নির্মিত")
GEO_FACT_RE = re.compile(r"অবস্থিত|জেলা|বিভাগ|উপজেলা|নদী|তীরে|স্থপতি|প্রতিষ্ঠাতা|নির্মাণ|নির্মিত|শতাব্দী|সালে")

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
    " জেলা", " বিভাগ", " উপজেলা", " শহর", " নগরী", " নদী", " নদ", " বিল", " হাওর", " পাহাড়", " পাহাড়",
    " ফুল", " ফল", " মাছ", " শাক", " গাছ", " পাখি", " সাপ", " পিঠা", " মিষ্টি", " খাবার",
    " মসজিদ", " মন্দির", " প্রাসাদ", " দুর্গ", " সেতু", " উৎসব", " ভাস্কর্য",
)
RIVER_ENTITY_PROBES = (" নদী", " নদ", " জেলা", " মাছ", " পাখি", " ফুল", " ফল", " গাছ", " ভাস্কর্য")
TRAILING_INFLECTIONS = ("গুলোর", "গুলি", "গুলো", "টির", "টার", "টি", "টা", "দের", "এর", "কে", "তে")


def norm_bn(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(s or ""))).strip()


def canon_bn(s: str) -> str:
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


def tag_category(row: dict) -> str:
    if row.get("category"):
        return str(row["category"])
    text = norm_bn(row.get("question_bn", "")) + " " + " ".join(norm_bn(o) for o in row.get("options_bn", []))
    for name, pat in CATEGORY_PATTERNS:
        if pat.search(text):
            return name
    return "general"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        if "category" not in r:
            r["category"] = tag_category(r)
    return rows


def file_sha256(rel_path: str) -> str:
    p = DATA_DIR / rel_path
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def load_rgb_safe(rel_path: str, max_side: int = 512) -> Image.Image:
    p = DATA_DIR / rel_path
    with Image.open(p) as f:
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


def center_logits_np(z: np.ndarray) -> np.ndarray:
    return z - z.mean(axis=-1, keepdims=True)


def clip_text(s: str, lim: int) -> str:
    s = norm_bn(s)
    if len(s) <= lim:
        return s
    cut = s[:lim].rsplit(" ", 1)[0]
    return cut if len(cut) >= int(lim * 0.6) else s[:lim]


def clean_visual_facts(vf: str, is_geo_q: bool = False) -> str:
    """Remove noisy medical/citation sentences and prioritize question-relevant facts."""
    if not vf:
        return ""
    sents = [norm_bn(s) for s in re.split(r"(?<=।)\s+", vf) if norm_bn(s)]
    kept = [s for s in sents if not FACT_NOISE_RE.search(s) and len(s) >= 16]
    if not kept:
        return ""
    if is_geo_q:
        kept.sort(key=lambda s: (0 if GEO_FACT_RE.search(s) else 1))
    return " ".join(kept)


@torch.inference_mode()
def encode_images_dino(rows: list[dict], batch_size: int = 32, desc: str = "DINOv2") -> np.ndarray:
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    proc = AutoImageProcessor.from_pretrained(str(DINO_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(DINO_DIR), local_files_only=True, dtype=dtype).to(device).eval()

    vecs = []
    n = len(rows)
    for i in range(0, n, batch_size):
        imgs = [load_rgb_safe(r["image"], max_side=512) for r in rows[i : i + batch_size]]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
            v = model(**inp).last_hidden_state[:, 0, :].float()
        vecs.append(F.normalize(v, dim=-1).cpu().numpy())
        done = min(n, i + batch_size)
        if done % 640 == 0 or done == n:
            print(f"  [{desc}] {done:,}/{n:,} ({time.monotonic()-t0:.1f}s)", flush=True)

    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(vecs, axis=0).astype(np.float32)


@torch.inference_mode()
def encode_images_and_options_siglip2(
    rows: list[dict],
    option_texts_per_row: list[list[str]] | None = None,
    batch_size: int = 32,
    desc: str = "SigLIP-2",
) -> tuple[np.ndarray, np.ndarray | None]:
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    proc = AutoProcessor.from_pretrained(str(SIGLIP_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(SIGLIP_DIR), local_files_only=True, dtype=dtype).to(device).eval()

    img_vecs = []
    n = len(rows)
    for i in range(0, n, batch_size):
        imgs = [load_rgb_safe(r["image"], max_side=512) for r in rows[i : i + batch_size]]
        inp = proc(images=imgs, return_tensors="pt")
        inp = {k: v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
            feat = model.get_image_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat.float()
        img_vecs.append(F.normalize(feat, dim=-1).cpu().numpy())
        done = min(n, i + batch_size)
        if done % 640 == 0 or done == n:
            print(f"  [{desc} img] {done:,}/{n:,} ({time.monotonic()-t0:.1f}s)", flush=True)
    q_img = np.concatenate(img_vecs, axis=0).astype(np.float32)

    i2t_scores = None
    if option_texts_per_row is not None:
        uniq_texts = sorted({t for sub in option_texts_per_row for t in sub})
        t_to_idx = {t: idx for idx, t in enumerate(uniq_texts)}
        txt_vecs = []
        for i in range(0, len(uniq_texts), 128):
            chunk = uniq_texts[i : i + 128]
            inp = proc(text=chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                feat = model.get_text_features(**inp)
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output
                feat = feat.float()
            txt_vecs.append(F.normalize(feat, dim=-1).cpu().numpy())
        all_t = np.concatenate(txt_vecs, axis=0).astype(np.float32)

        i2t_scores = np.zeros((n, 5), dtype=np.float32)
        for i in range(n):
            t_idxs = [t_to_idx[t] for t in option_texts_per_row[i]]
            i2t_scores[i] = (all_t[t_idxs] @ q_img[i]).astype(np.float32)

    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return q_img, i2t_scores


def ensure_train_ref_embeddings(train_rows: list[dict], tag: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build or reuse cached DINOv2-Large + SigLIP-2 embeddings and SHA-256 hashes for the train reference bank."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dino_p = CACHE_DIR / f"train_ref_{tag}_dino_v3.npy"
    sig_p = CACHE_DIR / f"train_ref_{tag}_siglip_v3.npy"
    sha_p = CACHE_DIR / f"train_ref_{tag}_sha_v3.json"

    if dino_p.is_file() and sig_p.is_file() and sha_p.is_file():
        d_arr = np.load(dino_p)
        s_arr = np.load(sig_p)
        shas = json.loads(sha_p.read_text(encoding="utf-8"))
        if len(d_arr) == len(train_rows) and len(s_arr) == len(train_rows) and len(shas) == len(train_rows):
            print(f"[Train-Bank] Reusing cached {tag} embeddings ({len(train_rows):,} rows)", flush=True)
            return d_arr.astype(np.float32), s_arr.astype(np.float32), shas

    print(f"[Train-Bank] Encoding {len(train_rows):,} reference train images ({tag}) with DINOv2 + SigLIP-2...", flush=True)
    d_arr = encode_images_dino(train_rows, batch_size=32, desc=f"TrainBank-{tag}-DINO")
    s_arr, _ = encode_images_and_options_siglip2(train_rows, option_texts_per_row=None, batch_size=32, desc=f"TrainBank-{tag}-SigLIP2")
    shas = [file_sha256(r["image"]) for r in train_rows]

    np.save(dino_p, d_arr.astype(np.float16))
    np.save(sig_p, s_arr.astype(np.float16))
    sha_p.write_text(json.dumps(shas), encoding="utf-8")
    return d_arr.astype(np.float32), s_arr.astype(np.float32), shas


class OfflineMultimodalRAGv3:
    """
    Unified 3-Source Offline RAG Engine:
      1. CulturalGround-BD + ShilpoBangla Visual Entity KB (FAISS DINOv2 + SigLIP-2)
      2. Leakage-Free In-Domain `train.jsonl` Visual+Text Reference Bank (FAISS DINOv2 + SigLIP-2)
      3. Noise-Filtered, Intent-Aware Surgical Cultural Bangla Wikipedia v3 (SQLite FTS5)
    """

    def __init__(
        self,
        kb_dir: Path,
        wiki_db_path: Path,
        train_rows: list[dict],
        train_dino: np.ndarray,
        train_siglip: np.ndarray,
        train_shas: list[str],
        max_chars: int = 980,
    ):
        self.max_chars = max_chars
        self.kb_available = (kb_dir / "dino_index.faiss").is_file() and (kb_dir / "entity_kb.db").is_file()

        # --- Source 1: CulturalGround-BD + ShilpoBangla Visual KB ---
        self.img_meta: list[dict] = []
        self.ekey_to_img_idxs: dict[str, list[int]] = defaultdict(list)
        self.name_to_ekeys: dict[str, set[str]] = defaultdict(set)
        self.canon_to_ekeys: dict[str, set[str]] = defaultdict(set)
        self.ekey_info: dict[str, dict] = {}
        self.kb_conn = None

        if self.kb_available:
            self.dino_index = faiss.read_index(str(kb_dir / "dino_index.faiss"))
            self.siglip_index = faiss.read_index(str(kb_dir / "siglip_index.faiss"))
            self.dino_emb = np.load(kb_dir / "dino_emb_fp16.npy").astype(np.float32)
            self.siglip_emb = np.load(kb_dir / "siglip_emb_fp16.npy").astype(np.float32)
            self.kb_conn = sqlite3.connect(
                f"{(kb_dir / 'entity_kb.db').resolve().as_uri()}?mode=ro&immutable=1", uri=True
            )
            for row in self.kb_conn.execute(
                "SELECT img_idx, source, entity_key, qid, bn_name, en_name, aliases, desc_bn, desc_en, instance_of "
                "FROM kb_images ORDER BY img_idx"
            ):
                rec = {
                    "img_idx": row[0], "source": row[1], "entity_key": row[2], "qid": row[3],
                    "bn_name": row[4] or "", "en_name": row[5] or "", "aliases": row[6] or "",
                    "desc_bn": row[7] or "", "desc_en": row[8] or "", "instance_of": row[9] or "",
                }
                self.img_meta.append(rec)
                ek = rec["entity_key"]
                self.ekey_to_img_idxs[ek].append(rec["img_idx"])
                names = [rec["bn_name"], rec["en_name"]]
                if rec["aliases"]:
                    names.extend([a.strip() for a in rec["aliases"].split("|") if a.strip()])
                for nm in names:
                    nl = norm_bn(nm).lower()
                    if len(nl) >= 2:
                        self.name_to_ekeys[nl].add(ek)
                        ck = canon_bn(nl)
                        if len(ck) >= 2:
                            self.canon_to_ekeys[ck].add(ek)

            for row in self.kb_conn.execute(
                "SELECT entity_key, bn_name, en_name, desc_bn, desc_en, instance_of FROM kb_entities"
            ):
                self.ekey_info[row[0]] = {
                    "bn_name": row[1] or "", "en_name": row[2] or "",
                    "desc_bn": row[3] or "", "desc_en": row[4] or "", "instance_of": row[5] or "",
                }

        # --- Source 2: In-Domain `train.jsonl` Reference Bank ---
        self.train_rows = train_rows
        self.train_dino = train_dino.astype(np.float32)
        self.train_siglip = train_siglip.astype(np.float32)
        self.train_shas = train_shas
        # Pre-compute fused index (0.55 DINO + 0.45 SigLIP)
        fused_tr = np.hstack([np.sqrt(0.55) * self.train_dino, np.sqrt(0.45) * self.train_siglip]).astype(np.float32)
        fused_tr /= np.maximum(np.linalg.norm(fused_tr, axis=1, keepdims=True), 1e-12)
        self.train_fused_index = faiss.IndexFlatIP(fused_tr.shape[1])
        self.train_fused_index.add(fused_tr)
        # Pre-compute canonical answer strings for train bank
        self.train_ans_text: list[str] = []
        self.train_ans_canon: list[str] = []
        for tr in self.train_rows:
            ans_idx = LETTERS.index(tr["answer"]) if tr.get("answer") in LETTERS else 0
            atxt = norm_bn(tr["options_bn"][ans_idx])
            self.train_ans_text.append(atxt)
            self.train_ans_canon.append(canon_bn(atxt))

        # --- Source 3: Bangla Wikipedia SQLite FTS5 ---
        self.wiki_conn = sqlite3.connect(
            f"{wiki_db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True
        )
        self._exact_id: dict[str, int] = {}
        self._canon_id: dict[str, int] = {}
        for doc_id, title_norm in self.wiki_conn.execute("SELECT doc_id, title_norm FROM articles"):
            if title_norm not in self._exact_id:
                self._exact_id[title_norm] = doc_id
            ck = canon_bn(title_norm)
            if ck and ck not in self._canon_id:
                self._canon_id[ck] = doc_id
        self._wiki_cache: dict[str, tuple[str, str, str] | None] = {}

    def close(self) -> None:
        if self.kb_conn is not None:
            self.kb_conn.close()
        self.wiki_conn.close()

    def _is_entity_option(self, opt: str) -> bool:
        s = norm_bn(opt).strip(" '\"‘’“”।?!,;:()")
        if not s or len(s) < 2 or len(s) > 58:
            return False
        if s in SKIP_COMMON_ENTITIES or canon_bn(s) in SKIP_COMMON_ENTITIES:
            return False
        if DIGIT_ONLY_RE.match(s):
            return False
        words = s.split()
        if len(words) > 6:
            return False
        if any(s.endswith(end) for end in ACTION_ENDINGS):
            return False
        return True

    def _option_candidates(self, opt: str) -> list[str]:
        raw = norm_bn(opt).strip(" '\"‘’“”।?!,;:()")
        cands = [raw]
        m_lat = LATIN_PAREN_RE.search(raw)
        if m_lat:
            cands.append(m_lat.group(1).strip())
            before = raw.split("(")[0].strip()
            if len(before) >= 2:
                cands.append(before)
        for suf in TRAILING_NOUN_SUFFIXES:
            if raw.endswith(suf) and len(raw) - len(suf) >= 2:
                cands.append(raw[: -len(suf)].strip())
        for inf in TRAILING_INFLECTIONS:
            if raw.endswith(inf) and len(raw) - len(inf) >= 3:
                cands.append(raw[: -len(inf)].strip())
        if len(raw.split()) <= 2 and not LATIN_ONLY_RE.match(raw):
            for probe in RIVER_ENTITY_PROBES:
                cands.append(raw + probe)
        # Preserve order, deduplicate
        seen, out = set(), []
        for c in cands:
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def _wiki_fetch_by_id(self, doc_id: int) -> tuple[str, str, str] | None:
        row = self.wiki_conn.execute(
            "SELECT title, lead, visual_facts FROM articles WHERE doc_id = ?", (int(doc_id),)
        ).fetchone()
        return (row[0], row[1], row[2]) if row else None

    def lookup_wiki_v3(self, opt: str) -> tuple[str, str, str] | None:
        key = norm_bn(opt)
        if key in self._wiki_cache:
            return self._wiki_cache[key]

        raw = key.strip(" '\"‘’“”।?!,;:()")
        hit = None

        # 1. Exact & canonical title lookup across stripped + suffix-probed variants
        for cand in self._option_candidates(raw):
            c_low = cand.lower()
            doc_id = self._exact_id.get(c_low)
            if doc_id is None:
                ck = canon_bn(cand)
                if len(ck) >= 3:
                    doc_id = self._canon_id.get(ck)
            if doc_id is not None:
                hit = self._wiki_fetch_by_id(doc_id)
                if hit:
                    break

        # 2. SQLite FTS5 Latin scientific-name resolution (e.g. "Borassus flabellifer" -> "তাল")
        if hit is None:
            lat_match = LATIN_PAREN_RE.search(raw)
            lat_str = lat_match.group(1).strip() if lat_match else (raw if LATIN_ONLY_RE.match(raw) else "")
            if lat_str and len(lat_str) >= 5:
                toks = [t for t in re.findall(r"[A-Za-z]{3,}", lat_str)][:2]
                if toks:
                    fts_q = " AND ".join(f'"{t}"' for t in toks)
                    try:
                        row = self.wiki_conn.execute(
                            "SELECT a.title, a.lead, a.visual_facts FROM articles_fts f "
                            "JOIN articles a ON a.doc_id = f.rowid "
                            "WHERE articles_fts MATCH ? LIMIT 1",
                            (fts_q,),
                        ).fetchone()
                        if row:
                            hit = (row[0], row[1], row[2])
                    except Exception:
                        pass

        self._wiki_cache[key] = hit
        return hit

    def resolve_option_to_img_idxs(self, opt: str) -> tuple[list[int], dict | None]:
        if not self.kb_available:
            return [], None
        raw_s = norm_bn(opt)
        has_lat = bool(LATIN_PAREN_RE.search(raw_s) or LATIN_ONLY_RE.match(raw_s))
        if not self._is_entity_option(opt) and not has_lat:
            return [], None
        ekeys: list[str] = []
        for c in self._option_candidates(opt):
            cl = c.lower()
            if cl in self.name_to_ekeys:
                ekeys.extend(sorted(self.name_to_ekeys[cl]))
                break
        if not ekeys:
            for c in self._option_candidates(opt):
                ck = canon_bn(c)
                if len(ck) >= 4 and ck in self.canon_to_ekeys:
                    ekeys.extend(sorted(self.canon_to_ekeys[ck]))
                    break

        idxs = []
        seen_idx = set()
        best_info = None
        for ek in ekeys[:3]:
            if best_info is None and ek in self.ekey_info:
                best_info = self.ekey_info[ek]
            for idx in self.ekey_to_img_idxs.get(ek, []):
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    idxs.append(idx)
        return idxs[:8], best_info

    def enrich_option_for_siglip_text(self, opt: str) -> str:
        raw = norm_bn(opt)
        _, info = self.resolve_option_to_img_idxs(raw)
        if info and info.get("en_name"):
            en = info["en_name"]
            desc = info.get("desc_en") or info.get("instance_of") or ""
            return f"A photo of {en} ({raw}), {desc}"[:140]
        hit = self.lookup_wiki_v3(raw)
        if hit:
            return f"{hit[0]}: {hit[1][:90]}"
        return f"A photo of {raw} in Bangladesh"

    def retrieve_row(
        self,
        row: dict,
        q_dino: np.ndarray,
        q_siglip: np.ndarray,
        q_sha: str = "",
    ) -> dict:
        cat = row.get("category", "general")
        q_bn = norm_bn(row.get("question_bn", ""))
        is_geo_q = bool(GEO_Q_RE.search(q_bn))
        is_direct_visual_q = bool(DIRECT_VISUAL_Q_RE.search(q_bn)) and not bool(INDIRECT_Q_RE.search(q_bn))

        # ------------------------------------------------------------------
        # SOURCE 1: CulturalGround-BD + ShilpoBangla Visual Entity KB
        # ------------------------------------------------------------------
        v_logits = np.zeros(5, dtype=np.float32)
        kb_covered = 0
        kb_gate_fired = False
        vis_hint = ""
        opt_infos: list[dict | None] = [None] * 5

        if self.kb_available:
            d_scores, d_idxs = self.dino_index.search(q_dino[None, :], 12)
            s_scores, s_idxs = self.siglip_index.search(q_siglip[None, :], 12)
            global_dino_med = float(np.median(d_scores[0]))
            global_sig_med = float(np.median(s_scores[0]))

            ent_global = defaultdict(lambda: {"dino": 0.0, "sig": 0.0, "meta": None})
            for sc, idx in zip(d_scores[0], d_idxs[0]):
                if idx < 0:
                    continue
                m = self.img_meta[int(idx)]
                ek = m["entity_key"]
                ent_global[ek]["dino"] = max(ent_global[ek]["dino"], float(sc))
                ent_global[ek]["meta"] = m
            for sc, idx in zip(s_scores[0], s_idxs[0]):
                if idx < 0:
                    continue
                m = self.img_meta[int(idx)]
                ek = m["entity_key"]
                ent_global[ek]["sig"] = max(ent_global[ek]["sig"], float(sc))
                if ent_global[ek]["meta"] is None:
                    ent_global[ek]["meta"] = m

            opt_dino = np.full(5, np.nan, dtype=np.float32)
            opt_sig = np.full(5, np.nan, dtype=np.float32)
            for k, opt in enumerate(row["options_bn"]):
                idxs, info = self.resolve_option_to_img_idxs(opt)
                opt_infos[k] = info
                if is_direct_visual_q and idxs:
                    kb_covered += 1
                    d_sub = self.dino_emb[idxs] @ q_dino
                    s_sub = self.siglip_emb[idxs] @ q_siglip
                    opt_dino[k] = float(np.sort(d_sub)[-min(2, len(d_sub)):].mean())
                    opt_sig[k] = float(np.sort(s_sub)[-min(2, len(s_sub)):].mean())

            if is_direct_visual_q and kb_covered >= 2:
                d_base = float(np.nanmedian(opt_dino))
                s_base = float(np.nanmedian(opt_sig))
                d_fill = np.where(np.isnan(opt_dino), min(d_base, global_dino_med * 0.85), opt_dino)
                s_fill = np.where(np.isnan(opt_sig), min(s_base, global_sig_med * 0.85), opt_sig)

                d_z = (d_fill - d_fill.mean()) / (d_fill.std() + 1e-4)
                s_z = (s_fill - s_fill.mean()) / (s_fill.std() + 1e-4)
                hybrid = 0.55 * d_z + 0.45 * s_z

                d_top = int(np.argmax(d_fill))
                s_top = int(np.argmax(s_fill))
                agree = (d_top == s_top)
                top2_h = np.sort(hybrid)
                margin_h = float(top2_h[-1] - top2_h[-2])
                top_d_val = float(d_fill[int(np.argmax(hybrid))])
                top_s_val = float(s_fill[int(np.argmax(hybrid))])

                if kb_covered >= 3 or (agree and (top_d_val >= 0.45 or top_s_val >= 0.65) and margin_h >= 0.40):
                    conf_scale = (1.0 if agree else 0.5) * (kb_covered / 5.0)
                    v_logits = (hybrid * conf_scale).astype(np.float32)
                    if agree and (top_d_val >= 0.52 or top_s_val >= 0.72) and margin_h >= 0.50:
                        kb_gate_fired = True
                        winner_k = int(np.argmax(hybrid))
                        vis_hint = (
                            f"দৃশ্যমান মিল (Visual KB): '{norm_bn(row['options_bn'][winner_k])}' "
                            f"(DINO={top_d_val:.2f}, SigLIP={top_s_val:.2f})"
                        )

            if is_direct_visual_q and not vis_hint and ent_global:
                _, best_g = max(ent_global.items(), key=lambda kv: 0.55 * kv[1]["dino"] + 0.45 * kv[1]["sig"])
                if best_g["dino"] >= 0.72 and best_g["sig"] >= 0.82 and best_g["meta"]:
                    m = best_g["meta"]
                    nm = m["bn_name"] or m["en_name"]
                    ds = m["desc_bn"] or m["desc_en"]
                    if nm:
                        vis_hint = f"দৃশ্যমান সাদৃশ্যপূর্ণ পরিচিতি (Visual KB): {nm}" + (f" — {ds[:110]}" if ds else "")

        # ------------------------------------------------------------------
        # SOURCE 2: Leakage-Free In-Domain `train.jsonl` Visual Reference Bank
        # ------------------------------------------------------------------
        q_fused = np.hstack([np.sqrt(0.55) * q_dino, np.sqrt(0.45) * q_siglip]).astype(np.float32)
        q_fused /= max(float(np.linalg.norm(q_fused)), 1e-12)
        tr_scores, tr_idxs = self.train_fused_index.search(q_fused[None, :], 5)

        knn_logits = np.zeros(5, dtype=np.float32)
        train_hint = ""
        opt_canons = [canon_bn(o) for o in row["options_bn"]]
        rid = str(row["id"])

        matched_refs = []
        for f_sc, t_idx in zip(tr_scores[0], tr_idxs[0]):
            t_idx = int(t_idx)
            if t_idx < 0:
                continue
            tr_row = self.train_rows[t_idx]
            # Strict leakage guard: never match self ID or exact same image hash!
            if str(tr_row["id"]) == rid:
                continue
            if q_sha and self.train_shas[t_idx] and self.train_shas[t_idx] == q_sha:
                continue
            d_sim = float(self.train_dino[t_idx] @ q_dino)
            s_sim = float(self.train_siglip[t_idx] @ q_siglip)
            f_sim = float(f_sc)
            # Ultra-high precision visual-precedent threshold (stricter on `people` portraits)
            min_f = 0.85 if cat == "people" else 0.80
            min_d = 0.80 if cat == "people" else 0.72
            min_s = 0.85 if cat == "people" else 0.82
            if f_sim >= min_f and d_sim >= min_d and s_sim >= min_s:
                matched_refs.append((f_sim, d_sim, s_sim, t_idx))

        if matched_refs:
            # Build concise in-domain reference hint from top 1-2 ultra-similar train examples
            # Skip OCR/spatial_lr where a visually similar street scene can have different banner text or L/R answer
            if cat not in ("ocr", "spatial_lr"):
                h_parts = []
                for f_sim, d_sim, s_sim, t_idx in matched_refs[:2]:
                    tr_row = self.train_rows[t_idx]
                    ans_txt = self.train_ans_text[t_idx]
                    h_parts.append(
                        f"অনুরূপ উদাহরণ (sim={f_sim:.2f}): '{clip_text(tr_row['question_bn'], 85)}' -> উত্তর: {ans_txt}"
                    )
                train_hint = "\n".join(h_parts)

            # Calibrated option-aligned k-NN support logits (only when train ref answer matches an option!)
            if cat not in ("ocr", "spatial_lr"):
                for f_sim, d_sim, s_sim, t_idx in matched_refs[:3]:
                    ans_c = self.train_ans_canon[t_idx]
                    if len(ans_c) < 2:
                        continue
                    for k, oc in enumerate(opt_canons):
                        if oc and (oc == ans_c or (len(oc) >= 4 and (oc in ans_c or ans_c in oc))):
                            # Margin weight scaled smoothly above threshold
                            weight = max(0.0, (f_sim - 0.76) * 8.0)
                            knn_logits[k] += weight

        # ------------------------------------------------------------------
        # SOURCE 3: Noise-Filtered, Intent-Aware Surgical Bangla Wikipedia v3
        # ------------------------------------------------------------------
        wiki_text = ""
        # Precision gating: always allow flora_fauna & geo_culture; allow people ONLY when >=2 options have exact Wiki/KB hits
        if cat in ("flora_fauna", "geo_culture", "people"):
            matched, seen = [], set()
            for k, opt in enumerate(row["options_bn"]):
                raw_o = norm_bn(opt)
                has_lat = bool(LATIN_PAREN_RE.search(raw_o) or LATIN_ONLY_RE.match(raw_o))
                if not self._is_entity_option(opt) and not has_lat:
                    continue
                hit = self.lookup_wiki_v3(opt)
                if hit and hit[0] not in seen:
                    seen.add(hit[0])
                    vf_clean = clean_visual_facts(hit[2], is_geo_q=is_geo_q)
                    matched.append((raw_o, hit[0], hit[1], vf_clean))
                elif opt_infos[k] and opt_infos[k]["desc_bn"]:
                    ek_nm = opt_infos[k]["bn_name"] or raw_o
                    if ek_nm not in seen:
                        seen.add(ek_nm)
                        matched.append((raw_o, ek_nm, opt_infos[k]["desc_bn"], ""))

            min_req = 2
            if len(matched) >= min_req:
                per_budget = max(140, (self.max_chars - 16 * len(matched)) // len(matched))
                lines = []
                for opt_s, title, lead, vf in matched:
                    hdr = title if title.lower() == opt_s.lower() else f"{opt_s} ({title})"
                    if vf and per_budget >= 145:
                        l_lim = int(per_budget * 0.48)
                        v_lim = per_budget - l_lim - 4
                        lines.append(f"- {hdr}: {clip_text(lead, l_lim)} [বৈশিষ্ট্য: {clip_text(vf, v_lim)}]")
                    else:
                        lines.append(f"- {hdr}: {clip_text(lead, per_budget)}")
                wiki_text = "\n".join(lines)
                if len(wiki_text) > self.max_chars:
                    wiki_text = wiki_text[: self.max_chars]

        # Combine structured hints cleanly without exceeding prompt budget
        blocks = []
        if vis_hint:
            blocks.append(vis_hint)
        if train_hint:
            blocks.append(train_hint)
        if wiki_text:
            blocks.append(wiki_text)
        rag_v3_text = "\n".join(blocks)[: self.max_chars + 160]

        return {
            "kb_covered": kb_covered,
            "kb_gate_fired": kb_gate_fired,
            "train_ref_hit": bool(train_hint),
            "wiki_hit": bool(wiki_text),
            "v_logits": v_logits,
            "knn_logits": knn_logits,
            "rag_v3_text": rag_v3_text,
        }


def build_rag_v3_for_split(split: str, limit: int = 0, force: bool = False) -> None:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if split == "val":
        rows = load_jsonl(VAL_596_PATH)
        # Strictly leakage-free: ONLY Fold-0 train rows (2,380) as reference bank!
        train_ref_rows = load_jsonl(TRAIN_FOLD0_PATH)
        train_tag = "fold0"
        prefix = "val_smoke" if limit else "val"
        rag_out = CACHE_DIR / ("rag_v3_val596_smoke.json" if limit else "rag_v3_val596.json")
        stats_out = CACHE_DIR / ("rag_v3_val596_smoke_stats.json" if limit else "rag_v3_val596_stats.json")
    else:
        rows = load_jsonl(TEST_JSONL_PATH)
        # Legal offline reference bank for test inference: all 2,976 train.jsonl rows!
        train_ref_rows = load_jsonl(TRAIN_ALL_PATH)
        train_tag = "all2976"
        prefix = "test_smoke" if limit else "test"
        rag_out = CACHE_DIR / ("rag_v3_test_smoke.json" if limit else "rag_v3_test_full.json")
        stats_out = CACHE_DIR / ("rag_v3_test_smoke_stats.json" if limit else "rag_v3_test_full_stats.json")

    if limit and limit > 0:
        rows = rows[:limit]

    z_vis_out = CACHE_DIR / f"{prefix}_z_visrag_v3.npy"
    z_knn_out = CACHE_DIR / f"{prefix}_z_train_knn_v3.npy"
    z_i2t_out = CACHE_DIR / f"{prefix}_z_siglip_i2t_v3.npy"

    if (
        not force
        and rag_out.is_file()
        and z_vis_out.is_file()
        and z_knn_out.is_file()
        and z_i2t_out.is_file()
    ):
        existing = json.loads(rag_out.read_text(encoding="utf-8"))
        if len(existing) == len(rows):
            nz = sum(1 for v in existing.values() if v)
            print(f"[RAG-v3] Reusing complete cache {rag_out} ({nz:,}/{len(rows):,} non-empty)", flush=True)
            return

    print("=" * 80)
    print(f"UPGRADED 3-SOURCE OFFLINE MULTIMODAL RAG v3 — SPLIT={split.upper()} (n={len(rows):,})")
    print(f"  KB v2       : {KB_DIR}")
    print(f"  Train Bank  : {len(train_ref_rows):,} rows ({train_tag}, leakage-free)")
    print(f"  Bangla Wiki : {WIKI_DB_PATH}")
    print("=" * 80, flush=True)

    # 1. Ensure cached Train Reference Bank embeddings
    tr_dino, tr_siglip, tr_shas = ensure_train_ref_embeddings(train_ref_rows, tag=train_tag)

    # 2. Initialize 3-source RAG engine & build enriched bilingual option phrases for SigLIP-2
    engine = OfflineMultimodalRAGv3(
        kb_dir=KB_DIR,
        wiki_db_path=WIKI_DB_PATH,
        train_rows=train_ref_rows,
        train_dino=tr_dino,
        train_siglip=tr_siglip,
        train_shas=tr_shas,
        max_chars=980,
    )
    opt_texts = [[engine.enrich_option_for_siglip_text(o) for o in r["options_bn"]] for r in rows]

    # 3. Encode query images with DINOv2-Large + SigLIP-2-SO400M
    print(f"[1/3] Encoding {len(rows):,} {split} images with DINOv2-Large...", flush=True)
    q_dino = encode_images_dino(rows, batch_size=32, desc=f"{split}-DINOv2")

    print(f"[2/3] Encoding {len(rows):,} {split} images + bilingual options with SigLIP-2-SO400M...", flush=True)
    q_siglip, z_siglip_i2t = encode_images_and_options_siglip2(
        rows, option_texts_per_row=opt_texts, batch_size=32, desc=f"{split}-SigLIP2"
    )
    assert z_siglip_i2t is not None
    q_shas = [file_sha256(r["image"]) for r in rows] if split == "val" else [""] * len(rows)

    # 4. Run 3-source retrieval for every row
    print(f"[3/3] Running 3-Source Offline Retrieval (Visual KB + Train Bank + Wiki v3)...", flush=True)
    n = len(rows)
    z_vis = np.zeros((n, 5), dtype=np.float32)
    z_knn = np.zeros((n, 5), dtype=np.float32)
    rag_map: dict[str, str] = {}

    kb_cov_cnt = 0
    kb_gate_cnt = 0
    train_hit_cnt = 0
    wiki_hit_cnt = 0
    for i, r in enumerate(rows):
        res = engine.retrieve_row(r, q_dino[i], q_siglip[i], q_sha=q_shas[i])
        z_vis[i] = res["v_logits"]
        z_knn[i] = res["knn_logits"]
        rag_map[str(r["id"])] = res["rag_v3_text"]
        if res["kb_covered"] >= 2:
            kb_cov_cnt += 1
        kb_gate_cnt += int(res["kb_gate_fired"])
        train_hit_cnt += int(res["train_ref_hit"])
        wiki_hit_cnt += int(res["wiki_hit"])

    engine.close()

    z_i2t_cal = center_logits_np(z_siglip_i2t * 15.0).astype(np.float32)
    np.save(z_vis_out, z_vis)
    np.save(z_knn_out, z_knn)
    np.save(z_i2t_out, z_i2t_cal)
    rag_out.write_text(json.dumps(rag_map, ensure_ascii=False, indent=2), encoding="utf-8")

    non_empty = sum(1 for v in rag_map.values() if v)
    vis_active = int((np.abs(z_vis).sum(axis=1) > 1e-5).sum())
    knn_active = int((np.abs(z_knn).sum(axis=1) > 1e-5).sum())

    stats = {
        "split": split,
        "n_rows": n,
        "non_empty_rag": non_empty,
        "non_empty_pct": round(100.0 * non_empty / max(1, n), 2),
        "kb_option_cov_ge2": kb_cov_cnt,
        "kb_vis_active": vis_active,
        "kb_high_conf_gate": kb_gate_cnt,
        "train_bank_visual_hits": train_hit_cnt,
        "train_bank_knn_active": knn_active,
        "wiki_v3_hits": wiki_hit_cnt,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    # If labeled val split, log standalone accuracy of each auxiliary visual signal
    if all("answer" in r for r in rows):
        y = np.array([LETTERS.index(r["answer"]) for r in rows], dtype=np.int64)
        stats["siglip_i2t_acc_pct"] = round(float((z_i2t_cal.argmax(1) == y).mean()) * 100.0, 2)
        if vis_active > 0:
            m = np.abs(z_vis).sum(axis=1) > 1e-5
            stats["visrag_active_acc_pct"] = round(float((z_vis[m].argmax(1) == y[m]).mean()) * 100.0, 2)
        if knn_active > 0:
            m = np.abs(z_knn).sum(axis=1) > 1e-5
            stats["train_knn_active_acc_pct"] = round(float((z_knn[m].argmax(1) == y[m]).mean()) * 100.0, 2)

    stats_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== OFFLINE MULTIMODAL RAG v3 SUMMARY ===")
    for k, v in stats.items():
        print(f"  {k:28s}: {v}")
    print(f"Saved -> {rag_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgraded 3-Source Offline Multimodal RAG v3 Engine")
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit for quick smoke test (0 = all rows)")
    ap.add_argument("--force", action="store_true", help="Force rebuild even if cache exists")
    args = ap.parse_args()

    splits = ["val", "test"] if args.split == "both" else [args.split]
    for sp in splits:
        build_rag_v3_for_split(sp, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
