"""
Build local Offline EasyOCR (1280px GPU) + Hybrid Visual-Attribute Bangla Wikipedia RAG
for our frozen 30% split (893 rows: 595 train + 298 val).

100% general-purpose public resources (EasyOCR Apache-2.0 + Wikimedia Bangla Wikipedia
20231101.bn CC-BY-SA 4.0), zero hand-curation, zero external APIs during inference.
"""

import argparse
import gc
import json
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
OCR_MODELS_DIR = LAB_DIR / "models" / "easyocr_models"

OCR_CACHE_PATH = CACHE_DIR / "ocr_30pct.json"
WIKI_PARQUET_PATH = CACHE_DIR / "bnwiki_20231101.parquet"
WIKI_DB_PATH = CACHE_DIR / "bnwiki_hybrid_fts5.db"
RAG_CACHE_PATH = CACHE_DIR / "rag_30pct.json"

WS_RE = re.compile(r"\s+")
BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
NOISE_SECTION_RE = re.compile(
    r"\n(?:তথ্যসূত্র|আরও দেখুন|বহিঃসংযোগ|পাদটীকা|গ্রন্থপঞ্জি|সংগ্রহশালা|টীকা)\b.*",
    re.DOTALL,
)
SENT_SPLIT_RE = re.compile(r"(?<=।)\s+|\n+")
DIGIT_ONLY_RE = re.compile(
    r"^[\d০-৯\s.,/%+-]+(?:টি|জন|টা|টাকা|সাল|সালে|মিনিট|ঘণ্টা|কিমি|মিটার|ফুট|ইঞ্চি|কেজি|বছর)?$"
)
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")

# General-purpose visual, physical, architectural, botanical/zoological, cultural & identity cues
VISUAL_ATTR_PATTERNS = [
    # Colors & surface appearance
    re.compile(r"রঙ|রং|বর্ণ|সাদা|কালো|লাল|হলুদ|সবুজ|নীল|বাদামি|ধূসর|কমলা|গোলাপি|বেগুনি|সোনালি|রুপালি|চকচকে|ডোরা|দাগ|ছোপ"),
    # Bird / animal / fish anatomy & morphology
    re.compile(r"পালক|ডানা|মাথা|গলা|বুক|পিঠ|ঠোঁট|লেজ|চোখ|পা|শরীর|দেহ|পাখনা|আঁশ|শুঁড়|শুঁড়|খোলস|শিশু|প্রজাতি|দৈর্ঘ্য|উচ্চতা"),
    # Flora / plant / fruit / vegetable traits
    re.compile(r"পাতা|ফুল|পাপড়ি|পাপড়ি|ফল|বীজ|কাণ্ড|বাকল|মূল|শিকড়|শিকড়|গাছ|লতা|গুল্ম|ভেষজ|শাক|সবজি"),
    # Architecture / monuments / heritage / geography
    re.compile(r"গম্বুজ|মিনার|স্তম্ভ|খিলান|স্থাপত্য|ভাস্কর্য|নকশা|ইট|পাথর|দালান|প্রাসাদ|স্মৃতিসৌধ|মসজিদ|মন্দির|দুর্গ|সেতু|সমাধি|বেদী|ফটক|আকৃতি|আকার|দেখতে"),
    # Food / crafts / traditional objects
    re.compile(r"তৈরি|উপকরণ|চালের গুঁড়া|চালের গুঁড়া|গুড়|গুড়|দুধ|নারকেল|পিঠা|মিষ্টি|শাড়ি|শাড়ি|পোশাক|জাল|নৌকা|বাদ্যযন্ত্র|যন্ত্র"),
    # Location / identity / profession / historical context
    re.compile(r"অবস্থিত|জেলা|উপজেলা|বিভাগ|নদী|স্থপতি|নির্মাণ|নির্মিত|অভিনেতা|অভিনেত্রী|ক্রিকেটার|খেলোয়াড়|খেলোয়াড়|কবি|লেখক|গায়ক|গায়ক|শিল্পী|মুক্তিযুদ্ধ|উৎসব|জাতীয়|জাতীয়|ঐতিহ্য"),
]

BN_GENERIC_OPTIONS = {
    "লাল", "নীল", "সবুজ", "হলুদ", "সাদা", "কালো", "কমলা", "গোলাপি", "বাদামি", "বেগুনি", "ধূসর", "আকাশি", "খয়েরি", "খয়েরি",
    "হ্যাঁ", "না", "বাম", "বাঁ", "ডান", "উপরে", "নিচে", "সামনে", "পেছনে", "মাঝখানে", "পাশে",
    "সকাল", "দুপুর", "বিকেল", "সন্ধ্যা", "রাত", "দিন", "কোনটিই নয়", "কোনোটিই নয়",
    "বাহির", "প্রবেশ", "খোলা", "বন্ধ", "সাবধান", "নির্গমন", "ভিতরে", "বাইরে", "উত্তর", "দক্ষিণ", "পূর্ব", "পশ্চিম",
}
ACTION_ENDINGS = ("ছেন", "ছে", "করা", "হচ্ছে", "রয়েছে", "রয়েছে", "যাচ্ছে", "আছে", "হয়", "হয়", "নয়", "নয়", "হিসেবে", "জন্য", "উদ্দেশ্যে")
BN_STOPWORDS = {
    "ছবিতে", "ছবিটি", "ছবির", "প্রদর্শিত", "দৃশ্যমান", "দৃশ্যটি", "কোন", "কী", "কি", "কে", "কোথায়", "কোথায়",
    "কখন", "কেন", "কত", "কয়টি", "কয়টি", "কতটি", "কতজন", "কয়জন", "কয়জন", "এই", "এটি", "এগুলো", "ও", "এবং",
    "বা", "অথবা", "থেকে", "হতে", "জন্য", "সাথে", "সঙ্গে", "দিকে", "পাশে", "উপর", "নিচে", "ভেতরে", "বাইরে",
    "আছে", "রয়েছে", "রয়েছে", "হয়", "হয়", "হয়েছে", "হয়েছে", "করছেন", "করছে", "পরা", "ধরা", "নাম", "রঙ", "রং",
    "ব্যক্তিটি", "লোকটি", "নারীটি", "মানুষগুলো", "শিশুটি", "অবস্থিত", "অবস্থান", "নির্দেশ", "সম্পর্কিত", "যুক্ত",
    "বাংলাদেশ", "বাংলাদেশের", "প্রধানত", "মূলত", "মাঝে", "পাওয়া", "পাওয়া", "যায়", "যায়", "লেখা", "লিখিত",
}

TRAILING_NOUN_SUFFIXES = (
    " জেলা", " বিভাগ", " উপজেলা", " শহর", " নগরী", " নদী", " বিল", " হাওর", " পাহাড়", " পাহাড়",
    " ফুল", " ফল", " মাছ", " শাক", " গাছ", " পাখি", " সাপ", " পিঠা", " মিষ্টি", " খাবার",
    " মসজিদ", " মন্দির", " প্রাসাদ", " দুর্গ", " সেতু", " উৎসব", " জাল", " নৌকা",
)
TRAILING_INFLECTIONS = ("গুলোর", "গুলি", "গুলো", "টির", "টার", "টির", "টি", "টা", "দের", "এর", "কে", "তে")


def norm_bn(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rgb_for_ocr(img_path: Path, max_side: int = 1280) -> np.ndarray:
    with Image.open(img_path) as f:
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
    return np.array(img)


def run_easyocr_extraction(rows: list[dict], max_side: int = 1280, max_chars: int = 280) -> dict[str, str]:
    if OCR_CACHE_PATH.is_file():
        existing = json.loads(OCR_CACHE_PATH.read_text(encoding="utf-8"))
        if len(existing) == len(rows):
            non_empty = sum(1 for v in existing.values() if v)
            print(f"[OCR] Reusing existing {OCR_CACHE_PATH} ({non_empty}/{len(existing)} non-empty)", flush=True)
            return existing

    import easyocr

    OCR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[OCR] Initializing EasyOCR ['bn', 'en'] on GPU (models={OCR_MODELS_DIR})...", flush=True)
    t0 = time.monotonic()
    reader = easyocr.Reader(
        ["bn", "en"],
        gpu=torch.cuda.is_available(),
        model_storage_directory=str(OCR_MODELS_DIR),
        user_network_directory=str(OCR_MODELS_DIR / "user_network"),
        download_enabled=False,
        verbose=False,
    )
    print(f"[OCR] Ready in {time.monotonic() - t0:.1f}s. Extracting text from {len(rows)} images @ max {max_side}px...", flush=True)

    ocr_map: dict[str, str] = {}
    t_run = time.monotonic()
    for i, row in enumerate(rows, start=1):
        rid = str(row["id"])
        try:
            arr = load_rgb_for_ocr(DATA_DIR / row["image"], max_side=max_side)
            results = reader.readtext(arr, detail=1, paragraph=False)
            # Sort in reading order: approximate top-to-bottom bands, left-to-right
            kept = []
            for bbox, txt, conf in results:
                t = norm_bn(txt)
                if len(t) < 2:
                    continue
                has_bn = bool(BN_CHAR_RE.search(t))
                min_c = 0.28 if has_bn else 0.42
                if float(conf) < min_c:
                    continue
                # Drop pure punctuation
                if not re.search(r"[\w\u0980-\u09FF]", t):
                    continue
                y_center = sum(pt[1] for pt in bbox) / 4.0
                x_left = min(pt[0] for pt in bbox)
                kept.append((int(y_center // 28), x_left, t))
            kept.sort(key=lambda x: (x[0], x[1]))
            # Deduplicate exact repeats while preserving order
            uniq = []
            seen = set()
            for _, _, t in kept:
                tl = t.lower()
                if tl not in seen:
                    seen.add(tl)
                    uniq.append(t)
            joined = " | ".join(uniq)
            if len(joined) > max_chars:
                joined = joined[:max_chars].rsplit(" ", 1)[0]
            ocr_map[rid] = joined
        except Exception as exc:
            print(f"  [WARN] OCR failed on {rid}: {exc}", flush=True)
            ocr_map[rid] = ""

        if i % 100 == 0 or i == len(rows):
            el = time.monotonic() - t_run
            nz = sum(1 for v in ocr_map.values() if v)
            print(f"  [OCR] {i}/{len(rows)} ({el:.1f}s, {i/max(el,1e-6):.2f} img/s) | non-empty={nz}/{i} ({100*nz/i:.1f}%)", flush=True)

    del reader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OCR_CACHE_PATH.write_text(json.dumps(ocr_map, ensure_ascii=False, indent=2), encoding="utf-8")
    nz = sum(1 for v in ocr_map.values() if v)
    print(f"[OCR] Saved {OCR_CACHE_PATH} ({nz}/{len(ocr_map)} non-empty = {100*nz/len(ocr_map):.1f}%)", flush=True)
    return ocr_map


def extract_lead_and_visual_facts(text: str, lead_max: int = 420, visual_max: int = 680) -> tuple[str, str]:
    """Extract (1) concise opening definition lead and (2) visual/identifying attribute sentences from full article."""
    body = NOISE_SECTION_RE.split(text or "")[0]
    body = unicodedata.normalize("NFC", body)
    raw_sents = [WS_RE.sub(" ", s).strip() for s in SENT_SPLIT_RE.split(body)]
    sents = [s for s in raw_sents if 20 <= len(s) <= 380 and not s.startswith(("==", "|", "{", "!", "চিত্র:"))]
    if not sents:
        return "", ""

    # 1. Lead: opening 1-3 informative sentences
    lead_parts = []
    lead_len = 0
    for s in sents[:5]:
        if lead_len + len(s) + 1 > lead_max and lead_parts:
            break
        lead_parts.append(s)
        lead_len += len(s) + 1
    lead = " ".join(lead_parts)
    if len(lead) > lead_max:
        lead = lead[:lead_max].rsplit(" ", 1)[0]

    # 2. Visual-attribute facts: score ALL remaining sentences in the article for visual/identifying cues
    lead_set = set(lead_parts)
    scored = []
    for idx, s in enumerate(sents):
        if s in lead_set:
            continue
        score = 0
        # Reward distinct visual-attribute cue groups matched
        for g_idx, pat in enumerate(VISUAL_ATTR_PATTERNS):
            hits = pat.findall(s)
            if hits:
                # Extra weight to explicit appearance/anatomy/flora/architecture cues (groups 0..3)
                w = 3 if g_idx <= 3 else 2
                score += w + min(2, len(set(hits)) - 1)
        if score >= 3:
            # Prefer concise, information-dense sentences slightly earlier in the article
            pos_bonus = 1.0 if idx < 18 else 0.0
            scored.append((score + pos_bonus, idx, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    vis_parts = []
    vis_len = 0
    for _, _, s in scored[:8]:
        if vis_len + len(s) + 1 > visual_max and vis_parts:
            break
        vis_parts.append(s)
        vis_len += len(s) + 1
    visual_facts = " ".join(vis_parts)
    if len(visual_facts) > visual_max:
        visual_facts = visual_facts[:visual_max].rsplit(" ", 1)[0]
    return lead, visual_facts


def build_hybrid_wiki_db() -> Path:
    if WIKI_DB_PATH.is_file() and WIKI_DB_PATH.stat().st_size > 100_000_000:
        print(f"[WIKI] Reusing existing {WIKI_DB_PATH} ({WIKI_DB_PATH.stat().st_size/(1024**2):.1f} MB)", flush=True)
        return WIKI_DB_PATH

    import pyarrow.parquet as pq

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if WIKI_DB_PATH.exists():
        WIKI_DB_PATH.unlink()

    t0 = time.monotonic()
    if not WIKI_PARQUET_PATH.is_file():
        raise FileNotFoundError(f"Missing {WIKI_PARQUET_PATH}. Run download_ocr_wiki_assets.py first.")
    print(f"[WIKI] Loading local Bangla Wikipedia parquet {WIKI_PARQUET_PATH}...", flush=True)
    table = pq.read_table(str(WIKI_PARQUET_PATH), columns=["title", "text"])
    titles_col = table["title"].to_pylist()
    texts_col = table["text"].to_pylist()
    ds = [{"title": t, "text": x} for t, x in zip(titles_col, texts_col)]
    print(f"[WIKI] Loaded {len(ds):,} articles in {time.monotonic() - t0:.1f}s. Extracting lead + visual attributes...", flush=True)

    conn = sqlite3.connect(str(WIKI_DB_PATH))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("""
    CREATE TABLE articles (
        doc_id INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        title_norm TEXT NOT NULL,
        lead TEXT NOT NULL,
        visual_facts TEXT NOT NULL
    );
    """)
    conn.execute("""
    CREATE VIRTUAL TABLE articles_fts USING fts5(
        title,
        lead,
        visual_facts,
        content='articles',
        content_rowid='doc_id',
        tokenize='unicode61 remove_diacritics 0'
    );
    """)

    t_idx = time.monotonic()
    batch = []
    inserted = 0
    with_vis = 0
    for row in ds:
        title = norm_bn(row.get("title", ""))
        if not title or len(title) < 2:
            continue
        if title.startswith(("তালিকা:", "বিষয়শ্রেণী:", "উইকিপিডিয়া:", "টেমপ্লেট:")):
            continue
        lead, vis = extract_lead_and_visual_facts(row.get("text", ""))
        if len(lead) < 35:
            continue
        inserted += 1
        if vis:
            with_vis += 1
        batch.append((inserted, title, title.lower(), lead, vis))
        if len(batch) >= 5000:
            conn.executemany(
                "INSERT INTO articles (doc_id, title, title_norm, lead, visual_facts) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
            batch.clear()
            if inserted % 25000 == 0:
                print(f"  [WIKI] Indexed {inserted:,} articles (visual_facts={with_vis:,}, {time.monotonic()-t_idx:.1f}s)...", flush=True)

    if batch:
        conn.executemany(
            "INSERT INTO articles (doc_id, title, title_norm, lead, visual_facts) VALUES (?, ?, ?, ?, ?)",
            batch,
        )

    print(f"[WIKI] Building exact-title & FTS5 BM25 indexes for {inserted:,} articles ({100*with_vis/max(1,inserted):.1f}% have visual_facts)...", flush=True)
    conn.execute("CREATE INDEX idx_articles_title_norm ON articles(title_norm);")
    conn.execute("INSERT INTO articles_fts(articles_fts) VALUES ('rebuild');")
    conn.execute("INSERT INTO articles_fts(articles_fts) VALUES ('optimize');")
    conn.commit()
    conn.execute("VACUUM;")
    conn.close()
    mb = WIKI_DB_PATH.stat().st_size / (1024 ** 2)
    print(f"[WIKI] Built {WIKI_DB_PATH} ({mb:.1f} MB, {inserted:,} articles) in {time.monotonic() - t_idx:.1f}s!", flush=True)
    return WIKI_DB_PATH


class HybridVisualBanglaWikiRAG:
    """High-precision option-aware + canonical Bangla + visual-attribute offline retriever (zero noisy OR-BM25)."""

    def __init__(self, db_path: Path, max_chars: int = 920):
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        self.max_chars = max_chars
        self._cache: dict[str, tuple[str, str, str] | None] = {}
        # Build fast in-memory canonical Bangla title lookup (~142k entries -> ~18 MB RAM, <0.2s build!)
        self._exact_id: dict[str, int] = {}
        self._canon_id: dict[str, int] = {}
        for doc_id, title_norm in self.conn.execute("SELECT doc_id, title_norm FROM articles"):
            if title_norm not in self._exact_id:
                self._exact_id[title_norm] = doc_id
            ck = self._canon_bn(title_norm)
            if ck and ck not in self._canon_id:
                self._canon_id[ck] = doc_id

    @staticmethod
    def _canon_bn(s: str) -> str:
        """Normalize common Bangla spelling variants (ী/ি, ূ/ু, য়/য, ড়/ড, ং/ঙ, ঁ, ো)."""
        s = norm_bn(s).lower()
        s = (
            s.replace("ী", "ি")
            .replace("ূ", "ু")
            .replace("য়", "য")
            .replace("য়", "য")
            .replace("ড়", "ড")
            .replace("ড়", "ড")
            .replace("ঢ়", "ঢ")
            .replace("ঢ়", "ঢ")
            .replace("ং", "ঙ")
            .replace("ঁ", "")
            .replace("ৎ", "ত")
            .replace("ো", "")
        )
        return PUNCT_CLEAN_RE.sub(" ", s).strip()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _is_entity_option(opt: str) -> bool:
        s = norm_bn(opt).strip(" '\"\u2018\u2019\u201c\u201d।?!,;:()")
        if len(s) < 3 or len(s) > 48:
            return False
        if s in BN_GENERIC_OPTIONS or DIGIT_ONLY_RE.match(s):
            return False
        words = s.split()
        if len(words) > 4:
            return False
        if any(s.endswith(e) for e in ACTION_ENDINGS):
            return False
        # Skip multi-word color/pair expressions like "নীল ও সাদা"
        if " ও " in s and len(words) == 3 and (words[0] in BN_GENERIC_OPTIONS or words[2] in BN_GENERIC_OPTIONS):
            return False
        return True

    def _fetch_by_id(self, doc_id: int) -> tuple[str, str, str] | None:
        row = self.conn.execute(
            "SELECT title, lead, visual_facts FROM articles WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()
        return (row[0], row[1], row[2]) if row else None

    def _lookup_entity(self, phrase: str) -> tuple[str, str, str] | None:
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
                base = raw_k[:-len(suf)].strip()
                if len(base) >= 3:
                    cands.append(base)
        for inf in TRAILING_INFLECTIONS:
            if raw_k.endswith(inf) and len(raw_k) - len(inf) >= 3:
                cands.append(raw_k[:-len(inf)].strip())

        doc_id = None
        seen = set()
        # 1. Exact title match first
        for c in cands:
            if c in seen or len(c) < 3:
                continue
            seen.add(c)
            if c in self._exact_id:
                doc_id = self._exact_id[c]
                break

        # 2. Canonical Bangla spelling-variant title match (e.g., কালমাথা <-> কালোমাথা, শাড়ি <-> শাড়ি)
        if doc_id is None:
            for c in cands:
                ck = self._canon_bn(c)
                if len(ck) >= 3 and ck in self._canon_id:
                    doc_id = self._canon_id[ck]
                    break

        hit = self._fetch_by_id(doc_id) if doc_id is not None else None

        # 3. Strict FTS5 title-AND or exact-phrase lead alias lookup for multi-word entity names
        if hit is None:
            toks = [t for t in PUNCT_CLEAN_RE.sub(" ", raw_k).split() if len(t) >= 2 and t not in BN_STOPWORDS]
            if 2 <= len(toks) <= 4:
                fts_title = " AND ".join(f'title:"{t}"' for t in toks)
                try:
                    r2 = self.conn.execute(
                        "SELECT a.title, a.lead, a.visual_facts, bm25(articles_fts, 10.0, 1.0, 1.0) AS sc "
                        "FROM articles_fts f JOIN articles a ON a.doc_id = f.rowid "
                        "WHERE articles_fts MATCH ? ORDER BY sc LIMIT 1",
                        (fts_title,),
                    ).fetchone()
                    if r2 and float(r2[3]) <= -8.0:
                        hit = (r2[0], r2[1], r2[2])
                except sqlite3.OperationalError:
                    pass
                # Exact-phrase alias in opening lead (catches synonyms like "হলদে পাখি বা কালমাথা বেনেবউ")
                if hit is None and len(raw_k) >= 7:
                    phrase_q = 'lead:"' + " ".join(toks) + '"'
                    try:
                        r3 = self.conn.execute(
                            "SELECT a.title, a.lead, a.visual_facts FROM articles_fts f "
                            "JOIN articles a ON a.doc_id = f.rowid WHERE articles_fts MATCH ? LIMIT 1",
                            (phrase_q,),
                        ).fetchone()
                        if r3:
                            hit = (r3[0], r3[1], r3[2])
                    except sqlite3.OperationalError:
                        pass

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

    def _format_entry(self, opt_label: str, title: str, lead: str, visual_facts: str, budget: int) -> str:
        hdr = title if title.lower() == opt_label.lower() else f"{opt_label} ({title})"
        if visual_facts and budget >= 140:
            lead_lim = int(budget * 0.44)
            vis_lim = budget - lead_lim - 4
            l_part = self._clip(lead, lead_lim)
            v_part = self._clip(visual_facts, vis_lim)
            return f"- {hdr}: {l_part} [বৈশিষ্ট্য: {v_part}]"
        return f"- {hdr}: {self._clip(lead, budget)}"

    def retrieve(self, row: dict, ocr_text: str = "") -> str:
        """High-precision entity-option Visual-Attribute RAG. Returns '' on non-entity visual/OCR/action questions!"""
        matched = []
        seen_titles = set()
        for opt in row["options_bn"]:
            if not self._is_entity_option(opt):
                continue
            hit = self._lookup_entity(opt)
            if hit and hit[0] not in seen_titles:
                seen_titles.add(hit[0])
                matched.append((norm_bn(opt), hit[0], hit[1], hit[2]))

        # Precision Gate: ONLY inject RAG if >= 2 candidate options matched real Wikipedia entities!
        # Prevents noisy off-topic articles on pure OCR, counting, color, spatial, or action questions.
        if len(matched) < 2:
            return ""

        per_budget = max(135, (self.max_chars - 16 * len(matched)) // len(matched))
        entries = [self._format_entry(opt, t, l, v, per_budget) for opt, t, l, v in matched]
        out = "\n".join(entries)
        return out[:self.max_chars] if len(out) > self.max_chars else out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rag", action="store_true", help="Recompute rag_30pct.json even if present")
    args = parser.parse_args()

    tr_rows = load_jsonl(SPLITS_DIR / "split_30pct_train.jsonl")
    va_rows = load_jsonl(SPLITS_DIR / "split_30pct_val.jsonl")
    all_rows = tr_rows + va_rows
    print(f"Loaded {len(all_rows)} rows (30% split: {len(tr_rows)} train + {len(va_rows)} val)", flush=True)

    # 1. Full-resolution Offline EasyOCR on GPU
    ocr_map = run_easyocr_extraction(all_rows, max_side=1280, max_chars=280)

    # 2. Build Hybrid Visual-Attribute Bangla Wikipedia FTS5 index
    db_path = build_hybrid_wiki_db()

    # 3. Retrieve High-Precision Hybrid Visual-Attribute RAG context for all 893 rows
    t_r = time.monotonic()
    rag = HybridVisualBanglaWikiRAG(db_path, max_chars=920)
    rag_map = {}
    for row in all_rows:
        rid = str(row["id"])
        rag_map[rid] = rag.retrieve(row, ocr_text=ocr_map.get(rid, ""))
    rag.close()

    RAG_CACHE_PATH.write_text(json.dumps(rag_map, ensure_ascii=False, indent=2), encoding="utf-8")
    el = time.monotonic() - t_r

    # Coverage diagnostics by category (on val set!)
    print(f"\n[RAG] Retrieved {len(rag_map)} contexts in {el:.2f}s -> {RAG_CACHE_PATH}")
    print("\n=== COVERAGE ON 30% VAL SET (n=298) ===")
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        sub = [r for r in va_rows if r.get("category") == cat]
        if not sub:
            continue
        o_cov = 100.0 * sum(bool(ocr_map.get(r["id"])) for r in sub) / len(sub)
        r_cov = 100.0 * sum(bool(rag_map.get(r["id"])) for r in sub) / len(sub)
        v_cov = 100.0 * sum("[বৈশিষ্ট্য:" in rag_map.get(r["id"], "") for r in sub) / len(sub)
        print(f"  {cat:<12} (n={len(sub):3d}) | OCR: {o_cov:5.1f}% | RAG: {r_cov:5.1f}% | Visual-Attr: {v_cov:5.1f}%")

    # Print sample checks on real entity & OCR val rows
    print("\n=== SAMPLE INSPECTIONS ===")
    for probe_id in ["train_00109", "train_00234", "train_01873", "train_00665", "train_00735"]:
        r = next((x for x in va_rows if x["id"] == probe_id), None)
        if r:
            print(f"\n[{probe_id} | {r['category']}] Q: {r['question_bn']}")
            print(f"  OCR: {ocr_map.get(probe_id, '(none)')}")
            print(f"  RAG:\n{rag_map.get(probe_id, '(none)') or '  (cleanly skipped — non-entity question!)'}")


if __name__ == "__main__":
    main()
