"""
Ornith-1.5-9B (ornith-ai/Ornith-1.5-9B -> Qwen3_5ForConditionalGeneration)
40%-Train-Data (1,190 train / 298 val = split_50pct) Full Latest Architecture Runner
for Local RTX 5060 Ti (8 GB VRAM, native BF16).

Latest Architecture Included:
  - Stage 0: Download & verify `ornith-ai/Ornith-1.5-9B` + Qwen3.5 tokenizer/vision sanity check
  - Stage 1: Build Upgraded Surgical Cultural Bangla Wikipedia RAG v2 cache (`rag_surgical_v2_50pct.json`)
             using existing `bnwiki_hybrid_fts5.db` (4-stage resolver: exact/canon -> suffix strip ->
             river/entity probes -> FTS5 Latin scientific-name lookup + Lead & `[বৈশিষ্ট্য:]` attributes)
  - Stage 2: Branch A — Vision Specialist (2 ep, 672px, 4-bit NF4 QLoRA r=32, trainable merger, 5-row OptionHead)
  - Stage 3: Branch B — Evidence Specialist (2 ep, 672px, 2-Stage PaddleOCR + Surgical RAG v2, 15% drop)
  - Stage 4: Multi-Expert Val Scoring (z0 672px + High-Res 896px TTA [0,2,4] + Evidence 672px TTA [0,2,4])
             + Strict 5-Fold OOF Global / RAG-Aware / Cat-Aware Fusion
             + Apples-to-Apples vs Qwen3.5-9B (50% split) & Cross-Model `Ornith-1.5-9B + Qwen3.5-9B` Ensemble!

Expected Wall-Clock (RTX 5060 Ti 8 GB, excluding one-time HF download):
  Stage 1 (~2s) + Stage 2 (~68 min) + Stage 3 (~77 min) + Stage 4 (~21 min) ~= 2h 46m (~166 min).

Fully resumable: every stage checks its completion sentinel / cached .npy before running.
"""

import argparse
import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Avoid Rust hf_xet parallel multi-GB buffer allocation crashes on Windows
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import torch
from peft import PeftConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold

LAB_DIR = Path(r"d:\Ruet\local_lab")
sys.path.insert(0, str(LAB_DIR))

REPO_ID = "ornith-ai/Ornith-1.5-9B"
MODEL_DIR = LAB_DIR / "models" / "Ornith-1.5-9B"
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
RUNS_DIR = LAB_DIR / "runs"

TRAIN_PATH = SPLITS_DIR / "split_50pct_train.jsonl"
VAL_PATH = SPLITS_DIR / "split_50pct_val.jsonl"
WIKI_DB_PATH = CACHE_DIR / "bnwiki_hybrid_fts5.db"
OCR_PATH = CACHE_DIR / "hybrid_paddle_ocr_50pct.json"
RAG_V2_PATH = CACHE_DIR / "rag_surgical_v2_50pct.json"

RUN_VISION_NAME = "ornith15_9b_40pct_672px_ep2_vision"
RUN_EVIDENCE_NAME = "ornith15_9b_40pct_672px_ep2_paddleocr_surgicalrag_v2"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_40pct_ornith15_9b"
DIR_QWEN9B_50 = LAB_DIR / "adaptive_multi_expert_50pct_9b"
DIR_QWEN4B_50 = LAB_DIR / "adaptive_multi_expert_50pct"

LETTERS = "ABCDE"

# Upgraded Category Patterns (routes ভাস্কর্য/মসজিদ/স্থাপত্য cleanly to geo_culture)
CATEGORY_PATTERNS = [
    ("ocr",         re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")),
    ("spatial_lr",  re.compile(r"বাম|বাঁ|ডান|বামপাশ|ডানপাশ|বামদিক|ডানদিক|বাঁয়ে|বাঁয়ে|ডানে|মাঝখানে|সামনের সারি|পেছনের সারি")),
    ("geo_culture", re.compile(r"জেলা|বিভাগ|উপজেলা|ঝরনা|জলপ্রপাত|নদী|পাহাড়|পাহাড়|স্মৃতিসৌধ|ভাস্কর্য|মন্দির|মসজিদ|প্রাসাদ|দুর্গ|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়|উৎসব|ধর্মীয়|ধর্মীয়|মুক্তিযুদ্ধ|জাতীয়|জাতীয়|ঐতিহ্য|ইতিহাস")),
    ("people",      re.compile(r"অভিনেতা|অভিনেত্রী|গায়ক|গায়ক|শিল্পী|কবি|লেখক|বিজ্ঞানী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|ব্যক্তিটি কে|ইনি কে|চিত্রশিল্পী|বীরশ্রেষ্ঠ|সংগীতশিল্পী")),
    ("flora_fauna", re.compile(r"পাখি|মাছ|গাছ|ফুল|ফল|শাক|সবজি|ফসল|পিঠা|মিষ্টি|খাবার|জাল|নৌকা|প্রাণী|সাপ|উদ্ভিদ|বৈজ্ঞানিক নাম")),
]

WS_RE = re.compile(r"\s+")
PUNCT_CLEAN_RE = re.compile(r"[^\w\u0980-\u09FF\s-]+")
LATIN_PAREN_RE = re.compile(r"\(([A-Za-z][A-Za-z\s.\-]{3,50})\)")
LATIN_ONLY_RE = re.compile(r"^[A-Za-z][A-Za-z\s.\-]{3,60}$")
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
    " জেলা", " বিভাগ", " উপজেলা", " শহর", " নগরী", " নদী", " নদ", " বিল", " হাওর", " পাহাড়", " পাহাড়",
    " ফুল", " ফল", " মাছ", " শাক", " গাছ", " পাখি", " সাপ", " পিঠা", " মিষ্টি", " খাবার",
    " মসজিদ", " মন্দির", " প্রাসাদ", " দুর্গ", " সেতু", " উৎসব", " ভাস্কর্য",
)
ENTITY_SUFFIX_PROBES = (" নদী", " নদ", " জেলা", " মাছ", " পাখি", " ফুল", " ফল", " গাছ", " ভাস্কর্য")
TRAILING_INFLECTIONS = ("গুলোর", "গুলি", "গুলো", "টির", "টার", "টি", "টা", "দের", "এর", "কে", "তে")


def norm_bn(text: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()


def tag_category_v2(row: dict) -> str:
    text = row["question_bn"] + " " + " ".join(row["options_bn"])
    for name, pat in CATEGORY_PATTERNS:
        if pat.search(text):
            return name
    return "general"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SurgicalVisualRAGv2:
    """Upgraded 4-Stage Surgical Cultural RAG v2 (Exact/Canon -> Suffix Strip -> River/Entity Probes -> FTS5 Latin)."""

    ALLOWED_CATEGORIES = {"flora_fauna", "geo_culture"}

    def __init__(self, db_path: Path, max_chars: int = 920):
        self.conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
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
        raw_s = norm_bn(opt).strip(" '\"‘’“”।?!,;:")
        if LATIN_PAREN_RE.search(raw_s) or LATIN_ONLY_RE.match(raw_s):
            return True
        s = raw_s.strip("()")
        if len(s) < 3 or len(s) > 45 or s in SKIP_COMMON_ENTITIES or DIGIT_ONLY_RE.match(s):
            return False
        words = s.split()
        if len(words) > 4 or any(s.endswith(e) for e in ACTION_ENDINGS):
            return False
        if " ও " in s and len(words) == 3 and (words[0] in SKIP_COMMON_ENTITIES or words[2] in SKIP_COMMON_ENTITIES):
            return False
        return True

    def _lookup_title_exact_or_canon(self, cands: list[str]) -> int | None:
        for c in cands:
            if c in self._exact_id:
                return self._exact_id[c]
        for c in cands:
            ck = self._canon_bn(c)
            if len(ck) >= 3 and ck in self._canon_id:
                return self._canon_id[ck]
        return None

    def _lookup(self, phrase: str) -> tuple[str, str, str] | None:
        raw_full = norm_bn(phrase).strip(" '\"‘’“”।?!,;:")
        raw_orig = raw_full.strip("()")
        raw_k = raw_orig.lower()
        if not raw_k:
            return None
        if raw_k in self._cache:
            return self._cache[raw_k]

        # Stage 1 & 2: Exact / canonical + parenthetical strip + trailing noun/inflection strip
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

        doc_id = self._lookup_title_exact_or_canon(cands)

        # Stage 3 (RAG v2): River & entity suffix probes
        if doc_id is None and len(raw_k.split()) <= 2 and not LATIN_ONLY_RE.match(raw_orig):
            probe_cands = [raw_k + probe for probe in ENTITY_SUFFIX_PROBES]
            doc_id = self._lookup_title_exact_or_canon(probe_cands)

        hit = None
        if doc_id is not None:
            row = self.conn.execute(
                "SELECT title, lead, visual_facts FROM articles WHERE doc_id = ? LIMIT 1", (doc_id,)
            ).fetchone()
            if row:
                hit = (row[0], row[1], row[2])

        # Stage 4 (RAG v2): FTS5 Latin scientific-name lookup
        if hit is None:
            lat_m = LATIN_PAREN_RE.search(raw_full)
            lat_str = lat_m.group(1).strip() if lat_m else (raw_orig if LATIN_ONLY_RE.match(raw_orig) else "")
            if lat_str and len(lat_str) >= 5:
                toks = [t for t in re.findall(r"[A-Za-z]{3,}", lat_str)][:2]
                if toks:
                    fts_q = " AND ".join(f'"{t}"' for t in toks)
                    try:
                        row = self.conn.execute(
                            "SELECT a.title, a.lead, a.visual_facts FROM articles_fts f "
                            "JOIN articles a ON a.doc_id = f.rowid "
                            "WHERE articles_fts MATCH ? LIMIT 1",
                            (fts_q,),
                        ).fetchone()
                        if row:
                            hit = (row[0], row[1], row[2])
                    except Exception:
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

    def retrieve(self, row: dict) -> str:
        cat = tag_category_v2(row)
        if cat not in self.ALLOWED_CATEGORIES:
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


def _load_env_token() -> None:
    env_p = Path(r"d:\Ruet\.env")
    if not env_p.is_file():
        return
    for line in env_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and v and not os.environ.get(k):
            os.environ[k] = v


def stage0_download_and_verify() -> None:
    print("\n" + "=" * 78)
    print(f"[STAGE 0] DOWNLOAD & PRE-FLIGHT VERIFICATION: {REPO_ID}")
    print("=" * 78, flush=True)

    _load_env_token()
    from download_model import verify_checkpoint
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    need_download = True
    if (MODEL_DIR / "config.json").is_file():
        try:
            info = verify_checkpoint(MODEL_DIR)
            print(f"[Stage 0] Reusing verified local checkpoint: {json.dumps(info)}", flush=True)
            need_download = False
        except Exception as exc:
            print(f"[Stage 0] Existing folder incomplete ({exc}); resuming download...", flush=True)

    if need_download:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        print(f"[Stage 0] Downloading {REPO_ID} -> {MODEL_DIR} (streaming HTTP, max_workers=2)...", flush=True)
        snapshot_download(
            repo_id=REPO_ID,
            local_dir=str(MODEL_DIR),
            max_workers=2,
            ignore_patterns=["*.bin", "*.pt", "original/*", "gguf/*", "*.gguf"],
        )
        info = verify_checkpoint(MODEL_DIR)
        print(f"[Stage 0] Download & verification PASSED in {(time.monotonic()-t0)/60:.2f} min: {json.dumps(info)}", flush=True)

    # Pre-flight architecture & tokenizer sanity check (fail fast in <3s before training!)
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    mtype = cfg.get("model_type")
    archs = cfg.get("architectures", [])
    if mtype != "qwen3_5" or "Qwen3_5ForConditionalGeneration" not in archs:
        raise RuntimeError(f"Unexpected Ornith-1.5-9B architecture: model_type={mtype}, architectures={archs}")

    proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    tok = proc.tokenizer
    opt_ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in opt_ids) or len({t[0] for t in opt_ids}) != 5:
        raise ValueError(f"Options A-E do not map to 5 single tokens: {opt_ids}")

    vocab = tok.get_vocab()
    required_specials = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    missing_specials = [s for s in required_specials if s not in vocab]
    if missing_specials:
        raise ValueError(f"Missing expected Qwen3.5 special tokens: {missing_specials}")

    print(
        f"[Stage 0] Pre-flight PASSED | arch={archs[0]} | hidden={cfg.get('text_config', cfg).get('hidden_size')} "
        f"| layers={cfg.get('text_config', cfg).get('num_hidden_layers')} | option_ids={[t[0] for t in opt_ids]}",
        flush=True,
    )


def stage1_build_rag_v2_cache(force: bool = False) -> None:
    print("\n" + "=" * 78)
    print("[STAGE 1] UPGRADED SURGICAL RAG v2 CACHE (1,190 train + 298 val)")
    print("=" * 78, flush=True)

    if not OCR_PATH.is_file():
        raise FileNotFoundError(f"Missing OCR cache: {OCR_PATH}")
    if not WIKI_DB_PATH.is_file():
        raise FileNotFoundError(f"Missing Bangla Wiki FTS5 DB: {WIKI_DB_PATH}")

    tr_rows = load_jsonl(TRAIN_PATH)
    va_rows = load_jsonl(VAL_PATH)
    all_rows = tr_rows + va_rows
    expected_ids = {str(r["id"]) for r in all_rows}

    if RAG_V2_PATH.is_file() and not force:
        existing = json.loads(RAG_V2_PATH.read_text(encoding="utf-8"))
        if expected_ids.issubset(existing.keys()):
            tr_hits = sum(1 for r in tr_rows if existing.get(str(r["id"]), ""))
            va_hits = sum(1 for r in va_rows if existing.get(str(r["id"]), ""))
            print(
                f"[Stage 1] Reusing cached {RAG_V2_PATH.name} | "
                f"train hits={tr_hits}/{len(tr_rows)} ({100*tr_hits/len(tr_rows):.1f}%), "
                f"val hits={va_hits}/{len(va_rows)} ({100*va_hits/len(va_rows):.1f}%)",
                flush=True,
            )
            return

    t0 = time.monotonic()
    rag = SurgicalVisualRAGv2(WIKI_DB_PATH, max_chars=920)
    rag_map = {str(r["id"]): rag.retrieve(r) for r in all_rows}
    rag.close()

    RAG_V2_PATH.write_text(json.dumps(rag_map, ensure_ascii=False, indent=2), encoding="utf-8")
    tr_hits = sum(1 for r in tr_rows if rag_map.get(str(r["id"]), ""))
    va_hits = sum(1 for r in va_rows if rag_map.get(str(r["id"]), ""))
    print(
        f"[Stage 1] Built {RAG_V2_PATH} in {time.monotonic()-t0:.1f}s | "
        f"train hits={tr_hits}/{len(tr_rows)} ({100*tr_hits/len(tr_rows):.1f}%), "
        f"val hits={va_hits}/{len(va_rows)} ({100*va_hits/len(va_rows):.1f}%)",
        flush=True,
    )


def _run_quick_bench_branch(
    stage_label: str,
    run_name: str,
    use_evidence: bool,
    force_retrain: bool = False,
) -> Path:
    run_dir = RUNS_DIR / run_name
    best_adapter = run_dir / "best_adapter"
    sentinel = run_dir / "TRAIN_COMPLETE.json"

    if sentinel.is_file() and (best_adapter / "adapter_model.safetensors").is_file() and not force_retrain:
        print(f"\n[{stage_label}] Reusing completed adapter -> {best_adapter}", flush=True)
        return best_adapter

    print("\n" + "=" * 78)
    print(f"[{stage_label}] TRAINING {run_name} (1,190 train / 298 val, 672px, 2 epochs)")
    print("=" * 78, flush=True)

    cmd = [
        sys.executable,
        str(LAB_DIR / "quick_bench.py"),
        "--model-dir", str(MODEL_DIR),
        "--split", "50",
        "--run-name", run_name,
        "--epochs", "2",
        "--max-side", "672",
        "--grad-accum", "8",
        "--lr", "1e-4",
        "--lr-merger", "3e-5",
        "--lora-r", "32",
        "--lora-alpha", "64",
        "--lora-dropout", "0.10",
        "--label-smoothing", "0.08",
        "--p-shuffle", "1.0",
        "--tta-shifts", "0",
        "--skip-zero-shot",
        "--low-vram", "auto",
        "--seed", "42",
    ]
    if use_evidence:
        cmd.extend(["--ocr-cache", str(OCR_PATH), "--rag-cache", str(RAG_V2_PATH)])

    t0 = time.monotonic()
    subprocess.check_call(cmd, cwd=str(LAB_DIR))
    el_min = (time.monotonic() - t0) / 60.0

    if not (best_adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Training finished but adapter missing at {best_adapter}")

    sentinel.write_text(
        json.dumps({"run_name": run_name, "elapsed_min": round(el_min, 2), "evidence": use_evidence}, indent=2),
        encoding="utf-8",
    )
    print(f"[{stage_label}] Completed in {el_min:.2f} min -> {best_adapter}", flush=True)
    return best_adapter


def stage4_multi_expert_fusion(
    adapter_vision: Path,
    adapter_evidence: Path,
    force_rescore: bool = False,
) -> dict:
    print("\n" + "=" * 78)
    print("[STAGE 4] MULTI-EXPERT VAL TTA SCORING & 5-FOLD OOF RAG-AWARE FUSION (n=298)")
    print("=" * 78, flush=True)

    # Set offline env before importing quick_bench / run_adaptive_multi_expert
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from eval_adaptive_fusion_val_9b import eval_oof_global_fusion, eval_oof_group_aware_fusion
    from quick_bench import load_model
    from run_adaptive_multi_expert import (
        compute_router_signals,
        eval_metrics,
        fit_fusion_params,
        score_rows_tta,
        swap_adapter_weights,
    )

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    va_rows = load_jsonl(VAL_PATH)
    for r in va_rows:
        r["category"] = tag_category_v2(r)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_ocr = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    val_rag = json.loads(RAG_V2_PATH.read_text(encoding="utf-8"))

    z0_p = OUT_DIR / "val_z0_primary.npy"
    zhr_p = OUT_DIR / "val_z_highres896.npy"
    zev_p = OUT_DIR / "val_z_evidence.npy"

    need_score = force_rescore or not (z0_p.is_file() and zhr_p.is_file() and zev_p.is_file())
    peak_vram = 0.0
    if need_score:
        base, processor, option_ids, compute_dtype = load_model(
            MODEL_DIR,
            for_training=False,
            lora_r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            tune_merger=False,
            low_vram_mode="auto",
        )
        peft_cfg = PeftConfig.from_pretrained(str(adapter_vision))
        model = get_peft_model(base, peft_cfg)
        swap_adapter_weights(model, adapter_vision)
        torch.cuda.reset_peak_memory_stats()

        if force_rescore or not z0_p.is_file():
            z0, _ = score_rows_tta(
                model, processor, va_rows, option_ids, 672, compute_dtype,
                shifts=[0], tag="Ornith-1.5-9B Primary 672px",
            )
            np.save(z0_p, z0)
        else:
            z0 = np.load(z0_p)

        if force_rescore or not zhr_p.is_file():
            z_hr, _ = score_rows_tta(
                model, processor, va_rows, option_ids, 896, compute_dtype,
                shifts=[0, 2, 4], tag="Ornith-1.5-9B HighRes 896px TTA",
            )
            np.save(zhr_p, z_hr)
        else:
            z_hr = np.load(zhr_p)

        if force_rescore or not zev_p.is_file():
            swap_adapter_weights(model, adapter_evidence)
            z_ev, _ = score_rows_tta(
                model, processor, va_rows, option_ids, 672, compute_dtype,
                shifts=[0, 2, 4], ocr_map=val_ocr, rag_map=val_rag, tag="Ornith-1.5-9B Evidence RAG-v2 TTA",
            )
            np.save(zev_p, z_ev)
        else:
            z_ev = np.load(zev_p)

        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
    else:
        z0 = np.load(z0_p)
        z_hr = np.load(zhr_p)
        z_ev = np.load(zev_p)
        print("[Stage 4] Loaded cached Ornith-1.5-9B val logits from disk.", flush=True)

    print("\n=== 1. ORNITH-1.5-9B STANDALONE BRANCHES (40% TRAIN / n=298 VAL) ===", flush=True)
    m_z0 = eval_metrics(z0, va_rows, "Ornith-1.5-9B Primary Backbone (672px, shift=0)")
    m_hr = eval_metrics(z_hr, va_rows, "Ornith-1.5-9B Branch A High-Res (896px + TTA [0,2,4])")
    m_ev = eval_metrics(z_ev, va_rows, "Ornith-1.5-9B Branch B Evidence (OCR + RAG v2 + TTA [0,2,4])")

    val_sig = compute_router_signals(z0, va_rows, val_rag)
    presets = [
        ("Conservative (~35% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~50% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print("\n=== 2. ORNITH-1.5-9B STANDARD 5-FOLD OOF MULTI-EXPERT FUSION ===", flush=True)
    res_global = eval_oof_global_fusion(
        z0, [z0, z_hr, z_ev], va_rows, val_labels, val_sig, cv_splits, presets, "Ornith-9B Global"
    )

    rag_fired_mask = np.array([bool(val_rag.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    flora_geo_mask = np.array([r.get("category") in ("flora_fauna", "geo_culture") for r in va_rows], dtype=bool)

    print(f"\n=== 3. ORNITH-1.5-9B RAG-AWARE & CAT-AWARE 5-FOLD OOF FUSION (RAG={rag_fired_mask.sum()}, Flora+Geo={flora_geo_mask.sum()}) ===", flush=True)
    res_rag = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "Ornith-9B RAG-Aware"
    )
    res_cat = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], flora_geo_mask, va_rows, val_labels, val_sig, cv_splits, presets, "Ornith-9B Cat-Aware"
    )

    temps_all, w_all = fit_fusion_params([z0, z_hr, z_ev], val_labels)
    temps_rag, w_rag = fit_fusion_params(
        [z0[rag_fired_mask], z_hr[rag_fired_mask], z_ev[rag_fired_mask]], val_labels[rag_fired_mask]
    )
    temps_norag, w_norag = fit_fusion_params(
        [z0[~rag_fired_mask], z_hr[~rag_fired_mask], z_ev[~rag_fired_mask]], val_labels[~rag_fired_mask]
    )

    report = {
        "model": REPO_ID,
        "split": "40% train / 10% val (1,190 train / 298 val = split_50pct)",
        "rag_version": "SurgicalVisualRAGv2 (4-stage + FTS5 Latin)",
        "baseline_qwen9b_50pct": {
            "primary_acc": 75.17, "primary_nll": 0.8103,
            "highres_acc": 78.52, "highres_nll": 0.7048,
            "evidence_acc": 77.85, "evidence_nll": 0.7077,
            "balanced_oof_acc": 80.54, "balanced_oof_nll": 0.6637,
            "full_fusion_oof_acc": 80.20, "full_fusion_oof_nll": 0.6270,
            "rag_aware_full_oof_acc": 79.53, "rag_aware_full_oof_nll": 0.6231,
        },
        "standalone_ornith15_9b": {
            "primary": {"acc": round(m_z0[0] * 100, 2), "nll": round(m_z0[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_z0[2].items()}},
            "highres_tta": {"acc": round(m_hr[0] * 100, 2), "nll": round(m_hr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_hr[2].items()}},
            "evidence_tta": {"acc": round(m_ev[0] * 100, 2), "nll": round(m_ev[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_ev[2].items()}},
        },
        "results_global": res_global,
        "results_rag_aware": res_rag,
        "results_cat_aware": res_cat,
        "full_fusion_weights": {"primary": round(w_all[0], 4), "highres_tta": round(w_all[1], 4), "evidence_tta": round(w_all[2], 4)},
        "rag_aware_weights": {
            "rag_fired": {"primary": round(w_rag[0], 4), "highres_tta": round(w_rag[1], 4), "evidence_tta": round(w_rag[2], 4)},
            "no_rag": {"primary": round(w_norag[0], 4), "highres_tta": round(w_norag[1], 4), "evidence_tta": round(w_norag[2], 4)},
        },
        "full_fusion_temps": [round(x, 4) for x in temps_all],
        "peak_vram_gb": round(peak_vram, 2),
        "stage4_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }

    # Section 4: Zero-Cost Cross-Model Ensemble with saved Qwen3.5-9B (same 298 val!)
    q9_hr_p = DIR_QWEN9B_50 / "val_z_highres896.npy"
    q9_ev_p = DIR_QWEN9B_50 / "val_z_evidence.npy"
    if q9_hr_p.is_file() and q9_ev_p.is_file():
        q9_hr = np.load(q9_hr_p)
        q9_ev = np.load(q9_ev_p)
        print("\n=== 4. CROSS-MODEL ENSEMBLE: ORNITH-1.5-9B + QWEN3.5-9B (5-FOLD OOF, n=298) ===", flush=True)
        ens_list = [z_hr, z_ev, q9_hr, q9_ev]
        res_ens_global = eval_oof_global_fusion(
            z0, ens_list, va_rows, val_labels, val_sig, cv_splits, [presets[-1]], "Ornith9B+Qwen9B Global"
        )
        res_ens_rag = eval_oof_group_aware_fusion(
            z0, ens_list, rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, [presets[-1]], "Ornith9B+Qwen9B RAG-Aware"
        )
        temps_ens, w_ens = fit_fusion_params(ens_list, val_labels)
        report["ensemble_ornith9b_plus_qwen9b"] = {
            "global": res_ens_global,
            "rag_aware": res_ens_rag,
            "weights": {
                "ornith9b_highres_tta": round(w_ens[0], 4),
                "ornith9b_evidence_tta": round(w_ens[1], 4),
                "qwen9b_highres_tta": round(w_ens[2], 4),
                "qwen9b_evidence_tta": round(w_ens[3], 4),
            },
            "temps": [round(x, 4) for x in temps_ens],
        }
        print(f"Ornith9B + Qwen9B Weights: {report['ensemble_ornith9b_plus_qwen9b']['weights']}", flush=True)

    out_json = OUT_DIR / "report_40pct_ornith15_9b.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Stage 4] Done in {report['stage4_elapsed_min']:.2f} min | Peak VRAM={peak_vram:.2f} GB -> {out_json}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Ornith-1.5-9B 40%-Train Full Latest Architecture Pipeline")
    p.add_argument("--force-rag", action="store_true", help="Rebuild Surgical RAG v2 cache even if present")
    p.add_argument("--force-retrain", action="store_true", help="Retrain Vision & Evidence adapters even if completed")
    p.add_argument("--force-rescore", action="store_true", help="Re-run Stage 4 Val TTA scoring even if .npy cached")
    p.add_argument("--vision-only", action="store_true", help="Stop after Stage 2 Vision Specialist (~68 min)")
    args = p.parse_args()

    t_all = time.monotonic()
    print("=" * 78)
    print("ORNITH-1.5-9B — 40% TRAIN (1,190) / 10% VAL (298) LATEST ARCHITECTURE RUNNER")
    print("=" * 78, flush=True)

    stage0_download_and_verify()
    stage1_build_rag_v2_cache(force=args.force_rag)
    adapter_vision = _run_quick_bench_branch(
        "STAGE 2: BRANCH A (VISION)", RUN_VISION_NAME, use_evidence=False, force_retrain=args.force_retrain
    )
    if args.vision_only:
        print(f"\n--vision-only complete in {(time.monotonic()-t_all)/60:.2f} min.", flush=True)
        return

    adapter_evidence = _run_quick_bench_branch(
        "STAGE 3: BRANCH B (EVIDENCE + RAG v2)", RUN_EVIDENCE_NAME, use_evidence=True, force_retrain=args.force_retrain
    )
    stage4_multi_expert_fusion(adapter_vision, adapter_evidence, force_rescore=args.force_rescore)

    total_min = (time.monotonic() - t_all) / 60.0
    print("\n" + "=" * 78)
    print(f"ALL STAGES COMPLETE IN {total_min:.2f} MIN ({total_min/60:.2f} HRS)")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
