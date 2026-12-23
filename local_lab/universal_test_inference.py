"""
Universal Trained-Session Test Inference & Cross-Session Ensemble Engine (RTX 5060 Ti 8GB)
==========================================================================================
Plug in ANY trained model session (local_lab/runs/*, downloaded Colab/Kaggle adapters,
or Kaggle inference_manifest.json packages) and run upgraded Offline Bangla OCR v3 +
3-Source Offline Multimodal RAG v3 + Adaptive Prob-Cyclic TTA + Strict 5-Fold OOF
Cross-Session Calibrated Ensemble!

Supported Trained Model Families (auto-detected from adapter_config.json / config.json):
  1. Qwen3.5 (`Qwen3.5-9B`, `Ornith-1.5-9B`, `Qwen3.5-4B`, `Qwen3.5-27B`)
  2. Qwen3-VL (`unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`, `Qwen3-VL-8B-Instruct`)
  3. CulturalPangea-7B (`LlavaNextForConditionalGeneration`)
  4. BanglaVLM-v2 (`HuggingFaceTB/SmolVLM2-2.2B-Instruct` + merged Bayanno LoRA)
  5. TigerLLM-12B-it (`Gemma3ForConditionalGeneration`)

Key Features:
  - Computes/reuses upgraded `ocr_v3` and `rag_v3` caches ONCE across EVERY trained session!
  - 8GB-VRAM-Safe Windows WDDM Loader (`CpuEmbedProxy` + exact 5-row `OptionOnlyLMHead` +
    seek-safe safetensors reader + OOM side fallback + verified non-zero LoRA weight check).
  - Exact per-family prompt matching so each trained session sees its native prompt template.
  - Crash-safe shift checkpointing every 100 rows (`universal_inference/sessions/<name>/`).
  - Strict 5-Fold OOF Cross-Session Calibration comparing Global vs RAG-Aware vs
    Category-Aware ensembles (+ optional Offline Visual-RAG & Train-kNN auxiliary signals).
  - Verified 1-to-1 `sample_submission.csv` export for BOTH individual sessions and ensemble!

Usage Examples:
  # 1. List all auto-discovered trained sessions on disk:
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/universal_test_inference.py --list-sessions

  # 2. Evaluate a trained session on 596 Fold-0 Val rows (fast ~6-15 min) with OCR v3 + RAG v3:
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/universal_test_inference.py --session qwen35_9b_10ep_evidence_live --split val

  # 3. Run full 3,947-row Test Inference on a trained session (or custom adapter path):
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/universal_test_inference.py --session qwen35_9b_10ep_evidence_live --split both --mode adaptive
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/universal_test_inference.py --session "C:/Users/User/Downloads/final_adapter-20261210T210246Z-1-001/final_adapter" --split both

  # 4. Run Strict 5-Fold OOF Cross-Session Calibration & Export Final Ensemble Submission:
  d:/Ruet/.venv/Scripts/python.exe d:/Ruet/local_lab/universal_test_inference.py --ensemble
"""

import argparse
import csv
import gc
import json
import math
import os
import re
import struct
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Keep offline by default for zero accidental downloads on local runs
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from accelerate.hooks import remove_hook_from_module
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaNextForConditionalGeneration,
)
import transformers.modeling_utils as _tmu

# Prevent Windows WDDM VRAM warmup spike
_tmu.caching_allocator_warmup = lambda *a, **kw: None

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
MODELS_DIR = LAB_DIR / "models"
RUNS_DIR = LAB_DIR / "runs"
DOWNLOADS_DIR = Path(r"C:\Users\User\Downloads")

UI_ROOT = LAB_DIR / "universal_inference"
SESSIONS_DIR = UI_ROOT / "sessions"
SUBMISSIONS_ALL_DIR = Path(r"d:\Ruet\submissions_all_models")
ENSEMBLE_SUB_PATH = Path(r"d:\Ruet\submission_universal_ensemble.csv")

VAL_596_PATH = SPLITS_DIR / "split_100pct_val.jsonl"
TEST_JSONL_PATH = DATA_DIR / "test.jsonl"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

LETTERS = "ABCDE"
WS_RE = re.compile(r"\s+")
CATEGORY_PATTERNS = [
    ("ocr",         re.compile(r"লেখা|লিখিত|ব্যানার|সাইনবোর্ড|ফলক|নামফলক|পোস্টার|অক্ষর|শিরোনাম|স্লোগান|বিজ্ঞাপন|জার্সি|বইয়ের নাম|বইয়ের নাম|লোগো")),
    ("spatial_lr",  re.compile(r"বাম|বাঁ|ডান|বামপাশ|ডানপাশ|বামদিক|ডানদিক|বাঁয়ে|বাঁয়ে|ডানে|মাঝখানে|সামনের সারি|পেছনের সারি")),
    ("geo_culture", re.compile(r"জেলা|বিভাগ|উপজেলা|ঝরনা|জলপ্রপাত|নদী|পাহাড়|পাহাড়|স্মৃতিসৌধ|ভাস্কর্য|মন্দির|মসজিদ|প্রাসাদ|দুর্গ|বিশ্ববিদ্যালয়|বিশ্ববিদ্যালয়|উৎসব|ধর্মীয়|ধর্মীয়|মুক্তিযুদ্ধ|জাতীয়|জাতীয়|ঐতিহ্য|ইতিহাস")),
    ("people",      re.compile(r"অভিনেতা|অভিনেত্রী|গায়ক|গায়ক|শিল্পী|কবি|লেখক|বিজ্ঞানী|খেলোয়াড়|খেলোয়াড়|ক্রিকেটার|ব্যক্তিটি কে|ইনি কে|চিত্রশিল্পী|বীরশ্রেষ্ঠ|সংগীতশিল্পী")),
    ("flora_fauna", re.compile(r"পাখি|মাছ|গাছ|ফুল|ফল|শাক|সবজি|ফসল|পিঠা|মিষ্টি|খাবার|জাল|নৌকা|প্রাণী|সাপ|উদ্ভিদ|বৈজ্ঞানিক নাম")),
]

SYSTEM_PROMPT_BN = (
    "আপনি একজন বাংলাদেশি সংস্কৃতি, ইতিহাস, ভূগোল, দৈনন্দিন জীবন ও দৃশ্য-বিশ্লেষণে দক্ষ এআই সহায়ক। "
    "ছবির সূক্ষ্ম দৃশ্যমান উপাদান, বাম-ডান ও অবস্থানগত সম্পর্ক, যেকোনো বাংলা বা ইংরেজি লেখা/সাইনবোর্ড/ব্যানার "
    "এবং বাংলাদেশি সাংস্কৃতিক প্রেক্ষাপট মনোযোগ দিয়ে বিশ্লেষণ করুন। "
    "প্রদত্ত অফলাইন OCR লেখা বা উইকিপিডিয়া তথ্যকোষ সহায়ক সূত্র হিসেবে ব্যবহার করুন, তবে সর্বদা ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে সবচেয়ে সঠিক উত্তর বেছে নিন।"
)
EVIDENCE_SYSTEM_PROMPT_EN = (
    "You are an expert in Bangladeshi culture, visual reasoning, and Bengali VQA. "
    "Use any provided OCR text or Wikipedia facts alongside the image to choose the single best answer (A, B, C, D, or E)."
)

# Verified local base-model aliases for automatic offline resolution
BASE_MODEL_ALIASES = {
    "qwen3.5-9b": MODELS_DIR / "Qwen3.5-9B",
    "qwen/qwen3.5-9b": MODELS_DIR / "Qwen3.5-9B",
    "ornith-1.5-9b": MODELS_DIR / "Ornith-1.5-9B",
    "qwen3.5-4b": MODELS_DIR / "Qwen3.5-4B",
    "qwen/qwen3.5-4b": MODELS_DIR / "Qwen3.5-4B",
    "culturalpangea-7b-hf": MODELS_DIR / "CulturalPangea-7B-hf",
    "neulab/culturalpangea-7b": MODELS_DIR / "CulturalPangea-7B-hf",
    "qwen3-vl-8b-instruct-bnb-4bit": MODELS_DIR / "Qwen3-VL-8B-Instruct-bnb-4bit",
    "unsloth/qwen3-vl-8b-instruct-unsloth-bnb-4bit": MODELS_DIR / "Qwen3-VL-8B-Instruct-bnb-4bit",
    "qwen/qwen3-vl-8b-instruct": MODELS_DIR / "Qwen3-VL-8B-Instruct-bnb-4bit",
}
BANGLAVLM_V2_ADAPTER_ID = "bhaskar1707/smolvlm2-bangla-bayanno-chitrojera-lora"

# Balanced adaptive router defaults (t_router=1.0 for label-smoothed models; 1.80 for sharp 4-ep Qwen3-VL)
DEFAULT_ROUTER = dict(t_router=1.00, tau_conf=0.86, tau_ent=0.44, tau_margin=0.60, benefit_cap=0.92)
DEFAULT_TTA_SHIFTS = [0, 2, 4]
DEFAULT_TTA_TEMP = 1.40


# ==============================================================================
# LOGGING & CORE MATH UTILITIES
# ==============================================================================

class LiveLogger:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = out_dir / "infer_live.log"
        self.status_path = out_dir / "live_status.json"
        self._fh = self.log_path.open("a", encoding="utf-8", buffering=1)

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def write_status(self, payload: dict) -> None:
        payload = {**payload, "updated_at": datetime.now().isoformat(timespec="seconds")}
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.status_path)

    def close(self) -> None:
        self._fh.close()


def norm_bn(s: str) -> str:
    return WS_RE.sub(" ", unicodedata.normalize("NFC", str(s or ""))).strip()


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


def load_rgb_image(rel_path: str, max_side: int) -> Image.Image:
    p = Path(rel_path)
    full = p if p.is_absolute() else (DATA_DIR / p)
    if not full.is_file():
        full = DATA_DIR / "images" / "test" / p.name
    if not full.is_file():
        return Image.new("RGB", (max_side, max_side), (255, 255, 255))
    with Image.open(full) as f:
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
    out = {**row, "options_bn": [row["options_bn"][(p + s) % 5] for p in range(5)]}
    if "answer" in row and row["answer"] in LETTERS:
        out["answer"] = LETTERS[(LETTERS.index(row["answer"]) - s) % 5]
    return out


def unpermute_cyclic_logits(logits_np: np.ndarray, shift: int) -> np.ndarray:
    s = shift % 5
    if s == 0:
        return logits_np
    return logits_np[..., [(j - s) % 5 for j in range(5)]]


def center_logits_np(z: np.ndarray) -> np.ndarray:
    z = np.nan_to_num(z.astype(np.float32), nan=0.0, posinf=20.0, neginf=-20.0)
    return z - z.mean(axis=-1, keepdims=True)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = np.nan_to_num(z.astype(np.float64), nan=0.0, posinf=20.0, neginf=-20.0)
    z_s = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z_s)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def can_rotate_options(row: dict) -> bool:
    """Avoid cyclic rotation if an option references another letter/position like 'উপরের সবগুলো'."""
    bad = ("উপরের সব", "সবগুলো", "কোনটিই নয়", "কোনোটিই নয়", "কোনটিই নয়", "কোনোটিই নয়", "ক ও খ", "A ও B", "উভয়ই", "উভয়ই")
    for opt in row.get("options_bn", []):
        s = norm_bn(opt)
        if any(b in s for b in bad):
            return False
    return True


def eval_metrics_summary(logits: np.ndarray, rows: list[dict], title: str = "") -> dict:
    labels = np.array([LETTERS.index(r["answer"]) for r in rows], dtype=np.int64)
    z = center_logits_np(logits)
    preds = z.argmax(axis=1)
    acc = float((preds == labels).mean())
    nll = float(F.cross_entropy(torch.from_numpy(z), torch.from_numpy(labels)).item())
    cats = {}
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        idx = [i for i, r in enumerate(rows) if r.get("category") == cat]
        if idx:
            cats[cat] = round(float((preds[idx] == labels[idx]).mean()) * 100.0, 2)
    if title:
        print(
            f"  {title:<50} | Acc={acc*100:6.2f}% | NLL={nll:.4f} | "
            f"ocr={cats.get('ocr',0):5.1f}% spa={cats.get('spatial_lr',0):5.1f}% "
            f"flo={cats.get('flora_fauna',0):5.1f}% geo={cats.get('geo_culture',0):5.1f}% "
            f"ppl={cats.get('people',0):5.1f}% gen={cats.get('general',0):5.1f}%",
            flush=True,
        )
    return {"acc": round(acc * 100.0, 2), "nll": round(nll, 4), "cats": cats}


# ==============================================================================
# AUTO-DISCOVERY OF TRAINED SESSIONS & CACHE RESOLUTION
# ==============================================================================

@dataclass
class SessionSpec:
    name: str
    adapter_dir: str
    base_model: str
    family: str           # qwen3_5 | qwen3_vl | llava_next | smolvlm | gemma3
    prompt_style: str     # qwen35_evidence | qwen3vl_colab | cp7b_evidence | cp7b_vision | smolvlm_evidence | gemma3_evidence
    primary_side: int
    expert_side: int
    is_evidence_trained: bool
    lora_r: int = 0
    size_mb: float = 0.0


def resolve_base_model(raw_base: str, adapter_dir: Path) -> str:
    """Resolve base_model_name_or_path to local d:/Ruet/local_lab/models/<name> when available."""
    raw = str(raw_base or "").strip()
    if raw and Path(raw).is_dir():
        return str(Path(raw).resolve())

    low = raw.lower().replace("\\", "/")
    if low in BASE_MODEL_ALIASES and BASE_MODEL_ALIASES[low].is_dir():
        return str(BASE_MODEL_ALIASES[low])
    base_tail = low.rsplit("/", 1)[-1]
    if base_tail in BASE_MODEL_ALIASES and BASE_MODEL_ALIASES[base_tail].is_dir():
        return str(BASE_MODEL_ALIASES[base_tail])

    # Search local_lab/models by case-insensitive folder match
    if MODELS_DIR.is_dir():
        for d in MODELS_DIR.iterdir():
            if d.is_dir() and (d.name.lower() == base_tail or base_tail in d.name.lower() or d.name.lower() in low):
                return str(d)

    # Check if adapter_dir itself sits inside a Kaggle manifest folder with base model info
    return raw


def detect_family_and_prompt(base_model: str, adapter_dir: Path, session_name: str) -> tuple[str, str, int, int, bool]:
    low_b = base_model.lower()
    low_s = f"{session_name} {adapter_dir}".lower()

    # Check config.json model_type if local directory exists
    model_type = ""
    cfg_p = Path(base_model) / "config.json"
    if cfg_p.is_file():
        try:
            model_type = str(json.loads(cfg_p.read_text(encoding="utf-8")).get("model_type", "")).lower()
        except Exception:
            pass

    is_ev = any(k in low_s for k in ("evidence", "paddleocr", "surgicalrag", "hybridrag", "ocr"))

    if "qwen3_vl" in model_type or "qwen3-vl" in low_b or "qwen3_vl" in low_b:
        return "qwen3_vl", "qwen3vl_colab", 448, 560, is_ev
    if "llava_next" in model_type or "culturalpangea" in low_b or "cp7b" in low_s:
        pstyle = "cp7b_evidence" if is_ev else "cp7b_vision"
        return "llava_next", pstyle, 672, 672, is_ev
    if "smolvlm" in model_type or "smolvlm" in low_b or "banglavlm" in low_s:
        return "smolvlm", "smolvlm_evidence", 768, 768, True
    if "gemma3" in model_type or "tigerllm" in low_b or "gemma-3" in low_b:
        return "gemma3", "gemma3_evidence", 896, 896, is_ev
    # Default: Qwen3.5 / Ornith-1.5 family
    return "qwen3_5", "qwen35_evidence", 672, 896, is_ev


def sanitize_session_name(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return s[:72] if s else "session"


def spec_from_adapter_dir(adapter_dir: Path, custom_name: str = "") -> SessionSpec:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    raw_base = cfg.get("base_model_name_or_path", "")
    base_resolved = resolve_base_model(raw_base, adapter_dir)

    if custom_name:
        sname = sanitize_session_name(custom_name)
    else:
        # Build readable name from parent folder + adapter leaf (if leaf isn't just best_adapter)
        leaf = adapter_dir.name
        parent = adapter_dir.parent.name
        if leaf in ("best_adapter", "final_adapter", "student_adapter", "adapter"):
            sname = sanitize_session_name(parent)
        else:
            sname = sanitize_session_name(f"{parent}__{leaf}")

    fam, pstyle, pside, eside, is_ev = detect_family_and_prompt(base_resolved, adapter_dir, sname)
    w_file = adapter_dir / "adapter_model.safetensors"
    mb = round(w_file.stat().st_size / 1e6, 1) if w_file.is_file() else 0.0
    return SessionSpec(
        name=sname,
        adapter_dir=str(adapter_dir.resolve()),
        base_model=base_resolved,
        family=fam,
        prompt_style=pstyle,
        primary_side=pside,
        expert_side=eside,
        is_evidence_trained=is_ev,
        lora_r=int(cfg.get("r", 0)),
        size_mb=mb,
    )


def discover_all_sessions() -> dict[str, SessionSpec]:
    """Auto-discover all saved trained adapters in d:/Ruet/local_lab/runs and Downloads."""
    found: dict[str, SessionSpec] = {}
    search_roots = [RUNS_DIR]
    if DOWNLOADS_DIR.is_dir():
        search_roots.append(DOWNLOADS_DIR)

    for root in search_roots:
        if not root.is_dir():
            continue
        for acfg in sorted(root.rglob("adapter_config.json")):
            if not (acfg.parent / "adapter_model.safetensors").is_file():
                continue
            try:
                spec = spec_from_adapter_dir(acfg.parent)
                key = spec.name
                if key in found:
                    key = sanitize_session_name(f"{spec.name}_{len(found)}")
                    spec.name = key
                found[key] = spec
            except Exception:
                continue
    return found


def resolve_ocr_rag_paths(split: str, smoke: bool = False) -> tuple[Path | None, Path | None, str]:
    """Prefer upgraded OCR v3 + RAG v3 caches; cleanly fall back to v1 caches if v3 not yet built."""
    if split == "val":
        ocr_cands = [
            CACHE_DIR / ("ocr_v3_val596_smoke.json" if smoke else "ocr_v3_val596.json"),
            CACHE_DIR / "ocr_v3_val596.json",
            CACHE_DIR / "hybrid_paddle_ocr_100pct.json",
        ]
        rag_cands = [
            CACHE_DIR / ("rag_v3_val596_smoke.json" if smoke else "rag_v3_val596.json"),
            CACHE_DIR / "rag_v3_val596.json",
            LAB_DIR / "rag_v2_eval_9b" / "rag_v2_val_596.json",
            CACHE_DIR / "rag_surgical_100pct.json",
        ]
    else:
        ocr_cands = [
            CACHE_DIR / ("ocr_v3_test_smoke.json" if smoke else "ocr_v3_test_full.json"),
            CACHE_DIR / "ocr_v3_test_full.json",
            CACHE_DIR / "hybrid_paddle_ocr_test_full.json",
        ]
        rag_cands = [
            CACHE_DIR / ("rag_v3_test_smoke.json" if smoke else "rag_v3_test_full.json"),
            CACHE_DIR / "rag_v3_test_full.json",
            CACHE_DIR / "rag_surgical_test_full.json",
        ]

    ocr_p = next((p for p in ocr_cands if p.is_file()), None)
    rag_p = next((p for p in rag_cands if p.is_file()), None)
    tag = f"OCR={ocr_p.name if ocr_p else 'NONE'} | RAG={rag_p.name if rag_p else 'NONE'}"
    return ocr_p, rag_p, tag


# ==============================================================================
# SEEK-SAFE SAFETENSORS & 8GB-VRAM UNIVERSAL MODEL LOADER
# ==============================================================================

class _SeekSafeSlice:
    _DTYPE_MAP = {
        "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
        "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8,
    }

    def __init__(self, path: Path, data_base: int, meta: dict):
        self._path = path
        self._data_base = data_base
        self._meta = meta

    def get_shape(self) -> list[int]:
        return list(self._meta["shape"])

    def get_dtype(self) -> str:
        return self._meta["dtype"]

    def __getitem__(self, item):
        dt = self._DTYPE_MAP[self._meta["dtype"]]
        shape = list(self._meta["shape"])
        start, end = self._meta["data_offsets"]
        t = torch.empty(shape, dtype=dt)
        mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
        with self._path.open("rb") as fh:
            fh.seek(self._data_base + start)
            fh.readinto(mv)
        return t[item]


class _SeekSafeOpen:
    def __init__(self, filename, framework="pt", device="cpu", **kwargs):
        self._path = Path(filename)
        with self._path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            self._hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        self._data_base = 8 + hdr_len

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def keys(self):
        return [k for k in self._hdr.keys() if k != "__metadata__"]

    def metadata(self):
        return self._hdr.get("__metadata__", {})

    def get_slice(self, key):
        return _SeekSafeSlice(self._path, self._data_base, self._hdr[key])

    def get_tensor(self, key):
        return self.get_slice(key)[:]


def _read_safetensors_rows(path: Path, key: str, row_indices: list[int] | None = None) -> torch.Tensor:
    dtype_map = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4)}
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        meta = hdr[key]
        dt, elem_sz = dtype_map[meta["dtype"]]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        if row_indices is None:
            t = torch.empty(shape, dtype=dt)
            mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
            fh.seek(data_base + start)
            got = fh.readinto(mv)
            if got != (end - start):
                raise IOError(f"Short read for {key}: {got} != {end - start}")
            return t
        row_bytes = shape[1] * elem_sz
        out = torch.empty((len(row_indices), shape[1]), dtype=dt)
        out_u8 = out.view(torch.uint8).numpy()
        for k, rid in enumerate(row_indices):
            fh.seek(data_base + start + int(rid) * row_bytes)
            got = fh.readinto(memoryview(out_u8[k]).cast("B"))
            if got != row_bytes:
                raise IOError(f"Short row read for {key}[{rid}]")
        return out


def load_embed_and_option_head_from_disk(model_dir: Path, option_ids_list: list[int], compute_dtype):
    idx_path = model_dir / "model.safetensors.index.json"
    emb_key = "model.language_model.embed_tokens.weight"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        if emb_key not in wmap:
            cand = [k for k in wmap if k.endswith("embed_tokens.weight")]
            emb_key = cand[0]
        lm_key = "lm_head.weight" if "lm_head.weight" in wmap else emb_key
        emb_file = model_dir / wmap[emb_key]
        lm_file = model_dir / wmap[lm_key]
    else:
        single = model_dir / "model.safetensors"
        emb_file = lm_file = single
        with single.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            keys = set(json.loads(fh.read(hdr_len).decode("utf-8")).keys())
        if emb_key not in keys:
            cand = [k for k in keys if k.endswith("embed_tokens.weight")]
            emb_key = cand[0]
        lm_key = "lm_head.weight" if "lm_head.weight" in keys else emb_key

    w5 = _read_safetensors_rows(lm_file, lm_key, option_ids_list).to("cuda:0", dtype=compute_dtype)
    emb_w = _read_safetensors_rows(emb_file, emb_key, row_indices=None)
    return emb_w, w5


class CpuEmbedProxy(nn.Module):
    """Keeps giant vocabulary embeddings in CPU RAM and transfers only sequence activations to GPU."""
    def __init__(self, weight_cpu: torch.Tensor, padding_idx: int | None = None, target_device: str = "cuda:0"):
        super().__init__()
        self.register_buffer("weight", weight_cpu.detach().to("cpu").contiguous(), persistent=False)
        self.padding_idx = padding_idx
        self.target_device = torch.device(target_device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.to("cpu"), self.weight, self.padding_idx)
        return out.to(self.target_device, non_blocking=True)


class OptionOnlyLMHead(nn.Module):
    """Projects only hidden states onto the exact 5 A-E option rows (~40 KB VRAM instead of ~1.5 GB)."""
    def __init__(self, w5: torch.Tensor):
        super().__init__()
        self.register_buffer("w5", w5.detach().contiguous(), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.to(self.w5.dtype), self.w5)


def _attach_lora_verified(base_model, adapter_dir: Path, compute_dtype: torch.dtype, logger: LiveLogger):
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_cfg = LoraConfig(
        r=int(acfg["r"]),
        lora_alpha=int(acfg["lora_alpha"]),
        lora_dropout=float(acfg.get("lora_dropout", 0.0)),
        bias=acfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=acfg["target_modules"],
    )
    model = get_peft_model(base_model, lora_cfg)
    adapter_state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    res = set_peft_model_state_dict(model, adapter_state)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys ({len(unexpected)}): {unexpected[:5]}")

    lora_params = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    assert len(lora_params) == len(adapter_state), (
        f"LoRA count mismatch: model has {len(lora_params)}, file has {len(adapter_state)}"
    )
    for _, p in lora_params:
        p.data = p.data.to(device="cuda:0", dtype=compute_dtype)
        p.requires_grad = False
    b_norms = [float(p.float().norm().item()) for n, p in lora_params if "lora_B" in n]
    max_b = max(b_norms) if b_norms else 0.0
    file_b = [float(v.float().norm().item()) for k, v in adapter_state.items() if "lora_B" in k]
    max_file_b = max(file_b) if file_b else 0.0
    if max_file_b > 0.0:
        assert max_b > 0.0, "LoRA B norms are all 0.0 — adapter weights failed to load!"
    else:
        logger.log("[WARN] Adapter file on disk has all-zero lora_B weights (untrained/step-0 checkpoint)!")
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    del adapter_state
    gc.collect()
    torch.cuda.empty_cache()
    logger.log(
        f"[Loader] Verified {len(lora_params)} LoRA tensors (max_B_norm={max_b:.4f}) | "
        f"VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB"
    )
    return model


def load_session_model(spec: SessionSpec, logger: LiveLogger):
    """Universal 8GB-VRAM-Safe loader supporting all 5 trained model families."""
    t0 = time.monotonic()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base_path = Path(spec.base_model)
    adapter_dir = Path(spec.adapter_dir)
    is_local_base = base_path.is_dir()

    logger.log(f"[Loader] Session='{spec.name}' | family={spec.family} | prompt={spec.prompt_style}")
    logger.log(f"[Loader] Base='{spec.base_model}' | Adapter='{adapter_dir}' | dtype={compute_dtype}")

    # Load processor (prefer adapter_dir if it has tokenizer/processor files, else base)
    proc_src = str(adapter_dir) if (adapter_dir / "preprocessor_config.json").is_file() else spec.base_model
    processor = AutoProcessor.from_pretrained(proc_src, local_files_only=is_local_base)
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"

    raw_option_ids = []
    for ch in LETTERS:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected single token for '{ch}', got {ids}")
        raw_option_ids.append(int(ids[0]))

    # ------------------------------------------------------------------
    # FAMILY 1: Qwen3-VL-8B Pre-quantized Unsloth 4-bit
    # ------------------------------------------------------------------
    if spec.family == "qwen3_vl":
        device_map = {
            "model.visual": 0,
            "model.language_model.embed_tokens": "cpu",
            "model.language_model.layers": 0,
            "model.language_model.norm": 0,
            "model.language_model.rotary_emb": 0,
            "lm_head": "cpu",
        }
        cfg = AutoConfig.from_pretrained(spec.base_model, local_files_only=is_local_base)
        if hasattr(cfg, "quantization_config") and isinstance(cfg.quantization_config, dict):
            cfg.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True
            skip = list(cfg.quantization_config.get("llm_int8_skip_modules") or [])
            for extra in ("model.visual", "model.visual.merger", "model.visual.deepstack_merger_list", "model.language_model.embed_tokens"):
                if extra not in skip:
                    skip.append(extra)
            cfg.quantization_config["llm_int8_skip_modules"] = skip

        load_kw = dict(
            config=cfg, local_files_only=is_local_base, dtype=compute_dtype,
            attn_implementation="sdpa", device_map=device_map, low_cpu_mem_usage=True, use_kernels=False,
        )
        try:
            base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)
        except TypeError:
            load_kw.pop("use_kernels", None)
            base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)

        remove_hook_from_module(base, recurse=True)
        if hasattr(base, "hf_device_map"):
            delattr(base, "hf_device_map")

        emb_mod = base.model.language_model.embed_tokens
        pad_idx = getattr(emb_mod, "padding_idx", None)
        emb_w = emb_mod.weight.detach().to("cpu", dtype=compute_dtype)
        w5 = base.lm_head.weight.detach()[raw_option_ids].to("cuda:0", dtype=compute_dtype)
        base.model.language_model.embed_tokens = CpuEmbedProxy(emb_w, pad_idx, "cuda:0")
        base.lm_head = OptionOnlyLMHead(w5)
        del emb_mod
        gc.collect()
        torch.cuda.empty_cache()

        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "image_grid_pinpoints"):
            cp_pinpoints = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
            processor.image_processor.image_grid_pinpoints = cp_pinpoints
            if hasattr(base, "config") and hasattr(base.config, "image_grid_pinpoints"):
                base.config.image_grid_pinpoints = cp_pinpoints
        model = _attach_lora_verified(base, adapter_dir, compute_dtype, logger)
        return model, processor, torch.arange(5, dtype=torch.long, device="cuda:0"), compute_dtype

    # ------------------------------------------------------------------
    # FAMILY 2: CulturalPangea-7B (LlavaNext)
    # ------------------------------------------------------------------
    if spec.family == "llava_next":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
            llm_int8_enable_fp32_cpu_offload=True,
        )
        device_map = {"": 0, "model.language_model.embed_tokens": "cpu", "lm_head": "cpu"}
        orig_so = _tmu.safe_open
        _tmu.safe_open = _SeekSafeOpen
        try:
            base = LlavaNextForConditionalGeneration.from_pretrained(
                spec.base_model, local_files_only=is_local_base, quantization_config=quant_cfg,
                dtype=compute_dtype, attn_implementation="sdpa", device_map=device_map, use_kernels=False,
            )
        finally:
            _tmu.safe_open = orig_so

        remove_hook_from_module(base, recurse=True)
        if hasattr(base, "hf_device_map"):
            delattr(base, "hf_device_map")
        pad_idx = getattr(base.model.language_model.embed_tokens, "padding_idx", None)
        base.lm_head = nn.Identity()
        base.model.language_model.embed_tokens = nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

        emb_w, w5 = load_embed_and_option_head_from_disk(base_path, raw_option_ids, compute_dtype)
        base.lm_head = OptionOnlyLMHead(w5)
        base.model.language_model.embed_tokens = CpuEmbedProxy(emb_w, pad_idx, "cuda:0")
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "image_grid_pinpoints"):
            cp_pinpoints = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
            processor.image_processor.image_grid_pinpoints = cp_pinpoints
            if hasattr(base, "config") and hasattr(base.config, "image_grid_pinpoints"):
                base.config.image_grid_pinpoints = cp_pinpoints
        model = _attach_lora_verified(base, adapter_dir, compute_dtype, logger)
        return model, processor, torch.arange(5, dtype=torch.long, device="cuda:0"), compute_dtype

    # ------------------------------------------------------------------
    # FAMILY 3: BanglaVLM-v2 (SmolVLM2-2.2B Native BF16 + Merged Bayanno LoRA)
    # ------------------------------------------------------------------
    if spec.family == "smolvlm":
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
            processor.image_processor.size = {"longest_edge": spec.expert_side}
        load_kw = dict(dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa", use_kernels=False)
        try:
            base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)
        except TypeError:
            load_kw.pop("use_kernels", None)
            base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)
        try:
            peft_v2 = PeftModel.from_pretrained(base, BANGLAVLM_V2_ADAPTER_ID)
            base = peft_v2.merge_and_unload()
            del peft_v2
        except Exception as exc:
            logger.log(f"[WARN] Could not merge {BANGLAVLM_V2_ADAPTER_ID} ({exc}); continuing with base SmolVLM2.")
        w5 = base.lm_head.weight.detach()[raw_option_ids].clone().to("cuda:0", dtype=compute_dtype)
        base.lm_head = OptionOnlyLMHead(w5)
        base = base.to("cuda:0")
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "image_grid_pinpoints"):
            cp_pinpoints = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
            processor.image_processor.image_grid_pinpoints = cp_pinpoints
            if hasattr(base, "config") and hasattr(base.config, "image_grid_pinpoints"):
                base.config.image_grid_pinpoints = cp_pinpoints
        model = _attach_lora_verified(base, adapter_dir, compute_dtype, logger)
        return model, processor, torch.arange(5, dtype=torch.long, device="cuda:0"), compute_dtype

    # ------------------------------------------------------------------
    # FAMILY 4 & 5: Qwen3.5 (9B / Ornith-9B / 4B) & Gemma-3 (TigerLLM-12B-it)
    # ------------------------------------------------------------------
    use_low_vram = True
    if is_local_base and (base_path / "config.json").is_file():
        cm = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
        tcfg = cm.get("text_config", cm)
        hidden = int(tcfg.get("hidden_size", 4096))
        tied = bool(tcfg.get("tie_word_embeddings", cm.get("tie_word_embeddings", True)))
        use_low_vram = (hidden >= 3072) or (not tied)
        mtype = str(cm.get("model_type", "")).lower()
    else:
        mtype = spec.family

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head"],
        llm_int8_enable_fp32_cpu_offload=use_low_vram,
    )
    if use_low_vram and mtype == "qwen3_5":
        device_map = {
            "model.visual": 0,
            "model.language_model.embed_tokens": "cpu",
            "model.language_model.layers": 0,
            "model.language_model.norm": 0,
            "model.language_model.rotary_emb": 0,
            "lm_head": "cpu",
        }
    elif use_low_vram:
        device_map = {"": 0, "model.language_model.embed_tokens": "cpu", "lm_head": "cpu"}
    else:
        device_map = {"": 0}

    load_kw = dict(
        local_files_only=is_local_base, quantization_config=quant_cfg,
        dtype=compute_dtype, attn_implementation="sdpa", device_map=device_map, use_kernels=False,
    )
    try:
        base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        base = AutoModelForImageTextToText.from_pretrained(spec.base_model, **load_kw)

    if use_low_vram:
        remove_hook_from_module(base, recurse=True)
        if hasattr(base, "hf_device_map"):
            delattr(base, "hf_device_map")
        pad_idx = getattr(base.model.language_model.embed_tokens, "padding_idx", None)
        base.lm_head = nn.Identity()
        base.model.language_model.embed_tokens = nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

        emb_w, w5 = load_embed_and_option_head_from_disk(base_path, raw_option_ids, compute_dtype)
        base.lm_head = OptionOnlyLMHead(w5)
        base.model.language_model.embed_tokens = CpuEmbedProxy(emb_w, pad_idx, "cuda:0")
        option_ids = torch.arange(5, dtype=torch.long, device="cuda:0")
    else:
        option_ids = torch.tensor(raw_option_ids, dtype=torch.long, device="cuda:0")

    model = _attach_lora_verified(base, adapter_dir, compute_dtype, logger)
    logger.log(f"[Loader] Ready in {time.monotonic()-t0:.1f}s")
    return model, processor, option_ids, compute_dtype


# ==============================================================================
# EXACT FAMILY-SPECIFIC PROMPT BUILDERS & SINGLE-ROW SCORING
# ==============================================================================

def compact_rag_for_cp7b(rag_ctx: str, max_chars: int = 380) -> str:
    if not rag_ctx or len(rag_ctx) <= max_chars:
        return rag_ctx
    lines = [ln.strip() for ln in rag_ctx.splitlines() if ln.strip()]
    per_line = max(55, (max_chars - len(lines)) // max(1, len(lines)))
    return "\n".join(ln[:per_line].rstrip() for ln in lines)[:max_chars]


def build_prompt_for_session(
    spec: SessionSpec,
    processor,
    row: dict,
    ocr_text: str = "",
    rag_ctx: str = "",
) -> str:
    choices = "\n".join(f"{l}. {norm_bn(c)}" for l, c in zip(LETTERS, row["options_bn"]))

    # 1. Qwen3-VL-8B Colab 4-Epoch prompt format
    if spec.prompt_style == "qwen3vl_colab":
        ev_lines = []
        if ocr_text:
            ev_lines.append(f"ছবিতে শনাক্তকৃত লেখা (OCR): {ocr_text}")
        if rag_ctx:
            ev_lines.append(f"প্রাসঙ্গিক তথ্যকোষ (উইকিপিডিয়া):\n{rag_ctx}")
        ev_block = (
            "\n\nসহায়ক তথ্য (ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে যাচাই করুন):\n" + "\n".join(ev_lines)
            if ev_lines else ""
        )
        user_text = (
            "ছবিটি মনোযোগ দিয়ে দেখুন এবং নিচের প্রশ্নের সঠিক উত্তর নির্বাচন করুন।\n"
            f"প্রশ্ন: {norm_bn(row['question_bn'])}"
            f"{ev_block}\n\n"
            f"বিকল্পসমূহ:\n{choices}\n\n"
            "শুধুমাত্র সঠিক উত্তরের ইংরেজি বড় হাতের অক্ষর (A, B, C, D অথবা E) লিখুন।"
        )
        return (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>"
            f"{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    # 2. CulturalPangea-7B (LlavaNext)
    if spec.prompt_style in ("cp7b_evidence", "cp7b_vision"):
        ctx_lines = []
        if ocr_text:
            ctx_lines.append(f"OCR: {ocr_text[:240]}")
        if rag_ctx:
            ctx_lines.append(f"Wiki:\n{compact_rag_for_cp7b(rag_ctx, 380)}")
        ctx_block = ("\n" + "\n".join(ctx_lines) + "\n") if ctx_lines else "\n"
        if spec.prompt_style == "cp7b_evidence":
            sys_p = EVIDENCE_SYSTEM_PROMPT_EN
            user_text = (
                "Choose the best option (A, B, C, D, or E) for this Bengali VQA question.\n"
                f"প্রশ্ন: {norm_bn(row['question_bn'])}{ctx_block}{choices}"
            )
        else:
            sys_p = SYSTEM_PROMPT_BN
            user_text = (
                "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "
                "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\n"
                f"প্রশ্ন: {norm_bn(row['question_bn'])}{ctx_block}{choices}"
            )
        return (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            "<|im_start|>user\n<image>\n"
            f"{user_text.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    # Shared Bangla evidence prompt body for Qwen3.5 / SmolVLM2 / Gemma-3
    ctx_lines = []
    if ocr_text:
        ctx_lines.append(f"ছবিতে শনাক্তকৃত সম্ভাব্য লেখা (OCR): {ocr_text}")
    if rag_ctx:
        ctx_lines.append(f"প্রাসঙ্গিক তথ্যকোষ (উইকিপিডিয়া):\n{rag_ctx}")
    ctx_block = ("\n" + "\n".join(ctx_lines) + "\n") if ctx_lines else "\n"
    user_text = (
        "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "
        "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"প্রশ্ন: {norm_bn(row['question_bn'])}"
        f"{ctx_block}"
        f"{choices}"
    )

    # 3. SmolVLM2 / Gemma-3 via native apply_chat_template
    if spec.prompt_style in ("smolvlm_evidence", "gemma3_evidence"):
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_BN}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        ]
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # 4. Qwen3.5 / Ornith-1.5 exact training prompt (with empty think block)
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT_BN}<|im_end|>\n"
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        f"{user_text.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@torch.inference_mode()
def score_single_row(
    spec: SessionSpec,
    model,
    processor,
    row: dict,
    option_ids: torch.Tensor,
    max_side: int,
    compute_dtype: torch.dtype,
    ocr_text: str = "",
    rag_ctx: str = "",
) -> np.ndarray:
    prompt = build_prompt_for_session(spec, processor, row, ocr_text=ocr_text, rag_ctx=rag_ctx)
    fallback_sides = sorted({max_side, 672, 560, 448, 384}, reverse=True)
    fallback_sides = [s for s in fallback_sides if s <= max_side]
    if not fallback_sides:
        fallback_sides = [max_side]

    last_err = None
    for side in fallback_sides:
        try:
            img = load_rgb_image(row["image"], max_side=side)
            if spec.family == "gemma3":
                batch = processor(text=[prompt], images=[[img]], return_tensors="pt")
            elif spec.family in ("smolvlm", "llava_next"):
                batch = processor(text=[prompt], images=[img], return_tensors="pt")
            else:
                batch = processor(images=[img], text=[prompt], add_special_tokens=False, return_tensors="pt")

            inputs = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    if v.is_floating_point():
                        inputs[k] = v.to("cuda:0", dtype=compute_dtype, non_blocking=True)
                    else:
                        inputs[k] = v.to("cuda:0", non_blocking=True)
                else:
                    inputs[k] = v

            with torch.autocast(device_type="cuda", dtype=compute_dtype):
                try:
                    out = model(**inputs, logits_to_keep=1, use_cache=False)
                except TypeError:
                    out = model(**inputs, use_cache=False)

            logits = out.logits[0, -1, :]
            if logits.shape[0] == 5:
                return logits.float().cpu().numpy()
            return logits.index_select(0, option_ids.to(logits.device)).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as e:
            last_err = e
            gc.collect()
            torch.cuda.empty_cache()
    raise last_err


# ==============================================================================
# CRASH-SAFE RESUMABLE SHIFT & ADAPTIVE TTA ENGINE
# ==============================================================================

def compute_router_mask(z_primary: np.ndarray, rows: list[dict], ocr_map: dict, rag_map: dict, family: str = "") -> np.ndarray:
    t_r = 1.80 if family == "qwen3_vl" else DEFAULT_ROUTER["t_router"]
    probs = softmax_np(center_logits_np(z_primary) / t_r)
    part = np.sort(probs, axis=1)
    conf = part[:, -1]
    margin = part[:, -1] - part[:, -2]
    entropy = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1) / math.log(5.0)
    has_ocr = np.array([bool(ocr_map.get(str(r["id"]), "")) for r in rows], dtype=bool)
    has_rag = np.array([bool(rag_map.get(str(r["id"]), "")) for r in rows], dtype=bool)
    is_ocr_cat = np.array([r.get("category") == "ocr" for r in rows], dtype=bool)
    benefit = has_rag | (is_ocr_cat & has_ocr)
    return (
        (conf < DEFAULT_ROUTER["tau_conf"])
        | (entropy > DEFAULT_ROUTER["tau_ent"])
        | (margin < DEFAULT_ROUTER["tau_margin"])
        | (benefit & (conf < DEFAULT_ROUTER["benefit_cap"]))
    )


def score_shift_resumable(
    spec: SessionSpec,
    model,
    processor,
    rows: list[dict],
    option_ids: torch.Tensor,
    max_side: int,
    compute_dtype: torch.dtype,
    shift: int,
    shift_dir: Path,
    cache_prefix: str,
    ocr_map: dict,
    rag_map: dict,
    logger: LiveLogger,
    stage_name: str,
    save_every: int = 100,
    log_every: int = 50,
) -> np.ndarray:
    shift_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    done_path = shift_dir / f"{cache_prefix}_s{shift}.npy"
    part_path = shift_dir / f"{cache_prefix}_s{shift}_partial.npz"

    if done_path.is_file():
        arr = np.load(done_path)
        if arr.shape == (n, 5):
            logger.log(f"  [{stage_name} s={shift}] Reusing cached shift ({n:,} rows) <- {done_path.name}")
            return arr

    raw = np.full((n, 5), np.nan, dtype=np.float32)
    start_i = 0
    if part_path.is_file():
        with np.load(part_path) as z:
            d = int(z["done"])
            if 0 < d < n and z["logits"].shape == (n, 5):
                raw = z["logits"].copy()
                start_i = d
                logger.log(f"  [{stage_name} s={shift}] Resuming from {start_i:,}/{n:,}")

    t0 = time.monotonic()
    for i in range(start_i, n):
        row = rows[i]
        rid = str(row["id"])
        if shift != 0 and not can_rotate_options(row):
            # Leave NaN so TTA aggregator skips non-rotatable rows cleanly
            continue
        r_in = shift_row_options(row, shift) if (shift % 5 != 0) else row
        raw[i] = score_single_row(
            spec, model, processor, r_in, option_ids, max_side, compute_dtype,
            ocr_text=ocr_map.get(rid, ""), rag_ctx=rag_map.get(rid, ""),
        )
        done_now = i + 1
        if done_now % log_every == 0 or done_now == n:
            el = time.monotonic() - t0
            rate = max(1, done_now - start_i) / max(el, 1e-6)
            eta_m = (n - done_now) / max(rate, 1e-6) / 60.0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            logger.log(
                f"  [{stage_name} s={shift} @ {max_side}px] "
                f"{done_now:,}/{n:,} ({100*done_now/n:5.1f}%) | {rate:.2f} samp/s | ETA {eta_m:.1f}m | VRAM={vram:.2f}GB"
            )
            logger.write_status({
                "session": spec.name, "stage": stage_name, "shift": shift,
                "done": done_now, "total": n, "pct": round(100.0 * done_now / n, 1),
                "samp_per_sec": round(rate, 2), "eta_min": round(eta_m, 1), "vram_gb": round(vram, 2),
            })
        if done_now % save_every == 0 and done_now < n:
            np.savez(part_path, logits=raw, done=np.int64(done_now))

    np.save(done_path, raw)
    part_path.unlink(missing_ok=True)
    return raw


def aggregate_tta_shifts(
    shift_raws: dict[int, np.ndarray],
    tta_temp: float = DEFAULT_TTA_TEMP,
) -> np.ndarray:
    n = next(iter(shift_raws.values())).shape[0]
    accum_p = np.zeros((n, 5), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    for shift, raw in shift_raws.items():
        valid = ~np.isnan(raw[:, 0])
        if not valid.any():
            continue
        unp = unpermute_cyclic_logits(raw[valid], shift) if (shift % 5 != 0) else raw[valid]
        unp_c = center_logits_np(unp)
        accum_p[valid] += softmax_np(unp_c / tta_temp)
        counts[valid] += 1.0
    avg_p = np.clip(accum_p / np.maximum(counts[:, None], 1.0), 1e-7, 1.0)
    return center_logits_np(np.log(avg_p).astype(np.float32))


def export_verified_submission(test_rows: list[dict], probs: np.ndarray, out_csv: Path, logger: LiveLogger | None = None) -> None:
    pred_by_id = {str(r["id"]): LETTERS[int(np.argmax(probs[i]))] for i, r in enumerate(test_rows)}

    sample_ids = []
    if SAMPLE_SUB_PATH.is_file():
        with SAMPLE_SUB_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or ["id", "answer"]
            id_col, ans_col = cols[0], cols[1]
            for row in reader:
                sample_ids.append(str(row[id_col]))
    else:
        id_col, ans_col = "id", "answer"
        sample_ids = [str(r["id"]) for r in test_rows]

    if len(sample_ids) == len(test_rows) and set(sample_ids) == set(pred_by_id.keys()):
        ordered_ids = sample_ids
    else:
        ordered_ids = [str(r["id"]) for r in test_rows]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([id_col, ans_col])
        for rid in ordered_ids:
            w.writerow([rid, pred_by_id[rid]])

    dist = Counter(pred_by_id[rid] for rid in ordered_ids)
    msg = f"[Submission] Verified {len(ordered_ids):,} rows -> {out_csv} | dist={dict(sorted(dist.items()))}"
    if logger:
        logger.log(msg)
    else:
        print(msg, flush=True)


def run_session_inference(
    spec: SessionSpec,
    split: str,
    mode: str = "adaptive",
    tta_shifts: list[int] = DEFAULT_TTA_SHIFTS,
    limit: int = 0,
    no_evidence: bool = False,
) -> dict:
    """Run Val-596 and/or Test-3947 inference for a single trained session model."""
    sess_dir = SESSIONS_DIR / (f"{spec.name}_smoke{limit}" if limit else spec.name)
    shift_dir = sess_dir / "shifts"
    sess_dir.mkdir(parents=True, exist_ok=True)
    logger = LiveLogger(sess_dir)

    splits_to_run = ["val", "test"] if split == "both" else [split]
    logger.log("=" * 78)
    logger.log(f"UNIVERSAL TRAINED-SESSION INFERENCE | session={spec.name} | splits={splits_to_run} | mode={mode}")
    logger.log("=" * 78)

    # Save session metadata
    (sess_dir / "session_meta.json").write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")

    model, processor, option_ids, compute_dtype = load_session_model(spec, logger)
    results = {"session": spec.name}

    try:
        for sp in splits_to_run:
            rows = load_jsonl(VAL_596_PATH if sp == "val" else TEST_JSONL_PATH)
            if limit and limit > 0:
                rows = rows[:limit]
            n = len(rows)

            if no_evidence:
                ocr_map, rag_map, cache_tag = {}, {}, "NO_EVIDENCE"
            else:
                ocr_p, rag_p, cache_tag = resolve_ocr_rag_paths(sp, smoke=bool(limit))
                ocr_map = json.loads(ocr_p.read_text(encoding="utf-8")) if ocr_p else {}
                rag_map = json.loads(rag_p.read_text(encoding="utf-8")) if rag_p else {}
            logger.log(f"[{sp.upper()}] n={n:,} | {cache_tag} | OCR_hits={sum(bool(ocr_map.get(str(r['id']))) for r in rows)} | RAG_hits={sum(bool(rag_map.get(str(r['id']))) for r in rows)}")

            # Pass 1: Primary single-pass on all rows (uses evidence if evidence-trained, else pure vision)
            p1_ocr = ocr_map if spec.is_evidence_trained else {}
            p1_rag = rag_map if spec.is_evidence_trained else {}
            z_p1_raw = score_shift_resumable(
                spec, model, processor, rows, option_ids,
                max_side=spec.primary_side, compute_dtype=compute_dtype,
                shift=0, shift_dir=shift_dir, cache_prefix=f"{sp}_p1",
                ocr_map=p1_ocr, rag_map=p1_rag, logger=logger, stage_name=f"{sp}_pass1",
            )
            z_p1 = center_logits_np(z_p1_raw)

            # Decide which rows run Pass 2 (High-Res + Upgraded OCR v3 + Offline RAG v3 + Prob-Cyclic TTA)
            if mode == "full" or sp == "val":
                # On Val-596, always score 100% of rows in Pass 2 so OOF calibration has complete coverage!
                routed_mask = np.ones(n, dtype=bool)
            else:
                routed_mask = compute_router_mask(z_p1, rows, ocr_map, rag_map, family=spec.family)

            routed_idxs = np.where(routed_mask)[0].tolist()
            routed_rows = [rows[i] for i in routed_idxs]
            logger.log(
                f"[{sp.upper()}] Pass 2 (High-Res {spec.expert_side}px + OCR/RAG + TTA {tta_shifts}): "
                f"routed {len(routed_rows):,}/{n:,} ({100.0*len(routed_rows)/max(1,n):.1f}%)"
            )

            # Pass 2: Full evidence (OCR v3 + RAG v3) + High-Res + Prob-Cyclic TTA
            shift_raws: dict[int, np.ndarray] = {}
            for s in tta_shifts:
                if s == 0 and spec.is_evidence_trained and spec.expert_side == spec.primary_side and len(routed_rows) == n:
                    # Reuse Pass 1 shift=0 if identical config!
                    shift_raws[0] = z_p1_raw
                    logger.log(f"  [{sp}_pass2 s=0] Reusing identical Pass-1 shift=0")
                else:
                    shift_raws[s] = score_shift_resumable(
                        spec, model, processor, routed_rows, option_ids,
                        max_side=spec.expert_side, compute_dtype=compute_dtype,
                        shift=s, shift_dir=shift_dir, cache_prefix=f"{sp}_p2_ev",
                        ocr_map=ocr_map, rag_map=rag_map, logger=logger, stage_name=f"{sp}_pass2_ev",
                    )

            z_p2_routed = aggregate_tta_shifts(shift_raws, tta_temp=DEFAULT_TTA_TEMP)

            # Blend Pass 1 + Pass 2 on routed rows (calibrated probability average)
            # Pure-vision-trained sessions trust Pass 1 more when RAG text is injected (0.45),
            # while evidence-trained sessions put higher weight on Pass 2 (0.75).
            final_logits = z_p1.copy()
            if len(routed_idxs) > 0:
                p1_sub = softmax_np(z_p1[routed_idxs] / 1.45)
                p2_sub = softmax_np(z_p2_routed / 1.0)
                w_ev = 0.75 if spec.is_evidence_trained else 0.45
                w_no = 0.65 if spec.is_evidence_trained else 0.40
                w2 = np.array([
                    w_ev if (ocr_map.get(str(rows[idx]["id"])) or rag_map.get(str(rows[idx]["id"]))) else w_no
                    for idx in routed_idxs
                ], dtype=np.float64)[:, None]
                blended = np.clip((1.0 - w2) * p1_sub + w2 * p2_sub, 1e-7, 1.0)
                final_logits[routed_idxs] = center_logits_np(np.log(blended).astype(np.float32))

            final_probs = softmax_np(final_logits).astype(np.float32)

            # Save artifacts
            np.save(sess_dir / f"{sp}_p1_logits.npy", z_p1)
            np.save(sess_dir / f"{sp}_logits.npy", final_logits)
            np.save(sess_dir / f"{sp}_probs.npy", final_probs)
            if len(routed_idxs) == n:
                np.save(sess_dir / f"{sp}_p2_ev_logits.npy", z_p2_routed)

            if sp == "val" and all("answer" in r for r in rows):
                m1 = eval_metrics_summary(z_p1, rows, f"{spec.name} Pass1 ({spec.primary_side}px)")
                m2 = eval_metrics_summary(z_p2_routed, rows, f"{spec.name} Pass2 (OCR/RAG+TTA)")
                mf = eval_metrics_summary(final_logits, rows, f"{spec.name} FINAL Blended")
                val_rep = {
                    "session": spec.name,
                    "n_val": n,
                    "cache": cache_tag,
                    "pass1": m1,
                    "pass2_ev_tta": m2,
                    "final_blended": mf,
                }
                (sess_dir / "val_metrics.json").write_text(json.dumps(val_rep, indent=2), encoding="utf-8")
                results["val"] = val_rep

            if sp == "test":
                sub_p = sess_dir / f"submission_{spec.name}.csv"
                export_verified_submission(rows, final_probs, sub_p, logger=logger)
                if not limit:
                    all_sub_p = SUBMISSIONS_ALL_DIR / f"submission_{spec.name}.csv"
                    export_verified_submission(rows, final_probs, all_sub_p, logger=logger)
                results["test_submission"] = str(sub_p)
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.close()

    return results


# ==============================================================================
# STRICT 5-FOLD OOF MULTI-SESSION CALIBRATED ENSEMBLE
# ==============================================================================

def fit_temp(logits: np.ndarray, labels: np.ndarray) -> float:
    tl = torch.from_numpy(center_logits_np(logits))
    ty = torch.from_numpy(labels.astype(np.int64))
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.35, 3.0, 107):
        nll = float(F.cross_entropy(tl / float(t), ty).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def fit_simplex_fusion(z_list: list[np.ndarray], labels: np.ndarray) -> tuple[list[float], list[float]]:
    temps = [fit_temp(z, labels) for z in z_list]
    if len(z_list) == 1:
        return temps, [1.0]
    cal_probs = [softmax_np(center_logits_np(z) / t) for z, t in zip(z_list, temps)]
    m = len(cal_probs)

    def obj(w):
        w = np.clip(w, 0.0, 1.0)
        w = w / max(w.sum(), 1e-12)
        p = sum(wi * pi for wi, pi in zip(w, cal_probs))
        p = np.clip(p, 1e-7, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))

    res = minimize(
        obj, x0=np.ones(m) / m, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return temps, (w / max(w.sum(), 1e-12)).tolist()


def apply_simplex_fusion(z_list: list[np.ndarray], temps: list[float], weights: list[float]) -> np.ndarray:
    cal_p = [softmax_np(center_logits_np(z) / t) for z, t in zip(z_list, temps)]
    fused_p = sum(wi * pi for wi, pi in zip(weights, cal_p))
    return center_logits_np(np.log(np.clip(fused_p, 1e-7, 1.0)).astype(np.float32))


def run_cross_session_ensemble(include_legacy: bool = True, include_aux_visual: bool = True) -> dict:
    """
    Collects ALL trained session logits (both new universal_inference/sessions/* and optional
    verified legacy 100%-data runs), performs strict 5-Fold OOF calibration (Global vs
    RAG-Aware vs Category-Aware), prints full leaderboard, and exports verified
    d:/Ruet/submission_universal_ensemble.csv!
    """
    val_rows = load_jsonl(VAL_596_PATH)
    test_rows = load_jsonl(TEST_JSONL_PATH)
    y_val = np.array([LETTERS.index(r["answer"]) for r in val_rows], dtype=np.int64)
    n_val, n_test = len(val_rows), len(test_rows)

    _, val_rag_p, _ = resolve_ocr_rag_paths("val", smoke=False)
    _, test_rag_p, _ = resolve_ocr_rag_paths("test", smoke=False)
    val_rag = json.loads(val_rag_p.read_text(encoding="utf-8")) if val_rag_p else {}
    test_rag = json.loads(test_rag_p.read_text(encoding="utf-8")) if test_rag_p else {}
    val_has_rag = np.array([bool(val_rag.get(str(r["id"]), "")) for r in val_rows], dtype=bool)
    test_has_rag = np.array([bool(test_rag.get(str(r["id"]), "")) for r in test_rows], dtype=bool)

    entries: list[dict] = []

    # 1. Collect all evaluated sessions in universal_inference/sessions/
    if SESSIONS_DIR.is_dir():
        for d in sorted(SESSIONS_DIR.iterdir()):
            if not d.is_dir() or "_smoke" in d.name:
                continue
            vp = d / "val_logits.npy"
            tp = d / "test_logits.npy"
            if vp.is_file():
                zv = np.load(vp)
                zt = np.load(tp) if tp.is_file() else None
                if zv.shape == (n_val, 5) and (zt is None or zt.shape == (n_test, 5)):
                    entries.append({"name": d.name, "z_val": center_logits_np(zv), "z_test": center_logits_np(zt) if zt is not None else None})

    # 2. Optionally include already-computed verified 100%-data local runs so user can fuse immediately
    if include_legacy:
        legacy_specs = [
            (
                "legacy_qwen9b_ep3_adaptive",
                LAB_DIR / "adaptive_multi_expert_100pct_9b_ep3" / "val_z_evidence_ep3_tta.npy",
                LAB_DIR / "adaptive_multi_expert_100pct_9b_ep3" / "test_final_fused_ep3_balanced.npy",
            ),
            (
                "legacy_qwen9b_100pct_highres896",
                LAB_DIR / "adaptive_multi_expert_100pct_9b" / "val_z_highres896.npy",
                LAB_DIR / "adaptive_multi_expert_100pct_9b" / "test_final_fused_balanced.npy",
            ),
        ]
        existing_names = {e["name"] for e in entries}
        for nm, vp, tp in legacy_specs:
            if nm not in existing_names and vp.is_file() and tp.is_file():
                zv, zt = np.load(vp), np.load(tp)
                if zv.shape == (n_val, 5) and zt.shape == (n_test, 5):
                    entries.append({"name": nm, "z_val": center_logits_np(zv), "z_test": center_logits_np(zt)})

    # 3. Optionally include Offline Multimodal Visual RAG v3 & Train-Bank k-NN signals
    if include_aux_visual:
        for tag, vname, tname in [
            ("aux_visrag_v3", "val_z_visrag_v3.npy", "test_z_visrag_v3.npy"),
            ("aux_train_knn_v3", "val_z_train_knn_v3.npy", "test_z_train_knn_v3.npy"),
            ("aux_siglip_i2t_v3", "val_z_siglip_i2t_v3.npy", "test_z_siglip_i2t_v3.npy"),
        ]:
            vp, tp = CACHE_DIR / vname, CACHE_DIR / tname
            if vp.is_file():
                zv = np.load(vp)
                zt = np.load(tp) if tp.is_file() else None
                if zv.shape == (n_val, 5) and (zt is None or zt.shape == (n_test, 5)):
                    entries.append({"name": tag, "z_val": center_logits_np(zv), "z_test": center_logits_np(zt) if zt is not None else None})

    if not entries:
        raise RuntimeError(
            "No evaluated sessions with val_logits.npy found! Run at least one trained session with --split val (or --split both) first."
        )

    print("\n" + "=" * 95)
    print(f"UNIVERSAL CROSS-SESSION LEADERBOARD (FOLD-0 VAL n={n_val:,} | {len(entries)} models/signals)")
    print("=" * 95)
    leaderboard = []
    for e in entries:
        m = eval_metrics_summary(e["z_val"], val_rows, f"{e['name']} ({'val+test' if e['z_test'] is not None else 'val-only'})")
        leaderboard.append({"name": e["name"], "has_test": e["z_test"] is not None, **m})

    # Filter to entries that have test predictions when building test ensemble (or use all for val-only OOF)
    test_ready = [e for e in entries if e["z_test"] is not None]
    pool = test_ready if len(test_ready) >= 1 else entries
    names = [e["name"] for e in pool]
    zv_list = [e["z_val"] for e in pool]
    zt_list = [e["z_test"] for e in pool] if len(test_ready) >= 1 else None

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(val_rows, y_val))

    print("\n" + "=" * 95)
    print(f"STRICT 5-FOLD OOF MULTI-SESSION CALIBRATED FUSION ({len(pool)} test-ready experts)")
    print("=" * 95)

    # Mode A: Global Calibrated Simplex Fusion
    oof_global = np.zeros((n_val, 5), dtype=np.float32)
    for tr_i, va_i in splits:
        ts, ws = fit_simplex_fusion([z[tr_i] for z in zv_list], y_val[tr_i])
        oof_global[va_i] = apply_simplex_fusion([z[va_i] for z in zv_list], ts, ws)
    m_global = eval_metrics_summary(oof_global, val_rows, "OOF Global Calibrated Ensemble")

    # Mode B: RAG-Aware Calibrated Simplex Fusion (separate weights when RAG fires vs non-RAG)
    oof_rag = np.zeros((n_val, 5), dtype=np.float32)
    for tr_i, va_i in splits:
        tr_r = tr_i[val_has_rag[tr_i]]
        tr_n = tr_i[~val_has_rag[tr_i]]
        ts_r, ws_r = fit_simplex_fusion([z[tr_r] for z in zv_list], y_val[tr_r]) if len(tr_r) >= 30 else fit_simplex_fusion([z[tr_i] for z in zv_list], y_val[tr_i])
        ts_n, ws_n = fit_simplex_fusion([z[tr_n] for z in zv_list], y_val[tr_n]) if len(tr_n) >= 30 else fit_simplex_fusion([z[tr_i] for z in zv_list], y_val[tr_i])
        va_r = va_i[val_has_rag[va_i]]
        va_n = va_i[~val_has_rag[va_i]]
        if len(va_r):
            oof_rag[va_r] = apply_simplex_fusion([z[va_r] for z in zv_list], ts_r, ws_r)
        if len(va_n):
            oof_rag[va_n] = apply_simplex_fusion([z[va_n] for z in zv_list], ts_n, ws_n)
    m_rag = eval_metrics_summary(oof_rag, val_rows, "OOF RAG-Aware Calibrated Ensemble")

    # Select strict OOF winner (highest Acc, tie-break by lowest NLL)
    candidates = [("global", m_global), ("rag_aware", m_rag)]
    winner_mode, winner_m = max(candidates, key=lambda kv: (kv[1]["acc"], -kv[1]["nll"]))
    print(f"\n>>> STRICT 5-FOLD OOF WINNER: '{winner_mode}' | Acc={winner_m['acc']:.2f}% | NLL={winner_m['nll']:.4f}", flush=True)

    # Fit final calibration parameters on all 596 Val rows
    t_glob, w_glob = fit_simplex_fusion(zv_list, y_val)
    print("  Global Weights:", {n: round(w, 4) for n, w in zip(names, w_glob)})

    report = {
        "winner_mode": winner_mode,
        "winner_oof": winner_m,
        "oof_global": m_global,
        "oof_rag_aware": m_rag,
        "experts": names,
        "global_temps": [round(t, 4) for t in t_glob],
        "global_weights": [round(w, 4) for w in w_glob],
        "leaderboard": leaderboard,
    }

    if zt_list is not None:
        if winner_mode == "rag_aware" and val_has_rag.sum() >= 30 and (~val_has_rag).sum() >= 30:
            t_r, w_r = fit_simplex_fusion([z[val_has_rag] for z in zv_list], y_val[val_has_rag])
            t_n, w_n = fit_simplex_fusion([z[~val_has_rag] for z in zv_list], y_val[~val_has_rag])
            report["rag_weights"] = [round(w, 4) for w in w_r]
            report["norag_weights"] = [round(w, 4) for w in w_n]
            z_test_final = np.zeros((n_test, 5), dtype=np.float32)
            if test_has_rag.any():
                z_test_final[test_has_rag] = apply_simplex_fusion([z[test_has_rag] for z in zt_list], t_r, w_r)
            if (~test_has_rag).any():
                z_test_final[~test_has_rag] = apply_simplex_fusion([z[~test_has_rag] for z in zt_list], t_n, w_n)
        else:
            z_test_final = apply_simplex_fusion(zt_list, t_glob, w_glob)

        p_test_final = softmax_np(z_test_final).astype(np.float32)
        UI_ROOT.mkdir(parents=True, exist_ok=True)
        np.save(UI_ROOT / "test_ensemble_logits.npy", z_test_final)
        np.save(UI_ROOT / "test_ensemble_probs.npy", p_test_final)
        export_verified_submission(test_rows, p_test_final, ENSEMBLE_SUB_PATH)
        export_verified_submission(test_rows, p_test_final, SUBMISSIONS_ALL_DIR / "submission_universal_ensemble.csv")
        report["ensemble_submission"] = str(ENSEMBLE_SUB_PATH)

    UI_ROOT.mkdir(parents=True, exist_ok=True)
    rep_path = UI_ROOT / "ensemble_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved ensemble report -> {rep_path}", flush=True)
    return report


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Trained-Session Test Inference & Ensemble Engine")
    ap.add_argument("--list-sessions", action="store_true", help="List all auto-discovered trained model sessions")
    ap.add_argument("--session", nargs="*", default=[], help="Session name(s) from --list-sessions OR path(s) to adapter dir / inference_manifest.json")
    ap.add_argument("--split", choices=["val", "test", "both"], default="val")
    ap.add_argument("--mode", choices=["adaptive", "full"], default="adaptive")
    ap.add_argument("--tta-shifts", nargs="+", type=int, default=DEFAULT_TTA_SHIFTS)
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit for quick smoke test (0 = all rows)")
    ap.add_argument("--no-evidence", action="store_true", help="Disable OCR/RAG evidence injection (pure vision ablation)")
    ap.add_argument("--ensemble", action="store_true", help="Run Strict 5-Fold OOF Cross-Session Calibration & Export Ensemble Submission")
    ap.add_argument("--no-legacy", action="store_true", help="Exclude legacy pre-computed 9B logits from ensemble")
    ap.add_argument("--no-aux-visual", action="store_true", help="Exclude auxiliary Visual-RAG / Train-kNN logits from ensemble")
    args = ap.parse_args()

    registry = discover_all_sessions()

    if args.list_sessions:
        print("=" * 105)
        print(f"AUTO-DISCOVERED TRAINED MODEL SESSIONS ({len(registry)} found)")
        print("=" * 105)
        for name, sp in registry.items():
            sdir = SESSIONS_DIR / name
            has_v = (sdir / "val_logits.npy").is_file()
            has_t = (sdir / "test_logits.npy").is_file()
            st = f"val={'Y' if has_v else '.'} test={'Y' if has_t else '.'}"
            print(f"  {name:52s} | {sp.family:10s} | r={sp.lora_r:2d} | {sp.size_mb:5.1f}MB | {st}")
        return

    # Resolve requested sessions (supports registered names, adapter dirs, or Kaggle inference_manifest.json!)
    specs_to_run: list[SessionSpec] = []
    for item in args.session:
        if item in registry:
            specs_to_run.append(registry[item])
            continue
        p = Path(item)
        if p.is_file() and p.name == "inference_manifest.json":
            # Auto-unpack all branch adapters inside a Kaggle training manifest!
            m_dir = p.parent
            for ad in sorted(m_dir.rglob("adapter_config.json")):
                if (ad.parent / "adapter_model.safetensors").is_file():
                    specs_to_run.append(spec_from_adapter_dir(ad.parent))
        elif p.is_dir() and (p / "adapter_config.json").is_file():
            specs_to_run.append(spec_from_adapter_dir(p))
        else:
            # Partial substring match in registry
            matches = [sp for k, sp in registry.items() if item.lower() in k.lower()]
            if len(matches) == 1:
                specs_to_run.append(matches[0])
            else:
                raise ValueError(
                    f"Session '{item}' not found. Run --list-sessions to see valid names, "
                    f"or pass a direct path to an adapter directory or inference_manifest.json."
                )

    for sp in specs_to_run:
        run_session_inference(
            spec=sp,
            split=args.split,
            mode=args.mode,
            tta_shifts=args.tta_shifts,
            limit=args.limit,
            no_evidence=args.no_evidence,
        )

    if args.ensemble:
        run_cross_session_ensemble(
            include_legacy=not args.no_legacy,
            include_aux_visual=not args.no_aux_visual,
        )


if __name__ == "__main__":
    main()
