"""
Local 8GB-Safe 2-Pass Adaptive RAG + OCR Test Inference for Qwen3-VL-8B-Instruct (4-Epoch QLoRA)
===============================================================================================
Uses:
  - Base Model : unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit (auto-downloaded once to local_lab/models/)
  - LoRA       : C:\\Users\\User\\Downloads\\final_adapter-20261210T210246Z-1-001\\final_adapter
  - OCR Cache  : d:\\Ruet\\local_lab\\cache\\hybrid_paddle_ocr_test_full.json (1,680 non-empty)
  - RAG Cache  : d:\\Ruet\\local_lab\\cache\\rag_surgical_test_full.json (735 non-empty)

Pipeline:
  Pass 1 (Pure Vision @ 448px, exact training prompt) on all 3,947 test rows (resumable every 100 rows)
  Router (temperature-calibrated confidence/entropy/margin + OCR/RAG benefit flag)
  Pass 2 (Adaptive RAG + OCR + High-Res 560px + Cyclic TTA [0, 2, 4]) on routed uncertain rows (resumable every 50 rows)
  Blend  (calibrated probability blend on routed rows; Pass 1 preserved on high-confidence rows)
  Export : d:\\Ruet\\submission_ready.csv (strictly verified against sample_submission.csv)
"""

import argparse
import csv
import gc
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Avoid expandable_segments:True on Windows WDDM

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from accelerate.hooks import remove_hook_from_module
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
import transformers.modeling_utils as _tmu

# Prevent Windows WDDM VRAM warmup spike
_tmu.caching_allocator_warmup = lambda *a, **kw: None

# ==============================================================================
# PATHS & CONFIGURATION
# ==============================================================================
DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
TEST_JSONL = DATA_DIR / "test.jsonl"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

LAB_DIR = Path(r"d:\Ruet\local_lab")
CACHE_DIR = LAB_DIR / "cache"
TEST_OCR_PATH = CACHE_DIR / "hybrid_paddle_ocr_test_full.json"
TEST_RAG_PATH = CACHE_DIR / "rag_surgical_test_full.json"

BASE_MODEL_REPO = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
BASE_MODEL_DIR = LAB_DIR / "models" / "Qwen3-VL-8B-Instruct-bnb-4bit"
DEFAULT_ADAPTER_DIR = Path(r"C:\Users\User\Downloads\final_adapter-20261210T210246Z-1-001\final_adapter")

OUT_DIR = LAB_DIR / "qwen3_vl_8b_4ep_adaptive_rag"
TOP_SUB_PATH = Path(r"d:\Ruet\submission_ready.csv")

LETTERS = "ABCDE"
PURE_IMAGE_MAX_SIDE = 448
EXPERT_IMAGE_MAX_SIDE = 560

# Router & Fusion parameters (calibrated for 4-epoch QLoRA sharpness)
T_ROUTER = 1.80        # Softens 4-epoch sharp logits before computing routing uncertainty
TAU_CONF = 0.85        # Route if calibrated top-1 prob < 0.85
TAU_ENT = 0.42         # Route if normalized entropy > 0.42
TAU_MARGIN = 0.55      # Route if top1 - top2 prob < 0.55
BENEFIT_CAP = 0.93     # Route OCR/RAG rows even up to 0.93 calibrated confidence
TTA_TEMP = 1.60        # Probability cyclic-TTA temperature
W_RAG_EVIDENCE = 0.45  # Weight on Pass 2 when OCR/RAG evidence is present
W_TTA_ONLY = 0.40      # Weight on Pass 2 when high-res TTA only (no OCR/RAG)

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
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(key):
            return os.environ[key].strip()
    env_p = Path(r"d:\Ruet\.env")
    if env_p.is_file():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                if tok:
                    os.environ["HF_TOKEN"] = tok
                    return tok
    return None


def ensure_base_model(model_dir: Path) -> Path:
    cfg = model_dir / "config.json"
    idx = model_dir / "model.safetensors.index.json"
    single = model_dir / "model.safetensors"
    if cfg.is_file() and (idx.is_file() or single.is_file()):
        # Verify all shards exist if index file exists
        if idx.is_file():
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted(set(wmap.values()))
            if all((model_dir / s).is_file() for s in shards):
                print(f"[Model] Reusing cached 4-bit base model: {model_dir}", flush=True)
                return model_dir
        else:
            print(f"[Model] Reusing cached 4-bit base model: {model_dir}", flush=True)
            return model_dir

    print(f"[Model] Downloading {BASE_MODEL_REPO} (~6.5 GB) -> {model_dir} ...", flush=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    tok = load_hf_token()
    snapshot_download(
        repo_id=BASE_MODEL_REPO,
        local_dir=str(model_dir),
        token=tok,
    )
    print(f"[Model] Download complete: {model_dir}", flush=True)
    return model_dir


# ==============================================================================
# 8GB-SAFE CPU EMBEDDING + 5-OPTION LM HEAD MODULES
# ==============================================================================

class CPUEmbedding(nn.Module):
    def __init__(self, weight: torch.Tensor, padding_idx: int | None, target_device: torch.device):
        super().__init__()
        self.register_buffer("weight", weight.detach().to("cpu").contiguous(), persistent=False)
        self.padding_idx = padding_idx
        self.target_device = target_device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.to("cpu"), self.weight, self.padding_idx)
        return out.to(self.target_device, non_blocking=True)


class OptionOnlyLMHead(nn.Module):
    """Projects only the last hidden state onto the 5 A-E option rows (40 KB on GPU instead of 1.24 GB)."""
    def __init__(self, w5: torch.Tensor):
        super().__init__()
        self.register_buffer("w5", w5.detach().contiguous(), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.to(self.w5.dtype), self.w5)


def load_qwen3vl_8b_with_adapter(base_dir: Path, adapter_dir: Path):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Loader] Loading processor from {adapter_dir} | compute_dtype={compute_dtype}", flush=True)
    processor = AutoProcessor.from_pretrained(str(adapter_dir), local_files_only=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    option_ids = []
    for letter in LETTERS:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for {letter}, got {ids}"
        option_ids.append(int(ids[0]))
    print(f"[Loader] Option token IDs: {dict(zip(LETTERS, option_ids))}", flush=True)

    # Explicit submodule map keeps 1.24 GB embed_tokens + 1.24 GB lm_head off 8 GB GPU!
    device_map = {
        "model.visual": 0,
        "model.language_model.embed_tokens": "cpu",
        "model.language_model.layers": 0,
        "model.language_model.norm": 0,
        "model.language_model.rotary_emb": 0,
        "lm_head": "cpu",
    }

    t0 = time.monotonic()
    cfg = AutoConfig.from_pretrained(str(base_dir), local_files_only=True)
    if hasattr(cfg, "quantization_config") and isinstance(cfg.quantization_config, dict):
        cfg.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True
        skip = list(cfg.quantization_config.get("llm_int8_skip_modules") or [])
        for extra_skip in (
            "model.visual",
            "model.visual.merger",
            "model.visual.deepstack_merger_list",
            "model.language_model.embed_tokens",
        ):
            if extra_skip not in skip:
                skip.append(extra_skip)
        cfg.quantization_config["llm_int8_skip_modules"] = skip
    load_kwargs = dict(
        config=cfg,
        local_files_only=True,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map=device_map,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    try:
        base = AutoModelForImageTextToText.from_pretrained(str(base_dir), **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        base = AutoModelForImageTextToText.from_pretrained(str(base_dir), **load_kwargs)

    print(
        f"[Loader] Base 4-bit loaded in {time.monotonic()-t0:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )

    # Extract CPU embed_tokens and 5-row GPU lm_head, then strip accelerate hooks for fast pure GPU forward
    remove_hook_from_module(base, recurse=True)
    if hasattr(base, "hf_device_map"):
        delattr(base, "hf_device_map")

    emb_mod = base.model.language_model.embed_tokens
    pad_idx = getattr(emb_mod, "padding_idx", None)
    emb_w = emb_mod.weight.detach().to("cpu", dtype=compute_dtype)
    lm_w = base.lm_head.weight.detach()
    w5 = lm_w[option_ids].to("cuda:0", dtype=compute_dtype)

    base.model.language_model.embed_tokens = CPUEmbedding(emb_w, pad_idx, torch.device("cuda:0"))
    base.lm_head = OptionOnlyLMHead(w5)
    del emb_mod, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    # Attach exact PEFT LoRA structure from adapter_config.json (language layers only)
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_cfg = LoraConfig(
        r=int(acfg["r"]),
        lora_alpha=int(acfg["lora_alpha"]),
        lora_dropout=float(acfg.get("lora_dropout", 0.0)),
        bias=acfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=acfg["target_modules"],
    )
    model = get_peft_model(base, lora_cfg)
    adapter_state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    res = set_peft_model_state_dict(model, adapter_state)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys ({len(unexpected)}): {unexpected[:5]}")

    # Verify LoRA weights actually loaded and are non-zero on GPU
    lora_params = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    assert len(lora_params) == len(adapter_state), (
        f"LoRA parameter count mismatch: model has {len(lora_params)}, file has {len(adapter_state)}"
    )
    for _, p in lora_params:
        p.data = p.data.to(device="cuda:0", dtype=compute_dtype)
        p.requires_grad = False
    sample_norm = float(lora_params[1][1].float().norm().item())
    assert sample_norm > 0.0, "LoRA B weight norm is 0.0 — adapter weights did not load!"

    model.eval()
    model.config.use_cache = False
    del adapter_state
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[Loader] Attached {len(lora_params)} LoRA tensors (sample B norm={sample_norm:.4f}) | "
        f"VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )
    return model, processor, compute_dtype


# ==============================================================================
# IMAGE LOADING, EXACT TRAINING PROMPT & ADAPTIVE EVIDENCE PROMPT
# ==============================================================================

def load_rgb_image(rel_path: str, max_side: int) -> Image.Image:
    p = Path(rel_path)
    full = p if p.is_absolute() else (DATA_DIR / p)
    if not full.is_file():
        full = DATA_DIR / "images" / "test" / p.name
    if not full.is_file():
        return Image.new("RGB", (max_side, max_side), (255, 255, 255))
    with Image.open(full) as original:
        img = ImageOps.exif_transpose(original).convert("RGB")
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


def build_prompt_text(row: dict, ocr_text: str = "", rag_ctx: str = "") -> str:
    choices = "\n".join(f"{letter}. {opt.strip()}" for letter, opt in zip(LETTERS, row["options_bn"]))
    ev_lines = []
    if ocr_text:
        ev_lines.append(f"ছবিতে শনাক্তকৃত লেখা (OCR): {ocr_text}")
    if rag_ctx:
        ev_lines.append(f"প্রাসঙ্গিক তথ্যকোষ (উইকিপিডিয়া):\n{rag_ctx}")

    if ev_lines:
        ev_block = "\n\nসহায়ক তথ্য (ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে যাচাই করুন):\n" + "\n".join(ev_lines)
    else:
        ev_block = ""

    # Matches the exact 4-epoch training prompt when ev_block == ""
    user_text = (
        "ছবিটি মনোযোগ দিয়ে দেখুন এবং নিচের প্রশ্নের সঠিক উত্তর নির্বাচন করুন।\n"
        f"প্রশ্ন: {row['question_bn'].strip()}"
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


@torch.inference_mode()
def score_single_row(
    model,
    processor,
    row: dict,
    max_side: int,
    compute_dtype: torch.dtype,
    ocr_text: str = "",
    rag_ctx: str = "",
) -> np.ndarray:
    prompt = build_prompt_text(row, ocr_text=ocr_text, rag_ctx=rag_ctx)
    fallback_sides = sorted({max_side, 448, 384}, reverse=True)
    fallback_sides = [s for s in fallback_sides if s <= max_side]

    last_err = None
    for side in fallback_sides:
        try:
            img = load_rgb_image(row["image"], max_side=side)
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
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            # OptionOnlyLMHead already outputs shape [1, 1, 5] aligned to LETTERS = "ABCDE"
            return out.logits[0, -1, :].float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as e:
            last_err = e
            gc.collect()
            torch.cuda.empty_cache()
    raise last_err


# ==============================================================================
# ROUTING & VERIFICATION
# ==============================================================================

def compute_router_mask(z_pure: np.ndarray, rows: list[dict], ocr_map: dict, rag_map: dict):
    probs = softmax_np(center_logits_np(z_pure) / T_ROUTER)
    part = np.sort(probs, axis=1)
    conf = part[:, -1]
    margin = part[:, -1] - part[:, -2]
    entropy = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1) / math.log(5.0)
    has_ocr = np.array([bool(ocr_map.get(str(r["id"]), "")) for r in rows], dtype=bool)
    has_rag = np.array([bool(rag_map.get(str(r["id"]), "")) for r in rows], dtype=bool)
    is_ocr_cat = np.array([r.get("category") == "ocr" for r in rows], dtype=bool)
    exp_benefit = has_rag | (is_ocr_cat & has_ocr)

    mask = (
        (conf < TAU_CONF)
        | (entropy > TAU_ENT)
        | (margin < TAU_MARGIN)
        | (exp_benefit & (conf < BENEFIT_CAP))
    )
    return mask, {
        "conf": conf,
        "entropy": entropy,
        "margin": margin,
        "has_ocr": has_ocr,
        "has_rag": has_rag,
        "exp_benefit": exp_benefit,
    }


def write_and_verify_submission(rows: list[dict], preds: list[str], out_path: Path) -> None:
    sample_ids = []
    with SAMPLE_SUB.open(encoding="utf-8-sig") as f:
        rdr = csv.DictReader(f)
        for rec in rdr:
            sample_ids.append(str(rec["id"]).strip())

    pred_by_id = {str(r["id"]).strip(): p for r, p in zip(rows, preds, strict=True)}
    assert len(pred_by_id) == len(sample_ids), f"Row count mismatch: {len(pred_by_id)} vs {len(sample_ids)}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for sid in sample_ids:
            ans = pred_by_id[sid]
            assert ans in set(LETTERS), f"Invalid answer {ans!r} for {sid}"
            w.writerow([sid, ans])

    # Read-back strict verification
    with out_path.open(encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert lines[0] == "id,answer", f"Bad header: {lines[0]}"
    assert len(lines) == len(sample_ids) + 1, f"Bad line count: {len(lines)}"
    check_ids = [ln.split(",")[0] for ln in lines[1:]]
    check_ans = [ln.split(",")[1] for ln in lines[1:]]
    assert check_ids == sample_ids, "Submission ID order does not match sample_submission.csv!"
    assert all(a in set(LETTERS) for a in check_ans), "Invalid answer letter found in read-back!"
    print(f"[Verified] {out_path} -> {len(check_ans)} rows | exact sample_submission ID order | dist={dict(Counter(check_ans))}", flush=True)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--sanity-only", action="store_true", help="Download model, run 5-sample sanity & speed check, then exit.")
    parser.add_argument("--tta-shifts", type=str, default="0,2,4", help="Cyclic shifts for Pass 2 routed uncertain rows.")
    parser.add_argument("--save-every-p1", type=int, default=100)
    parser.add_argument("--save-every-p2", type=int, default=50)
    args = parser.parse_args()

    adapter_dir = Path(args.adapter)
    assert adapter_dir.is_dir() and (adapter_dir / "adapter_model.safetensors").is_file(), f"Adapter missing: {adapter_dir}"
    assert TEST_JSONL.is_file() and SAMPLE_SUB.is_file(), "Test data missing!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tta_shifts = [int(x.strip()) for x in args.tta_shifts.split(",") if x.strip()]

    # Load test rows + OCR/RAG caches
    test_rows = load_jsonl(TEST_JSONL)
    for r in test_rows:
        r["category"] = tag_category(r)
    n = len(test_rows)
    ocr_map = json.loads(TEST_OCR_PATH.read_text(encoding="utf-8")) if TEST_OCR_PATH.is_file() else {}
    rag_map = json.loads(TEST_RAG_PATH.read_text(encoding="utf-8")) if TEST_RAG_PATH.is_file() else {}
    print(
        f"[Data] Test rows={n:,} | OCR non-empty={sum(1 for v in ocr_map.values() if v):,} | "
        f"RAG non-empty={sum(1 for v in rag_map.values() if v):,}",
        flush=True,
    )

    # Ensure base model & load with LoRA
    base_dir = ensure_base_model(BASE_MODEL_DIR)
    model, processor, compute_dtype = load_qwen3vl_8b_with_adapter(base_dir, adapter_dir)

    # 5-sample sanity & speed benchmark
    print("\n--- 5-Sample Sanity & Speed Check (Pure Vision vs RAG+OCR) ---", flush=True)
    t_san = time.monotonic()
    for i in range(min(5, n)):
        r = test_rows[i]
        rid = str(r["id"])
        z_p = score_single_row(model, processor, r, PURE_IMAGE_MAX_SIDE, compute_dtype)
        ocr_t = ocr_map.get(rid, "")
        rag_t = rag_map.get(rid, "")
        z_e = score_single_row(model, processor, r, EXPERT_IMAGE_MAX_SIDE, compute_dtype, ocr_text=ocr_t, rag_ctx=rag_t)
        p_p = softmax_np(center_logits_np(z_p) / T_ROUTER)
        p_e = softmax_np(center_logits_np(z_e) / T_ROUTER)
        print(
            f"  [{i+1}] {rid} ({r['category']:11s}) | pure={LETTERS[int(np.argmax(z_p))]} ({p_p.max():.2f}) "
            f"| rag+ocr={LETTERS[int(np.argmax(z_e))]} ({p_e.max():.2f}) | has_ocr={bool(ocr_t)} has_rag={bool(rag_t)}",
            flush=True,
        )
    dt_san = time.monotonic() - t_san
    peak_vram = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"Sanity finished: 10 forward passes in {dt_san:.2f}s ({dt_san/10:.2f}s/pass) | Peak VRAM: {peak_vram:.2f} GiB",
        flush=True,
    )
    if args.sanity_only:
        print("--sanity-only set; exiting cleanly.", flush=True)
        return

    # ==========================================================================
    # PASS 1: PURE VISION (EXACT TRAINING PROMPT @ 448px) ON ALL 3,947 TEST ROWS
    # ==========================================================================
    p1_done_path = OUT_DIR / "pass1_pure_logits.npy"
    p1_part_path = OUT_DIR / "pass1_pure_partial.npz"

    if p1_done_path.is_file():
        z_pure = np.load(p1_done_path).astype(np.float32)
        assert z_pure.shape == (n, 5)
        print(f"\n[Pass 1] Reused completed pure-vision logits: {p1_done_path}", flush=True)
    else:
        z_pure = np.full((n, 5), np.nan, dtype=np.float32)
        done_p1 = np.zeros(n, dtype=bool)
        if p1_part_path.is_file():
            ck = np.load(p1_part_path)
            if ck["logits"].shape == (n, 5):
                z_pure = ck["logits"].astype(np.float32)
                done_p1 = ck["done"].astype(bool)
                print(f"\n[Pass 1] Resuming from {int(done_p1.sum())}/{n} completed rows.", flush=True)
        else:
            print(f"\n[Pass 1] Starting Pure-Vision scoring @ {PURE_IMAGE_MAX_SIDE}px on {n:,} test rows...", flush=True)

        t1 = time.monotonic()
        scored = 0
        for i, row in enumerate(test_rows):
            if done_p1[i]:
                continue
            z_pure[i] = score_single_row(model, processor, row, PURE_IMAGE_MAX_SIDE, compute_dtype)
            done_p1[i] = True
            scored += 1
            if scored % args.save_every_p1 == 0 or i == n - 1:
                np.savez(p1_part_path, logits=z_pure, done=done_p1)
                done_cnt = int(done_p1.sum())
                rate = scored / max(time.monotonic() - t1, 1e-6)
                eta_min = (n - done_cnt) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Pass 1] {done_cnt:4d}/{n} ({100.0*done_cnt/n:5.1f}%) | "
                    f"{rate:.2f} img/s | ETA={eta_min:.1f} min | VRAM={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                    flush=True,
                )

        assert bool(done_p1.all()) and not np.isnan(z_pure).any()
        np.save(p1_done_path, z_pure)
        if p1_part_path.is_file():
            p1_part_path.unlink()
        print(f"[Pass 1] Complete in {(time.monotonic()-t1)/60.0:.2f} min -> {p1_done_path}", flush=True)

    # Save Pure-Vision baseline submission right away
    pure_preds = [LETTERS[int(k)] for k in np.argmax(z_pure, axis=1)]
    write_and_verify_submission(test_rows, pure_preds, OUT_DIR / "submission_pure_vision.csv")

    # ==========================================================================
    # ADAPTIVE UNCERTAINTY ROUTING
    # ==========================================================================
    routed_mask, sig = compute_router_mask(z_pure, test_rows, ocr_map, rag_map)
    routed_indices = np.where(routed_mask)[0].tolist()
    n_routed = len(routed_indices)
    n_routed_ev = int(np.sum(routed_mask & (sig["has_ocr"] | sig["has_rag"])))
    n_routed_rag = int(np.sum(routed_mask & sig["has_rag"]))
    n_routed_ocr = int(np.sum(routed_mask & sig["has_ocr"]))
    np.save(OUT_DIR / "routed_mask.npy", routed_mask)

    print(
        f"\n[Router] Routed {n_routed:,}/{n:,} ({100.0*n_routed/n:.1f}%) uncertain rows to Pass 2 "
        f"(with RAG={n_routed_rag:,}, with OCR={n_routed_ocr:,}, with either={n_routed_ev:,})",
        flush=True,
    )

    # ==========================================================================
    # PASS 2: ADAPTIVE RAG + OCR + HIGH-RES 560px + CYCLIC TTA ON ROUTED ROWS
    # ==========================================================================
    p2_done_path = OUT_DIR / "pass2_rag_tta_probs.npy"
    p2_part_path = OUT_DIR / "pass2_rag_tta_partial.npz"

    if p2_done_path.is_file():
        p_pass2 = np.load(p2_done_path).astype(np.float32)
        assert p_pass2.shape == (n, 5)
        print(f"\n[Pass 2] Reused completed Pass 2 probs: {p2_done_path}", flush=True)
    else:
        p_pass2 = np.full((n, 5), np.nan, dtype=np.float32)
        done_p2 = np.zeros(n, dtype=bool)
        if p2_part_path.is_file():
            ck = np.load(p2_part_path)
            if ck["probs"].shape == (n, 5):
                p_pass2 = ck["probs"].astype(np.float32)
                done_p2 = ck["done"].astype(bool)
                already = int(np.sum(done_p2 & routed_mask))
                print(f"\n[Pass 2] Resuming from {already}/{n_routed} routed rows.", flush=True)
        else:
            print(
                f"\n[Pass 2] Starting Adaptive RAG+OCR+TTA {tta_shifts} @ {EXPERT_IMAGE_MAX_SIDE}px "
                f"on {n_routed:,} routed rows...",
                flush=True,
            )

        t2 = time.monotonic()
        scored_r = 0
        for pos, idx in enumerate(routed_indices):
            if done_p2[idx]:
                continue
            r = test_rows[idx]
            rid = str(r["id"])
            # Use OCR on OCR-category or whenever OCR text exists; always include surgical RAG when present
            ocr_t = ocr_map.get(rid, "")
            rag_t = rag_map.get(rid, "")

            accum_p = np.zeros(5, dtype=np.float64)
            for s in tta_shifts:
                sr = shift_row_options(r, s)
                z_s = score_single_row(
                    model, processor, sr, EXPERT_IMAGE_MAX_SIDE, compute_dtype,
                    ocr_text=ocr_t, rag_ctx=rag_t,
                )
                z_u = center_logits_np(unpermute_cyclic_logits(z_s, s))
                accum_p += softmax_np(z_u / TTA_TEMP)
            p_pass2[idx] = (accum_p / len(tta_shifts)).astype(np.float32)
            done_p2[idx] = True
            scored_r += 1

            if scored_r % args.save_every_p2 == 0 or pos == n_routed - 1:
                np.savez(p2_part_path, probs=p_pass2, done=done_p2)
                done_cnt = int(np.sum(done_p2 & routed_mask))
                rate = scored_r / max(time.monotonic() - t2, 1e-6)
                eta_min = (n_routed - done_cnt) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Pass 2] {done_cnt:4d}/{n_routed} ({100.0*done_cnt/max(n_routed,1):5.1f}%) | "
                    f"{rate:.2f} row/s | ETA={eta_min:.1f} min",
                    flush=True,
                )

        assert bool(done_p2[routed_mask].all()) and not np.isnan(p_pass2[routed_mask]).any()
        np.save(p2_done_path, p_pass2)
        if p2_part_path.is_file():
            p2_part_path.unlink()
        print(f"[Pass 2] Complete in {(time.monotonic()-t2)/60.0:.2f} min -> {p2_done_path}", flush=True)

    # ==========================================================================
    # ADAPTIVE CALIBRATED PROBABILITY FUSION & FINAL KAGGLE SUBMISSION
    # ==========================================================================
    p_pure = softmax_np(center_logits_np(z_pure) / T_ROUTER).astype(np.float32)
    p_final = p_pure.copy()

    for idx in routed_indices:
        has_ev = bool(sig["has_ocr"][idx] or sig["has_rag"][idx])
        w2 = W_RAG_EVIDENCE if has_ev else W_TTA_ONLY
        p_final[idx] = (1.0 - w2) * p_pure[idx] + w2 * p_pass2[idx]

    np.save(OUT_DIR / "final_probs.npy", p_final)
    final_preds = [LETTERS[int(k)] for k in np.argmax(p_final, axis=1)]

    # Flip diagnostics
    flips = [i for i in range(n) if final_preds[i] != pure_preds[i]]
    flip_by_cat = Counter(test_rows[i]["category"] for i in flips)
    flips_with_rag = sum(1 for i in flips if sig["has_rag"][i])
    flips_with_ocr = sum(1 for i in flips if sig["has_ocr"][i])

    # Export both local archive copy and top-level d:\Ruet\submission_ready.csv
    write_and_verify_submission(test_rows, final_preds, OUT_DIR / "submission_adaptive_rag.csv")
    shutil.copy2(OUT_DIR / "submission_adaptive_rag.csv", TOP_SUB_PATH)
    write_and_verify_submission(test_rows, final_preds, TOP_SUB_PATH)

    # Export probability CSV for downstream ensembling
    prob_csv = OUT_DIR / "test_probs_adaptive_rag.csv"
    with prob_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred", "routed", "p_A", "p_B", "p_C", "p_D", "p_E"])
        for i, r in enumerate(test_rows):
            w.writerow([
                r["id"], final_preds[i], int(routed_mask[i]),
                f"{p_final[i,0]:.6f}", f"{p_final[i,1]:.6f}", f"{p_final[i,2]:.6f}",
                f"{p_final[i,3]:.6f}", f"{p_final[i,4]:.6f}",
            ])

    summary = {
        "base_model": BASE_MODEL_REPO,
        "adapter_dir": str(adapter_dir),
        "test_rows": n,
        "routed_rows": n_routed,
        "routed_pct": round(100.0 * n_routed / n, 2),
        "routed_with_rag": n_routed_rag,
        "routed_with_ocr": n_routed_ocr,
        "flips_from_pure": len(flips),
        "flips_with_rag": flips_with_rag,
        "flips_with_ocr": flips_with_ocr,
        "flip_by_category": dict(flip_by_cat),
        "pure_dist": dict(Counter(pure_preds)),
        "final_dist": dict(Counter(final_preds)),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "submission_ready_path": str(TOP_SUB_PATH),
    }
    (OUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
