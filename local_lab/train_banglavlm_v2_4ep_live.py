"""
BanglaVLM-v2 (SmolVLM2-2.2B-Instruct + Bangla-Bayanno-Chitrojera LoRA) 4-Epoch Training
=======================================================================================
Uses our latest Evidence Architecture (PaddleOCR-VL + Surgical Cultural Bangla Wiki RAG):
  - Base Model       : HuggingFaceTB/SmolVLM2-2.2B-Instruct (native bfloat16, no 4-bit loss)
  - Pretrained LoRA  : bhaskar1707/smolvlm2-bangla-bayanno-chitrojera-lora (merged cleanly in BF16)
  - Train / Val      : 100% leakage-free Fold-0 split (2,380 train / 596 val)
  - Evidence Caches  : PaddleOCR-VL (hybrid_paddle_ocr_100pct.json) + Surgical RAG (rag_surgical_100pct.json)
                       with 15% OCR/RAG dropout + option shuffling (p=1.0) + label smoothing (0.08)
  - Max Epochs       : 4 (cosine annealed to 0 at Epoch 4 + Early Stopping)
  - Step Logging     : Every 20 optimizer steps -> Train Loss + Val Loss (NLL) + Val Accuracy
  - Epoch Logging    : Every epoch -> Full 596-row Val Accuracy, Val Loss (NLL), Per-Category Accuracy
  - Live Monitoring  : Real-time flushed train_live.log, step_metrics_20.csv, epoch_metrics.csv, live_status.json

Monitor live in PowerShell:
  Get-Content -Path "d:\\Ruet\\local_lab\\runs\\banglavlm_v2_4ep_evidence_live\\train_live.log" -Wait -Tail 40
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
CACHE_DIR = LAB_DIR / "cache"
RUNS_DIR = LAB_DIR / "runs"

BASE_MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
BANGLAVLM_V2_ADAPTER_ID = "bhaskar1707/smolvlm2-bangla-bayanno-chitrojera-lora"
DEFAULT_OCR_CACHE = CACHE_DIR / "hybrid_paddle_ocr_100pct.json"
DEFAULT_RAG_CACHE = CACHE_DIR / "rag_surgical_100pct.json"

LETTERS = "ABCDE"
SYSTEM_PROMPT = (
    "আপনি একজন বাংলাদেশি সংস্কৃতি, ইতিহাস, ভূগোল, দৈনন্দিন জীবন ও দৃশ্য-বিশ্লেষণে দক্ষ এআই সহায়ক। "
    "ছবির সূক্ষ্ম দৃশ্যমান উপাদান, বাম-ডান ও অবস্থানগত সম্পর্ক, যেকোনো বাংলা বা ইংরেজি লেখা/সাইনবোর্ড/ব্যানার "
    "এবং বাংলাদেশি সাংস্কৃতিক প্রেক্ষাপট মনোযোগ দিয়ে বিশ্লেষণ করুন। "
    "প্রদত্ত অফলাইন OCR লেখা বা উইকিপিডিয়া তথ্যকোষ সহায়ক সূত্র হিসেবে ব্যবহার করুন, তবে সর্বদা ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে সবচেয়ে সঠিক উত্তর বেছে নিন।"
)
TEXT_LORA_SUFFIXES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
CONNECTOR_KEYWORDS = ("connector", "modality_projection", "projector", "merger")
VISION_KEYWORDS = ("vision_model", "vision_tower", "visual")


class LiveLogger:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = run_dir / "train_live.log"
        self.status_path = run_dir / "live_status.json"
        self.step_csv_path = run_dir / "step_metrics_20.csv"
        self.epoch_csv_path = run_dir / "epoch_metrics.csv"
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

    def append_csv(self, path: Path, row: dict) -> None:
        write_hdr = not path.is_file() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(row)
            f.flush()

    def close(self) -> None:
        self._fh.close()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_image(row: dict, max_side: int, train_aug: bool = False, rng: random.Random | None = None) -> Image.Image:
    with Image.open(DATA_DIR / row["image"]) as f:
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

    if train_aug and rng is not None and rng.random() < 0.35:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.92, 1.08))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.92, 1.08))
    return img


def permute_training_options(row: dict, rng: random.Random, p_shuffle: float = 1.0) -> dict:
    if rng.random() >= p_shuffle:
        return row
    order = list(range(5))
    rng.shuffle(order)
    old_y = LETTERS.index(row["answer"])
    return {
        **row,
        "options_bn": [row["options_bn"][j] for j in order],
        "answer": LETTERS[order.index(old_y)],
    }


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


def build_user_text(row: dict, ocr_text: str = "", rag_context: str = "") -> str:
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, row["options_bn"], strict=True))
    ctx_lines = []
    if ocr_text:
        ctx_lines.append(f"ছবিতে শনাক্তকৃত সম্ভাব্য লেখা (OCR): {ocr_text}")
    if rag_context:
        ctx_lines.append(f"প্রাসঙ্গিক তথ্যকোষ (উইকিপিডিয়া):\n{rag_context}")
    ctx_block = ("\n" + "\n".join(ctx_lines) + "\n") if ctx_lines else "\n"
    return (
        "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "
        "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\n"
        f"প্রশ্ন: {row['question_bn']}"
        f"{ctx_block}"
        f"{options}"
    )


def load_banglavlm_v2_for_training(
    lora_r: int, lora_alpha: int, lora_dropout: float, img_longest_edge: int, logger: LiveLogger
):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    logger.log(f"[Loader] Loading processor from {BASE_MODEL_ID} ...")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    # Cap tile upscaling to img_longest_edge (768 = max 2x2+1=5 tiles of 384px, fast & VRAM-safe on 8GB)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size = {"longest_edge": img_longest_edge}
    tokenizer = processor.tokenizer

    option_tokens = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in option_tokens) or len({t[0] for t in option_tokens}) != 5:
        raise ValueError(f"Expected 1 token per option A-E, got {option_tokens}")
    raw_option_ids = [t[0] for t in option_tokens]
    logger.log(f"[Loader] Option token IDs A-E: {raw_option_ids} | image_processor.size={processor.image_processor.size}")

    logger.log(f"[Loader] Loading {BASE_MODEL_ID} in {compute_dtype} on CPU for clean BanglaVLM-v2 LoRA merge...")
    load_kwargs = dict(dtype=compute_dtype, low_cpu_mem_usage=True, attn_implementation="sdpa", use_kernels=False)
    try:
        base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL_ID, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL_ID, **load_kwargs)

    logger.log(f"[Loader] Merging BanglaVLM-v2 adapter: {BANGLAVLM_V2_ADAPTER_ID} ...")
    peft_v2 = PeftModel.from_pretrained(base, BANGLAVLM_V2_ADAPTER_ID)
    base = peft_v2.merge_and_unload()
    del peft_v2
    gc.collect()

    # Replace lm_head with exact 5-row OptionHead (mathematically identical for A-E logits, saves VRAM)
    if hasattr(base, "lm_head") and isinstance(base.lm_head, torch.nn.Linear):
        w_full = base.lm_head.weight.detach()
        w5 = w_full[raw_option_ids].clone().to(dtype=compute_dtype)
        opt_head = torch.nn.Linear(w5.shape[1], 5, bias=False, dtype=compute_dtype)
        opt_head.weight.data.copy_(w5)
        opt_head.weight.requires_grad_(False)
        base.lm_head = opt_head
        option_ids = torch.arange(5, dtype=torch.long, device="cuda:0")
        logger.log(f"[Loader] Replaced lm_head with exact 5-row OptionHead {tuple(w5.shape)}")
    else:
        option_ids = torch.tensor(raw_option_ids, dtype=torch.long, device="cuda:0")

    base = base.to("cuda:0")
    for p in base.parameters():
        p.requires_grad = False
        if p.ndim == 1 and p.dtype in (torch.float16, torch.bfloat16):
            p.data = p.data.to(torch.float32)

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    text_targets, conn_targets = [], []
    for name, module in base.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split(".")
        if "lm_head" in parts:
            continue
        low = name.lower()
        is_conn = any(k in low for k in CONNECTOR_KEYWORDS)
        is_vis = any(k in low for k in VISION_KEYWORDS)
        if is_conn:
            conn_targets.append(name)
        elif (not is_vis) and (parts[-1] in TEXT_LORA_SUFFIXES):
            text_targets.append(name)

    targets = text_targets + conn_targets
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    logger.log(
        f"[Loader] Ready | LLM targets={len(text_targets)}, Connector targets={len(conn_targets)} | "
        f"trainable={trainable_p:,}/{total_p:,} ({100.0*trainable_p/total_p:.2f}%) | "
        f"live VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GB"
    )
    return model, processor, option_ids, compute_dtype


def forward_scores(
    model, processor, row: dict, option_ids: torch.Tensor, max_side: int, compute_dtype,
    train_aug: bool = False, rng: random.Random | None = None,
    ocr_map: dict | None = None, rag_map: dict | None = None,
    ocr_drop: float = 0.0, rag_drop: float = 0.0,
) -> torch.Tensor:
    rid = str(row["id"])
    ocr_t = (ocr_map.get(rid, "") if ocr_map else "")
    rag_t = (rag_map.get(rid, "") if rag_map else "")
    if ocr_t and ocr_drop > 0.0 and rng is not None and rng.random() < ocr_drop:
        ocr_t = ""
    if rag_t and rag_drop > 0.0 and rng is not None and rng.random() < rag_drop:
        rag_t = ""

    user_text = build_user_text(row, ocr_text=ocr_t, rag_context=rag_t)
    img = load_image(row, max_side=max_side, train_aug=train_aug, rng=rng)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = processor(text=[prompt], images=[img], return_tensors="pt")
    inputs = {
        k: (v.to("cuda:0", dtype=compute_dtype) if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to("cuda:0") if isinstance(v, torch.Tensor) else v))
        for k, v in batch.items()
    }
    with torch.autocast(device_type="cuda", dtype=compute_dtype):
        out = model(**inputs, use_cache=False)
    return out.logits[:, -1, :].index_select(1, option_ids).float()


@torch.inference_mode()
def evaluate_rows(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    ocr_map: dict | None, rag_map: dict | None, logger: LiveLogger | None = None,
    tag: str = "Val", progress_every: int = 150, shifts: list[int] | None = None, tta_temp: float = 1.35,
):
    model.eval()
    n = len(rows)
    t0 = time.monotonic()
    shifts = shifts or [0]

    raw0 = np.zeros((n, 5), dtype=np.float32)
    for i, r in enumerate(rows):
        for try_side in [max_side, min(512, max_side), 384]:
            try:
                sc = forward_scores(
                    model, processor, r, option_ids, try_side, compute_dtype,
                    ocr_map=ocr_map, rag_map=rag_map,
                )
                raw0[i] = sc[0].cpu().numpy()
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
        if logger is not None and progress_every > 0 and ((i + 1) % progress_every == 0 or (i + 1) == n):
            el = time.monotonic() - t0
            logger.log(f"  [{tag} shift=0 @ {max_side}px] {i + 1}/{n} ({el:.1f}s, {(i + 1)/max(el, 1e-6):.2f} samp/s)")

    c0 = center_logits_np(raw0)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        logits = c0
    else:
        accum_p = softmax_np(c0 / tta_temp).astype(np.float64)
        counts = np.ones(n, dtype=np.float64)
        for s in extra:
            ts = time.monotonic()
            for i, r in enumerate(rows):
                sr = shift_row_options(r, s)
                for try_side in [max_side, min(512, max_side), 384]:
                    try:
                        sc = forward_scores(
                            model, processor, sr, option_ids, try_side, compute_dtype,
                            ocr_map=ocr_map, rag_map=rag_map,
                        )[0].cpu().numpy()
                        unp = center_logits_np(unpermute_cyclic_logits(sc, s))
                        accum_p[i] += softmax_np(unp / tta_temp)
                        counts[i] += 1.0
                        break
                    except torch.cuda.OutOfMemoryError:
                        gc.collect()
                        torch.cuda.empty_cache()
            if logger is not None:
                logger.log(f"  [{tag} shift={s} @ {max_side}px] {n}/{n} ({time.monotonic()-ts:.1f}s)")
        logits = np.log(np.clip(accum_p / counts[:, None], 1e-7, 1.0)).astype(np.float32)

    labels = np.array([LETTERS.index(r["answer"]) for r in rows], dtype=np.int64)
    preds = logits.argmax(axis=1)
    acc = float((preds == labels).mean())
    nll = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)).item())
    cats = {}
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        idx = [i for i, r in enumerate(rows) if r.get("category") == cat]
        if idx:
            cats[cat] = (float((preds[idx] == labels[idx]).mean()), len(idx))
    dist = Counter(LETTERS[int(p)] for p in preds)
    return acc, nll, cats, dist, logits, time.monotonic() - t0


def build_val_probe(va_rows: list[dict], probe_size: int, seed: int) -> list[dict]:
    if probe_size <= 0 or probe_size >= len(va_rows):
        return va_rows
    strat_key = [r.get("category", "general") for r in va_rows]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=probe_size, random_state=seed)
    idx, _ = next(sss.split(va_rows, strat_key))
    return [va_rows[int(i)] for i in sorted(idx)]


def main() -> None:
    p = argparse.ArgumentParser(description="BanglaVLM-v2 4-Epoch Evidence Trainer with Early Stopping & Live Logging")
    p.add_argument("--run-name", default="banglavlm_v2_4ep_evidence_live")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-side", type=int, default=672)
    p.add_argument("--img-longest-edge", type=int, default=768)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-merger", type=float, default=3.0e-5)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.10)
    p.add_argument("--label-smoothing", type=float, default=0.08)
    p.add_argument("--eval-every-steps", type=int, default=20)
    p.add_argument("--step-val-size", type=int, default=120)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-delta", type=float, default=0.002)
    p.add_argument("--skip-zero-shot", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    run_dir = RUNS_DIR / args.run_name
    logger = LiveLogger(run_dir)

    try:
        t_all = time.monotonic()
        tr_rows = load_jsonl(SPLITS_DIR / "split_100pct_train.jsonl")
        va_rows = load_jsonl(SPLITS_DIR / "split_100pct_val.jsonl")
        va_probe = build_val_probe(va_rows, args.step_val_size, args.seed)
        ocr_map = json.loads(DEFAULT_OCR_CACHE.read_text(encoding="utf-8"))
        rag_map = json.loads(DEFAULT_RAG_CACHE.read_text(encoding="utf-8"))

        steps_per_ep = math.ceil(len(tr_rows) / args.grad_accum)
        total_steps = steps_per_ep * args.epochs

        logger.log("=" * 84)
        logger.log(f"BANGLAVLM-V2 LIVE TRAINING | run={args.run_name}")
        logger.log(f"Model        : {BASE_MODEL_ID} + {BANGLAVLM_V2_ADAPTER_ID} (BF16 merged)")
        logger.log(f"Architecture : Evidence (PaddleOCR-VL + Surgical Bangla Wiki RAG, 15% dropout)")
        logger.log(f"Hardware     : {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/(1024**3):.2f} GB")
        logger.log(f"Dataset      : Train={len(tr_rows)} | Full Val={len(va_rows)} | Step-20 Val Probe={len(va_probe)} (stratified)")
        logger.log(f"Schedule     : Up to {args.epochs} epochs ({steps_per_ep} opt-steps/ep, {total_steps} steps) | grad_accum={args.grad_accum} | max_side={args.max_side}px")
        logger.log(f"Hyperparams  : LoRA r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout} | lr={args.lr:.1e}, lr_conn={args.lr_merger:.1e}, ls={args.label_smoothing}")
        logger.log(f"Monitoring   : Train/Val Loss & Acc every {args.eval_every_steps} steps | Full Val Acc every epoch | EarlyStop patience={args.patience} ep")
        logger.log(f"Live Files   : {logger.log_path}")
        logger.log(f"               {logger.step_csv_path}")
        logger.log(f"               {logger.epoch_csv_path}")
        logger.log("=" * 84)

        logger.write_status({"state": "loading_model", "run_name": args.run_name, "epoch": 0, "max_epochs": args.epochs})
        torch.cuda.reset_peak_memory_stats()
        model, processor, option_ids, compute_dtype = load_banglavlm_v2_for_training(
            args.lora_r, args.lora_alpha, args.lora_dropout, args.img_longest_edge, logger
        )

        # 0. Zero-Shot Baseline on full 596 val
        if args.skip_zero_shot:
            zs_acc, zs_nll = 0.2366, 1.7793
            logger.log("\n[Zero-Shot Baseline] Reusing measured BanglaVLM-v2 Zero-Shot: Full Val Acc=23.66% | Val Loss=1.7793")
        else:
            logger.log("\n[Zero-Shot Baseline] Evaluating BanglaVLM-v2 on all 596 val rows before Epoch 1...")
            zs_acc, zs_nll, zs_cats, zs_dist, zs_logits, zs_sec = evaluate_rows(
                model, processor, va_rows, option_ids, args.max_side, compute_dtype,
                ocr_map=ocr_map, rag_map=rag_map, logger=logger, tag="ZeroShot", progress_every=200,
            )
            cat_s = " | ".join(f"{k}={v[0]*100:.1f}%" for k, v in zs_cats.items())
            logger.log(f"  Zero-Shot BanglaVLM-v2: Full Val Acc={zs_acc*100:.2f}% | Val Loss={zs_nll:.4f} ({zs_sec:.1f}s) | {cat_s}")

        import bitsandbytes as bnb
        text_p, conn_p = [], []
        for n, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (conn_p if any(k in n.lower() for k in CONNECTOR_KEYWORDS) else text_p).append(param)
        groups = []
        if text_p:
            groups.append({"params": text_p, "lr": args.lr, "weight_decay": 0.05})
        if conn_p:
            groups.append({"params": conn_p, "lr": args.lr_merger, "weight_decay": 0.05})

        optimizer = bnb.optim.PagedAdamW8bit(groups)
        warmup = max(1, int(total_steps * 0.08))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
        all_trainable = [p for g in groups for p in g["params"]]

        best_acc_dir = run_dir / "best_adapter"
        best_loss_dir = run_dir / "best_loss_adapter"
        last_dir = run_dir / "last_adapter"
        for d in (best_acc_dir, best_loss_dir, last_dir):
            d.mkdir(parents=True, exist_ok=True)

        best_val_acc = zs_acc
        best_val_nll = zs_nll
        best_pair = (zs_acc, -zs_nll)
        best_epoch = 0
        no_improve_epochs = 0
        global_step = 0
        rng = random.Random(args.seed)
        epoch_history = []
        model.save_pretrained(best_acc_dir, safe_serialization=True)

        for ep in range(1, args.epochs + 1):
            model.train()
            idx_list = list(range(len(tr_rows)))
            random.Random(args.seed + ep).shuffle(idx_list)
            ep_t0 = time.monotonic()
            ep_losses = []
            win20_losses = []

            logger.log(f"\n--- EPOCH {ep}/{args.epochs} START ({steps_per_ep} steps) ---")
            for step_i, start in enumerate(range(0, len(idx_list), args.grad_accum), start=1):
                win = idx_list[start:start + args.grad_accum]
                optimizer.zero_grad(set_to_none=True)
                win_loss = 0.0
                valid_n = 0

                for idx in win:
                    row = permute_training_options(tr_rows[idx], rng, p_shuffle=1.0)
                    for try_side in [args.max_side, min(512, args.max_side), 384]:
                        try:
                            scores = forward_scores(
                                model, processor, row, option_ids, try_side, compute_dtype,
                                train_aug=True, rng=rng, ocr_map=ocr_map, rag_map=rag_map,
                                ocr_drop=0.15, rag_drop=0.15,
                            )
                            y = torch.tensor([LETTERS.index(row["answer"])], dtype=torch.long, device="cuda:0")
                            loss = F.cross_entropy(scores, y, label_smoothing=args.label_smoothing)
                            if torch.isfinite(loss):
                                (loss / len(win)).backward()
                                win_loss += float(loss.item())
                                valid_n += 1
                            del scores, y, loss
                            break
                        except torch.cuda.OutOfMemoryError:
                            logger.log(f"  [WARN] Train OOM on {row['id']} @ {try_side}px -> fallback smaller side")
                            gc.collect()
                            torch.cuda.empty_cache()

                if valid_n > 0:
                    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                    optimizer.step()
                    scheduler.step()
                    step_loss = win_loss / valid_n
                else:
                    scheduler.step()
                    step_loss = float("nan")

                global_step += 1
                if not math.isnan(step_loss):
                    ep_losses.append(step_loss)
                    win20_losses.append(step_loss)

                if step_i % 5 == 0 and (step_i % args.eval_every_steps != 0) and (step_i != steps_per_ep):
                    el_ep = time.monotonic() - ep_t0
                    eta_ep = (el_ep / step_i) * (steps_per_ep - step_i) / 60.0
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    cur_tr = float(np.mean(win20_losses[-5:])) if win20_losses else float("nan")
                    logger.log(
                        f"  [Ep {ep}/{args.epochs} | Step {step_i:3d}/{steps_per_ep} (G:{global_step:4d})] "
                        f"train_loss={cur_tr:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"vram={vram_gb:.2f}GB | ep_eta={eta_ep:.1f}m"
                    )

                if step_i % args.eval_every_steps == 0:
                    tr_loss_20 = float(np.mean(win20_losses)) if win20_losses else float("nan")
                    tr_loss_ep = float(np.mean(ep_losses)) if ep_losses else float("nan")
                    win20_losses = []

                    val_p_acc, val_p_nll, _, _, _, val_p_sec = evaluate_rows(
                        model, processor, va_probe, option_ids, args.max_side, compute_dtype,
                        ocr_map=ocr_map, rag_map=rag_map, logger=None, tag=f"Step{global_step}", progress_every=0,
                    )
                    model.train()

                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    el_min = (time.monotonic() - t_all) / 60.0
                    lr_now = scheduler.get_last_lr()[0]

                    logger.log(
                        f"  >>> [STEP {global_step:4d} | Ep {ep}/{args.epochs} ({step_i:3d}/{steps_per_ep})] "
                        f"TrainLoss(20)={tr_loss_20:.4f} | TrainLoss(ep)={tr_loss_ep:.4f} | "
                        f"ValLoss={val_p_nll:.4f} | ValAcc={val_p_acc*100:.2f}% (n={len(va_probe)}, {val_p_sec:.0f}s) | "
                        f"LR={lr_now:.2e} | VRAM={vram_gb:.2f}GB | Total={el_min:.1f}m"
                    )
                    logger.append_csv(logger.step_csv_path, {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "global_step": global_step,
                        "epoch": ep,
                        "epoch_step": step_i,
                        "steps_per_epoch": steps_per_ep,
                        "lr": f"{lr_now:.6e}",
                        "train_loss_20": round(tr_loss_20, 4),
                        "train_loss_ep": round(tr_loss_ep, 4),
                        "val_n": len(va_probe),
                        "val_loss": round(val_p_nll, 4),
                        "val_acc_pct": round(val_p_acc * 100.0, 2),
                        "val_sec": round(val_p_sec, 1),
                        "vram_peak_gb": round(vram_gb, 2),
                        "elapsed_min": round(el_min, 2),
                    })
                    logger.write_status({
                        "state": "training",
                        "run_name": args.run_name,
                        "epoch": ep,
                        "max_epochs": args.epochs,
                        "epoch_step": step_i,
                        "steps_per_epoch": steps_per_ep,
                        "global_step": global_step,
                        "last_20_train_loss": round(tr_loss_20, 4),
                        "last_20_val_loss": round(val_p_nll, 4),
                        "last_20_val_acc_pct": round(val_p_acc * 100.0, 2),
                        "best_val_acc_pct": round(best_val_acc * 100.0, 2),
                        "best_val_nll": round(best_val_nll, 4),
                        "best_epoch": best_epoch,
                        "vram_peak_gb": round(vram_gb, 2),
                        "elapsed_min": round(el_min, 2),
                    })

            # End-of-epoch full 596-row validation
            ep_train_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
            logger.log(f"\n[Epoch {ep}/{args.epochs}] Running FULL validation on all {len(va_rows)} rows...")
            val_acc, val_nll, val_cats, val_dist, val_logits, val_sec = evaluate_rows(
                model, processor, va_rows, option_ids, args.max_side, compute_dtype,
                ocr_map=ocr_map, rag_map=rag_map, logger=logger, tag=f"FullVal Ep{ep}", progress_every=200,
            )

            model.save_pretrained(last_dir, safe_serialization=True)

            improved = False
            tags = []
            if (val_acc, -val_nll) > best_pair:
                best_pair = (val_acc, -val_nll)
                model.save_pretrained(best_acc_dir, safe_serialization=True)
                np.save(run_dir / "best_val_logits.npy", val_logits)
                tags.append("NEW_BEST_ACC")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = ep
                improved = True
            if val_nll < (best_val_nll - args.min_delta):
                best_val_nll = val_nll
                model.save_pretrained(best_loss_dir, safe_serialization=True)
                tags.append("NEW_BEST_LOSS")
                improved = True

            if improved:
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            ep_min = (time.monotonic() - ep_t0) / 60.0
            total_min = (time.monotonic() - t_all) / 60.0
            dist_s = " ".join(f"{c}:{val_dist.get(c, 0)}" for c in LETTERS)
            cat_s = " | ".join(f"{k}={v[0]*100:.1f}%" for k, v in val_cats.items())

            logger.log("=" * 84)
            logger.log(f"EPOCH {ep}/{args.epochs} COMPLETE ({ep_min:.1f}m | Total {total_min:.1f}m) {' '.join(tags)}")
            logger.log(f"  Train Loss : {ep_train_loss:.4f} | Full Val Loss (NLL) : {val_nll:.4f} | Full Val Acc : {val_acc*100:.2f}% (n={len(va_rows)})")
            logger.log(f"  Categories : {cat_s}")
            logger.log(f"  Pred Dist  : {dist_s} | VRAM Peak: {vram_gb:.2f} GB")
            logger.log(f"  Best So Far: Acc={best_val_acc*100:.2f}% (Ep {best_epoch}) | Loss={best_val_nll:.4f} | EarlyStop={no_improve_epochs}/{args.patience}")
            logger.log("=" * 84)

            ep_record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "epoch": ep,
                "global_step": global_step,
                "train_loss": round(ep_train_loss, 4),
                "full_val_loss": round(val_nll, 4),
                "full_val_acc_pct": round(val_acc * 100.0, 2),
                "ocr_acc_pct": round(val_cats.get("ocr", (0.0, 0))[0] * 100.0, 2),
                "spatial_acc_pct": round(val_cats.get("spatial_lr", (0.0, 0))[0] * 100.0, 2),
                "flora_acc_pct": round(val_cats.get("flora_fauna", (0.0, 0))[0] * 100.0, 2),
                "geo_culture_acc_pct": round(val_cats.get("geo_culture", (0.0, 0))[0] * 100.0, 2),
                "people_acc_pct": round(val_cats.get("people", (0.0, 0))[0] * 100.0, 2),
                "general_acc_pct": round(val_cats.get("general", (0.0, 0))[0] * 100.0, 2),
                "is_best": bool(tags),
                "no_improve_epochs": no_improve_epochs,
                "epoch_min": round(ep_min, 2),
                "total_min": round(total_min, 2),
                "vram_peak_gb": round(vram_gb, 2),
            }
            epoch_history.append(ep_record)
            logger.append_csv(logger.epoch_csv_path, ep_record)
            (run_dir / "epoch_summary.json").write_text(json.dumps(epoch_history, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.write_status({
                "state": "epoch_complete",
                "run_name": args.run_name,
                "epoch": ep,
                "max_epochs": args.epochs,
                "last_epoch_train_loss": round(ep_train_loss, 4),
                "last_epoch_val_loss": round(val_nll, 4),
                "last_epoch_val_acc_pct": round(val_acc * 100.0, 2),
                "best_val_acc_pct": round(best_val_acc * 100.0, 2),
                "best_val_nll": round(best_val_nll, 4),
                "best_epoch": best_epoch,
                "no_improve_epochs": no_improve_epochs,
                "patience": args.patience,
                "vram_peak_gb": round(vram_gb, 2),
                "elapsed_min": round(total_min, 2),
            })

            if no_improve_epochs >= args.patience:
                logger.log(f"\n[EARLY STOPPING TRIGGERED] No improvement for {args.patience} consecutive epochs. Stopping at Epoch {ep}.")
                break

        # Post-training Prob-Cyclic TTA [0, 2, 4] on best_adapter
        logger.log(f"\n[Final Eval] Loading best_adapter (Ep {best_epoch}) for Prob-Cyclic TTA [0, 2, 4] on 596 val rows...")
        state = load_file(str(best_acc_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state)
        tta_acc, tta_nll, tta_cats, tta_dist, tta_logits, tta_sec = evaluate_rows(
            model, processor, va_rows, option_ids, args.max_side, compute_dtype,
            ocr_map=ocr_map, rag_map=rag_map, logger=logger, tag="Best+TTA", progress_every=200, shifts=[0, 2, 4],
        )
        np.save(run_dir / "best_val_logits_tta024.npy", tta_logits)
        cat_s = " | ".join(f"{k}={v[0]*100:.1f}%" for k, v in tta_cats.items())
        total_min = (time.monotonic() - t_all) / 60.0
        logger.log("=" * 84)
        logger.log(f"FINISHED {args.run_name} in {total_min:.2f} min | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB")
        logger.log(f"  Zero-Shot       : Acc={zs_acc*100:.2f}% | NLL={zs_nll:.4f}")
        logger.log(f"  Best Single-Pass: Acc={best_val_acc*100:.2f}% (Ep {best_epoch}) | Best Loss={best_val_nll:.4f}")
        logger.log(f"  Best + TTA 024  : Acc={tta_acc*100:.2f}% | NLL={tta_nll:.4f} | {cat_s}")
        logger.log("=" * 84)

        logger.write_status({
            "state": "finished",
            "run_name": args.run_name,
            "epochs_completed": len(epoch_history),
            "zero_shot_acc_pct": round(zs_acc * 100.0, 2),
            "best_val_acc_pct": round(best_val_acc * 100.0, 2),
            "best_val_nll": round(best_val_nll, 4),
            "best_tta_acc_pct": round(tta_acc * 100.0, 2),
            "best_tta_nll": round(tta_nll, 4),
            "best_epoch": best_epoch,
            "total_min": round(total_min, 2),
            "best_adapter_dir": str(best_acc_dir),
        })
    except Exception as exc:
        logger.log(f"[FATAL ERROR] {type(exc).__name__}: {exc}")
        logger.write_status({"state": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        logger.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
