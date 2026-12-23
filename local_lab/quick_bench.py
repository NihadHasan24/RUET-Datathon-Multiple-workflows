"""
Fast Local Benchmark & QLoRA Prototyping Runner for RTX 5060 Ti (8 GB VRAM, native bf16).
Mirrors notebookefea991688.ipynb (v4) on fixed 20% or 30% stratified splits.

RULEBOOK COMPLIANCE WARNING:
  This script is STRICTLY for local experimentation and validation.
  NEVER upload any adapters/checkpoints from local_lab/ to Kaggle!
  Once a code/hyperparameter change improves Val Acc + NLL here, port ONLY
  the code/settings to notebookefea991688.ipynb and re-train cleanly on Kaggle.
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import struct
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Note: avoid expandable_segments:True on Windows WDDM (triggers cuMemSetAccess OOM during 9B bnb dispatch)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file
from accelerate.hooks import remove_hook_from_module
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup
import transformers.modeling_utils as _tmu
_tmu.caching_allocator_warmup = lambda *a, **kw: None

DATA_DIR = Path(r"d:\Ruet\ruet-cse-fest-2-k-27-datathon")
LAB_DIR = Path(r"d:\Ruet\local_lab")
SPLITS_DIR = LAB_DIR / "splits"
MODELS_DIR = LAB_DIR / "models"
RUNS_DIR = LAB_DIR / "runs"
EXP_CSV = LAB_DIR / "experiments.csv"

LETTERS = "ABCDE"
SYSTEM_PROMPT = (
    "আপনি একজন বাংলাদেশি সংস্কৃতি, ইতিহাস, ভূগোল, দৈনন্দিন জীবন ও দৃশ্য-বিশ্লেষণে দক্ষ এআই সহায়ক। "
    "ছবির সূক্ষ্ম দৃশ্যমান উপাদান, বাম-ডান ও অবস্থানগত সম্পর্ক, যেকোনো বাংলা বা ইংরেজি লেখা/সাইনবোর্ড/ব্যানার "
    "এবং বাংলাদেশি সাংস্কৃতিক প্রেক্ষাপট মনোযোগ দিয়ে বিশ্লেষণ করুন। "
    "প্রদত্ত অফলাইন OCR লেখা বা উইকিপিডিয়া তথ্যকোষ সহায়ক সূত্র হিসেবে ব্যবহার করুন, তবে সর্বদা ছবির দৃশ্যমান প্রমাণের সাথে মিলিয়ে সবচেয়ে সঠিক উত্তর বেছে নিন।"
)
TEXT_LORA_SUFFIXES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
}
VISION_ROOT_PARTS = ("visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector")
MERGER_KEYWORDS = ("merger", "projector", "mm_projector", "multi_modal_projector")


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
    # Use pre-resized 560px cache when max_side <= 560 for near-zero CPU decoding overhead
    cached_rel = row.get("cached_image")
    if max_side <= 560 and cached_rel and (LAB_DIR / cached_rel).is_file():
        with Image.open(LAB_DIR / cached_rel) as f:
            img = f.convert("RGB")
    else:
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
    out = {**row, "options_bn": [row["options_bn"][(p + s) % 5] for p in range(5)]}
    if "answer" in row:
        out["answer"] = LETTERS[(LETTERS.index(row["answer"]) - s) % 5]
    return out


def unpermute_cyclic_logits(logits_np: np.ndarray, shift: int) -> np.ndarray:
    s = shift % 5
    if s == 0:
        return logits_np
    return logits_np[..., [(j - s) % 5 for j in range(5)]]


def center_logits_np(logits_np: np.ndarray) -> np.ndarray:
    return logits_np - logits_np.mean(axis=-1, keepdims=True)


def softmax_np(logits_np: np.ndarray) -> np.ndarray:
    z = logits_np - logits_np.max(axis=-1, keepdims=True)
    e = np.exp(z)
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


class CpuEmbedProxy(torch.nn.Module):
    """Frozen CPU embedding lookup that transfers only tiny sequence activations to GPU (saves ~1.89 GB VRAM on 9B)."""

    def __init__(self, weight_cpu: torch.Tensor, padding_idx: int | None = None, target_device: str = "cuda:0"):
        super().__init__()
        self.weight = torch.nn.Parameter(weight_cpu, requires_grad=False)
        self.padding_idx = padding_idx
        self.target_device = torch.device(target_device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.to("cpu"), self.weight, self.padding_idx)
        return out.to(self.target_device, non_blocking=True)


def should_use_low_vram_embed(model_dir: Path, mode: str = "auto") -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    hidden = int(text_cfg.get("hidden_size", 0))
    tied = bool(text_cfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)))
    return (hidden >= 3072) or (not tied)


def _read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _read_safetensors_rows(path: Path, key: str, row_indices: list[int] | None = None) -> torch.Tensor:
    """Read a full tensor or specific rows directly via seek/readinto (zero mmap / zero Windows access violation)."""
    dtype_map = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4)}
    hdr, data_base = _read_safetensors_header(path)
    meta = hdr[key]
    dt, elem_sz = dtype_map[meta["dtype"]]
    shape = list(meta["shape"])
    start, end = meta["data_offsets"]
    with path.open("rb") as fh:
        if row_indices is None:
            t = torch.empty(shape, dtype=dt)
            mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
            fh.seek(data_base + start)
            got = fh.readinto(mv)
            if got != (end - start):
                raise IOError(f"Short read for {key}: {got} != {end - start}")
            return t
        assert len(shape) == 2
        row_bytes = shape[1] * elem_sz
        out = torch.empty((len(row_indices), shape[1]), dtype=dt)
        out_u8 = out.view(torch.uint8).numpy()
        for k, rid in enumerate(row_indices):
            fh.seek(data_base + start + int(rid) * row_bytes)
            got = fh.readinto(memoryview(out_u8[k]).cast("B"))
            if got != row_bytes:
                raise IOError(f"Short row read for {key}[{rid}]: {got} != {row_bytes}")
        return out


def load_embed_and_option_head(model_dir: Path, option_ids_list: list[int], compute_dtype):
    """Read frozen embed_tokens (CPU) and exact 5 option rows of lm_head (GPU) directly via seek/readinto."""
    idx_path = model_dir / "model.safetensors.index.json"
    emb_key = "model.language_model.embed_tokens.weight"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        if emb_key not in wmap:
            cand = [k for k in wmap if k.endswith("embed_tokens.weight")]
            if not cand:
                raise KeyError(f"embed_tokens.weight not found in {idx_path}")
            emb_key = cand[0]
        lm_key = "lm_head.weight" if "lm_head.weight" in wmap else emb_key
        emb_file = model_dir / wmap[emb_key]
        lm_file = model_dir / wmap[lm_key]
    else:
        single = model_dir / "model.safetensors"
        emb_file = lm_file = single
        hdr, _ = _read_safetensors_header(single)
        keys = set(hdr.keys())
        if emb_key not in keys:
            cand = [k for k in keys if k.endswith("embed_tokens.weight")]
            if not cand:
                raise KeyError(f"embed_tokens.weight not found in {single}")
            emb_key = cand[0]
        lm_key = "lm_head.weight" if "lm_head.weight" in keys else emb_key

    # Read ONLY the 5 option rows of lm_head (40 KB!) and full embed_tokens directly without mmap
    w5 = _read_safetensors_rows(lm_file, lm_key, option_ids_list).to("cuda:0", dtype=compute_dtype)
    emb_w = _read_safetensors_rows(emb_file, emb_key, row_indices=None)
    return emb_w, w5


def prepare_kbit_model_memory_safe(model, use_gradient_checkpointing: bool):
    """Keep 2D+ base weights (lm_head/embed/visual) in bf16; cast only 1D norms to fp32."""
    for param in model.parameters():
        param.requires_grad = False
        if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
            param.data = param.data.to(torch.float32)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def load_model(
    model_dir: Path, for_training: bool, lora_r: int, lora_alpha: int, lora_dropout: float,
    tune_merger: bool, low_vram_mode: str = "auto",
):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    processor.tokenizer.padding_side = "left"

    option_tokens = [processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in option_tokens) or len({t[0] for t in option_tokens}) != 5:
        raise ValueError(f"Expected 1 token per option A-E, got {option_tokens}")
    raw_option_ids = [t[0] for t in option_tokens]

    use_low_vram = should_use_low_vram_embed(model_dir, low_vram_mode)
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head"],
        llm_int8_enable_fp32_cpu_offload=use_low_vram,
    )
    if use_low_vram:
        cfg_meta = json.loads((model_dir / "config.json").read_text(encoding="utf-8")) if (model_dir / "config.json").is_file() else {}
        if cfg_meta.get("model_type") == "qwen3_5":
            # Explicit submodule map without root "" catch-all so accelerate never stages 1.89 GB embed_tokens/lm_head on cuda:0
            device_map = {
                "model.visual": 0,
                "model.language_model.embed_tokens": "cpu",
                "model.language_model.layers": 0,
                "model.language_model.norm": 0,
                "model.language_model.rotary_emb": 0,
                "lm_head": "cpu",
            }
        else:
            device_map = {"": 0, "model.language_model.embed_tokens": "cpu", "lm_head": "cpu"}
    else:
        device_map = {"": 0}
    load_kwargs = dict(
        local_files_only=True,
        quantization_config=quant_cfg,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map=device_map,
        use_kernels=False,
    )
    try:
        base = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        base = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kwargs)

    if use_low_vram:
        print(f"[8GB-Safe Loader] Patching offloaded embed_tokens & lm_head | pre-patch VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB", flush=True)
        remove_hook_from_module(base, recurse=True)
        if hasattr(base, "hf_device_map"):
            delattr(base, "hf_device_map")
        pad_idx = getattr(base.model.language_model.embed_tokens, "padding_idx", None)
        # Drop accelerate's offloaded copies before loading exact tensors to minimize peak RAM
        base.lm_head = torch.nn.Identity()
        base.model.language_model.embed_tokens = torch.nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

        emb_w, w5 = load_embed_and_option_head(model_dir, raw_option_ids, compute_dtype)
        opt_head = torch.nn.Linear(w5.shape[1], 5, bias=False, device="cuda:0", dtype=compute_dtype)
        opt_head.weight.data.copy_(w5)
        opt_head.weight.requires_grad_(False)
        base.lm_head = opt_head
        base.model.language_model.embed_tokens = CpuEmbedProxy(emb_w, padding_idx=pad_idx, target_device="cuda:0")
        gc.collect()
        torch.cuda.empty_cache()
        option_ids = torch.arange(5, dtype=torch.long, device="cuda:0")
        print(
            f"[8GB-Safe Loader] CPU embed_tokens {tuple(emb_w.shape)} + exact 5-row option lm_head {tuple(w5.shape)} "
            f"| live VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB",
            flush=True,
        )
    else:
        option_ids = torch.tensor(raw_option_ids, dtype=torch.long, device="cuda:0")

    base = prepare_kbit_model_memory_safe(base, use_gradient_checkpointing=for_training)

    if for_training:
        text_targets, merger_targets = [], []
        for name, module in base.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            parts = name.split(".")
            if "lm_head" in parts:
                continue
            low = name.lower()
            is_merger = any(k in low for k in MERGER_KEYWORDS)
            is_vision = any(p in VISION_ROOT_PARTS for p in parts)
            if is_merger:
                if tune_merger:
                    merger_targets.append(name)
            elif not is_vision and parts[-1] in TEXT_LORA_SUFFIXES:
                text_targets.append(name)

        targets = text_targets + merger_targets
        print(
            f"LoRA targets: LLM={len(text_targets)}, Merger={len(merger_targets)} "
            f"(r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, dtype={compute_dtype})",
            flush=True,
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(base, lora_cfg)
        model.print_trainable_parameters()
    else:
        model = base

    model.eval()
    return model, processor, option_ids, compute_dtype


def forward_scores(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    train_aug: bool = False, rng: random.Random | None = None,
    ocr_map: dict | None = None, rag_map: dict | None = None,
    ocr_drop: float = 0.0, rag_drop: float = 0.0,
) -> torch.Tensor:
    prompts = []
    for r in rows:
        rid = str(r["id"])
        ocr_t = (ocr_map.get(rid, "") if ocr_map else "")
        rag_t = (rag_map.get(rid, "") if rag_map else "")
        if ocr_t and ocr_drop > 0.0 and rng is not None and rng.random() < ocr_drop:
            ocr_t = ""
        if rag_t and rag_drop > 0.0 and rng is not None and rng.random() < rag_drop:
            rag_t = ""
        prompts.append(prompt_for(r, ocr_text=ocr_t, rag_context=rag_t))

    images = [load_image(r, max_side=max_side, train_aug=train_aug, rng=rng) for r in rows]
    batch = processor(text=prompts, images=images, padding=True, return_tensors="pt")
    inputs = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to("cuda:0", dtype=compute_dtype) if v.is_floating_point() else v.to("cuda:0")
        else:
            inputs[k] = v

    with torch.autocast(device_type="cuda", dtype=compute_dtype):
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].index_select(1, option_ids).float()


@torch.inference_mode()
def evaluate(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shifts: list[int], tta_temp: float = 1.35, tta_conf: float = 0.82,
    ocr_map: dict | None = None, rag_map: dict | None = None, tag: str = "Val",
):
    model.eval()
    n = len(rows)
    t0 = time.monotonic()
    raw = np.zeros((n, 5), dtype=np.float32)

    for i, r in enumerate(rows):
        sc = forward_scores(model, processor, [r], option_ids, max_side, compute_dtype, ocr_map=ocr_map, rag_map=rag_map)
        raw[i] = sc[0].cpu().numpy()
        if (i + 1) % 75 == 0 or (i + 1) == n:
            el = time.monotonic() - t0
            print(f"  [{tag} shift=0 @ {max_side}px] {i + 1}/{n} ({el:.1f}s, {(i + 1)/max(el, 1e-6):.2f} samp/s)", flush=True)

    c0 = center_logits_np(raw)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        return c0, time.monotonic() - t0

    p0_cal = softmax_np(c0 / tta_temp)
    max_p0 = softmax_np(c0).max(axis=1)
    hard_idx = [i for i in range(n) if max_p0[i] < tta_conf]
    accum_prob = p0_cal.astype(np.float64).copy()
    counts = np.ones(n, dtype=np.float64)
    print(f"  [{tag} TTA] running shifts {extra} on {len(hard_idx)}/{n} uncertain rows (<{tta_conf:.2f})", flush=True)
    for s in extra:
        for i in hard_idx:
            sr = shift_row_options(rows[i], s)
            sc = forward_scores(model, processor, [sr], option_ids, max_side, compute_dtype, ocr_map=ocr_map, rag_map=rag_map).cpu().numpy()
            unp = center_logits_np(unpermute_cyclic_logits(sc, s))[0]
            accum_prob[i] += softmax_np(unp / tta_temp)
            counts[i] += 1.0
    avg_p = np.clip(accum_prob / counts[:, None], 1e-7, 1.0)
    return np.log(avg_p).astype(np.float32), time.monotonic() - t0


def metrics(logits: np.ndarray, rows: list[dict]):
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
    return acc, nll, cats, dist


def print_metrics(title: str, logits: np.ndarray, rows: list[dict]):
    acc, nll, cats, dist = metrics(logits, rows)
    n = len(rows)
    dist_s = ", ".join(f"{c}={dist.get(c, 0)} ({100.0 * dist.get(c, 0) / n:.1f}%)" for c in LETTERS)
    print(f"\n--- {title} (n={n}) ---")
    print(f"  Overall  : Accuracy = {acc * 100:.2f}% | Val NLL = {nll:.4f}")
    print(f"  Pred dist: {dist_s}")
    for cat, (ca, cn) in cats.items():
        print(f"    {cat:<12}: {ca * 100:6.2f}%  (n={cn:3d})")
    return acc, nll, cats


def main() -> None:
    p = argparse.ArgumentParser(description="Fast RTX 5060 Ti (8 GB) Local Bangla VQA Prototype Bench")
    p.add_argument("--model-dir", default=str(MODELS_DIR / "Qwen3.5-4B"))
    p.add_argument("--split", choices=["20", "30", "50", "100"], default="30")
    p.add_argument("--run-name", default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-side", type=int, default=448, help="448 (fastest, <6.5GB) or 560 (better OCR, ~7.0GB)")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-merger", type=float, default=3.0e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.10)
    p.add_argument("--label-smoothing", type=float, default=0.08)
    p.add_argument("--p-shuffle", type=float, default=1.0)
    p.add_argument("--tta-shifts", default="0", help="Comma-separated shifts, e.g. '0' or '0,2'")
    p.add_argument("--ocr-cache", default=None)
    p.add_argument("--rag-cache", default=None)
    p.add_argument("--zero-shot-only", action="store_true")
    p.add_argument("--skip-zero-shot", action="store_true")
    p.add_argument("--low-vram", choices=["auto", "on", "off"], default="auto", help="Offload frozen embed_tokens to CPU & slice lm_head to 5 option rows")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    print("=" * 68)
    print("LOCAL SANDBOX PROTOTYPE BENCHMARK (NEVER UPLOAD LOCAL WEIGHTS TO KAGGLE)")
    print("=" * 68)

    set_seed(args.seed)
    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Model not found at {model_dir}. Run download_model.py first.")

    tr_rows = load_jsonl(SPLITS_DIR / f"split_{args.split}pct_train.jsonl")
    va_rows = load_jsonl(SPLITS_DIR / f"split_{args.split}pct_val.jsonl")
    shifts = [int(x.strip()) for x in args.tta_shifts.split(",") if x.strip()]

    ocr_map = json.loads(Path(args.ocr_cache).read_text(encoding="utf-8")) if args.ocr_cache else None
    rag_map = json.loads(Path(args.rag_cache).read_text(encoding="utf-8")) if args.rag_cache else None

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{model_dir.name}_{args.split}pct_{args.max_side}px_ep{0 if args.zero_shot_only else args.epochs}_{ts_tag}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"GPU: {torch.cuda.get_device_name(0)} | Split: {args.split}% (train={len(tr_rows)}, val={len(va_rows)}) | max_side={args.max_side}px")
    t_total = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    model, processor, option_ids, compute_dtype = load_model(
        model_dir,
        for_training=(not args.zero_shot_only),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        tune_merger=True,
        low_vram_mode=args.low_vram,
    )
    live_vram = torch.cuda.memory_allocated() / (1024 ** 3)
    load_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    torch.cuda.reset_peak_memory_stats()
    print(f"Loaded model in {time.monotonic() - t_total:.1f}s | VRAM live: {live_vram:.2f} GB (load peak: {load_vram:.2f} GB)", flush=True)

    # 1. Zero-shot baseline
    if args.skip_zero_shot and not args.zero_shot_only:
        zs_logits = np.zeros((len(va_rows), 5), dtype=np.float32)
        zs_acc, zs_nll, zs_cats = 0.0, 9.99, {}
        print("Skipping Zero-Shot baseline (--skip-zero-shot).", flush=True)
    else:
        zs_logits, zs_s = evaluate(
            model, processor, va_rows, option_ids, args.max_side, compute_dtype,
            shifts=shifts if args.zero_shot_only else [0],
            ocr_map=ocr_map, rag_map=rag_map, tag="Zero-Shot",
        )
        zs_acc, zs_nll, zs_cats = print_metrics("Zero-Shot Baseline", zs_logits, va_rows)

    best_logits = zs_logits
    ft_acc, ft_nll, ft_cats = zs_acc, zs_nll, zs_cats

    # 2. QLoRA fine-tuning (if not zero-shot-only)
    if not args.zero_shot_only and args.epochs > 0:
        import bitsandbytes as bnb
        text_p, merg_p = [], []
        for n, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (merg_p if any(k in n.lower() for k in MERGER_KEYWORDS) else text_p).append(param)
        groups = []
        if text_p:
            groups.append({"params": text_p, "lr": args.lr, "weight_decay": 0.05})
        if merg_p:
            groups.append({"params": merg_p, "lr": args.lr_merger, "weight_decay": 0.05})

        optimizer = bnb.optim.PagedAdamW8bit(groups)
        steps_per_ep = math.ceil(len(tr_rows) / args.grad_accum)
        total_steps = steps_per_ep * args.epochs
        warmup = max(1, int(total_steps * 0.10))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)

        best_score = (zs_acc, -zs_nll)
        best_dir = run_dir / "best_adapter"
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(best_dir, safe_serialization=True)

        rng = random.Random(args.seed)
        all_trainable = [p for g in groups for p in g["params"]]

        for ep in range(1, args.epochs + 1):
            model.train()
            idx_list = list(range(len(tr_rows)))
            random.Random(args.seed + ep).shuffle(idx_list)
            ep_t0 = time.monotonic()
            losses = []

            for step_i, start in enumerate(range(0, len(idx_list), args.grad_accum), start=1):
                win = idx_list[start:start + args.grad_accum]
                optimizer.zero_grad(set_to_none=True)
                win_loss = 0.0
                for idx in win:
                    row = permute_training_options(tr_rows[idx], rng, p_shuffle=args.p_shuffle)
                    for try_side in [args.max_side, min(560, args.max_side), 448]:
                        try:
                            scores = forward_scores(
                                model, processor, [row], option_ids, try_side, compute_dtype,
                                train_aug=True, rng=rng, ocr_map=ocr_map, rag_map=rag_map,
                                ocr_drop=0.15, rag_drop=0.15,
                            )
                            y = torch.tensor([LETTERS.index(row["answer"])], dtype=torch.long, device="cuda:0")
                            loss = F.cross_entropy(scores, y, label_smoothing=args.label_smoothing)
                            (loss / len(win)).backward()
                            win_loss += float(loss.item())
                            del scores, y, loss
                            break
                        except torch.cuda.OutOfMemoryError:
                            print(f"  [WARN] Train OOM on {row['id']} @ {try_side}px; retrying smaller side...", flush=True)
                            gc.collect()
                            torch.cuda.empty_cache()

                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
                scheduler.step()
                losses.append(win_loss / len(win))

                if step_i % 15 == 0 or step_i == steps_per_ep:
                    el = time.monotonic() - ep_t0
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    print(
                        f"  [Ep {ep}/{args.epochs} step {step_i:3d}/{steps_per_ep}] "
                        f"loss={np.mean(losses[-15:]):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"vram_peak={vram_gb:.2f}GB | {el:.0f}s",
                        flush=True,
                    )

            val_logits, _ = evaluate(
                model, processor, va_rows, option_ids, args.max_side, compute_dtype,
                shifts=[0], ocr_map=ocr_map, rag_map=rag_map, tag=f"Val ep{ep}",
            )
            acc, nll, cats = print_metrics(f"Epoch {ep} Validation", val_logits, va_rows)
            if (acc, -nll) > best_score:
                best_score = (acc, -nll)
                best_logits = val_logits
                ft_acc, ft_nll, ft_cats = acc, nll, cats
                model.save_pretrained(best_dir, safe_serialization=True)
                print(f"  -> New best local adapter saved (Acc={acc*100:.2f}%, NLL={nll:.4f})")

        # Optional TTA on best adapter
        if len(shifts) > 1:
            state = load_file(str(best_dir / "adapter_model.safetensors"))
            set_peft_model_state_dict(model, state)
            best_logits, _ = evaluate(
                model, processor, va_rows, option_ids, args.max_side, compute_dtype,
                shifts=shifts, ocr_map=ocr_map, rag_map=rag_map, tag="Best+TTA",
            )
            ft_acc, ft_nll, ft_cats = print_metrics(f"Best + TTA {shifts}", best_logits, va_rows)

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    total_min = (time.monotonic() - t_total) / 60.0
    print(f"\n=== FINISHED {run_name} in {total_min:.2f} min | Peak VRAM = {peak_vram:.2f} / 8.00 GB ===")
    if peak_vram > 7.4:
        print("[WARN] Peak VRAM exceeded 7.4 GB; consider --max-side 448 to prevent Windows shared-RAM slowdown.")

    # Save error report sorted by wrong-prediction confidence
    probs = softmax_np(best_logits)
    errors = []
    for i, r in enumerate(va_rows):
        pred_i = int(best_logits[i].argmax())
        pred_l = LETTERS[pred_i]
        if pred_l != r["answer"]:
            errors.append({
                "id": r["id"],
                "category": r.get("category"),
                "gold": r["answer"],
                "pred": pred_l,
                "pred_conf": round(float(probs[i, pred_i]), 4),
                "gold_prob": round(float(probs[i, LETTERS.index(r["answer"])]), 4),
                "question_bn": r["question_bn"],
                "gold_opt": r["options_bn"][LETTERS.index(r["answer"])],
                "pred_opt": r["options_bn"][pred_i],
            })
    errors.sort(key=lambda x: x["pred_conf"], reverse=True)
    with (run_dir / "val_errors.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # Append summary row to experiments.csv
    row_out = {
        "timestamp": ts_tag,
        "run_name": run_name,
        "model": model_dir.name,
        "split_pct": args.split,
        "train_n": len(tr_rows),
        "val_n": len(va_rows),
        "max_side": args.max_side,
        "epochs": 0 if args.zero_shot_only else args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "tta_shifts": args.tta_shifts,
        "zs_acc": round(zs_acc * 100, 2),
        "zs_nll": round(zs_nll, 4),
        "ft_acc": round(ft_acc * 100, 2),
        "ft_nll": round(ft_nll, 4),
        "ocr_acc": round(ft_cats.get("ocr", (0.0, 0))[0] * 100, 2),
        "spatial_acc": round(ft_cats.get("spatial_lr", (0.0, 0))[0] * 100, 2),
        "flora_acc": round(ft_cats.get("flora_fauna", (0.0, 0))[0] * 100, 2),
        "culture_acc": round(ft_cats.get("geo_culture", (0.0, 0))[0] * 100, 2),
        "peak_vram_gb": round(peak_vram, 2),
        "total_min": round(total_min, 2),
    }
    write_hdr = not EXP_CSV.is_file()
    with EXP_CSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_out.keys()))
        if write_hdr:
            w.writeheader()
        w.writerow(row_out)

    print(f"Saved error log ({len(errors)} misses) -> {run_dir / 'val_errors.jsonl'}")
    print(f"Appended experiment summary -> {EXP_CSV}")
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
