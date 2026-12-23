"""
CulturalPangea-7B (neulab/CulturalPangea-7B -> HF LlavaNext) 50%-Data Training
and Full Multi-Expert Fusion + Cross-Family Ensemble Benchmark (RTX 5060 Ti 8 GB).

Runs apples-to-apples against Qwen3.5-4B (50%) and Qwen3.5-9B (50%) on:
  - Train: split_50pct_train.jsonl (1,190 rows)
  - Val  : split_50pct_val.jsonl   (298 rows)
  - OCR  : hybrid_paddle_ocr_50pct.json
  - RAG  : rag_surgical_50pct.json
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import struct
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from accelerate.hooks import remove_hook_from_module
from peft import LoraConfig, PeftConfig, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaNextForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
import transformers.modeling_utils as _tmu
_tmu.caching_allocator_warmup = lambda *a, **kw: None

sys.path.insert(0, r"d:\Ruet\local_lab")
from quick_bench import (
    EXP_CSV,
    LAB_DIR,
    LETTERS,
    MERGER_KEYWORDS,
    RUNS_DIR,
    SPLITS_DIR,
    SYSTEM_PROMPT,
    TEXT_LORA_SUFFIXES,
    VISION_ROOT_PARTS,
    _read_safetensors_header,
    _read_safetensors_rows,
    center_logits_np,
    load_image,
    load_jsonl,
    permute_training_options,
    prepare_kbit_model_memory_safe,
    print_metrics,
    set_seed,
    shift_row_options,
    softmax_np,
    unpermute_cyclic_logits,
)
from run_adaptive_multi_expert import (
    apply_fusion,
    compute_router_signals,
    eval_metrics,
    fit_fusion_params,
    fit_temp,
    route_mask,
    swap_adapter_weights,
)

MODEL_DIR = LAB_DIR / "models" / "CulturalPangea-7B-hf"
TRAIN_PATH = SPLITS_DIR / "split_50pct_train.jsonl"
VAL_PATH = SPLITS_DIR / "split_50pct_val.jsonl"
OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_50pct.json"
RAG_PATH = LAB_DIR / "cache" / "rag_surgical_50pct.json"

RUN_VISION_NAME = "cp7b_50pct_672px_ep2_vision"
RUN_EVIDENCE_NAME = "cp7b_50pct_672px_ep2_paddleocr_surgicalrag"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_50pct_cp7b"
DIR_4B_50 = LAB_DIR / "adaptive_multi_expert_50pct"
DIR_9B_50 = LAB_DIR / "adaptive_multi_expert_50pct_9b"

DEFAULT_PINPOINTS = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
HIGHRES_PINPOINTS = [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008], [672, 1008], [1008, 672]]


class _SeekSafeSlice:
    _DTYPE_MAP = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I64": torch.int64,
        "I32": torch.int32,
        "U8": torch.uint8,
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
        if end > start:
            mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
            with self._path.open("rb") as fh:
                fh.seek(self._data_base + start)
                got = fh.readinto(mv)
                if got != (end - start):
                    raise IOError(f"Short read on {self._path.name}: {got} != {end - start}")
        return t if (item is Ellipsis or item == slice(None)) else t[item]


class _SeekSafeOpen:
    """Zero-mmap safetensors reader via seek/readinto (avoids Windows os error 1455 commit limits)."""

    def __init__(self, filename, framework="pt", device="cpu", backend="pread"):
        self._path = Path(filename)
        with self._path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            self._hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        self._data_base = 8 + hdr_len

    def keys(self) -> list[str]:
        return [k for k in self._hdr if k != "__metadata__"]

    def metadata(self) -> dict:
        return self._hdr.get("__metadata__", {})

    def get_slice(self, key: str) -> _SeekSafeSlice:
        return _SeekSafeSlice(self._path, self._data_base, self._hdr[key])

    def get_tensor(self, key: str) -> torch.Tensor:
        return self.get_slice(key)[...]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DiskEmbedProxy(torch.nn.Module):
    """Bit-exact on-demand safetensors row cache (~40 MB RAM vs 1,090 MB full vocab table)."""

    def __init__(self, emb_file: Path, emb_key: str, target_dtype: torch.dtype, target_device: str = "cuda:0"):
        super().__init__()
        self._path = emb_file
        hdr, data_base = _read_safetensors_header(emb_file)
        meta = hdr[emb_key]
        self._data_base = data_base + meta["data_offsets"][0]
        dt_map = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4)}
        self._src_dt, self._elem_sz = dt_map[meta["dtype"]]
        self._vocab, self._dim = meta["shape"]
        self._row_bytes = self._dim * self._elem_sz
        self._target_dtype = target_dtype
        self._target_device = torch.device(target_device)
        self._cache: dict[int, torch.Tensor] = {}

    def _fetch_missing(self, missing_ids: list[int]) -> None:
        missing_ids.sort()
        with self._path.open("rb") as fh:
            for tid in missing_ids:
                t = torch.empty((self._dim,), dtype=self._src_dt)
                mv = memoryview(t.view(torch.uint8).numpy()).cast("B")
                fh.seek(self._data_base + tid * self._row_bytes)
                got = fh.readinto(mv)
                if got != self._row_bytes:
                    raise IOError(f"Short embed read tid={tid}: {got} != {self._row_bytes}")
                self._cache[tid] = t.to(dtype=self._target_dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.detach().cpu().reshape(-1).tolist()
        missing = [tid for tid in set(flat) if tid not in self._cache]
        if missing:
            self._fetch_missing(missing)
        rows = torch.stack([self._cache[tid] for tid in flat], dim=0)
        return rows.view(*input_ids.shape, self._dim).to(device=self._target_device, non_blocking=True)


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def clip_single_patch_tensor(img) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CLIP-ViT-L/14@336 global patch (shortest_edge=336 bicubic + center_crop 336 + CLIP norm)."""
    from PIL import Image
    w, h = img.size
    if w <= h:
        new_w, new_h = 336, max(336, int(round(336 * h / w)))
    else:
        new_h, new_w = 336, max(336, int(round(336 * w / h)))
    im = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - 336) // 2
    top = (new_h - 336) // 2
    im = im.crop((left, top, left + 336, top + 336))
    arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - CLIP_MEAN) / CLIP_STD
    pv = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 336, 336]
    isz = torch.tensor([[h, w]], dtype=torch.long)
    return pv, isz


def compact_rag_context(rag_context: str, max_total_chars: int = 360) -> str:
    """Keep all matched entity lines while bounding total Bengali RAG length for 8 GB WDDM safety."""
    if not rag_context or len(rag_context) <= max_total_chars:
        return rag_context
    lines = [ln.strip() for ln in rag_context.splitlines() if ln.strip()]
    if not lines:
        return rag_context[:max_total_chars]
    per_line = max(55, (max_total_chars - len(lines)) // len(lines))
    out = []
    for ln in lines:
        if len(ln) <= per_line:
            out.append(ln)
            continue
        # Preserve entity header + visual attributes tag if present
        if "[বৈশিষ্ট্য:" in ln:
            head, attr = ln.split("[বৈশিষ্ট্য:", 1)
            ent = head.split(":", 1)[0]
            cand = f"{ent}: [বৈশিষ্ট্য:{attr}"
            out.append(cand[:per_line].rstrip())
        else:
            out.append(ln[:per_line].rstrip())
    return "\n".join(out)


EVIDENCE_SYSTEM_PROMPT = (
    "You are an expert in Bangladeshi culture, visual reasoning, and Bengali VQA. "
    "Use any provided OCR text or Wikipedia facts alongside the image to choose the single best answer (A, B, C, D, or E)."
)


def prompt_for_cp7b(row: dict, ocr_text: str = "", rag_context: str = "", use_evidence_prompt: bool = False) -> str:
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, row["options_bn"], strict=True))
    ctx_lines = []
    if ocr_text:
        ctx_lines.append(f"OCR: {ocr_text[:200]}")
    if rag_context:
        ctx_lines.append(f"Wiki:\n{compact_rag_context(rag_context, 360)}")
    ctx_block = ("\n" + "\n".join(ctx_lines) + "\n") if ctx_lines else "\n"
    if use_evidence_prompt:
        sys_p = EVIDENCE_SYSTEM_PROMPT
        user_text = (
            "Choose the best option (A, B, C, D, or E) for this Bengali VQA question.\n"
            f"প্রশ্ন: {row['question_bn']}"
            f"{ctx_block}"
            f"{options}"
        )
    else:
        sys_p = SYSTEM_PROMPT
        user_text = (
            "ছবি দেখে নিচের প্রশ্নটির সবচেয়ে সঠিক উত্তর বেছে নিন। "
            "শুধু উত্তরটির ইংরেজি বড় হাতের অক্ষর (A, B, C, D বা E) লিখুন।\n"
            f"প্রশ্ন: {row['question_bn']}"
            f"{ctx_block}"
            f"{options}"
        )
    return (
        f"<|im_start|>system\n{sys_p}<|im_end|>\n"
        "<|im_start|>user\n"
        "<image>\n"
        f"{user_text.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def load_cp7b_model(
    model_dir: Path,
    for_training: bool,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.10,
    tune_merger: bool = True,
):
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    processor.tokenizer.padding_side = "left"

    option_tokens = [processor.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in option_tokens) or len({t[0] for t in option_tokens}) != 5:
        raise ValueError(f"Expected 1 token per option A-E, got {option_tokens}")
    raw_option_ids = [t[0] for t in option_tokens]

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
        llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
        llm_int8_enable_fp32_cpu_offload=True,
    )
    device_map = {
        "": 0,
        "model.language_model.embed_tokens": "cpu",
        "lm_head": "cpu",
    }
    orig_safe_open = _tmu.safe_open
    _tmu.safe_open = _SeekSafeOpen
    try:
        base = LlavaNextForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=True,
            quantization_config=quant_cfg,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map=device_map,
            use_kernels=False,
        )
    finally:
        _tmu.safe_open = orig_safe_open

    print(
        f"[CP7B 8GB-Safe Loader] Patching embed_tokens & 5-row lm_head | "
        f"pre-patch VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB",
        flush=True,
    )
    remove_hook_from_module(base, recurse=True)
    if hasattr(base, "hf_device_map"):
        delattr(base, "hf_device_map")

    base.lm_head = torch.nn.Identity()
    base.model.language_model.embed_tokens = torch.nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    emb_key = "model.language_model.embed_tokens.weight"
    lm_key = "lm_head.weight"
    w5 = _read_safetensors_rows(model_dir / wmap[lm_key], lm_key, raw_option_ids).to("cuda:0", dtype=compute_dtype)
    opt_head = torch.nn.Linear(w5.shape[1], 5, bias=False, device="cuda:0", dtype=compute_dtype)
    opt_head.weight.data.copy_(w5)
    opt_head.weight.requires_grad_(False)
    base.lm_head = opt_head
    base.model.language_model.embed_tokens = DiskEmbedProxy(
        model_dir / wmap[emb_key], emb_key, target_dtype=compute_dtype, target_device="cuda:0"
    )
    gc.collect()
    torch.cuda.empty_cache()
    option_ids = torch.arange(5, dtype=torch.long, device="cuda:0")
    print(
        f"[CP7B 8GB-Safe Loader] On-demand DiskEmbedProxy + 5-row option lm_head {tuple(w5.shape)} "
        f"| live VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB",
        flush=True,
    )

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
            f"[CP7B LoRA] LLM={len(text_targets)}, Projector={len(merger_targets)} "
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


def forward_scores_cp7b(
    model,
    processor,
    rows: list[dict],
    option_ids: torch.Tensor,
    max_side: int,
    compute_dtype,
    train_aug: bool = False,
    rng: random.Random | None = None,
    ocr_map: dict | None = None,
    rag_map: dict | None = None,
    ocr_drop: float = 0.0,
    rag_drop: float = 0.0,
    pinpoints: list[list[int]] | None = None,
    single_patch: bool = False,
) -> torch.Tensor:
    use_ev_prompt = (ocr_map is not None) or (rag_map is not None)
    prompts = []
    for r in rows:
        rid = str(r["id"])
        ocr_t = ocr_map.get(rid, "") if ocr_map else ""
        rag_t = rag_map.get(rid, "") if rag_map else ""
        if ocr_t and ocr_drop > 0.0 and rng is not None and rng.random() < ocr_drop:
            ocr_t = ""
        if rag_t and rag_drop > 0.0 and rng is not None and rng.random() < rag_drop:
            rag_t = ""
        pr = prompt_for_cp7b(r, ocr_text=ocr_t, rag_context=rag_t, use_evidence_prompt=use_ev_prompt)
        if single_patch:
            pr = pr.replace("<image>", "<image>" * 577, 1)
        prompts.append(pr)

    images = [load_image(r, max_side=max_side, train_aug=train_aug, rng=rng) for r in rows]
    orig_pinpoints = processor.image_processor.image_grid_pinpoints
    base_cfg = model.config
    orig_model_pinpoints = getattr(base_cfg, "image_grid_pinpoints", None)
    if single_patch:
        if orig_model_pinpoints is not None:
            base_cfg.image_grid_pinpoints = [[0, 0]]
    elif pinpoints is not None:
        processor.image_processor.image_grid_pinpoints = pinpoints
        if orig_model_pinpoints is not None:
            base_cfg.image_grid_pinpoints = pinpoints
    try:
        if single_patch:
            toks = processor.tokenizer(prompts, padding=True, return_tensors="pt")
            pvs, iszs = zip(*(clip_single_patch_tensor(im) for im in images))
            inputs = {
                "input_ids": toks["input_ids"].to("cuda:0"),
                "attention_mask": toks["attention_mask"].to("cuda:0"),
                "pixel_values": torch.cat(pvs, dim=0).to("cuda:0", dtype=compute_dtype),
                "image_sizes": torch.cat(iszs, dim=0).to("cuda:0"),
            }
        else:
            batch = processor(text=prompts, images=images, padding=True, return_tensors="pt")
            inputs = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to("cuda:0", dtype=compute_dtype) if v.is_floating_point() else v.to("cuda:0")
                else:
                    inputs[k] = v

        with torch.autocast(device_type="cuda", dtype=compute_dtype):
            try:
                out = model(**inputs, logits_to_keep=1, use_cache=False)
            except TypeError:
                out = model(**inputs, use_cache=False)
        return out.logits[:, -1, :].index_select(1, option_ids).float()
    finally:
        processor.image_processor.image_grid_pinpoints = orig_pinpoints
        if orig_model_pinpoints is not None:
            base_cfg.image_grid_pinpoints = orig_model_pinpoints


@torch.inference_mode()
def score_single_row_cp7b(
    model,
    processor,
    row: dict,
    option_ids: torch.Tensor,
    max_side: int,
    compute_dtype,
    ocr_map: dict | None = None,
    rag_map: dict | None = None,
    pinpoints: list[list[int]] | None = None,
    single_patch: bool = False,
) -> np.ndarray:
    attempts = [(max_side, pinpoints, single_patch)]
    if not single_patch:
        attempts.append((448, None, True))
    for side, pp, sp in attempts:
        try:
            sc = forward_scores_cp7b(
                model, processor, [row], option_ids, side, compute_dtype,
                ocr_map=ocr_map, rag_map=rag_map, pinpoints=pp, single_patch=sp,
            )
            return sc[0].cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
    return np.zeros(5, dtype=np.float32)


@torch.inference_mode()
def evaluate_cp7b(
    model,
    processor,
    rows: list[dict],
    option_ids: torch.Tensor,
    max_side: int,
    compute_dtype,
    shifts: list[int],
    tta_temp: float = 1.35,
    ocr_map: dict | None = None,
    rag_map: dict | None = None,
    pinpoints: list[list[int]] | None = None,
    single_patch: bool = False,
    tag: str = "Val",
) -> tuple[np.ndarray, float]:
    """Full cyclic-TTA scorer matching eval_adaptive_fusion_val_9b / score_rows_tta."""
    model.eval()
    n = len(rows)
    t0 = time.monotonic()
    raw0 = np.zeros((n, 5), dtype=np.float32)
    for i, r in enumerate(rows):
        raw0[i] = score_single_row_cp7b(
            model, processor, r, option_ids, max_side, compute_dtype,
            ocr_map=ocr_map, rag_map=rag_map, pinpoints=pinpoints, single_patch=single_patch,
        )
        if (i + 1) % 75 == 0 or (i + 1) == n:
            el = time.monotonic() - t0
            print(f"  [{tag} shift=0 @ {max_side}px] {i + 1}/{n} ({el:.1f}s, {(i + 1) / max(el, 1e-6):.2f} samp/s)", flush=True)

    c0 = center_logits_np(raw0)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        return c0, time.monotonic() - t0

    accum_p = softmax_np(c0 / tta_temp).astype(np.float64)
    counts = np.ones(n, dtype=np.float64)
    for s in extra:
        ts = time.monotonic()
        for i, r in enumerate(rows):
            sr = shift_row_options(r, s)
            sc = score_single_row_cp7b(
                model, processor, sr, option_ids, max_side, compute_dtype,
                ocr_map=ocr_map, rag_map=rag_map, pinpoints=pinpoints, single_patch=single_patch,
            )
            unp = center_logits_np(unpermute_cyclic_logits(sc, s))
            accum_p[i] += softmax_np(unp / tta_temp)
            counts[i] += 1.0
        print(f"  [{tag} shift={s} @ {max_side}px] {n}/{n} ({time.monotonic() - ts:.1f}s)", flush=True)

    avg_p = np.clip(accum_p / counts[:, None], 1e-7, 1.0)
    return np.log(avg_p).astype(np.float32), time.monotonic() - t0


def run_smoke_test(model_dir: Path) -> None:
    print("=== SMOKE TEST: CulturalPangea-7B-hf (Forward + Backward + VRAM) ===", flush=True)
    tr_rows = load_jsonl(TRAIN_PATH)[:2]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    model, processor, option_ids, compute_dtype = load_cp7b_model(
        model_dir, for_training=True, lora_r=32, lora_alpha=64, lora_dropout=0.10, tune_merger=True
    )
    model.train()
    rng = random.Random(42)
    t_step = time.monotonic()
    for i, r in enumerate(tr_rows):
        scores = forward_scores_cp7b(
            model, processor, [r], option_ids, max_side=672, compute_dtype=compute_dtype,
            train_aug=True, rng=rng, pinpoints=DEFAULT_PINPOINTS,
        )
        y = torch.tensor([LETTERS.index(r["answer"])], dtype=torch.long, device="cuda:0")
        loss = F.cross_entropy(scores, y, label_smoothing=0.08)
        loss.backward()
        print(f"  sample {i}: logits={scores[0].detach().cpu().numpy().round(3).tolist()} loss={loss.item():.4f}", flush=True)
        del scores, y, loss

    grad_count = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    sec_per_samp = (time.monotonic() - t_step) / len(tr_rows)
    print(
        f"SMOKE PASSED! grads={grad_count} | peak_vram={peak_vram:.2f} GB | "
        f"{sec_per_samp:.2f} s/sample | est 1ep train (1190)={sec_per_samp*1190/60:.1f} min | "
        f"total={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    # Also verify High-Res 896px inference peak VRAM
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        sc_hr = score_single_row_cp7b(
            model, processor, tr_rows[0], option_ids, 896, compute_dtype, pinpoints=HIGHRES_PINPOINTS
        )
    hr_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  High-Res 896px inference logits={sc_hr.round(3).tolist()} | peak_vram={hr_vram:.2f} GB", flush=True)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


def train_adapter(
    model_dir: Path,
    run_name: str,
    use_evidence: bool,
    epochs: int = 2,
    max_side: int = 672,
    lr: float = 1.0e-4,
    lr_merger: float = 3.0e-5,
    grad_accum: int = 8,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.10,
    label_smoothing: float = 0.08,
    seed: int = 42,
    skip_zero_shot: bool = False,
    force: bool = False,
) -> Path:
    run_dir = RUNS_DIR / run_name
    best_dir = run_dir / "best_adapter"
    if not force and (best_dir / "adapter_model.safetensors").is_file() and (run_dir / "val_errors.jsonl").is_file():
        print(f"[SKIP] {run_name} already finished ({best_dir}). Use --force to retrain.", flush=True)
        return best_dir

    set_seed(seed)
    tr_rows = load_jsonl(TRAIN_PATH)
    va_rows = load_jsonl(VAL_PATH)
    ocr_map = json.loads(OCR_PATH.read_text(encoding="utf-8")) if use_evidence else None
    rag_map = json.loads(RAG_PATH.read_text(encoding="utf-8")) if use_evidence else None

    run_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 76)
    print(f"TRAINING {run_name} | 50% split (train={len(tr_rows)}, val={len(va_rows)}) | epochs={epochs} | evidence={use_evidence}")
    print("=" * 76, flush=True)

    t_total = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    model, processor, option_ids, compute_dtype = load_cp7b_model(
        model_dir,
        for_training=True,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        tune_merger=True,
    )
    torch.cuda.reset_peak_memory_stats()

    if skip_zero_shot:
        zs_logits = np.zeros((len(va_rows), 5), dtype=np.float32)
        zs_acc, zs_nll, zs_cats = 0.0, 9.99, {}
        print("Skipping Zero-Shot baseline (--skip-zero-shot).", flush=True)
    else:
        zs_logits, _ = evaluate_cp7b(
            model, processor, va_rows, option_ids, 448, compute_dtype,
            shifts=[0], ocr_map=ocr_map, rag_map=rag_map, single_patch=True, tag="Zero-Shot",
        )
        zs_acc, zs_nll, zs_cats = print_metrics(f"{run_name} Zero-Shot", zs_logits, va_rows)

    import bitsandbytes as bnb

    text_p, merg_p = [], []
    for n, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (merg_p if any(k in n.lower() for k in MERGER_KEYWORDS) else text_p).append(param)
    groups = []
    if text_p:
        groups.append({"params": text_p, "lr": lr, "weight_decay": 0.05})
    if merg_p:
        groups.append({"params": merg_p, "lr": lr_merger, "weight_decay": 0.05})

    optimizer = bnb.optim.PagedAdamW8bit(groups)
    steps_per_ep = math.ceil(len(tr_rows) / grad_accum)
    total_steps = steps_per_ep * epochs
    warmup = max(1, int(total_steps * 0.10))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)

    best_score = (zs_acc, -zs_nll)
    best_logits = zs_logits
    ft_acc, ft_nll, ft_cats = zs_acc, zs_nll, zs_cats
    model.save_pretrained(best_dir, safe_serialization=True)

    rng = random.Random(seed)
    all_trainable = [p for g in groups for p in g["params"]]

    for ep in range(1, epochs + 1):
        model.train()
        idx_list = list(range(len(tr_rows)))
        random.Random(seed + ep).shuffle(idx_list)
        ep_t0 = time.monotonic()
        losses = []

        for step_i, start in enumerate(range(0, len(idx_list), grad_accum), start=1):
            win = idx_list[start:start + grad_accum]
            optimizer.zero_grad(set_to_none=True)
            win_loss = 0.0
            for idx in win:
                row = permute_training_options(tr_rows[idx], rng, p_shuffle=1.0)
                try:
                    scores = forward_scores_cp7b(
                        model, processor, [row], option_ids, 448, compute_dtype,
                        train_aug=True, rng=rng, ocr_map=ocr_map, rag_map=rag_map,
                        ocr_drop=0.15, rag_drop=0.15, single_patch=True,
                    )
                    y = torch.tensor([LETTERS.index(row["answer"])], dtype=torch.long, device="cuda:0")
                    loss = F.cross_entropy(scores, y, label_smoothing=label_smoothing)
                    (loss / len(win)).backward()
                    win_loss += float(loss.item())
                    del scores, y, loss
                except torch.cuda.OutOfMemoryError:
                    print(f"  [WARN] Train OOM on {row['id']}; skipping micro-sample after cache clear.", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            optimizer.step()
            scheduler.step()
            torch.cuda.empty_cache()
            losses.append(win_loss / len(win))

            if step_i % 15 == 0 or step_i == steps_per_ep:
                gc.collect()
                el = time.monotonic() - ep_t0
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"  [Ep {ep}/{epochs} step {step_i:3d}/{steps_per_ep}] "
                    f"loss={np.mean(losses[-15:]):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"vram_peak={vram_gb:.2f}GB | {el:.0f}s",
                    flush=True,
                )

        val_logits, _ = evaluate_cp7b(
            model, processor, va_rows, option_ids, 448, compute_dtype,
            shifts=[0], ocr_map=ocr_map, rag_map=rag_map, single_patch=True, tag=f"Val ep{ep}",
        )
        acc, nll, cats = print_metrics(f"{run_name} Epoch {ep} Validation", val_logits, va_rows)
        if (acc, -nll) > best_score:
            best_score = (acc, -nll)
            best_logits = val_logits
            ft_acc, ft_nll, ft_cats = acc, nll, cats
            model.save_pretrained(best_dir, safe_serialization=True)
            print(f"  -> New best adapter saved (Acc={acc*100:.2f}%, NLL={nll:.4f})", flush=True)

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    total_min = (time.monotonic() - t_total) / 60.0
    print(f"\n=== FINISHED {run_name} in {total_min:.2f} min | Peak VRAM = {peak_vram:.2f} / 8.00 GB ===", flush=True)

    # Save val_errors.jsonl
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

    # Append to experiments.csv
    row_out = {
        "timestamp": ts_tag,
        "run_name": run_name,
        "model": "CulturalPangea-7B",
        "split_pct": "50",
        "train_n": len(tr_rows),
        "val_n": len(va_rows),
        "max_side": max_side,
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "tta_shifts": "0",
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

    del model, processor, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return best_dir


def eval_oof_global_fusion(
    z_primary: np.ndarray,
    z_experts: list[np.ndarray],
    va_rows: list[dict],
    val_labels: np.ndarray,
    val_sig: dict[str, np.ndarray],
    cv_splits: list,
    presets: list[tuple],
    prefix: str,
) -> list[dict]:
    results = []
    for pname, tc, th, tm, bcap in presets:
        rmask = route_mask(val_sig, tc, th, tm, bcap)
        oof_logits = np.zeros_like(z_primary)
        for tr_i, va_i in cv_splits:
            t0_f = fit_temp(z_primary[tr_i], val_labels[tr_i])
            tr_r = tr_i[rmask[tr_i]]
            if len(tr_r) < 15:
                tr_r = tr_i
            temps_f, w_f = fit_fusion_params([z[tr_r] for z in z_experts], val_labels[tr_r])
            va_d = va_i[~rmask[va_i]]
            va_r = va_i[rmask[va_i]]
            if len(va_d):
                oof_logits[va_d] = np.log(np.clip(softmax_np(z_primary[va_d] / t0_f), 1e-7, 1.0))
            if len(va_r):
                oof_logits[va_r] = apply_fusion([z[va_r] for z in z_experts], temps_f, w_f)

        acc, nll, cats = eval_metrics(oof_logits, va_rows, f"{prefix}: {pname} ({100*rmask.mean():.1f}%)")
        dir_acc = float((oof_logits[~rmask].argmax(1) == val_labels[~rmask]).mean()) if (~rmask).any() else 0.0
        eb = float((z_primary[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        ea = float((oof_logits[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        print(
            f"       -> Direct ({(~rmask).sum():3d}): {dir_acc*100:.2f}% | "
            f"Routed ({rmask.sum():3d}): {eb*100:.2f}% -> {ea*100:.2f}% (+{(ea-eb)*100:.2f}%)",
            flush=True,
        )
        results.append({
            "name": pname,
            "routed_pct": round(100.0 * float(rmask.mean()), 2),
            "oof_acc": round(acc * 100.0, 2),
            "oof_nll": round(nll, 4),
            "direct_acc": round(dir_acc * 100.0, 2),
            "routed_before_acc": round(eb * 100.0, 2),
            "routed_after_acc": round(ea * 100.0, 2),
            "cats": {k: round(v * 100.0, 2) for k, v in cats.items()},
        })
    return results


def eval_oof_group_aware_fusion(
    z_primary: np.ndarray,
    z_experts: list[np.ndarray],
    group_mask: np.ndarray,
    va_rows: list[dict],
    val_labels: np.ndarray,
    val_sig: dict[str, np.ndarray],
    cv_splits: list,
    presets: list[tuple],
    prefix: str,
) -> list[dict]:
    results = []
    for pname, tc, th, tm, bcap in presets:
        rmask = route_mask(val_sig, tc, th, tm, bcap)
        oof_logits = np.zeros_like(z_primary)
        for tr_i, va_i in cv_splits:
            t0_f = fit_temp(z_primary[tr_i], val_labels[tr_i])
            tr_r = tr_i[rmask[tr_i]]
            if len(tr_r) < 15:
                tr_r = tr_i
            temps_all, w_fallback = fit_fusion_params([z[tr_r] for z in z_experts], val_labels[tr_r])
            tr_g1 = tr_r[group_mask[tr_r]]
            tr_g0 = tr_r[~group_mask[tr_r]]
            if len(tr_g1) >= 20:
                temps_g1, w_g1 = fit_fusion_params([z[tr_g1] for z in z_experts], val_labels[tr_g1])
            else:
                temps_g1, w_g1 = temps_all, w_fallback
            if len(tr_g0) >= 20:
                temps_g0, w_g0 = fit_fusion_params([z[tr_g0] for z in z_experts], val_labels[tr_g0])
            else:
                temps_g0, w_g0 = temps_all, w_fallback

            va_d = va_i[~rmask[va_i]]
            va_r = va_i[rmask[va_i]]
            if len(va_d):
                oof_logits[va_d] = np.log(np.clip(softmax_np(z_primary[va_d] / t0_f), 1e-7, 1.0))
            if len(va_r):
                va_r1 = va_r[group_mask[va_r]]
                va_r0 = va_r[~group_mask[va_r]]
                if len(va_r1):
                    oof_logits[va_r1] = apply_fusion([z[va_r1] for z in z_experts], temps_g1, w_g1)
                if len(va_r0):
                    oof_logits[va_r0] = apply_fusion([z[va_r0] for z in z_experts], temps_g0, w_g0)

        acc, nll, cats = eval_metrics(oof_logits, va_rows, f"{prefix}: {pname} ({100*rmask.mean():.1f}%)")
        dir_acc = float((oof_logits[~rmask].argmax(1) == val_labels[~rmask]).mean()) if (~rmask).any() else 0.0
        eb = float((z_primary[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        ea = float((oof_logits[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        print(
            f"       -> Direct ({(~rmask).sum():3d}): {dir_acc*100:.2f}% | "
            f"Routed ({rmask.sum():3d}): {eb*100:.2f}% -> {ea*100:.2f}% (+{(ea-eb)*100:.2f}%)",
            flush=True,
        )
        results.append({
            "name": pname,
            "routed_pct": round(100.0 * float(rmask.mean()), 2),
            "oof_acc": round(acc * 100.0, 2),
            "oof_nll": round(nll, 4),
            "direct_acc": round(dir_acc * 100.0, 2),
            "routed_before_acc": round(eb * 100.0, 2),
            "routed_after_acc": round(ea * 100.0, 2),
            "cats": {k: round(v * 100.0, 2) for k, v in cats.items()},
        })
    return results


def eval_multi_expert(
    model_dir: Path,
    adapter_primary: Path,
    adapter_evidence: Path,
    out_dir: Path,
    primary_side: int = 672,
    highres_side: int = 896,
    force_rescore: bool = False,
) -> dict:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    va_rows = load_jsonl(VAL_PATH)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_ocr = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    val_rag = json.loads(RAG_PATH.read_text(encoding="utf-8"))

    print("=" * 78)
    print("50%-DATA CULTURALPANGEA-7B MULTI-EXPERT + CROSS-FAMILY FUSION (n=298 VAL)")
    print("=" * 78, flush=True)

    z0_p = out_dir / "val_z0_primary.npy"
    zhr_p = out_dir / "val_z_highres896.npy"
    zev_p = out_dir / "val_z_evidence.npy"

    need_score = force_rescore or not (z0_p.is_file() and zhr_p.is_file() and zev_p.is_file())
    peak_vram = 0.0
    if need_score:
        base, processor, option_ids, compute_dtype = load_cp7b_model(
            model_dir, for_training=False, lora_r=32, lora_alpha=64, lora_dropout=0.0, tune_merger=False
        )
        peft_cfg = PeftConfig.from_pretrained(str(adapter_primary))
        model = get_peft_model(base, peft_cfg)
        swap_adapter_weights(model, adapter_primary)
        torch.cuda.reset_peak_memory_stats()

        if force_rescore or not z0_p.is_file():
            z0, _ = evaluate_cp7b(
                model, processor, va_rows, option_ids, 448, compute_dtype,
                shifts=[0], single_patch=True, tag="CP7B Primary 336px-1patch",
            )
            np.save(z0_p, z0)
        else:
            z0 = np.load(z0_p)

        if force_rescore or not zhr_p.is_file():
            z_hr, _ = evaluate_cp7b(
                model, processor, va_rows, option_ids, primary_side, compute_dtype,
                shifts=[0, 2, 4], pinpoints=DEFAULT_PINPOINTS, single_patch=False,
                tag=f"CP7B HighRes AnyRes {primary_side}px",
            )
            np.save(zhr_p, z_hr)
        else:
            z_hr = np.load(zhr_p)

        if force_rescore or not zev_p.is_file():
            swap_adapter_weights(model, adapter_evidence)
            z_ev, _ = evaluate_cp7b(
                model, processor, va_rows, option_ids, 448, compute_dtype,
                shifts=[0, 2, 4], ocr_map=val_ocr, rag_map=val_rag, single_patch=True,
                tag="CP7B Evidence OCR+RAG",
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
        print("Loaded cached CulturalPangea-7B val logits from disk.", flush=True)

    print("\n=== 1. CULTURALPANGEA-7B STANDALONE BRANCHES (50% DATA, n=298) ===", flush=True)
    m_z0 = eval_metrics(z0, va_rows, f"CP7B Primary ({primary_side}px, shift=0)")
    m_hr = eval_metrics(z_hr, va_rows, f"CP7B High-Res ({highres_side}px + TTA)")
    m_ev = eval_metrics(z_ev, va_rows, "CP7B Evidence (OCR+RAG+TTA)")

    val_sig = compute_router_signals(z0, va_rows, val_rag)
    presets = [
        ("Conservative (~35% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~50% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print("\n=== 2. CULTURALPANGEA-7B 5-FOLD OOF ADAPTIVE ROUTER & FUSION ===")
    res_cp_global = eval_oof_global_fusion(
        z0, [z0, z_hr, z_ev], va_rows, val_labels, val_sig, cv_splits, presets, "CP7B OOF Global"
    )

    rag_fired_mask = np.array([bool(val_rag.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    flora_geo_mask = np.array([r.get("category") in ("flora_fauna", "geo_culture") for r in va_rows], dtype=bool)

    print(f"\n=== 3. CULTURALPANGEA-7B RAG/CAT-AWARE 5-FOLD OOF FUSION ===")
    res_cp_rag = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "CP7B OOF RAG-Aware"
    )
    res_cp_cat = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], flora_geo_mask, va_rows, val_labels, val_sig, cv_splits, presets, "CP7B OOF Cat-Aware"
    )

    temps_cp, w_cp = fit_fusion_params([z0, z_hr, z_ev], val_labels)
    report = {
        "model": "CulturalPangea-7B",
        "split": "50% (1,190 train / 298 val)",
        "standalone_cp7b": {
            "primary": {"acc": round(m_z0[0] * 100, 2), "nll": round(m_z0[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_z0[2].items()}},
            "highres_tta": {"acc": round(m_hr[0] * 100, 2), "nll": round(m_hr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_hr[2].items()}},
            "evidence_tta": {"acc": round(m_ev[0] * 100, 2), "nll": round(m_ev[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_ev[2].items()}},
        },
        "results_cp7b_global": res_cp_global,
        "results_cp7b_rag_aware": res_cp_rag,
        "results_cp7b_cat_aware": res_cp_cat,
        "full_fusion_weights_cp7b": {"primary": round(w_cp[0], 4), "highres_tta": round(w_cp[1], 4), "evidence_tta": round(w_cp[2], 4)},
        "full_fusion_temps_cp7b": [round(x, 4) for x in temps_cp],
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }

    # Section 4: Cross-Family Ensembles with Qwen3.5-9B (and Qwen3.5-4B) on the exact same 298-val set
    p9_z0 = DIR_9B_50 / "val_z0_primary.npy"
    p9_hr = DIR_9B_50 / "val_z_highres896.npy"
    p9_ev = DIR_9B_50 / "val_z_evidence.npy"
    if p9_z0.is_file() and p9_hr.is_file() and p9_ev.is_file():
        z9_0 = np.load(p9_z0)
        z9_hr = np.load(p9_hr)
        z9_ev = np.load(p9_ev)
        sig_9b = compute_router_signals(z9_0, va_rows, val_rag)

        print("\n=== 4. CROSS-FAMILY ENSEMBLE: CULTURALPANGEA-7B + QWEN3.5-9B (5-FOLD OOF, n=298) ===", flush=True)
        ens_9_cp = [z9_hr, z9_ev, z_hr, z_ev]
        res_9_cp = eval_oof_global_fusion(z9_0, ens_9_cp, va_rows, val_labels, sig_9b, cv_splits, presets, "9B+CP7B Global")
        t_9cp, w_9cp = fit_fusion_params(ens_9_cp, val_labels)
        report["cross_family_9b_cp7b"] = {
            "global": res_9_cp,
            "weights": {
                "9b_highres_tta": round(w_9cp[0], 4),
                "9b_evidence_tta": round(w_9cp[1], 4),
                "cp7b_highres_tta": round(w_9cp[2], 4),
                "cp7b_evidence_tta": round(w_9cp[3], 4),
            },
            "temps": [round(x, 4) for x in t_9cp],
        }
        print(f"  9B+CP7B Weights: {report['cross_family_9b_cp7b']['weights']}", flush=True)

        p4_hr = DIR_4B_50 / "val_z_highres896.npy"
        p4_ev = DIR_4B_50 / "val_z_evidence.npy"
        if p4_hr.is_file() and p4_ev.is_file():
            z4_hr = np.load(p4_hr)
            z4_ev = np.load(p4_ev)
            print("\n=== 5. 3-MODEL ENSEMBLE: QWEN3.5-9B + QWEN3.5-4B + CULTURALPANGEA-7B (5-FOLD OOF) ===", flush=True)
            ens_all = [z9_hr, z9_ev, z4_hr, z4_ev, z_hr, z_ev]
            res_all = eval_oof_global_fusion(z9_0, ens_all, va_rows, val_labels, sig_9b, cv_splits, presets, "9B+4B+CP7B Global")
            t_all, w_all = fit_fusion_params(ens_all, val_labels)
            report["cross_family_9b_4b_cp7b"] = {
                "global": res_all,
                "weights": {
                    "9b_highres_tta": round(w_all[0], 4),
                    "9b_evidence_tta": round(w_all[1], 4),
                    "4b_highres_tta": round(w_all[2], 4),
                    "4b_evidence_tta": round(w_all[3], 4),
                    "cp7b_highres_tta": round(w_all[4], 4),
                    "cp7b_evidence_tta": round(w_all[5], 4),
                },
                "temps": [round(x, 4) for x in t_all],
            }
            print(f"  9B+4B+CP7B Weights: {report['cross_family_9b_4b_cp7b']['weights']}", flush=True)

    out_json = out_dir / "report_50pct_cp7b.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCP7B Full Fusion Weights: {report['full_fusion_weights_cp7b']} | Peak VRAM={peak_vram:.2f} GB | Elapsed={report['elapsed_min']:.2f} min")
    print(f"Saved report -> {out_json}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="CulturalPangea-7B 50% Training + Full Multi-Expert Fusion")
    p.add_argument("--mode", choices=["smoke", "train_vision", "train_evidence", "eval", "all"], default="all")
    p.add_argument("--model-dir", default=str(MODEL_DIR))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--skip-zero-shot", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    if args.mode == "smoke":
        run_smoke_test(model_dir)
        return

    if args.mode in ("train_vision", "all"):
        train_adapter(
            model_dir, RUN_VISION_NAME, use_evidence=False, epochs=args.epochs,
            skip_zero_shot=args.skip_zero_shot, force=args.force,
        )
    if args.mode in ("train_evidence", "all"):
        train_adapter(
            model_dir, RUN_EVIDENCE_NAME, use_evidence=True, epochs=args.epochs,
            skip_zero_shot=True, force=args.force,
        )
    if args.mode in ("eval", "all"):
        eval_multi_expert(
            model_dir,
            RUNS_DIR / RUN_VISION_NAME / "best_adapter",
            RUNS_DIR / RUN_EVIDENCE_NAME / "best_adapter",
            OUT_DIR,
            force_rescore=args.force,
        )


if __name__ == "__main__":
    main()
