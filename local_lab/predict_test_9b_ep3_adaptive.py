"""
Full Adaptive Multi-Expert RAG + OCR Test Inference using New Epoch-3 Qwen3.5-9B Evidence Adapter
=================================================================================================
Reuses verified cached Primary-672px & HighRes-896px-TTA logits alongside the new Epoch-3
Qwen3.5-9B Evidence adapter (77.01% single-pass Val Acc / 0.7187 Val NLL):

  Stage 1 (~15 min): Score ALL 596 Fold-0 Val rows with Epoch-3 Evidence (PaddleOCR-VL + Surgical RAG
                     + Prob-Cyclic TTA [0, 2, 4] @ 672px). Verify shift=0 reproduces 77.01%, then
                     run strict 5-Fold OOF evaluation (Balanced Adaptive & Full Fusion, Global vs RAG-Aware).
  Stage 2 (~55 min): Score ALL ~1,977 Balanced-Routed Test rows with Epoch-3 Evidence (PaddleOCR-VL
                     + Surgical RAG + Prob-Cyclic TTA [0, 2, 4] @ 672px), crash-safe every 200 rows.
  Stage 3 (<1 min) : Fit optimal temperatures & simplex weights on all 596 Val rows, fuse all 3,947
                     test predictions, verify exact sample_submission.csv alignment, and export:
                       d:\\Ruet\\submission_9b_ep3_adaptive_rag_ocr.csv

Monitor live in PowerShell:
  Get-Content -Path "d:\\Ruet\\local_lab\\adaptive_multi_expert_100pct_9b_ep3\\infer_live.log" -Wait -Tail 40
"""

import csv
import gc
import json
import os
import shutil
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
from peft import PeftModel
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, r"d:\Ruet\local_lab")
from quick_bench import load_model
from run_adaptive_multi_expert import (
    DATA_DIR,
    LAB_DIR,
    LETTERS,
    apply_fusion,
    center_logits_np,
    compute_router_signals,
    fit_fusion_params,
    fit_temp,
    load_jsonl,
    route_mask,
    score_single_row,
    shift_row_options,
    softmax_np,
    tag_category,
    unpermute_cyclic_logits,
)

MODEL_9B_DIR = LAB_DIR / "models" / "Qwen3.5-9B"
EVIDENCE_ADAPTER_EP3 = LAB_DIR / "runs" / "qwen35_9b_10ep_evidence_live" / "best_adapter"

BASE_CACHE_DIR = LAB_DIR / "adaptive_multi_expert_100pct_9b"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_100pct_9b_ep3"
SHIFT_DIR = OUT_DIR / "shifts"
TOP_SUB_PATH = Path(r"d:\Ruet\submission_9b_ep3_adaptive_rag_ocr.csv")
OLD_SUB_PATH = Path(r"d:\Ruet\submission_9b_100pct_adaptive.csv")

VAL_100_PATH = LAB_DIR / "splits" / "split_100pct_val.jsonl"
VAL_OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_100pct.json"
VAL_RAG_PATH = LAB_DIR / "cache" / "rag_surgical_100pct.json"
TEST_OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_test_full.json"
TEST_RAG_PATH = LAB_DIR / "cache" / "rag_surgical_test_full.json"

BALANCED_THRESHOLDS = (0.86, 0.44, 0.60, 0.92)
TTA_SHIFTS = [0, 2, 4]
TTA_TEMP = 1.35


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


def eval_summary(logits: np.ndarray, rows: list[dict], title: str, logger: LiveLogger) -> dict:
    labels = np.array([LETTERS.index(r["answer"]) for r in rows], dtype=np.int64)
    preds = logits.argmax(axis=1)
    acc = float((preds == labels).mean())
    nll = float(F.cross_entropy(torch.from_numpy(logits.astype(np.float32)), torch.from_numpy(labels)).item())
    cats = {}
    for cat in ["ocr", "spatial_lr", "flora_fauna", "geo_culture", "people", "general"]:
        idx = [i for i, r in enumerate(rows) if r.get("category") == cat]
        if idx:
            cats[cat] = round(float((preds[idx] == labels[idx]).mean()) * 100.0, 2)
    logger.log(
        f"  {title:<48} | Acc={acc*100:6.2f}% | NLL={nll:.4f} | "
        f"ocr={cats.get('ocr',0):5.1f}% spa={cats.get('spatial_lr',0):5.1f}% "
        f"flo={cats.get('flora_fauna',0):5.1f}% geo={cats.get('geo_culture',0):5.1f}% "
        f"ppl={cats.get('people',0):5.1f}% gen={cats.get('general',0):5.1f}%"
    )
    return {"acc": round(acc * 100.0, 2), "nll": round(nll, 4), "cats": cats}


@torch.inference_mode()
def score_one_shift_resumable(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shift: int, cache_prefix: str, ocr_map: dict, rag_map: dict,
    logger: LiveLogger, stage_name: str, save_every: int = 200, log_every: int = 100,
) -> np.ndarray:
    SHIFT_DIR.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    done_path = SHIFT_DIR / f"{cache_prefix}_s{shift}.npy"
    part_path = SHIFT_DIR / f"{cache_prefix}_s{shift}_partial.npz"

    if done_path.is_file():
        arr = np.load(done_path)
        if arr.shape == (n, 5):
            logger.log(f"  [{stage_name} shift={shift}] Reusing cached shift ({n:,} rows) <- {done_path.name}")
            return arr

    raw = np.zeros((n, 5), dtype=np.float32)
    start_i = 0
    if part_path.is_file():
        with np.load(part_path) as z:
            d = int(z["done"])
            if 0 < d < n and z["logits"].shape == (n, 5):
                raw = z["logits"].copy()
                start_i = d
                logger.log(f"  [{stage_name} shift={shift}] Resuming partial shift at {start_i:,}/{n:,}")

    t0 = time.monotonic()
    for i in range(start_i, n):
        r = shift_row_options(rows[i], shift) if (shift % 5 != 0) else rows[i]
        rid = str(r["id"])
        raw[i] = score_single_row(
            model, processor, r, option_ids, max_side, compute_dtype,
            ocr_text=ocr_map.get(rid, ""), rag_ctx=rag_map.get(rid, ""),
        )
        done_now = i + 1
        if done_now % log_every == 0 or done_now == n:
            el = time.monotonic() - t0
            rate = (done_now - start_i) / max(el, 1e-6)
            eta_m = (n - done_now) / max(rate, 1e-6) / 60.0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            logger.log(
                f"  [{stage_name} shift={shift} @ {max_side}px] "
                f"{done_now:,}/{n:,} ({100*done_now/n:5.1f}%) | {rate:.2f} samp/s | ETA {eta_m:.1f}m | VRAM={vram_gb:.2f}GB"
            )
            logger.write_status({
                "stage": stage_name,
                "shift": shift,
                "done": done_now,
                "total": n,
                "pct": round(100.0 * done_now / n, 1),
                "samp_per_sec": round(rate, 2),
                "shift_eta_min": round(eta_m, 1),
                "vram_peak_gb": round(vram_gb, 2),
            })
        if done_now % save_every == 0 and done_now < n:
            np.savez(part_path, logits=raw, done=np.int64(done_now))

    np.save(done_path, raw)
    part_path.unlink(missing_ok=True)
    return raw


@torch.inference_mode()
def score_tta_resumable(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shifts: list[int], cache_prefix: str, ocr_map: dict, rag_map: dict,
    logger: LiveLogger, stage_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    raw0 = score_one_shift_resumable(
        model, processor, rows, option_ids, max_side, compute_dtype,
        shift=0, cache_prefix=cache_prefix, ocr_map=ocr_map, rag_map=rag_map,
        logger=logger, stage_name=stage_name,
    )
    c0 = center_logits_np(raw0)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        return c0, c0

    accum_p = softmax_np(c0 / TTA_TEMP).astype(np.float64)
    counts = np.ones(len(rows), dtype=np.float64)
    for s in extra:
        raw_s = score_one_shift_resumable(
            model, processor, rows, option_ids, max_side, compute_dtype,
            shift=s, cache_prefix=cache_prefix, ocr_map=ocr_map, rag_map=rag_map,
            logger=logger, stage_name=stage_name,
        )
        unp = center_logits_np(unpermute_cyclic_logits(raw_s, s))
        accum_p += softmax_np(unp / TTA_TEMP)
        counts += 1.0
    avg_p = np.clip(accum_p / counts[:, None], 1e-7, 1.0)
    return c0, np.log(avg_p).astype(np.float32)


def run_5fold_oof_fusion(
    va_rows: list[dict], va_labels: np.ndarray, va_rag: dict,
    va_z0: np.ndarray, va_hr: np.ndarray, va_ev: np.ndarray,
    rmask: np.ndarray, rag_aware: bool,
) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    has_rag = np.array([bool(va_rag.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    oof = np.zeros_like(va_z0)

    for tr_i, va_i in skf.split(va_rows, va_labels):
        t0_f = fit_temp(va_z0[tr_i], va_labels[tr_i])
        tr_r = tr_i[rmask[tr_i]]
        if len(tr_r) < 15:
            tr_r = tr_i

        va_dir = va_i[~rmask[va_i]]
        va_rt = va_i[rmask[va_i]]
        if len(va_dir):
            oof[va_dir] = np.log(np.clip(softmax_np(va_z0[va_dir] / t0_f), 1e-7, 1.0))

        if len(va_rt):
            temps_g, weights_g = fit_fusion_params(
                [va_z0[tr_r], va_hr[tr_r], va_ev[tr_r]], va_labels[tr_r]
            )
            if not rag_aware:
                oof[va_rt] = apply_fusion([va_z0[va_rt], va_hr[va_rt], va_ev[va_rt]], temps_g, weights_g)
            else:
                tr_rag = tr_r[has_rag[tr_r]]
                tr_norag = tr_r[~has_rag[tr_r]]
                t_rag, w_rag = (
                    fit_fusion_params([va_z0[tr_rag], va_hr[tr_rag], va_ev[tr_rag]], va_labels[tr_rag])
                    if len(tr_rag) >= 20 else (temps_g, weights_g)
                )
                t_nr, w_nr = (
                    fit_fusion_params([va_z0[tr_norag], va_hr[tr_norag], va_ev[tr_norag]], va_labels[tr_norag])
                    if len(tr_norag) >= 20 else (temps_g, weights_g)
                )
                vr_rag = va_rt[has_rag[va_rt]]
                vr_nr = va_rt[~has_rag[va_rt]]
                if len(vr_rag):
                    oof[vr_rag] = apply_fusion([va_z0[vr_rag], va_hr[vr_rag], va_ev[vr_rag]], t_rag, w_rag)
                if len(vr_nr):
                    oof[vr_nr] = apply_fusion([va_z0[vr_nr], va_hr[vr_nr], va_ev[vr_nr]], t_nr, w_nr)
    return oof


def main() -> None:
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHIFT_DIR.mkdir(parents=True, exist_ok=True)
    logger = LiveLogger(OUT_DIR)

    try:
        logger.log("=" * 84)
        logger.log("QWEN3.5-9B EPOCH-3 ADAPTIVE MULTI-EXPERT (RAG + OCR + TTA) FULL TEST INFERENCE")
        logger.log(f"Adapter  : {EVIDENCE_ADAPTER_EP3}")
        logger.log(f"Out Dir  : {OUT_DIR}")
        logger.log(f"Live Log : {logger.log_path}")
        logger.log("=" * 84)

        va_rows = load_jsonl(VAL_100_PATH)
        va_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
        va_ocr = json.loads(VAL_OCR_PATH.read_text(encoding="utf-8"))
        va_rag = json.loads(VAL_RAG_PATH.read_text(encoding="utf-8"))

        test_rows = load_jsonl(DATA_DIR / "test.jsonl")
        for r in test_rows:
            r["id"] = str(r["id"])
            r["category"] = tag_category(r)
        assert len(test_rows) == 3947, f"Expected 3947 test rows, got {len(test_rows)}"
        test_ocr = json.loads(TEST_OCR_PATH.read_text(encoding="utf-8"))
        test_rag = json.loads(TEST_RAG_PATH.read_text(encoding="utf-8"))

        # Load verified cached Primary-672 & HighRes-896-TTA logits
        va_z0 = np.load(BASE_CACHE_DIR / "val_z0_primary.npy")
        va_hr = np.load(BASE_CACHE_DIR / "val_z_highres896.npy")
        te_z0 = np.load(BASE_CACHE_DIR / "test_z0_primary672.npy")
        te_hr_r = np.load(BASE_CACHE_DIR / "test_routed_z_highres896.npy")

        te_sig = compute_router_signals(te_z0, test_rows, test_rag)
        te_rmask = route_mask(te_sig, *BALANCED_THRESHOLDS)
        r_idx = np.where(te_rmask)[0].tolist()
        routed_rows = [test_rows[i] for i in r_idx]
        assert te_hr_r.shape == (len(r_idx), 5), f"Routed HighRes shape mismatch: {te_hr_r.shape} vs ({len(r_idx)}, 5)"

        logger.log(
            f"Loaded Caches | Val={len(va_rows)} | Test={len(test_rows):,} | "
            f"Balanced Routed={len(r_idx):,} ({100*te_rmask.mean():.1f}%) | "
            f"Direct={(~te_rmask).sum():,} ({100*(~te_rmask).mean():.1f}%)"
        )

        va_ev_path = OUT_DIR / "val_z_evidence_ep3_tta.npy"
        te_ev_path = OUT_DIR / "test_routed_z_evidence_ep3_tta.npy"

        peak_vram = 0.0
        if not (va_ev_path.is_file() and te_ev_path.is_file()):
            logger.write_status({"stage": "loading_model"})
            logger.log("\n[Loader] Loading Qwen3.5-9B (8GB-Safe NF4 + CpuEmbedProxy + 5-row OptionHead)...")
            base, processor, option_ids, compute_dtype = load_model(
                MODEL_9B_DIR,
                for_training=False,
                lora_r=32,
                lora_alpha=64,
                lora_dropout=0.0,
                tune_merger=False,
                low_vram_mode="auto",
            )
            model = PeftModel.from_pretrained(base, str(EVIDENCE_ADAPTER_EP3), is_trainable=False).eval()
            torch.cuda.reset_peak_memory_stats()
            logger.log(f"[Loader] Epoch-3 Evidence adapter attached | live VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GB")

            # Stage 1: Val 596 rows with RAG + OCR + TTA [0, 2, 4]
            if not va_ev_path.is_file():
                logger.log(f"\n=== STAGE 1/3: VAL ({len(va_rows)} rows) EPOCH-3 EVIDENCE (OCR+RAG+TTA {TTA_SHIFTS}) ===")
                va_ev_s0, va_ev_tta = score_tta_resumable(
                    model, processor, va_rows, option_ids, 672, compute_dtype,
                    shifts=TTA_SHIFTS, cache_prefix="val_ep3_ev672",
                    ocr_map=va_ocr, rag_map=va_rag, logger=logger, stage_name="Val Ep3 Evidence",
                )
                np.save(OUT_DIR / "val_z_evidence_ep3_s0.npy", va_ev_s0)
                np.save(va_ev_path, va_ev_tta)
                eval_summary(va_ev_s0, va_rows, "Sanity Check: Ep3 Evidence shift=0 (expect ~77.01%)", logger)
                eval_summary(va_ev_tta, va_rows, "Ep3 Evidence + Prob-Cyclic TTA [0,2,4]", logger)
            else:
                va_ev_tta = np.load(va_ev_path)
                logger.log(f"[STAGE 1] Reusing cached Val Ep3 Evidence TTA -> {va_ev_path.name}")

            # Stage 2: Routed Test rows (~1,977) with RAG + OCR + TTA [0, 2, 4]
            if not te_ev_path.is_file():
                logger.log(f"\n=== STAGE 2/3: TEST ROUTED ({len(routed_rows):,} rows) EPOCH-3 EVIDENCE (OCR+RAG+TTA {TTA_SHIFTS}) ===")
                _, te_ev_r = score_tta_resumable(
                    model, processor, routed_rows, option_ids, 672, compute_dtype,
                    shifts=TTA_SHIFTS, cache_prefix="test_ep3_routed_ev672",
                    ocr_map=test_ocr, rag_map=test_rag, logger=logger, stage_name="Test Routed Ep3 Evidence",
                )
                np.save(te_ev_path, te_ev_r)
            else:
                te_ev_r = np.load(te_ev_path)
                logger.log(f"[STAGE 2] Reusing cached Test Routed Ep3 Evidence TTA -> {te_ev_path.name}")

            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            del model, base, processor
            gc.collect()
            torch.cuda.empty_cache()
        else:
            va_ev_tta = np.load(va_ev_path)
            te_ev_r = np.load(te_ev_path)
            logger.log("[Loader] Reusing cached Val & Test Ep3 Evidence TTA logits.")

        # Stage 3: Strict 5-Fold OOF Evaluation + Final Calibrated Adaptive Fusion & Submission Verification
        logger.log("\n=== STAGE 3/3: 5-FOLD OOF CALIBRATION, FUSION & SUBMISSION VERIFICATION ===")
        va_sig = compute_router_signals(va_z0, va_rows, va_rag)
        va_rmask = route_mask(va_sig, *BALANCED_THRESHOLDS)
        full_mask = np.ones(len(va_rows), dtype=bool)

        m_p0 = eval_summary(va_z0, va_rows, "1. Primary Backbone (672px, shift=0)", logger)
        m_hr = eval_summary(va_hr, va_rows, "2. Expert-3 High-Res (896px + TTA)", logger)
        m_ev = eval_summary(va_ev_tta, va_rows, "3. NEW Ep3 Evidence (OCR+RAG+TTA)", logger)

        oof_bal_global = run_5fold_oof_fusion(va_rows, va_labels, va_rag, va_z0, va_hr, va_ev_tta, va_rmask, rag_aware=False)
        oof_bal_rag = run_5fold_oof_fusion(va_rows, va_labels, va_rag, va_z0, va_hr, va_ev_tta, va_rmask, rag_aware=True)
        oof_full_global = run_5fold_oof_fusion(va_rows, va_labels, va_rag, va_z0, va_hr, va_ev_tta, full_mask, rag_aware=False)
        oof_full_rag = run_5fold_oof_fusion(va_rows, va_labels, va_rag, va_z0, va_hr, va_ev_tta, full_mask, rag_aware=True)

        m_bal_g = eval_summary(oof_bal_global, va_rows, f"OOF Balanced Global ({100*va_rmask.mean():.1f}% routed)", logger)
        m_bal_r = eval_summary(oof_bal_rag, va_rows, f"OOF Balanced RAG-Aware ({100*va_rmask.mean():.1f}% routed)", logger)
        m_ful_g = eval_summary(oof_full_global, va_rows, "OOF Full Fusion Global (100% routed)", logger)
        m_ful_r = eval_summary(oof_full_rag, va_rows, "OOF Full Fusion RAG-Aware (100% routed)", logger)

        # Pick better Balanced calibration (Global vs RAG-Aware) strictly by 5-fold OOF (Acc, -NLL)
        use_rag_aware = (m_bal_r["acc"], -m_bal_r["nll"]) > (m_bal_g["acc"], -m_bal_g["nll"])
        chosen_mode = "rag_aware" if use_rag_aware else "global"
        logger.log(f"\n  Selected Balanced Fusion Calibration: {chosen_mode.upper()} (strictly by 5-Fold OOF)")

        t0_cal = fit_temp(va_z0, va_labels)
        temps_g, weights_g = fit_fusion_params(
            [va_z0[va_rmask], va_hr[va_rmask], va_ev_tta[va_rmask]], va_labels[va_rmask]
        )
        logger.log(f"  Direct Temp T0       : {t0_cal:.4f}")
        logger.log(f"  Global Routed Temps  : {[round(x, 4) for x in temps_g]}")
        logger.log(f"  Global Routed Weights: primary={weights_g[0]:.4f}, highres_896={weights_g[1]:.4f}, ep3_evidence={weights_g[2]:.4f}")

        test_fused = np.log(np.clip(softmax_np(te_z0 / t0_cal), 1e-7, 1.0)).astype(np.float32)
        fusion_params_log = {
            "mode": chosen_mode,
            "direct_temp": round(t0_cal, 4),
            "global_temps": [round(x, 4) for x in temps_g],
            "global_weights": {"primary": round(weights_g[0], 4), "highres_896": round(weights_g[1], 4), "ep3_evidence": round(weights_g[2], 4)},
        }

        if not use_rag_aware:
            test_fused[r_idx] = apply_fusion([te_z0[r_idx], te_hr_r, te_ev_r], temps_g, weights_g)
        else:
            va_has_rag = np.array([bool(va_rag.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
            va_rt_idx = np.where(va_rmask)[0]
            tr_rag = va_rt_idx[va_has_rag[va_rt_idx]]
            tr_nr = va_rt_idx[~va_has_rag[va_rt_idx]]
            t_rag, w_rag = fit_fusion_params([va_z0[tr_rag], va_hr[tr_rag], va_ev_tta[tr_rag]], va_labels[tr_rag])
            t_nr, w_nr = fit_fusion_params([va_z0[tr_nr], va_hr[tr_nr], va_ev_tta[tr_nr]], va_labels[tr_nr])
            logger.log(f"  RAG-Fired Weights    : primary={w_rag[0]:.4f}, highres_896={w_rag[1]:.4f}, ep3_evidence={w_rag[2]:.4f}")
            logger.log(f"  No-RAG Weights       : primary={w_nr[0]:.4f}, highres_896={w_nr[1]:.4f}, ep3_evidence={w_nr[2]:.4f}")
            fusion_params_log["rag_fired_weights"] = {"primary": round(w_rag[0], 4), "highres_896": round(w_rag[1], 4), "ep3_evidence": round(w_rag[2], 4)}
            fusion_params_log["no_rag_weights"] = {"primary": round(w_nr[0], 4), "highres_896": round(w_nr[1], 4), "ep3_evidence": round(w_nr[2], 4)}

            te_r_has_rag = np.array([bool(test_rag.get(str(routed_rows[k]["id"]), "")) for k in range(len(routed_rows))], dtype=bool)
            out_r = np.zeros_like(te_ev_r)
            if te_r_has_rag.any():
                m = te_r_has_rag
                out_r[m] = apply_fusion([te_z0[r_idx][m], te_hr_r[m], te_ev_r[m]], t_rag, w_rag)
            if (~te_r_has_rag).any():
                m = ~te_r_has_rag
                out_r[m] = apply_fusion([te_z0[r_idx][m], te_hr_r[m], te_ev_r[m]], t_nr, w_nr)
            test_fused[r_idx] = out_r

        assert np.isfinite(test_fused).all(), "Non-finite logits detected in fused test predictions!"
        np.save(OUT_DIR / "test_final_fused_ep3_balanced.npy", test_fused)

        # Write & verify submission CSV
        pred_map = {r["id"]: LETTERS[int(p)] for r, p in zip(test_rows, test_fused.argmax(axis=1))}
        with (DATA_DIR / "sample_submission.csv").open(encoding="utf-8") as fin:
            sample_ids = [row["id"] for row in csv.DictReader(fin)]
        assert len(sample_ids) == 3947

        sub_local = OUT_DIR / "submission_9b_ep3_adaptive_rag_ocr.csv"
        with sub_local.open("w", encoding="utf-8", newline="") as fout:
            w = csv.writer(fout)
            w.writerow(["id", "answer"])
            for sid in sample_ids:
                ans = pred_map[sid]
                assert ans in LETTERS
                w.writerow([sid, ans])
        shutil.copy2(sub_local, TOP_SUB_PATH)

        # Strict read-back check
        with TOP_SUB_PATH.open(encoding="utf-8") as fin:
            check_rows = list(csv.DictReader(fin))
        assert len(check_rows) == 3947
        assert [r["id"] for r in check_rows] == sample_ids
        assert all(r["answer"] in LETTERS for r in check_rows)

        # Compare vs Primary & vs previous 2-epoch submission
        n_flipped_primary = int((te_z0[r_idx].argmax(axis=1) != test_fused[r_idx].argmax(axis=1)).sum())
        diff_vs_old = None
        if OLD_SUB_PATH.is_file():
            with OLD_SUB_PATH.open(encoding="utf-8") as fin:
                old_rows = list(csv.DictReader(fin))
            if len(old_rows) == len(check_rows):
                diff_vs_old = sum(1 for a, b in zip(old_rows, check_rows) if a["answer"] != b["answer"])

        dist = Counter(r["answer"] for r in check_rows)
        dist_str = {c: f"{dist[c]} ({100*dist[c]/len(check_rows):.1f}%)" for c in LETTERS}
        total_min = (time.monotonic() - t_all) / 60.0

        report = {
            "adapter": str(EVIDENCE_ADAPTER_EP3),
            "val_596": {
                "primary_672": m_p0,
                "highres_896_tta": m_hr,
                "ep3_evidence_tta": m_ev,
                "oof_balanced_global": m_bal_g,
                "oof_balanced_rag_aware": m_bal_r,
                "oof_full_global": m_ful_g,
                "oof_full_rag_aware": m_ful_r,
            },
            "fusion_params": fusion_params_log,
            "test_3947": {
                "routed_count": len(r_idx),
                "routed_pct": round(100.0 * len(r_idx) / 3947.0, 2),
                "flipped_vs_primary": n_flipped_primary,
                "changed_vs_old_ep2_sub": diff_vs_old,
                "class_balance": dist_str,
                "submission_path": str(TOP_SUB_PATH),
            },
            "peak_vram_gb": round(peak_vram, 2),
            "total_min": round(total_min, 2),
        }
        (OUT_DIR / "report_100pct_9b_ep3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.log("\n" + "=" * 84)
        logger.log(f"VERIFIED SUBMISSION READY -> {TOP_SUB_PATH}")
        logger.log(f"  Backup copy        : {sub_local}")
        logger.log(f"  Row count          : {len(check_rows):,} rows (exact sample_submission.csv order, 0 NaNs)")
        logger.log(f"  Class balance      : {dist_str}")
        logger.log(f"  Flipped vs Primary : {n_flipped_primary:,}/{len(r_idx):,} routed rows")
        if diff_vs_old is not None:
            logger.log(f"  Diff vs Ep2 Sub    : {diff_vs_old:,}/3,947 predictions updated ({100*diff_vs_old/3947:.2f}%)")
        logger.log(f"  Peak VRAM          : {peak_vram:.2f} / 8.00 GB | Total elapsed: {total_min:.1f} min")
        logger.log("=" * 84)

        logger.write_status({
            "stage": "finished",
            "submission_path": str(TOP_SUB_PATH),
            "val_ep3_evidence_tta": m_ev,
            "oof_balanced_global": m_bal_g,
            "oof_balanced_rag_aware": m_bal_r,
            "total_min": round(total_min, 2),
            "peak_vram_gb": round(peak_vram, 2),
        })
    except Exception as exc:
        logger.log(f"[FATAL ERROR] {type(exc).__name__}: {exc}")
        logger.write_status({"stage": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        logger.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
