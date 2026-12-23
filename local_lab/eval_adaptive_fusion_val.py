"""
Evaluate Full Multi-Expert Fusion + Adaptive Uncertainty Router on the exact same 298 fixed Val rows
for the 50%-data trained Qwen3.5-4B experts, and compare directly vs our 30%-data baseline (72.15% / 72.48%).
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, r"d:\Ruet\local_lab")
from run_adaptive_multi_expert import (
    LETTERS, apply_fusion, compute_router_signals, eval_metrics, fit_fusion_params,
    fit_temp, load_jsonl, load_qwen_with_adapter, route_mask, score_rows_tta, softmax_np, swap_adapter_weights,
)

LAB_DIR = Path(r"d:\Ruet\local_lab")
VAL_PATH = LAB_DIR / "splits" / "split_50pct_val.jsonl"
OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_50pct.json"
RAG_PATH = LAB_DIR / "cache" / "rag_surgical_50pct.json"

ADAPTER_PRIMARY_50 = LAB_DIR / "runs" / "qwen4b_50pct_672px_ep2_r32_vision" / "best_adapter"
ADAPTER_EVIDENCE_50 = LAB_DIR / "runs" / "qwen4b_50pct_672px_ep2_r32_paddleocr_surgicalrag" / "best_adapter"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_50pct"


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    va_rows = load_jsonl(VAL_PATH)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_ocr = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    val_rag = json.loads(RAG_PATH.read_text(encoding="utf-8"))

    print("=" * 74)
    print("50%-DATA FULL MULTI-EXPERT FUSION EVALUATION (EXACT SAME n=298 VAL ROWS)")
    print("=" * 74, flush=True)

    model, processor, option_ids, compute_dtype = load_qwen_with_adapter(ADAPTER_PRIMARY_50)
    z0, _ = score_rows_tta(model, processor, va_rows, option_ids, 672, compute_dtype, shifts=[0], tag="50% Primary 672px")
    z_hr, _ = score_rows_tta(model, processor, va_rows, option_ids, 896, compute_dtype, shifts=[0, 2, 4], tag="50% Expert-3 HighRes 896px")
    swap_adapter_weights(model, ADAPTER_EVIDENCE_50)
    z_ev, _ = score_rows_tta(
        model, processor, va_rows, option_ids, 672, compute_dtype, shifts=[0, 2, 4],
        ocr_map=val_ocr, rag_map=val_rag, tag="50% Expert-1+2+4 Evidence",
    )
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    np.save(OUT_DIR / "val_z0_primary.npy", z0)
    np.save(OUT_DIR / "val_z_highres896.npy", z_hr)
    np.save(OUT_DIR / "val_z_evidence.npy", z_ev)

    print("\n=== 50%-DATA STANDALONE BRANCHES (n=298) ===", flush=True)
    eval_metrics(z0, va_rows, "1. Primary Backbone Only (672px, shift=0)")
    eval_metrics(z_hr, va_rows, "2. Expert-3 Alone (High-Res 896px + TTA)")
    eval_metrics(z_ev, va_rows, "3. Expert-1+2+4 Alone (PaddleOCR+RAG+TTA)")

    val_sig = compute_router_signals(z0, va_rows, val_rag)
    presets = [
        ("Conservative (~35% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~50% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print("\n=== 50%-DATA 5-FOLD OOF ADAPTIVE ROUTER & FULL MULTI-EXPERT FUSION ===")
    results = []
    for pname, tc, th, tm, bcap in presets:
        rmask = route_mask(val_sig, tc, th, tm, bcap)
        oof_logits = np.zeros_like(z0)
        for tr_i, va_i in cv_splits:
            t0_f = fit_temp(z0[tr_i], val_labels[tr_i])
            tr_r = tr_i[rmask[tr_i]]
            if len(tr_r) < 15:
                tr_r = tr_i
            temps_f, w_f = fit_fusion_params([z0[tr_r], z_hr[tr_r], z_ev[tr_r]], val_labels[tr_r])
            va_d = va_i[~rmask[va_i]]
            va_r = va_i[rmask[va_i]]
            if len(va_d):
                oof_logits[va_d] = np.log(np.clip(softmax_np(z0[va_d] / t0_f), 1e-7, 1.0))
            if len(va_r):
                oof_logits[va_r] = apply_fusion([z0[va_r], z_hr[va_r], z_ev[va_r]], temps_f, w_f)
        acc, nll, cats = eval_metrics(oof_logits, va_rows, f"50% OOF: {pname} ({100*rmask.mean():.1f}%)")
        dir_acc = float((oof_logits[~rmask].argmax(1) == val_labels[~rmask]).mean()) if (~rmask).any() else 0.0
        eb = float((z0[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        ea = float((oof_logits[rmask].argmax(1) == val_labels[rmask]).mean()) if rmask.any() else 0.0
        print(f"       -> Direct ({(~rmask).sum():3d}): {dir_acc*100:.2f}% | Routed ({rmask.sum():3d}): {eb*100:.2f}% -> {ea*100:.2f}% (+{(ea-eb)*100:.2f}%)", flush=True)
        results.append({
            "name": pname, "routed_pct": round(100.0 * float(rmask.mean()), 2),
            "oof_acc": round(acc * 100.0, 2), "oof_nll": round(nll, 4),
            "direct_acc": round(dir_acc * 100.0, 2), "routed_before_acc": round(eb * 100.0, 2),
            "routed_after_acc": round(ea * 100.0, 2), "cats": {k: round(v * 100.0, 2) for k, v in cats.items()},
        })

    temps_all, w_all = fit_fusion_params([z0, z_hr, z_ev], val_labels)
    report = {
        "split": "50% (1,190 train / 298 val)",
        "baseline_30pct": {"balanced_oof_acc": 72.15, "balanced_oof_nll": 0.8260, "full_fusion_oof_acc": 72.48, "full_fusion_oof_nll": 0.7865},
        "results_50pct": results,
        "full_fusion_weights": {"primary_672": round(w_all[0], 4), "highres_896_tta": round(w_all[1], 4), "evidence_paddleocr_rag_tta": round(w_all[2], 4)},
        "full_fusion_temps": [round(x, 4) for x in temps_all],
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }
    (OUT_DIR / "report_50pct.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull Fusion Weights (50%): {report['full_fusion_weights']} | Peak VRAM={peak_vram:.2f} GB | Eval={report['elapsed_min']:.2f} min")
    print(f"Saved report -> {OUT_DIR / 'report_50pct.json'}")


if __name__ == "__main__":
    main()
