"""
Step 4: Re-test ALREADY-TRAINED 100%-data Qwen3.5-9B Evidence Specialist
with our upgraded Phase-2 Multimodal/Surgical RAG v2 on n=596 Fold-0 Val (ZERO retraining!).

Only re-scores the 110 rows where RAG v2 changed vs RAG v1 (reuses val_z_evidence.npy on the
486 unchanged rows -> takes only ~3 minutes!), then runs exact 5-Fold OOF comparison vs
our 79.87% Balanced / 79.53% Full (NLL 0.5938) baseline!
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, r"d:\Ruet\local_lab")
from quick_bench import load_model
from eval_adaptive_fusion_val_9b import eval_oof_global_fusion, eval_oof_group_aware_fusion
from run_adaptive_multi_expert import (
    LAB_DIR,
    LETTERS,
    compute_router_signals,
    eval_metrics,
    fit_fusion_params,
    load_jsonl,
    score_rows_tta,
    swap_adapter_weights,
)

MODEL_9B_DIR = LAB_DIR / "models" / "Qwen3.5-9B"
EVIDENCE_ADAPTER = LAB_DIR / "runs" / "qwen9b_100pct_672px_ep2_paddleocr_surgicalrag" / "best_adapter"
VAL_100_PATH = LAB_DIR / "splits" / "split_100pct_val.jsonl"
OCR_100_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_100pct.json"
RAG_V1_PATH = LAB_DIR / "cache" / "rag_surgical_100pct.json"
RAG_V2_PATH = LAB_DIR / "rag_v2_eval_9b" / "rag_v2_val_596.json"
DIR_9B_100 = LAB_DIR / "adaptive_multi_expert_100pct_9b"
OUT_DIR = LAB_DIR / "rag_v2_eval_9b"


def main() -> None:
    t0 = time.monotonic()
    va_rows = load_jsonl(VAL_100_PATH)
    y = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    ocr_map = json.loads(OCR_100_PATH.read_text(encoding="utf-8"))
    rag_v1 = json.loads(RAG_V1_PATH.read_text(encoding="utf-8"))
    rag_v2 = json.loads(RAG_V2_PATH.read_text(encoding="utf-8"))

    z0 = np.load(DIR_9B_100 / "val_z0_primary.npy")
    zhr = np.load(DIR_9B_100 / "val_z_highres896.npy")
    zev_v1 = np.load(DIR_9B_100 / "val_z_evidence.npy")

    changed_idx = [i for i, r in enumerate(va_rows) if rag_v2.get(str(r["id"]), "") != rag_v1.get(str(r["id"]), "")]
    changed_rows = [va_rows[i] for i in changed_idx]
    print(f"Re-scoring {len(changed_rows)}/596 upgraded RAG v2 rows with saved 9B Evidence adapter (672px + TTA [0,2,4])...", flush=True)

    zev_v2_path = OUT_DIR / "val_z_evidence_ragv2.npy"
    if zev_v2_path.is_file():
        zev_v2 = np.load(zev_v2_path)
        print(f"Loaded cached {zev_v2_path}", flush=True)
    else:
        base, processor, option_ids, compute_dtype = load_model(
            MODEL_9B_DIR, for_training=False, lora_r=32, lora_alpha=64, lora_dropout=0.0, tune_merger=False, low_vram_mode="auto"
        )
        peft_cfg = PeftConfig.from_pretrained(str(EVIDENCE_ADAPTER))
        model = get_peft_model(base, peft_cfg)
        swap_adapter_weights(model, EVIDENCE_ADAPTER)
        model.eval()

        z_changed, _ = score_rows_tta(
            model, processor, changed_rows, option_ids, 672, compute_dtype,
            shifts=[0, 2, 4], ocr_map=ocr_map, rag_map=rag_v2, tag="9B Evidence RAG-v2",
        )
        zev_v2 = zev_v1.copy()
        for k, idx in enumerate(changed_idx):
            zev_v2[idx] = z_changed[k]
        np.save(zev_v2_path, zev_v2)

        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== DIRECT BEFORE-VS-AFTER ON THE 110 UPGRADED ROWS ===")
    acc_ch_v1 = (zev_v1[changed_idx].argmax(1) == y[changed_idx]).mean() * 100
    acc_ch_v2 = (zev_v2[changed_idx].argmax(1) == y[changed_idx]).mean() * 100
    wins = int(((zev_v2[changed_idx].argmax(1) == y[changed_idx]) & (zev_v1[changed_idx].argmax(1) != y[changed_idx])).sum())
    losses = int(((zev_v2[changed_idx].argmax(1) != y[changed_idx]) & (zev_v1[changed_idx].argmax(1) == y[changed_idx])).sum())
    print(f"  Changed 110 rows: RAG-v1={acc_ch_v1:.2f}% -> RAG-v2={acc_ch_v2:.2f}% (Net={wins-losses:+d} rows: +{wins} rescued, -{losses} regressed)")

    print("\n=== STANDALONE EVIDENCE SPECIALIST (ALL 596 FOLD-0 VAL) ===")
    eval_metrics(zev_v1, va_rows, "9B Evidence + RAG v1 (Baseline)")
    eval_metrics(zev_v2, va_rows, "9B Evidence + RAG v2 (Upgraded)")

    presets = [
        ("Conservative (~30% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~47% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, y))

    print("\n=== 5-FOLD OOF FULL MULTI-EXPERT COMPARISON (n=596 FOLD-0 VAL) ===")
    sig_v1 = compute_router_signals(z0, va_rows, rag_v1)
    sig_v2 = compute_router_signals(z0, va_rows, rag_v2)
    res_v1 = eval_oof_global_fusion(z0, [z0, zhr, zev_v1], va_rows, y, sig_v1, cv_splits, presets, "Baseline (RAG v1)")
    res_v2 = eval_oof_global_fusion(z0, [z0, zhr, zev_v2], va_rows, y, sig_v2, cv_splits, presets, "Upgraded (RAG v2)")
    res_both = eval_oof_global_fusion(z0, [z0, zhr, zev_v1, zev_v2], va_rows, y, sig_v2, cv_splits, presets, "Combined (v1+v2)")

    rag2_mask = np.array([bool(rag_v2.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    res_v2_rag = eval_oof_group_aware_fusion(z0, [z0, zhr, zev_v2], rag2_mask, va_rows, y, sig_v2, cv_splits, [presets[-1]], "RAG-v2 Aware Full")

    out = {
        "changed_rows": len(changed_idx),
        "changed_acc_v1": round(acc_ch_v1, 2),
        "changed_acc_v2": round(acc_ch_v2, 2),
        "rescued": wins,
        "regressed": losses,
        "oof_v1": res_v1,
        "oof_v2": res_v2,
        "oof_combined_v1_v2": res_both,
        "oof_v2_rag_aware": res_v2_rag,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }
    (OUT_DIR / "retest_9b_ragv2_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nFinished in {(time.monotonic()-t0)/60:.2f} min -> {OUT_DIR / 'retest_9b_ragv2_report.json'}", flush=True)


if __name__ == "__main__":
    main()
