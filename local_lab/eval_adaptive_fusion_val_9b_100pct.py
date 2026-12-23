"""
Evaluate Full 100%-Data Qwen3.5-9B Adaptive Multi-Expert Architecture (n=596 Fold-0 Val + exact n=298 subset comparison)
+ generate local_test_preview.csv (30 preview test rows scored via the Adaptive Uncertainty Router).

Architecture:
  Primary VQA Backbone (Qwen3.5-9B @ 672px)
    -> Adaptive Uncertainty Router (Confidence / Entropy / Margin / Expert Benefit)
      -> Direct Answer (~55-60% reliable)
      -> Expert Pathway (~40-45% uncertain):
          [1] Evidence-Trained Qwen3.5-9B Specialist
          [2] 2-Stage EasyOCR CRAFT -> PaddleOCR-VL-1.6-Bangla
          [3] High-Res 896px Vision + Adaptive Prob-Cyclic TTA [0, 2, 4]
          [4] Offline Bangla Wikipedia Surgical Cultural Visual-Attribute RAG
    -> Adaptive Evidence Fusion (Strict 5-Fold OOF Temperature + Simplex Weighting)
    -> Final Constrained Answer Selection (A-E) + local_test_preview.csv
"""

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from peft import PeftConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, r"d:\Ruet\local_lab")
from quick_bench import load_model
from eval_adaptive_fusion_val_9b import eval_oof_global_fusion, eval_oof_group_aware_fusion
from run_adaptive_multi_expert import (
    LETTERS,
    apply_fusion,
    compute_router_signals,
    eval_metrics,
    fit_fusion_params,
    fit_temp,
    load_jsonl,
    route_mask,
    score_rows_tta,
    softmax_np,
    swap_adapter_weights,
)

LAB_DIR = Path(r"d:\Ruet\local_lab")
MODEL_9B_DIR = LAB_DIR / "models" / "Qwen3.5-9B"
VAL_100_PATH = LAB_DIR / "splits" / "split_100pct_val.jsonl"
VAL_50_PATH = LAB_DIR / "splits" / "split_50pct_val.jsonl"
TEST_PREV_PATH = LAB_DIR / "splits" / "split_100pct_test_preview.jsonl"
OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_100pct.json"
RAG_PATH = LAB_DIR / "cache" / "rag_surgical_100pct.json"

DEFAULT_PRIMARY_9B = LAB_DIR / "runs" / "qwen9b_100pct_672px_ep2_vision" / "best_adapter"
DEFAULT_EVIDENCE_9B = LAB_DIR / "runs" / "qwen9b_100pct_672px_ep2_paddleocr_surgicalrag" / "best_adapter"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_100pct_9b"


def main() -> None:
    p = argparse.ArgumentParser(description="100%-Data Qwen3.5-9B Adaptive Multi-Expert Fusion Evaluation")
    p.add_argument("--model-dir", default=str(MODEL_9B_DIR))
    p.add_argument("--adapter-primary", default=str(DEFAULT_PRIMARY_9B))
    p.add_argument("--adapter-evidence", default=str(DEFAULT_EVIDENCE_9B))
    p.add_argument("--primary-side", type=int, default=672)
    p.add_argument("--highres-side", type=int, default=896)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--force-rescore", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    va_rows = load_jsonl(VAL_100_PATH)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    ocr_map = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    rag_map = json.loads(RAG_PATH.read_text(encoding="utf-8"))
    prev_rows = load_jsonl(TEST_PREV_PATH) if TEST_PREV_PATH.is_file() else []

    print("=" * 78)
    print(f"100%-DATA QWEN3.5-9B ADAPTIVE MULTI-EXPERT FUSION (n={len(va_rows)} FOLD-0 VAL)")
    print("=" * 78, flush=True)

    z0_p = out_dir / "val_z0_primary.npy"
    zhr_p = out_dir / "val_z_highres896.npy"
    zev_p = out_dir / "val_z_evidence.npy"
    tp0_p = out_dir / "preview_z0_primary.npy"
    tphr_p = out_dir / "preview_z_highres896.npy"
    tpev_p = out_dir / "preview_z_evidence.npy"

    need_val = args.force_rescore or not (z0_p.is_file() and zhr_p.is_file() and zev_p.is_file())
    need_prev = bool(prev_rows) and (args.force_rescore or not (tp0_p.is_file() and tphr_p.is_file() and tpev_p.is_file()))
    peak_vram = 0.0

    if need_val or need_prev:
        base, processor, option_ids, compute_dtype = load_model(
            Path(args.model_dir),
            for_training=False,
            lora_r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            tune_merger=False,
            low_vram_mode="auto",
        )
        peft_cfg = PeftConfig.from_pretrained(str(args.adapter_primary))
        model = get_peft_model(base, peft_cfg)
        swap_adapter_weights(model, Path(args.adapter_primary))
        torch.cuda.reset_peak_memory_stats()

        if args.force_rescore or not z0_p.is_file():
            z0, _ = score_rows_tta(
                model, processor, va_rows, option_ids, args.primary_side, compute_dtype,
                shifts=[0], tag=f"9B 100% Primary {args.primary_side}px",
            )
            np.save(z0_p, z0)
        else:
            z0 = np.load(z0_p)

        if args.force_rescore or not zhr_p.is_file():
            z_hr, _ = score_rows_tta(
                model, processor, va_rows, option_ids, args.highres_side, compute_dtype,
                shifts=[0, 2, 4], tag=f"9B 100% Expert-3 HighRes {args.highres_side}px",
            )
            np.save(zhr_p, z_hr)
        else:
            z_hr = np.load(zhr_p)

        if prev_rows and (args.force_rescore or not tp0_p.is_file()):
            tp0, _ = score_rows_tta(
                model, processor, prev_rows, option_ids, args.primary_side, compute_dtype,
                shifts=[0], tag="9B 100% Preview Primary 672px",
            )
            np.save(tp0_p, tp0)
        if prev_rows and (args.force_rescore or not tphr_p.is_file()):
            tphr, _ = score_rows_tta(
                model, processor, prev_rows, option_ids, args.highres_side, compute_dtype,
                shifts=[0, 2, 4], tag="9B 100% Preview HighRes 896px",
            )
            np.save(tphr_p, tphr)

        swap_adapter_weights(model, Path(args.adapter_evidence))
        if args.force_rescore or not zev_p.is_file():
            z_ev, _ = score_rows_tta(
                model, processor, va_rows, option_ids, args.primary_side, compute_dtype,
                shifts=[0, 2, 4], ocr_map=ocr_map, rag_map=rag_map, tag="9B 100% Expert-1+2+4 Evidence",
            )
            np.save(zev_p, z_ev)
        else:
            z_ev = np.load(zev_p)

        if prev_rows and (args.force_rescore or not tpev_p.is_file()):
            tpev, _ = score_rows_tta(
                model, processor, prev_rows, option_ids, args.primary_side, compute_dtype,
                shifts=[0, 2, 4], ocr_map=ocr_map, rag_map=rag_map, tag="9B 100% Preview Evidence",
            )
            np.save(tpev_p, tpev)

        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
    else:
        z0 = np.load(z0_p)
        z_hr = np.load(zhr_p)
        z_ev = np.load(zev_p)
        print("Loaded cached 100%-data 9B val logits from disk.", flush=True)

    print(f"\n=== 1. QWEN3.5-9B STANDALONE BRANCHES (100% DATA, n={len(va_rows)} FOLD-0 VAL) ===", flush=True)
    m_z0 = eval_metrics(z0, va_rows, f"9B 100% Primary ({args.primary_side}px, shift=0)")
    m_hr = eval_metrics(z_hr, va_rows, f"9B 100% Expert-3 High-Res ({args.highres_side}px+TTA)")
    m_ev = eval_metrics(z_ev, va_rows, "9B 100% Expert-1+2+4 Evidence (OCR+RAG+TTA)")

    val_sig = compute_router_signals(z0, va_rows, rag_map)
    presets = [
        ("Conservative (~35% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~45% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print(f"\n=== 2. QWEN3.5-9B 100% ADAPTIVE ROUTER & FUSION (5-FOLD OOF, n={len(va_rows)}) ===")
    res_global = eval_oof_global_fusion(
        z0, [z0, z_hr, z_ev], va_rows, val_labels, val_sig, cv_splits, presets, "9B-100% OOF Global"
    )

    rag_fired_mask = np.array([bool(rag_map.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    flora_geo_mask = np.array([r.get("category") in ("flora_fauna", "geo_culture") for r in va_rows], dtype=bool)

    print(f"\n=== 3. QWEN3.5-9B 100% RAG/CAT-AWARE 5-FOLD OOF FUSION (RAG={rag_fired_mask.sum()}, Flora+Geo={flora_geo_mask.sum()}) ===")
    res_rag_aware = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "9B-100% OOF RAG-Aware"
    )
    res_cat_aware = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], flora_geo_mask, va_rows, val_labels, val_sig, cv_splits, presets, "9B-100% OOF Cat-Aware"
    )

    # Apples-to-apples check on the exact 298 fixed val rows from 30% & 50% benchmarks
    subset_298_report = None
    if VAL_50_PATH.is_file():
        va50_ids = {str(r["id"]) for r in load_jsonl(VAL_50_PATH)}
        sub_idx = [i for i, r in enumerate(va_rows) if str(r["id"]) in va50_ids]
        if len(sub_idx) == 298:
            sub_rows = [va_rows[i] for i in sub_idx]
            sub_y = val_labels[sub_idx]
            sub_z0, sub_hr, sub_ev = z0[sub_idx], z_hr[sub_idx], z_ev[sub_idx]
            sub_sig = compute_router_signals(sub_z0, sub_rows, rag_map)
            sub_cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(sub_rows, sub_y))
            print("\n=== 4. APPLES-TO-APPLES ON IDENTICAL n=298 FIXED VAL SUBSET (vs 50%-9B 80.54%) ===")
            s_z0 = eval_metrics(sub_z0, sub_rows, "9B-100% [n=298] Primary 672px")
            s_hr = eval_metrics(sub_hr, sub_rows, "9B-100% [n=298] HighRes 896px+TTA")
            s_ev = eval_metrics(sub_ev, sub_rows, "9B-100% [n=298] Evidence+TTA")
            s_res = eval_oof_global_fusion(
                sub_z0, [sub_z0, sub_hr, sub_ev], sub_rows, sub_y, sub_sig, sub_cv, presets, "9B-100% [n=298]"
            )
            subset_298_report = {
                "primary_acc": round(s_z0[0] * 100, 2), "primary_nll": round(s_z0[1], 4),
                "highres_acc": round(s_hr[0] * 100, 2), "highres_nll": round(s_hr[1], 4),
                "evidence_acc": round(s_ev[0] * 100, 2), "evidence_nll": round(s_ev[1], 4),
                "oof_global": s_res,
            }

    # Fit final fusion parameters on all 596 Fold-0 Val rows & write local_test_preview.csv
    t0_all = fit_temp(z0, val_labels)
    temps_all, w_all = fit_fusion_params([z0, z_hr, z_ev], val_labels)
    temps_rag, w_rag = fit_fusion_params([z0[rag_fired_mask], z_hr[rag_fired_mask], z_ev[rag_fired_mask]], val_labels[rag_fired_mask])
    temps_norag, w_norag = fit_fusion_params([z0[~rag_fired_mask], z_hr[~rag_fired_mask], z_ev[~rag_fired_mask]], val_labels[~rag_fired_mask])

    preview_csv = out_dir / "local_test_preview.csv"
    if prev_rows and tp0_p.is_file() and tphr_p.is_file() and tpev_p.is_file():
        tp0, tphr, tpev = np.load(tp0_p), np.load(tphr_p), np.load(tpev_p)
        p_sig = compute_router_signals(tp0, prev_rows, rag_map)
        p_rmask = route_mask(p_sig, 0.86, 0.44, 0.60, 0.92)
        fused_prev = np.log(np.clip(softmax_np(tp0 / t0_all), 1e-7, 1.0)).astype(np.float32)
        r_idx = np.where(p_rmask)[0]
        if len(r_idx):
            fused_prev[r_idx] = apply_fusion([tp0[r_idx], tphr[r_idx], tpev[r_idx]], temps_all, w_all)
        preds = [LETTERS[int(p)] for p in fused_prev.argmax(axis=1)]
        with preview_csv.open("w", encoding="utf-8", newline="") as fout:
            w = csv.writer(fout)
            w.writerow(["id", "answer", "routed_to_experts", "primary_conf", "category"])
            for i, r in enumerate(prev_rows):
                w.writerow([r["id"], preds[i], bool(p_rmask[i]), round(float(p_sig["conf"][i]), 4), r.get("category", "")])
        print(f"\nSaved {len(prev_rows)}-row preview -> {preview_csv} (routed={int(p_rmask.sum())}/{len(prev_rows)}, dist={dict(sorted(Counter(preds).items()))})")

    report = {
        "model": Path(args.model_dir).name,
        "split": "100% Fold-0 (2,380 train / 596 val)",
        "standalone_9b_100pct": {
            "primary": {"acc": round(m_z0[0] * 100, 2), "nll": round(m_z0[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_z0[2].items()}},
            "highres_tta": {"acc": round(m_hr[0] * 100, 2), "nll": round(m_hr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_hr[2].items()}},
            "evidence_tta": {"acc": round(m_ev[0] * 100, 2), "nll": round(m_ev[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_ev[2].items()}},
        },
        "results_9b_100pct_global": res_global,
        "results_9b_100pct_rag_aware": res_rag_aware,
        "results_9b_100pct_cat_aware": res_cat_aware,
        "subset_298_apples_to_apples": subset_298_report,
        "full_fusion_weights_9b": {"primary": round(w_all[0], 4), "highres_tta": round(w_all[1], 4), "evidence_tta": round(w_all[2], 4)},
        "rag_aware_weights_9b": {
            "rag_fired": {"primary": round(w_rag[0], 4), "highres_tta": round(w_rag[1], 4), "evidence_tta": round(w_rag[2], 4)},
            "no_rag": {"primary": round(w_norag[0], 4), "highres_tta": round(w_norag[1], 4), "evidence_tta": round(w_norag[2], 4)},
        },
        "full_fusion_temps_9b": [round(x, 4) for x in temps_all],
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }

    out_json = out_dir / "report_100pct_9b.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n100%-Data 9B Fusion Weights: {report['full_fusion_weights_9b']} | Peak VRAM={peak_vram:.2f} GB | Elapsed={report['elapsed_min']:.2f} min")
    print(f"Saved report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
