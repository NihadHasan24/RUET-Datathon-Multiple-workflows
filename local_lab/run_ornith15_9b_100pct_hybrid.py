"""
100% Fold-0 (2,380 train / 596 val) — 3-Epoch Hybrid Best-of-Both Architecture Runner
=====================================================================================
Exact 2-Branch Multi-Expert + RAG-Aware 5-Fold OOF Fusion on RTX 5060 Ti (8 GB):
  - Branch A (Vision Expert)  : Ornith-1.5-9B trained on 100% Fold-0 (2,380 train, 3 epochs, 672px,
                                auto-saves best epoch by Val Acc / -NLL) -> scored at 896px + TTA [0, 2, 4]
  - Branch B (Evidence Expert): Reuses ALREADY-SCORED 100% Fold-0 Qwen3.5-9B Evidence + Surgical RAG v2
                                (`rag_v2_eval_9b/val_z_evidence_ragv2.npy`, 0 min GPU time!)
  - Fusion (Strict 5-Fold OOF): Global + RAG-Aware (`rag_v2_fired`, 115/596 = 19.3%) + Bonus 3-Expert
                                (adding saved 100% Qwen3.5-9B High-Res) compared directly vs 80.03% / 0.5897 NLL!

No test-set prediction in this script (Val OOF + calibration only).
Expected Wall-Clock (RTX 5060 Ti 8 GB):
  - Stage 1 (Branch A 3 epochs + 3x Val): ~3h 30m (~210 min)
  - Stage 2 (596 Val z0 + 896px TTA + OOF Fusion): ~26 min
  - Total: ~3h 56m (~236 min)

Fully resumable via TRAIN_COMPLETE.json sentinel and cached .npy logits.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from peft import PeftConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold

LAB_DIR = Path(r"d:\Ruet\local_lab")
sys.path.insert(0, str(LAB_DIR))

MODEL_DIR = LAB_DIR / "models" / "Ornith-1.5-9B"
SPLITS_DIR = LAB_DIR / "splits"
RUNS_DIR = LAB_DIR / "runs"

TRAIN_100_PATH = SPLITS_DIR / "split_100pct_train.jsonl"
VAL_100_PATH = SPLITS_DIR / "split_100pct_val.jsonl"
VAL_50_PATH = SPLITS_DIR / "split_50pct_val.jsonl"

DIR_QWEN9B_100 = LAB_DIR / "adaptive_multi_expert_100pct_9b"
DIR_RAGV2_9B = LAB_DIR / "rag_v2_eval_9b"
QWEN_EV_RAGV2_NPY = DIR_RAGV2_9B / "val_z_evidence_ragv2.npy"
QWEN_HR_100_NPY = DIR_QWEN9B_100 / "val_z_highres896.npy"
QWEN_Z0_100_NPY = DIR_QWEN9B_100 / "val_z0_primary.npy"
RAG_V2_VAL_596_JSON = DIR_RAGV2_9B / "rag_v2_val_596.json"

RUN_VISION_NAME = "ornith15_9b_100pct_672px_ep3_vision"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_100pct_ornith15_hybrid"
LETTERS = "ABCDE"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_prerequisites() -> None:
    required = [
        MODEL_DIR / "config.json",
        TRAIN_100_PATH,
        VAL_100_PATH,
        QWEN_EV_RAGV2_NPY,
        QWEN_HR_100_NPY,
        RAG_V2_VAL_596_JSON,
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files:\n  " + "\n  ".join(missing))


def stage1_train_branch_a(epochs: int = 3, force_retrain: bool = False) -> Path:
    run_dir = RUNS_DIR / RUN_VISION_NAME
    best_adapter = run_dir / "best_adapter"
    sentinel = run_dir / "TRAIN_COMPLETE.json"

    if sentinel.is_file() and (best_adapter / "adapter_model.safetensors").is_file() and not force_retrain:
        print(f"\n[STAGE 1] Reusing completed 100% Fold-0 Branch A adapter -> {best_adapter}", flush=True)
        return best_adapter

    print("\n" + "=" * 80)
    print(f"[STAGE 1] TRAINING BRANCH A (ORNITH-1.5-9B VISION) — 100% FOLD-0 (2,380/596, {epochs} EP)")
    print("=" * 80, flush=True)

    cmd = [
        sys.executable,
        str(LAB_DIR / "quick_bench.py"),
        "--model-dir", str(MODEL_DIR),
        "--split", "100",
        "--run-name", RUN_VISION_NAME,
        "--epochs", str(epochs),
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

    t0 = time.monotonic()
    subprocess.check_call(cmd, cwd=str(LAB_DIR))
    el_min = (time.monotonic() - t0) / 60.0

    if not (best_adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Training finished but adapter missing at {best_adapter}")

    sentinel.write_text(
        json.dumps({"run_name": RUN_VISION_NAME, "epochs": epochs, "elapsed_min": round(el_min, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"[STAGE 1] Completed in {el_min:.2f} min ({el_min/60:.2f} hrs) -> {best_adapter}", flush=True)
    return best_adapter


def stage2_score_and_fuse(adapter_vision: Path, force_rescore: bool = False) -> dict:
    print("\n" + "=" * 80)
    print("[STAGE 2] 596-VAL HIGH-RES TTA [0,2,4] & RAG-AWARE 5-FOLD OOF HYBRID FUSION")
    print("=" * 80, flush=True)

    from eval_adaptive_fusion_val_9b import eval_oof_global_fusion, eval_oof_group_aware_fusion
    from quick_bench import load_model
    from run_adaptive_multi_expert import (
        compute_router_signals,
        eval_metrics,
        fit_fusion_params,
        score_rows_tta,
        swap_adapter_weights,
    )
    from run_ornith15_9b_40pct import tag_category_v2

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    va_rows = load_jsonl(VAL_100_PATH)
    for r in va_rows:
        r["category"] = tag_category_v2(r)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_rag_v2 = json.loads(RAG_V2_VAL_596_JSON.read_text(encoding="utf-8"))

    z0_p = OUT_DIR / "val_z0_ornith_primary672.npy"
    zhr_p = OUT_DIR / "val_z_ornith_highres896.npy"

    peak_vram = 0.0
    if force_rescore or not (z0_p.is_file() and zhr_p.is_file()):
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
            z0_orn, _ = score_rows_tta(
                model, processor, va_rows, option_ids, 672, compute_dtype,
                shifts=[0], tag="Ornith-1.5-9B 100% Primary 672px",
            )
            np.save(z0_p, z0_orn)
        else:
            z0_orn = np.load(z0_p)

        if force_rescore or not zhr_p.is_file():
            zhr_orn, _ = score_rows_tta(
                model, processor, va_rows, option_ids, 896, compute_dtype,
                shifts=[0, 2, 4], tag="Ornith-1.5-9B 100% HighRes 896px TTA",
            )
            np.save(zhr_p, zhr_orn)
        else:
            zhr_orn = np.load(zhr_p)

        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
    else:
        z0_orn = np.load(z0_p)
        zhr_orn = np.load(zhr_p)
        print("[Stage 2] Loaded cached Ornith-1.5-9B 596-val logits from disk.", flush=True)

    # Load existing 100% Fold-0 Qwen3.5-9B logits (same exact 596 val rows!)
    zev_q9_ragv2 = np.load(QWEN_EV_RAGV2_NPY)
    zhr_q9 = np.load(QWEN_HR_100_NPY)
    assert z0_orn.shape == zhr_orn.shape == zev_q9_ragv2.shape == zhr_q9.shape == (len(va_rows), 5)

    print("\n=== 1. STANDALONE BRANCHES (100% FOLD-0 VAL, n=596) ===", flush=True)
    m_o0 = eval_metrics(z0_orn, va_rows, "Branch A: Ornith-1.5-9B Primary (672px, shift=0)")
    m_ohr = eval_metrics(zhr_orn, va_rows, "Branch A: Ornith-1.5-9B High-Res (896px + TTA [0,2,4])")
    m_qev = eval_metrics(zev_q9_ragv2, va_rows, "Branch B: Qwen3.5-9B Evidence + RAG v2 (672px + TTA)")
    m_qhr = eval_metrics(zhr_q9, va_rows, "Ref     : Qwen3.5-9B High-Res (896px + TTA [0,2,4])")

    val_sig = compute_router_signals(z0_orn, va_rows, val_rag_v2)
    rag_fired_mask = np.array([bool(val_rag_v2.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    presets = [
        ("Conservative (~30% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~47% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print(f"\n=== 2. EXACT 2-BRANCH HYBRID (ORNITH-1.5-9B VISION + QWEN3.5-9B EVIDENCE RAG-v2 | RAG={rag_fired_mask.sum()}/{len(va_rows)}) ===", flush=True)
    hyb2_experts = [zhr_orn, zev_q9_ragv2]
    res_hyb2_global = eval_oof_global_fusion(
        z0_orn, hyb2_experts, va_rows, val_labels, val_sig, cv_splits, presets, "2-Branch Hybrid Global"
    )
    res_hyb2_rag = eval_oof_group_aware_fusion(
        z0_orn, hyb2_experts, rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "2-Branch Hybrid RAG-Aware"
    )

    t2_all, w2_all = fit_fusion_params(hyb2_experts, val_labels)
    t2_rag, w2_rag = fit_fusion_params([z[rag_fired_mask] for z in hyb2_experts], val_labels[rag_fired_mask])
    t2_norag, w2_norag = fit_fusion_params([z[~rag_fired_mask] for z in hyb2_experts], val_labels[~rag_fired_mask])

    print("\n=== 3. BONUS 3-EXPERT HYBRID (+ SAVED 100% QWEN3.5-9B HIGH-RES) ===", flush=True)
    hyb3_experts = [zhr_orn, zev_q9_ragv2, zhr_q9]
    res_hyb3_global = eval_oof_global_fusion(
        z0_orn, hyb3_experts, va_rows, val_labels, val_sig, cv_splits, presets, "3-Expert Hybrid Global"
    )
    res_hyb3_rag = eval_oof_group_aware_fusion(
        z0_orn, hyb3_experts, rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "3-Expert Hybrid RAG-Aware"
    )
    t3_all, w3_all = fit_fusion_params(hyb3_experts, val_labels)
    t3_rag, w3_rag = fit_fusion_params([z[rag_fired_mask] for z in hyb3_experts], val_labels[rag_fired_mask])
    t3_norag, w3_norag = fit_fusion_params([z[~rag_fired_mask] for z in hyb3_experts], val_labels[~rag_fired_mask])

    # Section 4: Apples-to-apples 298-val subset check vs our 40%-train 82.55% / 0.5875 NLL result!
    subset_298_report = None
    if VAL_50_PATH.is_file():
        ids_298 = {str(r["id"]) for r in load_jsonl(VAL_50_PATH)}
        sub_idx = np.array([i for i, r in enumerate(va_rows) if str(r["id"]) in ids_298], dtype=np.int64)
        if len(sub_idx) == 298:
            print("\n=== 4. APPLES-TO-APPLES 298-VAL SUBSET CHECK (VS 40%-TRAIN 82.55% / 0.5875 NLL) ===", flush=True)
            sub_rows = [va_rows[int(i)] for i in sub_idx]
            sub_y = val_labels[sub_idx]
            sub_sig = compute_router_signals(z0_orn[sub_idx], sub_rows, val_rag_v2)
            sub_rag = rag_fired_mask[sub_idx]
            sub_cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(sub_rows, sub_y))
            sub_g2 = eval_oof_global_fusion(
                z0_orn[sub_idx], [zhr_orn[sub_idx], zev_q9_ragv2[sub_idx]], sub_rows, sub_y, sub_sig, sub_cv,
                [presets[-1]], "298-Sub 2-Branch Global",
            )
            sub_r2 = eval_oof_group_aware_fusion(
                z0_orn[sub_idx], [zhr_orn[sub_idx], zev_q9_ragv2[sub_idx]], sub_rag, sub_rows, sub_y, sub_sig, sub_cv,
                [presets[-1]], "298-Sub 2-Branch RAG-Aware",
            )
            sub_g3 = eval_oof_global_fusion(
                z0_orn[sub_idx], [zhr_orn[sub_idx], zev_q9_ragv2[sub_idx], zhr_q9[sub_idx]], sub_rows, sub_y, sub_sig, sub_cv,
                [presets[-1]], "298-Sub 3-Expert Global",
            )
            subset_298_report = {"hyb2_global": sub_g2, "hyb2_rag_aware": sub_r2, "hyb3_global": sub_g3}

    report = {
        "architecture": "Hybrid 2-Branch: Branch A = Ornith-1.5-9B (100% Fold-0, 3 ep) + Branch B = Qwen3.5-9B Evidence + Surgical RAG v2",
        "split": "100% Fold-0 (2,380 train / 596 val)",
        "baseline_qwen9b_100pct_ragv2": {
            "highres_acc": 78.52, "highres_nll": 0.6716,
            "evidence_ragv2_acc": round(m_qev[0] * 100, 2), "evidence_ragv2_nll": round(m_qev[1], 4),
            "rag_aware_full_oof_acc": 80.03, "rag_aware_full_oof_nll": 0.5897,
        },
        "standalone_596": {
            "ornith_primary_672": {"acc": round(m_o0[0] * 100, 2), "nll": round(m_o0[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_o0[2].items()}},
            "ornith_highres_896_tta": {"acc": round(m_ohr[0] * 100, 2), "nll": round(m_ohr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_ohr[2].items()}},
            "qwen_evidence_ragv2_tta": {"acc": round(m_qev[0] * 100, 2), "nll": round(m_qev[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_qev[2].items()}},
            "qwen_highres_896_tta": {"acc": round(m_qhr[0] * 100, 2), "nll": round(m_qhr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_qhr[2].items()}},
        },
        "hybrid_2branch_global": res_hyb2_global,
        "hybrid_2branch_rag_aware": res_hyb2_rag,
        "hybrid_2branch_params": {
            "global": {"weights": {"ornith_highres_tta": round(w2_all[0], 4), "qwen_evidence_ragv2": round(w2_all[1], 4)}, "temps": [round(x, 4) for x in t2_all]},
            "rag_fired": {"weights": {"ornith_highres_tta": round(w2_rag[0], 4), "qwen_evidence_ragv2": round(w2_rag[1], 4)}, "temps": [round(x, 4) for x in t2_rag]},
            "no_rag": {"weights": {"ornith_highres_tta": round(w2_norag[0], 4), "qwen_evidence_ragv2": round(w2_norag[1], 4)}, "temps": [round(x, 4) for x in t2_norag]},
        },
        "hybrid_3expert_global": res_hyb3_global,
        "hybrid_3expert_rag_aware": res_hyb3_rag,
        "hybrid_3expert_params": {
            "global": {"weights": {"ornith_highres_tta": round(w3_all[0], 4), "qwen_evidence_ragv2": round(w3_all[1], 4), "qwen_highres_tta": round(w3_all[2], 4)}, "temps": [round(x, 4) for x in t3_all]},
            "rag_fired": {"weights": {"ornith_highres_tta": round(w3_rag[0], 4), "qwen_evidence_ragv2": round(w3_rag[1], 4), "qwen_highres_tta": round(w3_rag[2], 4)}, "temps": [round(x, 4) for x in t3_rag]},
            "no_rag": {"weights": {"ornith_highres_tta": round(w3_norag[0], 4), "qwen_evidence_ragv2": round(w3_norag[1], 4), "qwen_highres_tta": round(w3_norag[2], 4)}, "temps": [round(x, 4) for x in t3_norag]},
        },
        "subset_298_comparison": subset_298_report,
        "peak_vram_gb": round(peak_vram, 2),
        "stage2_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }

    out_json = OUT_DIR / "report_100pct_ornith15_hybrid.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== LEARNED 2-BRANCH RAG-AWARE FUSION PARAMS (n=596) ===")
    print(json.dumps(report["hybrid_2branch_params"], indent=2))
    print(f"\n[STAGE 2] Done in {report['stage2_elapsed_min']:.2f} min | Peak VRAM={peak_vram:.2f} GB -> {out_json}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="100% Fold-0 (2,380/596) 3-Epoch Ornith-1.5-9B + Qwen3.5-9B RAG-v2 Hybrid Runner")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--force-rescore", action="store_true")
    args = p.parse_args()

    t_all = time.monotonic()
    verify_prerequisites()
    adapter_vision = stage1_train_branch_a(epochs=args.epochs, force_retrain=args.force_retrain)
    stage2_score_and_fuse(adapter_vision, force_rescore=args.force_rescore)

    total_min = (time.monotonic() - t_all) / 60.0
    print("\n" + "=" * 80)
    print(f"100% FOLD-0 HYBRID PIPELINE COMPLETE IN {total_min:.2f} MIN ({total_min/60:.2f} HRS)")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
