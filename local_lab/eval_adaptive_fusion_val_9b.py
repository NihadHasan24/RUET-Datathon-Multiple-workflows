"""
Evaluate Full Multi-Expert Fusion + Adaptive Uncertainty Router + Category-Aware Fusion
+ Cross-Scale 4B+9B Ensemble on the exact same 298 fixed Val rows for Qwen3.5-9B (50% split).

Compares strictly apples-to-apples vs Qwen3.5-4B 50% (75.17% Balanced / 75.50% Full Fusion).
"""

import argparse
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
VAL_PATH = LAB_DIR / "splits" / "split_50pct_val.jsonl"
OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_50pct.json"
RAG_PATH = LAB_DIR / "cache" / "rag_surgical_50pct.json"

DEFAULT_PRIMARY_9B = LAB_DIR / "runs" / "qwen9b_50pct_672px_ep2_vision" / "best_adapter"
DEFAULT_EVIDENCE_9B = LAB_DIR / "runs" / "qwen9b_50pct_672px_ep2_paddleocr_surgicalrag" / "best_adapter"
DIR_4B_50 = LAB_DIR / "adaptive_multi_expert_50pct"
OUT_DIR = LAB_DIR / "adaptive_multi_expert_50pct_9b"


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
    """Fit 2 separate calibrated simplex weights (group=True vs group=False) strictly inside each OOF fold."""
    results = []
    for pname, tc, th, tm, bcap in presets:
        rmask = route_mask(val_sig, tc, th, tm, bcap)
        oof_logits = np.zeros_like(z_primary)
        for tr_i, va_i in cv_splits:
            t0_f = fit_temp(z_primary[tr_i], val_labels[tr_i])
            tr_r = tr_i[rmask[tr_i]]
            if len(tr_r) < 15:
                tr_r = tr_i

            # Shared calibrated temperatures per branch across fold train, separate simplex weights per group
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


def main() -> None:
    p = argparse.ArgumentParser(description="50%-Data Qwen3.5-9B Multi-Expert & 4B+9B Fusion Benchmark")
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

    va_rows = load_jsonl(VAL_PATH)
    val_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    val_ocr = json.loads(OCR_PATH.read_text(encoding="utf-8"))
    val_rag = json.loads(RAG_PATH.read_text(encoding="utf-8"))

    print("=" * 78)
    print("50%-DATA QWEN3.5-9B MULTI-EXPERT + CATEGORY-AWARE + 4B+9B FUSION (n=298 VAL)")
    print("=" * 78, flush=True)

    z0_p = out_dir / "val_z0_primary.npy"
    zhr_p = out_dir / "val_z_highres896.npy"
    zev_p = out_dir / "val_z_evidence.npy"

    need_score = args.force_rescore or not (z0_p.is_file() and zhr_p.is_file() and zev_p.is_file())
    peak_vram = 0.0
    if need_score:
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
                shifts=[0], tag=f"9B 50% Primary {args.primary_side}px",
            )
            np.save(z0_p, z0)
        else:
            z0 = np.load(z0_p)

        if args.force_rescore or not zhr_p.is_file():
            z_hr, _ = score_rows_tta(
                model, processor, va_rows, option_ids, args.highres_side, compute_dtype,
                shifts=[0, 2, 4], tag=f"9B 50% Expert-3 HighRes {args.highres_side}px",
            )
            np.save(zhr_p, z_hr)
        else:
            z_hr = np.load(zhr_p)

        if args.force_rescore or not zev_p.is_file():
            swap_adapter_weights(model, Path(args.adapter_evidence))
            z_ev, _ = score_rows_tta(
                model, processor, va_rows, option_ids, args.primary_side, compute_dtype,
                shifts=[0, 2, 4], ocr_map=val_ocr, rag_map=val_rag, tag="9B 50% Expert-1+2+4 Evidence",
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
        print("Loaded cached 9B val logits from disk.", flush=True)

    print("\n=== 1. QWEN3.5-9B STANDALONE BRANCHES (50% DATA, n=298) ===", flush=True)
    m_z0 = eval_metrics(z0, va_rows, f"9B Primary Backbone ({args.primary_side}px, shift=0)")
    m_hr = eval_metrics(z_hr, va_rows, f"9B Expert-3 High-Res ({args.highres_side}px + TTA)")
    m_ev = eval_metrics(z_ev, va_rows, "9B Expert-1+2+4 Evidence (OCR+RAG+TTA)")

    val_sig = compute_router_signals(z0, va_rows, val_rag)
    presets = [
        ("Conservative (~35% routed)", 0.76, 0.56, 0.45, 0.84),
        ("Balanced (~50% routed)",     0.86, 0.44, 0.60, 0.92),
        ("Full Multi-Expert Fusion",   1.01, -1.0, 1.01, 1.01),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_splits = list(skf.split(va_rows, val_labels))

    print("\n=== 2. QWEN3.5-9B STANDARD 5-FOLD OOF ADAPTIVE ROUTER & FUSION ===")
    res_9b_global = eval_oof_global_fusion(
        z0, [z0, z_hr, z_ev], va_rows, val_labels, val_sig, cv_splits, presets, "9B OOF Global"
    )

    # Category / RAG-Aware 5-Fold OOF Fusion
    rag_fired_mask = np.array([bool(val_rag.get(str(r["id"]), "")) for r in va_rows], dtype=bool)
    flora_geo_mask = np.array([r.get("category") in ("flora_fauna", "geo_culture") for r in va_rows], dtype=bool)

    print(f"\n=== 3. QWEN3.5-9B CATEGORY/RAG-AWARE 5-FOLD OOF FUSION (RAG={rag_fired_mask.sum()}, Flora+Geo={flora_geo_mask.sum()}) ===")
    res_9b_rag_aware = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "9B OOF RAG-Aware"
    )
    res_9b_cat_aware = eval_oof_group_aware_fusion(
        z0, [z0, z_hr, z_ev], flora_geo_mask, va_rows, val_labels, val_sig, cv_splits, presets, "9B OOF Cat-Aware"
    )

    temps_9b, w_9b = fit_fusion_params([z0, z_hr, z_ev], val_labels)
    temps_9b_rag, w_9b_rag = fit_fusion_params([z0[rag_fired_mask], z_hr[rag_fired_mask], z_ev[rag_fired_mask]], val_labels[rag_fired_mask])
    temps_9b_norag, w_9b_norag = fit_fusion_params([z0[~rag_fired_mask], z_hr[~rag_fired_mask], z_ev[~rag_fired_mask]], val_labels[~rag_fired_mask])

    report = {
        "model": Path(args.model_dir).name,
        "split": "50% (1,190 train / 298 val)",
        "baseline_4b_50pct": {
            "primary_acc": 70.81, "primary_nll": 0.8704,
            "highres_acc": 73.83, "highres_nll": 0.7639,
            "evidence_acc": 71.81, "evidence_nll": 0.7757,
            "balanced_oof_acc": 75.17, "balanced_oof_nll": 0.7053,
            "full_fusion_oof_acc": 75.50, "full_fusion_oof_nll": 0.6754,
        },
        "standalone_9b": {
            "primary": {"acc": round(m_z0[0] * 100, 2), "nll": round(m_z0[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_z0[2].items()}},
            "highres_tta": {"acc": round(m_hr[0] * 100, 2), "nll": round(m_hr[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_hr[2].items()}},
            "evidence_tta": {"acc": round(m_ev[0] * 100, 2), "nll": round(m_ev[1], 4), "cats": {k: round(v * 100, 2) for k, v in m_ev[2].items()}},
        },
        "results_9b_global": res_9b_global,
        "results_9b_rag_aware": res_9b_rag_aware,
        "results_9b_cat_aware": res_9b_cat_aware,
        "full_fusion_weights_9b": {"primary": round(w_9b[0], 4), "highres_tta": round(w_9b[1], 4), "evidence_tta": round(w_9b[2], 4)},
        "rag_aware_weights_9b": {
            "rag_fired": {"primary": round(w_9b_rag[0], 4), "highres_tta": round(w_9b_rag[1], 4), "evidence_tta": round(w_9b_rag[2], 4)},
            "no_rag": {"primary": round(w_9b_norag[0], 4), "highres_tta": round(w_9b_norag[1], 4), "evidence_tta": round(w_9b_norag[2], 4)},
        },
        "full_fusion_temps_9b": [round(x, 4) for x in temps_9b],
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }

    # Section 4: Cross-Scale 4B + 9B Multi-Expert Ensemble (strict 5-fold OOF!)
    p4_z0 = DIR_4B_50 / "val_z0_primary.npy"
    p4_hr = DIR_4B_50 / "val_z_highres896.npy"
    p4_ev = DIR_4B_50 / "val_z_evidence.npy"
    if p4_z0.is_file() and p4_hr.is_file() and p4_ev.is_file():
        z4_0 = np.load(p4_z0)
        z4_hr = np.load(p4_hr)
        z4_ev = np.load(p4_ev)
        print("\n=== 4. CROSS-SCALE 4B + 9B MULTI-EXPERT ENSEMBLE (5-FOLD OOF, n=298) ===", flush=True)
        # First check 4B Category/RAG-Aware alone for clean comparison
        res_4b_rag = eval_oof_group_aware_fusion(
            z4_0, [z4_0, z4_hr, z4_ev], rag_fired_mask, va_rows, val_labels,
            compute_router_signals(z4_0, va_rows, val_rag), cv_splits,
            [presets[-1]], "4B OOF RAG-Aware",
        )
        # 4B + 9B Global Fusion (4 strong experts: 9B HR, 9B EV, 4B HR, 4B EV)
        ens_list = [z_hr, z_ev, z4_hr, z4_ev]
        res_ens_global = eval_oof_global_fusion(
            z0, ens_list, va_rows, val_labels, val_sig, cv_splits, presets, "4B+9B Global"
        )
        res_ens_rag = eval_oof_group_aware_fusion(
            z0, ens_list, rag_fired_mask, va_rows, val_labels, val_sig, cv_splits, presets, "4B+9B RAG-Aware"
        )
        res_ens_cat = eval_oof_group_aware_fusion(
            z0, ens_list, flora_geo_mask, va_rows, val_labels, val_sig, cv_splits, presets, "4B+9B Cat-Aware"
        )
        temps_ens, w_ens = fit_fusion_params(ens_list, val_labels)
        report["cross_scale_4b_9b"] = {
            "4b_rag_aware_full": res_4b_rag,
            "4b_9b_global": res_ens_global,
            "4b_9b_rag_aware": res_ens_rag,
            "4b_9b_cat_aware": res_ens_cat,
            "ensemble_weights": {
                "9b_highres_tta": round(w_ens[0], 4),
                "9b_evidence_tta": round(w_ens[1], 4),
                "4b_highres_tta": round(w_ens[2], 4),
                "4b_evidence_tta": round(w_ens[3], 4),
            },
            "ensemble_temps": [round(x, 4) for x in temps_ens],
        }
        print(f"\n4B+9B Ensemble Weights: {report['cross_scale_4b_9b']['ensemble_weights']}", flush=True)

    out_json = out_dir / "report_50pct_9b.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n9B Full Fusion Weights: {report['full_fusion_weights_9b']} | Peak VRAM={peak_vram:.2f} GB | Elapsed={report['elapsed_min']:.2f} min")
    print(f"Saved report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
