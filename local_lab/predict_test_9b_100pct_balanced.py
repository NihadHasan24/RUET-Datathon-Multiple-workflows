"""
Run 100%-Data Qwen3.5-9B Balanced Adaptive Multi-Expert Architecture on ALL 3,947 Test Rows
and generate strictly verified Kaggle-ready submission.csv!

Pipeline:
  1. Primary Backbone (9B Pure-Vision @ 672px, shift=0) on all 3,947 test rows (resumable every 500 rows)
  2. Balanced Adaptive Uncertainty Router (tau_c=0.86, tau_h=0.44, tau_m=0.60, benefit_cap=0.92):
       -> Reliable (~53%): Direct calibrated 9B prediction (93.38% verified Val precision!)
       -> Uncertain (~47%): Expert Pathway
            - Expert-3: High-Res 896px + Prob-Cyclic TTA [0, 2, 4] (shift-level resumable)
            - Expert 1+2+4: Evidence Specialist (CRAFT->PaddleOCR-VL + Surgical RAG + 672px + TTA [0, 2, 4])
  3. Calibrated Adaptive Evidence Fusion (exact T_0, T_m, w_m fitted on 596 Fold-0 Val rows)
  4. Verified 3,947-row submission.csv matching sample_submission.csv exact ID order (0 NaNs)
"""

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from peft import PeftConfig, get_peft_model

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
    swap_adapter_weights,
    tag_category,
    unpermute_cyclic_logits,
)

MODEL_9B_DIR = LAB_DIR / "models" / "Qwen3.5-9B"
PRIMARY_ADAPTER = LAB_DIR / "runs" / "qwen9b_100pct_672px_ep2_vision" / "best_adapter"
EVIDENCE_ADAPTER = LAB_DIR / "runs" / "qwen9b_100pct_672px_ep2_paddleocr_surgicalrag" / "best_adapter"

VAL_100_PATH = LAB_DIR / "splits" / "split_100pct_val.jsonl"
VAL_RAG_PATH = LAB_DIR / "cache" / "rag_surgical_100pct.json"
TEST_OCR_PATH = LAB_DIR / "cache" / "hybrid_paddle_ocr_test_full.json"
TEST_RAG_PATH = LAB_DIR / "cache" / "rag_surgical_test_full.json"

OUT_DIR = LAB_DIR / "adaptive_multi_expert_100pct_9b"
SHIFT_DIR = OUT_DIR / "test_shifts"
TOP_SUB_PATH = Path(r"d:\Ruet\submission_9b_100pct_adaptive.csv")
BALANCED_THRESHOLDS = (0.86, 0.44, 0.60, 0.92)


@torch.inference_mode()
def score_one_shift_resumable(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shift: int, cache_prefix: str, ocr_map: dict | None = None, rag_map: dict | None = None,
    tag: str = "Score", save_every: int = 400,
) -> np.ndarray:
    SHIFT_DIR.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    done_path = SHIFT_DIR / f"{cache_prefix}_s{shift}.npy"
    part_path = SHIFT_DIR / f"{cache_prefix}_s{shift}_partial.npz"

    if done_path.is_file():
        arr = np.load(done_path)
        if arr.shape == (n, 5):
            print(f"  [{tag} shift={shift} @ {max_side}px] Reused cached shift ({n:,} rows) <- {done_path.name}", flush=True)
            return arr

    raw = np.zeros((n, 5), dtype=np.float32)
    start_i = 0
    if part_path.is_file():
        with np.load(part_path) as z:
            d = int(z["done"])
            if 0 < d < n and z["logits"].shape == (n, 5):
                raw = z["logits"].copy()
                start_i = d
                print(f"  [{tag} shift={shift} @ {max_side}px] Resuming partial shift at {start_i:,}/{n:,}", flush=True)

    t0 = time.monotonic()
    for i in range(start_i, n):
        r = shift_row_options(rows[i], shift) if (shift % 5 != 0) else rows[i]
        rid = str(r["id"])
        ocr_t = ocr_map.get(rid, "") if ocr_map else ""
        rag_t = rag_map.get(rid, "") if rag_map else ""
        raw[i] = score_single_row(model, processor, r, option_ids, max_side, compute_dtype, ocr_text=ocr_t, rag_ctx=rag_t)
        done_now = i + 1
        if done_now % 200 == 0 or done_now == n:
            el = time.monotonic() - t0
            rate = (done_now - start_i) / max(el, 1e-6)
            eta_m = (n - done_now) / max(rate, 1e-6) / 60.0
            print(f"  [{tag} shift={shift} @ {max_side}px] {done_now:,}/{n:,} ({el/60:.1f}m, {rate:.2f} samp/s, ETA {eta_m:.1f}m)", flush=True)
        if done_now % save_every == 0 and done_now < n:
            np.savez(part_path, logits=raw, done=np.int64(done_now))

    np.save(done_path, raw)
    part_path.unlink(missing_ok=True)
    return raw


@torch.inference_mode()
def score_tta_resumable(
    model, processor, rows: list[dict], option_ids: torch.Tensor, max_side: int, compute_dtype,
    shifts: list[int], cache_prefix: str, tta_temp: float = 1.35,
    ocr_map: dict | None = None, rag_map: dict | None = None, tag: str = "Score",
) -> np.ndarray:
    raw0 = score_one_shift_resumable(
        model, processor, rows, option_ids, max_side, compute_dtype,
        shift=0, cache_prefix=cache_prefix, ocr_map=ocr_map, rag_map=rag_map, tag=tag,
    )
    c0 = center_logits_np(raw0)
    extra = [s for s in shifts if s % 5 != 0]
    if not extra:
        return c0
    accum_p = softmax_np(c0 / tta_temp).astype(np.float64)
    counts = np.ones(len(rows), dtype=np.float64)
    for s in extra:
        raw_s = score_one_shift_resumable(
            model, processor, rows, option_ids, max_side, compute_dtype,
            shift=s, cache_prefix=cache_prefix, ocr_map=ocr_map, rag_map=rag_map, tag=tag,
        )
        unp = center_logits_np(unpermute_cyclic_logits(raw_s, s))
        accum_p += softmax_np(unp / tta_temp)
        counts += 1.0
    avg_p = np.clip(accum_p / counts[:, None], 1e-7, 1.0)
    return np.log(avg_p).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="100%-Data 9B Balanced Adaptive Multi-Expert Full Test Prediction")
    p.add_argument("--stage", choices=["primary", "experts", "all"], default="all")
    args = p.parse_args()

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHIFT_DIR.mkdir(parents=True, exist_ok=True)

    test_rows = load_jsonl(DATA_DIR / "test.jsonl")
    for r in test_rows:
        r["id"] = str(r["id"])
        r["category"] = tag_category(r)
    assert len(test_rows) == 3947

    test_ocr = json.loads(TEST_OCR_PATH.read_text(encoding="utf-8"))
    test_rag = json.loads(TEST_RAG_PATH.read_text(encoding="utf-8"))

    tp0_path = OUT_DIR / "test_z0_primary672.npy"
    thr_path = OUT_DIR / "test_routed_z_highres896.npy"
    tev_path = OUT_DIR / "test_routed_z_evidence.npy"

    need_primary = (args.stage in ("primary", "all")) and not tp0_path.is_file()
    need_experts = (args.stage in ("experts", "all")) and not (thr_path.is_file() and tev_path.is_file())

    if need_primary or need_experts:
        base, processor, option_ids, compute_dtype = load_model(
            MODEL_9B_DIR,
            for_training=False,
            lora_r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            tune_merger=False,
            low_vram_mode="auto",
        )
        peft_cfg = PeftConfig.from_pretrained(str(PRIMARY_ADAPTER))
        model = get_peft_model(base, peft_cfg)
        swap_adapter_weights(model, PRIMARY_ADAPTER)
        model.eval()
        torch.cuda.reset_peak_memory_stats()

        # Stage A: Primary 672px (shift=0) on ALL 3,947 test rows
        if not tp0_path.is_file():
            print("\n=== STAGE A: 9B PRIMARY BACKBONE (672px, shift=0) ON ALL 3,947 TEST ROWS ===", flush=True)
            z_tp0 = score_tta_resumable(
                model, processor, test_rows, option_ids, 672, compute_dtype,
                shifts=[0], cache_prefix="test_9b_p672", tag="9B Test Primary672",
            )
            np.save(tp0_path, z_tp0)
        else:
            z_tp0 = np.load(tp0_path)
            print(f"[STAGE A] Reusing cached Primary672 logits -> {tp0_path}", flush=True)

        if args.stage == "primary":
            peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"\nStage A complete in {(time.monotonic()-t_all)/60:.1f} min | Peak VRAM={peak:.2f} GB")
            return

        # Compute exact Balanced Adaptive Uncertainty Router mask
        te_sig = compute_router_signals(z_tp0, test_rows, test_rag)
        te_rmask = route_mask(te_sig, *BALANCED_THRESHOLDS)
        r_idx = np.where(te_rmask)[0].tolist()
        routed_rows = [test_rows[i] for i in r_idx]
        print(
            f"\n=== ADAPTIVE UNCERTAINTY ROUTER (BALANCED) ===\n"
            f"  Direct Answer : {(~te_rmask).sum():,}/3,947 ({100*(~te_rmask).mean():.1f}%)\n"
            f"  Expert Pathway: {len(r_idx):,}/3,947 ({100*te_rmask.mean():.1f}%)",
            flush=True,
        )

        # Stage B: Expert-3 High-Res 896px + TTA [0, 2, 4] on routed rows
        if not thr_path.is_file():
            print(f"\n=== STAGE B: EXPERT-3 HIGH-RES 896px + TTA [0,2,4] ON {len(r_idx):,} ROUTED TEST ROWS ===", flush=True)
            z_hr_r = score_tta_resumable(
                model, processor, routed_rows, option_ids, 896, compute_dtype,
                shifts=[0, 2, 4], cache_prefix="test_9b_routed_hr896", tag="9B Test Routed HighRes896",
            )
            np.save(thr_path, z_hr_r)
        else:
            z_hr_r = np.load(thr_path)
            print(f"[STAGE B] Reusing cached HighRes896 routed logits -> {thr_path}", flush=True)

        # Stage C: Expert 1+2+4 Evidence (CRAFT->PaddleOCR-VL + Surgical RAG + TTA [0,2,4]) on routed rows
        if not tev_path.is_file():
            print(f"\n=== STAGE C: EXPERT-1+2+4 EVIDENCE (OCR+RAG+TTA [0,2,4]) ON {len(r_idx):,} ROUTED TEST ROWS ===", flush=True)
            swap_adapter_weights(model, EVIDENCE_ADAPTER)
            model.eval()
            z_ev_r = score_tta_resumable(
                model, processor, routed_rows, option_ids, 672, compute_dtype,
                shifts=[0, 2, 4], cache_prefix="test_9b_routed_ev672",
                ocr_map=test_ocr, rag_map=test_rag, tag="9B Test Routed Evidence",
            )
            np.save(tev_path, z_ev_r)
        else:
            z_ev_r = np.load(tev_path)
            print(f"[STAGE C] Reusing cached Evidence routed logits -> {tev_path}", flush=True)

        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
    else:
        z_tp0 = np.load(tp0_path)
        z_hr_r = np.load(thr_path)
        z_ev_r = np.load(tev_path)
        te_sig = compute_router_signals(z_tp0, test_rows, test_rag)
        te_rmask = route_mask(te_sig, *BALANCED_THRESHOLDS)
        r_idx = np.where(te_rmask)[0].tolist()
        peak = 0.0

    # Stage D: Fit exact Balanced Router calibration & simplex weights on ALL 596 Fold-0 Val rows!
    print("\n=== STAGE D: CALIBRATED ADAPTIVE EVIDENCE FUSION & SUBMISSION VERIFICATION ===", flush=True)
    va_rows = load_jsonl(VAL_100_PATH)
    va_labels = np.array([LETTERS.index(r["answer"]) for r in va_rows], dtype=np.int64)
    va_rag = json.loads(VAL_RAG_PATH.read_text(encoding="utf-8"))
    va_z0 = np.load(OUT_DIR / "val_z0_primary.npy")
    va_hr = np.load(OUT_DIR / "val_z_highres896.npy")
    va_ev = np.load(OUT_DIR / "val_z_evidence.npy")

    va_sig = compute_router_signals(va_z0, va_rows, va_rag)
    va_rmask = route_mask(va_sig, *BALANCED_THRESHOLDS)

    t0_cal = fit_temp(va_z0, va_labels)
    temps_r, weights_r = fit_fusion_params(
        [va_z0[va_rmask], va_hr[va_rmask], va_ev[va_rmask]],
        va_labels[va_rmask],
    )
    print(f"  Fitted Direct Temp T0    : {t0_cal:.4f}")
    print(f"  Fitted Routed Temps      : {[round(x, 4) for x in temps_r]}")
    print(f"  Fitted Routed Weights    : primary={weights_r[0]:.4f}, highres_896={weights_r[1]:.4f}, evidence_ocr_rag={weights_r[2]:.4f}")

    # Apply Balanced Adaptive Router to all 3,947 test rows
    test_fused = np.log(np.clip(softmax_np(z_tp0 / t0_cal), 1e-7, 1.0)).astype(np.float32)
    test_fused[r_idx] = apply_fusion([z_tp0[r_idx], z_hr_r, z_ev_r], temps_r, weights_r)
    assert np.isfinite(test_fused).all(), "Non-finite logits detected in fused test predictions!"
    np.save(OUT_DIR / "test_final_fused_balanced.npy", test_fused)

    # Check how often Expert Pathway flipped Primary predictions on routed rows
    p_orig = z_tp0[r_idx].argmax(axis=1)
    p_new = test_fused[r_idx].argmax(axis=1)
    n_flipped = int((p_orig != p_new).sum())
    print(f"  Expert Pathway overrides : {n_flipped:,}/{len(r_idx):,} routed rows ({100*n_flipped/len(r_idx):.1f}% changed vs Primary)")

    # Write & strictly verify submission.csv matching exact sample_submission.csv order
    pred_map = {r["id"]: LETTERS[int(p)] for r, p in zip(test_rows, test_fused.argmax(axis=1))}
    sample_sub_path = DATA_DIR / "sample_submission.csv"
    with sample_sub_path.open(encoding="utf-8") as fin:
        sample_ids = [row["id"] for row in csv.DictReader(fin)]

    assert len(sample_ids) == 3947, f"Expected 3947 sample_submission IDs, got {len(sample_ids)}"
    sub_local = OUT_DIR / "submission.csv"
    with sub_local.open("w", encoding="utf-8", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["id", "answer"])
        for sid in sample_ids:
            ans = pred_map[sid]
            assert ans in LETTERS, f"Invalid answer {ans} for {sid}"
            w.writerow([sid, ans])

    shutil.copy2(sub_local, TOP_SUB_PATH)

    # Final read-back verification
    with TOP_SUB_PATH.open(encoding="utf-8") as fin:
        check_rows = list(csv.DictReader(fin))
    assert len(check_rows) == 3947
    assert [r["id"] for r in check_rows] == sample_ids
    assert all(r["answer"] in LETTERS for r in check_rows)

    dist = Counter(r["answer"] for r in check_rows)
    dist_str = {c: f"{dist[c]} ({100*dist[c]/len(check_rows):.1f}%)" for c in LETTERS}
    print("\n" + "=" * 78)
    print(f"VERIFIED SUBMISSION READY -> {TOP_SUB_PATH}")
    print(f"  Backup copy    : {sub_local}")
    print(f"  Row count      : {len(check_rows):,} rows (exact sample_submission.csv ID order, 0 NaNs)")
    print(f"  Class balance  : {dist_str}")
    print(f"  Routed to Exp  : {len(r_idx):,}/3,947 ({100*len(r_idx)/3947:.1f}%) | Flipped={n_flipped:,}")
    print(f"  Peak VRAM      : {peak:.2f} / 8.00 GB | Total elapsed: {(time.monotonic()-t_all)/60:.1f} min")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
