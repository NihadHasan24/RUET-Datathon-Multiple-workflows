"""
Cross-Family Probability Ensemble, Shard Merger, Prior Debiaser & Disagreement Extractor
for RUET CSE Fest 2K27 Datathon (ruet-cse-fest-2-k-27-datathon).

Usage examples:
  1) Merge Gemma-4 Kaggle shards + Colab Qwen3.6-35B + Qwen3.5-27B:
     python ensemble_and_verify.py \
       --model qwen36=1.15:outputs/probs_qwen36_35b_a3b_*.csv \
       --model gemma4_26b=1.00:outputs/probs_gemma4_26b_a4b_shard_*.csv \
       --model qwen35_27b=1.10:outputs/probs_qwen35_27b_*.csv \
       --out submission_ensemble_final.csv

  2) Single-family shard merge (e.g. only Gemma-4 shards):
     python ensemble_and_verify.py \
       --model gemma4=1.0:outputs/probs_gemma4_26b_a4b_shard_*.csv \
       --out submission_gemma4_merged.csv
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D", "E"]
PROB_COLS = ["p_A", "p_B", "p_C", "p_D", "p_E"]
LOGIT_COLS = ["z_A", "z_B", "z_C", "z_D", "z_E"]
# Empirical train.jsonl prior (2,976 rows: A=642, B=618, C=600, D=604, E=512)
TRAIN_PRIOR = np.array([0.215726, 0.207661, 0.201613, 0.202957, 0.172043], dtype=np.float64)


def softmax_mat(z: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(z, dtype=np.float64) / max(float(temp), 1e-4)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    p = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)
    p = np.clip(p, 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def mean_norm_entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1.0)
    ent = -np.sum(p * np.log(p), axis=1) / np.log(5.0)
    return float(np.mean(ent))


def calibrate_entropy(probs: np.ndarray, target_entropy: float = 0.35) -> np.ndarray:
    """Unsupervised temperature calibration so sharp & soft models fuse cleanly."""
    logp = np.log(np.clip(probs, 1e-6, 1.0))
    lo, hi = 0.25, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if mean_norm_entropy(softmax_mat(logp, mid)) < target_entropy:
            lo = mid
        else:
            hi = mid
    return softmax_mat(logp, 0.5 * (lo + hi))


def prior_debias(probs: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Gentle column-prior alignment to cancel residual A-bias without over-forcing."""
    if strength <= 0.0:
        return probs
    emp = np.clip(probs.mean(axis=0), 1e-6, 1.0)
    scale = (TRAIN_PRIOR / emp) ** float(strength)
    out = probs * scale[None, :]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def load_model_family(pattern: str, sample_ids: pd.Series) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files matched pattern: {pattern}")
    parts = [pd.read_csv(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates(subset=["id"], keep="last")

    aligned = pd.DataFrame({"id": sample_ids.astype(str)}).merge(df, on="id", how="left")
    missing = int(aligned[PROB_COLS[0]].isna().sum())
    if missing > 0:
        miss_ids = aligned.loc[aligned[PROB_COLS[0]].isna(), "id"].head(10).tolist()
        raise ValueError(f"Pattern '{pattern}' is missing {missing}/{len(sample_ids)} test IDs! Examples: {miss_ids}")
    return aligned


def main():
    ap = argparse.ArgumentParser(description="Merge shards & ensemble cross-family VLM probabilities.")
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as NAME=WEIGHT:GLOB_PATTERN (e.g. qwen36=1.15:probs_qwen36*.csv)",
    )
    ap.add_argument(
        "--sample-sub",
        default=r"d:\Ruet\ruet-cse-fest-2-k-27-datathon\sample_submission.csv",
        help="Path to sample_submission.csv",
    )
    ap.add_argument(
        "--test-jsonl",
        default=r"d:\Ruet\ruet-cse-fest-2-k-27-datathon\test.jsonl",
        help="Path to test.jsonl (for exporting disagreement rows JSONL)",
    )
    ap.add_argument("--out", default="submission_ensemble_final.csv", help="Output verified submission CSV")
    ap.add_argument("--out-probs", default="probs_ensemble_final.csv", help="Output blended probabilities CSV")
    ap.add_argument("--out-disagree", default="disagreement_rows_for_judge.jsonl", help="Hard/disagreement rows JSONL")
    ap.add_argument("--logprob-alpha", type=float, default=0.5, help="Blend ratio: 0=linear prob avg, 1=geometric/log-prob avg")
    ap.add_argument("--debias-strength", type=float, default=0.45, help="Gentle prior debiasing strength (0.0 to 1.0)")
    ap.add_argument("--target-entropy", type=float, default=0.35, help="Target normalized entropy for model calibration")
    args = ap.parse_args()

    ss = pd.read_csv(args.sample_sub)
    target_col = [c for c in ss.columns if c != "id"][0]
    n_rows = len(ss)
    print(f"Loaded sample_submission: {n_rows} rows (target col='{target_col}')")

    models: list[tuple[str, float, np.ndarray, pd.DataFrame]] = []
    for spec in args.model:
        lhs, pattern = spec.split(":", 1)
        if "=" in lhs:
            name, w_str = lhs.split("=", 1)
            weight = float(w_str)
        else:
            name, weight = lhs, 1.0
        df_m = load_model_family(pattern, ss["id"])
        raw_p = df_m[PROB_COLS].to_numpy(dtype=np.float64)
        raw_p = np.clip(raw_p, 1e-6, 1.0)
        raw_p /= raw_p.sum(axis=1, keepdims=True)
        cal_p = calibrate_entropy(raw_p, target_entropy=args.target_entropy)
        cal_p = prior_debias(cal_p, strength=args.debias_strength * 0.5)
        preds_m = [LETTERS[i] for i in np.argmax(cal_p, axis=1)]
        dist_m = dict(sorted(Counter(preds_m).items()))
        print(f"  + Model '{name:14s}' | weight={weight:.2f} | mean_ent={mean_norm_entropy(raw_p):.3f} | dist={dist_m}")
        models.append((name, weight, cal_p, df_m))

    # Pairwise agreement matrix
    if len(models) > 1:
        print("\n--- Pairwise Model Agreement ---")
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                pi = np.argmax(models[i][2], axis=1)
                pj = np.argmax(models[j][2], axis=1)
                agree = 100.0 * float(np.mean(pi == pj))
                print(f"  {models[i][0]:14s} vs {models[j][0]:14s} : {agree:5.2f}% agree ({int(np.sum(pi != pj))} disagreements)")

    # Weighted hybrid linear + geometric probability fusion
    total_w = sum(w for _, w, _, _ in models)
    p_lin = np.zeros((n_rows, 5), dtype=np.float64)
    log_geo = np.zeros((n_rows, 5), dtype=np.float64)
    for _, w, p, _ in models:
        wn = w / total_w
        p_lin += wn * p
        log_geo += wn * np.log(np.clip(p, 1e-6, 1.0))
    p_geo = softmax_mat(log_geo, temp=1.0)

    a = float(np.clip(args.logprob_alpha, 0.0, 1.0))
    p_ens = (1.0 - a) * p_lin + a * p_geo
    p_ens = prior_debias(p_ens, strength=args.debias_strength)

    order = np.argsort(p_ens, axis=1)[:, ::-1]
    margins = p_ens[np.arange(n_rows), order[:, 0]] - p_ens[np.arange(n_rows), order[:, 1]]
    final_preds = [LETTERS[int(i)] for i in order[:, 0]]

    # Verify & save submission
    sub = pd.DataFrame({"id": ss["id"], target_col: final_preds})
    assert len(sub) == n_rows and sub[target_col].isna().sum() == 0
    assert list(sub["id"]) == list(ss["id"])
    sub.to_csv(args.out, index=False)

    # Save full ensemble probabilities
    probs_df = pd.DataFrame({
        "id": ss["id"],
        "pred": final_preds,
        "margin": np.round(margins, 5),
        "p_A": np.round(p_ens[:, 0], 6),
        "p_B": np.round(p_ens[:, 1], 6),
        "p_C": np.round(p_ens[:, 2], 6),
        "p_D": np.round(p_ens[:, 3], 6),
        "p_E": np.round(p_ens[:, 4], 6),
    })
    for name, _, p, _ in models:
        probs_df[f"pred_{name}"] = [LETTERS[int(i)] for i in np.argmax(p, axis=1)]
    probs_df.to_csv(args.out_probs, index=False)

    # Export disagreement / low-margin rows for optional final Judge pass
    per_model_preds = np.stack([np.argmax(p, axis=1) for _, _, p, _ in models], axis=1)
    has_disagree = np.any(per_model_preds != per_model_preds[:, :1], axis=1) if len(models) > 1 else np.zeros(n_rows, dtype=bool)
    hard_mask = has_disagree | (margins < 0.25)

    test_path = Path(args.test_jsonl)
    if test_path.is_file():
        test_by_id = {}
        with test_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    test_by_id[str(rec["id"])] = rec
        with Path(args.out_disagree).open("w", encoding="utf-8") as f:
            for idx in np.where(hard_mask)[0]:
                rid = str(ss["id"].iloc[idx])
                rec = dict(test_by_id.get(rid, {"id": rid}))
                rec["ens_pred"] = final_preds[idx]
                rec["ens_margin"] = round(float(margins[idx]), 5)
                rec["model_preds"] = {models[m][0]: LETTERS[int(per_model_preds[idx, m])] for m in range(len(models))}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n" + "=" * 72)
    print(f"VERIFIED SUBMISSION SAVED -> {args.out} ({len(sub)} rows)")
    print(f"ENSEMBLE PROBS SAVED      -> {args.out_probs}")
    print(f"HARD/DISAGREE ROWS        -> {args.out_disagree} ({int(hard_mask.sum())}/{n_rows} = {100*hard_mask.mean():.1f}%)")
    print("Final A-E distribution    :", dict(sorted(Counter(final_preds).items())))
    print("Train.jsonl target approx :", {LETTERS[i]: int(round(TRAIN_PRIOR[i] * n_rows)) for i in range(5)})
    print("=" * 72)


if __name__ == "__main__":
    main()
