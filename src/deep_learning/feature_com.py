#!/usr/bin/env python3
"""

Feature ranking is done PER FOLD, from training-fold coefficients only —
never from the full dataset — so the held-out subject never influences
which features get selected for that fold. This is what makes a fair
top-k comparison possible; ranking on the whole dataset first would leak
test-subject information into feature selection.

Input:  outputs/features_extended/{X_features.npy, y_labels.npy, trial_metadata.csv}
Output: outputs/feature_subset_comparison/{results.txt, per_subject.csv}

Usage: python feature_comp.py [--no-permutation] [--n-permutations 1000]
"""

from __future__ import annotations
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DEFAULT_FEATURES_DIR = Path(__file__).resolve().parents[2] / "outputs" / "features_extended"
DEFAULT_OUT_DIR       = Path(__file__).resolve().parents[2] / "outputs" / "feature_subset_comparison"

FEATURE_NAMES = [
    "early_mean", "n400_mean", "n400_peak_amp", "n400_peak_lat_ms",
    "broad_n400_mean", "p600_mean", "p600_peak_amp", "p600_peak_lat_ms",
    "lan_mean", "right_frontal_mean",
]

K_VALUES = [5, 7, 10]
LR_KWARGS = dict(max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=42)


def load_binary_data(features_dir: Path):
    X = np.load(features_dir / "X_features.npy")
    y = np.load(features_dir / "y_labels.npy")
    meta = pd.read_csv(features_dir / "trial_metadata.csv")

    mask = (y == 0) | (y == 2)
    X, y, meta = X[mask], y[mask], meta[mask].reset_index(drop=True)
    groups = meta["subject"].values
    y = np.where(y == 2, 1, 0).astype(np.int32)
    return X, y, groups


def run_loso_topk(X, y, groups, k: int):
    """LOSO where the top-k features are selected from training-fold
    coefficients only, refit every fold — same leakage discipline as
    the scaler."""
    subjects = sorted(np.unique(groups))
    fold_accs, all_true, all_pred = [], [], []
    selected_counts = np.zeros(X.shape[1], dtype=int)

    for subj in subjects:
        test, train = groups == subj, groups != subj

        # rank features using training fold only
        sc_full = StandardScaler()
        X_tr_full = sc_full.fit_transform(X[train])
        ranker = LogisticRegression(**LR_KWARGS)
        ranker.fit(X_tr_full, y[train])
        importance = np.abs(ranker.coef_[0])
        top_idx = np.argsort(importance)[::-1][:k]
        selected_counts[top_idx] += 1

        # refit restricted to top-k columns
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[train][:, top_idx])
        Xte = sc.transform(X[test][:, top_idx])
        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(Xtr, y[train])
        preds = clf.predict(Xte)

        fold_accs.append(balanced_accuracy_score(y[test], preds))
        all_true.extend(y[test].tolist())
        all_pred.extend(preds.tolist())

    return {
        "k": k,
        "fold_accs": np.array(fold_accs),
        "all_true": np.array(all_true),
        "all_pred": np.array(all_pred),
        "selected_counts": selected_counts,
        "subjects": subjects,
    }


def run_permutation(X, y, groups, k, real_score, n_permutations, seed):
    rng = np.random.default_rng(seed)
    scores = np.zeros(n_permutations)
    for i in range(n_permutations):
        y_shuf = rng.permutation(y)
        r = run_loso_topk(X, y_shuf, groups, k)
        scores[i] = r["fold_accs"].mean()
    p_value = float((scores >= real_score).sum()) / n_permutations
    return p_value, scores


def main():
    p = argparse.ArgumentParser(description="Top-k feature LOSO comparison")
    p.add_argument("--features-dir", default=str(DEFAULT_FEATURES_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--n-permutations", default=1000, type=int)
    p.add_argument("--no-permutation", action="store_true")
    p.add_argument("--seed", default=42, type=int)
    args = p.parse_args()

    features_dir = Path(args.features_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, groups = load_binary_data(features_dir)
    print(f"X shape: {X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}\n")

    results = {}
    per_subject_rows = []

    for k in K_VALUES:
        print(f"Running top-{k}...", end=" ", flush=True)
        r = run_loso_topk(X, y, groups, k)
        mean_acc = r["fold_accs"].mean()
        results[k] = r
        print(f"acc={mean_acc:.4f} ({mean_acc*100:.2f}%)")

        top_features_overall = [
            FEATURE_NAMES[i] for i in np.argsort(r["selected_counts"])[::-1][:k]
        ]
        print(f"    most-selected features: {top_features_overall}")

        for subj, acc in zip(r["subjects"], r["fold_accs"]):
            per_subject_rows.append({"k": k, "subject": subj, "accuracy": round(acc, 4)})

    print()
    p_values = {}
    if not args.no_permutation:
        for k in K_VALUES:
            print(f"Permutation test for k={k} ({args.n_permutations} iterations)...")
            p_val, _ = run_permutation(
                X, y, groups, k, results[k]["fold_accs"].mean(),
                args.n_permutations, args.seed,
            )
            p_values[k] = p_val
            print(f"  p={p_val:.4g}")

    sep, dash = "=" * 65, "-" * 65
    lines = [
        sep, "TOP-K FEATURE COMPARISON — BINARY LOSO",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        "Feature ranking done per-fold from training-fold coefficients only.",
        sep, "",
        f"  {'k':>4}  {'Accuracy':>10}  {'vs_chance':>10}  {'p-value':>10}",
    ]
    for k in K_VALUES:
        acc = results[k]["fold_accs"].mean()
        p_str = f"{p_values[k]:.4g}" if k in p_values else "n/a"
        lines.append(f"  {k:>4}  {acc*100:>9.2f}%  {(acc-0.5)*100:>+9.2f}pp  {p_str:>10}")

    lines += ["", dash, "MOST-SELECTED FEATURES PER k (count out of 54 folds)", dash]
    for k in K_VALUES:
        counts = results[k]["selected_counts"]
        ranked = sorted(zip(FEATURE_NAMES, counts), key=lambda x: -x[1])[:k]
        lines.append(f"  k={k}: " + ", ".join(f"{name}({cnt})" for name, cnt in ranked))

    lines += ["", sep]
    report = "\n".join(lines)
    print(f"\n{report}")

    (out_dir / "results.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(per_subject_rows).to_csv(out_dir / "per_subject.csv", index=False)
    print(f"\n[SAVED] {out_dir}")


if __name__ == "__main__":
    main()