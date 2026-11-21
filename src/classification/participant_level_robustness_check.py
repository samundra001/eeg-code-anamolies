#!/usr/bin/env python3
"""
participant_level_robustness_check.py

Checks whether the reported binary classification accuracy (well-formed
vs syntactically invalid) is distributed across most participants, or
driven by a small number of high-performing subjects.

WHAT THIS DOES:
  For each of the 54 subjects, using LOSO cross-validation (same setup
  as your main binary classifier), records that subject's individual
  held-out balanced accuracy -- not just the overall mean across folds.

  Then reports:
    - How many subjects individually exceed chance (50%)
    - The full distribution (mean, std, min, max, quartiles)
    - A one-sample t-test: is the per-subject accuracy distribution
      significantly above 50% across subjects (treating each subject's
      accuracy as one data point)?
    - Whether a small number of subjects are driving the group mean
      (checks if removing the top 5 highest-accuracy subjects still
      leaves the remaining 49 significantly above chance)

INPUT:
  outputs/features_extended/X_features.npy
  outputs/features_extended/y_labels.npy
  outputs/features_extended/trial_metadata.csv
  (same features used by your main binary classifier)

OUTPUT:
  outputs/classification/per_subject_accuracy.csv
  outputs/classification/participant_robustness_report.txt
  outputs/classification/per_subject_accuracy_histogram.png

USAGE:
  python participant_level_robustness_check.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

BASE_DIR    = Path("/project/srnepal/eeg-code-anamolies")
FEAT_DIR    = BASE_DIR / "outputs" / "features_extended"
OUT_DIR     = BASE_DIR / "outputs" / "classification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANCE = 0.50
KEEP_CONDITIONS = ["well_formed", "syntactically_invalid"]

LR_KWARGS = dict(max_iter=2000, class_weight="balanced",
                 solver="lbfgs", random_state=42)


def main():
    x_path    = FEAT_DIR / "X_features.npy"
    y_path    = FEAT_DIR / "y_labels.npy"
    meta_path = FEAT_DIR / "trial_metadata.csv"

    for p in [x_path, y_path, meta_path]:
        if not p.exists():
            print(f"ERROR: {p} not found. Run feature extraction first.")
            return

    X    = np.load(x_path)
    y    = np.load(y_path)
    meta = pd.read_csv(meta_path)

    mask = meta["condition"].isin(KEEP_CONDITIONS)
    X, y, meta = X[mask.values], y[mask.values], meta[mask].reset_index(drop=True)

    subjects = sorted(meta["subject"].unique())
    print(f"Running LOSO across {len(subjects)} subjects, {len(X)} trials\n")

    per_subject_results = []

    for i, subject in enumerate(subjects, 1):
        test_mask  = (meta["subject"] == subject).values
        train_mask = ~test_mask

        n_test = test_mask.sum()
        if n_test < 5:
            print(f"  [{i:>2}/{len(subjects)}] {subject}: SKIP (only {n_test} trials)")
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_mask])
        X_te = scaler.transform(X[test_mask])

        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(X_tr, y[train_mask])
        preds = clf.predict(X_te)
        acc = balanced_accuracy_score(y[test_mask], preds)

        per_subject_results.append({
            "subject": subject,
            "n_trials": int(n_test),
            "balanced_accuracy": acc,
            "above_chance": acc > CHANCE,
        })
        print(f"  [{i:>2}/{len(subjects)}] {subject}: acc={acc:.4f}  "
              f"({'above' if acc > CHANCE else 'at/below'} chance)")

    df = pd.DataFrame(per_subject_results)
    df.to_csv(OUT_DIR / "per_subject_accuracy.csv", index=False)

    accs = df["balanced_accuracy"].values
    n_above = int((accs > CHANCE).sum())
    n_total = len(accs)

    t_stat, p_val = stats.ttest_1samp(accs, CHANCE)

    sorted_idx = np.argsort(accs)[::-1]
    top5_idx = sorted_idx[:5]
    remaining_idx = sorted_idx[5:]
    accs_no_top5 = accs[remaining_idx]
    t_stat_r, p_val_r = stats.ttest_1samp(accs_no_top5, CHANCE)

    lines = []
    lines.append("=" * 70)
    lines.append("PARTICIPANT-LEVEL ROBUSTNESS CHECK")
    lines.append("=" * 70)
    lines.append(f"\nSubjects included: {n_total}")
    lines.append(f"Chance level: {CHANCE:.2%}")
    lines.append(f"\nDistribution of per-subject balanced accuracy:")
    lines.append(f"  Mean   : {accs.mean():.4f}")
    lines.append(f"  Std    : {accs.std(ddof=1):.4f}")
    lines.append(f"  Min    : {accs.min():.4f}")
    lines.append(f"  25%ile : {np.percentile(accs, 25):.4f}")
    lines.append(f"  Median : {np.median(accs):.4f}")
    lines.append(f"  75%ile : {np.percentile(accs, 75):.4f}")
    lines.append(f"  Max    : {accs.max():.4f}")
    lines.append(f"\nSubjects exceeding chance: {n_above}/{n_total} ({n_above/n_total:.1%})")
    lines.append(f"\nOne-sample t-test (per-subject accuracy vs {CHANCE:.0%} chance):")
    lines.append(f"  t({n_total-1}) = {t_stat:.4f}, p = {p_val:.6f}")
    lines.append(f"\nRobustness check -- excluding top 5 highest-accuracy subjects:")
    lines.append(f"  Remaining n = {len(accs_no_top5)}")
    lines.append(f"  Mean accuracy (without top 5) = {accs_no_top5.mean():.4f}")
    lines.append(f"  t({len(accs_no_top5)-1}) = {t_stat_r:.4f}, p = {p_val_r:.6f}")
    lines.append(f"  Still above chance without top 5: "
                 f"{'YES' if p_val_r < 0.05 and accs_no_top5.mean() > CHANCE else 'NO'}")

    verdict = "ROBUST" if (n_above / n_total > 0.5 and p_val_r < 0.05) else \
              "FRAGILE -- driven by a subset of subjects"
    lines.append(f"\nVERDICT: {verdict}")
    lines.append("=" * 70)

    report = "\n".join(lines)
    print(f"\n{report}")
    (OUT_DIR / "participant_robustness_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(accs, bins=15, color="steelblue", edgecolor="black", alpha=0.8)
    ax.axvline(CHANCE, color="red", linestyle="--", linewidth=2, label=f"Chance ({CHANCE:.0%})")
    ax.axvline(accs.mean(), color="black", linestyle="-", linewidth=2,
               label=f"Mean ({accs.mean():.1%})")
    ax.set_xlabel("Per-subject balanced accuracy", fontsize=12)
    ax.set_ylabel("Number of subjects", fontsize=12)
    ax.set_title(f"Distribution of per-subject classification accuracy (n={n_total})",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "per_subject_accuracy_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n[SAVED] per_subject_accuracy.csv")
    print(f"[SAVED] participant_robustness_report.txt")
    print(f"[SAVED] per_subject_accuracy_histogram.png")


if __name__ == "__main__":
    main()