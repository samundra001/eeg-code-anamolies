#!/usr/bin/env python3
"""
07_classify_loso.py — 3-class LOSO classification, 10 extended ERP features.

Features (in order):
  0 early_mean  1 n400_mean  2 n400_peak_amp  3 n400_peak_lat_ms
  4 broad_n400_mean  5 p600_mean  6 p600_peak_amp  7 p600_peak_lat_ms
  8 lan_mean  9 right_frontal_mean

Labels: 0=well_formed 1=semantically_implausible 2=syntactically_invalid

Input:  outputs/features_extended/{X_features.npy, y_labels.npy, trial_metadata.csv}
Output: outputs/classification_extended/{loso_results.txt, loso_per_subject.csv,
        confusion_matrix.csv, feature_coefficients.csv, permutation_scores.npy}

Usage: python 07_classify_loso.py [--no-permutation] [--features-dir ...]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── CONFIG ────────────────────────────────────────────────────────────────

SCRIPTS_DIR        = Path(__file__).parent.parent
BASE_DIR           = SCRIPTS_DIR.parent
OUTPUT_BASE        = BASE_DIR / "outputs"
FEATURES_DIR       = OUTPUT_BASE / "features_extended"
CLASSIFICATION_DIR = OUTPUT_BASE / "classification_extended"

FEATURE_NAMES = [
    "early_mean", "n400_mean", "n400_peak_amp", "n400_peak_lat_ms",
    "broad_n400_mean", "p600_mean", "p600_peak_amp", "p600_peak_lat_ms",
    "lan_mean", "right_frontal_mean",
]

LABEL_NAMES = {0: "well_formed", 1: "semantically_implausible", 2: "syntactically_invalid"}

N_CLASSES      = 3
CHANCE_LEVEL   = 1 / N_CLASSES
N_PERMUTATIONS = 1000
RANDOM_SEED    = 42

LR_KWARGS = dict(max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=RANDOM_SEED)


# ── DATA LOADER ───────────────────────────────────────────────────────────

def load_features(features_dir: Path):
    x_path, y_path, meta_path = (
        features_dir / "X_features.npy",
        features_dir / "y_labels.npy",
        features_dir / "trial_metadata.csv",
    )
    for p in [x_path, y_path, meta_path]:
        if not p.exists():
            print(f"\n  ERROR: {p} not found. Run 06_feature_extraction_extended.py first.")
            sys.exit(1)

    X, y, meta = np.load(x_path), np.load(y_path), pd.read_csv(meta_path)
    groups = meta["subject"].values

    print(f"\n  X shape   : {X.shape}")
    print(f"  Subjects  : {len(np.unique(groups))}")
    print(f"  Labels    : {dict(zip(*np.unique(y, return_counts=True)))}")

    if X.shape[1] != len(FEATURE_NAMES):
        print(f"\n  WARNING: X has {X.shape[1]} columns but FEATURE_NAMES has {len(FEATURE_NAMES)}.")

    return X, y, groups


# ── LOSO CROSS-VALIDATION ─────────────────────────────────────────────────
# Scaler is fit on training folds only, refit every fold — prevents leakage.

def run_loso(X, y, groups):
    subjects   = sorted(np.unique(groups))
    n_features = X.shape[1]

    fold_results = []
    all_true, all_pred = [], []
    coef_accumulator = np.zeros((len(subjects), N_CLASSES, n_features))

    print(f"\n  LOSO — {len(subjects)} folds, {n_features} features, chance={CHANCE_LEVEL:.4f}")
    print(f"  {'SUBJECT':<12} {'N_TEST':>6}  {'BAL_ACC':>8}  {'WF_REC':>8}  {'SEM_REC':>8}  {'SYN_REC':>8}")

    for fold_idx, subject in enumerate(subjects):
        test_mask, train_mask = groups == subject, groups != subject
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(X_train, y_train)
        coef_accumulator[fold_idx] = clf.coef_

        y_pred = clf.predict(X_test)
        bal_acc = balanced_accuracy_score(y_test, y_pred)

        cm_fold = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        row_sums = cm_fold.sum(axis=1)
        recall = np.where(row_sums > 0, cm_fold.diagonal() / row_sums, 0.0)

        fold_results.append({
            "subject": subject, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
            "bal_acc": float(bal_acc), "recall_wf": float(recall[0]),
            "recall_sem": float(recall[1]), "recall_syn": float(recall[2]),
        })
        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

        print(f"  {subject:<12} {int(test_mask.sum()):>6}  {bal_acc:>8.4f}  "
              f"{recall[0]:>8.4f}  {recall[1]:>8.4f}  {recall[2]:>8.4f}")

    return fold_results, np.array(all_true), np.array(all_pred), coef_accumulator


# ── FEATURE COEFFICIENTS ──────────────────────────────────────────────────
# Mean |coefficient| across folds and classes = feature importance.
# Coefficients come from scaled data, so they're directly comparable.

def analyze_coefficients(coef_accumulator: np.ndarray) -> pd.DataFrame:
    mean_coef = coef_accumulator.mean(axis=0)
    std_coef = coef_accumulator.std(axis=0)

    rows = []
    for feat_idx, feat_name in enumerate(FEATURE_NAMES):
        row = {"feature": feat_name}
        for class_idx, class_name in LABEL_NAMES.items():
            short = class_name[:3].upper()
            row[f"coef_{short}"] = round(float(mean_coef[class_idx, feat_idx]), 4)
            row[f"coef_{short}_std"] = round(float(std_coef[class_idx, feat_idx]), 4)
        row["importance"] = round(float(np.abs(mean_coef[:, feat_idx]).mean()), 4)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("importance", ascending=False)


# ── PERMUTATION TEST ──────────────────────────────────────────────────────

def run_permutation_test(X, y, groups, real_score, n_permutations, random_seed):
    rng = np.random.default_rng(random_seed)
    subjects = sorted(np.unique(groups))
    scores = np.zeros(n_permutations)

    print(f"\n  Running permutation test ({n_permutations} iterations)...")

    for i in range(n_permutations):
        y_shuf = rng.permutation(y)
        fold_accs = []
        for subject in subjects:
            test_mask, train_mask = groups == subject, groups != subject
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_mask])
            X_te = scaler.transform(X[test_mask])
            clf = LogisticRegression(**LR_KWARGS)
            clf.fit(X_tr, y_shuf[train_mask])
            fold_accs.append(balanced_accuracy_score(y_shuf[test_mask], clf.predict(X_te)))
        scores[i] = np.mean(fold_accs)
        if (i + 1) % 200 == 0:
            print(f"    {i+1}/{n_permutations}  null mean so far: {scores[:i+1].mean():.4f}")

    p_value = float((scores >= real_score).sum()) / n_permutations
    return p_value, scores


# ── REPORT BUILDER ─────────────────────────────────────────────────────────

def build_report(fold_results, all_true, all_pred, coef_df, p_value, perm_scores, output_dir):
    scores = np.array([f["bal_acc"] for f in fold_results])
    mean_acc, std_acc, n_folds = scores.mean(), scores.std(), len(fold_results)

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    cr = classification_report(
        all_true, all_pred, labels=[0, 1, 2],
        target_names=[LABEL_NAMES[i] for i in range(3)], output_dict=True,
    )
    perm_95 = np.percentile(perm_scores, 95)

    sep, dash = "=" * 70, "-" * 70
    lines = [
        sep, "LOSO CLASSIFICATION RESULTS — 10 FEATURES", sep, "",
        "Classifier       : Logistic Regression (softmax, sklearn)",
        f"Features ({len(FEATURE_NAMES):>2})     : {', '.join(FEATURE_NAMES)}",
        "Cross-validation : Leave-One-Subject-Out (LOSO)",
        f"Subjects (folds) : {n_folds}",
        f"Total trials     : {len(all_true)}",
        f"Chance level     : {CHANCE_LEVEL:.4f}  ({CHANCE_LEVEL*100:.1f}%)", "",
    ]

    lines += [
        sep, "PRIMARY RESULT", sep,
        f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)",
        f"  Std across subjects    : {std_acc:.4f}  ({std_acc*100:.2f}%)",
        f"  95% CI (approx)        : [{(mean_acc - 2*std_acc/np.sqrt(n_folds))*100:.2f}%, "
        f"{(mean_acc + 2*std_acc/np.sqrt(n_folds))*100:.2f}%]",
        f"  Above chance by        : {(mean_acc - CHANCE_LEVEL)*100:+.2f} percentage points",
        f"  Permutation p-value    : {p_value:.4f}",
        f"  Null 95th percentile   : {perm_95:.4f}",
        f"  Significant (p<0.05)   : {'YES' if p_value < 0.05 else 'NO'}", "",
    ]

    lines += [dash, "PER-CONDITION ACCURACY", dash,
              f"  {'Condition':<30}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}  {'Support':>9}"]
    for i in range(3):
        name, rec = LABEL_NAMES[i], cr[LABEL_NAMES[i]]
        lines.append(f"  {name:<30}  {rec['precision']:>9.4f}  {rec['recall']:>9.4f}  "
                      f"{rec['f1-score']:>9.4f}  {int(rec['support']):>9}")
    lines.append("")

    lines += [dash, "CONFUSION MATRIX (rows=true, cols=predicted)", dash,
              f"  {'':30}  {'pred_wf':>8}  {'pred_sem':>9}  {'pred_syn':>9}"]
    labels_disp = ["true_wf", "true_sem", "true_syn"]
    for i in range(3):
        lines.append(f"  {labels_disp[i]:<30}  {cm[i,0]:>8}  {cm[i,1]:>9}  {cm[i,2]:>9}")
    lines.append("")

    lines += [dash, "FEATURE IMPORTANCE (mean |coefficient|, scaled data)", dash,
              f"  {'Feature':<22}  {'Importance':>10}  {'Coef_WF':>8}  {'Coef_SEM':>9}  {'Coef_SYN':>9}"]
    for _, row in coef_df.iterrows():
        lines.append(f"  {row['feature']:<22}  {row['importance']:>10.4f}  "
                      f"{row['coef_WEL']:>8.4f}  {row['coef_SEM']:>9.4f}  {row['coef_SYN']:>9.4f}")
    lines.append("")

    lines += [dash, "PERMUTATION TEST", dash,
              f"  Null (n={len(perm_scores)}): mean={perm_scores.mean():.4f} "
              f"std={perm_scores.std():.4f} max={perm_scores.max():.4f} 95pct={perm_95:.4f}",
              f"  Real score : {mean_acc:.4f}", f"  p-value    : {p_value:.4f}", ""]

    lines += [dash, "PER-SUBJECT BALANCED ACCURACY", dash,
              f"  {'Subject':<12}  {'N_test':>6}  {'Bal_Acc':>8}  {'vs_chance':>10}"]
    for f in fold_results:
        diff = f["bal_acc"] - CHANCE_LEVEL
        lines.append(f"  {f['subject']:<12}  {f['n_test']:>6}  {f['bal_acc']:>8.4f}  {diff:>+10.4f}")
    n_above = sum(1 for f in fold_results if f["bal_acc"] > CHANCE_LEVEL)
    best = max(fold_results, key=lambda x: x["bal_acc"])
    worst = min(fold_results, key=lambda x: x["bal_acc"])
    lines += ["", f"  Subjects above chance : {n_above}/{n_folds}",
              f"  Best subject          : {best['subject']}  ({best['bal_acc']:.4f})",
              f"  Worst subject         : {worst['subject']}  ({worst['bal_acc']:.4f})", "", sep]

    report = "\n".join(lines)
    (output_dir / "loso_results.txt").write_text(report, encoding="utf-8")
    return report


# ── SAVE OUTPUTS ──────────────────────────────────────────────────────────

def save_outputs(fold_results, all_true, all_pred, coef_df, perm_scores, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_results).to_csv(output_dir / "loso_per_subject.csv", index=False)

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    pd.DataFrame(
        cm, index=["true_well_formed", "true_sem_impl", "true_syn_inv"],
        columns=["pred_well_formed", "pred_sem_impl", "pred_syn_inv"],
    ).to_csv(output_dir / "confusion_matrix.csv")

    coef_df.to_csv(output_dir / "feature_coefficients.csv", index=False)
    np.save(output_dir / "permutation_scores.npy", perm_scores)

    print(f"  [SAVED] loso_per_subject.csv, confusion_matrix.csv, "
          f"feature_coefficients.csv, permutation_scores.npy, loso_results.txt")


# ── MAIN ──────────────────────────────────────────────────────────────────

def build_args():
    p = argparse.ArgumentParser(description="LOSO classification — 10 ERP features")
    p.add_argument("--features-dir", default=str(FEATURES_DIR))
    p.add_argument("--output-dir", default=str(CLASSIFICATION_DIR))
    p.add_argument("--n-permutations", default=N_PERMUTATIONS, type=int)
    p.add_argument("--no-permutation", action="store_true")
    p.add_argument("--random-seed", default=RANDOM_SEED, type=int)
    return p.parse_args()


def main():
    args = build_args()
    features_dir, output_dir = Path(args.features_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  LOSO CLASSIFICATION — 10 ERP FEATURES")
    print(f"  Features dir : {features_dir}")
    print(f"  Permutations : {'SKIP' if args.no_permutation else args.n_permutations}")

    X, y, groups = load_features(features_dir)
    fold_results, all_true, all_pred, coef_accumulator = run_loso(X, y, groups)

    scores = np.array([f["bal_acc"] for f in fold_results])
    mean_acc, std_acc = scores.mean(), scores.std()

    print(f"\n  LOSO COMPLETE — mean bal. acc: {mean_acc:.4f} ({mean_acc*100:.2f}%)  "
          f"std: {std_acc:.4f}  above chance: {(mean_acc-CHANCE_LEVEL)*100:+.2f}pp")

    coef_df = analyze_coefficients(coef_accumulator)
    print(f"\n  Top features by importance:")
    for _, row in coef_df.head(5).iterrows():
        print(f"    {row['feature']:<22}  importance={row['importance']:.4f}")

    if args.no_permutation:
        print(f"\n  Permutation test skipped.")
        p_value, perm_scores = float("nan"), np.full(10, CHANCE_LEVEL)
    else:
        p_value, perm_scores = run_permutation_test(
            X, y, groups, real_score=mean_acc,
            n_permutations=args.n_permutations, random_seed=args.random_seed,
        )
        print(f"\n  Permutation p-value: {p_value:.4f}  significant: {'YES' if p_value < 0.05 else 'NO'}")

    report = build_report(fold_results, all_true, all_pred, coef_df, p_value, perm_scores, output_dir)
    save_outputs(fold_results, all_true, all_pred, coef_df, perm_scores, output_dir)
    print(f"\n{report}")


if __name__ == "__main__":
    main()