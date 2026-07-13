#!/usr/bin/env python3
"""
17_classifier_comparison.py — binary LOSO, 5 classifiers, 10 features.

Binary problem: syntactically_invalid vs well_formed (chance=50%).
Confirms whether the ~53% ceiling is signal-driven (classifiers converge)
or classifier-choice-driven (large spread).

Input:  outputs/features_extended/{X_features.npy, y_labels.npy, trial_metadata.csv}
        (same 10-feature file used by 06/07/11 — filtered to binary here)
Output: outputs/classifier_comparison/{classifier_comparison_results.txt,
        classifier_comparison_per_subject.csv}

Usage: python 17_classifier_comparison.py
"""

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────

SCRIPTS_DIR        = Path(__file__).parent.parent
BASE_DIR           = SCRIPTS_DIR.parent
OUTPUT_BASE  = BASE_DIR / "outputs"
FEATURES_DIR = OUTPUT_BASE / "features_extended"
OUT_DIR      = OUTPUT_BASE / "classifier_comparison"

CHANCE = 0.50

# Reference only — verified binary LogReg result from 11_binary_classification.py.
# Not used in any computation below.
PREV_BEST = 0.5342

# ── CLASSIFIERS ───────────────────────────────────────────────────────────

CLASSIFIERS = {
    "LogReg (baseline)": LogisticRegression(
        max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=42,
    ),
    "Linear SVM": SVC(kernel="linear", class_weight="balanced", random_state=42),
    "RBF SVM": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42,
    ),
}


# ── LOSO RUNNER ───────────────────────────────────────────────────────────
# Scaler fit on training folds only, refit every fold — no leakage.

def run_loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray, clf) -> dict:
    subjects = sorted(np.unique(groups))
    fold_accs, all_true, all_pred = [], [], []

    for subject in subjects:
        test_mask, train_mask = groups == subject, groups != subject

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_mask])
        X_test = scaler.transform(X[test_mask])

        clf.fit(X_train, y[train_mask])
        preds = clf.predict(X_test)

        fold_accs.append(balanced_accuracy_score(y[test_mask], preds))
        all_true.extend(y[test_mask].tolist())
        all_pred.extend(preds.tolist())

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0

    return {
        "mean_acc": float(np.mean(fold_accs)),
        "std_acc": float(np.std(fold_accs)),
        "recall_wf": recall_wf,
        "recall_syn": recall_syn,
        "n_above": sum(a > CHANCE for a in fold_accs),
        "n_subjects": len(subjects),
        "fold_accs": fold_accs,
        "subjects": subjects,
    }


# ── DATA LOADER ───────────────────────────────────────────────────────────

def load_binary_data():
    x_path, y_path, meta_path = (
        FEATURES_DIR / "X_features.npy",
        FEATURES_DIR / "y_labels.npy",
        FEATURES_DIR / "trial_metadata.csv",
    )
    for p in [x_path, y_path, meta_path]:
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run 06_feature_extraction_extended.py first.")

    X, y, meta = np.load(x_path), np.load(y_path), pd.read_csv(meta_path)

    mask = (y == 0) | (y == 2)
    X, y, meta = X[mask], y[mask], meta[mask].reset_index(drop=True)
    groups = meta["subject"].values
    y = np.where(y == 2, 1, 0).astype(np.int32)

    return X, y, groups


# ── MAIN ──────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups = load_binary_data()

    print(f"\n{'='*65}")
    print(f"  CLASSIFIER COMPARISON — BINARY LOSO")
    print(f"{'='*65}")
    print(f"  Features  : {X.shape[1]}")
    print(f"  Trials    : {len(X)}  (wf={(y==0).sum()}  syn={(y==1).sum()})")
    print(f"  Subjects  : {len(np.unique(groups))}")
    print(f"  Chance    : 50.00%")
    print(f"  Reference : {PREV_BEST*100:.2f}% (LogReg, 11_binary_classification.py)")
    print(f"{'='*65}\n")

    results = {}
    per_subject_rows = []

    for clf_name, clf in CLASSIFIERS.items():
        print(f"  Running {clf_name}...", end=" ", flush=True)
        r = run_loso(X, y, groups, clf)
        results[clf_name] = r
        print(f"acc={r['mean_acc']:.4f} ({r['mean_acc']*100:.2f}%)  "
              f"wf={r['recall_wf']*100:.1f}%  syn={r['recall_syn']*100:.1f}%")

        for subj, acc in zip(r["subjects"], r["fold_accs"]):
            per_subject_rows.append({
                "classifier": clf_name, "subject": subj,
                "accuracy": round(acc, 4), "vs_chance": round(acc - CHANCE, 4),
            })

    # ── REPORT ────────────────────────────────────────────────────────────

    sep, dash = "=" * 65, "-" * 65
    lines = [
        sep, "CLASSIFIER COMPARISON — BINARY LOSO RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        f"Features: {X.shape[1]} ERP interval features (from 06_feature_extraction_extended.py)",
        sep, "",
        f"  {'Classifier':<22}  {'Accuracy':>10}  {'vs_chance':>10}  "
        f"{'WF_rec':>7}  {'SYN_rec':>8}  {'Subj>ch':>8}",
    ]

    best_acc = max(r["mean_acc"] for r in results.values())
    for name, r in results.items():
        marker = " *" if r["mean_acc"] == best_acc else ""
        lines.append(
            f"  {name:<22}  {r['mean_acc']*100:>9.2f}%  {(r['mean_acc']-CHANCE)*100:>+9.2f}pp  "
            f"{r['recall_wf']*100:>6.1f}%  {r['recall_syn']*100:>7.1f}%  "
            f"{r['n_above']:>3}/{r['n_subjects']}{marker}"
        )

    accs = [r["mean_acc"] for r in results.values()]
    spread = max(accs) - min(accs)
    best_name = max(results, key=lambda k: results[k]["mean_acc"])
    worst_name = min(results, key=lambda k: results[k]["mean_acc"])

    lines += [
        "", dash, "INTERPRETATION", dash, "",
        f"  Spread across classifiers : {spread*100:.2f} pp",
        f"  Best  : {best_name:<22} {results[best_name]['mean_acc']*100:.2f}%",
        f"  Worst : {worst_name:<22} {results[worst_name]['mean_acc']*100:.2f}%",
        "",
    ]

    if spread < 0.03:
        interp = ("All classifiers converge within 3 pp — the accuracy ceiling "
                   "reflects signal strength rather than classifier choice.")
    elif spread < 0.05:
        interp = ("Classifiers vary by less than 5 pp — the ceiling is predominantly "
                   "signal-driven; non-linear gains don't justify added complexity.")
    else:
        interp = "Meaningful spread across classifiers — model choice matters here."

    lines += [f"  {interp}", "", sep]

    report = "\n".join(lines)
    print(f"\n{report}")

    (OUT_DIR / "classifier_comparison_results.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(per_subject_rows).to_csv(OUT_DIR / "classifier_comparison_per_subject.csv", index=False)

    print(f"\n  [SAVED] classifier_comparison_results.txt")
    print(f"  [SAVED] classifier_comparison_per_subject.csv")


if __name__ == "__main__":
    main()