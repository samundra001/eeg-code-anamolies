import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

BASE_DIR     = Path("/project/srnepal/eeg-code-anamolies")
FEATURES_DIR = BASE_DIR / "outputs" / "features_extended"
OUTPUT_DIR   = BASE_DIR / "outputs" / "classification_binary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_PERMUTATIONS = 1000
RANDOM_SEED    = 42

LR_KWARGS = dict(
    max_iter=2000, class_weight="balanced",
    solver="lbfgs", random_state=RANDOM_SEED,
)

# ── load and filter to binary (well_formed vs syntactic) ────────────────
X    = np.load(FEATURES_DIR / "X_features.npy")
y    = np.load(FEATURES_DIR / "y_labels.npy")
meta = pd.read_csv(FEATURES_DIR / "trial_metadata.csv")

mask   = (y == 0) | (y == 2)
X      = X[mask]
y      = y[mask]
meta   = meta[mask].reset_index(drop=True)
groups = meta["subject"].values
y      = np.where(y == 2, 1, 0).astype(np.int32)

print(f"X shape: {X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

subjects = sorted(np.unique(groups))


def run_loso(X, y, groups):
    fold_accs, all_true, all_pred = [], [], []
    for subj in subjects:
        test, train = groups == subj, groups != subj
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[train])
        Xte = sc.transform(X[test])
        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(Xtr, y[train])
        preds = clf.predict(Xte)
        fold_accs.append(balanced_accuracy_score(y[test], preds))
        all_true.extend(y[test].tolist())
        all_pred.extend(preds.tolist())
    return np.array(fold_accs), np.array(all_true), np.array(all_pred)


# ── real run ──────────────────────────────────────────────────────────
fold_accs, all_true, all_pred = run_loso(X, y, groups)
mean_acc = fold_accs.mean()
std_acc  = fold_accs.std()
cm = confusion_matrix(all_true, all_pred, labels=[0, 1])

print(f"\nBinary LOSO — 10 features:")
print(f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)")
print(f"  Std across subjects    : {std_acc:.4f}")
print(f"  Above chance by        : {(mean_acc-0.5)*100:+.2f} pp")
print(f"  Recall well_formed     : {cm[0,0]/cm[0].sum()*100:.1f}%")
print(f"  Recall syntactic       : {cm[1,1]/cm[1].sum()*100:.1f}%")

# ── permutation test ──────────────────────────────────────────────────
rng = np.random.default_rng(RANDOM_SEED)
perm_scores = np.zeros(N_PERMUTATIONS)

print(f"\nRunning permutation test ({N_PERMUTATIONS} iterations)...")
for i in range(N_PERMUTATIONS):
    y_shuf = rng.permutation(y)
    accs, _, _ = run_loso(X, y_shuf, groups)
    perm_scores[i] = accs.mean()
    if (i + 1) % 200 == 0:
        print(f"  {i+1}/{N_PERMUTATIONS}  null mean so far: {perm_scores[:i+1].mean():.4f}")

p_value = float((perm_scores >= mean_acc).sum()) / N_PERMUTATIONS
perm_95 = np.percentile(perm_scores, 95)

print(f"\nPermutation test:")
print(f"  Null mean   : {perm_scores.mean():.4f}")
print(f"  Null std    : {perm_scores.std():.4f}")
print(f"  Null 95th pct: {perm_95:.4f}")
print(f"  Real score  : {mean_acc:.4f}")
print(f"  p-value     : {p_value:.4f}")
print(f"  Significant (p<0.05) : {'YES' if p_value < 0.05 else 'NO'}")

# ── save ──────────────────────────────────────────────────────────────
pd.DataFrame({"subject": subjects, "bal_acc": fold_accs}).to_csv(
    OUTPUT_DIR / "binary_loso_per_subject.csv", index=False
)
pd.DataFrame(
    cm, index=["true_wf", "true_syn"], columns=["pred_wf", "pred_syn"]
).to_csv(OUTPUT_DIR / "binary_confusion_matrix.csv")
np.save(OUTPUT_DIR / "binary_permutation_scores.npy", perm_scores)

with open(OUTPUT_DIR / "binary_loso_results.txt", "w") as f:
    f.write(f"Binary LOSO — 10 features (well_formed vs syntactic)\n")
    f.write(f"Mean balanced accuracy : {mean_acc:.4f} ({mean_acc*100:.2f}%)\n")
    f.write(f"Std across subjects    : {std_acc:.4f}\n")
    f.write(f"Above chance by        : {(mean_acc-0.5)*100:+.2f} pp\n")
    f.write(f"Permutation p-value    : {p_value:.4f}\n")
    f.write(f"Null mean/std/95pct    : {perm_scores.mean():.4f} / {perm_scores.std():.4f} / {perm_95:.4f}\n")
    f.write(f"Confusion matrix:\n{cm}\n")

print(f"\n[SAVED] {OUTPUT_DIR}")