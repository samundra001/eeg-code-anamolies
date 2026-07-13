#!/usr/bin/env python3
"""

Expertise labels load from participants.tsv at runtime (see load_expertise_map) —
check the printed Expert/Novice counts against the manuscript's 31/23 split.

Significance: a binomial test runs by default (fast, no retraining). A reduced
permutation test is available via --n-permutations but is expensive (each
iteration is a full LOSO retrain) and is a secondary check, not equivalent to
the 1000-shuffle test used for the linear models.

Usage: pythoneegnet.py [--no-finetune] [--no-augment] [--epochs N --patience N] [--n-permutations N]
Requires: pip install torch numpy pandas scikit-learn mne scipy
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────

SCRIPTS_DIR = Path(__file__).parent.parent
BASE_DIR    = SCRIPTS_DIR.parent
DATA_DIR    = BASE_DIR / "data"
OUTPUT_BASE = BASE_DIR / "outputs"
LABELED_DIR = OUTPUT_BASE / "labeled"
BATCH_DIR   = OUTPUT_BASE / "batch"
OUT_DIR     = OUTPUT_BASE / "eegnet_advanced"

# ── SETTINGS ──────────────────────────────────────────────────────────────

TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)

BINARY_CONDITIONS = ["well_formed", "syntactically_invalid"]
BINARY_LABEL_MAP  = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE = 0.50

N_EPOCHS        = 150
PATIENCE        = 20
BATCH_SIZE      = 32
LR              = 1e-3
FINETUNE_LR     = 1e-4
FINETUNE_EPOCHS = 15
VAL_SIZE        = 0.15
N_AUG_COPIES    = 2
RANDOM_SEED     = 42

# Expertise labels are loaded at runtime from participants.tsv (see
# load_expertise_map below) — no hardcoded mapping. The manuscript claims
# labels come from that file; loading it directly is how we keep that true.
EXPERTISE_SCORE_THRESHOLD = 75.0  # >= this on the Python knowledge test = Expert, per manuscript §2.1


# ── RAW EEG LOADER (ALL CHANNELS) ────────────────────────────────────────

def load_raw_eeg_subject(subject: str, data_dir: Path, labeled_dir: Path):
    import mne
    mne.set_log_level("ERROR")

    eeg_dir = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
    if not set_files:
        return None

    csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not csv_path.exists():
        return None

    try:
        epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
        eeg = epochs.get_data() * 1e6

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(BINARY_CONDITIONS)].reset_index(drop=True)

        X_rows, y_rows = [], []
        for _, row in df.iterrows():
            idx = int(row["epoch2_id"])
            if idx >= eeg.shape[0]:
                continue
            X_rows.append(eeg[idx])
            y_rows.append(BINARY_LABEL_MAP[row["condition"]])

        if len(X_rows) == 0:
            return None

        return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int64)

    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


# ── EXPERTISE LOADER (from participants.tsv, not hardcoded) ──────────────

def load_expertise_map(participants_tsv: Path) -> dict:
    """
    Load Expert/Novice labels from the deposited participants.tsv.
    Tries, in order: an explicit Expert/Novice column; a score/accuracy
    column thresholded at EXPERTISE_SCORE_THRESHOLD. Prints what it found
    so the mapping can be spot-checked against a few known subjects.
    """
    if not participants_tsv.exists():
        raise FileNotFoundError(
            f"{participants_tsv} not found — pass --participants-tsv explicitly."
        )

    df = pd.read_csv(participants_tsv, sep="\t")

    id_col = next((c for c in df.columns if c.lower() in ("participant_id", "subject", "subject_id")), df.columns[0])

    label_col = next((c for c in df.columns if "expertise" in c.lower() or c.lower() in ("group", "level", "experience")), None)
    score_col = next((c for c in df.columns if "score" in c.lower() or "accuracy" in c.lower() or "knowledge" in c.lower()), None)

    if label_col is not None:
        print(f"    Using column '{label_col}' directly as Expert/Novice label.")
        expertise = {
            str(row[id_col]): str(row[label_col]).strip().capitalize()
            for _, row in df.iterrows()
        }
    elif score_col is not None:
        print(f"    No explicit label column — thresholding '{score_col}' at {EXPERTISE_SCORE_THRESHOLD}.")
        expertise = {
            str(row[id_col]): ("Expert" if float(row[score_col]) >= EXPERTISE_SCORE_THRESHOLD else "Novice")
            for _, row in df.iterrows()
        }
    else:
        raise ValueError(
            f"Could not find an expertise or score column in {participants_tsv}. "
            f"Columns present: {list(df.columns)}. Update load_expertise_map's "
            f"column-name candidates to match, or pass labels manually."
        )

    # normalize subject id format to match "sub-XXX" used elsewhere in the pipeline
    normalized = {}
    for k, v in expertise.items():
        key = k if k.startswith("sub-") else f"sub-{k.lstrip('sub-').zfill(3)}"
        normalized[key] = v

    n_expert = sum(1 for v in normalized.values() if v == "Expert")
    n_novice = sum(1 for v in normalized.values() if v == "Novice")
    print(f"    Loaded {len(normalized)} subjects: {n_expert} Expert, {n_novice} Novice "
          f"(manuscript reports 31 Expert, 23 Novice for the 54-subject re-analysis — verify this matches)")

    return normalized



# Gaussian noise, time shift, mixup (same-class). Seeded via np.random.seed in main().

def augment_data(X: np.ndarray, y: np.ndarray, n_copies: int = N_AUG_COPIES):
    X_aug_list, y_aug_list = [X], [y]
    signal_std = X.std()

    for _ in range(n_copies):
        noise = np.random.randn(*X.shape).astype(np.float32) * signal_std * 0.1
        X_aug_list.append(X + noise)
        y_aug_list.append(y)

        shift = np.random.randint(-3, 4)
        if shift > 0:
            X_shifted = np.concatenate([
                np.zeros((X.shape[0], X.shape[1], shift), dtype=np.float32),
                X[:, :, :-shift]
            ], axis=2)
        elif shift < 0:
            X_shifted = np.concatenate([
                X[:, :, -shift:],
                np.zeros((X.shape[0], X.shape[1], -shift), dtype=np.float32)
            ], axis=2)
        else:
            X_shifted = X.copy()
        X_aug_list.append(X_shifted)
        y_aug_list.append(y)

        alpha = 0.2
        lam = np.random.beta(alpha, alpha)
        idx = np.random.permutation(len(X))
        same_class = (y == y[idx])
        X_mix = np.where(
            same_class[:, None, None], lam * X + (1 - lam) * X[idx], X
        ).astype(np.float32)
        X_aug_list.append(X_mix)
        y_aug_list.append(y)

    X_out = np.concatenate(X_aug_list, axis=0)
    y_out = np.concatenate(y_aug_list, axis=0)
    perm = np.random.permutation(len(X_out))
    return X_out[perm], y_out[perm]


# ── EEGNET MODEL ──────────────────────────────────────────────────────────

def build_eegnet(n_channels: int, n_times: int, n_classes: int = 2):
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1, D = 8, 2
            F2 = F1 * D
            kern_len = n_times // 2

            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, kern_len), padding=(0, kern_len // 2), bias=False),
                nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F2, (n_channels, 1), groups=F1, bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(0.5),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False),
                nn.Conv2d(F2, F2, (1, 1), bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 8)),
                nn.Dropout(0.5),
            )

            dummy = torch.zeros(1, 1, n_channels, n_times)
            out = self.block2(self.block1(dummy))
            self._flat = int(np.prod(out.shape[1:]))
            self.classifier = nn.Linear(self._flat, n_classes)

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.block1(x)
            x = self.block2(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    return EEGNet()


# ── TRAINING WITH EARLY STOPPING ─────────────────────────────────────────
# Returns the exact train_mean/train_std used — callers must reuse these,
# not recompute from a fresh augmentation call (that was the bug).

def train_with_early_stopping(
    model, X_train, y_train, X_val, y_val,
    n_epochs, patience, lr, batch_size, device, augment=True,
):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    crit = nn.CrossEntropyLoss()

    if augment:
        X_tr_aug, y_tr_aug = augment_data(X_train, y_train, N_AUG_COPIES)
    else:
        X_tr_aug, y_tr_aug = X_train, y_train

    train_mean = X_tr_aug.mean(axis=0, keepdims=True)
    train_std = X_tr_aug.std(axis=0, keepdims=True) + 1e-8

    X_tr_n = (X_tr_aug - train_mean) / train_std
    X_val_n = (X_val - train_mean) / train_std

    X_t = torch.tensor(X_tr_n, dtype=torch.float32)
    y_t = torch.tensor(y_tr_aug, dtype=torch.long)
    dl = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True, drop_last=True)

    X_val_t = torch.tensor(X_val_n, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epoch_stopped = n_epochs

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_val_t).argmax(dim=1).cpu().numpy()
        val_acc = balanced_accuracy_score(y_val, preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            epoch_stopped = epoch + 1
            break

    model.load_state_dict(best_state)
    return model, best_val_acc, epoch_stopped, train_mean, train_std


# ── FINE-TUNE ON TEST SUBJECT ─────────────────────────────────────────────

def finetune_on_subject(model, X_finetune, y_finetune, train_mean, train_std, n_epochs, lr, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = copy.deepcopy(model).to(device)

    for param in model.block1.parameters():
        param.requires_grad = False

    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    X_ft_n = (X_finetune - train_mean) / train_std
    X_t = torch.tensor(X_ft_n, dtype=torch.float32)
    y_t = torch.tensor(y_finetune, dtype=torch.long)
    dl = DataLoader(TensorDataset(X_t, y_t), batch_size=min(16, len(X_t)), shuffle=True)

    model.train()
    for _ in range(n_epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    for param in model.parameters():
        param.requires_grad = True

    return model


# ── LOSO WITH PRETRAIN + FINETUNE ─────────────────────────────────────────

def run_loso_advanced(X, y, groups, n_epochs, patience, device, do_augment=True, do_finetune=True, finetune_frac=0.10):
    import torch

    subjects = sorted(np.unique(groups))
    n_channels, n_times = X.shape[1], X.shape[2]

    fold_accs, all_true, all_pred = [], [], []

    print(f"\n  Augmentation  : {'yes' if do_augment else 'no'}")
    print(f"  Fine-tuning   : {'yes, ' + str(int(finetune_frac*100)) + '% of test subject' if do_finetune else 'no'}")
    print(f"  Max epochs    : {n_epochs}  patience={patience}")
    print(f"  Channels      : {n_channels}  Timepoints: {n_times}")
    print(f"\n  Running LOSO ({len(subjects)} subjects)...\n")

    for i, subject in enumerate(subjects, 1):
        test_mask, train_mask = groups == subject, groups != subject
        X_train_all, y_train_all = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train_all, y_train_all, test_size=VAL_SIZE,
                stratify=y_train_all, random_state=RANDOM_SEED,
            )
        except ValueError:
            X_tr, X_val = X_train_all, X_train_all[:10]
            y_tr, y_val = y_train_all, y_train_all[:10]

        torch.manual_seed(RANDOM_SEED)
        model = build_eegnet(n_channels, n_times)

        model, best_val, stopped, train_mean, train_std = train_with_early_stopping(
            model, X_tr, y_tr, X_val, y_val,
            n_epochs=n_epochs, patience=patience,
            lr=LR, batch_size=BATCH_SIZE, device=device, augment=do_augment,
        )

        if do_finetune and len(X_test) >= 10:
            n_ft = max(4, int(len(X_test) * finetune_frac))
            try:
                ft_idx, test_idx = train_test_split(
                    np.arange(len(X_test)), train_size=n_ft,
                    stratify=y_test, random_state=RANDOM_SEED,
                )
            except ValueError:
                ft_idx = np.random.choice(len(X_test), n_ft, replace=False)
                test_idx = np.setdiff1d(np.arange(len(X_test)), ft_idx)

            if len(test_idx) == 0:
                test_idx = np.arange(len(X_test))

            X_ft, y_ft = X_test[ft_idx], y_test[ft_idx]
            X_te, y_te = X_test[test_idx], y_test[test_idx]

            model = finetune_on_subject(
                model, X_ft, y_ft, train_mean, train_std,
                n_epochs=FINETUNE_EPOCHS, lr=FINETUNE_LR, device=device,
            )
        else:
            X_te, y_te = X_test, y_test

        import torch as _t
        model.eval()
        X_te_n = (X_te - train_mean) / train_std
        X_te_t = _t.tensor(X_te_n, dtype=_t.float32).to(device)
        with _t.no_grad():
            preds = model(X_te_t).argmax(dim=1).cpu().numpy()

        acc = balanced_accuracy_score(y_te, preds)
        fold_accs.append(acc)
        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        if i % 5 == 0 or i == len(subjects):
            print(f"  [{i:>2}/{len(subjects)}] {subject}  acc={acc:.4f}  val={best_val:.4f}  "
                  f"stopped@{stopped}  mean={np.mean(fold_accs):.4f}")

    mean_acc, std_acc = float(np.mean(fold_accs)), float(np.std(fold_accs))
    cm = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above = sum(a > CHANCE for a in fold_accs)

    return {
        "mean_acc": mean_acc, "std_acc": std_acc,
        "n_subjects": len(subjects), "n_trials": len(all_true), "n_above": n_above,
        "recall_wf": recall_wf, "recall_syn": recall_syn,
        "fold_accs": fold_accs, "subjects": subjects,
        "all_true": all_true, "all_pred": all_pred,
    }


# ── SIGNIFICANCE TESTS ─────────────────────────────────────────────────────
# Full 1000-shuffle permutation testing (as used for the linear models) would
# mean 1000x full LOSO retraining of EEGNet — not feasible. Two alternatives:
#   1. Binomial test — instant, uses predictions already collected. This is
#      what's reported by default.
#   2. Reduced permutation test — optional, still expensive (n_permutations
#      full LOSO retrains). Off by default; enable with --n-permutations > 0.

def binomial_significance(all_true, all_pred) -> dict:
    correct = int(np.sum(np.array(all_true) == np.array(all_pred)))
    n = len(all_true)
    result = binomtest(correct, n, p=0.5, alternative="greater")
    return {"n_correct": correct, "n_total": n, "raw_accuracy": correct / n, "p_value": result.pvalue}


def run_reduced_permutation(X, y, groups, real_score, n_permutations, n_epochs, patience, device, do_augment, do_finetune, finetune_frac, seed):
    """Same LOSO+finetune pipeline, run on shuffled labels. Expensive — see module docstring."""
    rng = np.random.default_rng(seed)
    scores = np.zeros(n_permutations)
    print(f"\n  Running reduced permutation test ({n_permutations} iterations — "
          f"each is a full LOSO retrain, this will take a while)...")
    for i in range(n_permutations):
        y_shuf = rng.permutation(y)
        r = run_loso_advanced(
            X, y_shuf, groups, n_epochs=n_epochs, patience=patience, device=device,
            do_augment=do_augment, do_finetune=do_finetune, finetune_frac=finetune_frac,
        )
        scores[i] = r["mean_acc"]
        print(f"    [{i+1}/{n_permutations}] null acc={scores[i]:.4f}")
    p_value = float((scores >= real_score).sum()) / n_permutations
    return p_value, scores




def build_report(r: dict, args, sig: dict, perm_p=None, perm_scores=None) -> str:
    sep, dash = "=" * 70, "-" * 70
    lines = [
        sep, "ADVANCED EEGNET RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        sep, "",
        f"  Channels      : 34 (all available)",
        f"  Augmentation  : {'yes' if args.augment else 'no'}",
        f"  Early stopping: patience={args.patience}  max_epochs={args.epochs}",
        f"  Fine-tuning   : {'yes, 10% of test subject' if args.finetune else 'no'}",
        "",
        dash, "RESULTS", dash,
        f"  Mean balanced accuracy : {r['mean_acc']:.4f}  ({r['mean_acc']*100:.2f}%)",
        f"  Std across subjects    : {r['std_acc']:.4f}",
        f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp",
        f"  Subjects > chance      : {r['n_above']}/{r['n_subjects']}",
        f"  Recall well_formed     : {r['recall_wf']*100:.1f}%",
        f"  Recall syntactic       : {r['recall_syn']*100:.1f}%",
        "",
        dash, "SIGNIFICANCE", dash,
        f"  Binomial test (raw accuracy vs chance, one-sided):",
        f"    {sig['n_correct']}/{sig['n_total']} correct ({sig['raw_accuracy']*100:.2f}%)  p={sig['p_value']:.4g}",
    ]
    if perm_p is not None:
        lines += [
            f"  Reduced permutation test (n={len(perm_scores)}, full LOSO retrain per shuffle):",
            f"    null mean={perm_scores.mean():.4f}  std={perm_scores.std():.4f}  p={perm_p:.4g}",
            f"    NOTE: n={len(perm_scores)} is far below the 1000 used for the linear models — treat as a secondary check, not the primary significance claim.",
        ]
    else:
        lines += ["  Reduced permutation test: not run (--n-permutations 0). Binomial test above is the only significance evidence for this result."]
    lines += ["", sep]
    return "\n".join(lines)


# ── MAIN ──────────────────────────────────────────────────────────────────

def build_args():
    p = argparse.ArgumentParser(description="Advanced EEGNet — 34ch + augmentation + early stop + finetune")
    p.add_argument("--epochs", default=N_EPOCHS, type=int)
    p.add_argument("--patience", default=PATIENCE, type=int)
    p.add_argument("--no-augment", dest="augment", action="store_false", default=True)
    p.add_argument("--no-finetune", dest="finetune", action="store_false", default=True)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list", default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir", default=str(OUT_DIR))
    p.add_argument("--participants-tsv", default=str(DATA_DIR / "participants.tsv"))
    p.add_argument("--n-permutations", default=0, type=int,
                   help="Reduced permutation test count. 0 (default) skips it — each iteration is a full LOSO retrain.")
    p.add_argument("--seed", default=RANDOM_SEED, type=int)
    return p.parse_args()


def main():
    args = build_args()
    data_dir, labeled_dir = Path(args.data_dir), Path(args.labeled_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)

    try:
        import torch
        torch.manual_seed(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  PyTorch {torch.__version__}  |  device: {device}")
        if device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("\n  ERROR: PyTorch not installed. Run: pip install torch --break-system-packages")
        sys.exit(1)

    print(f"\n{'='*70}\n  ADVANCED EEGNET — 34 CHANNELS + AUGMENTATION + FINETUNE\n{'='*70}")

    print(f"\n  Loading expertise labels from {args.participants_tsv} ...")
    try:
        expertise_map = load_expertise_map(Path(args.participants_tsv))
    except (FileNotFoundError, ValueError) as e:
        print(f"  ERROR: {e}")
        print(f"  Expertise labels are required for the per-subject CSV — fix the path or the loader before continuing.")
        sys.exit(1)

    pass_path = Path(args.pass_list)
    subjects = [l.strip() for l in pass_path.read_text().splitlines() if l.strip() and not l.startswith("#")]

    print(f"\n  Loading raw EEG (all channels)...")
    X_list, y_list, g_list = [], [], []
    for i, subject in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subject}...", end=" ", flush=True)
        result = load_raw_eeg_subject(subject, data_dir, labeled_dir)
        if result is None:
            print("SKIP")
            continue
        X_sub, y_sub = result
        X_list.append(X_sub)
        y_list.append(y_sub)
        g_list.extend([subject] * len(X_sub))
        print(f"OK  {X_sub.shape}")

    if not X_list:
        print("ERROR: no subjects loaded")
        sys.exit(1)

    X, y, groups = np.vstack(X_list), np.concatenate(y_list), np.array(g_list)
    print(f"\n  Total: X{X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

    r = run_loso_advanced(
        X, y, groups, n_epochs=args.epochs, patience=args.patience,
        device=device, do_augment=args.augment, do_finetune=args.finetune,
    )

    print(f"\n{'='*70}\n  FINAL RESULT\n{'='*70}")
    print(f"  Mean balanced accuracy : {r['mean_acc']:.4f}  ({r['mean_acc']*100:.2f}%)")
    print(f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp")
    print(f"  Recall wf / syn        : {r['recall_wf']*100:.1f}% / {r['recall_syn']*100:.1f}%")

    sig = binomial_significance(r["all_true"], r["all_pred"])
    print(f"\n  Binomial test vs chance: {sig['n_correct']}/{sig['n_total']} correct, p={sig['p_value']:.4g}")

    perm_p, perm_scores = None, None
    if args.n_permutations > 0:
        perm_p, perm_scores = run_reduced_permutation(
            X, y, groups, real_score=r["mean_acc"], n_permutations=args.n_permutations,
            n_epochs=args.epochs, patience=args.patience, device=device,
            do_augment=args.augment, do_finetune=args.finetune, finetune_frac=0.10, seed=args.seed,
        )
        print(f"  Reduced permutation p-value: {perm_p:.4g}")

    report = build_report(r, args, sig, perm_p, perm_scores)
    print(f"\n{report}")
    (out_dir / "eegnet_advanced_results.txt").write_text(report, encoding="utf-8")

    rows = [
        {"subject": s, "accuracy": round(a, 4), "vs_chance": round(a - CHANCE, 4),
         "expertise": expertise_map.get(s, "unknown")}
        for s, a in zip(r["subjects"], r["fold_accs"])
    ]
    pd.DataFrame(rows).to_csv(out_dir / "eegnet_advanced_per_subject.csv", index=False)

    print(f"  [SAVED] eegnet_advanced_results.txt")
    print(f"  [SAVED] eegnet_advanced_per_subject.csv")


if __name__ == "__main__":
    main()