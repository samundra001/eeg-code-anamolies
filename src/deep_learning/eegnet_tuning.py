#!/usr/bin/env python3
"""
1search over LR, augmentation, fine-tuning
settings for EEGNet, then run the final full LOSO with the best config.


LEAKAGE NOTE: hyperparameter search happens on a held-out tuning subset of
subjects, evaluated with a single train/val-style split (not full LOSO) so
the search itself stays cheap. The final LOSO run afterward uses ALL 54
subjects with the chosen config — this means the tuning subjects also
appear as test folds in the final result, which introduces a small
optimism bias since their characteristics influenced the hyperparameter
choice. Use --exclude-tuning-from-final to report LOSO only on the
subjects that were never part of the search, if you want the strictly
clean number for the paper.

Usage: python 14_eegnet_hyperparam_search.py --n-trials 8 --tuning-subjects 10
"""

from __future__ import annotations
import argparse
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── dynamically import 13_eegnet_advanced.py ──────────────────────────────

SCRIPT_13_PATH = Path(__file__).parent / "eegnet.py"
spec = importlib.util.spec_from_file_location("eegnet", SCRIPT_13_PATH)
eegnet_advanced = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eegnet_advanced)

# ── search space ────────────────────────────────────────────────────────
# Each combo overrides these fields on top of 13's defaults.

SEARCH_SPACE = {
    "lr": [1e-3, 5e-4],
    "finetune_lr": [1e-4, 5e-5],
    "do_augment": [True, False],
    "do_finetune": [True, False],
    "finetune_frac": [0.10, 0.20],
    "patience": [15, 25],
}


def sample_configs(n_trials: int, seed: int):
    rng = np.random.default_rng(seed)
    keys = list(SEARCH_SPACE.keys())
    all_combos = list(itertools.product(*SEARCH_SPACE.values()))
    idx = rng.choice(len(all_combos), size=min(n_trials, len(all_combos)), replace=False)
    return [dict(zip(keys, all_combos[i])) for i in idx]


def evaluate_config(config, X_pool, y_pool, groups_pool, X_tune, y_tune, groups_tune, n_epochs, patience_default, device):
    """Train once on the search pool, evaluate on the held-out tuning subjects.
    Not a full LOSO — this is a cheap proxy for ranking configs."""
    import torch
    from sklearn.model_selection import train_test_split

    torch.manual_seed(42)
    n_channels, n_times = X_pool.shape[1], X_pool.shape[2]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_pool, y_pool, test_size=eegnet_advanced.VAL_SIZE, stratify=y_pool, random_state=42,
    )

    model = eegnet_advanced.build_eegnet(n_channels, n_times)
    model, best_val, stopped, train_mean, train_std = eegnet_advanced.train_with_early_stopping(
        model, X_tr, y_tr, X_val, y_val,
        n_epochs=n_epochs, patience=config.get("patience", patience_default),
        lr=config["lr"], batch_size=eegnet_advanced.BATCH_SIZE,
        device=device, augment=config["do_augment"],
    )

    if config["do_finetune"]:
        tune_subjects = sorted(np.unique(groups_tune))
        accs = []
        for subj in tune_subjects:
            mask = groups_tune == subj
            X_subj, y_subj = X_tune[mask], y_tune[mask]
            if len(X_subj) < 10:
                continue
            n_ft = max(4, int(len(X_subj) * config["finetune_frac"]))
            from sklearn.model_selection import train_test_split as tts
            try:
                ft_idx, test_idx = tts(np.arange(len(X_subj)), train_size=n_ft, stratify=y_subj, random_state=42)
            except ValueError:
                ft_idx = np.random.choice(len(X_subj), n_ft, replace=False)
                test_idx = np.setdiff1d(np.arange(len(X_subj)), ft_idx)
            ft_model = eegnet_advanced.finetune_on_subject(
                model, X_subj[ft_idx], y_subj[ft_idx], train_mean, train_std,
                n_epochs=eegnet_advanced.FINETUNE_EPOCHS, lr=config["finetune_lr"], device=device,
            )
            ft_model.eval()
            X_te_n = (X_subj[test_idx] - train_mean) / train_std
            X_te_t = torch.tensor(X_te_n, dtype=torch.float32).to(device)
            with torch.no_grad():
                preds = ft_model(X_te_t).argmax(dim=1).cpu().numpy()
            from sklearn.metrics import balanced_accuracy_score
            accs.append(balanced_accuracy_score(y_subj[test_idx], preds))
        return float(np.mean(accs)) if accs else 0.0
    else:
        model.eval()
        X_te_n = (X_tune - train_mean) / train_std
        X_te_t = torch.tensor(X_te_n, dtype=torch.float32).to(device)
        with torch.no_grad():
            preds = model(X_te_t).argmax(dim=1).cpu().numpy()
        from sklearn.metrics import balanced_accuracy_score
        return balanced_accuracy_score(y_tune, preds)


def main():
    p = argparse.ArgumentParser(description="EEGNet hyperparameter search")
    p.add_argument("--data-dir", default=str(eegnet_advanced.DATA_DIR))
    p.add_argument("--labeled-dir", default=str(eegnet_advanced.LABELED_DIR))
    p.add_argument("--pass-list", default=str(eegnet_advanced.BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--participants-tsv", default=str(eegnet_advanced.DATA_DIR / "participants.tsv"))
    p.add_argument("--output-dir", default=str(eegnet_advanced.OUTPUT_BASE / "eegnet_hparam_search"))
    p.add_argument("--n-trials", default=8, type=int)
    p.add_argument("--tuning-subjects", default=10, type=int)
    p.add_argument("--search-epochs", default=60, type=int, help="Shorter than final run — search is a cheap proxy")
    p.add_argument("--final-epochs", default=150, type=int)
    p.add_argument("--exclude-tuning-from-final", action="store_true")
    p.add_argument("--seed", default=42, type=int)
    args = p.parse_args()

    np.random.seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch {torch.__version__}  device: {device}")

    pass_path = Path(args.pass_list)
    subjects = [l.strip() for l in pass_path.read_text().splitlines() if l.strip() and not l.startswith("#")]

    print(f"\nLoading raw EEG for {len(subjects)} subjects...")
    X_list, y_list, g_list = [], [], []
    for subject in subjects:
        result = eegnet_advanced.load_raw_eeg_subject(subject, Path(args.data_dir), Path(args.labeled_dir))
        if result is None:
            continue
        X_sub, y_sub = result
        X_list.append(X_sub)
        y_list.append(y_sub)
        g_list.extend([subject] * len(X_sub))

    X_all, y_all, groups_all = np.vstack(X_list), np.concatenate(y_list), np.array(g_list)
    print(f"Total: X{X_all.shape}  wf={(y_all==0).sum()}  syn={(y_all==1).sum()}")

    # ── split off tuning subjects, never used for the search's training data ──
    all_subjects = sorted(np.unique(groups_all))
    rng = np.random.default_rng(args.seed)
    tuning_subjects = set(rng.choice(all_subjects, size=args.tuning_subjects, replace=False))
    print(f"\nTuning subjects (held out from search training pool): {sorted(tuning_subjects)}")

    pool_mask = ~np.isin(groups_all, list(tuning_subjects))
    tune_mask = np.isin(groups_all, list(tuning_subjects))
    X_pool, y_pool, groups_pool = X_all[pool_mask], y_all[pool_mask], groups_all[pool_mask]
    X_tune, y_tune, groups_tune = X_all[tune_mask], y_all[tune_mask], groups_all[tune_mask]

    # ── search ──────────────────────────────────────────────────────────────
    configs = sample_configs(args.n_trials, args.seed)
    print(f"\nSearching {len(configs)} configs (search_epochs={args.search_epochs})...\n")

    search_results = []
    for i, config in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {config}")
        acc = evaluate_config(
            config, X_pool, y_pool, groups_pool, X_tune, y_tune, groups_tune,
            n_epochs=args.search_epochs, patience_default=15, device=device,
        )
        print(f"    tuning-set accuracy: {acc:.4f}")
        search_results.append({**config, "tuning_acc": acc})

    search_df = pd.DataFrame(search_results).sort_values("tuning_acc", ascending=False)
    search_df.to_csv(out_dir / "search_results.csv", index=False)
    print(f"\n{search_df.to_string(index=False)}")

    best_config = search_df.iloc[0].to_dict()
    print(f"\nBest config: {best_config}")

    # ── final run ───────────────────────────────────────────────────────────
    if args.exclude_tuning_from_final:
        final_mask = pool_mask
        print(f"\nFinal LOSO restricted to {final_mask.sum()} trials, excluding tuning subjects (clean number).")
    else:
        final_mask = np.ones(len(X_all), dtype=bool)
        print(f"\nFinal LOSO over all {len(all_subjects)} subjects — includes tuning subjects (mild optimism bias, see docstring).")

    X_final, y_final, groups_final = X_all[final_mask], y_all[final_mask], groups_all[final_mask]

    r = eegnet_advanced.run_loso_advanced(
        X_final, y_final, groups_final,
        n_epochs=args.final_epochs, patience=int(best_config["patience"]), device=device,
        do_augment=bool(best_config["do_augment"]), do_finetune=bool(best_config["do_finetune"]),
        finetune_frac=float(best_config["finetune_frac"]),
    )

    sig = eegnet_advanced.binomial_significance(r["all_true"], r["all_pred"])

    print(f"\nFINAL RESULT (best config, {'excluding' if args.exclude_tuning_from_final else 'including'} tuning subjects)")
    print(f"  Mean balanced accuracy : {r['mean_acc']:.4f} ({r['mean_acc']*100:.2f}%)")
    print(f"  Above chance by        : {(r['mean_acc']-0.5)*100:+.2f} pp")
    print(f"  Binomial p-value       : {sig['p_value']:.4g}")

    pd.DataFrame([{"subject": s, "accuracy": round(a, 4)} for s, a in zip(r["subjects"], r["fold_accs"])]).to_csv(
        out_dir / "final_per_subject.csv", index=False
    )
    print(f"\n[SAVED] {out_dir}")


if __name__ == "__main__":
    main()