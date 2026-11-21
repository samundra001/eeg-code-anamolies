#!/usr/bin/env python3
"""
lan_window_and_reference_robustness.py

Completes the systematic LAN robustness check by testing two remaining
variations not yet covered:

  1. TIME WINDOW SWEEP: recomputes the paired t-test (syntactic vs
     well-formed, Fz/FC1/FC2/Cz) across 5 window variants around the
     original 300-500ms window, to confirm the effect is not fragile
     to the exact window boundaries chosen.

  2. FORMAL AVERAGE-REFERENCE TEST: applies average reference, then
     runs an actual paired t-test on the LAN window (not just
     descriptive means as done previously), giving a real p-value for
     whether the LAN effect survives average referencing.

Together with the already-completed electrode-set (Fz/Cz/Pz),
preprocessing-pipeline (Script 23), and artifact-strictness (n=48)
checks, this completes the systematic LAN robustness section.

OUTPUT:
  outputs/robustness/lan_window_sweep_report.txt
  outputs/robustness/lan_window_sweep_data.csv
  outputs/robustness/lan_avgref_report.txt

USAGE:
  python lan_window_and_reference_robustness.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR    = Path("/project/srnepal/eeg-code-anamolies")
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
BATCH_DIR   = BASE_DIR / "outputs" / "batch"
OUT_DIR     = BASE_DIR / "outputs" / "robustness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)
NON_EEG    = ["LIO", "ROC"]

LAN_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
KEEP_CONDITIONS = ["well_formed", "syntactically_invalid"]

WINDOW_VARIANTS = [
    (0.250, 0.450, "250-450ms"),
    (0.275, 0.475, "275-475ms"),
    (0.300, 0.500, "300-500ms (original)"),
    (0.325, 0.525, "325-525ms"),
    (0.350, 0.550, "350-550ms"),
]


def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


def load_subject_erp(subject, apply_avg_ref=False):
    import mne
    mne.set_log_level("ERROR")

    eeg_dir   = DATA_DIR / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
    csv_path  = LABELED_DIR / f"{subject}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        return None

    epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)

    if apply_avg_ref:
        drop = [c for c in NON_EEG if c in epochs.ch_names]
        if drop:
            epochs.drop_channels(drop)
        epochs.set_eeg_reference("average", projection=False, verbose=False)

    epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
    epochs.apply_baseline(baseline=BASELINE, verbose=False)
    eeg   = epochs.get_data() * 1e6
    times = epochs.times

    ch_names = epochs.ch_names
    lan_ch   = resolve_channels(ch_names, LAN_CHANNELS)
    lan_idx  = [ch_names.index(c) for c in lan_ch]

    df = pd.read_csv(csv_path)
    df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

    wf_idx  = df[df["condition"] == "well_formed"]["epoch2_id"].values.astype(int)
    syn_idx = df[df["condition"] == "syntactically_invalid"]["epoch2_id"].values.astype(int)
    wf_idx  = wf_idx[wf_idx < eeg.shape[0]]
    syn_idx = syn_idx[syn_idx < eeg.shape[0]]
    if len(wf_idx) == 0 or len(syn_idx) == 0:
        return None

    wf_erp  = eeg[wf_idx].mean(axis=0)
    syn_erp = eeg[syn_idx].mean(axis=0)

    return wf_erp, syn_erp, times, lan_idx


def run_paired_test(wf_vals, syn_vals):
    wf  = np.array(wf_vals)
    syn = np.array(syn_vals)
    n = len(wf)
    diff = syn - wf
    t_stat, p_val = stats.ttest_rel(syn, wf)
    d = cohens_d(syn, wf)
    ci = stats.t.interval(0.95, df=n-1, loc=diff.mean(), scale=stats.sem(diff))
    return {"n": n, "diff": diff.mean(), "t": t_stat, "p": p_val,
            "d": d, "ci_low": ci[0], "ci_high": ci[1]}


def main():
    pass_path = BATCH_DIR / "pass_subjects.txt"
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]

    print(f"\n{'='*70}\n  PART 1: TIME WINDOW SWEEP\n{'='*70}")
    print(f"  Testing {len(WINDOW_VARIANTS)} window variants across "
          f"{len(subjects)} subjects\n")

    subject_data = {}
    for i, sub in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {sub} ...", end=" ", flush=True)
        result = load_subject_erp(sub, apply_avg_ref=False)
        if result is None:
            print("SKIP")
            continue
        subject_data[sub] = result
        print("OK")

    print(f"\n  Loaded {len(subject_data)} subjects. Running window sweep...\n")

    sweep_rows = []
    for tmin, tmax, label in WINDOW_VARIANTS:
        wf_vals, syn_vals = [], []
        for sub, (wf_erp, syn_erp, times, lan_idx) in subject_data.items():
            t0, t1 = time_to_idx(times, tmin, tmax)
            wf_vals.append(wf_erp[lan_idx, t0:t1].mean())
            syn_vals.append(syn_erp[lan_idx, t0:t1].mean())

        r = run_paired_test(wf_vals, syn_vals)
        r["window"] = label
        sweep_rows.append(r)
        print(f"  {label:<22} n={r['n']}  Delta={r['diff']:+.4f}uV  "
              f"t({r['n']-1})={r['t']:+.3f}  p={r['p']:.6f}  d={r['d']:+.3f}  "
              f"{'SIG' if r['p'] < 0.05 else 'n.s.'}")

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_DIR / "lan_window_sweep_data.csv", index=False)

    all_sig = all(r["p"] < 0.05 for r in sweep_rows)
    sweep_report = [
        "=" * 70, "LAN TIME WINDOW SWEEP", "=" * 70, "",
        sweep_df.to_string(index=False), "",
        f"All 5 window variants significant at p<0.05: {'YES' if all_sig else 'NO'}",
        f"VERDICT: {'ROBUST across window choice' if all_sig else 'SENSITIVE to window choice -- investigate which variant(s) failed'}",
    ]
    (OUT_DIR / "lan_window_sweep_report.txt").write_text("\n".join(sweep_report), encoding="utf-8")
    print(f"\n[SAVED] lan_window_sweep_report.txt")
    print(f"[SAVED] lan_window_sweep_data.csv")

    print(f"\n{'='*70}\n  PART 2: FORMAL AVERAGE-REFERENCE LAN TEST\n{'='*70}")
    print(f"  Re-running LAN test with average reference applied "
          f"(actual paired t-test, not just means)\n")

    LAN_TMIN, LAN_TMAX = 0.300, 0.500
    avgref_wf, avgref_syn = [], []

    for i, sub in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {sub} ...", end=" ", flush=True)
        result = load_subject_erp(sub, apply_avg_ref=True)
        if result is None:
            print("SKIP")
            continue
        wf_erp, syn_erp, times, lan_idx = result
        t0, t1 = time_to_idx(times, LAN_TMIN, LAN_TMAX)
        avgref_wf.append(wf_erp[lan_idx, t0:t1].mean())
        avgref_syn.append(syn_erp[lan_idx, t0:t1].mean())
        print("OK")

    avgref_result = run_paired_test(avgref_wf, avgref_syn)
    print(f"\n  Average reference LAN test:")
    print(f"    n = {avgref_result['n']}")
    print(f"    Delta = {avgref_result['diff']:+.4f} uV")
    print(f"    t({avgref_result['n']-1}) = {avgref_result['t']:+.4f}")
    print(f"    p = {avgref_result['p']:.6f}")
    print(f"    d = {avgref_result['d']:+.4f}")
    print(f"    95% CI = [{avgref_result['ci_low']:+.4f}, {avgref_result['ci_high']:+.4f}]")

    avgref_report = [
        "=" * 70, "LAN UNDER AVERAGE REFERENCE (formal paired t-test)", "=" * 70, "",
        f"n = {avgref_result['n']}",
        f"Delta (syn - wf) = {avgref_result['diff']:+.4f} uV",
        f"t({avgref_result['n']-1}) = {avgref_result['t']:+.4f}",
        f"p = {avgref_result['p']:.6f}",
        f"d = {avgref_result['d']:+.4f}",
        f"95% CI = [{avgref_result['ci_low']:+.4f}, {avgref_result['ci_high']:+.4f}]",
        "",
        f"VERDICT: {'LAN survives average referencing' if avgref_result['p'] < 0.05 else 'LAN does NOT survive average referencing at p<0.05'}",
    ]
    (OUT_DIR / "lan_avgref_report.txt").write_text("\n".join(avgref_report), encoding="utf-8")
    print(f"\n[SAVED] lan_avgref_report.txt")

    print(f"\n{'='*70}\n  DONE. Combine both parts into your robustness section.\n{'='*70}")


if __name__ == "__main__":
    main()