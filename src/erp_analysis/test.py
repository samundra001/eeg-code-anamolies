#!/usr/bin/env python3
"""
10_missing_stats_rows_lm.py

Computes the two statistics missing from the manuscript's statistical
table:

  Row l — Average-reference P600 comparison (syntactic vs well-formed),
          full paired t-test: t, p, Cohen's d, 95% CI.
          (Previously only had the two group means, not a real test.)

  Row m — Fz/Cz/Pz-only replication (syntactic vs well-formed, P600
          window), 95% CI only. t, p, d were already computed by
          06_averaged_erp_analysis.py; this reads that saved table
          and adds the missing CI.

INPUT:
  outputs/averaged_erp/averaged_erp_table.csv   (from Script 06, for row m)
  data/<subject>/eeg/*.set + outputs/labeled/    (raw EEG, for row l)

OUTPUT:
  outputs/missing_stats/rows_l_m.txt

USAGE:
  python 10_missing_stats_rows_lm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ==============================================================================
# CONFIGURATION
# ==============================================================================

SCRIPTS_DIR = Path(__file__).parent
BASE_DIR    = SCRIPTS_DIR.parent.parent
DATA_DIR    = BASE_DIR / "data"
OUTPUT_BASE = BASE_DIR / "outputs"
LABELED_DIR = OUTPUT_BASE / "labeled"
BATCH_DIR   = OUTPUT_BASE / "batch"
AVG_ERP_DIR = OUTPUT_BASE / "averaged_erp"
OUT_DIR     = OUTPUT_BASE / "missing_stats"

TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)

# Row l: same P600 cluster used throughout the main analysis
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]


def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


def paired_ci(diff, confidence=0.95):
    n = len(diff)
    return stats.t.interval(confidence, df=n - 1, loc=diff.mean(), scale=stats.sem(diff))


# ==============================================================================
# ROW l — AVERAGE REFERENCE, FULL PAIRED TEST, ALL 54 SUBJECTS
# ==============================================================================

def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def p600_avgref_for_subject(subject, data_dir, labeled_dir, p600_idx):
    try:
        import mne
        mne.set_log_level("ERROR")

        eeg_dir   = data_dir / subject / "eeg"
        set_files = list(eeg_dir.glob("*.set"))
        if not set_files:
            return None
        csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
        if not csv_path.exists():
            return None

        epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
        epochs.set_eeg_reference("average", projection=False, verbose=False)
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
        eeg_all = epochs.get_data() * 1e6
        times   = epochs.times

        t0, t1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        result = {}
        for cond in ["well_formed", "syntactically_invalid"]:
            idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
            idx = idx[idx < eeg_all.shape[0]]
            if len(idx) == 0:
                continue
            erp = eeg_all[idx].mean(axis=0)
            result[cond] = float(erp[p600_idx, t0:t1].mean())
        return result
    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


def compute_row_l(data_dir, labeled_dir, pass_list_path):
    print(f"\n{'='*70}\n  ROW l — Average reference P600 (syn vs wf), all 54 subjects\n{'='*70}")

    if not pass_list_path.exists():
        print(f"  ERROR: {pass_list_path} not found.")
        return None
    subjects = [l.strip() for l in pass_list_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]

    import mne
    mne.set_log_level("ERROR")
    first_set = None
    for s in subjects:
        sets = list((data_dir / s / "eeg").glob("*.set"))
        if sets:
            first_set = sets[0]
            break
    ep_tmp     = mne.read_epochs_eeglab(str(first_set), verbose=False)
    p600_names = resolve_channels(ep_tmp.ch_names, P600_CHANNELS)
    p600_idx   = [ep_tmp.ch_names.index(c) for c in p600_names]
    print(f"  P600 cluster resolved: {p600_names}")

    wf_vals, syn_vals = [], []
    for i, s in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {s} ...", end=" ", flush=True)
        r = p600_avgref_for_subject(s, data_dir, labeled_dir, p600_idx)
        if r is None or "well_formed" not in r or "syntactically_invalid" not in r:
            print("SKIP")
            continue
        wf_vals.append(r["well_formed"])
        syn_vals.append(r["syntactically_invalid"])
        print(f"OK  wf={r['well_formed']:+.2f}  syn={r['syntactically_invalid']:+.2f}")

    wf  = np.array(wf_vals)
    syn = np.array(syn_vals)
    n = len(wf)

    diff = syn - wf
    t_stat, p_val = stats.ttest_rel(syn, wf)
    d = cohens_d(syn, wf)
    ci_low, ci_high = paired_ci(diff)

    print(f"\n  n = {n}")
    print(f"  wf mean  : {wf.mean():+.4f} uV")
    print(f"  syn mean : {syn.mean():+.4f} uV")
    print(f"  diff (syn - wf) : {diff.mean():+.4f} uV")
    print(f"  t({n-1}) = {t_stat:+.4f}   p = {p_val:.4f}   d = {d:+.4f}")
    print(f"  95% CI  : [{ci_low:+.4f}, {ci_high:+.4f}] uV")

    return {
        "n": n, "wf_mean": wf.mean(), "syn_mean": syn.mean(),
        "diff": diff.mean(), "t": t_stat, "p": p_val, "d": d,
        "ci_low": ci_low, "ci_high": ci_high,
    }


# ==============================================================================
# ROW m — CI ONLY, FROM ALREADY-SAVED averaged_erp_table.csv
# ==============================================================================

def compute_row_m_ci(avg_erp_csv: Path):
    print(f"\n{'='*70}\n  ROW m — Fz/Cz/Pz replication, computing 95% CI from saved data\n{'='*70}")

    if not avg_erp_csv.exists():
        print(f"  ERROR: {avg_erp_csv} not found. Run 06_averaged_erp_analysis.py first.")
        return None

    df = pd.read_csv(avg_erp_csv)

    wf  = df[df["condition"] == "well_formed"].sort_values("subject")["p600_uv"].values
    syn = df[df["condition"] == "syntactically_invalid"].sort_values("subject")["p600_uv"].values
    n = min(len(wf), len(syn))
    wf, syn = wf[:n], syn[:n]

    diff = syn - wf
    t_stat, p_val = stats.ttest_rel(syn, wf)
    d = cohens_d(syn, wf)
    ci_low, ci_high = paired_ci(diff)

    print(f"  n = {n}")
    print(f"  diff (syn - wf) : {diff.mean():+.4f} uV")
    print(f"  t({n-1}) = {t_stat:+.4f}   p = {p_val:.4f}   d = {d:+.4f}")
    print(f"  95% CI  : [{ci_low:+.4f}, {ci_high:+.4f}] uV")
    print(f"\n  (Compare t/p/d to your saved Script 06 output -- should match")
    print(f"   Delta=-1.18uV, t=-2.47, p=0.017, d=-0.34 if the same data.)")

    return {
        "n": n, "diff": diff.mean(), "t": t_stat, "p": p_val, "d": d,
        "ci_low": ci_low, "ci_high": ci_high,
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    row_l = compute_row_l(DATA_DIR, LABELED_DIR, BATCH_DIR / "pass_subjects.txt")
    row_m = compute_row_m_ci(AVG_ERP_DIR / "averaged_erp_table.csv")

    lines = ["=" * 70, "MISSING STATISTICS FOR TABLE tab:stats", "=" * 70, ""]

    if row_l:
        lines += [
            "Row l — Average reference, syntactic vs well-formed, P600 window",
            f"  n = {row_l['n']}",
            f"  wf mean  = {row_l['wf_mean']:+.4f} uV",
            f"  syn mean = {row_l['syn_mean']:+.4f} uV",
            f"  Delta = {row_l['diff']:+.4f} uV",
            f"  t({row_l['n']-1}) = {row_l['t']:+.4f}",
            f"  p = {row_l['p']:.4f}",
            f"  d = {row_l['d']:+.4f}",
            f"  95% CI = [{row_l['ci_low']:+.4f}, {row_l['ci_high']:+.4f}] uV",
            "",
            "  LaTeX table row:",
            f"  $^l$ & Normal ($n={row_l['n']}$) & Paired $t$ & "
            f"${row_l['d']:+.2f}$ & $[{row_l['ci_low']:.2f}, {row_l['ci_high']:.2f}]$\\,$\\mu$V\\\\",
            "",
        ]
    else:
        lines += ["Row l — FAILED to compute (see console output above)", ""]

    if row_m:
        lines += [
            "Row m — Fz/Cz/Pz only, syntactic vs well-formed, P600 window",
            f"  n = {row_m['n']}",
            f"  Delta = {row_m['diff']:+.4f} uV",
            f"  t({row_m['n']-1}) = {row_m['t']:+.4f}",
            f"  p = {row_m['p']:.4f}",
            f"  d = {row_m['d']:+.4f}",
            f"  95% CI = [{row_m['ci_low']:+.4f}, {row_m['ci_high']:+.4f}] uV",
            "",
            "  LaTeX table row:",
            f"  $^m$ & Normal ($n={row_m['n']}$) & Paired $t$ & "
            f"${row_m['d']:+.2f}$ & $[{row_m['ci_low']:.2f}, {row_m['ci_high']:.2f}]$\\,$\\mu$V\\\\",
            "",
        ]
    else:
        lines += ["Row m — FAILED to compute (see console output above)", ""]

    report = "\n".join(lines)
    print(f"\n{report}")
    (out_dir / "rows_l_m.txt").write_text(report, encoding="utf-8")
    print(f"  [SAVED] rows_l_m.txt")


if __name__ == "__main__":
    main()