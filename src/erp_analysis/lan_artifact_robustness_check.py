#!/usr/bin/env python3
"""
lan_artifact_robustness_check.py

Reruns the CORE LAN statistic (Fz/FC1/FC2/Cz, syntactic vs well-formed,
300-500ms) on the exact same subjects AND trials used for the topomap
(plot_topo.py), so the paper uses one consistent cleaned sample.

  ORIGINAL : all PASS subjects (n=54), no extra trial rejection
  STRICTER : the topomap-included subjects (n=44), with trial cleaning
             identical to plot_topo.py:
               - LIO/ROC dropped before rejection
               - no epoch crop before rejection
               - >=5 trials per condition required before rejection
               - reject trials exceeding +-150 uV at any channel
               - exclude subjects losing >15% of trials
               - exclude subjects whose full average exceeds +-30 uV

REQUIRES: plot_topo.py has been run first, producing
  outputs/topography/topomap_included_subjects.txt

OUTPUT:
  outputs/robustness/lan_artifact_robustness_report.txt
  outputs/robustness/lan_artifact_robustness_data.csv
  outputs/robustness/lan_robustness_exclusions.txt

USAGE:
  python lan_artifact_robustness_check.py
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
TOPO_DIR    = BASE_DIR / "outputs" / "topography"
OUT_DIR     = BASE_DIR / "outputs" / "robustness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INCLUDED_PATH = TOPO_DIR / "topomap_included_subjects.txt"

TMIN, TMAX = -0.1, 0.8          # used only by the ORIGINAL (raw) analysis
BASELINE   = (-0.1, 0.0)
NON_EEG    = ["LIO", "ROC"]

LAN_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
LAN_TMIN, LAN_TMAX = 0.300, 0.500

KEEP_CONDITIONS = ["well_formed", "syntactically_invalid"]

# Must match plot_topo.py exactly
TRIAL_REJECT_UV     = 150.0
SUBJECT_FLAG_UV     = 30.0
MAX_REJECT_FRACTION = 0.15


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def cohens_d(a, b):
    """Paired Cohen's d (d_z): mean difference / SD of differences."""
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


# ----------------------------------------------------------------------
# ORIGINAL analysis (unchanged from the main n=54 result)
# ----------------------------------------------------------------------
def lan_amplitudes_raw(subject):
    import mne
    mne.set_log_level("ERROR")

    set_files = list((DATA_DIR / subject / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{subject}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        return None

    epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
    epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
    epochs.apply_baseline(baseline=BASELINE, verbose=False)
    eeg   = epochs.get_data() * 1e6
    times = epochs.times

    ch_names = epochs.ch_names
    lan_ch   = resolve_channels(ch_names, LAN_CHANNELS)
    idx      = [ch_names.index(c) for c in lan_ch]
    t0, t1   = time_to_idx(times, LAN_TMIN, LAN_TMAX)

    df = pd.read_csv(csv_path)
    df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

    result = {}
    for cond in KEEP_CONDITIONS:
        trial_idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
        trial_idx = trial_idx[trial_idx < eeg.shape[0]]
        if len(trial_idx) == 0:
            return None
        erp = eeg[trial_idx].mean(axis=0)
        result[cond] = float(erp[idx, t0:t1].mean())
    return result


# ----------------------------------------------------------------------
# STRICTER analysis (cleaning mirrors plot_topo.py line for line)
# ----------------------------------------------------------------------
def lan_amplitudes_cleaned(subject):
    import mne
    mne.set_log_level("ERROR")

    set_files = list((DATA_DIR / subject / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{subject}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        return None, "missing_files"

    epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
    drop_ch = [c for c in NON_EEG if c in epochs.ch_names]   # match topomap
    if drop_ch:
        epochs.drop_channels(drop_ch)
    epochs.apply_baseline(BASELINE)                           # match topomap: no crop
    eeg   = epochs.get_data() * 1e6
    times = epochs.times

    ch_names = epochs.ch_names
    lan_ch   = resolve_channels(ch_names, LAN_CHANNELS)
    idx      = [ch_names.index(c) for c in lan_ch]
    t0, t1   = time_to_idx(times, LAN_TMIN, LAN_TMAX)

    df   = pd.read_csv(csv_path)
    n_ep = eeg.shape[0]
    per_cond_trials = {}
    for cond in KEEP_CONDITIONS:
        ids = df[df["condition"] == cond]["epoch2_id"].dropna().astype(int).tolist()
        ids = [i for i in ids if i < n_ep]
        if len(ids) < 5:                                      # match topomap pre-check
            return None, "too_few_trials"
        per_cond_trials[cond] = eeg[ids]

    total_trials   = sum(v.shape[0] for v in per_cond_trials.values())
    total_rejected = 0
    cleaned = {}
    for cond, trials in per_cond_trials.items():
        keep_mask = np.all(np.abs(trials) < TRIAL_REJECT_UV, axis=(1, 2))
        total_rejected += int((~keep_mask).sum())
        cleaned[cond] = trials[keep_mask]

    reject_frac = total_rejected / total_trials if total_trials > 0 else 1.0
    if reject_frac > MAX_REJECT_FRACTION:
        return None, f"excluded_{reject_frac:.1%}_rejected"

    avgs = {}
    for cond, trials in cleaned.items():
        if len(trials) < 5:
            return None, "too_few_after_rejection"
        avgs[cond] = trials.mean(axis=0)

    # match topomap: check the FULL subject average, not just the LAN mean
    if any(np.abs(a).max() > SUBJECT_FLAG_UV for a in avgs.values()):
        return None, "subject_avg_exceeds_threshold"

    result = {cond: float(a[idx, t0:t1].mean()) for cond, a in avgs.items()}
    return result, f"kept_{reject_frac:.1%}_rejected"


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------
def run_test(wf_vals, syn_vals, label):
    wf  = np.array(wf_vals)
    syn = np.array(syn_vals)
    n = len(wf)
    diff = syn - wf
    t_stat, p_val = stats.ttest_rel(syn, wf)
    d = cohens_d(syn, wf)
    ci = stats.t.interval(0.95, df=n - 1, loc=diff.mean(), scale=stats.sem(diff))

    print(f"\n  [{label}] n={n}")
    print(f"    Delta (syn - wf) = {diff.mean():+.4f} uV")
    print(f"    t({n-1}) = {t_stat:+.4f}, p = {p_val:.6f}, d = {d:+.4f}")
    print(f"    95% CI = [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    return {"label": label, "n": n, "diff": diff.mean(), "t": t_stat,
            "p": p_val, "d": d, "ci_low": ci[0], "ci_high": ci[1]}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    pass_path = BATCH_DIR / "pass_subjects.txt"
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]

    if not INCLUDED_PATH.exists():
        raise SystemExit(f"Missing {INCLUDED_PATH}. Run plot_topo.py first.")
    included = [l.strip() for l in INCLUDED_PATH.read_text().splitlines() if l.strip()]
    included_set = set(included)

    print(f"\n{'='*70}\n  LAN ARTIFACT-REJECTION ROBUSTNESS CHECK\n{'='*70}")
    print(f"  Loaded {len(subjects)} PASS subjects (original analysis)")
    print(f"  Loaded {len(included)} topomap-included subjects (stricter analysis)")
    print(f"  Stricter cleaning: {TRIAL_REJECT_UV} uV trial threshold, "
          f"{MAX_REJECT_FRACTION:.0%} subject exclusion cutoff\n")

    missing = included_set - set(subjects)
    if missing:
        raise SystemExit(f"Topomap list contains subjects not in pass_subjects.txt: "
                         f"{sorted(missing)}")

    raw_wf, raw_syn = [], []
    clean_wf, clean_syn = [], []
    exclusion_log = []

    for i, sub in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {sub} ...", end=" ", flush=True)

        raw_result = lan_amplitudes_raw(sub)
        if raw_result is None:
            print("raw SKIP", end="  ")
        else:
            raw_wf.append(raw_result["well_formed"])
            raw_syn.append(raw_result["syntactically_invalid"])
            print("raw OK", end="  ")

        if sub not in included_set:
            print("clean SKIP (not in topomap sample)")
            exclusion_log.append(f"{sub}: not in topomap sample")
            continue

        clean_result, status = lan_amplitudes_cleaned(sub)
        if clean_result is None:
            print(f"clean SKIP ({status})")
            exclusion_log.append(f"{sub}: {status}")
        else:
            clean_wf.append(clean_result["well_formed"])
            clean_syn.append(clean_result["syntactically_invalid"])
            print(f"clean OK ({status})")

    # Sync check: cleaned sample must equal the topomap sample exactly
    if len(clean_wf) != len(included):
        raise SystemExit(f"MISMATCH: cleaned n={len(clean_wf)} but topomap n={len(included)}. "
                         f"Cleaning logic has drifted from plot_topo.py.")

    if exclusion_log:
        (OUT_DIR / "lan_robustness_exclusions.txt").write_text(
            "\n".join(exclusion_log), encoding="utf-8")

    result_raw   = run_test(raw_wf, raw_syn, "ORIGINAL (no extra rejection)")
    result_clean = run_test(clean_wf, clean_syn,
                            f"STRICTER (topomap sample, {MAX_REJECT_FRACTION:.0%} rejection rule)")

    lines = ["=" * 70, "LAN ARTIFACT-REJECTION ROBUSTNESS CHECK", "=" * 70, ""]
    for r in [result_raw, result_clean]:
        lines += [
            f"{r['label']}",
            f"  n = {r['n']}",
            f"  Delta = {r['diff']:+.4f} uV",
            f"  t({r['n']-1}) = {r['t']:+.4f}",
            f"  p = {r['p']:.6f}",
            f"  d = {r['d']:+.4f}",
            f"  95% CI = [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
            "",
        ]

    delta_diff = abs(result_raw["diff"] - result_clean["diff"])
    d_diff     = abs(result_raw["d"] - result_clean["d"])
    both_sig   = result_raw["p"] < 0.05 and result_clean["p"] < 0.05
    lines += [
        "COMPARISON",
        f"  Amplitude difference between the two versions: {delta_diff:.4f} uV",
        f"  Effect-size difference |d_orig - d_strict|:     {d_diff:.4f}",
        f"  Both significant at p<0.05: {'YES' if both_sig else 'NO'}",
        "",
        "VERDICT:",
    ]
    if both_sig and delta_diff < 0.5:
        lines.append("  ROBUST -- effect holds under stricter cleaning.")
        lines.append("  Check the d values above before describing the effect size")
        lines.append("  as 'unchanged' in the manuscript.")
    elif both_sig:
        lines.append("  DIRECTIONALLY ROBUST -- both significant, but amplitude shifted")
        lines.append("  more than expected. Report both values and note the sensitivity.")
    else:
        lines.append("  NOT ROBUST -- effect does not survive stricter cleaning at the")
        lines.append("  same significance level. This needs explicit disclosure and")
        lines.append("  reconsideration of which sample to report as primary.")

    report = "\n".join(lines)
    print(f"\n{report}")
    (OUT_DIR / "lan_artifact_robustness_report.txt").write_text(report, encoding="utf-8")

    pd.DataFrame([result_raw, result_clean]).to_csv(
        OUT_DIR / "lan_artifact_robustness_data.csv", index=False)

    print("\n[SAVED] lan_artifact_robustness_report.txt")
    print("[SAVED] lan_artifact_robustness_data.csv")
    if exclusion_log:
        print(f"[SAVED] lan_robustness_exclusions.txt ({len(exclusion_log)} entries)")


if __name__ == "__main__":
    main()