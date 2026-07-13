#!/usr/bin/env python3
"""
07_expertise_analysis_erp_only.py

EXPERTISE STRATIFICATION ANALYSIS — ERP ONLY
================================================
Splits the 54 PASS subjects into Expert (n=31) and Novice (n=23)
based on participants.tsv, then runs the averaged ERP comparison
(Expert vs Novice) at N400/P600 clusters.

This version has NO dependency on 04_feature_extraction_extended.py --
it reads raw .set files directly per subject, same as
06_averaged_erp_analysis.py, just split by expertise group.

Classification (LOSO) is NOT included here. Run the full
07_expertise_analysis.py separately once X_features.npy exists if
you want the expertise-stratified classification comparison too.

OUTPUT:
  outputs/expertise_analysis/expertise_erp_comparison.txt

USAGE:
  python 07_expertise_analysis_erp_only.py

REQUIREMENTS:
  pip install numpy pandas scipy mne
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ==============================================================================
# BLOCK 1 — CONFIGURATION
# ==============================================================================

SCRIPTS_DIR   = Path(__file__).parent
BASE_DIR      = SCRIPTS_DIR.parent.parent          # two levels up to project root
DATA_DIR      = BASE_DIR / "data"
OUTPUT_BASE   = BASE_DIR / "outputs"
LABELED_DIR   = OUTPUT_BASE / "labeled"
BATCH_DIR     = OUTPUT_BASE / "batch"
EXP_DIR       = OUTPUT_BASE / "expertise_analysis"

PARTICIPANTS_TSV = BASE_DIR / "data" / "participants.tsv"

TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

N400_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
N400_TMIN, N400_TMAX = 0.300, 0.500
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]

# Verified: gives 31 Expert / 23 Novice among the 54 PASS subjects,
# matching the manuscript's reported split. Used as fallback if
# participants.tsv lacks a usable expertise column.
EXPERTISE_MAP = {
    "sub-001":"Novice","sub-002":"Novice","sub-003":"Novice","sub-004":"Novice",
    "sub-005":"Novice","sub-006":"Novice","sub-007":"Novice","sub-008":"Expert",
    "sub-009":"Novice","sub-010":"Novice","sub-011":"Expert","sub-012":"Expert",
    "sub-013":"Expert","sub-014":"Novice","sub-015":"Expert","sub-016":"Expert",
    "sub-017":"Expert","sub-018":"Novice","sub-019":"Novice","sub-020":"Novice",
    "sub-021":"Expert","sub-022":"Novice","sub-023":"Expert","sub-024":"Expert",
    "sub-025":"Expert","sub-026":"Expert","sub-027":"Expert","sub-028":"Expert",
    "sub-029":"Expert","sub-030":"Expert","sub-031":"Expert","sub-032":"Expert",
    "sub-033":"Expert","sub-034":"Expert","sub-035":"Expert","sub-036":"Novice",
    "sub-037":"Novice","sub-038":"Novice","sub-039":"Expert","sub-040":"Expert",
    "sub-041":"Expert","sub-042":"Expert","sub-043":"Novice","sub-044":"Novice",
    "sub-045":"Expert","sub-046":"Expert","sub-047":"Expert","sub-048":"Expert",
    "sub-049":"Novice","sub-050":"Expert","sub-051":"Expert","sub-052":"Novice",
    "sub-053":"Expert","sub-054":"Novice","sub-055":"Expert","sub-056":"Novice",
    "sub-057":"Expert","sub-058":"Expert","sub-059":"Novice","sub-060":"Novice",
    "sub-061":"Expert",
}


# ==============================================================================
# BLOCK 2 — LOAD EXPERTISE LABELS
# ==============================================================================

def load_expertise(tsv_path: Path) -> dict[str, str]:
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
        id_col  = next((c for c in df.columns if "participant" in c.lower() or c == "subject_id"), df.columns[0])
        exp_col = next((c for c in df.columns if "expert" in c.lower() or "python" in c.lower()), None)
        if exp_col is None:
            print("  WARNING: no expertise column found in participants.tsv -- using hardcoded map")
            return EXPERTISE_MAP
        mapping = dict(zip(df[id_col].str.strip(), df[exp_col].str.strip()))
        print(f"  Loaded expertise for {len(mapping)} subjects from {tsv_path.name}")
        return mapping
    else:
        print(f"  participants.tsv not found at {tsv_path} -- using hardcoded expertise map")
        return EXPERTISE_MAP


def split_by_expertise(pass_subjects, expertise_map):
    experts = [s for s in pass_subjects if expertise_map.get(s, "") == "Expert"]
    novices = [s for s in pass_subjects if expertise_map.get(s, "") == "Novice"]
    unknown = [s for s in pass_subjects if expertise_map.get(s, "") not in ("Expert", "Novice")]

    print(f"\n  Expertise split from {len(pass_subjects)} PASS subjects:")
    print(f"    Expert : {len(experts)}")
    print(f"    Novice : {len(novices)}")
    if unknown:
        print(f"    Unknown: {len(unknown)} -- {unknown}")

    return experts, novices


# ==============================================================================
# BLOCK 3 — ERP EXTRACTION PER SUBJECT
# ==============================================================================

def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def erp_amplitudes_for_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
    n400_ch_idx: list[int],
    p600_ch_idx: list[int],
) -> dict | None:
    """Average 40 trials per condition and return N400/P600 amplitudes."""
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
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
        eeg_all = epochs.get_data() * 1e6
        times   = epochs.times

        t_n0, t_n1 = time_to_idx(times, N400_TMIN, N400_TMAX)
        t_p0, t_p1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        result = {}
        for cond in KEEP_CONDITIONS:
            idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
            idx = idx[idx < eeg_all.shape[0]]
            if len(idx) == 0:
                continue
            erp   = eeg_all[idx].mean(axis=0)
            n400  = erp[n400_ch_idx, t_n0:t_n1].mean()
            p600  = erp[p600_ch_idx, t_p0:t_p1].mean()
            result[cond] = {"n400_uv": float(n400), "p600_uv": float(p600),
                            "n_trials": len(idx)}
        return result
    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


def run_erp_by_group(group_subjects, group_name, data_dir, labeled_dir) -> pd.DataFrame:
    import mne
    mne.set_log_level("ERROR")

    first_set = None
    for s in group_subjects:
        eeg_dir = data_dir / s / "eeg"
        sets = list(eeg_dir.glob("*.set"))
        if sets:
            first_set = sets[0]
            break
    if first_set is None:
        print(f"  ERROR: no .set file found for {group_name} group")
        return pd.DataFrame()

    ep_tmp      = mne.read_epochs_eeglab(str(first_set), verbose=False)
    ch_names    = ep_tmp.ch_names
    n400_names  = resolve_channels(ch_names, N400_CHANNELS)
    p600_names  = resolve_channels(ch_names, P600_CHANNELS)
    n400_ch_idx = [ch_names.index(c) for c in n400_names]
    p600_ch_idx = [ch_names.index(c) for c in p600_names]

    print(f"  N400 cluster resolved : {n400_names}")
    print(f"  P600 cluster resolved : {p600_names}")

    rows = []
    for s in group_subjects:
        result = erp_amplitudes_for_subject(s, data_dir, labeled_dir, n400_ch_idx, p600_ch_idx)
        if result is None:
            continue
        for cond, vals in result.items():
            rows.append({"subject": s, "group": group_name, "condition": cond, **vals})

    return pd.DataFrame(rows)


# ==============================================================================
# BLOCK 4 — STATISTICS
# ==============================================================================

def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


def run_erp_stats(df: pd.DataFrame, group_name: str) -> list[str]:
    lines = []
    n = df["subject"].nunique()
    lines.append(f"  Group: {group_name}  (n={n} subjects)")
    lines.append(f"  {'-'*60}")

    def get_vals(cond, window):
        col = "n400_uv" if window == "n400" else "p600_uv"
        return df[df["condition"] == cond].sort_values("subject")[col].values

    for cond in KEEP_CONDITIONS:
        n4 = get_vals(cond, "n400")
        p6 = get_vals(cond, "p600")
        short = cond.replace("semantically_implausible", "sem").replace(
                "syntactically_invalid", "syn").replace("well_formed", "wf")
        lines.append(
            f"  {short:<8}  N400={n4.mean():+.3f}+-{n4.std(ddof=1)/np.sqrt(len(n4)):.3f}  "
            f"P600={p6.mean():+.3f}+-{p6.std(ddof=1)/np.sqrt(len(p6)):.3f}  uV (mean+-SE)"
        )
    lines.append("")

    wf_n4  = get_vals("well_formed",              "n400")
    sem_n4 = get_vals("semantically_implausible", "n400")
    syn_n4 = get_vals("syntactically_invalid",    "n400")
    wf_p6  = get_vals("well_formed",              "p600")
    sem_p6 = get_vals("semantically_implausible", "p600")
    syn_p6 = get_vals("syntactically_invalid",    "p600")

    n = min(len(wf_n4), len(sem_n4), len(syn_n4))
    wf_n4, sem_n4, syn_n4 = wf_n4[:n], sem_n4[:n], syn_n4[:n]
    wf_p6, sem_p6, syn_p6 = wf_p6[:n], sem_p6[:n], syn_p6[:n]

    # NOTE: "N400 win: syntactic - wf" is your LAN effect within this
    # expertise group -- the manuscript's key finding, not a null cross-check.
    comparisons = [
        ("N400: semantic - wf",      sem_n4, wf_n4, "n400", "negative = N400 effect"),
        ("P600: syntactic - wf",     syn_p6, wf_p6, "p600", "positive = P600 effect"),
        ("N400 win: syntactic - wf", syn_n4, wf_n4, "n400", "this is the LAN effect for this group"),
        ("P600 win: semantic - wf",  sem_p6, wf_p6, "p600", "should be near zero"),
    ]

    for label, a, b, win, note in comparisons:
        diff = a - b
        t, p = stats.ttest_rel(a, b)
        d    = cohens_d(a, b)
        sig  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        direction = "OK" if (win == "n400" and diff.mean() < 0) or (win == "p600" and diff.mean() > 0) else "REVERSED"
        lines.append(
            f"  {label:<30}  diff={diff.mean():+.3f}uV  "
            f"t({n-1})={t:+.2f}  p={p:.4f} {sig}  d={d:+.3f}  {direction}"
        )
        lines.append(f"    note: {note}")

    lines.append("")
    return lines


# ==============================================================================
# BLOCK 5 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Expertise-stratified ERP analysis (ERP only)")
    p.add_argument("--participants-tsv", default=str(PARTICIPANTS_TSV))
    p.add_argument("--pass-list",        default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--data-dir",         default=str(DATA_DIR))
    p.add_argument("--labeled-dir",      default=str(LABELED_DIR))
    p.add_argument("--output-dir",       default=str(EXP_DIR))
    return p.parse_args()


def main():
    args        = build_args()
    out_dir     = Path(args.output_dir)
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  EXPERTISE-STRATIFIED ERP ANALYSIS")
    print(f"{'='*70}")

    expertise_map = load_expertise(Path(args.participants_tsv))

    pass_path = Path(args.pass_list)
    if pass_path.exists():
        pass_subjects = [l.strip() for l in pass_path.read_text().splitlines()
                        if l.strip() and not l.startswith("#")]
    else:
        print(f"  pass_subjects.txt not found -- using all subjects in expertise map")
        pass_subjects = list(expertise_map.keys())

    experts, novices = split_by_expertise(pass_subjects, expertise_map)

    sep  = "=" * 70
    dash = "-" * 70
    erp_lines = [sep, "EXPERTISE-STRATIFIED AVERAGED ERP ANALYSIS", sep, ""]

    for group_name, group_subjects in [("Expert", experts), ("Novice", novices)]:
        print(f"\n  Processing {group_name} group ({len(group_subjects)} subjects)...")
        df_grp = run_erp_by_group(group_subjects, group_name, data_dir, labeled_dir)
        if df_grp.empty:
            erp_lines.append(f"  {group_name}: no data available")
            continue
        erp_lines += run_erp_stats(df_grp, group_name)
        erp_lines.append(dash)

    erp_report = "\n".join(erp_lines)
    print(f"\n{erp_report}")
    (out_dir / "expertise_erp_comparison.txt").write_text(erp_report, encoding="utf-8")
    print(f"\n  [SAVED] expertise_erp_comparison.txt")


if __name__ == "__main__":
    main()