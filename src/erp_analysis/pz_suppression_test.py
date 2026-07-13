#!/usr/bin/env python3
"""

Pz SUPPRESSION TEST
=====================
Tests whether the reversed P600 finding reflects genuine suppression of
a baseline posterior positivity at Pz, rather than an enhanced/inverted
violation response.

MANUSCRIPT FRAMING (Section 3.1.3):
  "A secondary analysis at the posterior Pz electrode showed that
   syntactic violations suppressed a baseline posterior positivity
   rather than enhancing a violation-specific P600. Well-formed code
   produced a larger late posterior positivity than syntactic
   violations (delta = +1.44uV, t(53) = +2.42, p = 0.019, d = +0.33).
   The equivalent comparison for semantic violations was not
   significant (delta = +0.66uV, t(53) = +0.89, p = 0.377, d = +0.12)."

WHAT THIS SCRIPT DOES:
  For all 54 PASS subjects, at Pz only, 500-800ms:
    1. Averages 40 trials per condition -> one ERP waveform per condition
    2. Extracts mean amplitude at Pz in the P600 window
    3. Tests well_formed - syntactically_invalid   (expect: wf > syn, suppression)
    4. Tests well_formed - semantically_implausible (expect: near zero)

OPTIONAL EXTENSION (--expertise):
  Repeats the same two tests separately within Expert and Novice
  subgroups, to check whether posterior suppression is expertise-
  dependent (motivated by a novice-specific P600-window semantic
  effect found in the expertise-stratified ERP analysis).

OUTPUT:
  outputs/pz_suppression/pz_suppression_results.txt

USAGE:
  python 09_pz_suppression_test.py
  python 09_pz_suppression_test.py --expertise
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

SCRIPTS_DIR = Path(__file__).parent
BASE_DIR    = SCRIPTS_DIR.parent.parent
DATA_DIR    = BASE_DIR / "data"
OUTPUT_BASE = BASE_DIR / "outputs"
LABELED_DIR = OUTPUT_BASE / "labeled"
BATCH_DIR   = OUTPUT_BASE / "batch"
OUT_DIR     = OUTPUT_BASE / "pz_suppression"

PARTICIPANTS_TSV = BASE_DIR / "data" / "participants.tsv"

TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

PZ_CHANNEL = "Pz"          # single electrode, per manuscript framing
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]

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
# BLOCK 2 — HELPERS
# ==============================================================================

def load_pass_subjects(pass_list_path: Path) -> list[str]:
    if not pass_list_path.exists():
        raise FileNotFoundError(f"{pass_list_path} not found. Run batch pipeline first.")
    return [l.strip() for l in pass_list_path.read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def load_expertise(tsv_path: Path) -> dict[str, str]:
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
        id_col  = next((c for c in df.columns if "participant" in c.lower() or c == "subject_id"), df.columns[0])
        exp_col = next((c for c in df.columns if "expert" in c.lower() or "python" in c.lower()), None)
        if exp_col is None:
            return EXPERTISE_MAP
        return dict(zip(df[id_col].str.strip(), df[exp_col].str.strip()))
    return EXPERTISE_MAP


def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_pz_index(available: list[str]) -> int:
    if PZ_CHANNEL in available:
        return available.index(PZ_CHANNEL)
    upper = {c.upper(): c for c in available}
    if PZ_CHANNEL.upper() in upper:
        return available.index(upper[PZ_CHANNEL.upper()])
    raise ValueError(f"Channel {PZ_CHANNEL} not found in montage: {available}")


def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


# ==============================================================================
# BLOCK 3 — PER-SUBJECT Pz AMPLITUDE EXTRACTION
# ==============================================================================

def pz_amplitudes_for_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
    pz_idx: int,
) -> dict | None:
    """Average trials per condition, return Pz mean amplitude in P600 window."""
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

        t0, t1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        result = {}
        for cond in KEEP_CONDITIONS:
            idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
            idx = idx[idx < eeg_all.shape[0]]
            if len(idx) == 0:
                continue
            erp = eeg_all[idx].mean(axis=0)          # (n_channels, n_times)
            pz_amp = erp[pz_idx, t0:t1].mean()        # scalar
            result[cond] = {"pz_uv": float(pz_amp), "n_trials": len(idx)}
        return result
    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


def run_pz_for_group(
    subjects: list[str],
    group_label: str,
    data_dir: Path,
    labeled_dir: Path,
) -> pd.DataFrame:
    import mne
    mne.set_log_level("ERROR")

    first_set = None
    for s in subjects:
        sets = list((data_dir / s / "eeg").glob("*.set"))
        if sets:
            first_set = sets[0]
            break
    if first_set is None:
        print(f"  ERROR: no .set file found for {group_label}")
        return pd.DataFrame()

    ep_tmp   = mne.read_epochs_eeglab(str(first_set), verbose=False)
    pz_idx   = resolve_pz_index(ep_tmp.ch_names)
    print(f"  [{group_label}] Pz resolved at channel index {pz_idx} "
          f"({ep_tmp.ch_names[pz_idx]})")

    rows = []
    for i, s in enumerate(subjects, 1):
        print(f"    [{i:>2}/{len(subjects)}] {s} ...", end=" ", flush=True)
        result = pz_amplitudes_for_subject(s, data_dir, labeled_dir, pz_idx)
        if result is None:
            print("SKIP")
            continue
        for cond, vals in result.items():
            rows.append({"subject": s, "group": group_label, "condition": cond, **vals})
        wf  = result.get("well_formed", {}).get("pz_uv")
        syn = result.get("syntactically_invalid", {}).get("pz_uv")
        print(f"OK  wf={wf:+.2f}  syn={syn:+.2f}" if wf is not None and syn is not None else "OK")

    return pd.DataFrame(rows)


# ==============================================================================
# BLOCK 4 — STATISTICS
# ==============================================================================

def run_suppression_stats(df: pd.DataFrame, group_label: str) -> list[str]:
    lines = []
    n = df["subject"].nunique()
    lines.append(f"  Group: {group_label}  (n={n} subjects)")
    lines.append(f"  {'-'*60}")

    def get_vals(cond):
        return df[df["condition"] == cond].sort_values("subject")["pz_uv"].values

    wf  = get_vals("well_formed")
    sem = get_vals("semantically_implausible")
    syn = get_vals("syntactically_invalid")
    n_pairs = min(len(wf), len(sem), len(syn))
    wf, sem, syn = wf[:n_pairs], sem[:n_pairs], syn[:n_pairs]

    for label, vals in [("wf", wf), ("sem", sem), ("syn", syn)]:
        se = vals.std(ddof=1) / np.sqrt(len(vals))
        lines.append(f"  {label:<6}  Pz={vals.mean():+.3f}+-{se:.3f} uV (mean+-SE, n={len(vals)})")
    lines.append("")

    # wf - syn: expect POSITIVE (wf larger positivity = suppression in syn)
    diff_syn = wf - syn
    t_syn, p_syn = stats.ttest_rel(wf, syn)
    d_syn = cohens_d(wf, syn)
    lines += [
        f"  wf - syn (suppression test)",
        f"    diff = {diff_syn.mean():+.3f} uV   t({n_pairs-1}) = {t_syn:+.3f}   "
        f"p = {p_syn:.4f}   d = {d_syn:+.3f}",
        f"    expected: positive (wf > syn)  ->  "
        f"{'CONFIRMED' if diff_syn.mean() > 0 and p_syn < 0.05 else 'NOT SIGNIFICANT' if diff_syn.mean() > 0 else 'REVERSED'}",
        "",
    ]

    # wf - sem: expect near zero
    diff_sem = wf - sem
    t_sem, p_sem = stats.ttest_rel(wf, sem)
    d_sem = cohens_d(wf, sem)
    lines += [
        f"  wf - sem (specificity check)",
        f"    diff = {diff_sem.mean():+.3f} uV   t({n_pairs-1}) = {t_sem:+.3f}   "
        f"p = {p_sem:.4f}   d = {d_sem:+.3f}",
        f"    expected: near zero, not significant  ->  "
        f"{'AS EXPECTED (n.s.)' if p_sem >= 0.05 else 'UNEXPECTED — SIGNIFICANT'}",
        "",
    ]

    return lines


# ==============================================================================
# BLOCK 5 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Pz suppression test")
    p.add_argument("--data-dir",         default=str(DATA_DIR))
    p.add_argument("--labeled-dir",      default=str(LABELED_DIR))
    p.add_argument("--pass-list",        default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--participants-tsv", default=str(PARTICIPANTS_TSV))
    p.add_argument("--output-dir",       default=str(OUT_DIR))
    p.add_argument("--expertise", action="store_true",
                   help="Also run the test separately within Expert and Novice groups")
    return p.parse_args()


def main():
    args = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects = load_pass_subjects(Path(args.pass_list))
    print(f"\n{'='*70}\n  Pz SUPPRESSION TEST\n{'='*70}")
    print(f"  Subjects : {len(subjects)}")
    print(f"  Channel  : {PZ_CHANNEL}")
    print(f"  Window   : {int(P600_TMIN*1000)}-{int(P600_TMAX*1000)}ms\n")

    sep, dash = "=" * 70, "-" * 70
    all_lines = [sep, "Pz SUPPRESSION TEST — ALL SUBJECTS", sep, ""]

    df_all = run_pz_for_group(subjects, "All", data_dir, labeled_dir)
    if df_all.empty:
        print("  ERROR: no data extracted.")
        return
    all_lines += run_suppression_stats(df_all, "All subjects")
    all_lines.append(dash)

    if args.expertise:
        expertise_map = load_expertise(Path(args.participants_tsv))
        experts = [s for s in subjects if expertise_map.get(s) == "Expert"]
        novices = [s for s in subjects if expertise_map.get(s) == "Novice"]

        all_lines += ["", sep, "Pz SUPPRESSION TEST — BY EXPERTISE GROUP", sep, ""]
        for group_label, group_subjects in [("Expert", experts), ("Novice", novices)]:
            print(f"\n  Processing {group_label} ({len(group_subjects)} subjects)...")
            df_grp = run_pz_for_group(group_subjects, group_label, data_dir, labeled_dir)
            if df_grp.empty:
                all_lines.append(f"  {group_label}: no data")
                continue
            all_lines += run_suppression_stats(df_grp, group_label)
            all_lines.append(dash)

    report = "\n".join(all_lines)
    print(f"\n{report}")
    (out_dir / "pz_suppression_results.txt").write_text(report, encoding="utf-8")
    print(f"\n  [SAVED] pz_suppression_results.txt")


if __name__ == "__main__":
    main()