#!/usr/bin/env python3
"""
reference_audit_and_fix.py  (FIXED)

REFERENCE AUDIT AND ERP COMPARISON
=====================================
Checks what reference is currently stored in your .set files, then
compares ERP results under "as-is" vs "average" reference (and mastoid,
if mastoid channels exist in the montage -- they do not in this dataset).

FIXES APPLIED:
  - BASE_DIR now correctly resolves two levels up (was one level short).
  - --all-subjects now runs on the FULL PASS list (54 subjects) instead
    of only the first 5.
  - Added --subjects to target a specific custom list (e.g. just the
    23 Novice subjects) without writing a separate script.

USAGE:
  python 08_reference_audit_and_fix.py --subject sub-001
  python 08_reference_audit_and_fix.py --all-subjects
  python 08_reference_audit_and_fix.py --subjects sub-001 sub-004 sub-009 ...
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── PATHS ────────────────────────────────────────────────────────────────────
SCRIPTS_DIR  = Path(__file__).parent
BASE_DIR     = SCRIPTS_DIR.parent.parent          # FIX: was SCRIPTS_DIR.parent
DATA_DIR     = BASE_DIR / "data"
OUTPUT_BASE  = BASE_DIR / "outputs"
LABELED_DIR  = OUTPUT_BASE / "labeled"
BATCH_DIR    = OUTPUT_BASE / "batch"
AUDIT_DIR    = OUTPUT_BASE / "reference_audit"

TMIN, TMAX   = -0.1, 0.8
BASELINE     = (-0.1, 0.0)

N400_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
N400_TMIN, N400_TMAX = 0.300, 0.500
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]


# ==============================================================================
# BLOCK 1 — REFERENCE CHECKER
# ==============================================================================

def check_reference(set_path: Path) -> tuple[dict, object]:
    import mne
    mne.set_log_level("ERROR")

    epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)
    info   = epochs.info

    ref_info = {
        "file":         set_path.name,
        "n_channels":   len(epochs.ch_names),
        "ch_names":     epochs.ch_names,
        "sfreq":        info["sfreq"],
        "custom_ref":   info.get("custom_ref_applied", False),
        "ref_channels": [],
    }

    all_ch_types = {ch: mne.channel_type(info, i)
                    for i, ch in enumerate(info["ch_names"])}
    ref_info["channel_types"] = all_ch_types
    ref_info["meas_date"]     = str(info.get("meas_date", "unknown"))
    ref_info["description"]   = info.get("description", "")

    eeg_data = epochs.get_data()
    ref_info["raw_min_V"]  = float(eeg_data.min())
    ref_info["raw_max_V"]  = float(eeg_data.max())
    ref_info["raw_min_uV"] = float(eeg_data.min() * 1e6)
    ref_info["raw_max_uV"] = float(eeg_data.max() * 1e6)
    ref_info["raw_std_uV"] = float(eeg_data.std() * 1e6)

    return ref_info, epochs


def print_reference_report(ref_info: dict) -> None:
    print(f"\n{'='*70}")
    print(f"  REFERENCE AUDIT: {ref_info['file']}")
    print(f"{'='*70}")
    print(f"  Channels          : {ref_info['n_channels']}")
    print(f"  Sampling freq     : {ref_info['sfreq']} Hz")
    print(f"  Custom ref applied: {ref_info['custom_ref']}")
    print(f"\n  Raw amplitude range (as stored in file):")
    print(f"    Min : {ref_info['raw_min_V']:.6f} V  =  {ref_info['raw_min_uV']:.2f} uV")
    print(f"    Max : {ref_info['raw_max_V']:.6f} V  =  {ref_info['raw_max_uV']:.2f} uV")
    print(f"    Std : {ref_info['raw_std_uV']:.2f} uV")
    print()

    max_uv = abs(ref_info["raw_max_uV"])
    if max_uv > 10000:
        print("  WARNING: amplitudes > 10,000 uV -- data may already be in uV")
        print("           and the x1e6 conversion made them huge.")
    elif max_uv < 0.01:
        print("  WARNING: amplitudes < 0.01 uV -- data may be stored as raw ADC")
    elif 1 < max_uv < 5000:
        print("  OK: amplitude range looks like Volts (typical EEG: 1-200 uV after x1e6)")
    else:
        print(f"  ?: amplitude range: {max_uv:.2f} uV -- check manually")

    print()
    print("  Channel types in file:")
    unique_types = {}
    for ch, ctype in ref_info["channel_types"].items():
        unique_types.setdefault(ctype, []).append(ch)
    for ctype, chs in sorted(unique_types.items()):
        print(f"    {ctype:10s}: {', '.join(chs[:6])}"
              f"{'...' if len(chs) > 6 else ''} ({len(chs)} total)")


# ==============================================================================
# BLOCK 2 — ERP EXTRACTOR UNDER DIFFERENT REFERENCES
# ==============================================================================

def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def erp_under_reference(
    epochs_orig,
    labeled_csv: Path,
    ref_label: str,
    ref_setting,
) -> dict | None:
    import mne
    mne.set_log_level("ERROR")

    epochs = epochs_orig.copy()

    if ref_setting is not None:
        try:
            if ref_setting == "average":
                epochs.set_eeg_reference("average", projection=False, verbose=False)
            else:
                epochs.set_eeg_reference(ref_setting, projection=False, verbose=False)
        except Exception as e:
            print(f"    WARNING [{ref_label}]: could not apply reference -- {e}")
            return None

    epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
    epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
    eeg    = epochs.get_data() * 1e6
    times  = epochs.times

    n400_chs = resolve_channels(epochs.ch_names, N400_CHANNELS)
    p600_chs = resolve_channels(epochs.ch_names, P600_CHANNELS)
    n400_idx = [epochs.ch_names.index(c) for c in n400_chs]
    p600_idx = [epochs.ch_names.index(c) for c in p600_chs]

    t_n0, t_n1 = time_to_idx(times, N400_TMIN, N400_TMAX)
    t_p0, t_p1 = time_to_idx(times, P600_TMIN, P600_TMAX)

    df = pd.read_csv(labeled_csv)
    df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

    result = {"ref": ref_label, "n400_chs": n400_chs, "p600_chs": p600_chs}
    for cond in KEEP_CONDITIONS:
        idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
        idx = idx[idx < eeg.shape[0]]
        if len(idx) == 0:
            continue
        erp  = eeg[idx].mean(axis=0)
        n400 = erp[n400_idx, t_n0:t_n1].mean()
        p600 = erp[p600_idx, t_p0:t_p1].mean()
        result[f"n400_{cond}"] = round(float(n400), 4)
        result[f"p600_{cond}"] = round(float(p600), 4)

    return result


def print_erp_comparison(results: list[dict]) -> None:
    print(f"\n{'='*70}")
    print(f"  ERP WINDOW MEANS UNDER EACH REFERENCE")
    print(f"{'='*70}")

    header = f"  {'Reference':<18}  {'N400(wf)':>9}  {'N400(sem)':>10}  " \
             f"{'N400(syn)':>10}  |  {'P600(wf)':>9}  {'P600(sem)':>10}  {'P600(syn)':>10}"
    print(header)
    print(f"  {'-'*18}  {'-'*9}  {'-'*10}  {'-'*10}  |  {'-'*9}  {'-'*10}  {'-'*10}")

    def fmt(v):
        return f"{v:>+9.3f}" if isinstance(v, float) else f"{'n/a':>9}"

    for r in results:
        if r is None:
            continue
        print(f"  {r['ref']:<18}  {fmt(r.get('n400_well_formed'))}  "
              f"{fmt(r.get('n400_semantically_implausible'))}  "
              f"{fmt(r.get('n400_syntactically_invalid'))}  |  "
              f"{fmt(r.get('p600_well_formed'))}  "
              f"{fmt(r.get('p600_semantically_implausible'))}  "
              f"{fmt(r.get('p600_syntactically_invalid'))}")

    print()
    print("  Expected ERP directions:")
    print("    N400: sem < wf  (semantic violations MORE NEGATIVE)")
    print("    P600: syn > wf  (syntactic violations MORE POSITIVE)")
    print()

    for r in results:
        if r is None:
            continue
        n_diff = (r.get("n400_semantically_implausible", 0) or 0) - (r.get("n400_well_formed", 0) or 0)
        p_diff = (r.get("p600_syntactically_invalid", 0) or 0) - (r.get("p600_well_formed", 0) or 0)
        n_ok, p_ok = n_diff < 0, p_diff > 0
        mark = "BOTH CORRECT" if (n_ok and p_ok) else \
               "N400 only" if n_ok else "P600 only" if p_ok else "both reversed"
        print(f"  {r['ref']:<18}  N400: {'OK' if n_ok else 'X'}   "
              f"P600: {'OK' if p_ok else 'X'}   [{mark}]")


# ==============================================================================
# BLOCK 3 — MASTOID CHANNEL FINDER
# ==============================================================================

def find_mastoid_channels(ch_names: list[str]) -> list[str]:
    candidates = ["TP9", "TP10", "A1", "A2", "M1", "M2",
                  "LM", "RM", "EXG1", "EXG2", "EXG3", "EXG4"]
    avail_upper = {c.upper(): c for c in ch_names}
    return [avail_upper[c] for c in candidates if c in avail_upper]


# ==============================================================================
# BLOCK 4 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Reference audit for EEG .set files")
    p.add_argument("--subject",      default="sub-001")
    p.add_argument("--all-subjects", action="store_true",
                   help="Run on ALL PASS subjects (54), not just the first 5")
    p.add_argument("--subjects",     nargs="+", default=None,
                   help="Run on a custom subject list, e.g. just the Novice group")
    p.add_argument("--data-dir",     default=str(DATA_DIR))
    p.add_argument("--labeled-dir",  default=str(LABELED_DIR))
    p.add_argument("--pass-list",    default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",   default=str(AUDIT_DIR))
    return p.parse_args()


def process_one_subject(subject: str, data_dir: Path, labeled_dir: Path,
                         verbose: bool = True) -> list[dict] | None:
    import mne
    mne.set_log_level("ERROR")

    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
    if not set_files:
        print(f"  SKIP {subject} -- no .set file found")
        return None

    csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not csv_path.exists():
        print(f"  SKIP {subject} -- labeled_trial_table.csv not found")
        return None

    set_path = set_files[0]
    ref_info, epochs_orig = check_reference(set_path)
    if verbose:
        print_reference_report(ref_info)

    mastoid_chs = find_mastoid_channels(epochs_orig.ch_names)
    if verbose:
        print(f"  Mastoid channels found: {mastoid_chs if mastoid_chs else 'NONE'}")

    references = [("as-is (original)", None), ("average ref", "average")]
    if mastoid_chs:
        references.append((f"mastoid ({','.join(mastoid_chs)})", mastoid_chs))

    results = []
    for ref_label, ref_setting in references:
        r = erp_under_reference(epochs_orig, csv_path, ref_label, ref_setting)
        results.append(r)

    return results


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  EEG REFERENCE AUDIT")
    print(f"{'='*70}")

    if args.subjects:
        subjects = args.subjects
        print(f"  Running on custom subject list: {len(subjects)} subjects")
    elif args.all_subjects:
        pass_path = Path(args.pass_list)
        if not pass_path.exists():
            print(f"  ERROR: {pass_path} not found")
            sys.exit(1)
        subjects = [l.strip() for l in pass_path.read_text().splitlines()
                    if l.strip() and not l.startswith("#")]
        print(f"  Running on ALL PASS subjects: {len(subjects)} subjects")
    else:
        subjects = [args.subject]
        print(f"  Running on: {args.subject}")

    if len(subjects) == 1:
        results = process_one_subject(subjects[0], data_dir, labeled_dir)
        if results:
            print_erp_comparison(results)
    else:
        all_results_by_ref = {}
        for i, subject in enumerate(subjects, 1):
            print(f"\n  [{i}/{len(subjects)}] {subject} ...", end=" ", flush=True)
            results = process_one_subject(subject, data_dir, labeled_dir, verbose=False)
            if results is None:
                print("SKIP")
                continue
            print("OK")
            for r in results:
                if r is None:
                    continue
                all_results_by_ref.setdefault(r["ref"], []).append(r)

        print(f"\n{'='*70}")
        print(f"  AVERAGED ACROSS {len(subjects)} SUBJECTS")
        avg_results = []
        for ref_key, rlist in all_results_by_ref.items():
            avg = {"ref": ref_key}
            for cond in KEEP_CONDITIONS:
                for win in ["n400", "p600"]:
                    col = f"{win}_{cond}"
                    vals = [r[col] for r in rlist if col in r]
                    if vals:
                        avg[col] = round(float(np.mean(vals)), 4)
            avg_results.append(avg)

        print_erp_comparison(avg_results)

        summary_df = pd.DataFrame(avg_results)
        summary_df.to_csv(out_dir / "reference_audit_summary.csv", index=False)
        print(f"\n  [SAVED] reference_audit_summary.csv")

    guidance = """
======================================================================
  WHAT TO DO BASED ON THE RESULTS ABOVE
======================================================================
SCENARIO A: "average ref" shows N400 and P600 in correct direction
  -> Data was not average-referenced. Add set_eeg_reference('average')
     to feature extraction scripts, before crop/baseline, and re-run
     Scripts 04-07.

SCENARIO B: "mastoid" reference shows correct direction
  -> Not applicable in this dataset (no mastoid channels present).

SCENARIO C: ALL references show reversed or absent effects
  -> The signal is genuinely absent -- not a referencing artifact.
     The LAN finding and absent N400 are real properties of the data.

SCENARIO D: "as-is" already shows correct direction
  -> Current reference is fine; the reversed P600 is real.
======================================================================
"""
    (out_dir / "reference_guidance.txt").write_text(guidance, encoding="utf-8")
    print(guidance)
    print(f"  [SAVED] reference_guidance.txt -> {out_dir}")


if __name__ == "__main__":
    main()