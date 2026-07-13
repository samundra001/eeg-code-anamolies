#!/usr/bin/env python3
"""
Extracts 10 ERP features per trial for all PASS subjects.
Excludes doubly_anomalous trials.

Features: early_mean, n400_mean, n400_peak_amp, n400_peak_lat_ms,
broad_n400_mean, p600_mean, p600_peak_amp, p600_peak_lat_ms,
lan_mean, right_frontal_mean.

Clusters: N400=[Fz,FC1,FC2,Cz] P600=[Cz,CP1,CP2,Pz] LAN=[F3,FC1] R.frontal=[F4,FC2]
(fallback clusters — FCz/CPz not present in this 34-channel cap)

Windows: early 100-300ms, N400 300-500ms, broad N400 200-600ms, P600 500-800ms

Output: outputs/features_extended/{X_features.npy, y_labels.npy,
trial_metadata.csv, feature_summary.txt, channel_list.txt}

Labels: 0=well_formed 1=semantically_implausible 2=syntactically_invalid

Usage: python 06_feature_extraction_extended.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── CONFIG ────────────────────────────────────────────────────────────────

SCRIPTS_DIR   = Path(__file__).parent.parent
BASE_DIR      = SCRIPTS_DIR.parent
DATA_DIR      = BASE_DIR / "data"
OUTPUT_BASE   = BASE_DIR / "outputs"
LABELED_DIR   = OUTPUT_BASE / "labeled"
BATCH_DIR     = OUTPUT_BASE / "batch"
FEATURES_DIR  = OUTPUT_BASE / "features_extended"

TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

# No montage / interpolation / re-referencing here — FCz and CPz were never
# recorded on this cap, so they can't be marked "bad" and interpolated.
# Fallback clusters below are the confirmed correct substitute.
N400_PRIMARY   = ["Fz", "FCz", "Cz"]
N400_FALLBACK  = ["Fz", "FC1", "FC2", "Cz"]

P600_PRIMARY   = ["Cz", "CPz", "Pz"]
P600_FALLBACK  = ["Cz", "CP1", "CP2", "Pz"]

LAN_CHANNELS      = ["F3", "FC1"]
RIGHT_FP_CHANNELS = ["F4", "FC2"]

EARLY_TMIN, EARLY_TMAX           = 0.100, 0.300
N400_TMIN, N400_TMAX             = 0.300, 0.500
BROAD_N400_TMIN, BROAD_N400_TMAX = 0.200, 0.600
P600_TMIN, P600_TMAX             = 0.500, 0.800

FEATURE_NAMES = [
    "early_mean", "n400_mean", "n400_peak_amp", "n400_peak_lat_ms",
    "broad_n400_mean", "p600_mean", "p600_peak_amp", "p600_peak_lat_ms",
    "lan_mean", "right_frontal_mean",
]

ARTIFACT_THRESHOLD_UV = 100.0  # applied to amplitude features only, not latency

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]
LABEL_MAP = {"well_formed": 0, "semantically_implausible": 1, "syntactically_invalid": 2}


# ── SUBJECT / FILE HELPERS ───────────────────────────────────────────────

def load_pass_subjects(pass_list_path: Path) -> list[str]:
    if not pass_list_path.exists():
        print(f"\n  ERROR: pass_subjects.txt not found at {pass_list_path}")
        sys.exit(1)
    subjects = [
        l.strip() for l in pass_list_path.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    if not subjects:
        print("  ERROR: pass_subjects.txt is empty.")
        sys.exit(1)
    return subjects


def find_subject_files(subject: str, data_dir: Path, labeled_dir: Path):
    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set")) if eeg_dir.exists() else []
    set_path  = set_files[0] if set_files else None
    csv_path  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    return set_path, csv_path if csv_path.exists() else None


# ── CHANNEL / TIME RESOLUTION ────────────────────────────────────────────

def resolve_channels(available, primary, fallback, name):
    avail_set   = set(available)
    avail_upper = {ch.upper(): ch for ch in available}

    def find(target_list):
        return [
            ch if ch in avail_set else avail_upper.get(ch.upper())
            for ch in target_list
            if ch in avail_set or ch.upper() in avail_upper
        ]

    primary_match = find(primary)
    if len(primary_match) == len(primary):
        return primary_match, "primary"

    fallback_match = find(fallback)
    if len(fallback_match) > len(primary_match):
        missing = [c for c in fallback if c not in avail_set and c.upper() not in avail_upper]
        if missing:
            print(f"    NOTE: {name} fallback still missing {missing}, using: {fallback_match}")
        return fallback_match, "fallback"

    if primary_match:
        missing = [c for c in primary if c not in avail_set and c.upper() not in avail_upper]
        print(f"    NOTE: {name} missing {missing}, partial: {primary_match}")
        return primary_match, "partial"

    raise ValueError(f"No channels found for {name}. Available: {available[:20]}")


def resolve_fixed_channels(available, target, name):
    avail_set   = set(available)
    avail_upper = {ch.upper(): ch for ch in available}
    matched, missing = [], []
    for ch in target:
        if ch in avail_set:
            matched.append(ch)
        elif ch.upper() in avail_upper:
            matched.append(avail_upper[ch.upper()])
        else:
            missing.append(ch)
    if missing:
        print(f"    NOTE: {name} missing {missing}, using: {matched}")
    if not matched:
        raise ValueError(f"No channels at all found for {name}: {target}")
    return matched


def time_to_idx(times: np.ndarray, tmin: float, tmax: float) -> tuple[int, int]:
    return (
        int(np.searchsorted(times, tmin, side="left")),
        int(np.searchsorted(times, tmax, side="right")),
    )


def run_channel_diagnostic(set_path: Path, output_dir: Path) -> list[str]:
    import mne
    mne.set_log_level("ERROR")

    epochs   = mne.read_epochs_eeglab(str(set_path), verbose=False)
    ch_names = epochs.ch_names
    times    = epochs.times

    print(f"  sfreq={epochs.info['sfreq']}Hz  n_ch={len(ch_names)}  "
          f"epoch={times[0]:.3f}s to {times[-1]:.3f}s")

    avail = set(ch_names)
    for label, chs in [
        ("N400 primary", N400_PRIMARY), ("N400 fallback", N400_FALLBACK),
        ("P600 primary", P600_PRIMARY), ("P600 fallback", P600_FALLBACK),
        ("LAN", LAN_CHANNELS), ("Right frontal", RIGHT_FP_CHANNELS),
    ]:
        statuses = [f"{c}:{'OK' if c in avail else 'MISS'}" for c in chs]
        print(f"  {label:<18}: {' '.join(statuses)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "channel_list.txt").write_text(
        "\n".join([f"sfreq={epochs.info['sfreq']}", f"n_channels={len(ch_names)}", ""] + ch_names),
        encoding="utf-8"
    )
    return ch_names


# ── PER-SUBJECT FEATURE EXTRACTION ───────────────────────────────────────

def extract_subject_features(subject, set_path, csv_path, clusters, verbose=False):
    import mne
    mne.set_log_level("ERROR")

    try:
        epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)

        eeg_all = epochs.get_data() * 1e6  # volts -> microvolts
        times   = epochs.times

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)
        if len(df) == 0:
            print(f"    WARNING: no valid trials for {subject}")
            return None

        epoch_idx = df["epoch2_id"].values.astype(int)
        valid     = epoch_idx < eeg_all.shape[0]
        if not valid.all():
            print(f"    WARNING: {(~valid).sum()} epoch2_id out of range")
            df        = df[valid].reset_index(drop=True)
            epoch_idx = epoch_idx[valid]

        eeg = eeg_all[epoch_idx]

        t_early0, t_early1 = time_to_idx(times, EARLY_TMIN, EARLY_TMAX)
        t_n400_0, t_n400_1 = time_to_idx(times, N400_TMIN, N400_TMAX)
        t_broad0, t_broad1 = time_to_idx(times, BROAD_N400_TMIN, BROAD_N400_TMAX)
        t_p600_0, t_p600_1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        n400_idx = clusters["n400"]
        p600_idx = clusters["p600"]
        lan_idx  = clusters["lan"]
        rfp_idx  = clusters["right_fp"]

        def chan_avg(ch_idx, t0, t1):
            return eeg[:, ch_idx, t0:t1].mean(axis=1)

        early_mean = chan_avg(n400_idx, t_early0, t_early1).mean(axis=1)
        n400_mean  = chan_avg(n400_idx, t_n400_0, t_n400_1).mean(axis=1)

        n400_signal      = chan_avg(n400_idx, t_n400_0, t_n400_1)
        n400_peak_amp    = n400_signal.min(axis=1)
        n400_peak_idx    = n400_signal.argmin(axis=1)
        n400_window_time = times[t_n400_0:t_n400_1]
        n400_peak_lat_ms = n400_window_time[n400_peak_idx] * 1000

        broad_n400_mean = chan_avg(n400_idx, t_broad0, t_broad1).mean(axis=1)
        p600_mean       = chan_avg(p600_idx, t_p600_0, t_p600_1).mean(axis=1)

        p600_signal      = chan_avg(p600_idx, t_p600_0, t_p600_1)
        p600_peak_amp    = p600_signal.max(axis=1)
        p600_peak_idx    = p600_signal.argmax(axis=1)
        p600_window_time = times[t_p600_0:t_p600_1]
        p600_peak_lat_ms = p600_window_time[p600_peak_idx] * 1000

        lan_mean           = chan_avg(lan_idx, t_n400_0, t_n400_1).mean(axis=1)
        right_frontal_mean = chan_avg(rfp_idx, t_n400_0, t_n400_1).mean(axis=1)

        X = np.column_stack([
            early_mean, n400_mean, n400_peak_amp, n400_peak_lat_ms,
            broad_n400_mean, p600_mean, p600_peak_amp, p600_peak_lat_ms,
            lan_mean, right_frontal_mean,
        ]).astype(np.float32)

        y = df["condition"].map(LABEL_MAP).values.astype(np.int32)

        if np.isnan(X).any():
            print(f"    WARNING: NaN in features for {subject} — dropping rows")
            valid = ~np.isnan(X).any(axis=1)
            X, y  = X[valid], y[valid]
            df    = df[valid].reset_index(drop=True)

        # artifact rejection — amplitude columns only, not latency (3, 7)
        amp_cols      = [0, 1, 2, 4, 5, 6, 8, 9]
        artifact_mask = np.all(np.abs(X[:, amp_cols]) < ARTIFACT_THRESHOLD_UV, axis=1)
        n_rejected    = int((~artifact_mask).sum())
        if n_rejected > 0:
            print(f"    [artifact] {n_rejected} trials rejected (>{ARTIFACT_THRESHOLD_UV}uV)")
        X, y, df = X[artifact_mask], y[artifact_mask], df[artifact_mask].reset_index(drop=True)

        metadata = pd.DataFrame({
            "subject": subject, "trial_id": df.index,
            "epoch2_id": df["epoch2_id"].values,
            "condition": df["condition"].values, "label": y,
        })
        for i, fname in enumerate(FEATURE_NAMES):
            metadata[fname] = np.round(X[:, i], 4)

        return X, y, metadata

    except Exception as e:
        import traceback
        print(f"    ERROR: {subject}: {e}")
        traceback.print_exc()
        return None


# ── SUMMARY REPORT ────────────────────────────────────────────────────────

def build_summary_report(X, y, metadata, failed, clusters_info, output_dir):
    sep, dash = "=" * 70, "-" * 70
    lines = [
        sep, "EXTENDED ERP FEATURE EXTRACTION — SUMMARY REPORT", sep, "",
        f"Total trials extracted  : {len(X)}",
        f"Features per trial      : {X.shape[1]}",
        f"Subjects processed      : {metadata['subject'].nunique()}",
        f"Subjects failed/skipped : {len(failed)}",
        "",
        f"N400 : {clusters_info.get('n400_names')}  ({clusters_info.get('n400_strat')})",
        f"P600 : {clusters_info.get('p600_names')}  ({clusters_info.get('p600_strat')})",
        f"LAN  : {clusters_info.get('lan_names')}",
        f"R.fp : {clusters_info.get('rfp_names')}",
        "",
    ]

    lines += [dash, "TRIAL COUNTS PER CONDITION", dash]
    for label, cond in sorted((v, k) for k, v in LABEL_MAP.items()):
        lines.append(f"  {cond:<30} label={label}  n={int((y==label).sum())}")
    lines.append("")

    lines += [dash, "PER-FEATURE MEANS BY CONDITION", dash]
    for i, fname in enumerate(FEATURE_NAMES):
        wf, sem, syn = X[y==0,i].mean(), X[y==1,i].mean(), X[y==2,i].mean()
        unit = "ms" if "lat" in fname else "uV"
        lines.append(f"  {fname:<22}  wf={wf:+8.3f}  sem={sem:+8.3f}  syn={syn:+8.3f} {unit}")
    lines.append("")

    lines += [
        dash, "EXPECTED DIRECTION CHECKS", dash,
        f"  n400 sem<wf?  {'YES' if X[y==1,1].mean() < X[y==0,1].mean() else 'NO (reversed)'}",
        f"  p600 syn>wf?  {'YES' if X[y==2,5].mean() > X[y==0,5].mean() else 'NO (reversed)'}",
        f"  lan  syn<wf?  {'YES' if X[y==2,8].mean() < X[y==0,8].mean() else 'NO'}",
        "",
    ]

    report = "\n".join(lines)
    (output_dir / "feature_summary.txt").write_text(report, encoding="utf-8")
    return report


# ── MAIN ──────────────────────────────────────────────────────────────────

def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extended ERP feature extraction")
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",   default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(FEATURES_DIR))
    p.add_argument("--subjects",    nargs="+", default=None)
    p.add_argument("--verbose",     action="store_true")
    return p.parse_args()


def main() -> None:
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = args.subjects if args.subjects else load_pass_subjects(Path(args.pass_list))
    print(f"\n  Loaded {len(subjects)} subjects")

    first_set = next(
        (find_subject_files(s, data_dir, labeled_dir)[0] for s in subjects
         if find_subject_files(s, data_dir, labeled_dir)[0] is not None),
        None
    )
    if first_set is None:
        print("  ERROR: no .set file found.")
        sys.exit(1)
    first_sub = next(s for s in subjects if find_subject_files(s, data_dir, labeled_dir)[0] is not None)

    print(f"\n  Channel diagnostic on {first_sub}...")
    available = run_channel_diagnostic(first_set, output_dir)

    n400_names, n400_strat = resolve_channels(available, N400_PRIMARY, N400_FALLBACK, "N400")
    p600_names, p600_strat = resolve_channels(available, P600_PRIMARY, P600_FALLBACK, "P600")
    lan_names = resolve_fixed_channels(available, LAN_CHANNELS, "LAN")
    rfp_names = resolve_fixed_channels(available, RIGHT_FP_CHANNELS, "Right frontal")

    print(f"  N400 ({n400_strat}): {n400_names}   P600 ({p600_strat}): {p600_names}")
    print(f"  LAN: {lan_names}   R.frontal: {rfp_names}\n")

    import mne
    mne.set_log_level("ERROR")
    _ep = mne.read_epochs_eeglab(str(first_set), verbose=False)
    _ch = _ep.ch_names

    clusters = {
        "n400": [_ch.index(c) for c in n400_names],
        "p600": [_ch.index(c) for c in p600_names],
        "lan": [_ch.index(c) for c in lan_names],
        "right_fp": [_ch.index(c) for c in rfp_names],
    }
    clusters_info = {
        "n400_names": n400_names, "n400_strat": n400_strat,
        "p600_names": p600_names, "p600_strat": p600_strat,
        "lan_names": lan_names, "rfp_names": rfp_names,
    }

    all_X, all_y, all_meta, failed = [], [], [], []

    for i, subject in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subject} ...", end=" ", flush=True)
        set_path, csv_path = find_subject_files(subject, data_dir, labeled_dir)
        if set_path is None:
            print("SKIP — no .set file"); failed.append(subject); continue
        if csv_path is None:
            print("SKIP — no labeled CSV"); failed.append(subject); continue

        result = extract_subject_features(subject, set_path, csv_path, clusters, verbose=args.verbose)
        if result is None:
            print("FAIL"); failed.append(subject); continue

        X_sub, y_sub, meta_sub = result
        all_X.append(X_sub); all_y.append(y_sub); all_meta.append(meta_sub)
        wf, sem, syn = int((y_sub==0).sum()), int((y_sub==1).sum()), int((y_sub==2).sum())
        print(f"OK  n={len(X_sub):>3}  wf={wf}  sem={sem}  syn={syn}  "
              f"N400={X_sub[:,1].mean():+.2f}uV  P600={X_sub[:,5].mean():+.2f}uV")

    if not all_X:
        print("\n  ERROR: no subjects processed.")
        sys.exit(1)

    X        = np.concatenate(all_X, axis=0)
    y        = np.concatenate(all_y, axis=0)
    metadata = pd.concat(all_meta, ignore_index=True)

    print(f"\n  X shape: {X.shape}   y shape: {y.shape}")
    print(f"  Labels: {dict(zip(*np.unique(y, return_counts=True)))}\n")

    np.save(output_dir / "X_features.npy", X)
    np.save(output_dir / "y_labels.npy", y)
    metadata.to_csv(output_dir / "trial_metadata.csv", index=False)

    report = build_summary_report(X, y, metadata, failed, clusters_info, output_dir)
    print(f"  [SAVED] X_features.npy, y_labels.npy, trial_metadata.csv, feature_summary.txt\n")
    print(report)


if __name__ == "__main__":
    main()