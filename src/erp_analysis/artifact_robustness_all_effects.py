#!/usr/bin/env python3
"""
artifact_robustness_all_effects.py

Reruns every primary ERP comparison on the 44 participants retained
under the stricter artifact criterion (the same list used for the
topomap), with trial-level rejection (+-150 uV at any channel) applied
to each participant's trials before averaging.

Comparisons (all paired t-tests, same definitions as Table 2):
  1. LAN window   300-500 ms, Fz/FC1/FC2/Cz   syntactic - wf   (row a)
  2. LAN window   300-500 ms, Fz/FC1/FC2/Cz   semantic  - wf   (row b)
  3. P600 window  500-800 ms, Cz/CP1/CP2/Pz   syntactic - wf   (row c)
  4. P600 window  500-800 ms, Cz/CP1/CP2/Pz   semantic  - wf   (row d)
  5. Pz           500-800 ms, Pz              wf - syntactic   (row i)
  6. Pz           500-800 ms, Pz              wf - semantic    (row j)

Each cleaned result is printed next to its n=54 value, with a verdict
on whether the direction and significance (p < .05) are preserved.

INPUT:
  outputs/topography/topomap_included_subjects_n44.txt  (one subject per line)
  data/<sub>/eeg/*.set and outputs/labeled/<sub>_labeled_trial_table.csv

OUTPUT:
  outputs/robustness/artifact_robustness_all_effects.txt
  outputs/robustness/artifact_robustness_all_effects.csv
  outputs/robustness/artifact_robustness_per_subject.csv

USAGE:
  python artifact_robustness_all_effects.py
  python artifact_robustness_all_effects.py --subject-list path/to/list.txt
  python artifact_robustness_all_effects.py --no-trial-rejection
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR    = Path("/project/srnepal/eeg-code-anamolies")
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
OUT_DIR     = BASE_DIR / "outputs" / "robustness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LIST = BASE_DIR / "outputs" / "topography" / "topomap_included_subjects_n44.txt"

TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)
NON_EEG    = ["LIO", "ROC"]
TRIAL_REJECT_UV = 150.0
MIN_TRIALS = 5

LAN_CHANNELS  = ["Fz", "FC1", "FC2", "Cz"]
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
PZ_CHANNEL    = ["Pz"]
LAN_WIN  = (0.300, 0.500)
P600_WIN = (0.500, 0.800)

CONDS = {"wf": "well_formed",
         "sem": "semantically_implausible",
         "syn": "syntactically_invalid"}

# n = 54 values (Table 2) used for side-by-side comparison
ORIGINAL = {
    "LAN  syn - wf":  dict(diff=-1.76, t=-4.05, p=0.000166, d=-0.55),
    "LAN  sem - wf":  dict(diff=-0.05, t=-0.11, p=0.912,    d=-0.02),
    "P600 syn - wf":  dict(diff=-1.21, t=-2.51, p=0.015,    d=-0.34),
    "P600 sem - wf":  dict(diff=-0.15, t=-0.24, p=0.809,    d=-0.03),
    "Pz   wf - syn":  dict(diff=+1.44, t=+2.42, p=0.019,    d=+0.33),
    "Pz   wf - sem":  dict(diff=+0.66, t=+0.89, p=0.377,    d=+0.12),
}


def time_idx(times, win):
    return (int(np.searchsorted(times, win[0], "left")),
            int(np.searchsorted(times, win[1], "right")))


def resolve(available, targets):
    up = {c.upper(): c for c in available}
    return [up[t.upper()] for t in targets if t.upper() in up]


def load_subject(subject, reject):
    """Return {cond: {'lan':..,'p600':..,'pz':..}} or (None, reason)."""
    import mne
    mne.set_log_level("ERROR")

    set_files = list((DATA_DIR / subject / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{subject}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        return None, "missing files"

    epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
    drop = [c for c in NON_EEG if c in epochs.ch_names]
    if drop:
        epochs.drop_channels(drop)
    epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
    epochs.apply_baseline(BASELINE, verbose=False)
    eeg   = epochs.get_data() * 1e6
    times = epochs.times
    chs   = epochs.ch_names

    lan_idx  = [chs.index(c) for c in resolve(chs, LAN_CHANNELS)]
    p600_idx = [chs.index(c) for c in resolve(chs, P600_CHANNELS)]
    pz_idx   = [chs.index(c) for c in resolve(chs, PZ_CHANNEL)]
    l0, l1 = time_idx(times, LAN_WIN)
    p0, p1 = time_idx(times, P600_WIN)

    df = pd.read_csv(csv_path)
    out = {}
    for key, cond in CONDS.items():
        idx = df[df["condition"] == cond]["epoch2_id"].dropna().astype(int).values
        idx = idx[idx < eeg.shape[0]]
        trials = eeg[idx]
        n_total = len(trials)
        if reject and n_total:
            keep = np.all(np.abs(trials) < TRIAL_REJECT_UV, axis=(1, 2))
            trials = trials[keep]
        if len(trials) < MIN_TRIALS:
            return None, f"{key}: only {len(trials)} clean trials"
        erp = trials.mean(axis=0)
        out[key] = {
            "lan":  float(erp[lan_idx, l0:l1].mean()),
            "p600": float(erp[p600_idx, p0:p1].mean()),
            "pz":   float(erp[pz_idx, p0:p1].mean()),
            "n_kept": int(len(trials)), "n_total": int(n_total),
        }
    return out, "ok"


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    diff = a - b
    n = len(diff)
    t, p = stats.ttest_1samp(diff, 0.0)
    d = diff.mean() / diff.std(ddof=1)
    lo, hi = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=stats.sem(diff))
    return dict(n=n, diff=diff.mean(), t=t, p=p, d=d, ci_lo=lo, ci_hi=hi)


def verdict(new, orig):
    same_sign = np.sign(new["diff"]) == np.sign(orig["diff"])
    sig_new, sig_old = new["p"] < 0.05, orig["p"] < 0.05
    if same_sign and sig_new == sig_old:
        return "preserved (same direction, same significance)"
    if same_sign:
        return ("direction preserved, significance CHANGED "
                f"({'sig' if sig_old else 'n.s.'} -> {'sig' if sig_new else 'n.s.'})")
    return "direction CHANGED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject-list", default=str(DEFAULT_LIST))
    ap.add_argument("--no-trial-rejection", action="store_true",
                    help="use the 44-subject list only, without trial-level rejection")
    args = ap.parse_args()
    reject = not args.no_trial_rejection

    list_path = Path(args.subject_list)
    if not list_path.exists():
        print(f"ERROR: {list_path} not found.\n"
              f"Save the topomap script's included-subject list there first, "
              f"or pass --subject-list.")
        return
    subjects = [l.strip() for l in list_path.read_text().splitlines() if l.strip()]
    print(f"Subjects in list: {len(subjects)}   "
          f"trial rejection: {'ON (+-%d uV)' % TRIAL_REJECT_UV if reject else 'OFF'}\n")

    rows, skipped = [], []
    for i, sub in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {sub} ...", end=" ", flush=True)
        res, why = load_subject(sub, reject)
        if res is None:
            print(f"SKIP ({why})")
            skipped.append(f"{sub}: {why}")
            continue
        print("OK")
        row = {"subject": sub}
        for k in CONDS:
            row[f"{k}_lan"], row[f"{k}_p600"], row[f"{k}_pz"] = (
                res[k]["lan"], res[k]["p600"], res[k]["pz"])
            row[f"{k}_trials_kept"] = res[k]["n_kept"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "artifact_robustness_per_subject.csv", index=False)

    tests = {
        "LAN  syn - wf": paired(df["syn_lan"],  df["wf_lan"]),
        "LAN  sem - wf": paired(df["sem_lan"],  df["wf_lan"]),
        "P600 syn - wf": paired(df["syn_p600"], df["wf_p600"]),
        "P600 sem - wf": paired(df["sem_p600"], df["wf_p600"]),
        "Pz   wf - syn": paired(df["wf_pz"],    df["syn_pz"]),
        "Pz   wf - sem": paired(df["wf_pz"],    df["sem_pz"]),
    }

    lines = ["=" * 78,
             f"ARTIFACT-CLEANED ROBUSTNESS (n = {len(df)} participants)",
             f"Trial-level rejection: {'ON, +-%d uV' % TRIAL_REJECT_UV if reject else 'OFF'}",
             "=" * 78, ""]
    csv_rows = []
    for name, r in tests.items():
        o = ORIGINAL[name]
        v = verdict(r, o)
        lines += [
            name,
            f"  cleaned  n={r['n']}: diff={r['diff']:+.3f} uV  t({r['n']-1})={r['t']:+.3f}  "
            f"p={r['p']:.6f}  d={r['d']:+.3f}  95% CI [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
            f"  n=54   : diff={o['diff']:+.2f} uV  t(53)={o['t']:+.2f}  "
            f"p={o['p']:.6f}  d={o['d']:+.2f}",
            f"  -> {v}", ""]
        csv_rows.append({"comparison": name, **r, "verdict": v})

    if skipped:
        lines += ["Skipped participants:"] + [f"  {s}" for s in skipped] + [""]

    lines += [
        "CHECK: the LAN row should match the earlier n=44 LAN result",
        "(diff -1.49 uV, t(43) -3.55, p 0.000959, d -0.53). If it differs, the",
        "earlier run did not apply the same trial-level rejection; report the",
        "numbers from THIS script for all rows so the section is internally consistent.",
        "=" * 78]

    report = "\n".join(lines)
    print("\n" + report)
    (OUT_DIR / "artifact_robustness_all_effects.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "artifact_robustness_all_effects.csv", index=False)
    print("\n[SAVED] artifact_robustness_all_effects.txt / .csv / artifact_robustness_per_subject.csv")


if __name__ == "__main__":
    main()