#!/usr/bin/env python3
"""
expertise_condition_interaction_test.py

FORMAL EXPERTISE x CONDITION INTERACTION TEST
================================================
Tests whether the LAN effect (syntactic - well-formed) genuinely
DIFFERS between Expert and Novice groups, rather than relying on the
fallacious "significant in one group, not in the other" comparison.

METHOD 1 (primary): Independent-samples t-test on per-subject
difference scores (syntactic - well_formed). In a design with one
within-subject factor (condition) and one between-subject factor
(group), this IS the interaction test -- if the difference score
itself doesn't differ between groups, there is no interaction,
regardless of whether each group's difference is individually
significant against zero.

METHOD 2 (cross-check): Full 2x2 mixed ANOVA (Group x Condition),
reported for the same conclusion via a different route. Requires
pingouin (pip install pingouin --break-system-packages if missing).

INPUT:
  Raw .set files + labeled trial tables (recomputes LAN amplitude
  per subject directly, same as prior ERP scripts).

OUTPUT:
  outputs/expertise_analysis/interaction_test_report.txt
  outputs/expertise_analysis/interaction_test_data.csv

USAGE:
  python expertise_condition_interaction_test.py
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
OUT_DIR     = BASE_DIR / "outputs" / "expertise_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)
NON_EEG    = ["LIO", "ROC"]

LAN_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
LAN_TMIN, LAN_TMAX = 0.300, 0.500

KEEP_CONDITIONS = ["well_formed", "syntactically_invalid"]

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


def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def lan_amplitudes_for_subject(subject):
    import mne
    mne.set_log_level("ERROR")

    eeg_dir   = DATA_DIR / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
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


def main():
    pass_path = BATCH_DIR / "pass_subjects.txt"
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]

    rows = []
    for i, sub in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {sub} ...", end=" ", flush=True)
        result = lan_amplitudes_for_subject(sub)
        if result is None:
            print("SKIP")
            continue
        diff = result["syntactically_invalid"] - result["well_formed"]
        rows.append({
            "subject": sub,
            "group": EXPERTISE_MAP.get(sub, "Unknown"),
            "wf": result["well_formed"],
            "syn": result["syntactically_invalid"],
            "diff_syn_minus_wf": diff,
        })
        print(f"OK  diff={diff:+.3f}")

    df = pd.DataFrame(rows)
    df = df[df["group"].isin(["Expert", "Novice"])].reset_index(drop=True)
    df.to_csv(OUT_DIR / "interaction_test_data.csv", index=False)

    expert_diff = df[df["group"] == "Expert"]["diff_syn_minus_wf"].values
    novice_diff = df[df["group"] == "Novice"]["diff_syn_minus_wf"].values

    t_stat, p_val = stats.ttest_ind(expert_diff, novice_diff, equal_var=False)
    pooled_std = np.sqrt(((len(expert_diff)-1)*expert_diff.std(ddof=1)**2 +
                           (len(novice_diff)-1)*novice_diff.std(ddof=1)**2) /
                          (len(expert_diff)+len(novice_diff)-2))
    cohens_d = (expert_diff.mean() - novice_diff.mean()) / pooled_std

    lines = []
    lines.append("=" * 70)
    lines.append("FORMAL EXPERTISE x CONDITION INTERACTION TEST")
    lines.append("=" * 70)
    lines.append(f"\nExpert  n={len(expert_diff)}: mean diff = {expert_diff.mean():+.3f} uV "
                 f"(SD={expert_diff.std(ddof=1):.3f})")
    lines.append(f"Novice  n={len(novice_diff)}: mean diff = {novice_diff.mean():+.3f} uV "
                 f"(SD={novice_diff.std(ddof=1):.3f})")
    lines.append(f"\nMETHOD 1 — Independent-samples t-test on difference scores")
    lines.append(f"(this IS the group x condition interaction test)")
    lines.append(f"  Welch's t = {t_stat:.4f}, p = {p_val:.4f}, d = {cohens_d:.4f}")
    lines.append(f"  {'SIGNIFICANT interaction' if p_val < 0.05 else 'NO significant interaction'}")
    lines.append("")

    try:
        import pingouin as pg

        long_df = pd.melt(
            df, id_vars=["subject", "group"], value_vars=["wf", "syn"],
            var_name="condition", value_name="amplitude"
        )
        aov = pg.mixed_anova(
            data=long_df, dv="amplitude", within="condition",
            between="group", subject="subject"
        )
        lines.append("METHOD 2 — Full 2x2 mixed ANOVA (cross-check)")
        lines.append(f"  Columns returned by this pingouin version: {list(aov.columns)}")
        lines.append(aov.to_string(index=False))
        interaction_row = aov[aov["Source"].str.contains("Interaction", case=False)]
        if len(interaction_row) > 0:
            # Column name for the p-value differs across pingouin versions
            # (e.g. "p-unc", "p-GG-corr", "P-val"). Find it dynamically
            # instead of hardcoding one name.
            p_col_candidates = [c for c in aov.columns
                                 if c.lower() in ("p-unc", "p-gg-corr", "p-val", "p-value", "pval")]
            if p_col_candidates:
                p_col = p_col_candidates[0]
                inter_p = interaction_row[p_col].values[0]
                lines.append(f"\n  Interaction term p ({p_col}) = {inter_p:.4f}  "
                             f"{'SIGNIFICANT' if inter_p < 0.05 else 'NOT significant'}")
            else:
                lines.append(f"\n  Could not auto-detect the p-value column for this "
                             f"pingouin version. See the full table above and read "
                             f"the interaction row's p-value manually.")
    except ImportError:
        lines.append("METHOD 2 — SKIPPED (pingouin not installed)")
        lines.append("  Install with: pip install pingouin --break-system-packages")

    lines.append("")
    lines.append("=" * 70)
    lines.append("INTERPRETATION")
    lines.append("=" * 70)
    lines.append(
        "If Method 1 (and Method 2, if run) show a NON-significant\n"
        "interaction, this means: the LAN effect size difference between\n"
        "Expert and Novice groups is not itself statistically reliable,\n"
        "even though the effect reached significance in Experts alone and\n"
        "not in Novices. This is the correct, conservative conclusion --\n"
        "'significant in one group, not the other' does NOT by itself\n"
        "demonstrate a true group difference, and should not be reported\n"
        "as if it does."
    )

    report = "\n".join(lines)
    print(f"\n{report}")
    (OUT_DIR / "interaction_test_report.txt").write_text(report, encoding="utf-8")
    print(f"\n[SAVED] interaction_test_report.txt")
    print(f"[SAVED] interaction_test_data.csv")


if __name__ == "__main__":
    main()