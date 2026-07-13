#!/usr/bin/env python3
"""
21_temporal_dynamics_expertise_v2.py

Same analysis as 21_temporal_dynamics_expertise.py (peak latency of the
syntactic LAN effect by expertise group), but applies the same subject-
level exclusion criterion used in 20_topographic_lan_map_v2.py: any
subject losing more than 15% of trials to a +-150uV rejection threshold
is excluded entirely, rather than including all subjects unfiltered.

This is a SEPARATE, ADDITIONAL check -- it does not modify, overwrite,
or invalidate the original n=54 run. Output files use a "_v2" suffix
specifically so the original results remain untouched for comparison.

Produces:
  outputs/topography/temporal_dynamics_expert_vs_novice_v2.png
  outputs/topography/temporal_dynamics_summary_v2.csv
  outputs/topography/temporal_dynamics_excluded_v2.txt

Run:
    conda activate mne_stable
    python src/21_temporal_dynamics_expertise_v2.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from scipy import stats

mne.set_log_level("ERROR")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path("/project/srnepal/eeg-code-anamolies")
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
BATCH_DIR   = BASE_DIR / "outputs" / "batch"
OUT_DIR     = BASE_DIR / "outputs" / "topography"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE  = (-0.1, 0.0)
NON_EEG   = ["LIO", "ROC"]
COND_SYN  = "syntactically_invalid"
COND_WF   = "well_formed"

LAN_CHANNELS = ["F7", "F3", "FC1", "FC5", "AF3"]

# Same thresholds as 20_topographic_lan_map_v2.py
TRIAL_REJECT_UV     = 150.0
SUBJECT_FLAG_UV      = 30.0
MAX_REJECT_FRACTION  = 0.15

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

pass_path = BATCH_DIR / "pass_subjects.txt"
if pass_path.exists():
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]
else:
    subjects = sorted([d.name for d in DATA_DIR.iterdir()
                       if d.is_dir() and d.name.startswith("sub-")])

experts_all = [s for s in subjects if EXPERTISE_MAP.get(s) == "Expert"]
novices_all = [s for s in subjects if EXPERTISE_MAP.get(s) == "Novice"]
print(f"Before exclusion - Experts: {len(experts_all)}  Novices: {len(novices_all)}")

excluded_log = []


def subject_passes_qc(sub, data, syn_idx, wf_idx):
    syn_trials = data[syn_idx]
    wf_trials  = data[wf_idx]

    syn_keep = np.all(np.abs(syn_trials) < TRIAL_REJECT_UV, axis=(1, 2))
    wf_keep  = np.all(np.abs(wf_trials)  < TRIAL_REJECT_UV, axis=(1, 2))

    n_rejected  = int((~syn_keep).sum() + (~wf_keep).sum())
    total       = len(syn_trials) + len(wf_trials)
    reject_frac = n_rejected / total if total > 0 else 1.0

    if reject_frac > MAX_REJECT_FRACTION:
        excluded_log.append(f"{sub}: EXCLUDED - {reject_frac:.1%} trials rejected")
        return None, None

    syn_clean = syn_trials[syn_keep]
    wf_clean  = wf_trials[wf_keep]

    if len(syn_clean) < 5 or len(wf_clean) < 5:
        excluded_log.append(f"{sub}: EXCLUDED - too few clean trials")
        return None, None

    syn_avg = syn_clean.mean(axis=0)
    wf_avg  = wf_clean.mean(axis=0)

    if np.abs(syn_avg).max() > SUBJECT_FLAG_UV or np.abs(wf_avg).max() > SUBJECT_FLAG_UV:
        excluded_log.append(f"{sub}: EXCLUDED - subject average exceeds +-{SUBJECT_FLAG_UV}uV")
        return None, None

    return syn_clean, wf_clean


def collect_group(subject_list, group_name):
    diff_curves = []
    times_ref   = None
    lan_ch_used = None
    kept_subjects = []

    for sub in subject_list:
        set_files = list((DATA_DIR / sub / "eeg").glob("*.set"))
        csv_path  = LABELED_DIR / f"{sub}_labeled_trial_table.csv"
        if not set_files or not csv_path.exists():
            continue

        try:
            epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
            drop   = [c for c in NON_EEG if c in epochs.ch_names]
            if drop:
                epochs.drop_channels(drop)
            epochs.set_montage("standard_1020", on_missing="ignore")
            epochs.apply_baseline(BASELINE)

            data  = epochs.get_data() * 1e6
            times = epochs.times

            df      = pd.read_csv(csv_path)
            syn_idx = df[df["condition"] == COND_SYN]["epoch2_id"].dropna().astype(int).tolist()
            wf_idx  = df[df["condition"] == COND_WF ]["epoch2_id"].dropna().astype(int).tolist()
            n_ep    = data.shape[0]
            syn_idx = [i for i in syn_idx if i < n_ep]
            wf_idx  = [i for i in wf_idx  if i < n_ep]

            if len(syn_idx) < 5 or len(wf_idx) < 5:
                continue

            syn_clean, wf_clean = subject_passes_qc(sub, data, syn_idx, wf_idx)
            if syn_clean is None:
                print(f"  [EXCLUDE] {sub}")
                continue

            ch_names = epochs.ch_names
            lan_ch   = [c for c in LAN_CHANNELS if c in ch_names]
            lan_idx  = [ch_names.index(c) for c in lan_ch]

            syn_erp  = syn_clean.mean(axis=0)
            wf_erp   = wf_clean.mean(axis=0)
            diff     = syn_erp - wf_erp

            diff_lan = diff[lan_idx, :].mean(axis=0)
            diff_curves.append(diff_lan)
            kept_subjects.append(sub)

            if times_ref is None:
                times_ref   = times
                lan_ch_used = lan_ch

        except Exception as e:
            print(f"  Error {sub}: {e}")
            continue

    print(f"  {group_name}: {len(diff_curves)} subjects kept after QC (of {len(subject_list)})")
    return np.array(diff_curves), times_ref, lan_ch_used, kept_subjects


print("\nCollecting Expert group (with artifact-based exclusion)...")
expert_curves, times, lan_ch, experts_kept = collect_group(experts_all, "Expert")

print("Collecting Novice group (with artifact-based exclusion)...")
novice_curves, _, _, novices_kept = collect_group(novices_all, "Novice")

if excluded_log:
    (OUT_DIR / "temporal_dynamics_excluded_v2.txt").write_text(
        "\n".join(excluded_log), encoding="utf-8")
    print(f"\n[SAVED] temporal_dynamics_excluded_v2.txt ({len(excluded_log)} entries)")

times_ms = times * 1000

def mean_se(curves):
    m  = curves.mean(axis=0)
    se = curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
    return m, se

exp_mean, exp_se = mean_se(expert_curves)
nov_mean, nov_se = mean_se(novice_curves)

win = (times_ms >= 200) & (times_ms <= 700)

exp_peak_idx = np.argmin(exp_mean[win])
nov_peak_idx = np.argmin(nov_mean[win])
exp_peak_ms  = times_ms[win][exp_peak_idx]
nov_peak_ms  = times_ms[win][nov_peak_idx]
exp_peak_amp = exp_mean[win][exp_peak_idx]
nov_peak_amp = nov_mean[win][nov_peak_idx]

print(f"\n=== v2 RESULTS (n={len(experts_kept)}/{len(novices_kept)}, artifact-excluded) ===")
print(f"Expert peak: {exp_peak_ms:.0f}ms  ({exp_peak_amp:+.3f}uV)")
print(f"Novice peak: {nov_peak_ms:.0f}ms  ({nov_peak_amp:+.3f}uV)")
print(f"\n=== COMPARE AGAINST ORIGINAL n=54 RESULT ===")
print(f"Original: Expert 332ms (-2.528uV)  |  Novice 340ms (-2.039uV)")
print(f"v2 (n={len(experts_kept)}/{len(novices_kept)}): Expert {exp_peak_ms:.0f}ms ({exp_peak_amp:+.3f}uV)  |  "
      f"Novice {nov_peak_ms:.0f}ms ({nov_peak_amp:+.3f}uV)")

n_times = len(times_ms)
t_vals  = np.zeros(n_times)
p_vals  = np.ones(n_times)

for t in range(n_times):
    if len(expert_curves) > 1 and len(novice_curves) > 1:
        t_vals[t], p_vals[t] = stats.ttest_ind(expert_curves[:, t], novice_curves[:, t])

sig_mask = p_vals < 0.05

fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})
ax = axes[0]

ax.fill_between(times_ms, exp_mean - exp_se, exp_mean + exp_se, alpha=0.2, color="blue")
ax.fill_between(times_ms, nov_mean - nov_se, nov_mean + nov_se, alpha=0.2, color="red")
ax.plot(times_ms, exp_mean, color="blue", lw=2.5,
        label=f"Expert (n={len(experts_kept)})  peak={exp_peak_ms:.0f}ms")
ax.plot(times_ms, nov_mean, color="red", lw=2.5, linestyle="--",
        label=f"Novice (n={len(novices_kept)})  peak={nov_peak_ms:.0f}ms")
ax.scatter([exp_peak_ms], [exp_peak_amp], color="blue", s=80, zorder=5)
ax.scatter([nov_peak_ms], [nov_peak_amp], color="red", s=80, zorder=5)
ax.axvspan(300, 500, alpha=0.1, color="green", label="LAN window (300-500ms)")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8, linestyle=":")
ax.invert_yaxis()
ax.set_ylabel("Amplitude uV (negative up)", fontsize=12)
ax.set_title(
    f"Syntactic - Well-Formed by Expertise (artifact-excluded, v2)\n"
    f"Left anterior channels: {', '.join(lan_ch)}",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=11)
ax.set_xlim(-100, 1000)
ax.grid(alpha=0.3)

ax2 = axes[1]
ax2.fill_between(times_ms, 0, sig_mask.astype(float), color="purple", alpha=0.5,
                 step="mid", label="p<0.05 uncorrected")
ax2.axvspan(300, 500, alpha=0.1, color="green")
ax2.set_xlim(-100, 1000)
ax2.set_ylim(0, 1.2)
ax2.set_xlabel("Time (ms)", fontsize=12)
ax2.set_yticks([])
ax2.legend(fontsize=9, loc="upper right")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "temporal_dynamics_expert_vs_novice_v2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: temporal_dynamics_expert_vs_novice_v2.png")

summary = pd.DataFrame({
    "time_ms":       times_ms,
    "expert_mean_uV": exp_mean,
    "expert_se_uV":   exp_se,
    "novice_mean_uV": nov_mean,
    "novice_se_uV":   nov_se,
    "t_statistic":    t_vals,
    "p_uncorrected":  p_vals,
})
summary.to_csv(OUT_DIR / "temporal_dynamics_summary_v2.csv", index=False)
print(f"Saved: temporal_dynamics_summary_v2.csv")

print(f"""
--- FINAL COMPARISON ---------------------------------------
  Original (n=31/23): Expert 332ms (-2.528uV) | Novice 340ms (-2.039uV)
  v2 (n={len(experts_kept)}/{len(novices_kept)}):     Expert {exp_peak_ms:.0f}ms ({exp_peak_amp:+.3f}uV) | Novice {nov_peak_ms:.0f}ms ({nov_peak_amp:+.3f}uV)
--------------------------------------------------------------
""")