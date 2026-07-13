#!/usr/bin/env python3
"""
20_topographic_lan_map_v2.py  (subject-level exclusion added)

Adds a stricter criterion on top of trial-level rejection: any subject
losing more than MAX_REJECT_FRACTION of their trials to the +-150uV
threshold is excluded entirely from the grand average, rather than
being kept with a reduced, still-noisy trial pool.

This targets subjects like sub-057 (55/80 trials rejected, 69%) and
sub-060 (40/80, 50%) identified in the previous run's rejection log,
which passed the original ±150uV/±30uV checks individually but likely
still contributed noisy averages.

Output:
    outputs/topography/lan_topo_300_500ms_v2.png
    outputs/topography/lan_topo_timeseries_v2.png
    outputs/topography/lan_timecourse_left_vs_right_v2.png
    outputs/topography/lan_effect_summary_v2.csv
    outputs/topography/rejected_subjects_log_v2.txt
    outputs/topography/excluded_subjects_v2.txt
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from pathlib import Path

mne.set_log_level("ERROR")

BASE_DIR    = Path("/project/srnepal/eeg-code-anamolies")
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
BATCH_DIR   = BASE_DIR / "outputs" / "batch"
OUT_DIR     = BASE_DIR / "outputs" / "topography"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE   = (-0.1, 0.0)
LAN_WIN    = (0.300, 0.500)
NON_EEG    = ["LIO", "ROC"]

TRIAL_REJECT_UV     = 150.0   # reject individual trials exceeding this at any channel
SUBJECT_FLAG_UV      = 30.0   # flag subject-level averages exceeding this
MAX_REJECT_FRACTION  = 0.15   # exclude subject entirely if >15% of trials rejected

TIME_WINDOWS = [
    (0.100, 0.200, "100-200ms"),
    (0.200, 0.300, "200-300ms"),
    (0.300, 0.500, "300-500ms\n(LAN window)"),
    (0.500, 0.700, "500-700ms"),
]

COND_SYN = "syntactically_invalid"
COND_WF  = "well_formed"

pass_path = BATCH_DIR / "pass_subjects.txt"
if pass_path.exists():
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]
    print(f"Loaded {len(subjects)} PASS subjects from pass_subjects.txt")
else:
    subjects = sorted([d.name for d in DATA_DIR.iterdir()
                       if d.is_dir() and d.name.startswith("sub-")])

all_syn, all_wf = [], []
info_ref, times_ref, ch_names = None, None, None
rejected_log = []
excluded_subjects = []

for sub in subjects:
    set_files = list((DATA_DIR / sub / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{sub}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        print(f"  Skipping {sub} - missing .set or labeled CSV")
        continue

    try:
        epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
        drop_ch = [c for c in NON_EEG if c in epochs.ch_names]
        if drop_ch:
            epochs.drop_channels(drop_ch)
        montage = mne.channels.make_standard_montage("standard_1020")
        epochs.set_montage(montage, on_missing="ignore")
        epochs.apply_baseline(BASELINE)

        data  = epochs.get_data() * 1e6
        times = epochs.times

        df = pd.read_csv(csv_path)
        syn_idx = df[df["condition"] == COND_SYN]["epoch2_id"].dropna().astype(int).tolist()
        wf_idx  = df[df["condition"] == COND_WF ]["epoch2_id"].dropna().astype(int).tolist()
        n_ep    = data.shape[0]
        syn_idx = [i for i in syn_idx if i < n_ep]
        wf_idx  = [i for i in wf_idx  if i < n_ep]

        if len(syn_idx) < 5 or len(wf_idx) < 5:
            print(f"  Skipping {sub} - too few trials")
            continue

        syn_trials = data[syn_idx]
        wf_trials  = data[wf_idx]
        n_syn_total = len(syn_trials)
        n_wf_total  = len(wf_trials)

        syn_keep = np.all(np.abs(syn_trials) < TRIAL_REJECT_UV, axis=(1, 2))
        wf_keep  = np.all(np.abs(wf_trials)  < TRIAL_REJECT_UV, axis=(1, 2))

        n_syn_rejected = int((~syn_keep).sum())
        n_wf_rejected  = int((~wf_keep).sum())
        total_rejected = n_syn_rejected + n_wf_rejected
        total_trials   = n_syn_total + n_wf_total
        reject_frac    = total_rejected / total_trials if total_trials > 0 else 1.0

        if total_rejected > 0:
            msg = (f"{sub}: rejected {n_syn_rejected}/{n_syn_total} syn, "
                   f"{n_wf_rejected}/{n_wf_total} wf trials "
                   f"({reject_frac:.1%} total, >{TRIAL_REJECT_UV}uV)")
            print(f"  [ARTIFACT] {msg}")
            rejected_log.append(msg)

        if reject_frac > MAX_REJECT_FRACTION:
            msg = (f"{sub}: EXCLUDED - {reject_frac:.1%} of trials rejected "
                   f"(threshold: {MAX_REJECT_FRACTION:.0%})")
            print(f"  [EXCLUDE] {msg}")
            excluded_subjects.append(msg)
            continue

        syn_trials = syn_trials[syn_keep]
        wf_trials  = wf_trials[wf_keep]

        if len(syn_trials) < 5 or len(wf_trials) < 5:
            msg = f"{sub}: EXCLUDED - too few clean trials after rejection"
            print(f"  [EXCLUDE] {msg}")
            excluded_subjects.append(msg)
            continue

        syn_avg = syn_trials.mean(axis=0)
        wf_avg  = wf_trials.mean(axis=0)

        if np.abs(syn_avg).max() > SUBJECT_FLAG_UV or np.abs(wf_avg).max() > SUBJECT_FLAG_UV:
            msg = (f"{sub}: EXCLUDED - subject-level average exceeds "
                   f"+-{SUBJECT_FLAG_UV}uV even after trial rejection "
                   f"(syn max={np.abs(syn_avg).max():.1f}, wf max={np.abs(wf_avg).max():.1f})")
            print(f"  [EXCLUDE] {msg}")
            excluded_subjects.append(msg)
            continue

        all_syn.append(syn_avg)
        all_wf.append(wf_avg)

        if info_ref is None:
            info_ref  = epochs.info
            times_ref = times
            ch_names  = epochs.ch_names

        print(f"  {sub}: syn={len(syn_trials)}, wf={len(wf_trials)} clean trials OK")

    except Exception as e:
        print(f"  Error {sub}: {e}")
        continue

print(f"\nUsable subjects after artifact rejection + exclusion: {len(all_syn)}")
print(f"Subjects excluded entirely: {len(excluded_subjects)}")

if rejected_log:
    (OUT_DIR / "rejected_subjects_log_v2.txt").write_text("\n".join(rejected_log), encoding="utf-8")
    print(f"[SAVED] rejected_subjects_log_v2.txt ({len(rejected_log)} entries)")

if excluded_subjects:
    (OUT_DIR / "excluded_subjects_v2.txt").write_text("\n".join(excluded_subjects), encoding="utf-8")
    print(f"[SAVED] excluded_subjects_v2.txt ({len(excluded_subjects)} entries)")

if len(all_syn) < 5:
    print("ERROR: Too few usable subjects.")
    raise SystemExit(1)

grand_syn  = np.mean(all_syn, axis=0)
grand_wf   = np.mean(all_wf,  axis=0)
difference = grand_syn - grand_wf
times = times_ref

t_mask   = (times >= LAN_WIN[0]) & (times <= LAN_WIN[1])
diff_lan = difference[:, t_mask].mean(axis=1)
syn_lan  = grand_syn[:, t_mask].mean(axis=1)
wf_lan   = grand_wf[:, t_mask].mean(axis=1)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    f"LAN Effect: Syntactic - Well-Formed  |  Grand Average (n={len(all_syn)})\n"
    f"300-500ms window, artifact-rejected + noisy subjects excluded",
    fontsize=13, fontweight="bold"
)
vmax_cond = max(np.abs(syn_lan).max(), np.abs(wf_lan).max()) * 1.1
vmax_diff = np.abs(diff_lan).max() * 1.1

im1 = mne.viz.plot_topomap(syn_lan, info_ref, axes=axes[0], show=False,
                            cmap="RdBu_r", vlim=(-vmax_cond, vmax_cond))
axes[0].set_title("Syntactic\n300-500ms", fontsize=11)
plt.colorbar(im1[0], ax=axes[0], shrink=0.7, label="uV")

im2 = mne.viz.plot_topomap(wf_lan, info_ref, axes=axes[1], show=False,
                            cmap="RdBu_r", vlim=(-vmax_cond, vmax_cond))
axes[1].set_title("Well-Formed\n300-500ms", fontsize=11)
plt.colorbar(im2[0], ax=axes[1], shrink=0.7, label="uV")

im3 = mne.viz.plot_topomap(diff_lan, info_ref, axes=axes[2], show=False,
                            cmap="RdBu_r", vlim=(-vmax_diff, vmax_diff))
axes[2].set_title("Difference (Syn - WF)\n300-500ms", fontsize=11)
plt.colorbar(im3[0], ax=axes[2], shrink=0.7, label="uV")

plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(OUT_DIR / "lan_topo_300_500ms_v2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: lan_topo_300_500ms_v2.png")

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle(f"LAN Effect Over Time: Syntactic - Well-Formed  (n={len(all_syn)})",
             fontsize=13, fontweight="bold")
for ax, (t0, t1, label) in zip(axes, TIME_WINDOWS):
    mask     = (times >= t0) & (times <= t1)
    diff_win = difference[:, mask].mean(axis=1)
    vmax     = max(np.abs(diff_win).max() * 1.1, 0.3)
    im = mne.viz.plot_topomap(diff_win, info_ref, axes=ax, show=False,
                               cmap="RdBu_r", vlim=(-vmax, vmax))
    ax.set_title(label, fontsize=11)
    plt.colorbar(im[0], ax=ax, shrink=0.7, label="uV")
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(OUT_DIR / "lan_topo_timeseries_v2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: lan_topo_timeseries_v2.png")

left_ant  = [c for c in ["F7", "F3", "FC1", "FC5", "AF3"] if c in ch_names]
right_ant = [c for c in ["F8", "F4", "FC2", "FC6", "AF4"] if c in ch_names]
left_idx  = [ch_names.index(c) for c in left_ant]
right_idx = [ch_names.index(c) for c in right_ant]
diff_left  = difference[left_idx,  :].mean(axis=0)
diff_right = difference[right_idx, :].mean(axis=0)

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(times * 1000, diff_left,  color="blue", lw=2, label=f"Left anterior ({', '.join(left_ant)})")
ax.plot(times * 1000, diff_right, color="red",  lw=2, linestyle="--", label=f"Right anterior ({', '.join(right_ant)})")
ax.axhline(0, color="black", lw=0.8)
ax.axvspan(300, 500, alpha=0.15, color="green", label="LAN window (300-500ms)")
ax.invert_yaxis()
ax.set_xlabel("Time (ms)", fontsize=12)
ax.set_ylabel("Amplitude uV (negative up)", fontsize=12)
ax.set_title(f"Syntactic - Well-Formed: Left vs Right Anterior (n={len(all_syn)})", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.set_xlim(-100, 1000)
ax.grid(alpha=0.3)
plt.savefig(OUT_DIR / "lan_timecourse_left_vs_right_v2.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: lan_timecourse_left_vs_right_v2.png")

rows = [{"channel": ch, "diff_amplitude_uV": round(difference[i, t_mask].mean(), 4)}
        for i, ch in enumerate(ch_names)]
summary = pd.DataFrame(rows).sort_values("diff_amplitude_uV")
summary.to_csv(OUT_DIR / "lan_effect_summary_v2.csv", index=False)
print(f"Saved: lan_effect_summary_v2.csv")

print("\n--- Top 5 most negative channels (expect left-anterior for LAN) ---")
print(summary.head(5).to_string(index=False))
print(f"\n--- Excluded {len(excluded_subjects)} subjects (see excluded_subjects_v2.txt) ---")
print("--- Done ---")