#!/usr/bin/env python3
"""
20_topographic_lan_map_by_expertise.py

Same artifact-rejection logic as 20_topographic_lan_map_v2.py, but
produces SEPARATE topomaps for Expert and Novice subgroups instead of
one combined grand average. This was not previously implemented --
the original v2 script only ever produced one combined topomap.

Given the small novice n (~18) and the null cluster-permutation result
for expert-vs-novice differences across the full time course, treat
any per-group topomap difference here as exploratory, not confirmatory.

Output:
    outputs/topography/lan_topo_expert_n{N}.png
    outputs/topography/lan_topo_novice_n{N}.png
    outputs/topography/lan_effect_summary_expert.csv
    outputs/topography/lan_effect_summary_novice.csv
    outputs/topography/expertise_topo_excluded.txt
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

TRIAL_REJECT_UV     = 150.0
SUBJECT_FLAG_UV      = 30.0
MAX_REJECT_FRACTION  = 0.15

COND_SYN = "syntactically_invalid"
COND_WF  = "well_formed"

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


def load_pass_subjects():
    pass_path = BATCH_DIR / "pass_subjects.txt"
    if pass_path.exists():
        return [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]
    return sorted([d.name for d in DATA_DIR.iterdir()
                   if d.is_dir() and d.name.startswith("sub-")])


def process_one_subject(sub, excluded_log):
    set_files = list((DATA_DIR / sub / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{sub}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        return None, None, None, None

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
            excluded_log.append(f"{sub}: EXCLUDED - too few trials")
            return None, None, None, None

        syn_trials = data[syn_idx]
        wf_trials  = data[wf_idx]
        total_trials = len(syn_trials) + len(wf_trials)

        syn_keep = np.all(np.abs(syn_trials) < TRIAL_REJECT_UV, axis=(1, 2))
        wf_keep  = np.all(np.abs(wf_trials)  < TRIAL_REJECT_UV, axis=(1, 2))
        n_rejected = int((~syn_keep).sum() + (~wf_keep).sum())
        reject_frac = n_rejected / total_trials if total_trials > 0 else 1.0

        if reject_frac > MAX_REJECT_FRACTION:
            excluded_log.append(f"{sub}: EXCLUDED - {reject_frac:.1%} trials rejected")
            return None, None, None, None

        syn_trials = syn_trials[syn_keep]
        wf_trials  = wf_trials[wf_keep]

        if len(syn_trials) < 5 or len(wf_trials) < 5:
            excluded_log.append(f"{sub}: EXCLUDED - too few clean trials after rejection")
            return None, None, None, None

        syn_avg = syn_trials.mean(axis=0)
        wf_avg  = wf_trials.mean(axis=0)

        if np.abs(syn_avg).max() > SUBJECT_FLAG_UV or np.abs(wf_avg).max() > SUBJECT_FLAG_UV:
            excluded_log.append(f"{sub}: EXCLUDED - subject average exceeds +-{SUBJECT_FLAG_UV}uV")
            return None, None, None, None

        return syn_avg, wf_avg, epochs.info, times

    except Exception as e:
        excluded_log.append(f"{sub}: ERROR - {e}")
        return None, None, None, None


def build_group_topomap(subject_list, group_label, excluded_log):
    all_syn, all_wf = [], []
    info_ref, times_ref, ch_names = None, None, None

    for i, sub in enumerate(subject_list, 1):
        print(f"    [{i:>2}/{len(subject_list)}] {sub} ...", end=" ", flush=True)
        syn_avg, wf_avg, info, times = process_one_subject(sub, excluded_log)
        if syn_avg is None:
            print("EXCLUDED")
            continue
        all_syn.append(syn_avg)
        all_wf.append(wf_avg)
        if info_ref is None:
            info_ref  = info
            times_ref = times
            ch_names  = info["ch_names"]
        print("OK")

    print(f"  {group_label}: {len(all_syn)} of {len(subject_list)} subjects retained\n")

    if len(all_syn) < 5:
        print(f"  ERROR: too few usable {group_label} subjects for a topomap.")
        return None

    grand_syn  = np.mean(all_syn, axis=0)
    grand_wf   = np.mean(all_wf,  axis=0)
    difference = grand_syn - grand_wf
    times = times_ref

    t_mask   = (times >= LAN_WIN[0]) & (times <= LAN_WIN[1])
    diff_lan = difference[:, t_mask].mean(axis=1)
    syn_lan  = grand_syn[:, t_mask].mean(axis=1)
    wf_lan   = grand_wf[:, t_mask].mean(axis=1)

    n = len(all_syn)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.suptitle(
        f"LAN Effect ({group_label}): Syntactic - Well-Formed  |  n={n}\n"
        f"300-500ms window, artifact-rejected",
        fontsize=13, fontweight="bold", y=0.98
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
    out_path = OUT_DIR / f"lan_topo_{group_label.lower()}_n{n}.tiff"
    plt.savefig(out_path,format='tiff', dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")

    rows = [{"channel": ch, "diff_amplitude_uV": round(difference[i, t_mask].mean(), 4)}
            for i, ch in enumerate(ch_names)]
    summary = pd.DataFrame(rows).sort_values("diff_amplitude_uV")
    csv_path = OUT_DIR / f"lan_effect_summary_{group_label.lower()}.csv"
    summary.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path.name}")

    print(f"\n  Top 5 most negative channels ({group_label}, n={n}):")
    print(summary.head(5).to_string(index=False))
    print()

    return {"n": n, "top5": summary.head(5)["channel"].tolist()}


def main():
    subjects = load_pass_subjects()
    experts = [s for s in subjects if EXPERTISE_MAP.get(s) == "Expert"]
    novices = [s for s in subjects if EXPERTISE_MAP.get(s) == "Novice"]

    print(f"\n{'='*70}")
    print(f"  TOPOGRAPHIC MAPPING BY EXPERTISE GROUP")
    print(f"{'='*70}")
    print(f"  Experts (pre-exclusion): {len(experts)}")
    print(f"  Novices (pre-exclusion): {len(novices)}\n")

    excluded_log = []

    print(f"{'-'*70}\n  Processing EXPERT group\n{'-'*70}")
    expert_result = build_group_topomap(experts, "Expert", excluded_log)

    print(f"{'-'*70}\n  Processing NOVICE group\n{'-'*70}")
    novice_result = build_group_topomap(novices, "Novice", excluded_log)

    if excluded_log:
        (OUT_DIR / "expertise_topo_excluded.txt").write_text(
            "\n".join(excluded_log), encoding="utf-8")
        print(f"\n[SAVED] expertise_topo_excluded.txt ({len(excluded_log)} entries)")

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    if expert_result:
        print(f"  Expert (n={expert_result['n']}): top 5 = {expert_result['top5']}")
    if novice_result:
        print(f"  Novice (n={novice_result['n']}): top 5 = {novice_result['top5']}")
    print(f"\n  NOTE: given the small novice n and the null cluster-permutation")
    print(f"  result for expert-vs-novice differences (Script 22), treat any")
    print(f"  difference between these two topomaps as exploratory only.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()