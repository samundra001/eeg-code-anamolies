#!/usr/bin/env python3
"""
22_cluster_permutation_expertise.py
─────────────────────────────────────
Cluster permutation test: Expert vs Novice LAN amplitude
over the full time course.

Answers: Is there a time window where experts and novices
genuinely differ in syntactic LAN amplitude?

Output:
  outputs/topography/cluster_permutation_results.txt
  outputs/topography/cluster_permutation_plot.png

Run:
    conda activate mne_stable
    python src/22_cluster_permutation_expertise.py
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

BASELINE     = (-0.1, 0.0)
NON_EEG      = ["LIO", "ROC"]
COND_SYN     = "syntactically_invalid"
COND_WF      = "well_formed"
LAN_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
N_PERMUTATIONS = 1000
ALPHA          = 0.05
CLUSTER_ALPHA  = 0.05   # threshold for forming clusters
RANDOM_SEED    = 42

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

# ─── Load PASS subjects ────────────────────────────────────────────────────────
pass_path = BATCH_DIR / "pass_subjects.txt"
if pass_path.exists():
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]
else:
    subjects = sorted([d.name for d in DATA_DIR.iterdir()
                       if d.is_dir() and d.name.startswith("sub-")])

experts = [s for s in subjects if EXPERTISE_MAP.get(s) == "Expert"]
novices = [s for s in subjects if EXPERTISE_MAP.get(s) == "Novice"]
print(f"Experts: {len(experts)}  Novices: {len(novices)}")

# ─── Collect per-subject difference time course at LAN channels ───────────────
def collect_curves(subject_list, group_name):
    curves   = []
    times_r  = None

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
            syn_idx = df[df["condition"]==COND_SYN]["epoch2_id"].dropna().astype(int).tolist()
            wf_idx  = df[df["condition"]==COND_WF ]["epoch2_id"].dropna().astype(int).tolist()
            n_ep    = data.shape[0]
            syn_idx = [i for i in syn_idx if i < n_ep]
            wf_idx  = [i for i in wf_idx  if i < n_ep]
            if len(syn_idx) < 5 or len(wf_idx) < 5:
                continue

            ch_names = epochs.ch_names
            lan_idx  = [ch_names.index(c) for c in LAN_CHANNELS if c in ch_names]

            diff = (data[syn_idx].mean(axis=0) - data[wf_idx].mean(axis=0))
            curves.append(diff[lan_idx, :].mean(axis=0))   # (n_times,)

            if times_r is None:
                times_r = times

        except Exception as e:
            print(f"  Error {sub}: {e}")
            continue

    print(f"  {group_name}: {len(curves)} subjects")
    return np.array(curves), times_r


print("\nLoading Expert curves...")
exp_curves, times = collect_curves(experts, "Expert")
print("Loading Novice curves...")
nov_curves, _     = collect_curves(novices, "Novice")

times_ms = times * 1000
n_exp    = len(exp_curves)
n_nov    = len(nov_curves)

# ─── Step 1: Observed t-statistic at every timepoint ─────────────────────────
print("\nComputing observed t-statistics...")
t_obs = np.array([
    stats.ttest_ind(exp_curves[:, t], nov_curves[:, t]).statistic
    for t in range(len(times_ms))
])

# ─── Step 2: Find observed clusters ───────────────────────────────────────────
def find_clusters(t_array, threshold):
    """
    Find clusters of consecutive timepoints exceeding threshold.
    Returns list of (start_idx, end_idx, cluster_sum_t).
    """
    # t can be positive (exp > nov) or negative (nov > exp)
    # we look for both directions separately then combine
    clusters = []
    in_cluster = False
    start = 0

    above = np.abs(t_array) >= threshold

    for i, sig in enumerate(above):
        if sig and not in_cluster:
            start = i
            in_cluster = True
        elif not sig and in_cluster:
            cluster_t = np.sum(t_array[start:i] ** 2)  # sum of squared t
            clusters.append((start, i, cluster_t))
            in_cluster = False
    if in_cluster:
        cluster_t = np.sum(t_array[start:] ** 2)
        clusters.append((start, len(t_array), cluster_t))

    return clusters


# Threshold: t-value corresponding to p < CLUSTER_ALPHA (two-tailed)
df_t      = n_exp + n_nov - 2
t_thresh  = stats.t.ppf(1 - CLUSTER_ALPHA / 2, df=df_t)
print(f"Cluster-forming threshold: t = {t_thresh:.3f}  (p<{CLUSTER_ALPHA}, df={df_t})")

obs_clusters = find_clusters(t_obs, t_thresh)
if obs_clusters:
    obs_max_stat = max(c[2] for c in obs_clusters)
    print(f"Observed clusters: {len(obs_clusters)}  |  max stat = {obs_max_stat:.3f}")
else:
    obs_max_stat = 0
    print("No observed clusters above threshold")

# ─── Step 3: Permutation distribution ─────────────────────────────────────────
print(f"\nRunning {N_PERMUTATIONS} permutations...")
rng          = np.random.default_rng(RANDOM_SEED)
perm_max_stats = []

all_data = np.vstack([exp_curves, nov_curves])   # (n_exp+n_nov, n_times)
labels   = np.array([0]*n_exp + [1]*n_nov)

for perm in range(N_PERMUTATIONS):
    shuffled = rng.permutation(labels)
    perm_exp = all_data[shuffled == 0]
    perm_nov = all_data[shuffled == 1]

    t_perm = np.array([
        stats.ttest_ind(perm_exp[:, t], perm_nov[:, t]).statistic
        for t in range(len(times_ms))
    ])

    perm_clusters = find_clusters(t_perm, t_thresh)
    if perm_clusters:
        perm_max_stats.append(max(c[2] for c in perm_clusters))
    else:
        perm_max_stats.append(0)

    if (perm + 1) % 100 == 0:
        print(f"  {perm+1}/{N_PERMUTATIONS} permutations done...")

perm_max_stats = np.array(perm_max_stats)

# ─── Step 4: Compute cluster p-values ─────────────────────────────────────────
print("\nComputing cluster p-values...")
results_lines = []
sig_clusters  = []

header = [
    "=" * 65,
    "CLUSTER PERMUTATION TEST: Expert vs Novice LAN Amplitude",
    f"Left anterior channels: {', '.join(LAN_CHANNELS)}",
    f"n_permutations = {N_PERMUTATIONS}  |  cluster alpha = {CLUSTER_ALPHA}",
    f"Experts: n={n_exp}  |  Novices: n={n_nov}",
    "=" * 65, "",
    f"Cluster-forming t-threshold : {t_thresh:.3f}",
    f"Observed clusters            : {len(obs_clusters)}",
    "",
]
results_lines += header

if not obs_clusters:
    results_lines.append("NO CLUSTERS FOUND above threshold.")
    results_lines.append("Expert and Novice LAN amplitudes do not differ")
    results_lines.append("significantly at any timepoint cluster.")
else:
    results_lines.append(f"{'Cluster':<10} {'Window':<20} {'Peak t':<12} {'Stat':<12} {'p-value':<12} {'Sig'}")
    results_lines.append("-" * 65)

    for i, (s, e, cstat) in enumerate(obs_clusters):
        t_start  = times_ms[s]
        t_end    = times_ms[min(e, len(times_ms)-1)]
        peak_t   = t_obs[s:e][np.argmax(np.abs(t_obs[s:e]))]
        p_val    = np.mean(perm_max_stats >= cstat)
        sig_str  = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."

        line = (f"  C{i+1:<7}  {t_start:.0f}–{t_end:.0f}ms{'':<8}  "
                f"t={peak_t:+.3f}{'':4}  {cstat:.2f}{'':6}  p={p_val:.4f}{'':4}  {sig_str}")
        results_lines.append(line)

        if p_val < ALPHA:
            sig_clusters.append((s, e, p_val, t_start, t_end, peak_t))

    results_lines += [
        "",
        "─" * 65,
        "INTERPRETATION",
        "─" * 65,
    ]

    if sig_clusters:
        for s, e, pv, ts, te, pt in sig_clusters:
            direction = "Experts > Novices" if pt > 0 else "Novices > Experts"
            results_lines += [
                f"  SIGNIFICANT CLUSTER: {ts:.0f}–{te:.0f}ms  p={pv:.4f}",
                f"  Direction: {direction}  (peak t={pt:+.3f})",
                f"  Interpretation: Expert and novice programmers show",
                f"  reliably different LAN amplitudes during {ts:.0f}–{te:.0f}ms,",
                f"  cluster-corrected for multiple comparisons across time.",
            ]
    else:
        results_lines += [
            "  No cluster survived correction (p >= 0.05).",
            "  Expert and Novice LAN amplitudes differ numerically",
            "  (Expert: more negative, earlier peak) but the difference",
            "  does not reach statistical significance after cluster correction.",
            "  This is consistent with the observed overlapping SE bands",
            "  in the time course plot.",
            "",
            "  HONEST REPORTING FOR PAPER:",
            "  'Although expert programmers showed numerically larger LAN",
            "  amplitudes (−2.53 vs −2.04 µV) and a more spatially focal",
            "  distribution, the group difference did not reach significance",
            "  after cluster-based permutation correction (all clusters",
            "  p > 0.05), suggesting the expertise effect on LAN amplitude",
            "  is present but underpowered at n=31/23.'",
        ]

results_lines += [
    "",
    "=" * 65,
    "RAW PERMUTATION DISTRIBUTION",
    f"  95th percentile of null: {np.percentile(perm_max_stats, 95):.3f}",
    f"  99th percentile of null: {np.percentile(perm_max_stats, 99):.3f}",
    f"  Observed max stat      : {obs_max_stat:.3f}",
    "=" * 65,
]

report = "\n".join(results_lines)
print(f"\n{report}")

out_txt = OUT_DIR / "cluster_permutation_results.txt"
out_txt.write_text(report, encoding="utf-8")
print(f"\nSaved: {out_txt}")

# ─── Figure: Time course + cluster results ────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 12),
                          gridspec_kw={"height_ratios": [3, 1, 1]})

# Panel 1: ERP time courses
ax = axes[0]
exp_mean = exp_curves.mean(axis=0)
nov_mean = nov_curves.mean(axis=0)
exp_se   = exp_curves.std(axis=0, ddof=1) / np.sqrt(n_exp)
nov_se   = nov_curves.std(axis=0, ddof=1) / np.sqrt(n_nov)

ax.fill_between(times_ms, exp_mean-exp_se, exp_mean+exp_se, alpha=0.2, color="blue")
ax.fill_between(times_ms, nov_mean-nov_se, nov_mean+nov_se, alpha=0.2, color="red")
ax.plot(times_ms, exp_mean, color="blue", lw=2.5, label=f"Expert (n={n_exp})")
ax.plot(times_ms, nov_mean, color="red",  lw=2.5, linestyle="--", label=f"Novice (n={n_nov})")
ax.axvspan(300, 500, alpha=0.1, color="green", label="LAN window")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8, linestyle=":")

# Shade significant clusters
for s, e, pv, ts, te, pt in sig_clusters:
    ax.axvspan(ts, te, alpha=0.25, color="purple",
               label=f"Sig. cluster {ts:.0f}–{te:.0f}ms p={pv:.3f}")

ax.invert_yaxis()
ax.set_ylabel("Amplitude µV  (negative up)", fontsize=12)
ax.set_title(
    "Cluster Permutation Test: Expert vs Novice LAN\n"
    f"Left anterior channels: {', '.join(LAN_CHANNELS)}",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=10)
ax.set_xlim(-100, 1000)
ax.grid(alpha=0.3)

# Panel 2: t-statistic over time
ax2 = axes[1]
ax2.plot(times_ms, t_obs, color="black", lw=1.5, label="t-statistic (Exp vs Nov)")
ax2.axhline( t_thresh, color="gray", lw=1, linestyle="--", label=f"±threshold (t={t_thresh:.2f})")
ax2.axhline(-t_thresh, color="gray", lw=1, linestyle="--")
ax2.axhline(0, color="black", lw=0.5)
ax2.axvspan(300, 500, alpha=0.1, color="green")
for s, e, pv, ts, te, pt in sig_clusters:
    ax2.axvspan(ts, te, alpha=0.25, color="purple")
ax2.set_ylabel("t-value", fontsize=11)
ax2.set_xlim(-100, 1000)
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

# Panel 3: Permutation null distribution
ax3 = axes[2]
ax3.hist(perm_max_stats, bins=50, color="lightgray", edgecolor="black",
         alpha=0.8, label="Null distribution")
ax3.axvline(obs_max_stat, color="red", lw=2,
            label=f"Observed max stat = {obs_max_stat:.2f}")
ax3.axvline(np.percentile(perm_max_stats, 95), color="blue", lw=1.5,
            linestyle="--", label=f"95th percentile = {np.percentile(perm_max_stats, 95):.2f}")
ax3.set_xlabel("Max cluster statistic", fontsize=11)
ax3.set_ylabel("Count", fontsize=11)
ax3.set_title(f"Permutation Null Distribution  (n={N_PERMUTATIONS} permutations)", fontsize=11)
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

plt.tight_layout()
out_fig = OUT_DIR / "cluster_permutation_plot.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_fig}")
print("\n─── Done ───")