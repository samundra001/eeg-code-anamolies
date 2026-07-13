#!/usr/bin/env python3
"""
23_statistical_table.py
────────────────────────
Computes all statistics needed for the eNeuro statistical table.
Produces confidence intervals, effect sizes, and p-values for
every comparison reported in the paper.

Output:
    outputs/stats/statistical_table.txt
    outputs/stats/statistical_table.csv

Run:
    conda activate mne_stable
    python src/23_statistical_table.py
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import pearsonr
from pathlib import Path
import mne

mne.set_log_level("ERROR")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path("/project/srnepal/eeg-code-anamolies")
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
BATCH_DIR   = BASE_DIR / "outputs" / "batch"
CLF_DIR     = BASE_DIR / "outputs" / "classification"
OUT_DIR     = BASE_DIR / "outputs" / "stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Parameters ───────────────────────────────────────────────────────────────
BASELINE      = (-0.1, 0.0)
NON_EEG       = ["LIO", "ROC"]
COND_SYN      = "syntactically_invalid"
COND_SEM      = "semantically_implausible"
COND_WF       = "well_formed"

# Channels
LAN_CHANNELS  = ["Fz", "FC1", "FC2", "Cz"]   # midline frontal — matches paper
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
PZ_CHANNELS   = ["Pz"]

# Time windows
LAN_WIN  = (0.300, 0.500)
P600_WIN = (0.500, 0.800)

# Expertise map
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

# ─── Load PASS subjects ───────────────────────────────────────────────────────
pass_path = BATCH_DIR / "pass_subjects.txt"
subjects  = [l.strip() for l in pass_path.read_text().splitlines()
             if l.strip() and not l.startswith("#")]
print(f"PASS subjects: {len(subjects)}")

experts = [s for s in subjects if EXPERTISE_MAP.get(s) == "Expert"]
novices = [s for s in subjects if EXPERTISE_MAP.get(s) == "Novice"]
print(f"Experts: {len(experts)}  Novices: {len(novices)}")

# ─── Helper functions ─────────────────────────────────────────────────────────
def time_mask(times, t0, t1):
    return (times >= t0) & (times <= t1)

def get_ch_idx(ch_names, targets):
    return [ch_names.index(c) for c in targets if c in ch_names]

def cohens_d(diffs):
    return diffs.mean() / diffs.std(ddof=1)

def compute_stat(arr1, arr2, label, row_id):
    """Paired t-test with 95% CI and Cohen's d."""
    diffs    = arr1 - arr2
    n        = len(diffs)
    mean_d   = diffs.mean()
    se       = stats.sem(diffs)
    ci       = stats.t.interval(0.95, df=n-1, loc=mean_d, scale=se)
    t_stat, p_val = stats.ttest_rel(arr1, arr2)
    d        = cohens_d(diffs)
    sig      = "***" if p_val<0.001 else "**" if p_val<0.01 else "*" if p_val<0.05 else "n.s."

    print(f"\n{row_id} — {label}")
    print(f"  n         : {n}")
    print(f"  Mean diff : {mean_d:+.4f} µV")
    print(f"  t({n-1})   : {t_stat:+.4f}")
    print(f"  p value   : {p_val:.6f}  {sig}")
    print(f"  Cohen d   : {d:+.4f}")
    print(f"  95% CI    : [{ci[0]:.4f}, {ci[1]:.4f}]")

    return {
        "row": row_id,
        "comparison": label,
        "n": n,
        "mean_diff_uV": round(mean_d, 4),
        "t_stat": round(t_stat, 4),
        "df": n - 1,
        "p_value": round(p_val, 6),
        "sig": sig,
        "cohens_d": round(d, 4),
        "ci_lower": round(ci[0], 4),
        "ci_upper": round(ci[1], 4),
        "data_structure": "normal (paired differences)",
        "test_type": "paired t-test (two-tailed)",
    }

# ─── Collect per-subject amplitudes ──────────────────────────────────────────
print("\nCollecting per-subject ERP amplitudes...")

# Storage
results = {
    "syn_lan":  [], "sem_lan":  [], "wf_lan":  [],
    "syn_p600": [], "sem_p600": [], "wf_p600": [],
    "syn_pz":   [], "sem_pz":   [], "wf_pz":   [],
    "subject":  [], "expertise": [],
}

ch_names_ref = None
times_ref    = None

for sub in subjects:
    set_files = list((DATA_DIR / sub / "eeg").glob("*.set"))
    csv_path  = LABELED_DIR / f"{sub}_labeled_trial_table.csv"
    if not set_files or not csv_path.exists():
        print(f"  Skipping {sub} — missing files")
        continue

    try:
        epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
        drop   = [c for c in NON_EEG if c in epochs.ch_names]
        if drop:
            epochs.drop_channels(drop)
        epochs.set_montage(
            mne.channels.make_standard_montage("standard_1020"),
            on_missing="ignore")
        epochs.apply_baseline(BASELINE)

        data     = epochs.get_data() * 1e6
        times    = epochs.times
        ch_names = epochs.ch_names

        if ch_names_ref is None:
            ch_names_ref = ch_names
            times_ref    = times

        # Channel indices
        lan_idx  = get_ch_idx(ch_names, LAN_CHANNELS)
        p600_idx = get_ch_idx(ch_names, P600_CHANNELS)
        pz_idx   = get_ch_idx(ch_names, PZ_CHANNELS)

        # Time masks
        lan_mask  = time_mask(times, *LAN_WIN)
        p600_mask = time_mask(times, *P600_WIN)

        df = pd.read_csv(csv_path)

        for cond, key in [(COND_SYN, "syn"),
                          (COND_SEM, "sem"),
                          (COND_WF,  "wf")]:
            idx = df[df["condition"]==cond]["epoch2_id"]\
                    .dropna().astype(int).tolist()
            idx = [i for i in idx if i < data.shape[0]]
            if len(idx) < 5:
                continue
            erp = data[idx].mean(axis=0)   # (n_ch, n_times)

            results[f"{key}_lan"].append(
                erp[lan_idx, :][:, lan_mask].mean())
            results[f"{key}_p600"].append(
                erp[p600_idx, :][:, p600_mask].mean())
            results[f"{key}_pz"].append(
                erp[pz_idx, :][:, p600_mask].mean())

        results["subject"].append(sub)
        results["expertise"].append(EXPERTISE_MAP.get(sub, "Unknown"))
        print(f"  {sub} ✓")

    except Exception as e:
        print(f"  Error {sub}: {e}")

# Convert to arrays
n_sub = len(results["subject"])
print(f"\nCollected {n_sub} subjects")

syn_lan  = np.array(results["syn_lan"])
sem_lan  = np.array(results["sem_lan"])
wf_lan   = np.array(results["wf_lan"])
syn_p600 = np.array(results["syn_p600"])
sem_p600 = np.array(results["sem_p600"])
wf_p600  = np.array(results["wf_p600"])
syn_pz   = np.array(results["syn_pz"])
sem_pz   = np.array(results["sem_pz"])
wf_pz    = np.array(results["wf_pz"])
expertise = np.array(results["expertise"])

# Expertise splits
exp_mask = expertise == "Expert"
nov_mask = expertise == "Novice"

syn_lan_exp = syn_lan[exp_mask]
wf_lan_exp  = wf_lan[exp_mask]
syn_lan_nov = syn_lan[nov_mask]
wf_lan_nov  = wf_lan[nov_mask]
sem_lan_exp = sem_lan[exp_mask]
sem_lan_nov = sem_lan[nov_mask]

# ─── Load per-subject classification accuracies ───────────────────────────────
# Try to load from classification output
clf_accs = None
for possible in [
    CLF_DIR / "per_subject_accuracies.csv",
    CLF_DIR / "subject_accuracies.csv",
    BASE_DIR / "outputs" / "eegnet" / "per_subject_accuracies.csv",
    BASE_DIR / "outputs" / "loso" / "per_subject_accuracies.csv",
]:
    if possible.exists():
        clf_df   = pd.read_csv(possible)
        clf_accs = clf_df.iloc[:, 1].values
        print(f"\nLoaded classification accuracies from {possible}")
        break

if clf_accs is None:
    print("\nWARNING: per-subject classification accuracies not found.")
    print("Skipping correlation analysis (row k).")
    print("Expected file: outputs/classification/per_subject_accuracies.csv")
    print("Column 1: subject, Column 2: accuracy")

# ─── Run all statistical comparisons ─────────────────────────────────────────
print(f"\n{'='*65}")
print("STATISTICAL TABLE — ALL COMPARISONS")
print(f"{'='*65}")

rows = []

# a — Primary LAN finding
rows.append(compute_stat(
    syn_lan, wf_lan,
    "Syntactic vs Well-formed LAN (300-500ms, Fz/FC1/FC2/Cz)",
    "a"))

# b — Absent semantic N400
rows.append(compute_stat(
    sem_lan, wf_lan,
    "Semantic vs Well-formed N400 (300-500ms, Fz/FC1/FC2/Cz)",
    "b"))

# c — Syntactic P600 window (reversed)
rows.append(compute_stat(
    syn_p600, wf_p600,
    "Syntactic vs Well-formed P600 window (500-800ms)",
    "c"))

# d — Semantic P600 window (null)
rows.append(compute_stat(
    sem_p600, wf_p600,
    "Semantic vs Well-formed P600 window (500-800ms)",
    "d"))

# e — Expert LAN
rows.append(compute_stat(
    syn_lan_exp, wf_lan_exp,
    f"Expert: Syntactic vs Well-formed LAN (n={exp_mask.sum()})",
    "e"))

# f — Novice LAN
rows.append(compute_stat(
    syn_lan_nov, wf_lan_nov,
    f"Novice: Syntactic vs Well-formed LAN (n={nov_mask.sum()})",
    "f"))

# g — Expert semantic N400
rows.append(compute_stat(
    sem_lan_exp, wf_lan_exp,
    f"Expert: Semantic vs Well-formed N400 (n={exp_mask.sum()})",
    "g"))

# h — Novice semantic N400
rows.append(compute_stat(
    sem_lan_nov, wf_lan_nov,
    f"Novice: Semantic vs Well-formed N400 (n={nov_mask.sum()})",
    "h"))

# i — Pz suppression syntactic
rows.append(compute_stat(
    wf_pz, syn_pz,
    "Pz: Well-formed vs Syntactic suppression (500-800ms)",
    "i"))

# j — Pz suppression semantic
rows.append(compute_stat(
    wf_pz, sem_pz,
    "Pz: Well-formed vs Semantic suppression (500-800ms)",
    "j"))

# k — ERP classification correlation
if clf_accs is not None and len(clf_accs) == len(syn_lan):
    lan_amps = syn_lan - wf_lan
    r, p     = pearsonr(lan_amps, clf_accs)
    n        = len(lan_amps)
    z        = np.arctanh(r)
    se_z     = 1 / np.sqrt(n - 3)
    ci_z     = np.tanh([z - 1.96*se_z, z + 1.96*se_z])
    sig      = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "n.s."

    print(f"\nk — ERP-Classification Correlation")
    print(f"  n         : {n}")
    print(f"  r         : {r:+.4f}")
    print(f"  p value   : {p:.6f}  {sig}")
    print(f"  95% CI    : [{ci_z[0]:.4f}, {ci_z[1]:.4f}]")

    rows.append({
        "row": "k",
        "comparison": "ERP amplitude vs classification accuracy (Pearson r)",
        "n": n,
        "mean_diff_uV": round(r, 4),
        "t_stat": "n/a",
        "df": n - 2,
        "p_value": round(p, 6),
        "sig": sig,
        "cohens_d": "n/a",
        "ci_lower": round(ci_z[0], 4),
        "ci_upper": round(ci_z[1], 4),
        "data_structure": "continuous (Pearson correlation)",
        "test_type": "Pearson correlation (two-tailed)",
    })

# ─── Save outputs ─────────────────────────────────────────────────────────────
df_out = pd.DataFrame(rows)
csv_path = OUT_DIR / "statistical_table.csv"
df_out.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# ─── Plain text report ────────────────────────────────────────────────────────
sep  = "=" * 65
dash = "-" * 65

report = [
    sep,
    "STATISTICAL TABLE FOR eNeuro SUBMISSION",
    f"Channels LAN: {', '.join(LAN_CHANNELS)}",
    f"Channels P600: {', '.join(P600_CHANNELS)}",
    f"LAN window: {LAN_WIN[0]*1000:.0f}-{LAN_WIN[1]*1000:.0f}ms",
    f"P600 window: {P600_WIN[0]*1000:.0f}-{P600_WIN[1]*1000:.0f}ms",
    f"Total subjects: {n_sub}",
    sep, "",
    f"{'Row':<4} {'Comparison':<45} {'n':>4} {'Mean':>8} "
    f"{'t':>8} {'p':>10} {'d':>7} {'95% CI':<22} {'Sig'}",
    dash,
]

for row in rows:
    if row["row"] == "k":
        report.append(
            f"  {row['row']:<3} {row['comparison']:<45} "
            f"{row['n']:>4} r={row['mean_diff_uV']:>6.4f} "
            f"{'n/a':>8} {row['p_value']:>10.6f} "
            f"{'n/a':>7} "
            f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]  "
            f"{row['sig']}"
        )
    else:
        report.append(
            f"  {row['row']:<3} {row['comparison']:<45} "
            f"{row['n']:>4} {row['mean_diff_uV']:>+8.4f} "
            f"{row['t_stat']:>+8.4f} {row['p_value']:>10.6f} "
            f"{row['cohens_d']:>+7.4f} "
            f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]  "
            f"{row['sig']}"
        )

report += [
    dash, "",
    "NOTES",
    "  All paired t-tests two-tailed.",
    "  Data structure: normal distribution assumed (n=54, central limit theorem).",
    "  Cohen d computed on paired differences.",
    "  95% CI computed using t-distribution on paired differences.",
    "  Correlation CI computed using Fisher z transformation.",
    "  Significance: *** p<0.001  ** p<0.01  * p<0.05  n.s. not significant",
    sep,
]

report_text = "\n".join(report)
print(f"\n{report_text}")

txt_path = OUT_DIR / "statistical_table.txt"
txt_path.write_text(report_text, encoding="utf-8")
print(f"\nSaved: {txt_path}")
print("\n─── Done. Check outputs/stats/ ───")