#!/usr/bin/env python3
"""
compute_lan_fzczpz_exact_stats.py

Computes exact Cohen's d, 95% CI, and exact p-value for the
three-electrode LAN result (syntactic - well-formed, mean of
Fz/Cz/Pz, 300-500ms window), using the per-subject data already
saved by average_erp_analysis.py.

This does NOT recompute anything from raw EEG -- it reads the
already-saved per-subject amplitudes and runs the missing statistics
directly, confirming the previously printed rounded values
(Delta=-1.98, t=-4.36, p=0.0001) with full precision.

INPUT:
  outputs/averaged_erp/averaged_erp_table.csv

OUTPUT:
  Prints full-precision n, mean difference, t, exact p, d, 95% CI
  outputs/robustness/lan_fzczpz_exact_stats.txt

USAGE:
  python compute_lan_fzczpz_exact_stats.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path("/project/srnepal/eeg-code-anamolies")
CSV_PATH = BASE_DIR / "outputs" / "averaged_erp" / "averaged_erp_table.csv"
OUT_DIR  = BASE_DIR / "outputs" / "robustness"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not CSV_PATH.exists():
        print(f"ERROR: {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {CSV_PATH.name}  ({len(df)} rows)")
    print(f"Columns: {list(df.columns)}\n")

    # average_erp_analysis.py used the SAME Fz/Cz/Pz electrodes for
    # both its N400-window and P600-window amplitude columns -- the
    # LAN-window (300-500ms) value is stored under the n400 column
    # name even though it reflects the syntactic/LAN-window test.
    wf  = df[df["condition"] == "well_formed"].sort_values("subject")["n400_uv"].values
    syn = df[df["condition"] == "syntactically_invalid"].sort_values("subject")["n400_uv"].values

    n = min(len(wf), len(syn))
    wf, syn = wf[:n], syn[:n]

    diff = syn - wf

    t_stat, p_val = stats.ttest_1samp(diff, 0)
    d = diff.mean() / diff.std(ddof=1)
    se = diff.std(ddof=1) / np.sqrt(n)
    ci_low, ci_high = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=se)

    print(f"n = {n}")
    print(f"Mean difference (syn - wf) = {diff.mean():.6f} uV")
    print(f"t({n-1}) = {t_stat:.6f}")
    print(f"Exact p = {p_val:.10e}")
    print(f"Cohen's d = {d:.6f}")
    print(f"95% CI = [{ci_low:.6f}, {ci_high:.6f}] uV")

    print(f"\nRounded for manuscript:")
    print(f"  Delta = {diff.mean():+.2f} uV")
    print(f"  t({n-1}) = {t_stat:+.2f}")
    print(f"  p = {p_val:.4g}")
    print(f"  d = {d:+.2f}")
    print(f"  95% CI = [{ci_low:+.2f}, {ci_high:+.2f}] uV")

    print(f"\nSanity check against previously printed rounded values:")
    print(f"  Expected approx: Delta=-1.98, t=-4.36, d~-0.59")
    print(f"  Match: Delta {'OK' if abs(diff.mean() - (-1.98)) < 0.05 else 'MISMATCH'}, "
          f"t {'OK' if abs(t_stat - (-4.36)) < 0.05 else 'MISMATCH'}")

    report = (
        f"LAN effect at Fz/Cz/Pz (300-500ms), full precision\n"
        f"{'='*60}\n"
        f"n = {n}\n"
        f"Delta (syn - wf) = {diff.mean():.6f} uV\n"
        f"t({n-1}) = {t_stat:.6f}\n"
        f"Exact p = {p_val:.10e}\n"
        f"Cohen's d = {d:.6f}\n"
        f"95% CI = [{ci_low:.6f}, {ci_high:.6f}] uV\n"
        f"\nRounded for manuscript:\n"
        f"  Delta = {diff.mean():+.2f} uV, t({n-1}) = {t_stat:+.2f}, "
        f"p = {p_val:.4g}, d = {d:+.2f}, "
        f"95% CI = [{ci_low:+.2f}, {ci_high:+.2f}] uV\n"
    )
    (OUT_DIR / "lan_fzczpz_exact_stats.txt").write_text(report, encoding="utf-8")
    print(f"\n[SAVED] lan_fzczpz_exact_stats.txt")


if __name__ == "__main__":
    main()