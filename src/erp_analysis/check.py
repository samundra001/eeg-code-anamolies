#!/usr/bin/env python3
"""
isolation_check_novice_drop.py

Quick diagnostic: reads temporal_dynamics_excluded_v2.txt to see which
specific subjects were excluded, splits them by expertise, and reports
counts -- to determine whether the novice amplitude drop (-2.04 to
-0.84uV) is driven by a small number of specific excluded novices.

Run after 21_temporal_dynamics_expertise_v2.py.
"""

from pathlib import Path

BASE_DIR = Path("/project/srnepal/eeg-code-anamolies")
OUT_DIR  = BASE_DIR / "outputs" / "topography"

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

log_path = OUT_DIR / "temporal_dynamics_excluded_v2.txt"
if not log_path.exists():
    print(f"ERROR: {log_path} not found. Run 21_temporal_dynamics_expertise_v2.py first.")
    raise SystemExit(1)

lines = log_path.read_text().splitlines()
excluded_experts = []
excluded_novices = []

for line in lines:
    sub = line.split(":")[0].strip()
    grp = EXPERTISE_MAP.get(sub, "Unknown")
    if grp == "Expert":
        excluded_experts.append(sub)
    elif grp == "Novice":
        excluded_novices.append(sub)

print(f"Total excluded: {len(lines)}")
print(f"  Excluded Experts: {len(excluded_experts)}  -> {excluded_experts}")
print(f"  Excluded Novices: {len(excluded_novices)}  -> {excluded_novices}")
print()
print(f"Original novice n = 23, excluded {len(excluded_novices)} -> remaining {23 - len(excluded_novices)}")
print(f"Original expert n = 31, excluded {len(excluded_experts)} -> remaining {31 - len(excluded_experts)}")
print()
frac_novice_excluded = len(excluded_novices) / 23
frac_expert_excluded = len(excluded_experts) / 31
print(f"Fraction of novice group excluded: {frac_novice_excluded:.1%}")
print(f"Fraction of expert group excluded: {frac_expert_excluded:.1%}")

if frac_novice_excluded > frac_expert_excluded * 1.5:
    print("\n-> Novices were excluded at a disproportionately higher rate than experts.")
    print("   This alone could explain the amplitude drop: if noisier novice")
    print("   subjects happened to also show LARGER (compensatory or artifactual)")
    print("   negative deflections, removing them would shrink the group average.")
    print("   Recommend: report both n=23 and n=18 novice results with this caveat.")
else:
    print("\n-> Exclusion rate was roughly proportional between groups.")
    print("   The amplitude drop is less likely to be a simple selection artifact")
    print("   and more likely reflects genuine sensitivity of the novice estimate")
    print("   to a small, noisy subsample.")