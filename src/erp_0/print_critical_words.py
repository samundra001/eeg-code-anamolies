#!/usr/bin/env python3
"""
print_critical_words.py

For every stimulus line in the four list files, prints:
  - the critical word (where the violation is, or the intact word in well-formed code)
  - the three triggered words (critical, +1, +2) -> the only epochs in the dataset
  - the words with NO trigger (skipped: no EEG epoch exists for them)

How the critical word is found
  The same item appears in different conditions across the four lists (one version
  per list). Lines with the same global-variable line are versions of the same item;
  the word position where the versions differ is the critical word. This uses only
  the stimulus files, no assumption about the block numbers.
  For items identical in all lists (the extra semantic lines), the declared block
  number is used instead, and the row is marked "declared".
  The script also reports how well the declared block number matches the
  data-derived position (0-based and 1-based), to settle what that number means.

Words = the presented line split on blank space (items were shown "one at a
time, as defined by blank space"). Practice blocks (101, 201) are skipped.

Outputs (outputs/verification/):
  critical_words.csv     one row per stimulus line
  critical_words.txt     readable listing

USAGE:
  python print_critical_words.py
  python print_critical_words.py --stimuli-dir /path/to/stimuli
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BASE_DIR = Path("/project/srnepal/eeg-code-anamolies")
DEFAULT_STIM = BASE_DIR / "data" / "stimuli"
OUT_DIR = BASE_DIR / "outputs" / "verification"

CONDITION = {110: "well_formed", 115: "well_formed", 130: "semantic",
             220: "syntactic", 225: "syntactic", 240: "doubly_anomalous",
             245: "doubly_anomalous"}
MANIP = {110: "variable", 115: "keyword", 130: "variable", 220: "variable",
         225: "keyword", 240: "variable", 245: "keyword"}
PRACTICE = {101, 201}

ONE_DIGIT = re.compile(r"^\d$")
ANY_NUM = re.compile(r"^\d+$")
CODE_LINE = re.compile(r"^\d{3,}$")


def parse_list(path: Path):
    lines = [l.rstrip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    blocks, i, n = [], 0, len(lines)
    while i < n:
        a = lines[i].strip()
        if ONE_DIGIT.match(a) and i + 1 < n and ONE_DIGIT.match(lines[i + 1].strip()):
            j, code = i + 2, []
            while j < n and not ANY_NUM.match(lines[j].strip()):
                if lines[j].strip():
                    code.append(lines[j].strip())
                j += 1
            if j < n and CODE_LINE.match(lines[j].strip()) and code:
                blocks.append({"file_line": i + 1, "num1": int(a),
                               "num2": int(lines[i + 1].strip()),
                               "lines": code, "code": int(lines[j].strip())})
                i = j + 1
                continue
        i += 1
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stimuli-dir", default=str(DEFAULT_STIM))
    args = ap.parse_args()
    stim = Path(args.stimuli_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for ln in range(1, 5):
        f = stim / f"Stimuli_v4_List{ln}.txt"
        if not f.exists():
            print(f"List {ln}: {f} not found")
            continue
        order = 0
        for b in parse_list(f):
            if b["code"] in PRACTICE:
                continue
            words = b["lines"][-1].split()
            rows.append({"list": ln, "trial_order": order, "file_line": b["file_line"],
                         "code": b["code"],
                         "condition": CONDITION.get(b["code"], "unknown"),
                         "manipulation": MANIP.get(b["code"], ""),
                         "item_key": " | ".join(b["lines"][:-1]),
                         "words": words, "num1": b["num1"], "num2": b["num2"]})
            order += 1

    # Critical position from the differences between versions of the same item
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item_key"]].append(r)
    for key, versions in by_item.items():
        diff = set()
        if len({" ".join(v["words"]) for v in versions}) > 1:
            n_max = max(len(v["words"]) for v in versions)
            for p in range(n_max):
                toks = {v["words"][p] if p < len(v["words"]) else None for v in versions}
                if len(toks) > 1:
                    diff.add(p)
        for v in versions:
            v["n_versions"] = len(versions)
            if diff:
                v["crit_pos"], v["source"] = min(diff), "versions"
                v["n_diff_positions"] = len(diff)
            else:
                v["crit_pos"], v["source"], v["n_diff_positions"] = None, "declared", 0

    # What does the declared number mean? Compare with data-derived positions
    known = [r for r in rows if r["source"] == "versions"]
    agree = Counter()
    for r in known:
        for name, guess in (("num2 as 0-based", r["num2"]), ("num2 as 1-based", r["num2"] - 1),
                            ("num1 as 0-based", r["num1"]), ("num1 as 1-based", r["num1"] - 1)):
            agree[name] += guess == r["crit_pos"]
    best_rule, best_hits = max(agree.items(), key=lambda kv: kv[1]) if known else ("num2 as 1-based", 0)
    offset = 0 if "0-based" in best_rule else 1
    field = "num2" if best_rule.startswith("num2") else "num1"
    for r in rows:
        if r["crit_pos"] is None:
            r["crit_pos"] = r[field] - offset
        r["declared_matches"] = (r[field] - offset) == r["crit_pos"]

    # Triggered vs skipped words
    out = []
    for r in rows:
        w, p = r["words"], r["crit_pos"]
        valid = p is not None and 0 <= p < len(w)
        trig = [i for i in (p, p + 1, p + 2) if valid and i < len(w)]
        out.append({
            "list": r["list"], "trial_order": r["trial_order"], "file_line": r["file_line"],
            "code": r["code"], "condition": r["condition"], "manipulation": r["manipulation"],
            "line": " ".join(w), "n_words": len(w),
            "critical_pos_1based": p + 1 if valid else None,
            "critical_word": w[p] if valid else "",
            "trigger_+1": w[p + 1] if valid and p + 1 < len(w) else "",
            "trigger_+2": w[p + 2] if valid and p + 2 < len(w) else "",
            "n_triggered": len(trig),
            "skipped_words": " ".join(x for i, x in enumerate(w) if i not in trig),
            "n_skipped": len(w) - len(trig),
            "critical_source": r["source"], "declared_matches": r["declared_matches"],
            "n_versions": r["n_versions"], "n_diff_positions": r["n_diff_positions"],
            "item_key": r["item_key"],
        })
    df = pd.DataFrame(out)
    df.to_csv(OUT_DIR / "critical_words.csv", index=False)

    # Readable listing
    L = ["=" * 100, "CRITICAL WORDS AND TRIGGERED vs SKIPPED WORDS", "=" * 100, ""]
    L.append(f"Stimulus lines: {len(df)}   (4 lists x 160)")
    L.append(f"Critical word found from differing versions: {(df.critical_source=='versions').sum()}"
             f"   from declared number: {(df.critical_source=='declared').sum()}")
    L.append("Declared-number check (on lines where versions differ):")
    for name, hits in sorted(agree.items(), key=lambda kv: -kv[1]):
        L.append(f"   {name:<18} matches {hits}/{len(known)}")
    L.append(f"   -> using '{best_rule}' for lines without differing versions")
    multi = (df.n_diff_positions > 1).sum()
    if multi:
        L.append(f"Lines where versions differ at more than one word: {multi} "
                 "(first differing word taken as critical; usually the variable is "
                 "reused later, e.g. print(animal))")
    L.append(f"Lines with fewer than 3 triggered words (critical near the end): "
             f"{(df.n_triggered < 3).sum()}")
    L.append(f"Words per line: {df.n_words.min()}-{df.n_words.max()}   "
             f"skipped (no trigger) per line: {df.n_skipped.min()}-{df.n_skipped.max()}, "
             f"total {df.n_skipped.sum()}")
    L.append(f"Critical position (1-based): {df.critical_pos_1based.value_counts().sort_index().to_dict()}")
    L.append("")
    for ln, g in df.groupby("list"):
        L += ["-" * 100, f"LIST {ln}", "-" * 100,
              f"{'#':>3} {'code':>4} {'condition':<17} {'crit':>4}  {'critical':<20} "
              f"{'+1':<14} {'+2':<14} line"]
        for _, r in g.iterrows():
            flag = "" if r.declared_matches else "  [declared number differs]"
            src = "" if r.critical_source == "versions" else "  (declared)"
            L.append(f"{r.trial_order:>3} {r.code:>4} {r.condition:<17} "
                     f"{str(r.critical_pos_1based):>4}  {r.critical_word:<20} "
                     f"{r['trigger_+1']:<14} {r['trigger_+2']:<14} {r.line}{src}{flag}")
        L.append("")
    txt = "\n".join(L)
    (OUT_DIR / "critical_words.txt").write_text(txt, encoding="utf-8")
    print("\n".join(L[:14]))
    print(f"\n[SAVED] {OUT_DIR / 'critical_words.csv'}")
    print(f"[SAVED] {OUT_DIR / 'critical_words.txt'}  (full listing, all 640 lines)")


if __name__ == "__main__":
    main()