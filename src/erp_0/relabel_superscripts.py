#!/usr/bin/env python3
"""
relabel_superscripts.py  --  rename the statistical-table superscripts in the
manuscript so that they appear in alphabetical order of first appearance in
the Results, and re-sort the rows of the statistical table (tab:stats).

USAGE
    python relabel_superscripts.py paper.tex            -> writes paper_relabeled.tex
The original file is never modified.

All renaming is done in ONE pass (old -> new), so letters cannot collide.
"""
import re
import sys
from pathlib import Path

# old label -> new label, in order of first appearance in the Results
MAPPING = {
    "a": "a", "b": "b", "c": "c", "d": "d",          # 3.1 N400/P600
    "T1": "e", "T2": "f",                              # 3.2 scalp (Cz/Pz vs Fz)
    "p": "g", "q": "h",                                # 3.3 clusters
    "e": "i", "f": "j", "g": "k", "h": "l",            # 3.4 sensitivity
    "l": "m", "m": "n", "n": "o", "o": "p",            # 3.5 P600 by expertise
    "r": "q", "s": "r",                                # 3.5 expertise clusters
    "i": "s", "j": "t", "k": "u",                      # 3.5 N400 by expertise
    "u": "v", "v": "w", "t": "x",                      # 3.6 main decoding
    "x": "y", "w": "z",                                # 3.6 control feature
    "af": "aa",                                        # 3.6 item control
    "y": "ab",                                         # 3.6 classifier comparison
    "z": "ac", "aa": "ad", "ab": "ae",                 # 3.6 EEGNet
    "ac": "af", "ae": "ag", "ad": "ah",                # 3.6 decoding by expertise
}

# matches ^a  ^{a}  ^{ab}  ^{T1}  (letters only; leaves 10^{-3} etc. alone)
PAT = re.compile(r"\^(?:\{(T1|T2|[a-z]{1,2})\}|([a-z])(?![a-zA-Z]))")


def fmt(lab):
    return f"^{{{lab}}}" if len(lab) > 1 else f"^{lab}"


def repl(m):
    old = m.group(1) or m.group(2)
    if old not in MAPPING:
        return m.group(0)
    return fmt(MAPPING[old])


def order_key(lab):
    return (len(lab), lab)          # a..z, then aa..ah


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    text = src.read_text(encoding="utf-8")

    # 1. rename every superscript in one pass
    new = PAT.sub(repl, text)

    # 2. re-sort the data rows of tab:stats
    start = new.find("\\label{tab:stats}")
    end = new.find("\\end{longtable}", start)
    if start == -1 or end == -1:
        sys.exit("tab:stats longtable not found")
    foot = new.rfind("\\endfoot", start, end)
    body_start = new.find("\n", foot) + 1
    body = new[body_start:end]
    rows = [r for r in body.split("\n") if r.strip()]
    row_lab = re.compile(r"^\s*\$\^(?:\{([a-z]{1,2})\}|([a-z]))\$")

    def lab_of(r):
        m = row_lab.match(r)
        return (m.group(1) or m.group(2)) if m else None

    labs = [lab_of(r) for r in rows]
    if None in labs:
        bad = [r for r, l in zip(rows, labs) if l is None]
        sys.exit("Could not read the label of these rows:\n" + "\n".join(bad))
    rows_sorted = [r for _, r in sorted(zip(labs, rows), key=lambda t: order_key(t[0]))]
    new = new[:body_start] + "\n".join(rows_sorted) + "\n" + new[end:]

    # 3. update the letter ranges in the tab:stats caption
    new = new.replace("ERP rows (a--o)", "ERP rows (a--f, i--p, s--u)")
    new = new.replace("Cluster rows (p--s)", "Cluster rows (g, h, q, r)")
    new = new.replace("Classification rows (t--af)", "Classification rows (v--ah)")
    new = new.replace("row af, leave-one-list-out", "row aa, leave-one-list-out")

    out = src.with_name(src.stem + "_relabeled.tex")
    out.write_text(new, encoding="utf-8")

    # report
    found = sorted({m.group(1) or m.group(2) for m in PAT.finditer(text)}, key=order_key)
    print(f"Superscripts found in input: {', '.join(found)}")
    missing = [k for k in MAPPING if k not in found]
    if missing:
        print(f"WARNING: labels in mapping but not in file: {missing}")
    print(f"Stats-table rows re-sorted: {len(rows_sorted)}")
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()