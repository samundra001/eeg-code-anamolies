#!/usr/bin/env python
"""
verify_critical_word.py

Confirms, from the stimulus files alone, that trigger codes ending in 0 mark the
critical word. The lists are read exactly as the presentation script
(PYerp2.sce) reads them, five lines per trial:

    line 1  number of words shown        (tNWords)
    line 2  position of the critical word (tPoCW)
    line 3  prelude (global variable line)
    line 4  code line, split on single spaces, shown one word at a time
    line 5  port code; the critical word gets this code (x0), the next word x1,
            the word after that x2

Three checks:
  1. Each code line has exactly "number of words" tokens.
  2. The four list versions of each item (same item, different condition)
     first differ at the critical-word position. If the critical-word position
     is right, the place where the conditions start to differ must be exactly
     that word.
  3. Prints the critical word for a few items per condition, marked with
     >>> <<<, so you can see it with your own eyes.

Run in mne_stable:
    python verify_critical_word.py
"""

from collections import defaultdict
from pathlib import Path

STIM_DIR = Path("/project/srnepal/eeg-code-anamolies/data/stimuli")
FILES = [STIM_DIR / f"Stimuli_v4_List{i}.txt" for i in range(1, 5)]

CONDITION = {
    110: "well-formed (variable)", 115: "well-formed (keyword)",
    130: "semantic",
    220: "syntactic (variable)", 225: "syntactic (keyword)",
    240: "doubly (variable)", 245: "doubly (keyword)",
    101: "practice", 201: "practice",
}
EXAMPLES_PER_CONDITION = 3


def read_blocks(path):
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8", errors="replace")]
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) % 5:
        print(f"WARNING {path.name}: {len(lines)} lines is not a multiple of 5; "
              f"blank lines inside the file would shift every block after them.")
    blocks = []
    for i in range(0, len(lines) - len(lines) % 5, 5):
        n_words, pos, prelude, sentence, code = lines[i:i + 5]
        blocks.append(dict(n_words=int(n_words.strip()), pos=int(pos.strip()),
                           prelude=prelude, sentence=sentence,
                           tokens=sentence.split(" "), code=int(code.strip())))
    return blocks


def show(block):
    toks = list(block["tokens"])
    p = block["pos"] - 1
    if 0 <= p < len(toks):
        toks[p] = f">>>{toks[p]}<<<"
    return " ".join(toks)


def main():
    lists = []
    for f in FILES:
        if not f.exists():
            raise SystemExit(f"Missing stimulus file: {f}")
        lists.append(read_blocks(f))
        print(f"{f.name}: {len(lists[-1])} trials")
    n_items = min(len(b) for b in lists)
    print()

    # Check 1: token count matches the declared number of words
    bad_count = [(li + 1, i + 1, b) for li, blocks in enumerate(lists)
                 for i, b in enumerate(blocks) if len(b["tokens"]) != b["n_words"]]
    print("CHECK 1  code line has exactly 'number of words' tokens")
    print(f"  mismatches: {len(bad_count)} of {sum(len(b) for b in lists)} trials")
    for li, i, b in bad_count[:5]:
        print(f"    List{li} trial {i}: declared {b['n_words']}, found {len(b['tokens'])}: {b['sentence']}")
    print()

    # Check 2: across lists, versions of an item first differ at the critical word
    aligned = match = differ_none = 0
    misses = []
    for i in range(n_items):
        versions = [blocks[i] for blocks in lists]
        if len({v["prelude"] for v in versions}) != 1:
            continue  # items not aligned by position across lists; skip
        aligned += 1
        max_len = max(len(v["tokens"]) for v in versions)
        first_diff = next((k + 1 for k in range(max_len)
                           if len({v["tokens"][k] if k < len(v["tokens"]) else None
                                   for v in versions}) > 1), None)
        if first_diff is None:
            differ_none += 1
            continue
        if all(v["pos"] == first_diff for v in versions):
            match += 1
        else:
            misses.append((i + 1, first_diff, versions))
    print("CHECK 2  across the four lists, item versions first differ at the critical word")
    print(f"  items aligned across lists (same prelude): {aligned} of {n_items}")
    print(f"  first difference == critical-word position: {match}")
    print(f"  first difference elsewhere: {len(misses)}")
    print(f"  identical in all lists (no difference found): {differ_none}")
    for item, fd, versions in misses[:5]:
        print(f"    item {item}: first difference at word {fd}, "
              f"declared critical positions {[v['pos'] for v in versions]}")
        for v in versions:
            print(f"       [{v['code']}] {show(v)}")
    if aligned == 0:
        print("  NOTE: items are not in the same order across lists, so this check could not run.")
    print()

    # Check 3: eyeball the critical word per condition
    print("CHECK 3  critical word per condition (marked >>> <<<)")
    seen = defaultdict(int)
    for blocks in lists:
        for b in blocks:
            name = CONDITION.get(b["code"], f"code {b['code']}")
            if seen[name] < EXAMPLES_PER_CONDITION:
                print(f"  {b['code']}  {name:<24} {show(b)}")
                seen[name] += 1
    print()
    print("HOW TO READ")
    print("  Check 1 at 0 mismatches and Check 2 matching nearly every aligned item mean the")
    print("  critical-word position is right, so trigger x0 marks the critical word.")
    print("  In Check 3, the marked word should be the broken token for syntactic trials")
    print("  (e.g. a quoted string or a replaced keyword) and the implausible name for")
    print("  semantic trials; for well-formed trials it is the same position, unchanged.")


if __name__ == "__main__":
    main()