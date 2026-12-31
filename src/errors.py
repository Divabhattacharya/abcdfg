"""Error analysis: which characters does the model get wrong?

For every wrong prediction the hypothesis is aligned to its closest reference (Levenshtein
edit operations) and each substitution / insertion / deletion is counted. Prints, per
(language, direction, level), the most frequent confusions and a few example errors.

usage: errors.py preds.jsonl [--top 8] [--examples 5] [--out errors.md]
"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import normalize, read_jsonl  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


def show(c):
    return {" ": "␣", "": "∅"}.get(c, c) if len(c) <= 1 else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    groups = collections.defaultdict(list)
    for r in read_jsonl(args.preds):
        groups[(r["lang"], r["dir"], r["level"])].append(r)
    lines = []
    for (lang, d, lev), rows in sorted(groups.items()):
        roman = d == "i2r"
        ops, wrong, ex = collections.Counter(), 0, []
        for r in rows:
            hyp = normalize(r["hyp"], roman)
            refs = [normalize(x, roman) for x in r["refs"]]
            if hyp in refs:
                continue
            wrong += 1
            ref = min(refs, key=lambda x: Levenshtein.distance(hyp, x))
            for op, i, j in Levenshtein.editops(ref, hyp):   # ref -> hyp
                if op == "replace":
                    ops[f"{show(ref[i])}→{show(hyp[j])}"] += 1
                elif op == "delete":
                    ops[f"{show(ref[i])}→∅"] += 1
                else:
                    ops[f"∅→{show(hyp[j])}"] += 1
            if len(ex) < args.examples and lev == "word":
                ex.append(f"{r['src']} → {r['hyp']} (ref {r['refs'][0]})")
        total = sum(ops.values())
        top = ", ".join(f"{k} {100 * v / max(total, 1):.0f}%" for k, v in ops.most_common(args.top))
        lines.append(f"**{lang} {d} {lev}**: {wrong}/{len(rows)} wrong; top edits: {top}")
        for e in ex:
            lines.append(f"  - {e}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
