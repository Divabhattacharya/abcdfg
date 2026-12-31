"""Score prediction files and write per (language x direction x level) tables.

usage: evaluate.py --pred base=preds_base.jsonl --pred ft=preds_ft.jsonl --out results/test
Writes <out>.json (every number) and <out>.md (tables: normalised metrics, with raw in the json).
"""
import argparse
import collections
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LANGS, in_script, read_jsonl, target_script  # noqa: E402
from metrics import score_items  # noqa: E402


def wrong_script(hyp, lang, direction):
    """Format failure: empty output, or fewer than half of its letters in the target script."""
    letters = [c for c in hyp if unicodedata.category(c)[0] in "LM"]
    if not letters:
        return True
    sc = target_script(lang, direction)
    return sum(in_script(c, sc) for c in letters) < 0.5 * len(letters)


def score_file(path):
    groups = collections.defaultdict(list)
    for r in read_jsonl(path):
        groups[(r["lang"], r["dir"], r["level"])].append(r)
    out = {}
    for (lang, d, lev), items in sorted(groups.items()):
        m = score_items(items, use_norm=True)
        raw = score_items(items, use_norm=False)
        m["raw_exact_match"], m["raw_cer"] = raw["exact_match"], raw["cer"]
        if "wer" in raw:
            m["raw_wer"] = raw["wer"]
        m["format_fail"] = 100.0 * sum(wrong_script(r["hyp"], lang, d) for r in items) / len(items)
        m["hit_max_tokens"] = 100.0 * sum(r.get("finish") == "length" for r in items) / len(items)
        out[f"{lang}|{d}|{lev}"] = m
    return out


def table(results, level, metric_names):
    names = list(results)
    lines = []
    for d in ("r2i", "i2r"):
        title = "Roman -> Indic" if d == "r2i" else "Indic -> Roman"
        lines.append(f"\n**{level}s, {title}**\n")
        head = "| lang | " + " | ".join(f"{n} {m}" for m in metric_names for n in names) + " |"
        lines.append(head)
        lines.append("|" + "---|" * (1 + len(names) * len(metric_names)))
        avg = collections.defaultdict(list)
        for lang in LANGS:
            key = f"{lang}|{d}|{level}"
            if not all(key in results[n] for n in names):
                continue
            cells = []
            for m in metric_names:
                for n in names:
                    v = results[n][key][m]
                    avg[(m, n)].append(v)
                    cells.append(f"{v:.1f}")
            lines.append(f"| {lang} | " + " | ".join(cells) + " |")
        if avg:
            lines.append("| **mean** | " + " | ".join(
                f"**{sum(avg[(m, n)]) / len(avg[(m, n)]):.1f}**" for m in metric_names for n in names) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, help="name=path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        results[name] = score_file(path)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(results, f, indent=1)
    md = ["Metrics after normalisation (NFC, Latin lowercased, punctuation removed). "
          "EM = exact match %, CER/WER in %. Raw (unnormalised) numbers are in the JSON."]
    md.append(table(results, "word", ["exact_match", "cer"]))
    md.append(table(results, "sentence", ["wer", "cer"]))
    md.append(table(results, "word", ["format_fail"]))
    md.append(table(results, "sentence", ["format_fail"]))
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
