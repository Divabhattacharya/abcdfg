"""Rerank Roman->Indic word n-best lists with the Wikipedia word-frequency prior.

score(c) = model log-prob(c) + lam * log P_wiki(c),  P_wiki(c) = (count(c) + 1) / (N + V)
lam is chosen per language on the VALIDATION n-best lists (grid search on exact match) and
then applied unchanged to the test lists. Indic->Roman items keep the model's best candidate.
"""
import argparse
import gzip
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import normalize, read_jsonl, write_jsonl  # noqa: E402

GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]


def load_lm(lm_dir, lang):
    cnt = {}
    with gzip.open(os.path.join(lm_dir, f"{lang}.unigram.tsv.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            cnt[w] = int(c)
    total, V = sum(cnt.values()), len(cnt) + 1
    return lambda w: math.log((cnt.get(normalize(w, False), 0) + 1) / (total + V))


def pick(row, lm, lam):
    if row["dir"] != "r2i" or not row["cands"]:
        return row["cands"][0][0] if row["cands"] else ""
    return max(row["cands"], key=lambda c: c[1] + lam * lm(c[0]))[0]


def em(rows, lm, lam):
    ok = sum(normalize(pick(r, lm, lam), False) in {normalize(x, False) for x in r["refs"]} for r in rows)
    return 100.0 * ok / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_nbest", required=True)
    ap.add_argument("--test_nbest", required=True)
    ap.add_argument("--lm_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    val, test = read_jsonl(args.val_nbest), read_jsonl(args.test_nbest)
    langs = sorted({r["lang"] for r in test})
    chosen = {}
    for lang in langs:
        lm = load_lm(args.lm_dir, lang)
        v = [r for r in val if r["lang"] == lang and r["dir"] == "r2i"]
        scores = {lam: em(v, lm, lam) for lam in GRID}
        best = max(GRID, key=lambda l: (scores[l], -l))
        chosen[lang] = {"lam": best, "val_em_by_lam": scores}
        for r in test:
            if r["lang"] == lang:
                r["hyp"] = pick(r, lm, best)
        print(lang, "lam", best, "val EM", round(scores[0.0], 2), "->", round(scores[best], 2), flush=True)
    write_jsonl(args.out, test)
    with open(args.out + ".lam.json", "w") as f:
        json.dump(chosen, f, indent=1)


if __name__ == "__main__":
    main()
