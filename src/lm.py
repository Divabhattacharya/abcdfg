"""Word-frequency prior from Dakshina's native-script Wikipedia TRAIN text (no transliteration labels).

Only *.wiki-filt.train.text.shuf.txt.gz is read. The romanized dev/test sentences were drawn from
the wiki-filt VALIDATION text, which is never read here.
Output: lm/<lang>.unigram.tsv.gz with "word<TAB>count", words normalised as in evaluation.
"""
import argparse
import collections
import gzip
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LANGS, normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dakshina", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for lang in args.langs.split(","):
        path = os.path.join(args.dakshina, lang, "native_script_wikipedia", f"{lang}.wiki-filt.train.text.shuf.txt.gz")
        assert ".train." in path
        cnt = collections.Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                cnt.update(normalize(line, roman=False).split())
        with gzip.open(os.path.join(args.out, f"{lang}.unigram.tsv.gz"), "wt", encoding="utf-8") as f:
            for w, c in cnt.most_common():
                f.write(f"{w}\t{c}\n")
        print(lang, "tokens", sum(cnt.values()), "types", len(cnt), flush=True)


if __name__ == "__main__":
    main()
