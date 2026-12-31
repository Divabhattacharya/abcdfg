"""Build train / validation / test files from Dakshina v1.0.

Rules (from the assignment and from checking the files):
  * Words: train on lexicons/*.train.tsv only. lexicons/*.dev.tsv is the word validation set,
    lexicons/*.test.tsv the word test set.
  * Sentences: train on romanized/*.rejoined.dev.{native,roman}.txt only, holding 10% of it out
    as sentence validation. romanized/*.rejoined.test.* is the sentence test set.
  * The combined files (rejoined.tsv, split.tsv, aligned*.tsv) mix dev and test, so they are
    never read.
  * Some native sentences occur in both dev and test (11-42 per language). They are removed from
    training, and duplicate sentences inside dev are kept once.

Output (one JSON object per line):
  train.jsonl  {"lang","dir","level","src","tgt"}
  val.jsonl    {"id","lang","dir","level","src","refs"}   (refs = every accepted answer)
  test.jsonl   same fields as val.jsonl
"""
import argparse
import collections
import json
import os
import random
import sys
import unicodedata
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LANGS, write_jsonl  # noqa: E402


def nfc(s):
    return unicodedata.normalize("NFC", s.strip())


def read_lexicon(path):
    """Rows of (native, roman, attestation count)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            native, roman, count = nfc(parts[0]), nfc(parts[1]), int(parts[2])
            if native and roman:
                rows.append((native, roman, count))
    return rows


def read_lines(path):
    """One entry per line; empty lines are kept so the native and roman files stay aligned."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [nfc(l) for l in lines]


def read_parallel(native_path, roman_path):
    nat, rom = read_lines(native_path), read_lines(roman_path)
    assert len(nat) == len(rom), (native_path, len(nat), len(rom))
    return list(zip(nat, rom))


def grouped(rows, key_col, ref_col):
    """Group lexicon rows by one column; the refs are every value of the other column,
    most attested first."""
    g = collections.defaultdict(collections.Counter)
    for r in rows:
        g[r[key_col]][r[ref_col]] += r[2]
    return {k: [v for v, _ in c.most_common()] for k, c in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dakshina", required=True, help="path to dakshina_dataset_v1.0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--val_words", type=int, default=1000,
                    help="word validation items per language and direction (sampled from lexicon dev)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(0)
    train, val, test, stats = [], [], [], {}

    for lang in args.langs.split(","):
        lex = os.path.join(args.dakshina, lang, "lexicons", f"{lang}.translit.sampled.%s.tsv")
        rom = os.path.join(args.dakshina, lang, "romanized", f"{lang}.romanized.rejoined.%s.%s.txt")
        lex_train, lex_dev, lex_test = (read_lexicon(lex % s) for s in ("train", "dev", "test"))
        st = {}

        # ---- word training data
        pairs = sorted({(r, n) for n, r, _ in lex_train})            # every (roman, native) pair once
        for r, n in pairs:
            train.append({"lang": lang, "dir": "r2i", "level": "word", "src": r, "tgt": n})
        best_roman = {n: refs[0] for n, refs in grouped(lex_train, 0, 1).items()}
        for n, r in sorted(best_roman.items()):                       # native -> most attested roman
            train.append({"lang": lang, "dir": "i2r", "level": "word", "src": n, "tgt": r})
        st["train_word_r2i"], st["train_word_i2r"] = len(pairs), len(best_roman)
        test_natives = {n for n, _, _ in lex_test}
        st["lexicon_train_test_native_overlap"] = len(best_roman.keys() & test_natives)

        # ---- word validation (sampled from lexicon dev) and test (all of lexicon test)
        for split_rows, dest, name, cap in ((lex_dev, val, "val", args.val_words),
                                            (lex_test, test, "test", None)):
            for d, key_col, ref_col in (("r2i", 1, 0), ("i2r", 0, 1)):
                items = sorted(grouped(split_rows, key_col, ref_col).items())
                if cap and len(items) > cap:
                    items = sorted(rng.sample(items, cap))
                for i, (src, refs) in enumerate(items):
                    dest.append({"id": f"{lang}-word-{d}-{i}", "lang": lang, "dir": d,
                                 "level": "word", "src": src, "refs": refs})
                st[f"{name}_word_{d}"] = len(items)

        # ---- sentences: dev = train + 10% validation; test = test
        dev_pairs = read_parallel(rom % ("dev", "native"), rom % ("dev", "roman"))
        test_pairs = read_parallel(rom % ("test", "native"), rom % ("test", "roman"))
        test_native = {n for n, _ in test_pairs}
        seen, kept, n_overlap, n_dup = set(), [], 0, 0
        for n, r in dev_pairs:
            if not n or not r:
                continue
            if n in test_native:
                n_overlap += 1
                continue
            if n in seen:
                n_dup += 1
                continue
            seen.add(n)
            kept.append((n, r))
        st["dev_sent_in_test_removed"], st["dev_sent_duplicates_removed"] = n_overlap, n_dup
        n_val = 0
        for j, (n, r) in enumerate(kept):
            if zlib.crc32(n.encode("utf-8")) % 10 == 0:               # deterministic 10% hold-out
                val.append({"id": f"{lang}-sentence-r2i-{j}", "lang": lang, "dir": "r2i",
                            "level": "sentence", "src": r, "refs": [n]})
                val.append({"id": f"{lang}-sentence-i2r-{j}", "lang": lang, "dir": "i2r",
                            "level": "sentence", "src": n, "refs": [r]})
                n_val += 1
            else:
                train.append({"lang": lang, "dir": "r2i", "level": "sentence", "src": r, "tgt": n})
                train.append({"lang": lang, "dir": "i2r", "level": "sentence", "src": n, "tgt": r})
        st["train_sentences"], st["val_sentences"] = len(kept) - n_val, n_val
        for j, (n, r) in enumerate(test_pairs):
            test.append({"id": f"{lang}-sentence-r2i-{j}", "lang": lang, "dir": "r2i",
                         "level": "sentence", "src": r, "refs": [n]})
            test.append({"id": f"{lang}-sentence-i2r-{j}", "lang": lang, "dir": "i2r",
                         "level": "sentence", "src": n, "refs": [r]})
        st["test_sentences"] = len(test_pairs)
        stats[lang] = st
        print(lang, json.dumps(st))

    # final guard: no training (source, target) pair may be a (test input, accepted answer) pair.
    # (A roman word can legitimately be in train and test with DIFFERENT native words, e.g.
    #  'adi' -> अड़ी in train and आदि in test; that is ambiguity, not leakage.)
    test_refs = {(t["lang"], t["dir"], t["level"], t["src"]): set(t["refs"]) for t in test}
    leaked = sum(t["tgt"] in test_refs.get((t["lang"], t["dir"], t["level"], t["src"]), ())
                 for t in train)
    same_src = sum((t["lang"], t["dir"], t["level"], t["src"]) in test_refs for t in train)
    stats["_train_pairs_equal_to_a_test_pair"] = leaked
    stats["_train_sources_equal_to_a_test_source"] = same_src
    print("train pairs equal to a test pair:", leaked, "| train sources equal to a test source:", same_src)
    if leaked:
        # hard stop: never write a training file that contains a test (input, answer) pair
        raise SystemExit(f"LEAK: {leaked} training pairs equal a test pair; no files written")

    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "val.jsonl"), val)
    write_jsonl(os.path.join(args.out, "test.jsonl"), test)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("train", len(train), "val", len(val), "test", len(test))


if __name__ == "__main__":
    main()
