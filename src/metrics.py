"""Metrics: word exact match and CER (multi-reference), sentence WER and CER.

All metrics are computed after common.normalize() on both sides (and also raw, without it).
Lengths and edit distances count Unicode code points (after NFC), so a Devanagari conjunct
such as क्ष counts as 3 characters (क + ् + ष).

Corpus-level rates: CER = total character edits / total reference characters,
WER = total word edits / total reference words.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import normalize  # noqa: E402

try:  # fast C++ Levenshtein if installed; the pure-Python version below gives identical numbers
    from rapidfuzz.distance import Levenshtein as _lev

    def edit_distance(a, b):
        return _lev.distance(a, b)
except ImportError:  # pragma: no cover
    def edit_distance(a, b):
        """Levenshtein distance between two sequences (strings or lists of words)."""
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def score_items(items, use_norm=True):
    """items: dicts with 'hyp', 'refs', 'dir', 'level'. Returns a dict of metrics.

    Word level: exact match = hypothesis equals ANY accepted reference;
                CER uses the reference closest to the hypothesis.
    Sentence level: one reference per sentence; WER and CER.
    """
    n = em = char_err = char_len = word_err = word_len = 0
    for it in items:
        roman_target = it["dir"] == "i2r"
        prep = (lambda s: normalize(s, roman_target)) if use_norm else (lambda s: s.strip())
        hyp = prep(it["hyp"])
        refs = [prep(r) for r in it["refs"]]
        n += 1
        if it["level"] == "word":
            em += hyp in refs
            d, ref = min((edit_distance(hyp, r), r) for r in refs)
            char_err += d
            char_len += len(ref)
        else:  # Dakshina sentences have one reference; the chat set may list spelling variants
            ref = min(refs, key=lambda r: edit_distance(hyp, r))
            em += hyp == ref
            char_err += edit_distance(hyp, ref)
            char_len += len(ref)
            word_err += edit_distance(hyp.split(), ref.split())
            word_len += len(ref.split())
    out = {"n": n, "exact_match": 100.0 * em / max(n, 1), "cer": 100.0 * char_err / max(char_len, 1)}
    if word_len:
        out["wer"] = 100.0 * word_err / word_len
    return out


def _selftest():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("a b c".split(), "a x c d".split()) == 2
    items = [{"hyp": "Namaste!", "refs": ["namaste", "namasthe"], "dir": "i2r", "level": "word"},
             {"hyp": "नमस्ते", "refs": ["नमस्कार"], "dir": "r2i", "level": "word"}]
    m = score_items(items)
    assert m["exact_match"] == 50.0, m
    print("metrics selftest ok", m)


if __name__ == "__main__":
    _selftest()
