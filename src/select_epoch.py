"""Pick the best checkpoint on the VALIDATION set (the test set is never used for any choice).

Rule (fixed before looking at any fine-tuned number):
  dev score = mean word exact match (all languages, both directions)
              - mean sentence CER (all languages, both directions)
Candidates: every saved epoch of every run, plus the weight average of the last two epochs of each run.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import score_file  # noqa: E402


def dev_score(res):
    em = [m["exact_match"] for k, m in res.items() if k.endswith("|word")]
    cer = [m["cer"] for k, m in res.items() if k.endswith("|sentence")]
    return sum(em) / len(em) - sum(cer) / len(cer), sum(em) / len(em), sum(cer) / len(cer)


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob("preds/val_*.jsonl")):
        name = re.sub(r"^val_|\.jsonl$", "", os.path.basename(f))
        s, em, cer = dev_score(score_file(f))
        rows.append((s, name, em, cer))
        print(f"{name:28s} dev_score {s:7.2f}  word EM {em:6.2f}  sentence CER {cer:6.2f}", flush=True)
    best = max(rows)
    print("BEST", best[1])
    json.dump([dict(name=n, dev_score=s, word_em=e, sent_cer=c) for s, n, e, c in rows],
              open("preds/val_selection.json", "w"), indent=1)
