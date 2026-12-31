"""Best candidate of ONE run on the validation set, by the rule fixed in src/select_epoch.py
(dev score = mean word exact match - mean sentence CER; candidates = every epoch + average of the last two).
usage: pick_run.py <run>   -> prints the candidate (e.g. epoch3), writes preds/val_selection_<run>.json
The test set is never read here."""
import glob
import json
import os
import re
import sys

sys.path.insert(0, "src")
from evaluate import score_file  # noqa: E402
from select_epoch import dev_score  # noqa: E402

run = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"preds/val_{run}_*.jsonl")):
    cand = re.sub(rf"^val_{re.escape(run)}_|\.jsonl$", "", os.path.basename(f))
    s, em, cer = dev_score(score_file(f))
    rows.append(dict(candidate=cand, dev_score=round(s, 3), word_em=round(em, 3), sent_cer=round(cer, 3)))
    print(f"{run} {cand:7s} dev_score {s:7.2f}  word EM {em:6.2f}  sentence CER {cer:6.2f}", file=sys.stderr)
assert rows, f"no validation predictions for {run}"
best = max(rows, key=lambda r: r["dev_score"])
with open(f"preds/val_selection_{run}.json", "w") as f:
    json.dump(dict(run=run, best=best["candidate"], candidates=rows), f, indent=1)
print(best["candidate"])
