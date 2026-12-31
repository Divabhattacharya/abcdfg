"""Copy this pod's results to the private Hugging Face repo, so nothing depends on the Mac being awake.

Uploads predictions, reports, logs, state flags, training logs, and each run's chosen model
(the candidate named in state/BEST_<run>). Then checks that every local file is in the repo with the
same size and prints BACKUP_OK. usage: hf_backup.py A|B   (run from /workspace/st, HF_TOKEN set)
"""
import fnmatch
import glob
import os
import sys

from huggingface_hub import HfApi

POD = sys.argv[1]
REPO = os.environ["BACKUP_REPO"]  # a private Hugging Face repo of your own, e.g. "<user>/translit-runs"
RESULTS = ["preds/*.jsonl", "preds/*.json", "reports/*", "logs/*.log", "state/*", "runs/*/train_log.jsonl",
           "runs/*/train_args.json", "data/stats.json", "data/synth_r2i.jsonl"]
SKIP = ["state/lock_*", "*.tmp"]

api = HfApi()
expected = {}  # repo path -> local size
for pat in RESULTS:
    for f in glob.glob(pat):
        if os.path.isfile(f) and not any(fnmatch.fnmatch(f, s) for s in SKIP):
            expected[f"pod_{POD}/{f}"] = os.path.getsize(f)
api.upload_folder(repo_id=REPO, folder_path=".", path_in_repo=f"pod_{POD}", allow_patterns=RESULTS,
                  ignore_patterns=SKIP, commit_message=f"pod {POD}: results")
for b in glob.glob("state/BEST_*"):
    run, best = os.path.basename(b)[len("BEST_"):], open(b).read().strip()
    d = f"runs/{run}/{best}"
    for f in os.listdir(d):
        expected[f"models/{run}/{best}/{f}"] = os.path.getsize(os.path.join(d, f))
    api.upload_folder(repo_id=REPO, folder_path=d, path_in_repo=f"models/{run}/{best}",
                      commit_message=f"model {run}/{best}")
remote = {s.rfilename: s.size for s in api.model_info(REPO, files_metadata=True).siblings}
bad = [p for p, n in expected.items() if remote.get(p) != n]
print(f"{len(expected)} files checked, {len(bad)} missing or different", bad[:5])
if not bad:
    print("BACKUP_OK")
