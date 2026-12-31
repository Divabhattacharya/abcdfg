"""Replace the word rows of a greedy prediction file with the reranked word rows (matched by id).

usage: merge_preds.py greedy.jsonl rerank.jsonl out.jsonl
Sentence rows stay greedy; the result has exactly the same ids as greedy.jsonl.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl  # noqa: E402

greedy, rerank, out = sys.argv[1:4]
rr = {r["id"]: r for r in read_jsonl(rerank)}
rows = []
for r in read_jsonl(greedy):
    if r["level"] == "word":
        r = dict(r, hyp=rr[r["id"]]["hyp"], hyp_greedy=r["hyp"])
    rows.append(r)
assert len(rr) == sum(r["level"] == "word" for r in rows), "rerank file must cover every word item"
write_jsonl(out, rows)
print("merged", len(rows), "rows ->", out)
