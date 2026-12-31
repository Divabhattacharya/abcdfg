"""How many test/val R->I word references appear in the Wikipedia-train word list? (upper bound for reranking)"""
import gzip, json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import normalize, read_jsonl
for split in ("val", "test"):
    rows = [r for r in read_jsonl(f"data/{split}.jsonl") if r["level"] == "word" and r["dir"] == "r2i"]
    by = collections.defaultdict(list)
    for r in rows: by[r["lang"]].append(r)
    out = []
    for lang, rs in sorted(by.items()):
        vocab = {l.split("\t")[0] for l in gzip.open(f"lm/{lang}.unigram.tsv.gz", "rt", encoding="utf-8")}
        cov = sum(any(normalize(x, False) in vocab for x in r["refs"]) for r in rs) / len(rs)
        out.append(f"{lang} {100*cov:.1f}")
    print(split, "refs in wiki-train vocab %:", " | ".join(out))
