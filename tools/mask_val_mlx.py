"""(Run on a laptop with MLX: pip install mlx-lm.) Validation check of script-constrained decoding (main model avg34, Roman->Indic only).

Mask (fixed before looking at any masked output): at each step, forbid every token that contains a
letter or mark from a script other than the target script or Latin. Digits, punctuation, symbols,
spaces, ZWJ/ZWNJ, byte-fallback tokens and <end_of_turn> stay allowed. Because greedy decoding only
changes when the unmasked argmax was forbidden, items whose unmasked output has no forbidden
character give the same output; only the other items are re-decoded (masked and unmasked, on this Mac).
"""
import json, os, sys, time, unicodedata, collections
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (needs the run outputs, see README)
OUT = os.path.join(P, "results")
sys.path.insert(0, P + "/src")
from common import Segmenter, END_OF_TURN, LANGS, in_script, target_script
from metrics import score_items
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

def forbidden_char(c, sc):
    if unicodedata.category(c)[0] not in "LM":
        return False
    if in_script(c, sc):
        return False
    return not unicodedata.name(c, "").startswith("LATIN")

MD = P + "/runpod_results/A/runs/n_lr1e-4/avg34"
model, _ = load(MD)
seg = Segmenter(MD + "/tokenizer.json", "N")
vocab = seg.vocab
V = None
masks = {}

def mask_for(sc, n):
    if sc not in masks:
        allow = [True] * n
        for piece, i in vocab.items():
            if i >= n:
                continue
            if piece.startswith("<") and piece.endswith(">"):
                allow[i] = piece.startswith("<0x") or i == END_OF_TURN
                continue
            if any(forbidden_char(c, sc) for c in piece.replace("\u2581", " ")):
                allow[i] = False
        masks[sc] = mx.array(allow)
        print(f"mask {sc}: {sum(allow)} of {n} tokens allowed", flush=True)
    return masks[sc]

def run(lang, src, masked, max_tok=256):
    ids = seg.prompt_ids(lang, "r2i", src)
    procs = []
    if masked:
        sc = target_script(lang, "r2i")
        def proc(tokens, logits):
            m = mask_for(sc, logits.shape[-1])
            return mx.where(m, logits, mx.array(-float("inf"), dtype=logits.dtype))
        procs = [proc]
    out = []
    for tok, _ in generate_step(mx.array(ids), model, max_tokens=max_tok, logits_processors=procs):
        tok = int(tok)
        if tok == END_OF_TURN:
            break
        out.append(tok)
    return seg.decode(out).strip()

val = [json.loads(l) for l in open(P + "/runpod_results/A/preds/val_n_lr1e-4_avg34.jsonl")]
aff = [i for i, r in enumerate(val) if r["dir"] == "r2i"
       and any(forbidden_char(c, target_script(r["lang"], "r2i")) for c in r["hyp"])]
print("affected items:", len(aff), flush=True)
t = time.time()
rec = []
with open(OUT + "/mask_val_items.jsonl", "w") as f:
    for k, i in enumerate(aff):
        r = val[i]
        u = run(r["lang"], r["src"], False)
        m = run(r["lang"], r["src"], True)
        row = dict(idx=i, lang=r["lang"], level=r["level"], src=r["src"], refs=r["refs"], pod=r["hyp"], mac=u, masked=m)
        rec.append(row)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if k % 100 == 0:
            print(f"{k}/{len(aff)} {time.time()-t:.0f}s", flush=True)

def table(rows_by_variant):
    res = {}
    for name, rows in rows_by_variant.items():
        g = collections.defaultdict(list)
        for r in rows:
            if r["dir"] == "r2i":
                g[(r["lang"], r["level"])].append(r)
        res[name] = {k: score_items(v, use_norm=True) for k, v in g.items()}
    return res

base = val
mac = [dict(r) for r in val]
msk = [dict(r) for r in val]
for row in rec:
    mac[row["idx"]]["hyp"] = row["mac"]
    msk[row["idx"]]["hyp"] = row["masked"]
res = table({"pod": base, "mac_unmasked": mac, "mac_masked": msk})
lines = ["| lang | word EM pod | word EM unmasked | word EM masked | sent WER unmasked | sent WER masked | sent CER unmasked | sent CER masked |", "|---|---|---|---|---|---|---|---|"]
acc = collections.defaultdict(list)
for l in LANGS:
    w = [res[n][(l, "word")]["exact_match"] for n in ("pod", "mac_unmasked", "mac_masked")]
    s = [res[n][(l, "sentence")][m] for m in ("wer", "cer") for n in ("mac_unmasked", "mac_masked")]
    for j, v in enumerate(w + s):
        acc[j].append(v)
    lines.append(f"| {l} | " + " | ".join(f"{v:.1f}" for v in w + s) + " |")
lines.append("| **mean** | " + " | ".join(f"**{sum(v)/len(v):.2f}**" for v in acc.values()) + " |")
changed = sum(r["mac"] != r["masked"] for r in rec)
same_pod = sum(r["mac"] == r["pod"] for r in rec)
txt = (f"affected items {len(rec)}; masked output differs from unmasked in {changed}; "
       f"Mac unmasked == pod in {same_pod}/{len(rec)}; {time.time()-t:.0f}s\n\n" + "\n".join(lines))
open(OUT + "/mask_val_report.md", "w").write(txt + "\n")
print(txt)
