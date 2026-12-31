"""Local checks: prompt ids == Gemma chat template, char-arm round trip, constraint coverage, token counts."""
import os, random, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import Segmenter, instruction, read_jsonl, in_script, target_script
from infer import EXTRA_OK
import metrics
tok = sys.argv[1]; data = sys.argv[2]
metrics._selftest()
N, C = Segmenter(tok, "N"), Segmenter(tok, "C")
val = read_jsonl(f"{data}/val.jsonl"); random.Random(0).shuffle(val)
same = 0
for r in val[:3000]:
    text = "<bos><start_of_turn>user\n" + instruction(r["lang"], r["dir"]) + "\n\n" + r["src"].strip() + "<end_of_turn>\n<start_of_turn>model\n"
    same += N.tok.encode(text, add_special_tokens=False).ids == N.prompt_ids(r["lang"], r["dir"], r["src"])
print(f"N prompt ids identical to full-template tokenisation: {same}/3000")
train = read_jsonl(f"{data}/train.jsonl")
bad = 0; samp = random.Random(1).sample(train, 20000)
for r in samp:
    for s in (r["src"], r["tgt"]):
        bad += C.decode(C.payload_ids(s)) != s.strip()
print("C round-trip failures:", bad, "of", 2 * len(samp))
# share of reference characters a script constraint would forbid
out = collections.Counter(); tot = collections.Counter(); ex = collections.defaultdict(collections.Counter)
for r in samp:
    sc = target_script(r["lang"], r["dir"])
    for c in r["tgt"]:
        tot[sc] += 1
        if not (in_script(c, sc) or c in EXTRA_OK):
            out[sc] += 1; ex[sc][c] += 1
for sc in tot:
    print(f"{sc:13s} forbidden chars {100*out[sc]/tot[sc]:.3f}%  top {ex[sc].most_common(6)}")
# token counts per epoch (sentence weight 2)
for name, seg in (("N", N), ("C", C)):
    n_tok = 0; n_ans = 0
    for r in samp:
        p = len(seg.prompt_ids(r["lang"], r["dir"], r["src"])); a = len(seg.answer_ids(r["tgt"]))
        w = 2 if r["level"] == "sentence" else 1
        n_tok += w * (p + a); n_ans += w * a
    f = len(train) / len(samp)
    print(f"arm {name}: ~{n_tok*f/1e6:.0f}M tokens/epoch, answer tokens ~{n_ans*f/1e6:.0f}M")
