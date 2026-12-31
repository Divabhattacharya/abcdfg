"""Round 2 data: back-transliteration of native Wikipedia TRAIN sentences.

A round-1 model romanizes native sentences (Indic -> Roman). Each pair
(model romanization -> original native sentence) becomes an extra Roman -> Indic training example.
The target side is real human text; only the input side is synthetic.

Sources and exclusions:
  * only *.wiki-filt.train.text.shuf.txt.gz (Dakshina's dev/test sentences come from the
    separate wiki-filt validation text);
  * any sentence equal to a Dakshina dev or test native sentence is dropped as well;
  * sentences of 4-40 words, without Latin letters.
"""
import argparse
import gzip
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LANGS, END_OF_TURN, Segmenter, extract_answer, read_jsonl, write_jsonl  # noqa: E402


def wiki_sentences(dakshina, lang, k, exclude):
    path = os.path.join(dakshina, lang, "native_script_wikipedia", f"{lang}.wiki-filt.train.text.shuf.txt.gz")
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = unicodedata.normalize("NFC", " ".join(line.split()))
            n = len(s.split())
            if 4 <= n <= 40 and s not in exclude and not any("a" <= c.lower() <= "z" for c in s):
                out.append(s)
                if len(out) >= k:
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer_json", required=True)
    ap.add_argument("--arm", choices=["N", "C"], default="N")
    ap.add_argument("--dakshina", required=True)
    ap.add_argument("--data_dir", required=True, help="dir with val.jsonl/test.jsonl (for exclusion)")
    ap.add_argument("--per_lang", type=int, default=20000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    # every native sentence of Dakshina's romanized dev and test files is excluded
    exclude = set()
    for split in ("dev", "test"):
        for lang in LANGS:
            p = os.path.join(args.dakshina, lang, "romanized", f"{lang}.romanized.rejoined.{split}.native.txt")
            with open(p, encoding="utf-8") as f:
                exclude |= {unicodedata.normalize("NFC", " ".join(l.split())) for l in f}
    seg = Segmenter(args.tokenizer_json, args.arm)
    rows = []
    for lang in LANGS:
        for s in wiki_sentences(args.dakshina, lang, args.per_lang, exclude):
            rows.append({"lang": lang, "native": s})
        print(lang, sum(r["lang"] == lang for r in rows), flush=True)
    prompts = [TokensPrompt(prompt_token_ids=seg.prompt_ids(r["lang"], "i2r", r["native"])) for r in rows]
    params = [SamplingParams(temperature=0.0, max_tokens=3 * len(seg.payload_ids(r["native"])) + 64,
                             stop_token_ids=[END_OF_TURN, 1]) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, seed=0,
              enable_prefix_caching=True)
    outs = llm.generate(prompts, params)
    res = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        roman = extract_answer(seg.decode(list(c.token_ids)))
        if c.finish_reason == "stop" and roman:
            res.append({"lang": r["lang"], "dir": "r2i", "level": "sentence", "src": roman, "tgt": r["native"],
                        "synthetic": True})
    write_jsonl(args.out, res)
    print("kept", len(res), "of", len(rows))


if __name__ == "__main__":
    main()
