"""Generate transliterations with vLLM.

Greedy decoding (temperature 0) for every model, so base and fine-tuned models are compared
with the same prompt and the same decoding. Gemma's own generation_config samples by default
(top_k 64, top_p 0.95); that is NOT used here.

Optional --constrain script: at every step only tokens made of characters of the target script
(plus digits, punctuation and space) may be produced. This is reported as a separate setting.

Optional --constrain other_script (the setting chosen on validation, 2026-12-31): forbid only tokens
that contain a letter or mark from a script other than the target script or Latin. Digits, punctuation,
symbols, spaces, ZWJ/ZWNJ, byte-fallback tokens and <end_of_turn> stay allowed. Greedy output changes only
where the unconstrained model would have written a letter of another script.
"""
import argparse
import os
import unicodedata
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import END_OF_TURN, Segmenter, extract_answer, in_script, read_jsonl, target_script, write_jsonl  # noqa: E402

MAX_LEN = 32768  # Gemma-3-1B context length
EXTRA_OK = set("0123456789 .,;:!?'\"()-/|") | {"\u0964", "\u0965", "\u200c", "\u200d", "‘", "’", "“", "”"}


def allowed_ids(seg, script):
    """Token ids whose text uses only the target script (or digits/punctuation/space)."""
    ok = []
    for piece, i in seg.vocab.items():
        if piece.startswith("<") and piece.endswith(">"):
            continue  # special and byte tokens
        text = piece.replace("\u2581", " ")
        if text and all(in_script(c, script) or c in EXTRA_OK for c in text):
            ok.append(i)
    return sorted(ok) + [END_OF_TURN]


def forbidden_char(c, script):
    """A letter or mark that belongs neither to the target script nor to Latin."""
    if unicodedata.category(c)[0] not in "LM" or in_script(c, script):
        return False
    return not unicodedata.name(c, "").startswith("LATIN")


def allowed_ids_other_script(seg, script):
    ok = []
    for piece, i in seg.vocab.items():
        if piece.startswith("<") and piece.endswith(">"):
            if piece.startswith("<0x") or i == END_OF_TURN:
                ok.append(i)  # byte-fallback tokens and the stop token stay allowed
            continue
        if not any(forbidden_char(c, script) for c in piece.replace("\u2581", " ")):
            ok.append(i)
    return sorted(set(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer_json", required=True)
    ap.add_argument("--arm", choices=["N", "C"], default="N")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="")
    ap.add_argument("--limit", type=int, default=0, help="first N items per (lang, dir, level)")
    ap.add_argument("--constrain", choices=["none", "script", "other_script"], default="none")
    ap.add_argument("--dirs", default="", help="comma list, e.g. r2i (default: all)")
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs (less GPU memory)")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    seg = Segmenter(args.tokenizer_json, args.arm)
    rows = read_jsonl(args.data)
    if args.langs:
        keep = set(args.langs.split(","))
        rows = [r for r in rows if r["lang"] in keep]
    if args.dirs:
        keep_d = set(args.dirs.split(","))
        rows = [r for r in rows if r["dir"] in keep_d]
    if args.limit:
        seen, sel = {}, []
        for r in rows:
            k = (r["lang"], r["dir"], r["level"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= args.limit:
                sel.append(r)
        rows = sel

    allow_cache = {}
    prompts, params = [], []
    for r in rows:
        ids = seg.prompt_ids(r["lang"], r["dir"], r["src"])
        n_src = len(seg.payload_ids(r["src"]))
        # room for the reply: words are short; a sentence reply is at most ~3x its input in tokens.
        # (a few Dakshina test "sentences" are whole paragraphs, up to 11k characters, so no fixed cap)
        max_tokens = 64 if r["level"] == "word" else min(MAX_LEN - len(ids), 3 * n_src + 64)
        kw = dict(temperature=0.0, max_tokens=max_tokens, stop_token_ids=[END_OF_TURN, 1],
                  skip_special_tokens=True)
        if args.constrain != "none" and r["dir"] == "r2i":
            sc = target_script(r["lang"], r["dir"])
            if sc not in allow_cache:
                fn = allowed_ids if args.constrain == "script" else allowed_ids_other_script
                allow_cache[sc] = fn(seg, sc)
            kw["allowed_token_ids"] = allow_cache[sc]
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(SamplingParams(**kw))

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=args.gpu_util,
              seed=0, enable_prefix_caching=True, enforce_eager=args.eager)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    secs = time.time() - t0
    res = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        raw = seg.decode(list(c.token_ids))       # decode with our tokenizer (identical for N and C)
        res.append(dict(r, hyp_raw=raw, hyp=extract_answer(raw), n_out=len(c.token_ids),
                        finish=c.finish_reason))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_jsonl(args.out + ".tmp", res)
    os.replace(args.out + ".tmp", args.out)  # the file appears only when complete
    print(f"generated {len(res)} items in {secs:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
