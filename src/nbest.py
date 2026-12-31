"""Beam search n-best lists for word items (vLLM beam search, beam width 8).

Output rows = input rows + "cands": [[text, sum_logprob], ...] best first.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Segmenter, extract_answer, read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer_json", required=True)
    ap.add_argument("--arm", choices=["N", "C"], default="N")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import BeamSearchParams

    seg = Segmenter(args.tokenizer_json, args.arm)
    rows = [r for r in read_jsonl(args.data) if r["level"] == "word"]
    if args.limit:
        seen, sel = {}, []
        for r in rows:
            k = (r["lang"], r["dir"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= args.limit:
                sel.append(r)
        rows = sel
    prompts = [TokensPrompt(prompt_token_ids=seg.prompt_ids(r["lang"], r["dir"], r["src"])) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.85, seed=0,
              enable_prefix_caching=True)
    t0 = time.time()
    res = []
    B = 2000
    for k in range(0, len(prompts), B):  # chunks, so progress is visible
        outs = llm.beam_search(prompts[k:k + B], BeamSearchParams(beam_width=args.beam, max_tokens=48))
        for r, o, p in zip(rows[k:k + B], outs, prompts[k:k + B]):
            cands, seen = [], set()
            for s in o.sequences:
                gen = list(s.tokens[len(p["prompt_token_ids"]):])
                text = extract_answer(seg.decode(gen))
                if text and text not in seen:
                    seen.add(text)
                    cands.append([text, float(s.cum_logprob)])
            res.append(dict(r, cands=cands, hyp=cands[0][0] if cands else ""))
        print(f"{k + B}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(args.out, res)


if __name__ == "__main__":
    main()
