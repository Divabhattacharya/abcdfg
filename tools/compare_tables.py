"""Join the stored per-model scores into comparison tables of all five models (no re-scoring).

usage: python tools/compare_tables.py          (run from the repository root)

Every number comes from files that src/evaluate.py already wrote:
  test split: results/test_base.json, test_n_lr1e-4.json, test_chat_lr1e-4.json, test_r2_lr1e-4.json,
              test_c_lr1e-4.json
  chat sets:  results/chat_scores.json (base, chat model, round 2, C arm) and the main model's entry that is
              already in results/chat_test_compare.json / chat_real_compare.json
Writes results/{test,chat_test,chat_real}_compare.{json,md} with the models in this order:
  base    google/gemma-3-1b-it, no fine-tuning
  main    subword model (Gemma's own tokens)
  chat    subword model trained with chat-style noise on the Roman inputs
  round2  subword model trained on Dakshina + back-transliterated Wikipedia sentences
  c_arm   one token per character: the released model
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evaluate import table  # noqa: E402

R = "results"
ORDER = ["base", "main", "chat", "round2", "c_arm"]
HEADER = ("Models: base = google/gemma-3-1b-it without fine-tuning; main = subword model; chat = subword model "
          "trained with chat-style noise; round2 = subword model with back-transliterated Wikipedia data; "
          "**c_arm = one token per character, the released model**. Scores joined from the per-model files by "
          "`tools/compare_tables.py`.")


def load(name, key):
    return json.load(open(os.path.join(R, name)))[key]


def write(out, results):
    results = {k: results[k] for k in ORDER}
    with open(os.path.join(R, out + ".json"), "w") as f:
        json.dump(results, f, indent=1)
    md = [HEADER, "",
          "Metrics after normalisation (NFC, Latin lowercased, punctuation removed). "
          "EM = exact match %, CER/WER in %. Raw (unnormalised) numbers are in the JSON."]
    md.append(table(results, "word", ["exact_match", "cer"]))
    md.append(table(results, "sentence", ["wer", "cer"]))
    md.append(table(results, "word", ["format_fail"]))
    md.append(table(results, "sentence", ["format_fail"]))
    with open(os.path.join(R, out + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")


def main():
    write("test_compare", {
        "base": load("test_base.json", "base"),
        "main": load("test_n_lr1e-4.json", "n_lr1e-4"),
        "chat": load("test_chat_lr1e-4.json", "chat_lr1e-4"),
        "round2": load("test_r2_lr1e-4.json", "r2_lr1e-4"),
        "c_arm": load("test_c_lr1e-4.json", "c_lr1e-4"),
    })
    for split, out in [("chat_test", "chat_test_compare"), ("chat_real_hi", "chat_real_compare")]:
        write(out, {
            "base": load("chat_scores.json", f"{split}|base"),
            "main": load(out + ".json", "main"),
            "chat": load("chat_scores.json", f"{split}|chat_lr1e-4"),
            "round2": load("chat_scores.json", f"{split}|r2_lr1e-4"),
            "c_arm": load("chat_scores.json", f"{split}|c_lr1e-4"),
        })


if __name__ == "__main__":
    main()
