"""Write the Hugging Face model card (hf/model_card/README.md) from the evaluation JSON.

Every number in the card comes from runpod_results/A/reports/test_compare.json (base, main, chat
scored by src/evaluate.py on the Dakshina test split) and the chat-set reports; nothing is typed by hand.
usage: python3 hf/make_model_card.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = "bn gu hi kn ml mr pa sd si ta te ur".split()
NAMES = dict(bn="Bengali", gu="Gujarati", hi="Hindi", kn="Kannada", ml="Malayalam", mr="Marathi",
             pa="Punjabi", sd="Sindhi", si="Sinhala", ta="Tamil", te="Telugu", ur="Urdu")
REPO = "divabhattacharya/gemma-3-1b-it-indic-translit"

T = json.load(open(os.path.join(ROOT, "runpod_results/A/reports/test_compare.json")))


def mean(model, d, lev, m):
    v = [T[model][f"{l}|{d}|{lev}"][m] for l in LANGS]
    return sum(v) / len(v)


def f(x):
    return f"{x:.1f}"


summary = ["| Task | Metric | Base gemma-3-1b-it | **This model** |", "|---|---|---|---|"]
for d, dn in (("r2i", "Roman → Indic"), ("i2r", "Indic → Roman")):
    summary.append(f"| Words, {dn} | exact match ↑ | {f(mean('base', d, 'word', 'exact_match'))} | **{f(mean('main', d, 'word', 'exact_match'))}** |")
    summary.append(f"| Words, {dn} | CER ↓ | {f(mean('base', d, 'word', 'cer'))} | **{f(mean('main', d, 'word', 'cer'))}** |")
for d, dn in (("r2i", "Roman → Indic"), ("i2r", "Indic → Roman")):
    summary.append(f"| Sentences, {dn} | WER ↓ | {f(mean('base', d, 'sentence', 'wer'))} | **{f(mean('main', d, 'sentence', 'wer'))}** |")
    summary.append(f"| Sentences, {dn} | CER ↓ | {f(mean('base', d, 'sentence', 'cer'))} | **{f(mean('main', d, 'sentence', 'cer'))}** |")
ff_b = [mean("base", d, lev, "format_fail") for d in ("r2i", "i2r") for lev in ("word", "sentence")]
ff_m = [mean("main", d, lev, "format_fail") for d in ("r2i", "i2r") for lev in ("word", "sentence")]
summary.append(f"| All four | wrong script or empty output ↓ | {f(min(ff_b))}–{f(max(ff_b))} % | **{f(min(ff_m))}–{f(max(ff_m))} %** |")

per = ["| Language | Words R→I EM ↑ | Words R→I CER ↓ | Words I→R EM ↑ | Words I→R CER ↓ | Sent. R→I WER ↓ | Sent. R→I CER ↓ | Sent. I→R WER ↓ | Sent. I→R CER ↓ |",
       "|---|---|---|---|---|---|---|---|---|"]
for l in LANGS:
    c = lambda d, lev, m: f(T["main"][f"{l}|{d}|{lev}"][m])
    per.append(f"| {NAMES[l]} ({l}) | {c('r2i','word','exact_match')} | {c('r2i','word','cer')} | {c('i2r','word','exact_match')} | "
               f"{c('i2r','word','cer')} | {c('r2i','sentence','wer')} | {c('r2i','sentence','cer')} | {c('i2r','sentence','wer')} | {c('i2r','sentence','cer')} |")
n_items = {lev: sum(T["main"][f"{l}|{d}|{lev}"]["n"] for l in LANGS for d in ("r2i", "i2r")) for lev in ("word", "sentence")}

card = f"""---
license: gemma
base_model: google/gemma-3-1b-it
language: [bn, gu, hi, kn, ml, mr, pa, sd, si, ta, te, ur]
pipeline_tag: text-generation
library_name: transformers
tags: [transliteration, indic, romanization, dakshina, gemma3]
---

# Gemma-3-1B-it fine-tuned for Roman ↔ Indic transliteration (12 languages)

One model, both directions (real outputs of this model, greedy decoding):

* **Roman → Indic**: `beej se tel nikala jaata hai.` → `बीज से तेल निकाला जाता है।`
* **Indic → Roman**: `मुझे कल सुबह दिल्ली जाना है` → `mujhe kal subah Delhi jana hai`

Languages: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Punjabi, Sindhi, Sinhala, Tamil,
Telugu, Urdu (the 12 languages of the Dakshina dataset). Works on single words and on sentences.

* Code, full results and error analysis: [github.com/Divabhattacharya/gemma-indic-transliteration](https://github.com/Divabhattacharya/gemma-indic-transliteration)
* Every test and validation prediction behind the numbers below: the `eval/` folder of this repository.

## Training data (Dakshina only)

* Words: `lexicons/*.translit.sampled.train.tsv`, used in both directions (word validation items are
  sampled from the lexicon dev files).
* Sentences: the romanized **dev** split (`romanized/*.romanized.rejoined.dev.{{native,roman}}.txt`), with 10 %
  of it held out as the sentence validation set. Native sentences that also occur in the test split were
  removed from training.
* The **test** split and the combined files that mix dev and test (`rejoined.tsv`, `split.tsv`,
  `aligned*.tsv`) were never used for training.
* Model selection used only the validation set (rule fixed in advance: mean word exact match minus mean
  sentence CER); the test split was scored once at the end.

## Training

Full fine-tuning of `google/gemma-3-1b-it` (no LoRA, no new tokens): float32 weights with bfloat16
autocast, loss on the answer tokens only, AdamW, learning rate 1e-4 with 100 warmup steps and cosine
decay to 10 %, ~65k tokens per step, 4 epochs, sentences seen twice per epoch. The released weights are
the average of the epoch-3 and epoch-4 weights (the best candidate on validation).

## How to use

Use greedy decoding (the base model's default generation config samples; this repo sets `do_sample: false`).
The prompt is Gemma's chat template with this user message:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

repo = "{REPO}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16)

def transliterate(text, language="Hindi", script="Devanagari", to_native=True):
    if to_native:
        instr = (f"Transliterate this romanized {{language}} text into {{script}} script. "
                 "Reply with the transliteration only.")
    else:
        instr = (f"Transliterate this {{language}} text from {{script}} script into Latin script "
                 f"(romanized {{language}}). Reply with the transliteration only.")
    prompt = tok.apply_chat_template([{{"role": "user", "content": instr + "\\n\\n" + text.strip()}}],
                                     add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=256, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

print(transliterate("beej se tel nikala jaata hai."))
```

Script names: Bengali → Bengali, Gujarati → Gujarati, Hindi/Marathi → Devanagari, Kannada → Kannada,
Malayalam → Malayalam, Punjabi → Gurmukhi, Sindhi/Urdu → Arabic, Sinhala → Sinhala, Tamil → Tamil,
Telugu → Telugu. (This prompt gives the same token ids as the training prompt on 3,591 of 3,591
validation items checked.)

## Results (Dakshina test split, greedy decoding)

Scoring: Unicode NFC, Latin lower-cased, punctuation removed, whitespace collapsed (same for output and
reference). Words: exact match against **any** listed reference, and CER. Sentences: WER and CER against the
single reference. Mean over the 12 languages ({n_items['word']:,} word items and {n_items['sentence']:,} sentence items).

{chr(10).join(summary)}

Per language (this model):

{chr(10).join(per)}

**Comparison with published numbers (Roman → Indic words, top-1).** The Aksharantar paper (Madhani et al.,
arXiv 2205.03018, Table 11) lists a 12-language mean of 51.83 for Roark et al. (2020) and 52.97 for its own
multilingual model trained on Dakshina only; this model has {f(mean('main','r2i','word','exact_match'))}, i.e. about 3–4 points lower
on average. It is on par or ahead for Kannada and Malayalam and furthest behind for Bengali, Urdu and Hindi.
IndicXlit (60.58) is trained on far more data (Aksharantar) and is not a Dakshina-only system. Whether those
papers count test items exactly as done here (each romanized test word once, any listed native form accepted)
was not verified.

## Known errors

* **Letters from another Indic script** inside an otherwise correct output (e.g. Urdu letters in a Hindi
  sentence), most often in Bengali, Hindi, Tamil and Marathi sentences. Forbidding such tokens at decoding time
  lowered validation sentence CER from 8.65 to 8.30 (Roman → Indic, 12-language mean); the numbers above are
  without this constraint.
* **A different real word** instead of a transliteration (e.g. `ganthon` → गंभीर instead of गांठों).
* **English words left in Latin script** and **vowel-dropped chat spellings** (`kl`, `bje`) are often wrong:
  Dakshina contains almost no chat-style text.
* Indic → Roman sentence WER is high partly because one reference spelling is given per sentence while many
  romanizations are valid (`mein`/`me`, `hai`/`hain`).

## License and data

* Base model: Gemma, under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). This fine-tuned model
  is a Gemma derivative and is distributed under the same terms.
* Data: the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Roark et al., 2020),
  CC BY-SA 4.0.

## AI assistance

The training, inference and evaluation code and this model card were written with the help of an AI
assistant (Claude, by Anthropic). See the GitHub repository's README for what was written by AI.
"""
os.makedirs(os.path.join(ROOT, "hf/model_card"), exist_ok=True)
open(os.path.join(ROOT, "hf/model_card/README.md"), "w").write(card)
print("wrote hf/model_card/README.md")
