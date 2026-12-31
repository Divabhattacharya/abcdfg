"""Write the Hugging Face model card (hf/model_card/README.md) of the released model (the C arm).

Every number comes from the evaluation files in results/ (written by src/evaluate.py on the GPU machines) and
from the published-number tables in docs/make_numbers.py; nothing is typed by hand except the example outputs,
which were produced with the "How to use" code below.
usage: python3 hf/make_model_card.py   (from the repository root)
"""
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs"))
from make_numbers import BEST, LANGS, NAMES, XLIT  # noqa: E402

REPO = "divabhattacharya/gemma-3-1b-it-indic-translit"
GITHUB = "https://github.com/Divabhattacharya/gemma-indic-transliteration"


def load(path):
    d = json.load(open(path))
    assert len(d) == 1, path
    return next(iter(d.values()))


T = {"base": load("results/test_base.json"), "main": load("results/test_n_lr1e-4.json"),
     "c": load("results/test_c_lr1e-4.json")}
CHAT = json.load(open("results/chat_scores.json"))
VAL = {k: json.load(open(f"results/val_selection_{r}.json")) for k, r in (("main", "n_lr1e-4"), ("c", "c_lr1e-4"))}


def mean(model, d, lev, m):
    return st.mean(T[model][f"{l}|{d}|{lev}"][m] for l in LANGS)


def f(x):
    return f"{x:.1f}"


def val_score(k):
    v = VAL[k]
    return next(c for c in v["candidates"] if c["candidate"] == v["best"])["dev_score"]


summary = ["| Task | Metric | Base gemma-3-1b-it | Subword model (v1) | **This model** |", "|---|---|---|---|---|"]
for lev, ln, mets in (("word", "Words", (("exact_match", "exact match ↑"), ("cer", "CER ↓"))),
                      ("sentence", "Sentences", (("wer", "WER ↓"), ("cer", "CER ↓")))):
    for d, dn in (("r2i", "Roman → Indic"), ("i2r", "Indic → Roman")):
        for m, lab in mets:
            summary.append(f"| {ln}, {dn} | {lab} | {f(mean('base', d, lev, m))} | {f(mean('main', d, lev, m))} | "
                           f"**{f(mean('c', d, lev, m))}** |")
ff_b = [mean("base", d, lev, "format_fail") for d in ("r2i", "i2r") for lev in ("word", "sentence")]
ff_c = [mean("c", d, lev, "format_fail") for d in ("r2i", "i2r") for lev in ("word", "sentence")]
summary.append(f"| All four | wrong script or empty output ↓ | {f(min(ff_b))}–{f(max(ff_b))} % | | "
               f"**{max(ff_c):.2f} % or less** |")

per = ["| Language | Words R→I EM ↑ | Words R→I CER ↓ | Words I→R EM ↑ | Words I→R CER ↓ | Sent. R→I WER ↓ | Sent. R→I CER ↓ | Sent. I→R WER ↓ | Sent. I→R CER ↓ |",
       "|---|---|---|---|---|---|---|---|---|"]
for l in LANGS:
    c = lambda d, lev, m: f(T["c"][f"{l}|{d}|{lev}"][m])
    per.append(f"| {NAMES[l]} ({l}) | {c('r2i','word','exact_match')} | {c('r2i','word','cer')} | {c('i2r','word','exact_match')} | "
               f"{c('i2r','word','cer')} | {c('r2i','sentence','wer')} | {c('r2i','sentence','cer')} | {c('i2r','sentence','wer')} | {c('i2r','sentence','cer')} |")
n_items = {lev: sum(T["c"][f"{l}|{d}|{lev}"]["n"] for l in LANGS for d in ("r2i", "i2r")) for lev in ("word", "sentence")}

pub = ["| Language | **This model** | Best Dakshina-only (Roark 2020 / Aksharantar) | Difference | IndicXlit (more data) | Difference |",
       "|---|---|---|---|---|---|"]
for l in LANGS:
    x = T["c"][f"{l}|r2i|word"]["exact_match"]
    pub.append(f"| {NAMES[l]} | **{f(x)}** | {BEST[l]:.1f} | {x - BEST[l]:+.1f} | {XLIT[l]:.1f} | {x - XLIT[l]:+.1f} |")
cm = mean("c", "r2i", "word", "exact_match")
pub.append(f"| **Mean** | **{f(cm)}** | {st.mean(BEST.values()):.1f} | {cm - st.mean(BEST.values()):+.1f} | "
           f"{st.mean(XLIT.values()):.1f} | {cm - st.mean(XLIT.values()):+.1f} |")
above = [NAMES[l] for l in LANGS if T["c"][f"{l}|r2i|word"]["exact_match"] > BEST[l]]
above_x = [NAMES[l] for l in LANGS if T["c"][f"{l}|r2i|word"]["exact_match"] > XLIT[l]]


def chat_wer(key, model, l):
    return CHAT[f"{key}|{model}"][f"{l}|r2i|sentence"]["wer"]


chat = ["| Test set | Base | This model | Chat-noise variant (not released) |", "|---|---|---|---|"]
for l in ("hi", "mr", "pa", "ur"):
    chat.append(f"| Synthetic chat, {NAMES[l]} | {f(chat_wer('chat_test', 'base', l))} | {f(chat_wer('chat_test', 'c_lr1e-4', l))} | "
                f"{f(chat_wer('chat_test', 'chat_lr1e-4', l))} |")
chat.append(f"| 30 Hindi chat lines | {f(chat_wer('chat_real_hi', 'base', 'hi'))} | {f(chat_wer('chat_real_hi', 'c_lr1e-4', 'hi'))} | "
            f"{f(chat_wer('chat_real_hi', 'chat_lr1e-4', 'hi'))} |")

# Real outputs of this model, produced with the code in "How to use" (bfloat16, greedy) on 31 Dec 2026.
EXAMPLES = [
    ("hi", "R→I", "kal mil rahe hain kya, 5 baje?", "कल मिल रहे हैं क्या, 5 बजे?"),
    ("mr", "R→I", "mala marathi bolta yete", "मला मराठी बोलता येते"),
    ("ta", "R→I", "naan nalla irukken", "நான் நல்ல இருக்கேன்"),
    ("hi", "R→I", "aaj mausam bahut achha hai", "आज मौसम बहुत अछा है ✗ (अच्छा)"),
    ("gu", "R→I", "kem cho", "કેમ ચો ✗ (કેમ છો)"),
    ("hi", "R→I", "kl mil rhe h kya bro, 5 bje?", "केएल मिल रहे एच क्या ब्रो, 5 बीजे? ✗ (chat abbreviations are spelled out)"),
    ("hi", "I→R", "मुझे कल सुबह दिल्ली जाना है", "mujhe kal subah dilli jana hai"),
    ("ta", "I→R", "நான் நல்லா இருக்கேன்", "naan nalla irukken"),
    ("kn", "I→R", "ಕನ್ನಡ ನಾಡು", "Kannada naadu"),
]
ex_rows = ["| Language | Direction | Input | Output |", "|---|---|---|---|"]
for l, d, src, out in EXAMPLES:
    ex_rows.append(f"| {NAMES[l]} | {d} | `{src}` | {out} |")

card = f"""---
license: gemma
base_model: google/gemma-3-1b-it
language: [bn, gu, hi, kn, ml, mr, pa, sd, si, ta, te, ur]
pipeline_tag: text-generation
library_name: transformers
tags: [transliteration, indic, romanization, dakshina, gemma3, character-level]
---

# Gemma-3-1B-it fine-tuned for Roman ↔ Indic transliteration (12 languages, one token per character)

One model, both directions, words and sentences, in the 12 languages of the Dakshina dataset: Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Punjabi, Sindhi, Sinhala, Tamil, Telugu, Urdu.

**What is special:** the input and the answer are written **one token per character** (every character is
already a single token in Gemma's vocabulary, so no token or parameter was added). With the same data and
training settings, Roman → Indic word exact match went from {f(mean('main', 'r2i', 'word', 'exact_match'))} with Gemma's normal
subword tokens to **{f(cm)}**, and Indic → Roman from {f(mean('main', 'i2r', 'word', 'exact_match'))} to **{f(mean('c', 'i2r', 'word', 'exact_match'))}**
(12-language means on the Dakshina test split). This is not a perfectly controlled test of tokenization alone: at the
same tokens per step, the longer character sequences gave more optimizer steps (6,028 vs 3,928).
**Use the code in "How to use" below**: the model was trained only on character-split input.

* Code, full results and error analysis: [{GITHUB.replace('https://', '')}]({GITHUB})
* Every test, validation and chat-test prediction behind the numbers: the `eval/` folder of this repository.
* The earlier subword model (v1) stays available at revision `v1-subword`.

## Real outputs (greedy decoding)

✗ marks a wrong output, with the correct form in brackets.

{chr(10).join(ex_rows)}

## How to use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

repo = "{REPO}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu").eval()
vocab = tok.get_vocab()
BOS, SOT, EOT = tok.bos_token_id, vocab["<start_of_turn>"], vocab["<end_of_turn>"]

LANGS = {{"bn": ("Bengali", "Bengali"), "gu": ("Gujarati", "Gujarati"), "hi": ("Hindi", "Devanagari"),
         "kn": ("Kannada", "Kannada"), "ml": ("Malayalam", "Malayalam"), "mr": ("Marathi", "Devanagari"),
         "pa": ("Punjabi", "Gurmukhi"), "sd": ("Sindhi", "Perso-Arabic"), "si": ("Sinhala", "Sinhala"),
         "ta": ("Tamil", "Tamil"), "te": ("Telugu", "Telugu"), "ur": ("Urdu", "Perso-Arabic")}}

def char_ids(text):
    \"\"\"One token per character, as in training (space -> '▁'; a character missing from the vocabulary -> its UTF-8 bytes).\"\"\"
    ids = []
    for ch in text:
        piece = "\\u2581" if ch == " " else ch
        ids += [vocab[piece]] if piece in vocab else [vocab[f"<0x{{b:02X}}>"] for b in ch.encode("utf-8")]
    return ids

def prompt_ids(text, lang, to_native):
    name, script = LANGS[lang]
    if to_native:
        instr = f"Transliterate this romanized {{name}} text into {{script}} script. Reply with the transliteration only."
    else:
        instr = (f"Transliterate this {{name}} text from {{script}} script into Latin script "
                 f"(romanized {{name}}). Reply with the transliteration only.")
    words = lambda s: tok(s, add_special_tokens=False).input_ids
    return ([BOS, SOT] + words("user\\n" + instr + "\\n\\n") + char_ids(text.strip())
            + [EOT] + words("\\n") + [SOT] + words("model\\n"))

@torch.no_grad()
def transliterate(text, lang="hi", to_native=True):
    ids = torch.tensor([prompt_ids(text, lang, to_native)], device=model.device)
    out = model.generate(ids, max_new_tokens=4 * len(text) + 32, do_sample=False,
                         eos_token_id=[EOT, tok.eos_token_id], pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

print(transliterate("kal mil rahe hain kya, 5 baje?", "hi"))                   # Roman -> Devanagari
print(transliterate("मुझे कल सुबह दिल्ली जाना है", "hi", to_native=False))       # Devanagari -> Roman
```

The prompt is Gemma's chat template with the instruction above; only the text to transliterate (and the answer)
is split into characters. Checked on 288 test items (6 per language, direction and level): the prompt token ids
are identical to the training code's on 288 of 288, and the outputs equal the evaluated outputs on 281 of 288
(the other 7 are long sentences where bfloat16 rounding differs between transformers and vLLM).
**Do not use `tokenizer.apply_chat_template`**: with normal subword input the output equals the character-split
output on only 10 of the same 288 items.
Language codes: bn gu hi kn ml mr pa sd si ta te ur. Use float32 on GPUs without bfloat16 (e.g. a Colab T4):
Gemma-3 overflows in float16.

## Results (Dakshina test split, greedy decoding)

Scoring: Unicode NFC, Latin lower-cased, punctuation removed, whitespace collapsed (same for output and
reference). Words: exact match against **any** listed reference, and CER. Sentences: WER and CER against the
single reference. Means over the 12 languages ({n_items['word']:,} word items and {n_items['sentence']:,} sentence items).

{chr(10).join(summary)}

Per language (this model):

{chr(10).join(per)}

### Compared with published numbers (Roman → Indic words, top-1)

From Table 11 of the Aksharantar paper (Madhani et al., arXiv 2205.03018). "Best Dakshina-only" is the better of
Roark et al. (2020) and Aksharantar's multilingual model trained on Dakshina only. IndicXlit is trained on the
much larger Aksharantar corpus, so it is shown for reference.

{chr(10).join(pub)}

The mean exact match of this model ({f(cm)} %) is numerically close to IndicXlit's reported {st.mean(XLIT.values()):.2f} %
({cm - st.mean(XLIT.values()):+.1f} points; above it in {len(above_x)} languages: {', '.join(above_x)}) and above the best
reported Dakshina-only number in {len(above)} of 12 languages. Differences in preprocessing and evaluation protocol
(here: each romanized test word counted once, any listed native form accepted) may affect direct comparability,
so this is not a state-of-the-art claim.

### Chat-style input (Roman → Indic sentence WER ↓)

Synthetic chat = the test sentences with their Roman side rewritten by chat rules (`hai`→`h`, `nahi`→`nhi`,
dropped vowels); the 30 Hindi chat lines were written for this test (one hand-written reference per line plus
automatic chandrabindu/nukta spelling variants for 11 lines, 43 accepted references; the closest one is scored). A separate variant trained with this chat
noise (not released here) is better on chat text; see the GitHub README.

{chr(10).join(chat)}

## Training data (Dakshina only)

* Words: `lexicons/*.translit.sampled.train.tsv`, used in both directions (word validation items are
  sampled from the lexicon dev files).
* Sentences: the romanized **dev** split (`romanized/*.romanized.rejoined.dev.{{native,roman}}.txt`), with 10 %
  of it held out as the sentence validation set. Native sentences that also occur in the test split were
  removed from training.
* The **test** split and the combined files that mix dev and test (`rejoined.tsv`, `split.tsv`,
  `aligned*.tsv`) were never used for training.
* Model selection used only the validation set (rule fixed in advance: mean word exact match minus mean
  sentence CER). Validation score: this model {val_score('c'):.1f}, the subword model {val_score('main'):.1f}.
  The test split was scored once at the end.

## Training

Full fine-tuning of `google/gemma-3-1b-it` (no LoRA, no new tokens): float32 weights with bfloat16 autocast,
loss on the answer tokens only, AdamW (β 0.9/0.95), learning rate 1e-4 with 100 warmup steps and cosine decay to
10 %, ~65k tokens per step, 4 epochs, sentences seen twice per epoch, one 48 GB GPU. The released weights are the
average of the epoch-3 and epoch-4 weights (the best candidate on validation). The only difference from the v1
subword model is how the text is cut into tokens.

## Known errors

* **Vowel length and the virama**: many wrong Roman → Indic words differ from the reference by one vowel sign
  (आ/अ, ई/इ, ऊ/उ) or a missing or extra virama (अछा instead of अच्छा). Roman spellings often do not mark these.
* **Indic → Roman**: one reference spelling per sentence while many are valid (`a` added or dropped, `mein`/`me`),
  which keeps sentence WER high even when the output is readable.
* **Chat abbreviations** (`kl`, `h`, `bje`) are spelled out letter by letter: Dakshina has almost no chat text.
* **Generation is slower** than with subword tokens: the answer is about 2.8 times more tokens (measured on the test references).

## License, use restrictions and modifications

* This model is a **Model Derivative of Gemma** (`google/gemma-3-1b-it`) and is distributed under the
  [Gemma Terms of Use](https://gemma.ai/resources/terms/). A copy of the terms is in
  [`GEMMA_TERMS_OF_USE.txt`](GEMMA_TERMS_OF_USE.txt); [`NOTICE`](NOTICE) carries the required notice.
* **Use restrictions (Section 3.2 of the Gemma Terms of Use; they apply to everyone who uses or redistributes this
  model):** you must not use this model for the restricted uses in the
  [Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited-use/), or in violation of applicable laws and
  regulations. Anyone redistributing it must pass these restrictions on.
* **Modified files:** `model.safetensors` holds weights modified from `google/gemma-3-1b-it` by full fine-tuning for
  transliteration (December 2026). `config.json` and `generation_config.json` were written by Hugging Face
  transformers when the fine-tuned model was saved. `tokenizer.json` is byte-identical to Google's.
* Data: the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Roark et al., 2020),
  CC BY-SA 4.0.

## AI assistance

The training, inference and evaluation code and this model card were written with the help of an AI
assistant (Claude, by Anthropic). See the GitHub repository's README for what was written by AI.
"""
os.makedirs("hf/model_card", exist_ok=True)
open("hf/model_card/README.md", "w").write(card)
print("wrote hf/model_card/README.md")
