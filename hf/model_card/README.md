---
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
training settings, Roman → Indic word exact match went from 48.7 with Gemma's normal
subword tokens to **59.9**, and Indic → Roman from 76.7 to **86.3**
(12-language means on the Dakshina test split). This is not a perfectly controlled test of tokenization alone: at the
same tokens per step, the longer character sequences gave more optimizer steps (6,028 vs 3,928).
**Use the code in "How to use" below**: the model was trained only on character-split input.

* Code, full results and error analysis: [github.com/Divabhattacharya/gemma-indic-transliteration](https://github.com/Divabhattacharya/gemma-indic-transliteration)
* Every test, validation and chat-test prediction behind the numbers: the `eval/` folder of this repository.
* The earlier subword model (v1) stays available at revision `v1-subword`.

## Real outputs (greedy decoding)

✗ marks a wrong output, with the correct form in brackets.

| Language | Direction | Input | Output |
|---|---|---|---|
| Hindi | R→I | `kal mil rahe hain kya, 5 baje?` | कल मिल रहे हैं क्या, 5 बजे? |
| Marathi | R→I | `mala marathi bolta yete` | मला मराठी बोलता येते |
| Tamil | R→I | `naan nalla irukken` | நான் நல்ல இருக்கேன் |
| Hindi | R→I | `aaj mausam bahut achha hai` | आज मौसम बहुत अछा है ✗ (अच्छा) |
| Gujarati | R→I | `kem cho` | કેમ ચો ✗ (કેમ છો) |
| Hindi | R→I | `kl mil rhe h kya bro, 5 bje?` | केएल मिल रहे एच क्या ब्रो, 5 बीजे? ✗ (chat abbreviations are spelled out) |
| Hindi | I→R | `मुझे कल सुबह दिल्ली जाना है` | mujhe kal subah dilli jana hai |
| Tamil | I→R | `நான் நல்லா இருக்கேன்` | naan nalla irukken |
| Kannada | I→R | `ಕನ್ನಡ ನಾಡು` | Kannada naadu |

## How to use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

repo = "divabhattacharya/gemma-3-1b-it-indic-translit"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu").eval()
vocab = tok.get_vocab()
BOS, SOT, EOT = tok.bos_token_id, vocab["<start_of_turn>"], vocab["<end_of_turn>"]

LANGS = {"bn": ("Bengali", "Bengali"), "gu": ("Gujarati", "Gujarati"), "hi": ("Hindi", "Devanagari"),
         "kn": ("Kannada", "Kannada"), "ml": ("Malayalam", "Malayalam"), "mr": ("Marathi", "Devanagari"),
         "pa": ("Punjabi", "Gurmukhi"), "sd": ("Sindhi", "Perso-Arabic"), "si": ("Sinhala", "Sinhala"),
         "ta": ("Tamil", "Tamil"), "te": ("Telugu", "Telugu"), "ur": ("Urdu", "Perso-Arabic")}

def char_ids(text):
    """One token per character, as in training (space -> '▁'; a character missing from the vocabulary -> its UTF-8 bytes)."""
    ids = []
    for ch in text:
        piece = "\u2581" if ch == " " else ch
        ids += [vocab[piece]] if piece in vocab else [vocab[f"<0x{b:02X}>"] for b in ch.encode("utf-8")]
    return ids

def prompt_ids(text, lang, to_native):
    name, script = LANGS[lang]
    if to_native:
        instr = f"Transliterate this romanized {name} text into {script} script. Reply with the transliteration only."
    else:
        instr = (f"Transliterate this {name} text from {script} script into Latin script "
                 f"(romanized {name}). Reply with the transliteration only.")
    words = lambda s: tok(s, add_special_tokens=False).input_ids
    return ([BOS, SOT] + words("user\n" + instr + "\n\n") + char_ids(text.strip())
            + [EOT] + words("\n") + [SOT] + words("model\n"))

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
single reference. Means over the 12 languages (110,231 word items and 119,760 sentence items).

| Task | Metric | Base gemma-3-1b-it | Subword model (v1) | **This model** |
|---|---|---|---|---|
| Words, Roman → Indic | exact match ↑ | 2.4 | 48.7 | **59.9** |
| Words, Roman → Indic | CER ↓ | 100.9 | 15.1 | **10.3** |
| Words, Indic → Roman | exact match ↑ | 5.7 | 76.7 | **86.3** |
| Words, Indic → Roman | CER ↓ | 63.5 | 5.0 | **2.6** |
| Sentences, Roman → Indic | WER ↓ | 111.6 | 22.4 | **16.9** |
| Sentences, Roman → Indic | CER ↓ | 100.4 | 8.5 | **5.6** |
| Sentences, Indic → Roman | WER ↓ | 117.3 | 39.8 | **35.6** |
| Sentences, Indic → Roman | CER ↓ | 74.9 | 10.7 | **9.5** |
| All four | wrong script or empty output ↓ | 28.2–51.5 % | | **0.02 % or less** |

Per language (this model):

| Language | Words R→I EM ↑ | Words R→I CER ↓ | Words I→R EM ↑ | Words I→R CER ↓ | Sent. R→I WER ↓ | Sent. R→I CER ↓ | Sent. I→R WER ↓ | Sent. I→R CER ↓ |
|---|---|---|---|---|---|---|---|---|
| Bengali (bn) | 55.2 | 11.7 | 86.2 | 2.5 | 15.9 | 4.6 | 32.3 | 7.0 |
| Gujarati (gu) | 55.9 | 9.9 | 89.7 | 1.7 | 9.9 | 3.4 | 44.8 | 12.6 |
| Hindi (hi) | 60.5 | 10.5 | 87.6 | 2.8 | 13.0 | 5.1 | 26.3 | 7.0 |
| Kannada (kn) | 76.6 | 4.2 | 95.3 | 0.6 | 15.4 | 4.0 | 23.1 | 4.8 |
| Malayalam (ml) | 67.7 | 6.7 | 93.1 | 0.7 | 23.1 | 4.7 | 45.1 | 7.7 |
| Marathi (mr) | 65.0 | 8.0 | 91.4 | 1.3 | 14.8 | 3.8 | 25.9 | 4.9 |
| Punjabi (pa) | 43.8 | 16.4 | 83.0 | 3.5 | 16.8 | 6.9 | 38.6 | 13.1 |
| Sindhi (sd) | 46.2 | 17.1 | 69.5 | 6.4 | 14.5 | 6.7 | 42.9 | 16.2 |
| Sinhala (si) | 66.1 | 6.5 | 97.2 | 0.5 | 21.1 | 5.3 | 30.6 | 7.0 |
| Tamil (ta) | 69.1 | 8.4 | 86.0 | 2.9 | 19.8 | 4.8 | 44.3 | 8.5 |
| Telugu (te) | 74.2 | 5.1 | 85.0 | 2.1 | 18.9 | 5.2 | 34.9 | 8.3 |
| Urdu (ur) | 38.3 | 19.2 | 71.5 | 6.3 | 19.9 | 12.8 | 38.8 | 16.4 |

### Compared with published numbers (Roman → Indic words, top-1)

From Table 11 of the Aksharantar paper (Madhani et al., arXiv 2205.03018). "Best Dakshina-only" is the better of
Roark et al. (2020) and Aksharantar's multilingual model trained on Dakshina only. IndicXlit is trained on the
much larger Aksharantar corpus, so it is shown for reference.

| Language | **This model** | Best Dakshina-only (Roark 2020 / Aksharantar) | Difference | IndicXlit (more data) | Difference |
|---|---|---|---|---|---|
| Bengali | **55.2** | 49.4 | +5.8 | 55.5 | -0.2 |
| Gujarati | **55.9** | 51.0 | +4.8 | 62.0 | -6.2 |
| Hindi | **60.5** | 51.8 | +8.7 | 60.6 | -0.1 |
| Kannada | **76.6** | 66.5 | +10.1 | 77.2 | -0.6 |
| Malayalam | **67.7** | 58.3 | +9.4 | 63.6 | +4.2 |
| Marathi | **65.0** | 51.0 | +13.9 | 64.8 | +0.1 |
| Punjabi | **43.8** | 42.3 | +1.5 | 47.2 | -3.5 |
| Sindhi | **46.2** | 41.4 | +4.8 | 48.6 | -2.4 |
| Sinhala | **66.1** | 58.8 | +7.4 | 63.9 | +2.2 |
| Tamil | **69.1** | 65.7 | +3.4 | 68.1 | +1.0 |
| Telugu | **74.2** | 67.6 | +6.6 | 73.4 | +0.8 |
| Urdu | **38.3** | 38.4 | -0.1 | 42.1 | -3.8 |
| **Mean** | **59.9** | 53.5 | +6.4 | 60.6 | -0.7 |

The mean exact match of this model (59.9 %) is numerically close to IndicXlit's reported 60.58 %
(-0.7 points; above it in 5 languages: Malayalam, Marathi, Sinhala, Tamil, Telugu) and above the best
reported Dakshina-only number in 11 of 12 languages. Differences in preprocessing and evaluation protocol
(here: each romanized test word counted once, any listed native form accepted) may affect direct comparability,
so this is not a state-of-the-art claim.

### Chat-style input (Roman → Indic sentence WER ↓)

Synthetic chat = the test sentences with their Roman side rewritten by chat rules (`hai`→`h`, `nahi`→`nhi`,
dropped vowels); the 30 Hindi chat lines were written for this test (one hand-written reference per line plus
automatic chandrabindu/nukta spelling variants for 11 lines, 43 accepted references; the closest one is scored). A separate variant trained with this chat
noise (not released here) is better on chat text; see the GitHub README.

| Test set | Base | This model | Chat-noise variant (not released) |
|---|---|---|---|
| Synthetic chat, Hindi | 96.8 | 27.5 | 21.9 |
| Synthetic chat, Marathi | 100.5 | 31.5 | 27.9 |
| Synthetic chat, Punjabi | 102.0 | 26.6 | 18.5 |
| Synthetic chat, Urdu | 118.0 | 29.6 | 25.8 |
| 30 Hindi chat lines | 65.8 | 30.4 | 27.2 |

## Training data (Dakshina only)

* Words: `lexicons/*.translit.sampled.train.tsv`, used in both directions (word validation items are
  sampled from the lexicon dev files).
* Sentences: the romanized **dev** split (`romanized/*.romanized.rejoined.dev.{native,roman}.txt`), with 10 %
  of it held out as the sentence validation set. Native sentences that also occur in the test split were
  removed from training.
* The **test** split and the combined files that mix dev and test (`rejoined.tsv`, `split.tsv`,
  `aligned*.tsv`) were never used for training.
* Model selection used only the validation set (rule fixed in advance: mean word exact match minus mean
  sentence CER). Validation score: this model 65.4, the subword model 52.8.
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
