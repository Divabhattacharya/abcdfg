# Roman ↔ Indic transliteration with Gemma-3-1B (Dakshina, 12 languages)

One fine-tuned `google/gemma-3-1b-it` that transliterates **both directions** (Roman → native script and
native script → Roman), for **words and sentences**, in all **12 Dakshina languages**
(bn, gu, hi, kn, ml, mr, pa, sd, si, ta, te, ur).

- Model: [divabhattacharya/gemma-3-1b-it-indic-translit](https://huggingface.co/divabhattacharya/gemma-3-1b-it-indic-translit)
  (the released C arm; the earlier subword model stays at revision `v1-subword`)
- Demo: [Colab notebook](https://colab.research.google.com/github/Divabhattacharya/gemma-indic-transliteration/blob/main/demo.ipynb)
  (`demo.ipynb`; a Gradio app for a Hugging Face Space is in `space/`, see section 7)
- Code: this repository
- Diagrams of the pipeline, the model and the results: [`docs/overview.pdf`](docs/overview.pdf) (4 pages)

**Headline (Dakshina test split, greedy decoding, 12-language mean), base → released model (C arm):** word exact
match **2.4 → 59.9 %** (Roman → Indic) and **5.7 → 86.3 %** (Indic → Roman); sentence CER **100.4 → 5.6**
(Roman → Indic) and **74.9 → 9.5** (Indic → Roman); outputs in the wrong script drop from 28–51 % to 0.02 % or less.

**The one change that mattered: one token per character.** The C arm uses the same data, model and training settings
as the main model (same epochs, learning rate and tokens per step); only the text is cut into single characters
instead of Gemma's subword tokens. Under this recipe, Roman → Indic word exact match went from 48.7 to 59.9 and Indic →
Roman from 76.7 to 86.3, in every language. It is not a perfectly controlled test of tokenization alone: with the same
tokens per step, the longer character sequences give more optimizer steps (6,028 vs 3,928) and about 8.4 vs 4.8 hours
of training, and 1,265 vs 50 long examples are skipped (section 2). One visible reason:
letters from a *different* Indic script inside an output (e.g. Hindi with an Urdu word) fell from 40.2 % of Bengali
and 28.3 % of Hindi test sentences to 0.1 % and 0.0 % (section 6).

On Roman → Indic words (the only direction with published Dakshina numbers) the C arm's 59.88 % mean exact match is
**numerically close to IndicXlit's reported 60.58 %** (IndicXlit is trained on far more data than Dakshina) and
**above the best reported Dakshina-only number in 11 of 12 languages** (Urdu is 0.1 below; mean +6.4). Differences in
preprocessing and evaluation protocol between those papers and this repository may affect direct comparability, so
this is not a state-of-the-art claim. Details and caveats: section 4.

![Pipeline: data, training, selection, evaluation](docs/figures/pipeline.png)

---

## 1. Data: what is trained on, what is held out

| Use | Words | Sentences |
|---|---|---|
| train | `lexicons/*.train.tsv` (all pairs) | `romanized/*.rejoined.dev.{native,roman}.txt`, 90 % |
| validation (all choices) | `lexicons/*.dev.tsv` (1,000 items per language and direction) | the other 10 % of romanized dev |
| test (reported only) | `lexicons/*.test.tsv` (all) | `romanized/*.rejoined.test.{native,roman}.txt` (all) |

Things in the files that would silently leak test data, and what `src/data.py` does about them:

- `rejoined.tsv`, `split.tsv`, `aligned*.tsv` **mix dev and test** sentences. They are never read.
- 11–65 native sentences per language appear in **both** romanized dev and test (383 in total, 53 for Hindi).
  They are removed from training; within-dev duplicates are kept once.
- Word level: train and test lexicons share no native word. 11,140 training inputs are Roman strings that also
  occur in the test lexicon, always with a *different* native word (e.g. `adi` → अड़ी in train, आदि in test).
  That is genuine ambiguity, not leakage; the script checks that no (input, answer) pair of test is in train (0 found).
- Long sentences: 50 training examples longer than 640 tokens are skipped in training.
  Nothing is skipped at test time (one Urdu test "sentence" is an 11,000-character paragraph).

Training set (1,190,469 examples): 793,615 Roman → native word pairs, 290,000 native → Roman words
(target = most attested romanization; Sindhi has 15k lexicon words, the others 25k), and 53,427 sentence pairs
used in both directions. Test set: 80,231 + 30,000 word items and 59,880 sentence pairs (both directions).
`results/data_stats.json` has the per-language counts.

## 2. Model and training

- **Full fine-tuning** of all 1.0B parameters (no LoRA). Weights in float32, compute in bfloat16 autocast.
  (Gemma-3 activations overflow float16, so float16 is never used.)
- **Prompt** = Gemma's own chat template, the same for the base and the fine-tuned model:
  `<start_of_turn>user\nTransliterate this romanized Hindi text into Devanagari script. Reply with the transliteration only.\n\n{input}<end_of_turn>\n<start_of_turn>model\n`
  One model handles every direction and language because the instruction names them.
- **Loss** on the answer tokens only (prompt tokens are context). Checked against the Hugging Face loss on the
  training machine: they agree within 1e-6.
- The 262k-word output layer is applied only at answer positions and in chunks, so the full logits tensor is never built.
- Sentences are seen twice per epoch (they are 9 % of the examples but half of the evaluation).
- AdamW (β = 0.9, 0.95), learning rate 1e-4, warm-up 100 steps, cosine decay to 10 %, ~65k tokens per step,
  gradient clip 1.0, 4 epochs (3,928 steps, about 4.8 hours on one 48 GB L40S GPU for the main model).
- **Model selection on the validation set only**, by a rule fixed before training: mean word exact match minus
  mean sentence CER. Candidates: the weights after epochs 1, 2, 3, 4 and the average of epochs 3 and 4.
  The test split was scored once per model, with the chosen weights.
- Four models, each trained from the base model with this recipe and chosen on validation
  (`results/val_selection_*.json`):

| Model | What is different | Validation score (chosen: average of epochs 3 and 4) |
|---|---|---|
| main | Gemma's normal subword tokens | 52.81 |
| chat model | + 89,745 chat-style noisy copies of the Roman → Indic training inputs of hi, ur, mr, pa (section 5) | 52.70 |
| round 2 | + 119,941 back-transliterated Wikipedia sentences (below) | 55.43 |
| **C arm (released)** | **one token per character**, same data as main | **65.44** |

  - **C arm**: one token per character, using the single-character tokens that already exist in Gemma's vocabulary
    (`namaste` → `n a m a s t e`; a space is Gemma's `▁` token; a character that is not in the vocabulary would be
    written as its UTF-8 byte tokens). No token or parameter is added. Answers become about 2.8 times longer in
    tokens (measured on the test references), so training (about 8.4 hours on one RTX 6000 Ada) and generation are slower, and 1,265 training examples
    are longer than the 640-token limit and skipped (main model: 50). With the same ~65k tokens per step this also means
    more optimizer steps: 6,028 for the C arm against 3,928 for the main model (`results/train_logs/`). Only the
    *input and training answers* are split into characters: decoding is not restricted, so the model may still emit a
    multi-character token (nothing forbids it). Code: `Segmenter` in
    `src/common.py`, `--arm C`. Validation scores of its candidates: 63.06, 64.73, 64.43, 64.48 and **65.44**
    (average of epochs 3 and 4, chosen).
  - **round 2 (back-transliteration)**: the epoch-2 main model romanizes 10,000 native sentences per language
    taken from Dakshina's own Wikipedia *train* text (`native_script_wikipedia/*.wiki-filt.train.text.shuf.txt.gz`:
    unlabelled native-script text that ships with Dakshina). Each pair (model romanization → real native sentence)
    becomes an extra Roman → Indic example: the answer side is human text, only the input is synthetic. 119,941
    pairs are added (4–40 words, no Latin letters), and a new model is trained from the base model. No test leak:
    Dakshina's own README says the romanized (dev/test) sentences were selected from the Wikipedia *validation*
    split, and that train and validation strings come from different Wikipedia pages; on top of that, any sentence
    equal to a Dakshina dev or test sentence is dropped (`runpod/round2.sh`, `src/backtranslit.py`).
- **Compute.** All runs used rented single 48 GB GPUs (Runpod: L40S and RTX 6000 Ada), about 35 GPU-hours in total
  including data preparation and evaluation, plus under one hour on a 16 GB GPU to test the release code. The
  assignment suggests a free GPU: the demo notebook needs no GPU (see the check in section 4); training on a free T4 would need
  LoRA and fewer epochs (Gemma-3 overflows float16, so a T4 has to run float32), with the same method.

Gemma-3-1B is a **decoder-only** transformer (there is no encoder): the input sits inside the prompt and the model writes
the answer token by token. One block of the 26, and the whole stack:

![Gemma-3-1B decoder-only architecture](docs/figures/model.png)

One training example as the model sees it, with Gemma's normal subword tokens (N, the main model) and one token per
character (C, the released model). The loss is computed on the orange answer tokens only:

![One training example, two segmentations](docs/figures/tokens.png)

## 3. Evaluation

- Greedy decoding (temperature 0) for every model, with vLLM. Gemma's default `generation_config` samples
  (top-k 64, top-p 0.95); that is not used.
- **Normalisation before scoring** (both hypothesis and reference): Unicode NFC; Latin text lower-cased;
  every punctuation character (Unicode category P: `, . ? ! " '`, the danda `।`, the Arabic comma `،`) replaced by
  a space; spaces collapsed. Reason: Dakshina romanizations are human-typed, inconsistent in case and
  punctuation (2,578 of 5,000 Hindi dev lines have capitals, 4,364 have punctuation), and this task is about
  letters. Unnormalised numbers are in `results/*.json` too (e.g. main model Roman → Indic sentence WER 22.4
  normalised, 23.2 raw).
- **Words**: exact match is correct if the output equals **any** accepted reference (Dakshina lists several
  romanizations per word, and a Roman word can map to several native words); CER is against the closest reference.
  Each test input is counted once.
- **Sentences**: corpus-level WER (word edits / reference words) and CER (character edits / reference characters).
- Characters are Unicode code points after NFC (so क्ष counts as 3).
- **Base model**: same prompt, greedy, first non-empty line of the reply. Replies in the wrong script or empty
  are counted as **format failures** (reported separately), and they still count as errors in EM/CER/WER.
- **Generation budget** (same for every model): 64 tokens for a word, 3 × input tokens + 64 for a sentence.
  WER and CER can exceed 100 % because inserted words or characters count as errors too.
- **Why the base numbers are so low.** With this zero-shot prompt the base model often does not transliterate:
  7,927 of its 119,760 sentence replies (6.6 %) run into the generation budget (C arm: 42), and in Roman → Indic it
  fails the format on 100 % of Punjabi and Sinhala items, words and sentences: for Punjabi sentences 95 % of the
  replies are mostly Latin letters (it repeats the romanized input), for Sinhala 81 % are written in *Gujarati* script.
  So the base row measures zero-shot instruction following with this prompt, not the best possible prompted
  baseline; few-shot prompting or a different instruction was not tried and could give a stronger baseline.

## 4. Results

12-language means on the Dakshina **test** split (`results/summary.md`; per-language tables of all five models in
[`results/test_compare.md`](results/test_compare.md); `results/test_*.json` have every language × direction × level):

| Level, direction | Metric | Base | Main | Chat | Round 2 | **C arm** |
|---|---|---|---|---|---|---|
| words, Roman → Indic | exact match ↑ | 2.4 | 48.7 | 48.0 | 52.7 | **59.9** |
| words, Roman → Indic | CER ↓ | 100.9 | 15.1 | 15.4 | 14.0 | **10.3** |
| sentences, Roman → Indic | WER ↓ | 111.6 | 22.4 | 23.0 | 19.2 | **16.9** |
| sentences, Roman → Indic | CER ↓ | 100.4 | 8.5 | 9.0 | 7.1 | **5.6** |
| words, Indic → Roman | exact match ↑ | 5.7 | 76.7 | 76.4 | 76.2 | **86.3** |
| words, Indic → Roman | CER ↓ | 63.5 | 5.0 | 5.1 | 5.1 | **2.6** |
| sentences, Indic → Roman | WER ↓ | 117.3 | 39.8 | 39.9 | 39.8 | **35.6** |
| sentences, Indic → Roman | CER ↓ | 74.9 | 10.7 | 10.8 | 10.7 | **9.5** |
| words, Roman → Indic | wrong script / empty ↓ | 45.7 % | 0.4 % | 0.5 % | 0.4 % | **0.0 %** |
| sentences, Roman → Indic | wrong script / empty ↓ | 51.5 % | 0.1 % | 0.1 % | 0.1 % | **0.02 %** |
| words, Indic → Roman | wrong script / empty ↓ | 29.5 % | 0.2 % | 0.2 % | 0.2 % | **0.0 %** |
| sentences, Indic → Roman | wrong script / empty ↓ | 28.2 % | 0.1 % | 0.1 % | 0.1 % | **0.02 %** |

The C arm is the best model on every row. Against the main model (same data) it gains in every language on both word
metrics in both directions; of the 96 language × metric cells it is behind in only four, all sentence cells: Roman →
Indic WER for Urdu (18.9 → 19.9), Roman → Indic CER for Punjabi and Urdu, and Indic → Roman CER for Sindhi. Round 2 gains only in the direction its extra data covers (Roman → Indic: +4.0 word
exact match over the main model), so the two ideas are independent and could be combined (section 8).

C arm, per language. **Every language × direction × level × metric for base vs subword vs character model:
[`results/base_vs_character.md`](results/base_vs_character.md).**

| lang | words R→I EM ↑ | words I→R EM ↑ | sent. R→I WER ↓ | sent. R→I CER ↓ | sent. I→R WER ↓ | sent. I→R CER ↓ |
|---|---|---|---|---|---|---|
| bn | 55.2 | 86.2 | 15.9 | 4.6 | 32.3 | 7.0 |
| gu | 55.9 | 89.7 | 9.9 | 3.4 | 44.8 | 12.6 |
| hi | 60.5 | 87.6 | 13.0 | 5.1 | 26.3 | 7.0 |
| kn | 76.6 | 95.3 | 15.4 | 4.0 | 23.1 | 4.8 |
| ml | 67.7 | 93.1 | 23.1 | 4.7 | 45.1 | 7.7 |
| mr | 65.0 | 91.4 | 14.8 | 3.8 | 25.9 | 4.9 |
| pa | 43.8 | 83.0 | 16.8 | 6.9 | 38.6 | 13.1 |
| sd | 46.2 | 69.5 | 14.5 | 6.7 | 42.9 | 16.2 |
| si | 66.1 | 97.2 | 21.1 | 5.3 | 30.6 | 7.0 |
| ta | 69.1 | 86.0 | 19.8 | 4.8 | 44.3 | 8.5 |
| te | 74.2 | 85.0 | 18.9 | 5.2 | 34.9 | 8.3 |
| ur | 38.3 | 71.5 | 19.9 | 12.8 | 38.8 | 16.4 |

**Against published numbers** (Roman → Indic words, top-1; `results/sota_reference.md`). The Aksharantar paper
(Madhani et al., arXiv 2205.03018, Table 11) lists 12-language means of 51.83 for Roark et al. (2020) and 52.97 for
its own multilingual model trained on Dakshina only.

| Roman → Indic words, 12-language mean | exact match |
|---|---|
| IndicXlit (Aksharantar corpus, far more data; beam 4 + word LM) | 60.58 |
| **this work, C arm (released)** | **59.88** |
| best Dakshina-only number per language (better of the two rows below) | 53.51 |
| Aksharantar multilingual, Dakshina only | 52.97 |
| this work, round 2 | 52.71 |
| Roark et al. 2020 (Dakshina paper) | 51.83 |
| this work, main model | 48.71 |

The C arm is above the better of the two Dakshina-only systems in 11 of 12 languages, by +1.5 (Punjabi) to +13.9
(Marathi); Urdu is the exception (−0.1). Against IndicXlit it is ahead in Malayalam (+4.2), Sinhala (+2.2), Tamil
(+1.0), Telugu (+0.8) and Marathi (+0.1), within 0.6 in Bengali, Hindi and Kannada, and furthest behind in Gujarati
(−6.2) and Urdu (−3.8). Not verified: whether those papers count test items exactly as done here, and whether the
Roark et al. numbers are on Dakshina's test or dev split (the Aksharantar table labels them test). So the fair summary
is: 59.88 % mean exact match, numerically close to IndicXlit's reported 60.58 % and above the reported Dakshina-only
systems in 11 of 12 languages; differences in preprocessing and evaluation protocol may affect direct comparability.

![Roman to Indic word exact match per language](docs/figures/results_r2i_words.png)
For Indic → Roman and for sentences there is no published row in that table, so no claim is made either way.

**Checks done on the evaluation itself**

- The C arm's word exact match was recomputed independently from the raw prediction file (same 229,991 test items and
  the same references as the main model's), with the same ordering C > round 2 > main. The chat-set scorer
  reproduced the earlier round-2 chat scores exactly.
- The release code (model card, demo) was checked against the evaluated outputs on 288 test items (6 per language,
  direction and level): prompt token ids identical to training on 288 of 288, outputs identical on 281 of 288 (the
  other 7 are long sentences where bfloat16 rounding differs between transformers and vLLM). With Gemma's normal
  tokenizer instead (`apply_chat_template`, subword input) the output equals the character-split output on only 10
  of the 288 items, so the character-split prompt is required.
- **Fresh-machine check of the public release (1 Jan 2027):** on a new cloud machine with no Hugging Face login and
  no cache, `demo.ipynb` was downloaded from this public repository and executed end to end (it clones the repository
  and downloads the public model), once on a GPU (RTX 4090) and once with the GPU hidden (CPU only): no errors, and the
  expected outputs (e.g. `kal mil rahe hain kya, 5 baje?` → कल मिल रहे हैं क्या, 5 बजे?). The model card's usage code also ran signed out.
  The notebook was also run inside **Google's official Colab runtime image**
  (`us-docker.pkg.dev/colab-images/public/runtime`, Colab release of 9 Dec 2026: Python 3.13.18, Colab's own Jupyter
  server and kernel, on a rented GPU): all cells ran with the same outputs. Not tested on the colab.research.google.com
  website itself (that needs a Google login).
- The main model run with a second engine (MLX on a laptop instead of vLLM) gives the same word exact match on a random
  sample of 200 Hindi test words (41.0 vs 41.0 %, 198 of 200 outputs identical).
- Treating spelling variants as equal (nukta, chandrabindu/anusvara, short/long vowels) would raise the main model's
  Hindi word exact match by at most 6.8 points: the gap between models is not a scoring artefact.

**Script-constrained decoding (main model, validation only).** Some main-model outputs contain letters of a
*different* Indic script (section 6). Forbidding, at each decoding step, tokens that contain a letter of a script
other than the target script or Latin (`--constrain other_script` in `src/infer.py`) changes the validation Roman →
Indic means as follows; no language gets worse:

| validation, Roman → Indic | unconstrained | constrained |
|---|---|---|
| words, exact match ↑ | 48.54 | 48.70 |
| sentences, WER ↓ | 22.37 | 22.10 |
| sentences, CER ↓ | 8.65 | 8.30 (Bengali 14.9 → 13.5) |

The C arm makes this almost unnecessary: its outputs hardly ever contain such letters (section 6). All test numbers
above are **unconstrained** (`results/mask_val_report.md`).

## 5. Real chat text ("kl mil rhe h kya bro, 5 bje?")

Dakshina's romanizations are careful, full spellings typed by annotators. Real chat is not: vowels are dropped
(`kl`, `bje`, `rha`), words are shortened (`h`, `nhi`, `pta`, `yr`), English words are mixed in (`bro`, `office`,
`sorry`), and numbers sit next to words. Two test sets measure this:

1. **Synthetic chat test** (`src/chat_noise.py`): the Hindi, Marathi, Punjabi and Urdu *test* sentences with
   their Roman side rewritten by simple chat rules (a short-form table such as `hai → h`, `nahi → nhi`,
   `kal → kl`, and dropping inner `a`s); the native references are unchanged. 19,880 sentences.
2. **30 Hindi chat lines written for this test** (`data_extra/chat_real_hi.tsv`; written with the AI assistant, see
   section 10), e.g. the example from the task. They imitate chat typing; they are not collected from real users.
   Each line has one hand-written native reference; `src/chat_noise.py` adds the spelling variants that differ only
   in chandrabindu/anusvara (हूँ/हूं) or nukta (फ़ोन/फोन), so 11 lines have 2 accepted references (43 in total), and
   WER/CER use the closest one.

| Roman → Indic, WER ↓ (CER) | Base | Main | Round 2 | C arm | **Chat model** |
|---|---|---|---|---|---|
| synthetic chat, Hindi | 96.8 (80.3) | 32.1 (18.8) | 31.5 (18.0) | 27.5 (10.6) | **21.9 (12.8)** |
| synthetic chat, Marathi | 100.5 (83.3) | 41.3 (19.4) | 39.2 (18.7) | 31.5 (9.6) | **27.9 (11.6)** |
| synthetic chat, Punjabi | 102.0 (90.0) | 27.3 (11.2) | 25.6 (10.2) | 26.6 (10.3) | **18.5 (7.2)** |
| synthetic chat, Urdu | 118.0 (124.3) | 32.8 (17.8) | 32.0 (17.7) | 29.6 (14.7) | **25.8 (15.9)** |
| 30 Hindi chat lines | 65.8 (76.1) | 31.6 (17.9) | 38.6 (23.7) | 30.4 (12.0) | **27.2 (15.7)** |

On clean Dakshina text the main model breaks down from WER 18.7 (Hindi) to 32.1 on the synthetic chat version of
the same sentences. The chat model, trained with the same noise rules on *training* inputs, recovers most of that
(21.9) while costing little on clean text (test Roman → Indic sentence WER 22.4 → 23.0). The rules are the same family
as the synthetic test, so this test flatters it; on the 30 chat lines the gain is smaller (31.6 → 27.2), and only 5 of
30 lines come out exactly right for the main model, the chat model or the C arm (base: 1).

**The C arm on chat: best letters, not best words.** It has the lowest CER on the 30 lines (12.0) and on synthetic
Hindi, Marathi and Urdu, but a higher WER than the chat model. It writes exactly the letters it is given: `kl` → केएल,
`h` → ह or एच, `mai` → माई, `acha` → अचा. Every letter is a faithful transliteration, but a chat reader means कल, है,
मैं, अच्छा. The chat model learned those expansions from its noisy training inputs; the C arm never saw them. Both
ideas fit in one training run (section 8).

**Round 2 is a trade-off.** It is better than the main model on clean Dakshina text and on synthetic chat, but clearly
worse on the 30 chat lines (WER 38.6 vs 31.6): on several lines it rewrites the input into fluent but wrong Hindi
(`kl mil rhe h kya bro, 5 bje?` → क्ल मिलेंगीं date?, `meeting kal subah 10 baje hai` → मीटिंग नीति से सुबह 10 बजे है). Its extra
inputs are clean romanizations written by a model, so it learned nothing about chat spellings. A plausible reason for
the rewrites, not tested: 120k fluent Wikipedia targets make it lean more on its own idea of a likely Hindi sentence
when the input is unusual. 30 lines are few, so this is a warning sign, not a measurement.

Real outputs (greedy):

| input | reference | main | chat model | C arm |
|---|---|---|---|---|
| kl mil rhe h kya bro, 5 bje? | कल मिल रहे हैं क्या ब्रो, 5 बजे? | **क्लिक** मिल रहे हैं क्या **Bro**, 5 **Bजे**? | कल मिल रहे हैं क्या **बोरो**, 5 **बजाे**? | **केएल** मिल रहे **एच** क्या ब्रो, 5 **बीजे**? |
| kitne bje aayega tu | कितने बजे आएगा तू | कितने **भूजे** आयेगा तू | कितने बजे आयेगा तू | कितने बजे आयेगा तू |
| mai ghar pe hu abhi | मैं घर पे हूँ अभी | **नई** घर पे हु अभी | मैं घर **पर** हूँ अभी | **माई** घर पे हूँ अभी |
| mera net slow chal rha h | मेरा नेट स्लो चल रहा है | मेरे **નેಟ್ স্लो** चल रहा हूँ | **मेरानेट टॉलो** चल रहा है | मेरा नेट स्लो चल रहा **ह** |
| exam kb h tera | एग्ज़ाम कब है तेरा | एक्सजाम **kb ह tera** | **परीक्षा** कब है तेरा | **एक्साम केबी एच टेरा** |
| kal se gym shuru krunga pakka | कल से जिम शुरू करूँगा पक्का | कल से जिम शुरू **करना पड़ाका** | कल से जिम शुरू करूँगा **পাকিস্তানি** | कल से जिम शुरू **कृंग** पक्का |

(`आयेगा`/`आएगा` are both common spellings; the scorer counts it as one word error.)

**Why it breaks, and where**

- **Vowel-dropped words become other words.** `kl` → क्लिक ("click"), `bje` → भूजे, `kb` → बीके: the main model never
  saw these spellings, so it maps them to the closest thing it knows. Chat-style training fixes most of these; the
  C arm instead spells them out letter by letter.
- **English words stay in Latin script or get translated.** The main model often copies `Bro`, `sorry`, `total`,
  `assignment` unchanged; the chat model sometimes *translates* instead (`exam` → परीक्षा; `happy birthday` → हैप्पी பிறந்த दिन, translated and partly in Tamil letters).
  Dakshina has very few English loanwords in chat form, and the base model's habit to translate comes back.
- **Letters from other scripts** in the subword models: `net slow` comes out in Gujarati, Kannada and Bengali letters;
  `pakka` becomes a Bengali-script word ("Pakistani"). The 12 languages share one model, and with short, unusual inputs
  the model drifts into another script. The C arm does not show this (section 6).
- **Numbers next to words** (`5 bje` → `5 Bजे`): mixed Latin/Indic output inside one word.

**How to fix it**

1. Chat-style input noise in training (done: the chat model above; −10 WER points on synthetic chat Hindi).
2. One token per character (done: the C arm) removes the wrong-script letters; combined with (1) it should keep the
   chat model's word expansions and the C arm's letter accuracy (not run yet).
3. Loanword data: pairs of English words in Roman and native script (e.g. `office` → ऑफिस), so the model learns to
   transliterate, not translate or copy, English words.
4. Real chat data with several accepted spellings per word, both for training and for a larger test set; 30 lines are
   enough to see the failure modes, not to rank models.

## 6. Common errors (test split)

- **Letters of another Indic script inside the output: a subword problem, gone with characters.** Share of Roman →
  Indic test outputs with at least one letter from a script other than the target (Latin not counted):

  | | Bengali sent. | Hindi sent. | Tamil sent. | Marathi sent. | Urdu sent. | worst language, words |
  |---|---|---|---|---|---|---|
  | main model (subword) | 40.2 % | 28.3 % | 19.6 % | 16.8 % | 6.8 % | 3.8 % (Bengali) |
  | C arm (characters) | 0.1 % | 0.0 % | 0.3 % | 0.0 % | 0.3 % | 0.0 % |

  Example (main model): `mujhe kal subah dilli jana hai` → मुझे कल सुबह दिल्ली جانا है (`jana` in Urdu letters).
  A plausible explanation, not tested directly: Gemma's vocabulary has whole-word tokens in every script (جانا is one
  token), so one wrong choice puts a whole foreign word into the output; with one character per step the model only
  ever picks single letters, which it has seen in the right script millions of times. This is also where the C arm
  gains most against the main model (Bengali Roman → Indic word exact match 35.8 → 55.2).
- **Vowel length and the virama (C arm).** Many remaining Roman → Indic word errors change one vowel sign or the
  virama: in Bengali the top edits are an added or dropped `া` (8 % and 7 % of edits) and an added `্` (5 %); in
  Gujarati `ા` and `િ`/`ી`. Roman spellings often do not mark vowel length (`aabohava` → આબોહાવ, reference આબોહવા).
  Per-language error lists: `results/errors_c_lr1e-4.md`.
- **A real word instead of a transliteration (main model).** `ganthon` → गंभीर (reference गांठों), `bhupsingh` →
  भुव्यक्ति. The model prefers words it knows.
- **Ambiguous romanizations.** Bengali `shelfish` → সেলফিশ where the reference is সেলফিস; `chapola` → চাপলা vs চপলা.
  Annotators write s/sh and a/o loosely, so the input does not determine the answer.
- **Urdu and Sindhi are the hardest** (C arm Roman → Indic word exact match 38.3 and 46.2): the Arabic script usually
  does not write short vowels, so Roman → Urdu must decide which vowels to drop, and Urdu → Roman must guess them.
- **Indic → Roman sentence WER looks high (35.6 for the C arm)** partly because each test sentence has one reference
  romanization while several are valid (`mein`/`me`, `hai`/`hain`); CER (9.5) is the fairer number for this direction.

## 7. What did not work / limitations

- **Beam search + word-LM reranking** (the IndicXlit recipe; code in `src/nbest.py`, `src/lm.py`, `src/rerank.py`)
  was too slow in this setup: an 8-beam n-best list for the 24,000 validation words took 84 minutes, so the test set
  would have taken 8–9 hours. It was stopped; no reranked number is reported.
- **Only one learning rate (1e-4) was run to completion.** An earlier run with other settings on a university cluster
  was lost when the cluster access ended; all reported numbers come from the runs in `runpod/`.
- The C arm is 0.7 points below IndicXlit on the mean and 3.5–6.2 points behind it in Gujarati, Urdu and Punjabi.
- The C arm is slower to run: about 2.8 times more answer tokens than the subword model.
- No single model is best at everything: the C arm on clean text, the chat model on chat text (section 5).
- The real chat set has only 30 lines (43 accepted references: one hand-written reference per line plus automatic
  chandrabindu/nukta variants for 11 of them); the synthetic chat set uses the same rules as the chat model's
  training noise.
- A Gradio Space (`space/`) is included but not deployed: Hugging Face now requires a paid plan for Gradio Spaces on
  free CPU hardware, so the demo is the Colab notebook.

## 8. Next steps

1. One model for everything: the C arm's character tokens plus the chat model's noise and round 2's back-transliterated
   data in the same training run (the three gains come from different places, so they should add up; not tested).
2. Check script-constrained decoding and beam search on the C arm (validation first).
3. Cheaper reranking: 4-beam n-best only for Roman → Indic *words*, rescored with a word unigram LM from Dakshina's
   training text (IndicXlit reports large gains from this).
4. Loanword and real chat data (section 5), and a larger real chat test set with several references per line.
5. Per-language work on Urdu, Sindhi and Gujarati, where the gap to IndicXlit is largest.
6. Faster generation for the C arm: speculative decoding or a smaller model distilled from it.

## 9. Reproduce

From the repository root, on one GPU with vLLM (versions below). File names are the ones the scripts write.

```bash
# 0. data (Dakshina v1.0 unpacked in dakshina_dataset_v1.0/) and Gemma's tokenizer file
python src/data.py --dakshina dakshina_dataset_v1.0 --out data          # stops with "LEAK" if a test pair is in train
python src/chat_noise.py --data data/test.jsonl --out data/chat_test.jsonl                               # synthetic chat
python src/chat_noise.py --data x --real_tsv data_extra/chat_real_hi.tsv --out data/chat_real_hi.jsonl  # 30 chat lines
TOKJ=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('google/gemma-3-1b-it', 'tokenizer.json'))")

# 1. base model, no training: same prompt, greedy
for S in test chat_test chat_real_hi; do
  python src/infer.py --model google/gemma-3-1b-it --tokenizer_json $TOKJ --arm N --data data/$S.jsonl --out preds/${S}_base.jsonl
done

# 2. train the released model (C arm; use --arm N and another --out for the subword model), average epochs 3 and 4
python src/train.py --tokenizer_json $TOKJ --train data/train.jsonl --val data/val.jsonl \
    --out runs/c_lr1e-4 --arm C --lr 1e-4 --epochs 4 --sentence_weight 2
python src/avg_ckpt.py runs/c_lr1e-4/avg34 runs/c_lr1e-4/epoch3 runs/c_lr1e-4/epoch4

# 3. choose on validation only (5 candidates), then run the chosen one on test and the chat sets
for c in epoch1 epoch2 epoch3 epoch4 avg34; do
  python src/infer.py --model runs/c_lr1e-4/$c --tokenizer_json $TOKJ --arm C --data data/val.jsonl --out preds/val_c_lr1e-4_$c.jsonl
done
python runpod/pick_run.py c_lr1e-4          # prints the chosen candidate (avg34) -> preds/val_selection_c_lr1e-4.json
for S in test chat_test chat_real_hi; do
  python src/infer.py --model runs/c_lr1e-4/avg34 --tokenizer_json $TOKJ --arm C --data data/$S.jsonl --out preds/${S}_c_lr1e-4.jsonl
done

# 4. scores and error report
python src/evaluate.py --pred base=preds/test_base.jsonl --out results/test_base
python src/evaluate.py --pred c_lr1e-4=preds/test_c_lr1e-4.jsonl --out results/test_c_lr1e-4   # same for the other models
python tools/compare_tables.py     # joins the stored scores into results/*_compare.md (all five models)
python src/errors.py preds/test_c_lr1e-4.jsonl --out results/errors_c_lr1e-4.md

# round 2: back-transliterate Wikipedia train sentences with the epoch-2 subword model, then train again from the base model
python src/backtranslit.py --model runs/n_lr1e-4/epoch2 --tokenizer_json $TOKJ --arm N \
    --dakshina dakshina_dataset_v1.0 --data_dir data --per_lang 10000 --out data/synth_r2i.jsonl
cat data/train.jsonl data/synth_r2i.jsonl > data/train_r2.jsonl   # then steps 2-4 with --arm N
# tables, model card and diagrams (diagrams need tectonic and the macOS font Kohinoor Devanagari)
python docs/make_numbers.py && python hf/make_model_card.py && tectonic docs/overview.tex && tectonic docs/figures.tex
```

`runpod/` has the exact pipeline that produced the numbers (one 48 GB GPU per pod): `setup_pod.sh` (environment,
data download with checksums), `pipe.sh` (train → validation → selection → test → evaluation), `launch.sh`,
`round2.sh`. Versions: torch 2.14.0, transformers 5.22.2, vLLM 0.34.0. Test predictions of every model are in the
Hugging Face model repository under `eval/`. `runpod/mac_sync.sh` copies each pod's outputs into a local `runpod_results/`
folder (not in git); `tools/mask_val_mlx.py` reads from there. `results/train_logs/r2_lr1e-4.jsonl` is incomplete
(the copy stopped at step 660 of 4,668; the run itself finished and its validation and test files are complete).

**License.** The model weights on Hugging Face are a Gemma Model Derivative under the
[Gemma Terms of Use](https://gemma.ai/resources/terms/) (copy and `NOTICE` in `hf/` and in the model repository;
use restrictions: [Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited-use/)). The Dakshina data is
CC BY-SA 4.0 (Roark et al., 2020).

## 10. What AI wrote

AI use was allowed for this assignment; this section says what was written by AI.

- **Written by an AI assistant (Claude, by Anthropic):** the code in `src/`, `runpod/`, `tests/`, `tools/`, `space/` and
  `demo.ipynb`; the chat-noise rules; the 30 chat lines and their reference transliterations in
  `data_extra/chat_real_hi.tsv`; the error analysis scripts; the model card and `hf/make_model_card.py`; the overview
  document, its diagrams and `docs/make_numbers.py`; and the drafts of this README.
  The assistant also ran the experiments on the rented GPUs and computed the tables from the evaluation outputs.
- **Decided by me (Diva):**
  - to cover all 12 Dakshina languages instead of one, and to aim for the best test score;
  - to try ByT5-like, character-level input inside Gemma: my question whether Gemma's tokenization could be changed
    that way led to the C arm, which became the released model;
  - to train on rented Runpod GPUs, keeping part of the budget in reserve for reruns;
  - to release the C arm as the main model and keep the earlier subword model at revision `v1-subword`;
  - to have the repository reviewed before submission, with every review point checked and fixed, and the demo run
    in Google's Colab runtime;
  - to add the error analysis and the diagrams in `docs/overview.pdf`.
