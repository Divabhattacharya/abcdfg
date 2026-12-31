# Roman ↔ Indic transliteration with Gemma-3-1B (Dakshina, 12 languages)

One fine-tuned `google/gemma-3-1b-it` that transliterates **both directions** (Roman → native script and
native script → Roman), for **words and sentences**, in all **12 Dakshina languages**
(bn, gu, hi, kn, ml, mr, pa, sd, si, ta, te, ur).

- Model: [divabhattacharya/gemma-3-1b-it-indic-translit](https://huggingface.co/divabhattacharya/gemma-3-1b-it-indic-translit)
- Demo: [Colab notebook](https://colab.research.google.com/github/Divabhattacharya/gemma-indic-transliteration/blob/main/demo.ipynb)
  (`demo.ipynb`; a Gradio app for a Hugging Face Space is in `space/`, see section 7)
- Code: this repository

**Headline (Dakshina test split, greedy decoding, 12-language mean):** word exact match **2.4 → 48.7 %**
(Roman → Indic) and **5.7 → 76.7 %** (Indic → Roman); sentence CER **100.4 → 8.5** (Roman → Indic) and
**74.9 → 10.7** (Indic → Roman); outputs in the wrong script drop from 28–51 % to 0.1–0.4 %.
On Roman → Indic words this is about 3–4 points **below** the best published Dakshina-only systems (section 4).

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
  gradient clip 1.0, 4 epochs (3,928 steps, about 5 hours on one 48 GB L40S GPU).
- **Model selection on the validation set only**, by a rule fixed before training: mean word exact match minus
  mean sentence CER. Candidates: the weights after epochs 1, 2, 3, 4 and the average of epochs 3 and 4.
  Validation scores: 49.84, 50.16, 51.86, 51.65 and **52.81 (average of epochs 3 and 4, chosen)**.
  The test split was scored once, with the chosen weights.
- Two more variants, also chosen on validation and reported next to the main model:
  - **chat model**: the same recipe, plus 89,745 chat-style noisy copies of the Roman → Indic training inputs
    of hi, ur, mr, pa (section 5).
  - *(running at the time of writing; results will be added here)* **C**: one token per character, using the
    single-character tokens that already exist in Gemma's vocabulary (`namaste` → `n a m a s t e`, no new
    parameters); and **round 2**: the main recipe plus 120,000 synthetic Roman → Indic sentence pairs, made by
    letting the epoch-2 model romanize native sentences from Dakshina's Wikipedia *train* text.

## 3. Evaluation

- Greedy decoding (temperature 0) for every model, with vLLM. Gemma's default `generation_config` samples
  (top-k 64, top-p 0.95); that is not used.
- **Normalisation before scoring** (both hypothesis and reference): Unicode NFC; Latin text lower-cased;
  every punctuation character (Unicode category P: `, . ? ! " '`, the danda `।`, the Arabic comma `،`) replaced by
  a space; spaces collapsed. Reason: Dakshina romanizations are human-typed, inconsistent in case and
  punctuation (2,578 of 5,000 Hindi dev lines have capitals, 4,364 have punctuation), and this task is about
  letters. Unnormalised numbers are in `results/*.json` too (e.g. Roman → Indic sentence WER 22.4 normalised, 23.2 raw).
- **Words**: exact match is correct if the output equals **any** accepted reference (Dakshina lists several
  romanizations per word, and a Roman word can map to several native words); CER is against the closest reference.
  Each test input is counted once.
- **Sentences**: corpus-level WER (word edits / reference words) and CER (character edits / reference characters).
- Characters are Unicode code points after NFC (so क्ष counts as 3).
- **Base model**: same prompt, greedy, first non-empty line of the reply. Replies in the wrong script or empty
  are counted as **format failures** (reported separately), and they still count as errors in EM/CER/WER.

## 4. Results

12-language means on the Dakshina **test** split (`results/test_compare.md` has every language × direction ×
level for all three models):

| Level, direction | Metric | Base | **Main** | Chat |
|---|---|---|---|---|
| words, Roman → Indic | exact match ↑ | 2.4 | **48.7** | 48.0 |
| words, Roman → Indic | CER ↓ | 100.9 | **15.1** | 15.4 |
| sentences, Roman → Indic | WER ↓ | 111.6 | **22.4** | 23.0 |
| sentences, Roman → Indic | CER ↓ | 100.4 | **8.5** | 9.0 |
| words, Indic → Roman | exact match ↑ | 5.7 | **76.7** | 76.4 |
| words, Indic → Roman | CER ↓ | 63.5 | **5.0** | 5.1 |
| sentences, Indic → Roman | WER ↓ | 117.3 | **39.8** | 39.9 |
| sentences, Indic → Roman | CER ↓ | 74.9 | **10.7** | 10.8 |
| words, Roman → Indic | wrong script / empty ↓ | 45.7 % | **0.4 %** | 0.5 % |
| sentences, Roman → Indic | wrong script / empty ↓ | 51.5 % | **0.1 %** | 0.1 % |
| words, Indic → Roman | wrong script / empty ↓ | 29.5 % | **0.2 %** | 0.2 % |
| sentences, Indic → Roman | wrong script / empty ↓ | 28.2 % | **0.1 %** | 0.1 % |

Main model, per language:

| lang | words R→I EM ↑ | words I→R EM ↑ | sent. R→I WER ↓ | sent. R→I CER ↓ | sent. I→R WER ↓ | sent. I→R CER ↓ |
|---|---|---|---|---|---|---|
| bn | 35.8 | 67.6 | 29.0 | 14.5 | 40.1 | 11.6 |
| gu | 45.7 | 83.0 | 14.1 | 4.9 | 49.5 | 13.4 |
| hi | 42.7 | 73.8 | 18.7 | 10.2 | 28.9 | 9.0 |
| kn | 67.5 | 90.8 | 19.8 | 6.0 | 27.8 | 5.4 |
| ml | 58.5 | 85.0 | 30.3 | 8.1 | 49.4 | 9.1 |
| mr | 49.7 | 82.5 | 24.0 | 9.4 | 31.7 | 7.5 |
| pa | 39.5 | 74.6 | 17.2 | 6.7 | 40.6 | 13.5 |
| sd | 36.7 | 58.8 | 17.6 | 7.6 | 45.0 | 15.8 |
| si | 58.2 | 91.6 | 24.2 | 6.6 | 33.1 | 7.1 |
| ta | 58.1 | 76.6 | 29.7 | 9.6 | 49.9 | 10.4 |
| te | 64.5 | 75.6 | 25.0 | 7.8 | 39.7 | 8.5 |
| ur | 27.5 | 60.3 | 18.9 | 10.5 | 41.6 | 17.4 |

**Against published numbers** (Roman → Indic words, top-1; `results/sota_reference.md`). The Aksharantar paper
(Madhani et al., arXiv 2205.03018, Table 11) lists 12-language means of 51.83 for Roark et al. (2020) and 52.97 for
its own multilingual model trained on Dakshina only. This model: 48.7, i.e. 3.1 and 4.3 points lower. It is on par or
ahead for Kannada (+1.0) and Malayalam (+0.2), and furthest behind for Bengali (−13.6), Urdu (−10.9) and Hindi (−9.1)
against the better of the two per language. IndicXlit (60.58) is trained on the much larger Aksharantar corpus, so it is
not a Dakshina-only comparison. Not verified: whether those papers count test items exactly as done here, and whether the Roark et al. numbers
are on Dakshina's test or dev split (the Aksharantar table labels them test).
For Indic → Roman and for sentences there is no published row in that table, so no claim is made either way.

**Checks done on the evaluation itself**

- The same model run with a second engine (MLX on a laptop instead of vLLM) gives the same word exact match on a random
  sample of 200 Hindi test words (41.0 vs 41.0 %, 198 of 200 outputs identical).
- Treating spelling variants as equal (nukta, chandrabindu/anusvara, short/long vowels) would raise Hindi word exact
  match by at most 6.8 points: the gap to published numbers is not a scoring artefact.

**Script-constrained decoding (validation only).** Some outputs contain letters of a *different* Indic script
(section 6). Forbidding, at each decoding step, tokens that contain a letter of a script other than the target script
or Latin (`--constrain other_script` in `src/infer.py`) changes the validation Roman → Indic means as follows; no
language gets worse:

| validation, Roman → Indic | unconstrained | constrained |
|---|---|---|
| words, exact match ↑ | 48.54 | 48.70 |
| sentences, WER ↓ | 22.37 | 22.10 |
| sentences, CER ↓ | 8.65 | 8.30 (Bengali 14.9 → 13.5) |

The test numbers above are **unconstrained**; the constrained setting has not been run on test yet
(`results/mask_val_report.md`).

## 5. Real chat text ("kl mil rhe h kya bro, 5 bje?")

Dakshina's romanizations are careful, full spellings typed by annotators. Real chat is not: vowels are dropped
(`kl`, `bje`, `rha`), words are shortened (`h`, `nhi`, `pta`, `yr`), English words are mixed in (`bro`, `office`,
`sorry`), and numbers sit next to words. Two test sets measure this:

1. **Synthetic chat test** (`src/chat_noise.py`): the Hindi, Marathi, Punjabi and Urdu *test* sentences with
   their Roman side rewritten by simple chat rules (a short-form table such as `hai → h`, `nahi → nhi`,
   `kal → kl`, and dropping inner `a`s); the native references are unchanged. 19,880 sentences.
2. **30 hand-written Hindi chat lines** (`data_extra/chat_real_hi.tsv`), e.g. the example from the task.

| Roman → Indic, WER ↓ (CER) | Base | Main | **Chat model** |
|---|---|---|---|
| synthetic chat, Hindi | 96.8 (80.3) | 32.1 (18.8) | **21.9 (12.8)** |
| synthetic chat, Marathi | 100.5 (83.3) | 41.3 (19.4) | **27.9 (11.6)** |
| synthetic chat, Punjabi | 102.0 (90.0) | 27.3 (11.2) | **18.5 (7.2)** |
| synthetic chat, Urdu | 118.0 (124.3) | 32.8 (17.8) | **25.8 (15.9)** |
| 30 hand-written Hindi lines | 65.8 (76.1) | 31.6 (17.9) | **27.2 (15.7)** |

On clean Dakshina text the main model breaks down from WER 18.7 (Hindi) to 32.1 on the synthetic chat version of
the same sentences. The chat model, trained with the same noise rules on *training* inputs, recovers most of that
(21.9) while costing little on clean text (test Roman → Indic sentence WER 22.4 → 23.0). The rules are the same family
as the synthetic test, so this test flatters it; on the 30 real lines the gain is smaller (31.6 → 27.2), and only 5 of
30 lines come out exactly right for either model (base: 1).

Real outputs (greedy):

| input | reference | main | chat model |
|---|---|---|---|
| kl mil rhe h kya bro, 5 bje? | कल मिल रहे हैं क्या ब्रो, 5 बजे? | **क्लिक** मिल रहे हैं क्या **Bro**, 5 **Bजे**? | कल मिल रहे हैं क्या **बोरो**, 5 **बजाे**? |
| kitne bje aayega tu | कितने बजे आएगा तू | कितने **भूजे** आयेगा तू | कितने बजे आयेगा तू |
| mai ghar pe hu abhi | मैं घर पे हूँ अभी | **नई** घर पे हु अभी | मैं घर **पर** हूँ अभी |
| mera net slow chal rha h | मेरा नेट स्लो चल रहा है | मेरे **નેಟ್ স্लो** चल रहा हूँ | **मेरानेट टॉलो** चल रहा है |
| exam kb h tera | एग्ज़ाम कब है तेरा | एक्सजाम **kb ह tera** | **परीक्षा** कब है तेरा |
| kal se gym shuru krunga pakka | कल से जिम शुरू करूँगा पक्का | कल से जिम शुरू **करना पड़ाका** | कल से जिम शुरू करूँगा **পাকিস্তানি** |

**Why it breaks, and where**

- **Vowel-dropped words become other words.** `kl` → क्लिक ("click"), `bje` → भूजे, `kb` → बीके: the main model never
  saw these spellings, so it maps them to the closest thing it knows. Chat-style training fixes most of these.
- **English words stay in Latin script or get translated.** The main model often copies `Bro`, `sorry`, `total`,
  `assignment` unchanged; the chat model sometimes *translates* instead (`exam` → परीक्षा; `happy birthday` → हैप्पी பிறந்த दिन, translated and partly in Tamil letters).
  Dakshina has very few English loanwords in chat form, and the base model's habit to translate comes back.
- **Letters from other scripts.** `net slow` comes out in Gujarati, Kannada and Bengali letters; `pakka` becomes a
  Bengali-script word ("Pakistani"). The 12 languages share one model, and with short, unusual inputs the model drifts
  into another script.
- **Numbers next to words** (`5 bje` → `5 Bजे`): mixed Latin/Indic output inside one word.

**How to fix it**

1. Chat-style input noise in training (done: the chat model above; −10 WER points on synthetic chat Hindi).
2. Script-constrained decoding (done on validation, section 4): it removes the wrong-script letters directly.
3. Loanword data: pairs of English words in Roman and native script (e.g. `office` → ऑफिस), so the model learns to
   transliterate, not translate or copy, English words.
4. Real chat data with several accepted spellings per word, both for training and for a larger test set; 30 lines are
   enough to see the failure modes, not to rank models.

## 6. Common errors (main model, test split)

- **Letters of another Indic script inside the output.** Share of Roman → Indic outputs with at least one letter
  from a script other than the target (Latin not counted): sentences Bengali 40.2 %, Hindi 28.3 %, Tamil 19.6 %,
  Marathi 16.8 %; words 3.8 % (Bengali), 2.8 % (Hindi), ≤ 1.8 % elsewhere. Example: `mujhe kal subah dilli jana hai` →
  मुझे कल सुबह दिल्ली جانا है (`jana` in Urdu letters). The "wrong script" metric above only flags outputs that are *mostly* in the wrong script, so it
  missed this. Script-constrained decoding is the cheap fix (section 4).
- **A real word instead of a transliteration.** `ganthon` → गंभीर (reference गांठों), `bhupsingh` → भुव्यक्ति. The model
  prefers words it knows.
- **Ambiguous romanizations.** Bengali `shelfish` → সেলফিশ where the reference is সেলফিস; `chapola` → চাপলা vs চপলা.
  Annotators write s/sh and a/o loosely, so the input does not determine the answer. This is part of why Bengali is
  the weakest language relative to published systems.
- **Dropped syllables in long words.** `osthisandhite` → অধিসংধিতে (reference অস্থিসন্ধিতে), `sikarpur` → সিকপুর.
- **Urdu and Sindhi are the hardest** (Roman → Indic word exact match 27.5 and 36.7): the Arabic script usually does
  not write short vowels, so Roman → Urdu must decide which vowels to drop, and Urdu → Roman must guess them.
- **Indic → Roman sentence WER looks high (39.8)** partly because each test sentence has one reference romanization
  while several are valid (`mein`/`me`, `hai`/`hain`); CER (10.7) is the fairer number for this direction.

## 7. What did not work / limitations

- **Beam search + word-LM reranking** (the IndicXlit recipe; code in `src/nbest.py`, `src/lm.py`, `src/rerank.py`)
  was too slow in this setup: an 8-beam n-best list for the 24,000 validation words took 84 minutes, so the test set
  would have taken 8–9 hours. It was stopped; no reranked number is reported.
- **Only one learning rate (1e-4) was run to completion.** An earlier run with other settings on a university cluster
  was lost when the cluster access ended; all reported numbers come from the runs in `runpod/`.
- Roman → Indic words are 3–4 points below published Dakshina-only systems on average (section 4).
- The real chat set has 30 lines and one reference each; the synthetic chat set uses the same rules as the chat
  model's training noise.
- A Gradio Space (`space/`) is included but not deployed: Hugging Face now requires a paid plan for Gradio Spaces on
  free CPU hardware, so the demo is the Colab notebook.

## 8. Next steps

1. Run script-constrained decoding on the test set and make it the default for Roman → Indic.
2. Cheaper reranking: 4-beam n-best only for Roman → Indic *words*, rescored with a word unigram LM from Dakshina's
   training text (IndicXlit reports large gains from this).
3. Loanword and real chat data (section 5), and a larger real chat test set with several references per line.
4. Per-language attention to Bengali, Urdu and Hindi, where the gap to published systems is largest.
5. Distil to a smaller model, or quantize, for on-device use.

## 9. Reproduce

```bash
python src/data.py --dakshina dakshina_dataset_v1.0 --out data
python src/train.py --tokenizer_json <gemma tokenizer.json> --train data/train.jsonl --val data/val.jsonl \
    --out runs/n_lr1e-4 --arm N --lr 1e-4 --epochs 4 --sentence_weight 2
python src/avg_ckpt.py runs/n_lr1e-4/avg34 runs/n_lr1e-4/epoch3 runs/n_lr1e-4/epoch4   # average of epochs 3 and 4
python src/infer.py --model runs/n_lr1e-4/avg34 --tokenizer_json <...> --arm N --data data/test.jsonl --out preds/test.jsonl
python src/evaluate.py --pred base=preds/base_test.jsonl --pred main=preds/test.jsonl --out results/test
```

`runpod/` has the exact pipeline that produced the numbers (one 48 GB GPU per pod): `setup_pod.sh` (environment,
data download with checksums), `pipe.sh` (train → validation → selection → test → evaluation), `launch.sh`,
`round2.sh`. Versions: torch 2.14.0, transformers 5.22.2, vLLM 0.34.0. Test predictions of every model are in the
Hugging Face model repository under `eval/`. `runpod/mac_sync.sh` copies each pod's outputs into a local `runpod_results/`
folder (not in git); `hf/make_model_card.py` and `tools/mask_val_mlx.py` read from there.

## 10. What AI wrote

AI use was allowed for this assignment; this section says what was written by AI.

- **Written by an AI assistant (Claude, by Anthropic):** the code in `src/`, `runpod/`, `tests/`, `space/` and
  `demo.ipynb`; the chat-noise rules; the 30 hand-written chat lines and their reference transliterations in
  `data_extra/chat_real_hi.tsv`; the error analysis scripts; the model card; and the first draft of this README.
  The assistant also ran the experiments on the rented GPUs and computed the tables from the evaluation outputs.
- **TODO (Diva): what I decided, checked or changed myself, in my own words.**
