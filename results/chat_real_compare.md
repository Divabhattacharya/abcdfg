Models: base = google/gemma-3-1b-it without fine-tuning; main = subword model; chat = subword model trained with chat-style noise; round2 = subword model with back-transliterated Wikipedia data; **c_arm = one token per character, the released model**. Scores joined from the per-model files by `tools/compare_tables.py`.

Metrics after normalisation (NFC, Latin lowercased, punctuation removed). EM = exact match %, CER/WER in %. Raw (unnormalised) numbers are in the JSON.

**words, Roman -> Indic**

| lang | base exact_match | main exact_match | chat exact_match | round2 exact_match | c_arm exact_match | base cer | main cer | chat cer | round2 cer | c_arm cer |
|---|---|---|---|---|---|---|---|---|---|---|

**words, Indic -> Roman**

| lang | base exact_match | main exact_match | chat exact_match | round2 exact_match | c_arm exact_match | base cer | main cer | chat cer | round2 cer | c_arm cer |
|---|---|---|---|---|---|---|---|---|---|---|

**sentences, Roman -> Indic**

| lang | base wer | main wer | chat wer | round2 wer | c_arm wer | base cer | main cer | chat cer | round2 cer | c_arm cer |
|---|---|---|---|---|---|---|---|---|---|---|
| hi | 65.8 | 31.6 | 27.2 | 38.6 | 30.4 | 76.1 | 17.9 | 15.7 | 23.7 | 12.0 |
| **mean** | **65.8** | **31.6** | **27.2** | **38.6** | **30.4** | **76.1** | **17.9** | **15.7** | **23.7** | **12.0** |

**sentences, Indic -> Roman**

| lang | base wer | main wer | chat wer | round2 wer | c_arm wer | base cer | main cer | chat cer | round2 cer | c_arm cer |
|---|---|---|---|---|---|---|---|---|---|---|

**words, Roman -> Indic**

| lang | base format_fail | main format_fail | chat format_fail | round2 format_fail | c_arm format_fail |
|---|---|---|---|---|---|

**words, Indic -> Roman**

| lang | base format_fail | main format_fail | chat format_fail | round2 format_fail | c_arm format_fail |
|---|---|---|---|---|---|

**sentences, Roman -> Indic**

| lang | base format_fail | main format_fail | chat format_fail | round2 format_fail | c_arm format_fail |
|---|---|---|---|---|---|
| hi | 20.0 | 3.3 | 0.0 | 6.7 | 0.0 |
| **mean** | **20.0** | **3.3** | **0.0** | **6.7** | **0.0** |

**sentences, Indic -> Roman**

| lang | base format_fail | main format_fail | chat format_fail | round2 format_fail | c_arm format_fail |
|---|---|---|---|---|---|
