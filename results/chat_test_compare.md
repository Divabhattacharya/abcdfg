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
| hi | 96.8 | 32.1 | 21.9 | 31.5 | 27.5 | 80.3 | 18.8 | 12.8 | 18.0 | 10.6 |
| mr | 100.5 | 41.3 | 27.9 | 39.2 | 31.5 | 83.3 | 19.4 | 11.6 | 18.7 | 9.6 |
| pa | 102.0 | 27.3 | 18.5 | 25.6 | 26.6 | 90.0 | 11.2 | 7.2 | 10.2 | 10.3 |
| ur | 118.0 | 32.8 | 25.8 | 32.0 | 29.6 | 124.3 | 17.8 | 15.9 | 17.7 | 14.7 |
| **mean** | **104.4** | **33.4** | **23.5** | **32.1** | **28.8** | **94.5** | **16.8** | **11.9** | **16.2** | **11.3** |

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
| hi | 65.9 | 0.3 | 0.2 | 0.2 | 0.0 |
| mr | 61.9 | 0.3 | 0.1 | 0.2 | 0.0 |
| pa | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| ur | 14.4 | 0.1 | 0.0 | 0.1 | 0.1 |
| **mean** | **60.6** | **0.2** | **0.1** | **0.1** | **0.0** |

**sentences, Indic -> Roman**

| lang | base format_fail | main format_fail | chat format_fail | round2 format_fail | c_arm format_fail |
|---|---|---|---|---|---|
