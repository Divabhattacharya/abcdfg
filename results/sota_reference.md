# Roman -> Indic word accuracy vs published Dakshina test results

Published numbers: Aksharantar paper (Madhani et al., arXiv 2205.03018 v2, 26 Oct 2023), Table 11
"Comparing Top-1 accuracies reported on the Dakshina test set" (read 2026-12-31 from the arXiv PDF).
IndicXlit uses Aksharantar (much more data than Dakshina), beam 4 and word-unigram LM rescoring:
not allowed under the assignment's Dakshina-only rule. "Ours" = main model (avg of epochs 3+4), greedy,
exact match after NFC, any listed native form accepted, each romanized test word counted once.
Not verified: whether Roark et al. / Aksharantar count test items the same way (duplicates, weighting).
Indic -> Roman and sentence-level results have no published row in this table.

| lang | ours (main) | Roark 2020 | Aksharantar multilingual, Dakshina only | best Dakshina-only | gap | IndicXlit (extra data) | gap |
|---|---|---|---|---|---|---|---|
| bn | 35.8 | 49.40 | 47.20 | 49.40 | -13.6 | 55.49 | -19.7 |
| gu | 45.7 | 49.50 | 51.04 | 51.04 | -5.3 | 62.02 | -16.3 |
| hi | 42.7 | 50.00 | 51.80 | 51.80 | -9.1 | 60.56 | -17.9 |
| kn | 67.5 | 66.20 | 66.45 | 66.45 | +1.0 | 77.18 | -9.7 |
| ml | 58.5 | 58.30 | 56.59 | 58.30 | +0.2 | 63.56 | -5.1 |
| mr | 49.7 | 49.70 | 51.05 | 51.05 | -1.3 | 64.85 | -15.1 |
| pa | 39.5 | 40.90 | 42.27 | 42.27 | -2.8 | 47.24 | -7.7 |
| sd | 36.7 | 33.20 | 41.37 | 41.37 | -4.7 | 48.56 | -11.9 |
| si | 58.2 | 54.70 | 58.77 | 58.77 | -0.6 | 63.91 | -5.7 |
| ta | 58.1 | 65.70 | 63.56 | 65.70 | -7.6 | 68.10 | -10.0 |
| te | 64.5 | 67.60 | 67.13 | 67.60 | -3.1 | 73.38 | -8.9 |
| ur | 27.5 | 36.70 | 38.38 | 38.38 | -10.9 | 42.12 | -14.6 |
| **mean** | **48.70** | 51.83 | 52.97 | 53.51 | -4.8 | 60.58 | -11.9 |
