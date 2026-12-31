# Roman -> Indic word accuracy vs published Dakshina test results

Published numbers: Aksharantar paper (Madhani et al., arXiv 2205.03018 v2), Table 11, "Comparing Top-1
accuracies reported on the Dakshina test set". IndicXlit is trained on Aksharantar (much more data than
Dakshina), with beam 4 and word-unigram LM rescoring, so it is not a Dakshina-only comparison.
Ours: greedy, exact match after NFC, any listed native form accepted, each romanized test word counted once.
Not verified: whether Roark et al. / Aksharantar count test items the same way.

| lang | main | round 2 | Roark 2020 | Aksharantar, Dakshina only | best Dakshina-only | round 2 − best | IndicXlit (extra data) | round 2 − IndicXlit |
|---|---|---|---|---|---|---|---|---|
| bn | 35.8 | 39.6 | 49.40 | 47.20 | 49.40 | -9.8 | 55.49 | -15.9 |
| gu | 45.7 | 49.9 | 49.50 | 51.04 | 51.04 | -1.1 | 62.02 | -12.1 |
| hi | 42.7 | 45.8 | 50.00 | 51.80 | 51.80 | -6.0 | 60.56 | -14.8 |
| kn | 67.5 | 72.6 | 66.20 | 66.45 | 66.45 | +6.1 | 77.18 | -4.6 |
| ml | 58.5 | 64.1 | 58.30 | 56.59 | 58.30 | +5.8 | 63.56 | +0.5 |
| mr | 49.7 | 54.3 | 49.70 | 51.05 | 51.05 | +3.3 | 64.85 | -10.5 |
| pa | 39.5 | 42.7 | 40.90 | 42.27 | 42.27 | +0.4 | 47.24 | -4.5 |
| sd | 36.7 | 38.6 | 33.20 | 41.37 | 41.37 | -2.7 | 48.56 | -9.9 |
| si | 58.2 | 62.8 | 54.70 | 58.77 | 58.77 | +4.1 | 63.91 | -1.1 |
| ta | 58.1 | 62.3 | 65.70 | 63.56 | 65.70 | -3.4 | 68.10 | -5.8 |
| te | 64.5 | 70.5 | 67.60 | 67.13 | 67.60 | +2.9 | 73.38 | -2.9 |
| ur | 27.5 | 29.2 | 36.70 | 38.38 | 38.38 | -9.1 | 42.12 | -12.9 |
| **mean** | **48.71** | **52.71** | 51.83 | 52.97 | 53.51 | -0.8 | 60.58 | -7.9 |

Round 2 is above the best Dakshina-only number in 6 of 12 languages: kn, ml, mr, pa, si, te.
