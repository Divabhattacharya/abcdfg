# Roman -> Indic word accuracy vs published Dakshina test results

Published numbers: Aksharantar paper (Madhani et al., arXiv 2205.03018 v2), Table 11, "Comparing Top-1
accuracies reported on the Dakshina test set". IndicXlit is trained on Aksharantar (much more data than
Dakshina), with beam 4 and word-unigram LM rescoring, so it is not a Dakshina-only comparison.
Ours: greedy, exact match after NFC, any listed native form accepted, each romanized test word counted once.
Not verified: whether Roark et al. / Aksharantar count test items the same way.

| lang | main | round 2 | **C arm** | Roark 2020 | Aksharantar, Dakshina only | best Dakshina-only | C − best | IndicXlit (extra data) | C − IndicXlit |
|---|---|---|---|---|---|---|---|---|---|
| bn | 35.8 | 39.6 | **55.2** | 49.40 | 47.20 | 49.40 | +5.8 | 55.49 | -0.2 |
| gu | 45.7 | 49.9 | **55.9** | 49.50 | 51.04 | 51.04 | +4.8 | 62.02 | -6.2 |
| hi | 42.7 | 45.8 | **60.5** | 50.00 | 51.80 | 51.80 | +8.7 | 60.56 | -0.1 |
| kn | 67.5 | 72.6 | **76.6** | 66.20 | 66.45 | 66.45 | +10.1 | 77.18 | -0.6 |
| ml | 58.5 | 64.1 | **67.7** | 58.30 | 56.59 | 58.30 | +9.4 | 63.56 | +4.2 |
| mr | 49.7 | 54.3 | **65.0** | 49.70 | 51.05 | 51.05 | +13.9 | 64.85 | +0.1 |
| pa | 39.5 | 42.7 | **43.8** | 40.90 | 42.27 | 42.27 | +1.5 | 47.24 | -3.5 |
| sd | 36.7 | 38.6 | **46.2** | 33.20 | 41.37 | 41.37 | +4.8 | 48.56 | -2.4 |
| si | 58.2 | 62.8 | **66.1** | 54.70 | 58.77 | 58.77 | +7.4 | 63.91 | +2.2 |
| ta | 58.1 | 62.3 | **69.1** | 65.70 | 63.56 | 65.70 | +3.4 | 68.10 | +1.0 |
| te | 64.5 | 70.5 | **74.2** | 67.60 | 67.13 | 67.60 | +6.6 | 73.38 | +0.8 |
| ur | 27.5 | 29.2 | **38.3** | 36.70 | 38.38 | 38.38 | -0.1 | 42.12 | -3.8 |
| **mean** | 48.71 | 52.71 | **59.88** | 51.83 | 52.97 | 53.51 | +6.4 | 60.58 | -0.7 |

The C arm is above the best Dakshina-only number in 11 of 12 languages: bn, gu, hi, kn, ml, mr, pa, sd, si, ta, te.
It is above IndicXlit in 5 of 12 languages: ml, mr, si, ta, te.
