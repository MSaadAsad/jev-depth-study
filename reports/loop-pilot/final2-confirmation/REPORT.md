# Loop results, final2 split (L4, per-arm LR from the manifest)

Second fresh final test (held-out vocabulary, new graphs), opened once after claims F1 to F7 were fixed. Intervals at level 1 - 0.05/7 (Bonferroni over seven claims); verdicts use the same decision table on depths 4 to 6.

Seeds: 20261019, 20261020, 20261021, 20261022, 20261023. Pooled estimates use seed-averaged per-question correctness; intervals are 99.2857% paired graph-cluster bootstrap intervals conditional on these checkpoints.

Final-2 data sha256: 4a408863e6df50ae1e0740285fe7ae42f1ec5a9cf2a5b78fb154f51ae6ea3985.

| Arm | LR | Gate LR |
|---|---:|---:|
| S1 | 0.0003 | none |
| S1R64 | 0.0003 | none |
| RT K=4 | 0.0003 | 0.01 |
| RT K=8 | 0.0003 | 0.01 |
| UG4 | 0.0003 | 0.01 |
| UP4 | 0.0003 | 0.01 |

| Comparison | Depths | Pooled (pp) [99.2857%] | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| F1 RT K=4 minus S1 | 4 to 6 | +5.8 [+3.4, +8.0] | +4.9, +6.9, +5.7, +3.3, +8.1 | 1.8 | X better |
| F1 RT K=4 minus S1 | 1 to 3 | +0.9 [+0.1, +1.7] | +0.8, +1.3, +0.4, +0.6, +1.3 | 0.4 |  |
| F2 UG4 minus S1 | 4 to 6 | +8.7 [+6.3, +10.9] | +13.6, +10.6, +5.7, +7.3, +6.2 | 3.3 | X better |
| F2 UG4 minus S1 | 1 to 3 | +1.2 [+0.5, +2.1] | +1.6, +1.9, +0.9, +0.3, +1.4 | 0.6 |  |
| F3 UG4 minus RT K=4 | 4 to 6 | +2.9 [+0.9, +4.9] | +8.7, +3.7, -0.0, +4.0, -1.9 | 4.1 | X better on average, not consistent across seeds |
| F3 UG4 minus RT K=4 | 1 to 3 | +0.3 [-0.2, +0.9] | +0.8, +0.6, +0.4, -0.2, +0.1 | 0.4 |  |
| F4 RT K=8 minus RT K=4 | 4 to 6 | +4.4 [+3.0, +5.8] | +5.7, +5.9, +1.7, +3.0, +5.8 | 1.9 | X better |
| F4 RT K=8 minus RT K=4 | 1 to 3 | +0.3 [-0.0, +0.6] | +0.8, -0.2, +0.3, +0.1, +0.4 | 0.4 |  |
| F5 UP4 minus RT K=4 | 4 to 6 | -3.7 [-5.8, -1.7] | +0.3, -1.7, -4.9, -6.4, -5.8 | 2.9 | Y better on average, not consistent across seeds |
| F5 UP4 minus RT K=4 | 1 to 3 | -0.7 [-1.4, -0.0] | +0.6, -0.7, -0.7, -1.6, -1.2 | 0.8 |  |
| F6 UG4 minus S1R64 | 4 to 6 | +8.5 [+6.2, +10.8] | +14.8, +8.0, +4.8, +7.8, +7.0 | 3.8 | X better |
| F6 UG4 minus S1R64 | 1 to 3 | +1.6 [+0.9, +2.4] | +2.3, +1.6, +0.9, +1.8, +1.4 | 0.5 |  |
| F7 RT K=8 minus S1R64 | 4 to 6 | +10.0 [+7.3, +12.5] | +11.8, +10.2, +6.4, +6.8, +14.7 | 3.5 | X better |
| F7 RT K=8 minus S1R64 | 1 to 3 | +1.6 [+0.9, +2.3] | +2.3, +0.8, +0.8, +2.1, +1.8 | 0.7 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.6 | 57.9 |
| S1 | 20261020 | 97.1 | 59.0 |
| S1 | 20261021 | 97.9 | 57.9 |
| S1 | 20261022 | 98.4 | 60.6 |
| S1 | 20261023 | 97.9 | 60.9 |
| S1R64 | 20261019 | 96.8 | 56.7 |
| S1R64 | 20261020 | 97.4 | 61.6 |
| S1R64 | 20261021 | 97.9 | 58.8 |
| S1R64 | 20261022 | 97.0 | 60.1 |
| S1R64 | 20261023 | 97.9 | 60.1 |
| RT K=4 | 20261019 | 98.3 | 62.8 |
| RT K=4 | 20261020 | 98.4 | 65.9 |
| RT K=4 | 20261021 | 98.3 | 63.6 |
| RT K=4 | 20261022 | 99.0 | 63.9 |
| RT K=4 | 20261023 | 99.2 | 69.0 |
| RT K=8 | 20261019 | 99.1 | 68.4 |
| RT K=8 | 20261020 | 98.2 | 71.8 |
| RT K=8 | 20261021 | 98.7 | 65.2 |
| RT K=8 | 20261022 | 99.1 | 66.9 |
| RT K=8 | 20261023 | 99.7 | 74.8 |
| UG4 | 20261019 | 99.1 | 71.4 |
| UG4 | 20261020 | 99.0 | 69.6 |
| UG4 | 20261021 | 98.8 | 63.6 |
| UG4 | 20261022 | 98.8 | 67.9 |
| UG4 | 20261023 | 99.3 | 67.1 |
| UP4 | 20261019 | 98.9 | 63.1 |
| UP4 | 20261020 | 97.8 | 64.2 |
| UP4 | 20261021 | 97.7 | 58.7 |
| UP4 | 20261022 | 97.4 | 57.4 |
| UP4 | 20261023 | 98.0 | 63.2 |

UP4 has four rank-4 adapter banks, the same adapter parameter count as the rank-16 shared adapter of RT; UG4 has four rank-16 banks. RT, UG4 and UP4 are trained and evaluated at four applications (RT also at eight).

S1R64 is a one-pass rank-64 adapter (alpha 128) with the same LoRA parameter count as the four rank-16 banks of UG4 (UG4 also has a per-channel gate). S1 and S1R64 have no gate.
