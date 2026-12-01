# Loop results, final split (L4, LR 3e-4)

Fresh final test, opened once after these five claims were fixed. 99% intervals (Bonferroni over five claims); verdicts use the same decision table on depths 4 to 6.

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are 99% paired graph-cluster bootstrap intervals conditional on these checkpoints.

| Comparison | Depths | Pooled (pp) [99%] | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| RT K=4 minus S1 | 4 to 6 | +5.0 [+2.4, +7.7] | +8.1, +3.2, +3.8 | 2.7 | X better |
| RT K=4 minus S1 | 1 to 3 | +1.0 [+0.2, +1.8] | +1.2, +0.9, +0.8 | 0.2 |  |
| UG4 minus S1 | 4 to 6 | +9.7 [+7.1, +12.3] | +15.0, +9.3, +4.9 | 5.1 | X better |
| UG4 minus S1 | 1 to 3 | +0.8 [+0.0, +1.6] | +1.6, +0.3, +0.6 | 0.7 |  |
| UG4 minus RT K=4 | 4 to 6 | +4.7 [+2.4, +7.0] | +6.9, +6.1, +1.1 | 3.1 | X better |
| UG4 minus RT K=4 | 1 to 3 | -0.1 [-0.8, +0.4] | +0.3, -0.6, -0.2 | 0.4 |  |
| RT K=8 minus RT K=4 | 4 to 6 | +3.8 [+2.3, +5.3] | +2.0, +6.7, +2.7 | 2.5 | X better |
| RT K=8 minus RT K=4 | 1 to 3 | +0.4 [+0.1, +0.9] | +0.4, +0.3, +0.6 | 0.1 |  |
| UP4 minus RT K=4 | 4 to 6 | -2.9 [-5.3, -0.5] | -3.8, +0.2, -5.0 | 2.7 | Y better on average, not consistent across seeds |
| UP4 minus RT K=4 | 1 to 3 | -0.5 [-1.2, +0.1] | -0.3, -0.8, -0.3 | 0.3 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.9 | 59.1 |
| S1 | 20261020 | 98.3 | 62.1 |
| S1 | 20261021 | 98.1 | 60.2 |
| RT K=4 | 20261019 | 99.1 | 67.2 |
| RT K=4 | 20261020 | 99.2 | 65.3 |
| RT K=4 | 20261021 | 98.9 | 64.0 |
| RT K=8 | 20261019 | 99.6 | 69.2 |
| RT K=8 | 20261020 | 99.6 | 72.0 |
| RT K=8 | 20261021 | 99.4 | 66.7 |
| UG4 | 20261019 | 99.4 | 74.1 |
| UG4 | 20261020 | 98.7 | 71.4 |
| UG4 | 20261021 | 98.7 | 65.1 |
| UP4 | 20261019 | 98.8 | 63.4 |
| UP4 | 20261020 | 98.4 | 65.6 |
| UP4 | 20261021 | 98.6 | 59.0 |

UP4 has four rank-4 adapter banks, the same adapter parameter count as the rank-16 shared adapter of RT; UG4 has four rank-16 banks. RT, UG4 and UP4 are trained and evaluated at four applications (RT also at eight).
