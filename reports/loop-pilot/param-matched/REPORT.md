# Loop results, dev split (L4, LR 3e-4)

Development split. Secondary comparisons, 95% intervals, uncorrected for multiplicity.

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are 95% paired graph-cluster bootstrap intervals conditional on these checkpoints.

| Comparison | Depths | Pooled (pp) [95%] | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| UP4 minus RT K=4 | 4 to 6 | -2.8 [-5.2, -0.4] | +0.3, -3.8, -5.0 | 2.8 | Y better on average, not consistent across seeds |
| UP4 minus RT K=4 | 1 to 3 | -1.0 [-1.8, -0.2] | -1.3, -0.3, -1.3 | 0.6 |  |
| UG4 minus UP4 | 4 to 6 | +5.3 [+2.9, +7.7] | +3.3, +6.7, +5.8 | 1.7 | X better |
| UG4 minus UP4 | 1 to 3 | +1.1 [+0.4, +1.9] | +1.3, +1.0, +1.0 | 0.2 |  |
| UP4 minus S1 | 4 to 6 | +2.4 [-0.1, +5.0] | +5.3, +3.7, -1.7 | 3.7 | No detectable difference |
| UP4 minus S1 | 1 to 3 | +0.4 [-0.4, +1.2] | +0.3, +0.3, +0.5 | 0.1 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.5 | 62.2 |
| S1 | 20261020 | 98.2 | 63.0 |
| S1 | 20261021 | 96.8 | 64.5 |
| RT K=4 | 20261019 | 99.2 | 67.2 |
| RT K=4 | 20261020 | 98.8 | 70.5 |
| RT K=4 | 20261021 | 98.7 | 67.8 |
| UG4 | 20261019 | 99.2 | 70.8 |
| UG4 | 20261020 | 99.5 | 73.3 |
| UG4 | 20261021 | 98.3 | 68.7 |
| UP4 | 20261019 | 97.8 | 67.5 |
| UP4 | 20261020 | 98.5 | 66.7 |
| UP4 | 20261021 | 97.3 | 62.8 |

UP4 has four rank-4 adapter banks, the same adapter parameter count as the rank-16 shared adapter of RT; UG4 has four rank-16 banks. RT, UG4 and UP4 are trained and evaluated at four applications (RT also at eight).
