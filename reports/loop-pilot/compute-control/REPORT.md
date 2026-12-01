# Loop compute control and varied-K (dev split, L4, LR 3e-4)

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints. Verdicts follow the pre-specified decision table on depths 4 to 6.

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| RG K=4 minus UG4 | 4 to 6 | -4.1 [-6.4, -1.7] | -6.0, -3.2, -3.0 | 1.7 | Y better |
| RG K=4 minus UG4 | 1 to 3 | -0.2 [-0.8, +0.4] | -0.3, -0.2, -0.2 | 0.1 |  |
| UG4 minus S1 | 4 to 6 | +7.7 [+5.2, +10.4] | +8.7, +10.3, +4.2 | 3.2 | X better |
| UG4 minus S1 | 1 to 3 | +1.5 [+0.7, +2.4] | +1.7, +1.3, +1.5 | 0.2 |  |
| RK K=4 minus RG K=4 | 4 to 6 | -3.2 [-5.4, -0.9] | +0.5, -6.0, -4.0 | 3.3 | Y better on average, not consistent across seeds |
| RK K=4 minus RG K=4 | 1 to 3 | +0.1 [-0.4, +0.6] | +0.0, -0.8, +1.2 | 1.0 |  |
| RK K=8 minus RK K=4 | 4 to 6 | +1.4 [+0.2, +2.7] | +1.2, +2.2, +1.0 | 0.6 | X better |
| RK K=8 minus RK K=4 | 1 to 3 | +0.3 [+0.0, +0.7] | +0.3, +0.3, +0.3 | 0.0 |  |
| RG K=8 minus RG K=4 | 4 to 6 | +2.3 [+1.0, +3.7] | +1.3, +3.2, +2.5 | 0.9 | X better |
| RG K=8 minus RG K=4 | 1 to 3 | +0.3 [-0.1, +0.7] | +0.0, +0.5, +0.3 | 0.3 |  |
| RK K=4 minus S1 | 4 to 6 | +0.5 [-1.9, +2.8] | +3.2, +1.2, -2.8 | 3.1 | No detectable difference |
| RK K=4 minus S1 | 1 to 3 | +1.4 [+0.6, +2.2] | +1.3, +0.3, +2.5 | 1.1 |  |
| RK K=2 minus S1 | 4 to 6 | -0.8 [-3.2, +1.6] | +1.3, -0.7, -3.0 | 2.2 | No detectable difference |
| RK K=2 minus S1 | 1 to 3 | +0.9 [+0.2, +1.8] | +1.0, -0.2, +2.0 | 1.1 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.5 | 62.2 |
| S1 | 20261020 | 98.2 | 63.0 |
| S1 | 20261021 | 96.8 | 64.5 |
| RG K=4 | 20261019 | 98.8 | 64.8 |
| RG K=4 | 20261020 | 99.3 | 70.2 |
| RG K=4 | 20261021 | 98.2 | 65.7 |
| RG K=8 | 20261019 | 98.8 | 66.2 |
| RG K=8 | 20261020 | 99.8 | 73.3 |
| RG K=8 | 20261021 | 98.5 | 68.2 |
| UG4 | 20261019 | 99.2 | 70.8 |
| UG4 | 20261020 | 99.5 | 73.3 |
| UG4 | 20261021 | 98.3 | 68.7 |
| RK K=2 | 20261019 | 98.5 | 63.5 |
| RK K=2 | 20261020 | 98.0 | 62.3 |
| RK K=2 | 20261021 | 98.8 | 61.5 |
| RK K=4 | 20261019 | 98.8 | 65.3 |
| RK K=4 | 20261020 | 98.5 | 64.2 |
| RK K=4 | 20261021 | 99.3 | 61.7 |
| RK K=8 | 20261019 | 99.2 | 66.5 |
| RK K=8 | 20261020 | 98.8 | 66.3 |
| RK K=8 | 20261021 | 99.7 | 62.7 |

UG4 has four times the adapter parameters and about twice RG's training compute. All comparisons are secondary and uncorrected for multiplicity. Final test not read.
