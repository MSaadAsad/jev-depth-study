# Shared loop trained at four applications (dev split, L4, LR 3e-4)

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints. Verdicts follow the pre-specified decision table on depths 4 to 6.

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| RT K=4 minus UG4 | 4 to 6 | -2.4 [-4.8, -0.1] | -3.7, -2.8, -0.8 | 1.5 | Y better |
| RT K=4 minus UG4 | 1 to 3 | -0.1 [-0.8, +0.5] | +0.0, -0.7, +0.3 | 0.5 |  |
| RT K=4 minus RG K=4 | 4 to 6 | +1.6 [-0.7, +3.9] | +2.3, +0.3, +2.2 | 1.1 | No detectable difference |
| RT K=4 minus RG K=4 | 1 to 3 | +0.1 [-0.5, +0.7] | +0.3, -0.5, +0.5 | 0.5 |  |
| RT K=8 minus RT K=4 | 4 to 6 | +1.8 [+0.3, +3.4] | +3.2, +1.3, +1.0 | 1.2 | X better |
| RT K=8 minus RT K=4 | 1 to 3 | -0.2 [-0.6, +0.2] | +0.0, +0.0, -0.5 | 0.3 |  |
| RT K=4 minus S1 | 4 to 6 | +5.3 [+2.8, +7.7] | +5.0, +7.5, +3.3 | 2.1 | X better |
| RT K=4 minus S1 | 1 to 3 | +1.4 [+0.7, +2.2] | +1.7, +0.7, +1.8 | 0.6 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.5 | 62.2 |
| S1 | 20261020 | 98.2 | 63.0 |
| S1 | 20261021 | 96.8 | 64.5 |
| RG K=4 | 20261019 | 98.8 | 64.8 |
| RG K=4 | 20261020 | 99.3 | 70.2 |
| RG K=4 | 20261021 | 98.2 | 65.7 |
| UG4 | 20261019 | 99.2 | 70.8 |
| UG4 | 20261020 | 99.5 | 73.3 |
| UG4 | 20261021 | 98.3 | 68.7 |
| RT K=4 | 20261019 | 99.2 | 67.2 |
| RT K=4 | 20261020 | 98.8 | 70.5 |
| RT K=4 | 20261021 | 98.7 | 67.8 |
| RT K=8 | 20261019 | 99.2 | 70.3 |
| RT K=8 | 20261020 | 98.8 | 71.8 |
| RT K=8 | 20261021 | 98.2 | 68.8 |

RT and UG4 are both trained and evaluated at four applications; UG4 has four times the adapter parameters. RG was trained at two applications. All comparisons are secondary and uncorrected for multiplicity. Final test not read.
