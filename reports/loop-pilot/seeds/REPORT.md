# RG-L4 seed replication (dev split, LR 3e-4)

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints.

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) |
|---|---|---:|---|---:|
| RG K=4 minus RG K=2 | 4..6 | +3.1 [+1.9, +4.3] | +1.8, +5.7, +1.8 | 2.2 |
| RG K=4 minus RG K=2 | 1..3 | +1.1 [+0.6, +1.7] | +1.7, +1.2, +0.5 | 0.6 |
| RG K=4 minus S1 | 4..6 | +3.7 [+1.3, +6.0] | +2.7, +7.2, +1.2 | 3.1 |
| RG K=4 minus S1 | 1..3 | +1.3 [+0.6, +2.1] | +1.3, +1.2, +1.3 | 0.1 |
| RG K=2 minus S1 | 4..6 | +0.6 [-1.8, +2.9] | +0.8, +1.5, -0.7 | 1.1 |
| RG K=2 minus S1 | 1..3 | +0.2 [-0.6, +0.9] | -0.3, +0.0, +0.8 | 0.6 |

| Arm | Seed | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) |
|---|---|---:|---:|
| S1 | 20261019 | 97.5 | 62.2 |
| S1 | 20261020 | 98.2 | 63.0 |
| S1 | 20261021 | 96.8 | 64.5 |
| RG K=2 | 20261019 | 97.2 | 63.0 |
| RG K=2 | 20261020 | 98.2 | 64.5 |
| RG K=2 | 20261021 | 97.7 | 63.8 |
| RG K=4 | 20261019 | 98.8 | 64.8 |
| RG K=4 | 20261020 | 99.3 | 70.2 |
| RG K=4 | 20261021 | 98.2 | 65.7 |

Pre-specified rule (K=4 minus K=2 on depths 4..6 positive in every seed and pooled interval above zero): met.
Secondary and uncorrected for multiple comparisons. Final test not read.
