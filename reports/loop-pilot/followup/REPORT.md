# Loop follow-up development results

Learning rates are selected using depths 1 to 3 only. No final-test file is read.

| Region | S1 LR | RG LR | Learnability gate | RG minus S1, depths 1..3 (pp) | Depths 4..6 (pp) | RG gate mean / max abs |
|---|---:|---:|---|---:|---:|---:|
| L1 | 0.0003 | 0.0003 | passed | -2.2 [-4.0, -0.3] | -1.0 [-4.7, +2.8] | 0.0716 / 0.323 |
| L4 | 0.0003 | 0.0003 | passed | -0.3 [-1.8, +1.0] | +0.8 [-2.8, +4.5] | 0.0875 / 0.404 |

Intervals are pointwise graph-cluster bootstrap intervals conditional on these checkpoints. Depth-specific gains do not identify a retrieval or composition mechanism. Between-seed variability and compute-matched controls remain separate comparisons.
