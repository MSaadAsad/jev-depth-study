# Loop pilot development results

Learning rates are selected using depths 1 to 3 only. No final-test file is read.

| Region | S1 LR | R2 LR | Learnability gate | R2 minus S1, depths 1..3 (pp) | Depths 4..6 (pp) |
|---|---:|---:|---|---:|---:|
| L1 | 0.0003 | 0.0003 | passed | -0.8 [-2.3, +0.7] | -2.8 [-6.5, +0.8] |
| L4 | 0.0003 | 0.0003 | passed | +0.3 [-0.7, +1.3] | -3.2 [-7.0, +0.7] |

Intervals are pointwise graph-cluster bootstrap intervals conditional on these checkpoints. Depth-specific gains do not identify a retrieval or composition mechanism. Between-seed variability and compute-matched controls remain separate comparisons.
