# Loop application-count ablation (dev split)

Each row evaluates the same checkpoint with K applications of the looped region.

Checkpoint sha256: 00c0b548ca3a953d8953032591d16e38879debc29853c528a6a2abacf4d08526

Training: region L1, applications 2, learning_rate 0.0003, gate_learning_rate 0.01.

| K | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) | K minus K=2, depths 1..3 (pp) | K minus K=2, depths 4..6 (pp) |
|---:|---:|---:|---:|---:|
| 1 | 92.7 | 59.0 | +0.3 [-0.3, +1.0] | -0.8 [-2.2, +0.5] |
| 2 | 92.3 | 59.8 | 0.0 (reference) | 0.0 (reference) |
| 4 | 93.0 | 57.3 | +0.7 [+0.2, +1.3] | -2.5 [-4.3, -0.7] |

Intervals are pointwise graph-cluster bootstrap intervals conditional on this checkpoint. Changing K alters the computation applied at test time and does not identify a mechanism.
