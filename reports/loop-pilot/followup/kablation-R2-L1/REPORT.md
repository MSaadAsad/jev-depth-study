# Loop application-count ablation (dev split)

Each row evaluates the same checkpoint with K applications of the looped region.

Checkpoint sha256: e5e55d322baf63e49a6af5856bc466549540676df11bb052ce3072373bb226f4

Training: region L1, applications 2, learning_rate 0.0003, gate_learning_rate None.

| K | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) | K minus K=2, depths 1..3 (pp) | K minus K=2, depths 4..6 (pp) |
|---:|---:|---:|---:|---:|
| 1 | 94.5 | 55.2 | +0.0 [+0.0, +0.0] | -0.2 [-0.7, +0.3] |
| 2 | 94.5 | 55.3 | 0.0 (reference) | 0.0 (reference) |
| 4 | 94.5 | 55.5 | +0.0 [+0.0, +0.0] | +0.2 [-0.5, +0.8] |

Intervals are pointwise graph-cluster bootstrap intervals conditional on this checkpoint. Changing K alters the computation applied at test time and does not identify a mechanism.
