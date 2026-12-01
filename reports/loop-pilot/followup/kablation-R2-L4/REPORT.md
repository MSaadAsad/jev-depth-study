# Loop application-count ablation (dev split)

Each row evaluates the same checkpoint with K applications of the looped region.

Checkpoint sha256: 32cb0a99bec08c7a618754dd9b39798868bedf7ec4d7f7566305fa4f69c5d062

Training: region L4, applications 2, learning_rate 0.0003, gate_learning_rate None.

| K | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) | K minus K=2, depths 1..3 (pp) | K minus K=2, depths 4..6 (pp) |
|---:|---:|---:|---:|---:|
| 1 | 97.8 | 60.3 | +0.0 [+0.0, +0.0] | +0.3 [+0.0, +0.8] |
| 2 | 97.8 | 60.0 | 0.0 (reference) | 0.0 (reference) |
| 4 | 97.8 | 60.3 | +0.0 [+0.0, +0.0] | +0.3 [+0.0, +0.8] |

Intervals are pointwise graph-cluster bootstrap intervals conditional on this checkpoint. Changing K alters the computation applied at test time and does not identify a mechanism.
