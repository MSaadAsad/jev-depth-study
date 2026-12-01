# Loop application-count ablation (dev split)

Each row evaluates the same checkpoint with K applications of the looped region.

Checkpoint sha256: e8da8fd3416f2fab2d024868700137b83cdfd4a6f47f1c697e60ffc5703988cb

Training: region L4, applications 2, learning_rate 0.0003, gate_learning_rate 0.01.

| K | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) | K minus K=2, depths 1..3 (pp) | K minus K=2, depths 4..6 (pp) |
|---:|---:|---:|---:|---:|
| 1 | 96.3 | 62.5 | -0.8 [-1.7, -0.2] | -0.5 [-1.7, +0.7] |
| 2 | 97.2 | 63.0 | 0.0 (reference) | 0.0 (reference) |
| 4 | 98.8 | 64.8 | +1.7 [+0.7, +2.8] | +1.8 [+0.2, +3.7] |

Intervals are pointwise graph-cluster bootstrap intervals conditional on this checkpoint. Changing K alters the computation applied at test time and does not identify a mechanism.
