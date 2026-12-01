# Shared loop at more test-time applications (dev split, RT trained at K=4, L4, LR 3e-4)

Seeds: 20261019, 20261020, 20261021. Secondary comparisons, pooled over seeds, pointwise 95% paired graph-cluster bootstrap intervals. Timing is measured on one A100 at microbatch 16 and describes this workload only.

| K | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Depth 5 | Depth 6 | Depths 1 to 3 | Depths 4 to 6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.2 | 99.2 | 93.5 | 76.7 | 59.2 | 54.2 | 97.3 | 63.3 |
| 2 | 99.5 | 99.5 | 95.3 | 80.5 | 59.5 | 54.5 | 98.1 | 64.8 |
| 4 | 99.8 | 100.0 | 96.8 | 83.8 | 65.5 | 56.2 | 98.9 | 68.5 |
| 8 | 99.5 | 100.0 | 96.7 | 87.0 | 66.5 | 57.5 | 98.7 | 70.3 |
| 12 | 99.3 | 99.3 | 96.3 | 83.8 | 65.8 | 56.8 | 98.3 | 68.8 |
| 16 | 80.7 | 82.3 | 77.2 | 65.8 | 51.3 | 49.5 | 80.1 | 55.6 |

| Comparison | Depths 4 to 6 (pp) [95%] | Per seed | Depths 1 to 3 (pp) [95%] |
|---|---:|---|---:|
| K=1 minus K=4 | -5.2 [-6.9, -3.5] | -4.2, -8.0, -3.3 | -1.6 [-2.3, -1.0] |
| K=2 minus K=4 | -3.7 [-5.0, -2.3] | -3.2, -6.2, -1.7 | -0.8 [-1.2, -0.4] |
| K=8 minus K=4 | +1.8 [+0.3, +3.4] | +3.2, +1.3, +1.0 | -0.2 [-0.6, +0.2] |
| K=12 minus K=4 | +0.3 [-1.8, +2.4] | +3.0, -2.0, +0.0 | -0.6 [-1.2, +0.0] |
| K=16 minus K=4 | -12.9 [-16.0, -9.8] | -6.5, -20.8, -11.5 | -18.8 [-20.7, -17.0] |

| Configuration | Seconds per question (mean over seeds) | Peak allocated memory (GB) |
|---|---:|---:|
| RT K=1 | 0.0177 | 9.3 |
| RT K=2 | 0.0203 | 9.3 |
| RT K=4 | 0.0256 | 9.3 |
| RT K=8 | 0.0362 | 9.3 |
| RT K=12 | 0.0468 | 9.3 |
| RT K=16 | 0.0574 | 9.3 |
| S1 | 0.0178 | 9.3 |
| UG4 | 0.0256 | 9.3 |
