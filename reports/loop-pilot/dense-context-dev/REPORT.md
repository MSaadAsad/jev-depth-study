# Dense-distractor check, dev-context split (L4, LR 3e-4)

Pre-specified cell: depth 4 with 24 off-path premises (untrained depth, no endpoint cue). Claims use 95% paired graph-cluster bootstrap intervals pooled over seeds 20261019, 20261020, 20261021, with the decision table. Other cells are secondary with pointwise 95% intervals.

| Claim (depth 4, 24 off-path) | Pooled (pp) [95%] | Per seed (pp) | Verdict |
|---|---:|---|---|
| RT K=4 minus S1 | +11.7 [+8.2, +15.3] | +10.0, +13.5, +11.5 | X better |

## Secondary: every depth by dose cell (pooled pp, pointwise 95%)

| Comparison | Depth | 0 off-path | 4 off-path | 12 off-path | 24 off-path |
|---|---:|---:|---:|---:|---:|
| RT K=4 minus S1 | 1 | +0.0 [+0.0, +0.0] | +0.2 [-0.8, +1.3] | -0.3 [-1.0, +0.3] | +0.0 [+0.0, +0.0] |
| RT K=4 minus S1 | 2 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.3 [+0.0, +1.0] |
| RT K=4 minus S1 | 3 | -0.2 [-1.0, +0.5] | +0.2 [-0.3, +0.8] | +0.5 [-0.2, +1.5] | +3.2 [+1.0, +5.5] |
| RT K=4 minus S1 | 4 | +0.0 [-1.5, +1.5] | +0.0 [-1.0, +1.0] | +2.0 [+0.0, +4.2] | +11.7 [+8.2, +15.3] |

## Seed-averaged accuracy (%) and endpoint-cue availability

| Depth | Off-path | Questions | Cue available | S1 | RT K=4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 200 | 100% | 100.0 | 100.0 |
| 1 | 4 | 200 | 98% | 99.0 | 99.2 |
| 1 | 12 | 200 | 78% | 99.8 | 99.5 |
| 1 | 24 | 200 | 0% | 99.8 | 99.8 |
| 2 | 0 | 200 | 100% | 100.0 | 100.0 |
| 2 | 4 | 200 | 98% | 100.0 | 100.0 |
| 2 | 12 | 200 | 76% | 100.0 | 100.0 |
| 2 | 24 | 200 | 0% | 99.7 | 100.0 |
| 3 | 0 | 200 | 100% | 99.7 | 99.5 |
| 3 | 4 | 200 | 98% | 99.7 | 99.8 |
| 3 | 12 | 200 | 70% | 99.2 | 99.7 |
| 3 | 24 | 200 | 0% | 93.0 | 96.2 |
| 4 | 0 | 200 | 100% | 97.5 | 97.5 |
| 4 | 4 | 200 | 98% | 98.7 | 98.7 |
| 4 | 12 | 200 | 79% | 94.8 | 96.8 |
| 4 | 24 | 200 | 0% | 73.3 | 85.0 |

Cells with the endpoint cue available are context diagnostics, not composition measurements. Depths 1 to 3 were trained depths; depth 4 was not.
