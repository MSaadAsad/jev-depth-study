# Deduction task: pre-registered claims (final split)

Dataset: standard (settings {"chain_len": 12, "distractors": 0, "seeds": {"dev": 2026120202, "final": 2026120203, "train": 2026120201}, "sizes": {"dev": 200, "final": 300, "train": 1000}}).

Gate inputs (dev, pooled accuracy %, depths 1 to 3 / depths 4 to 6):

- B0 on the standard data: 54.2 / 51.8
- Selected S1, seed 20261019: 99.5 / 83.3

Model `alibiserikbay/JevK5`, revision `c4f7fdb3aeab5582336406e78d3bef11bf98833d`. Final split hash `ededfd6ed7c9089953d2cddae6c4429a076e808fa8e919f27e1162cb038332ce`. Seeds: 20261019, 20261020, 20261021. Learning rates selected on seed 20261019 (dev NLL, depths 1 to 3): S1 0.0003, RT4 0.0003, UG4 0.0003.

## Accuracy (seed mean, %)

| Arm | Depths 1 to 3 | Depths 4 to 6 |
|---|---:|---:|
| B0 (untrained) | 53.6 | 49.4 |
| S1 | 97.5 | 69.1 |
| RT K=4 | 99.2 | 80.0 |
| RT K=8 | 99.6 | 85.0 |
| UG4 | 99.2 | 80.3 |

## Claims (depths 4 to 6, 98.33% intervals, Bonferroni over three)

| Claim | Pooled (pp) [98.33%] | Per seed (pp) | Verdict |
|---|---:|---|---|
| D1 RT K=4 minus S1 | +10.9 [+8.6, +13.3] | +4.3, +17.6, +10.8 | X better |
| D2 UG4 minus S1 | +11.1 [+8.8, +13.5] | +11.9, +18.6, +3.0 | X better |
| D3 RT K=8 minus RT K=4 | +4.9 [+3.6, +6.3] | +5.1, +2.1, +7.6 | X better |

Intervals are conditional on these trained checkpoints; seed variation is shown by the per-seed estimates. The final split was opened once, after training and learning-rate selection were complete.

## Region check (secondary, dev, RT K=4, seed 20261019, depths 4 to 6)

Accuracy (%): L4 89.0, H2 87.8, H4 86.3.

| Comparison | Pooled (pp) [95%] | Verdict |
|---|---:|---|
| H2 minus L4 | -1.2 [-4.5, +2.0] | No detectable difference |
| H4 minus L4 | -2.7 [-5.7, +0.3] | No detectable difference |

Blocks 9 to 12 (L4) carry the claims; this check is reported as found and does not move them.

## Answer readout (secondary, dev)

Out-of-fold probe accuracy at depths 1 to 3 / depths 4 to 6 (%).

| Readout | Checkpoint | First readable block | At first readable block | Block 12 | Block 16 |
|---|---|---:|---|---|---|
| deduction-B0 | untrained | none | none | 49.8 / 49.2 | 49.2 / 47.7 |
| deduction-S1 | seed 20261019, LR 0.0003 | 18 | 98.7 / 61.2 | 47.2 / 48.8 | 50.0 / 53.0 |
| comparison-B0 | untrained | none | none | 47.5 / 49.3 | 55.2 / 48.5 |
| comparison-S1 | seed 20261019, LR 0.0003 | 16 | 89.2 / 55.3 | 48.2 / 48.7 | 89.2 / 55.3 |
