# Scale replication on alibiserikbay/JevK5-2B: pre-registered claims (final split)

Revision `7922d1f55df137b72ef763fced56fd09efc5e99d`. Seeds: 20261019, 20261020, 20261021. Learning rates selected on seed 20261019 (dev NLL, depths 1 to 3): S1 0.0003, RT4 0.0003, UG4 0.0003.

## Accuracy (seed mean, %)

| Arm | Depths 1 to 3 | Depths 4 to 6 |
|---|---:|---:|
| B0 (untrained) | 55.1 | 49.1 |
| S1 | 80.8 | 49.8 |
| RT K=4 | 87.1 | 56.0 |
| RT K=8 | 87.7 | 58.3 |
| UG4 | 72.6 | 50.5 |

## Claims (depths 4 to 6, 98.33% intervals, Bonferroni over three)

| Claim | Pooled (pp) [98.33%] | Per seed (pp) | Verdict |
|---|---:|---|---|
| C1 RT K=4 minus S1 | +6.3 [+3.6, +8.9] | +12.4, +2.6, +3.8 | X better |
| C2 UG4 minus S1 | +0.7 [-1.9, +3.3] | +1.6, -0.2, +0.8 | No detectable difference |
| C3 RT K=8 minus RT K=4 | +2.3 [+1.0, +3.5] | +3.3, +1.1, +2.3 | X better |

Intervals are conditional on these trained checkpoints; seed variation is shown by the per-seed estimates. The final split was opened once for this model, after training and learning-rate selection were complete.
