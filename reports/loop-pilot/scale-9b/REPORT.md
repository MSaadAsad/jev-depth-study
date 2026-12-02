# Scale replication on alibiserikbay/JevK5-9B: pre-registered claims (final split)

Revision `d6521a18a86999190e9d775c915af3d6d6772fc4`. Seeds: 20261019, 20261020, 20261021. Learning rates selected on seed 20261019 (dev NLL, depths 1 to 3): S1 0.0003, RT4 0.0003, UG4 0.0003.

## Accuracy (seed mean, %)

| Arm | Depths 1 to 3 | Depths 4 to 6 |
|---|---:|---:|
| B0 (untrained) | 63.2 | 51.0 |
| S1 | 97.9 | 61.0 |
| RT K=4 | 98.6 | 64.8 |
| RT K=8 | 99.1 | 67.2 |
| UG4 | 99.3 | 67.8 |

## Claims (depths 4 to 6, 98.33% intervals, Bonferroni over three)

| Claim | Pooled (pp) [98.33%] | Per seed (pp) | Verdict |
|---|---:|---|---|
| C1 RT K=4 minus S1 | +3.7 [+1.5, +5.9] | +5.8, +2.6, +2.9 | X better |
| C2 UG4 minus S1 | +6.8 [+4.5, +9.1] | +5.3, +6.2, +8.8 | X better |
| C3 RT K=8 minus RT K=4 | +2.4 [+1.1, +3.8] | +3.6, +0.8, +3.0 | X better |

Intervals are conditional on these trained checkpoints; seed variation is shown by the per-seed estimates. The final split was opened once for this model, after training and learning-rate selection were complete.
