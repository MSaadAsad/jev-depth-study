# Region alignment control: X4 versus L4 (dev split, RT4, LR 3e-4, secondary)

Seeds: 20261019, 20261020, 20261021. Pooled estimates use seed-averaged per-question correctness; intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints. Verdicts follow the pre-specified decision table on depths 4 to 6.

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| RT4-X4 K=4 minus RT4-L4 K=4 | 4 to 6 | -4.3 [-7.3, -1.3] | -5.8, -4.3, -2.8 | 1.5 | Y better |
| RT4-X4 K=4 minus RT4-L4 K=4 | 1 to 3 | -1.5 [-2.4, -0.6] | -1.7, -1.8, -1.0 | 0.4 |  |
| RT4-X4 K=8 minus RT4-L4 K=8 | 4 to 6 | -6.4 [-9.4, -3.6] | -8.8, -6.5, -4.0 | 2.4 | Y better |
| RT4-X4 K=8 minus RT4-L4 K=8 | 1 to 3 | -1.5 [-2.6, -0.5] | -1.8, -2.2, -0.5 | 0.9 |  |

| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |
|---|---|---:|---:|
| RT4-L4 K=4 | 20261019 | 99.2 | 67.2 |
| RT4-L4 K=4 | 20261020 | 98.8 | 70.5 |
| RT4-L4 K=4 | 20261021 | 98.7 | 67.8 |
| RT4-L4 K=8 | 20261019 | 99.2 | 70.3 |
| RT4-L4 K=8 | 20261020 | 98.8 | 71.8 |
| RT4-L4 K=8 | 20261021 | 98.2 | 68.8 |
| RT4-X4 K=4 | 20261019 | 97.5 | 61.3 |
| RT4-X4 K=4 | 20261020 | 97.0 | 66.2 |
| RT4-X4 K=4 | 20261021 | 97.7 | 65.0 |
| RT4-X4 K=8 | 20261019 | 97.3 | 61.5 |
| RT4-X4 K=8 | 20261020 | 96.7 | 65.3 |
| RT4-X4 K=8 | 20261021 | 97.7 | 64.8 |

Source digests: L4 db057e7004205a1726e8f59a50572a8b7e862b2c773c2ed5fcbd723131812b1d; X4 87f51ed1b8d6a5cea7f7d6a3f291be867ecd0e1a93e0c4838497c778a76a19f4.

Secondary and uncorrected for multiplicity. X4 and L4 contain the same block types (three Gated DeltaNet, one full attention); X4 straddles two hybrid units. L4 checkpoints were trained by an earlier source tree. Final test not read.
