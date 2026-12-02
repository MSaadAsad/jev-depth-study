# Loop retrofit on base Qwen3.5-4B (dev split, L4, LR 3e-4)

Qwen: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. JevK5: `alibiserikbay/JevK5@c4f7fdb3aeab5582336406e78d3bef11bf98833d`. Seeds: 20261019, 20261020, 20261021. Both models were trained and evaluated on the identical prepared questions (same dev and training files, same batch order per seed). Pooled estimates use seed-averaged per-question correctness; verdicts follow the pre-specified decision table on depths 4 to 6.

## Qwen comparisons

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| Qwen RT K=4 minus Qwen S1 | 4 to 6 | +6.3 [+3.8, +8.7] | +7.0, +5.3, +6.5 | 0.9 | X better |
| Qwen RT K=4 minus Qwen S1 | 1 to 3 | +1.4 [+0.6, +2.3] | +1.0, +2.0, +1.2 | 0.5 |  |
| Qwen UG4 minus Qwen S1 | 4 to 6 | +4.4 [+1.9, +6.9] | +4.7, +0.8, +7.8 | 3.5 | X better |
| Qwen UG4 minus Qwen S1 | 1 to 3 | +1.5 [+0.7, +2.3] | +2.3, +1.7, +0.5 | 0.9 |  |
| Qwen RT K=8 minus Qwen RT K=4 | 4 to 6 | +1.7 [+0.4, +3.0] | +1.8, +1.7, +1.5 | 0.2 | X better |
| Qwen RT K=8 minus Qwen RT K=4 | 1 to 3 | +0.5 [+0.1, +1.0] | +1.0, +0.3, +0.2 | 0.4 |  |

## Difference of differences

Does the loop gain over the one-pass fine-tune depend on the base model? Positive values mean a larger RT K=4 gain on Qwen than on JevK5. Verdict: X = Qwen gain larger, Y = JevK5 gain larger.

| Contrast | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |
|---|---|---:|---|---:|---|
| (Qwen RT K=4 minus Qwen S1) minus (JevK5 RT K=4 minus JevK5 S1) | 4 to 6 | +1.0 [-2.4, +4.4] | +2.0, -2.2, +3.2 | 2.8 | No detectable difference |
| Qwen RT K=4 minus Qwen S1 | 4 to 6 | +6.3 [+3.8, +8.7] | +7.0, +5.3, +6.5 | 0.9 |  |
| JevK5 RT K=4 minus JevK5 S1 | 4 to 6 | +5.3 [+2.8, +7.7] | +5.0, +7.5, +3.3 | 2.1 |  |
| (Qwen RT K=4 minus Qwen S1) minus (JevK5 RT K=4 minus JevK5 S1) | 1 to 3 | +0.0 [-1.2, +1.1] | -0.7, +1.3, -0.7 | 1.2 |  |
| Qwen RT K=4 minus Qwen S1 | 1 to 3 | +1.4 [+0.6, +2.3] | +1.0, +2.0, +1.2 | 0.5 |  |
| JevK5 RT K=4 minus JevK5 S1 | 1 to 3 | +1.4 [+0.7, +2.2] | +1.7, +0.7, +1.8 | 0.6 |  |

## Accuracy by model (mean over seeds, question-weighted)

| Arm | JevK5 depths 1 to 3 (%) | JevK5 depths 4 to 6 (%) | Qwen depths 1 to 3 (%) | Qwen depths 4 to 6 (%) |
|---|---:|---:|---:|---:|
| B0 (untrained) | 60.3 | 53.5 | 57.3 | 52.3 |
| S1 | 97.5 | 63.2 | 96.8 | 59.0 |
| RT K=4 | 98.9 | 68.5 | 98.2 | 65.3 |
| RT K=8 | 98.7 | 70.3 | 98.7 | 66.9 |
| UG4 | 99.0 | 70.9 | 98.3 | 63.4 |

| Model | Arm | Seed | Accuracy depths 1 to 3 (%) | Accuracy depths 4 to 6 (%) |
|---|---|---|---:|---:|
| Qwen | S1 | 20261019 | 97.0 | 60.0 |
| Qwen | S1 | 20261020 | 96.2 | 59.2 |
| Qwen | S1 | 20261021 | 97.3 | 57.8 |
| Qwen | RT K=4 | 20261019 | 98.0 | 67.0 |
| Qwen | RT K=4 | 20261020 | 98.2 | 64.5 |
| Qwen | RT K=4 | 20261021 | 98.5 | 64.3 |
| Qwen | RT K=8 | 20261019 | 99.0 | 68.8 |
| Qwen | RT K=8 | 20261020 | 98.5 | 66.2 |
| Qwen | RT K=8 | 20261021 | 98.7 | 65.8 |
| Qwen | UG4 | 20261019 | 99.3 | 64.7 |
| Qwen | UG4 | 20261020 | 97.8 | 60.0 |
| Qwen | UG4 | 20261021 | 97.8 | 65.7 |
| JevK5 | S1 | 20261019 | 97.5 | 62.2 |
| JevK5 | S1 | 20261020 | 98.2 | 63.0 |
| JevK5 | S1 | 20261021 | 96.8 | 64.5 |
| JevK5 | RT K=4 | 20261019 | 99.2 | 67.2 |
| JevK5 | RT K=4 | 20261020 | 98.8 | 70.5 |
| JevK5 | RT K=4 | 20261021 | 98.7 | 67.8 |
| JevK5 | RT K=8 | 20261019 | 99.2 | 70.3 |
| JevK5 | RT K=8 | 20261020 | 98.8 | 71.8 |
| JevK5 | RT K=8 | 20261021 | 98.2 | 68.8 |
| JevK5 | UG4 | 20261019 | 99.2 | 70.8 |
| JevK5 | UG4 | 20261020 | 99.5 | 73.3 |
| JevK5 | UG4 | 20261021 | 98.3 | 68.7 |

All comparisons are secondary and uncorrected for multiplicity. Intervals are paired graph-cluster bootstrap 95% intervals conditional on these trained checkpoints; seed variability is shown separately by the per-seed estimates. Per-seed differences of differences pair the two models' runs that share a training seed (and therefore the same batch order). The learning rate (3e-4) and gate learning rate (1e-2) were selected on JevK5 and reused unchanged for Qwen. UG4 has four times the adapter parameters of RT. Final test not read.

## Learning-rate check on Qwen

Each arm was also trained at 1e-4 on seed 20261019 and compared with 3e-4 by select_lr.py (lowest macro dev NLL at depths 1 to 3, ties to the lower rate). The rule selected 3e-4 for S1, RT4 and UG4, so the rate carried over from JevK5 is also the rate the rule picks on Qwen.
