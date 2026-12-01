# Longer chains: accuracy by depth and test-time K (dev-long, L4, LR 3e-4)

Seeds: 20261019, 20261020, 20261021. Accuracy is the seed mean, in percent.

## S1: accuracy by depth (%)

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.0 | 99.7 | 94.3 | 76.7 | 61.7 | 50.7 | 47.0 | 50.7 | 48.3 | 56.0 | 50.3 | 48.3 |

## RT4: accuracy by depth (%)

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98.0 | 100.0 | 93.7 | 77.0 | 57.3 | 49.0 | 48.0 | 50.7 | 48.3 | 53.3 | 50.0 | 50.0 |
| 2 | 98.3 | 100.0 | 96.0 | 78.7 | 59.0 | 48.7 | 50.7 | 51.3 | 47.3 | 56.0 | 52.0 | 49.7 |
| 4 | 98.3 | 100.0 | 97.7 | 82.7 | 65.3 | 51.3 | 51.7 | 50.0 | 47.0 | 56.7 | 50.7 | 52.0 |
| 8 | 98.7 | 99.7 | 98.3 | 83.7 | 67.7 | 56.0 | 55.7 | 49.7 | 49.3 | 55.7 | 50.7 | 49.7 |
| 12 | 98.3 | 98.7 | 97.3 | 75.3 | 65.7 | 52.7 | 55.0 | 48.3 | 48.0 | 54.3 | 50.3 | 48.7 |
| 16 | 76.7 | 80.0 | 73.0 | 58.7 | 55.0 | 50.0 | 50.3 | 52.0 | 43.3 | 55.0 | 46.0 | 47.3 |

## UG4: accuracy by depth (%)

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 99.3 | 100.0 | 99.0 | 86.3 | 71.0 | 58.3 | 50.7 | 51.0 | 47.0 | 59.0 | 50.7 | 50.3 |

## Pooled paired comparisons by depth band

| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict |
|---|---|---:|---|---:|---|
| RT K=1 minus S1 | 1 to 3 | -0.8 [-1.9, +0.3] | +0.3, +0.0, -2.7 | 1.6 | No detectable difference |
| RT K=1 minus S1 | 4 to 6 | -1.9 [-5.1, +1.3] | -4.0, +2.7, -4.3 | 3.9 | No detectable difference |
| RT K=1 minus S1 | 7 to 9 | +0.3 [-2.9, +3.6] | +0.7, -3.3, +3.7 | 3.5 | No detectable difference |
| RT K=1 minus S1 | 10 to 12 | -0.4 [-3.9, +3.0] | -1.0, +1.3, -1.7 | 1.6 | No detectable difference |
| RT K=2 minus S1 | 1 to 3 | +0.1 [-0.9, +1.1] | +1.3, +0.3, -1.3 | 1.3 | No detectable difference |
| RT K=2 minus S1 | 4 to 6 | -0.9 [-4.2, +2.3] | -3.0, +3.3, -3.0 | 3.7 | No detectable difference |
| RT K=2 minus S1 | 7 to 9 | +1.1 [-2.1, +4.3] | +1.3, -2.3, +4.3 | 3.3 | No detectable difference |
| RT K=2 minus S1 | 10 to 12 | +1.0 [-2.3, +4.3] | +1.7, +1.7, -0.3 | 1.2 | No detectable difference |
| RT K=4 minus S1 | 1 to 3 | +0.7 [-0.3, +1.8] | +1.7, +0.7, -0.3 | 1.0 | No detectable difference |
| RT K=4 minus S1 | 4 to 6 | +3.4 [-0.1, +6.9] | +0.7, +8.3, +1.3 | 4.2 | No detectable difference |
| RT K=4 minus S1 | 7 to 9 | +0.9 [-2.6, +4.3] | +1.0, -2.3, +4.0 | 3.2 | No detectable difference |
| RT K=4 minus S1 | 10 to 12 | +1.6 [-1.8, +4.9] | +2.0, +2.3, +0.3 | 1.1 | No detectable difference |
| RT K=8 minus S1 | 1 to 3 | +0.9 [-0.2, +2.1] | +2.3, +0.7, -0.3 | 1.3 | No detectable difference |
| RT K=8 minus S1 | 4 to 6 | +6.1 [+2.2, +9.9] | +3.7, +11.3, +3.3 | 4.5 | RT K=8 better |
| RT K=8 minus S1 | 7 to 9 | +2.9 [-1.1, +6.9] | +1.3, +1.3, +6.0 | 2.7 | No detectable difference |
| RT K=8 minus S1 | 10 to 12 | +0.4 [-3.2, +4.1] | +4.7, -1.0, -2.3 | 3.7 | No detectable difference |
| RT K=12 minus S1 | 1 to 3 | +0.1 [-1.2, +1.4] | +1.7, -1.3, +0.0 | 1.5 | No detectable difference |
| RT K=12 minus S1 | 4 to 6 | +1.6 [-2.4, +5.6] | -1.3, +6.0, +0.0 | 3.9 | No detectable difference |
| RT K=12 minus S1 | 7 to 9 | +1.8 [-2.3, +6.0] | -0.7, +0.3, +5.7 | 3.4 | No detectable difference |
| RT K=12 minus S1 | 10 to 12 | -0.4 [-4.8, +3.8] | +0.7, -1.7, -0.3 | 1.2 | No detectable difference |
| RT K=16 minus S1 | 1 to 3 | -21.4 [-24.3, -18.7] | -4.7, -47.0, -12.7 | 22.5 | S1 better |
| RT K=16 minus S1 | 4 to 6 | -8.4 [-13.1, -3.9] | -6.7, -10.3, -8.3 | 1.8 | S1 better |
| RT K=16 minus S1 | 7 to 9 | -0.1 [-4.6, +4.4] | -0.3, -2.3, +2.3 | 2.3 | No detectable difference |
| RT K=16 minus S1 | 10 to 12 | -2.1 [-7.0, +2.8] | +1.0, -6.7, -0.7 | 4.0 | No detectable difference |
| RT K=1 minus RT K=4 | 1 to 3 | -1.4 [-2.7, -0.4] | -1.3, -0.7, -2.3 | 0.8 | RT K=4 better |
| RT K=1 minus RT K=4 | 4 to 6 | -5.3 [-7.8, -2.9] | -4.7, -5.7, -5.7 | 0.6 | RT K=4 better |
| RT K=1 minus RT K=4 | 7 to 9 | -0.6 [-2.7, +1.6] | -0.3, -1.0, -0.3 | 0.4 | No detectable difference |
| RT K=1 minus RT K=4 | 10 to 12 | -2.0 [-4.3, +0.3] | -3.0, -1.0, -2.0 | 1.0 | No detectable difference |
| RT K=2 minus RT K=4 | 1 to 3 | -0.6 [-1.6, +0.2] | -0.3, -0.3, -1.0 | 0.4 | No detectable difference |
| RT K=2 minus RT K=4 | 4 to 6 | -4.3 [-6.4, -2.2] | -3.7, -5.0, -4.3 | 0.7 | RT K=4 better |
| RT K=2 minus RT K=4 | 7 to 9 | +0.2 [-1.3, +1.8] | +0.3, +0.0, +0.3 | 0.2 | No detectable difference |
| RT K=2 minus RT K=4 | 10 to 12 | -0.6 [-2.2, +1.1] | -0.3, -0.7, -0.7 | 0.2 | No detectable difference |
| RT K=8 minus RT K=4 | 1 to 3 | +0.2 [-0.6, +1.0] | +0.7, +0.0, +0.0 | 0.4 | No detectable difference |
| RT K=8 minus RT K=4 | 4 to 6 | +2.7 [+0.4, +4.9] | +3.0, +3.0, +2.0 | 0.6 | RT K=8 better |
| RT K=8 minus RT K=4 | 7 to 9 | +2.0 [-0.6, +4.7] | +0.3, +3.7, +2.0 | 1.7 | No detectable difference |
| RT K=8 minus RT K=4 | 10 to 12 | -1.1 [-3.1, +0.9] | +2.7, -3.3, -2.7 | 3.3 | No detectable difference |
| RT K=12 minus RT K=4 | 1 to 3 | -0.6 [-1.8, +0.7] | +0.0, -2.0, +0.3 | 1.3 | No detectable difference |
| RT K=12 minus RT K=4 | 4 to 6 | -1.9 [-4.8, +1.0] | -2.0, -2.3, -1.3 | 0.5 | No detectable difference |
| RT K=12 minus RT K=4 | 7 to 9 | +0.9 [-2.6, +4.3] | -1.7, +2.7, +1.7 | 2.3 | No detectable difference |
| RT K=12 minus RT K=4 | 10 to 12 | -2.0 [-5.2, +1.1] | -1.3, -4.0, -0.7 | 1.8 | No detectable difference |
| RT K=16 minus RT K=4 | 1 to 3 | -22.1 [-25.0, -19.3] | -6.3, -47.7, -12.3 | 22.3 | RT K=4 better |
| RT K=16 minus RT K=4 | 4 to 6 | -11.9 [-16.2, -7.6] | -7.3, -18.7, -9.7 | 6.0 | RT K=4 better |
| RT K=16 minus RT K=4 | 7 to 9 | -1.0 [-5.4, +3.4] | -1.3, +0.0, -1.7 | 0.9 | No detectable difference |
| RT K=16 minus RT K=4 | 10 to 12 | -3.7 [-8.0, +0.6] | -1.0, -9.0, -1.0 | 4.6 | No detectable difference |

## Prompt length effect: long minus pilot dev accuracy at the same depth and K (pp)

Same checkpoints, different graphs (48-entity versus 24-entity chains); descriptive, no interval.

| Arm | K | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | 1 to 3 | 4 to 6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RT | 1 | -1.2 | +0.8 | +0.2 | +0.3 | -1.8 | -5.2 | -0.1 | -2.2 |
| RT | 2 | -1.2 | +0.5 | +0.7 | -1.8 | -0.5 | -5.8 | +0.0 | -2.7 |
| RT | 4 | -1.5 | +0.0 | +0.8 | -1.2 | -0.2 | -4.8 | -0.2 | -2.1 |
| RT | 8 | -0.8 | -0.3 | +1.7 | -3.3 | +1.2 | -1.5 | +0.2 | -1.2 |
| RT | 12 | -1.0 | -0.7 | +1.0 | -8.5 | -0.2 | -4.2 | -0.2 | -4.3 |
| RT | 16 | -4.0 | -2.3 | -4.2 | -7.2 | +3.7 | +0.5 | -3.5 | -1.0 |

## Needed K (RT): smallest K within 1 pp of that depth's best K

| Depths | Needed K | Best K | Best accuracy (%) | Accuracy at needed K (%) |
|---|---:|---:|---:|---:|
| 1 | 1 | 8 | 98.7 | 98.0 |
| 2 | 1 | 1 | 100.0 | 100.0 |
| 3 | 4 | 8 | 98.3 | 97.7 |
| 4 | 4 | 8 | 83.7 | 82.7 |
| 5 | 8 | 8 | 67.7 | 67.7 |
| 6 | 8 | 8 | 56.0 | 56.0 |
| 7 | 8 | 8 | 55.7 | 55.7 |
| 8 | 2 | 16 | 52.0 | 51.3 |
| 9 | 1 | 8 | 49.3 | 48.3 |
| 10 | 2 | 4 | 56.7 | 56.0 |
| 11 | 2 | 2 | 52.0 | 52.0 |
| 12 | 4 | 4 | 52.0 | 52.0 |
| 1 to 3 | 2 | 8 | 98.9 | 98.1 |
| 4 to 6 | 8 | 8 | 69.1 | 69.1 |
| 7 to 9 | 8 | 8 | 51.6 | 51.6 |
| 10 to 12 | 2 | 4 | 53.1 | 52.6 |

Intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints, pooled over seeds, with seed SD reported separately. All comparisons are secondary and uncorrected for multiplicity. Each depth has only 100 questions per seed, so 1 percentage point is one question per seed: the needed K summary is descriptive and noisy. Within this split every prompt has the same number of premises, so changes across depth are not caused by prompt length; the effect of the longer prompt itself is the long minus pilot difference at matching depths, when pilot evaluations are given.
