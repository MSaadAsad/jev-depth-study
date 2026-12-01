# Stage 0: untrained repetition on the development split

Inference only, no gate and no training. B2 and B4 apply the region 2 and 4 times. 200 questions per depth (100 true, 100 false). Development split, not the sealed final test.

## Accuracy by depth (measured)

| Arm | d1 | d2 | d3 | d4 | d5 | d6 | d1-3 | d4-6 | s/example |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 69.5 | 58.5 | 53.0 | 57.5 | 53.0 | 50.0 | 60.3 | 53.5 | 1.44 |
| B2-L1 | 56.5 | 52.5 | 53.5 | 51.0 | 49.0 | 47.0 | 54.2 | 49.0 | 1.48 |
| B2-L4 | 69.0 | 57.5 | 51.0 | 55.5 | 50.5 | 52.5 | 59.2 | 52.8 | 1.76 |
| B4-L1 | 48.5 | 51.0 | 52.0 | 48.5 | 53.5 | 54.0 | 50.5 | 52.0 | 3.11 |
| B4-L4 | 59.0 | 50.5 | 49.0 | 54.0 | 50.5 | 49.5 | 52.8 | 51.3 | 2.36 |

## Paired difference from B0 (percentage points)

| Arm | Depths 1 to 3 | Depths 4 to 6 | One hop |
|---|---:|---:|---:|
| B2-L1 | -6.2 [-10.0, -2.2] | -4.5 [-8.3, -0.7] | -13.0 [-19.5, -6.5] |
| B2-L4 | -1.2 [-4.3, +2.0] | -0.7 [-3.7, +2.2] | -0.5 [-5.5, +4.5] |
| B4-L1 | -9.8 [-14.5, -5.0] | -1.5 [-6.0, +3.0] | -21.0 [-29.5, -12.5] |
| B4-L4 | -7.5 [-11.5, -3.2] | -2.2 [-6.3, +2.0] | -10.5 [-17.5, -3.5] |

Intervals: 10,000 paired graph-cluster bootstrap resamples within depth; pointwise 95%, not adjusted for the four comparisons.

Seconds per example are synchronized timings of this workload on this machine, with other processes running. They are not a general benchmark and do not estimate training cost.

Stage 0 measures how much plain repetition disrupts JevK5. It does not test a trained loop, and a null or negative result here does not predict the trained R2 result.
