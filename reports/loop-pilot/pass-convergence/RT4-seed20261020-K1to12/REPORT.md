# Pass-convergence report (dev split)

Checkpoint sha256: 72c30847e44b212791d0fecd0a19d57435ba1073da7b7c5f8c59e30014cf3560

Accuracy (%) of one checkpoint evaluated with K applications of the looped region. Each column is a separate evaluation of the same dev questions.

| Depth | n | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 99.5 |
| 2 | 200 | 99.0 | 99.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 |
| 3 | 200 | 94.5 | 95.5 | 96.5 | 96.5 | 97.0 | 97.0 | 97.0 | 97.0 | 96.0 |
| 4 | 200 | 77.5 | 80.5 | 84.0 | 85.0 | 86.5 | 88.0 | 88.5 | 90.0 | 84.5 |
| 5 | 200 | 56.5 | 58.5 | 63.5 | 67.0 | 67.0 | 67.0 | 66.5 | 65.5 | 64.0 |
| 6 | 200 | 53.5 | 54.0 | 58.0 | 59.5 | 61.0 | 63.0 | 59.5 | 60.0 | 57.0 |
| trained |  | 97.7 | 98.2 | 98.8 | 98.8 | 99.0 | 99.0 | 99.0 | 98.8 | 98.3 |
| extrapolation |  | 62.5 | 64.3 | 68.5 | 70.5 | 71.5 | 72.7 | 71.5 | 71.8 | 68.5 |

## First K at which a question becomes and stays correct

For each question, the smallest evaluated K such that it is correct at that K and at every larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K values were evaluated, so gaps (for example 9 to 11) are not observed.

| Depth | first K=1 | first K=2 | first K=3 | first K=4 | first K=5 | first K=6 | first K=7 | first K=8 | first K=12 | never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 197 (98%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 1 (0%) |
| 2 | 198 (99%) | 0 (0%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) |
| 3 | 184 (92%) | 3 (2%) | 2 (1%) | 1 (0%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 8 (4%) |
| 4 | 138 (69%) | 7 (4%) | 6 (3%) | 2 (1%) | 3 (2%) | 4 (2%) | 2 (1%) | 3 (2%) | 4 (2%) | 31 (16%) |
| 5 | 87 (44%) | 4 (2%) | 11 (6%) | 7 (4%) | 4 (2%) | 2 (1%) | 1 (0%) | 0 (0%) | 12 (6%) | 72 (36%) |
| 6 | 77 (38%) | 4 (2%) | 6 (3%) | 5 (2%) | 3 (2%) | 2 (1%) | 1 (0%) | 4 (2%) | 12 (6%) | 86 (43%) |

Changing K changes the test-time computation; this table describes when answers settle, not which mechanism produces them.
