# Pass-convergence report (dev split)

Checkpoint sha256: 72c30847e44b212791d0fecd0a19d57435ba1073da7b7c5f8c59e30014cf3560

Accuracy (%) of one checkpoint evaluated with K applications of the looped region. Each column is a separate evaluation of the same dev questions.

| Depth | n | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=12 | K=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 99.5 | 56.5 |
| 2 | 200 | 99.0 | 99.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 59.5 |
| 3 | 200 | 94.5 | 95.5 | 96.5 | 96.5 | 97.0 | 97.0 | 97.0 | 97.0 | 96.0 | 59.5 |
| 4 | 200 | 77.5 | 80.5 | 84.0 | 85.0 | 86.5 | 88.0 | 88.5 | 90.0 | 84.5 | 61.5 |
| 5 | 200 | 56.5 | 58.5 | 63.5 | 67.0 | 67.0 | 67.0 | 66.5 | 65.5 | 64.0 | 44.0 |
| 6 | 200 | 53.5 | 54.0 | 58.0 | 59.5 | 61.0 | 63.0 | 59.5 | 60.0 | 57.0 | 43.5 |
| trained |  | 97.7 | 98.2 | 98.8 | 98.8 | 99.0 | 99.0 | 99.0 | 98.8 | 98.3 | 58.5 |
| extrapolation |  | 62.5 | 64.3 | 68.5 | 70.5 | 71.5 | 72.7 | 71.5 | 71.8 | 68.5 | 49.7 |

## First K at which a question becomes and stays correct

For each question, the smallest evaluated K such that it is correct at that K and at every larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K values were evaluated, so gaps (for example 9 to 11) are not observed.

| Depth | first K=1 | first K=2 | first K=3 | first K=4 | first K=5 | first K=6 | first K=7 | first K=8 | first K=12 | first K=16 | never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113 (56%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 87 (44%) |
| 2 | 119 (60%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 81 (40%) |
| 3 | 115 (57%) | 2 (1%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 2 (1%) | 81 (40%) |
| 4 | 92 (46%) | 4 (2%) | 3 (2%) | 1 (0%) | 2 (1%) | 1 (0%) | 1 (0%) | 2 (1%) | 2 (1%) | 15 (8%) | 77 (38%) |
| 5 | 35 (18%) | 3 (2%) | 8 (4%) | 4 (2%) | 3 (2%) | 1 (0%) | 0 (0%) | 0 (0%) | 8 (4%) | 26 (13%) | 112 (56%) |
| 6 | 38 (19%) | 1 (0%) | 2 (1%) | 3 (2%) | 2 (1%) | 1 (0%) | 0 (0%) | 3 (2%) | 6 (3%) | 31 (16%) | 113 (56%) |

Changing K changes the test-time computation; this table describes when answers settle, not which mechanism produces them.
