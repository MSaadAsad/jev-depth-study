# Pass-convergence report (dev split)

Checkpoint sha256: 46ae3115b69f36cd2dfdca6eabae91b6b0922530fee21b5b262eb15e34e3a227

Accuracy (%) of one checkpoint evaluated with K applications of the looped region. Each column is a separate evaluation of the same dev questions.

| Depth | n | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=12 | K=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 99.0 | 99.0 | 99.5 | 99.5 | 99.5 | 99.0 | 99.0 | 99.0 | 99.0 | 88.5 |
| 2 | 200 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.0 | 92.0 |
| 3 | 200 | 93.0 | 95.0 | 94.5 | 96.5 | 96.0 | 95.5 | 95.5 | 95.5 | 95.0 | 84.0 |
| 4 | 200 | 78.5 | 82.5 | 83.5 | 84.5 | 86.5 | 85.5 | 86.0 | 85.5 | 82.5 | 63.0 |
| 5 | 200 | 61.5 | 61.5 | 63.5 | 65.0 | 65.0 | 66.5 | 66.0 | 66.0 | 65.5 | 55.5 |
| 6 | 200 | 53.5 | 54.5 | 54.0 | 54.0 | 54.5 | 55.0 | 55.0 | 55.0 | 55.5 | 50.5 |
| trained |  | 97.2 | 98.0 | 98.0 | 98.7 | 98.5 | 98.2 | 98.2 | 98.2 | 97.7 | 88.2 |
| extrapolation |  | 64.5 | 66.2 | 67.0 | 67.8 | 68.7 | 69.0 | 69.0 | 68.8 | 67.8 | 56.3 |

## First K at which a question becomes and stays correct

For each question, the smallest evaluated K such that it is correct at that K and at every larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K values were evaluated, so gaps (for example 9 to 11) are not observed.

| Depth | first K=1 | first K=2 | first K=3 | first K=4 | first K=5 | first K=6 | first K=7 | first K=8 | first K=12 | first K=16 | never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 176 (88%) | 0 (0%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 23 (12%) |
| 2 | 184 (92%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 16 (8%) |
| 3 | 158 (79%) | 3 (2%) | 0 (0%) | 3 (2%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 2 (1%) | 1 (0%) | 32 (16%) |
| 4 | 103 (52%) | 4 (2%) | 3 (2%) | 3 (2%) | 4 (2%) | 0 (0%) | 1 (0%) | 0 (0%) | 2 (1%) | 6 (3%) | 74 (37%) |
| 5 | 80 (40%) | 1 (0%) | 4 (2%) | 1 (0%) | 2 (1%) | 4 (2%) | 0 (0%) | 2 (1%) | 7 (4%) | 10 (5%) | 89 (44%) |
| 6 | 62 (31%) | 1 (0%) | 1 (0%) | 1 (0%) | 2 (1%) | 0 (0%) | 3 (2%) | 1 (0%) | 6 (3%) | 24 (12%) | 99 (50%) |

Changing K changes the test-time computation; this table describes when answers settle, not which mechanism produces them.
