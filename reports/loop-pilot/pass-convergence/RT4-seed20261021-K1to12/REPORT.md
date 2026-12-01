# Pass-convergence report (dev split)

Checkpoint sha256: 46ae3115b69f36cd2dfdca6eabae91b6b0922530fee21b5b262eb15e34e3a227

Accuracy (%) of one checkpoint evaluated with K applications of the looped region. Each column is a separate evaluation of the same dev questions.

| Depth | n | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 99.0 | 99.0 | 99.5 | 99.5 | 99.5 | 99.0 | 99.0 | 99.0 | 99.0 |
| 2 | 200 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.0 |
| 3 | 200 | 93.0 | 95.0 | 94.5 | 96.5 | 96.0 | 95.5 | 95.5 | 95.5 | 95.0 |
| 4 | 200 | 78.5 | 82.5 | 83.5 | 84.5 | 86.5 | 85.5 | 86.0 | 85.5 | 82.5 |
| 5 | 200 | 61.5 | 61.5 | 63.5 | 65.0 | 65.0 | 66.5 | 66.0 | 66.0 | 65.5 |
| 6 | 200 | 53.5 | 54.5 | 54.0 | 54.0 | 54.5 | 55.0 | 55.0 | 55.0 | 55.5 |
| trained |  | 97.2 | 98.0 | 98.0 | 98.7 | 98.5 | 98.2 | 98.2 | 98.2 | 97.7 |
| extrapolation |  | 64.5 | 66.2 | 67.0 | 67.8 | 68.7 | 69.0 | 69.0 | 68.8 | 67.8 |

## First K at which a question becomes and stays correct

For each question, the smallest evaluated K such that it is correct at that K and at every larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K values were evaluated, so gaps (for example 9 to 11) are not observed.

| Depth | first K=1 | first K=2 | first K=3 | first K=4 | first K=5 | first K=6 | first K=7 | first K=8 | first K=12 | never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 197 (98%) | 0 (0%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 2 (1%) |
| 2 | 198 (99%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 2 (1%) |
| 3 | 181 (90%) | 3 (2%) | 0 (0%) | 3 (2%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 2 (1%) | 10 (5%) |
| 4 | 145 (72%) | 6 (3%) | 3 (2%) | 3 (2%) | 4 (2%) | 1 (0%) | 1 (0%) | 0 (0%) | 2 (1%) | 35 (18%) |
| 5 | 105 (52%) | 2 (1%) | 6 (3%) | 1 (0%) | 2 (1%) | 4 (2%) | 0 (0%) | 4 (2%) | 7 (4%) | 69 (34%) |
| 6 | 86 (43%) | 3 (2%) | 2 (1%) | 1 (0%) | 2 (1%) | 1 (0%) | 4 (2%) | 2 (1%) | 10 (5%) | 89 (44%) |

Changing K changes the test-time computation; this table describes when answers settle, not which mechanism produces them.
