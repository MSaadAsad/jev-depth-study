# Pass-convergence report (dev split)

Checkpoint sha256: bb977360a62d0b905ab46ae45fbaafa49671fad5fdd34c634be327abab21ebf2

Accuracy (%) of one checkpoint evaluated with K applications of the looped region. Each column is a separate evaluation of the same dev questions.

| Depth | n | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=12 | K=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 99.0 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 97.0 |
| 2 | 200 | 99.0 | 99.5 | 99.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 | 95.5 |
| 3 | 200 | 93.0 | 95.5 | 96.5 | 97.5 | 98.0 | 98.0 | 98.0 | 97.5 | 98.0 | 88.0 |
| 4 | 200 | 74.0 | 78.5 | 80.0 | 82.0 | 84.0 | 84.0 | 84.0 | 85.5 | 84.5 | 73.0 |
| 5 | 200 | 59.5 | 58.5 | 61.5 | 64.5 | 67.5 | 67.0 | 67.5 | 68.0 | 68.0 | 54.5 |
| 6 | 200 | 55.5 | 55.0 | 56.5 | 55.0 | 56.0 | 55.5 | 57.0 | 57.5 | 58.0 | 54.5 |
| trained |  | 97.0 | 98.2 | 98.7 | 99.2 | 99.3 | 99.3 | 99.3 | 99.2 | 99.0 | 93.5 |
| extrapolation |  | 63.0 | 64.0 | 66.0 | 67.2 | 69.2 | 68.8 | 69.5 | 70.3 | 70.2 | 60.7 |

## First K at which a question becomes and stays correct

For each question, the smallest evaluated K such that it is correct at that K and at every larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K values were evaluated, so gaps (for example 9 to 11) are not observed.

| Depth | first K=1 | first K=2 | first K=3 | first K=4 | first K=5 | first K=6 | first K=7 | first K=8 | first K=12 | first K=16 | never |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 191 (96%) | 1 (0%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 6 (3%) |
| 2 | 190 (95%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 9 (4%) |
| 3 | 165 (82%) | 3 (2%) | 2 (1%) | 2 (1%) | 1 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (0%) | 2 (1%) | 24 (12%) |
| 4 | 114 (57%) | 7 (4%) | 2 (1%) | 6 (3%) | 4 (2%) | 0 (0%) | 0 (0%) | 2 (1%) | 4 (2%) | 7 (4%) | 54 (27%) |
| 5 | 65 (32%) | 2 (1%) | 6 (3%) | 8 (4%) | 4 (2%) | 2 (1%) | 2 (1%) | 2 (1%) | 5 (2%) | 13 (6%) | 91 (46%) |
| 6 | 64 (32%) | 3 (2%) | 3 (2%) | 1 (0%) | 3 (2%) | 0 (0%) | 4 (2%) | 4 (2%) | 9 (4%) | 18 (9%) | 91 (46%) |

Changing K changes the test-time computation; this table describes when answers settle, not which mechanism produces them.
