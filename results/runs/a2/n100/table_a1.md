Table A1, first 100 questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff CI | F1 diff CI | s per question (wall time / questions) |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 99/100 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 100/100 | 94/100 | 83/100 | 40.0 (Task 1 40.0) | 53.2 (Task 1 53.2) | [0.0, 0.0] | [0.0, 0.0] | 11.89 |
| client normal | 99/100 | 94/100 | 82/100 | 40.0 (Task 1 40.0) | 53.2 (Task 1 53.2) | [0.0, 0.0] | [0.0, 0.0] | 12.82 |
| client normal, http | 99/100 | 95/100 | 83/100 | 40.0 (Task 1 40.0) | 53.2 (Task 1 53.2) | [0.0, 0.0] | [0.0, 0.0] | 13.06 |
| client normal, stdio | 99/100 | 95/100 | 84/100 | 40.0 (Task 1 40.0) | 53.2 (Task 1 53.2) | [0.0, 0.0] | [0.0, 0.0] | 13.16 |

Runner against runner on all 1000 questions: 972/1000 identical first judge texts (Task 1 against Task 6, which has the same first judge input).

| Transport | Calls | Client ms (median) | Overhead ms per call (mean / median / p95) | Overhead s per question | Share of one question's time |
|---|---|---|---|---|---|
| in-memory | 944 | 11822.33 | 3.58 / 3.23 / 6.27 | 0.034 | 0.03% |
| HTTP | 944 | 12149.03 | 15.8 / 13.67 / 30.68 | 0.149 | 0.15% |
| stdio | 944 | 12152.51 | 16.55 / 8.38 / 65.16 | 0.156 | 0.15% |

Overhead per call = client time - wait_ms - compute_ms (from the server's result meta).
