Table A1, first 1000 questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff CI | F1 diff CI | s per question (wall time / questions) |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 972/1000 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 1000/1000 | 1000/1000 | 1000/1000 | 44.0 (Task 1 44.0) | 56.6 (Task 1 56.6) | [0.0, 0.0] | [0.0, 0.0] | 11.03 |
| client normal | 984/1000 | 980/1000 | 933/1000 | 44.1 (Task 1 44.0) | 56.7 (Task 1 56.6) | [-0.3, 0.5] | [-0.2, 0.5] | 12.32 |

Date in the judge prompt: client strict: 12 Dec 2026; client normal: 12 Dec 2026. Task 1 ran on 12 Dec 2026.

Runner against runner on all 1000 questions: 972/1000 identical first judge texts (Task 1 against Task 6, which has the same first judge input).

| Transport | Calls | Client ms (median) | Overhead ms per call (mean / median / p95) | Overhead s per question | Share of one question's time |
|---|---|---|---|---|---|
| in-memory | 8972 | 12256.05 | 3.45 / 3.17 / 6.01 | 0.031 | 0.03% |

Overhead per call = client time - wait_ms - compute_ms (from the server's result meta).
