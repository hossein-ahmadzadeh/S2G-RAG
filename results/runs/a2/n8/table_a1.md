Table A1, first 8 questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff CI | F1 diff CI | s per question (wall time / questions) |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 8/8 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 8/8 | 8/8 | 8/8 | 50.0 (Task 1 50.0) | 67.7 (Task 1 67.7) | [0.0, 0.0] | [0.0, 0.0] | 10.05 |
| client normal | 8/8 | 8/8 | 7/8 | 50.0 (Task 1 50.0) | 67.7 (Task 1 67.7) | [0.0, 0.0] | [0.0, 0.0] | 10.6 |

Date in the judge prompt: client strict: 12 Dec 2026; client normal: 12 Dec 2026. Task 1 ran on 12 Dec 2026.

Runner against runner on all 1000 questions: 972/1000 identical first judge texts (Task 1 against Task 6, which has the same first judge input).

| Transport | Calls | Client ms (median) | Overhead ms per call (mean / median / p95) | Overhead s per question | Share of one question's time |
|---|---|---|---|---|---|
| in-memory | 64 | 6552.89 | 4.63 / 3.38 / 13.2 | 0.037 | 0.07% |

Overhead per call = client time - wait_ms - compute_ms (from the server's result meta).
