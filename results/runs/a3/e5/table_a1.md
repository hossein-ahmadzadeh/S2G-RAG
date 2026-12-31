Table A1, first 1000 questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff CI | F1 diff CI | s per question (wall time / questions) |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 972/1000 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 591/1000 | 1000/1000 | 363/1000 | 40.9 (Task 1 44.0) | 53.0 (Task 1 56.6) | [-5.6, -0.6] | [-6.0, -1.1] | 11.2 |

Date in the judge prompt: client strict: 12 Dec 2026. Task 1 ran on 12 Dec 2026.

Runner against runner on all 1000 questions: 972/1000 identical first judge texts (Task 1 against Task 6, which has the same first judge input).

