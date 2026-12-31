Table A1, first 16 questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff CI | F1 diff CI | s per question (wall time / questions) |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 15/16 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 16/16 | 16/16 | 16/16 | 56.2 (Task 1 56.2) | 68.7 (Task 1 68.7) | [0.0, 0.0] | [0.0, 0.0] | 11.68 |

Date in the judge prompt: client strict: 12 Dec 2026. Task 1 ran on 12 Dec 2026.

Runner against runner on all 1000 questions: 972/1000 identical first judge texts (Task 1 against Task 6, which has the same first judge input).

