# Task 5: HotpotQA with our own judge

The same run as Task 1 (first 1,000 dev questions, BM25, 4 turns, 6 pages). Only the judge is different: v1 of Task 4 (authors' script).

| Run | EM | F1 | Correct retrieval % | Turns | s per question |
|---|---|---|---|---|---|
| Paper | 43.3 | 56.5 | | | |
| Task 1, released judge | 44.0 | 56.6 | 61.2 | 3.32 | 11.04 |
| Task 5, our judge (v1) | 45.3 | 57.4 | 63.6 | 3.73 | 12.51 |

- EM +1.3 against Task 1 is not significant (paired, exact p = 0.28, 95% CI -0.9 to 3.5). So it is the same level, not better.
- Our judge says "enough" less often, so it searches more.
- 12 of 3,731 judge outputs were not valid JSON (3 questions). They count as "not enough".

Kaggle, 2 x T4, 29 Dec 2026, run by Hossein with `s2g_team/kaggle/task5_our_judge.ipynb`. The folder was called
`hotpotqa_s2g_bm25_n1000_t4_k6_full` in the run, as `result.json` and the log still say. We renamed it so that it does not replace Task 1.
