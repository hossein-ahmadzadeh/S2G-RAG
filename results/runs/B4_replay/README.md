# B4, step 1: offline replay of the judge (B-E4)

Script: `s2g_team/b4_replay.py`. Notebook: `s2g_team/kaggle/b4_replay.ipynb`, run on Kaggle as `b4-replay` v2
(2 x T4, about 10 minutes).

Each judge answers the held-out decisions of B1 again, with no search, through the authors' own judge call and prompt.
- Decisions: B1's mining run on HotpotQA train questions 0-1999 (`results/runs/B1_mining`, branch `anahita`, commit 0e83747).
- Held out: the 10% of the questions that B2 keeps out of the DPO pairs (the same rule as `b2_pairs.py`): 211 questions.
- Turn 0 is left out: the evidence is still empty, the label is always "not enough", and the loop searches anyway.
- Label: Anahita's strict rule. In B1's hand check it agrees with people on 100 of 136 decisions (73.5%).

## Table

| Judge | Decision accuracy % | Early stop | Late stop | Valid JSON % | Same decision as B1's log |
|---|---|---|---|---|---|
| released (B1 log) | 74.7 | 83 / 335 (24.8%) | 27 / 100 (27.0%) | 100.0 | 435 / 435 |
| released | 74.7 | 83 / 335 (24.8%) | 27 / 100 (27.0%) | 100.0 | 435 / 435 |

- The first row is the released judge's answers in B1's log (no GPU). The second row is the same judge, run again on the GPU.
- It gives the same decision on 435 of 435 and the same text on 428 of 435, so the replay is faithful.
- Still to come: our own judge (Task 4), RFT and DPO, when Alessandro shares them.

## The files

- `states.jsonl`: the 435 held-out decisions: id, turn, question, evidence, label, and the released judge's answer in B1's log.
- `answers_released.jsonl`: the new answers of the released judge, in the same order: raw text, verdict, parsed_ok.
- `table_b4_replay.md`: the table.
- `run.json`: the branches, commits, judges, GPUs and package versions.
- `b4_replay.py` was not on GitHub yet when the notebook ran, so an extra cell wrote it into the clone. It is the same
  file as in this commit (`run.json` shows the commit before it, 19f7ec8).

To run it again, import `s2g_team/kaggle/b4_replay.ipynb` on Kaggle (GPU T4 x 2, Internet on, the secret `HF_TOKEN`)
and use *Save & Run All*. To add a judge, add it to `JUDGES` in cell 1. Without any judge the script needs no GPU:

```
python s2g_team/b4_replay.py <B1 session_1 decisions.jsonl.gz> <B1 session_2 decisions.jsonl.gz> <output folder>
```
