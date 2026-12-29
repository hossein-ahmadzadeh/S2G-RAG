# B1 mining

HotpotQA train questions, released judge, `--split train --judge_samples 4 --judge_temperature 0.8`. Judge train and validation questions are dropped first (2,490), so 7,510 are left.

| Session | Questions | Decisions | Mixed | Strict enough | Page enough | Greedy = strict label | Time |
|---|---|---|---|---|---|---|---|
| 1 | 0-999 | 3,087 | 534 (17.3%) | 495 | 605 | 2,537 (82.2%) | 6.94 h |
| 2 | 1000-1999 | 3,237 | 500 (15.4%) | 524 | 610 | 2,713 (83.8%) | 7.75 h |
| Both | 0-1999 | 6,324 | 1,034 (16.4%) | 1,019 | 1,215 | 5,250 (83.0%) | 14.69 h |

- A decision is one judge call: the greedy answer + 4 samples. Mixed = the votes disagree.
- Strict: "enough" only if a supporting sentence from every gold page is in the evidence. This is the label B1 uses.
- Page: "enough" if every gold page has sentences in the evidence. Kept to compare.
- No mined question is in the judge's train or validation data, or in dev 1-1200.
- The hand check is not finished, so the labels are preliminary. It uses the 100 decisions in `session_1/labels/hand_check.csv` plus 50 mixed "not enough" decisions from session 1.

Files per session: the run files, and `labels/` from `s2g_team/b1_labels.py` (`decisions.jsonl.gz`, `summary.json`, and `hand_check.csv` for session 1).
