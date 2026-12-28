# B1 mining

HotpotQA train questions, released judge, `--split train --judge_samples 4 --judge_temperature 0.8`. Judge train and validation questions are dropped first (2,490), so 7,510 are left.

| Session | Questions | Decisions | Mixed | Strict enough | Page enough | Greedy = strict label | Time |
|---|---|---|---|---|---|---|---|
| 1 | 0-999 | 3,087 | 534 (17.3%) | 495 | 605 | 2,537 (82.2%) | 6.94 h |

- A decision is one judge call: the greedy answer + 4 samples. Mixed = the votes disagree.
- Strict: "enough" only if a supporting sentence from every gold page is in the evidence. This is the label B1 uses.
- Page: "enough" if every gold page has sentences in the evidence. Kept to compare.
- No mined question is in the judge's train or validation data, or in dev 1-1200.
- The hand check of 100 decisions (`labels/hand_check.csv`) is not done yet, so the labels are preliminary.

Files per session: the run files, and `labels/` from `s2g_team/b1_labels.py` (`decisions.jsonl.gz`, `summary.json`, `hand_check.csv`).
