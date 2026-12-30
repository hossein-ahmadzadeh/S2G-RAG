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
- We keep the strict rule, even though the hand check (below) is under the 90% target. B2 drops the doubtful labels and also uses the 136 hand labels; its numbers are with B2.

## Hand check

150 decisions from session 1: the 100 in `session_1/labels/hand_check.csv` plus 50 mixed "not enough" ones (turn 1 or later). Shown in shuffled order without the labels. Anahita labelled rows 1-75 and Hossein rows 76-150 (his reasons are in `hand_check/notes_76_150_hossein.md`). "Not sure" (?) answers are left out.

| Group | Items | Not sure | Agree with strict rule |
|---|---|---|---|
| All | 150 | 14 | 100/136 (73.5%) |
| Original 100 | 100 | 8 | 73/92 (79.3%) |
| Extra 50 mixed "not enough" | 50 | 6 | 27/44 (61.4%) |
| Strict "enough" | 50 | 5 | 38/45 (84.4%) |
| Strict "not enough" | 100 | 9 | 62/91 (68.1%) |
| Mixed | 78 | 8 | 45/70 (64.3%) |
| Not mixed | 72 | 6 | 55/66 (83.3%) |

- Most disagreements (29 of 36) are strict "not enough" where we said "enough". The other 7 are the other way round.
- The other rules don't do better on the same 136: page rule 73.5%, all sentences 70.6%, judge greedy 70.6%.
- Some HotpotQA answers look wrong (rows 67, 94, 149). Row 67 was judged on the evidence only, 94 and 149 were marked "?".
- Files: `hand_check/hand_check_150.csv` (items, both hand labels, every rule and the judge's votes) and `hand_check/summary.json`.

Files per session: the run files, and `labels/` from `s2g_team/b1_labels.py` (`decisions.jsonl.gz`, `summary.json`, and `hand_check.csv` for session 1).
