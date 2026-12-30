# B2 preference pairs

Pairs for the DPO training of the judge (B3), built from the B1 decisions (both sessions, HotpotQA train questions 0-1999).

| Split | Early stop | Late stop | Gap | Total | Questions | Written corrections |
|---|---|---|---|---|---|---|
| Train | 412 | 412 | 412 | 1,236 | 697 | 17.6% |
| Held out | 45 | 45 | 45 | 135 | 76 | 16.3% |

- Labels: strict rule of B1. The 136 decided hand labels replace the automatic ones (36 of them change the label). "?" is skipped.
- Doubtful labels are left out (see the top of `s2g_team/b2_pairs.py`).

Agreement of the automatic labels with the B1 hand check:

| Labels | Agree |
|---|---|
| All | 100/136 (73.5%) |
| Kept for the pairs | 80/91 (87.9%) |
| Left out as doubtful | 20/45 (44.4%) |

The target was 90%, so it is missed. The filter was written before the hand check was finished and was not changed after it.

Files: `pairs_train.jsonl`, `pairs_held_out.jsonl`, `stats.json`, `table_b1.md`, and `gap_hits.jsonl.gz` (pages found by every gap, run of 29 Dec on Kaggle with commit e87a24f).

Rebuild (the B1 files are in `results/runs/B1_mining`, branch `anahita` until its PR is merged):

```
B1=results/runs/B1_mining
python s2g_team/b2_pairs.py pairs \
  --decisions $B1/session_1/labels/decisions.jsonl.gz $B1/session_2/labels/decisions.jsonl.gz \
  --gap_hits results/runs/B2_pairs/gap_hits.jsonl.gz \
  --hand_check $B1/hand_check/hand_check_150.csv --out results/runs/B2_pairs
```
