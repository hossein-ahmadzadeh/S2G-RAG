# B0.3: short DPO test before B3

A test that DPO training of the judge runs on Kaggle (2 x T4). It is not a result: only 20 steps on 80 pilot pairs.

Notebook: `s2g_team/kaggle/b03_dpo_test.ipynb`. Run on 29 Dec 2026 by Hossein, 24 minutes.

Setup: start from the released judge (`LoraCheckpoint`), pairs built from the B0 pilot decisions (80 train, 17 held out), then the two adapters are joined into one.

## The three checks, all passed

| Check | Result |
|---|---|
| Memory | The longest input (2,069 tokens) needs 10.2 of 14.6 GiB with `use_logits_to_keep=True`. Without it: out of memory |
| Libraries | TRL 0.26.2 with PEFT 0.18.0 finishes the run and every layer changes |
| JSON | 100% valid after DPO |

Speed: 1.91 s per pair.

## Judge on the 300 validation examples

| Judge | Accuracy | F1 "enough" | Says enough | Wrong "enough" | Wrong "not enough" |
|---|---|---|---|---|---|
| released | 91.3 | 87.0 | 33.3% | 13 | 13 |
| after the test | 80.3 | 58.7 | 14.3% | 1 | 58 |

The judge moved to "not enough" too often. In 61 of the 80 pairs "not enough" was the chosen answer. The held-out loss also went up (0.693 to 0.747). So B3 uses the balanced B2 pairs, saves several checkpoints and checks each one on these 300 examples.

The adapter (195 MB) is not in the repo.
