# Task 4: our own judge (LoRA SFT of Llama-3.2-3B-Instruct)

Training data: the authors' `data/hotpotqa_lora/train.jsonl` (3,000 examples, 10% kept for the validation loss), 3 epochs.
Test: the 300 examples of `validation.jsonl`, never used in our training, asked with the prompt of `inference/inference_bm25.py`.
Kaggle, 2 x T4, run by Hossein on 24 and 25 Dec 2026.

| Judge | Prompt in training | Loss on | Accuracy % | F1 "enough" % | Says "enough" % |
|---|---|---|---|---|---|
| **v1** = Task 4 (authors' script) | training script's | whole text | 84.3 | 72.2 | 23.0 |
| v2 | inference prompt | whole text | 86.7 | 78.0 | 27.3 |
| v3, seed 42 | inference prompt | answer only | 90.3 | 84.7 | 29.7 |
| v3, seed 43 | inference prompt | answer only | 92.0 | 87.8 | 32.0 |
| v3, seed 44 | inference prompt | answer only | 92.3 | 88.3 | 32.3 |
| v3, mean of 3 seeds | | | 91.6 | 86.9 | 31.3 |
| Released judge | unknown | unknown | 91.3 | 87.0 | 33.3 |
| Untrained base model | | | 68.3 | 9.5 | 1.7 |

- v1 is the real Task 4: the authors' script, with one changed line (float16, because the T4 has no native bf16).
- The public training script did not reproduce the released judge. It uses another judge prompt than `inference_bm25.py`.
  Asked with its own training prompt, v1 gets 87.3%.
- v2 and v3 are our extra variants. v3 reaches the same level as the released judge (+0.2 points, 95% CI -1.4 to 2.0). It is not better.
- v1 and v2 have one seed only. Always saying "not enough" gives 66.7% accuracy, so look at F1 too.
- We do not know if the released judge saw these 300 examples in training.

What we use: Task 5 uses v1. All other runs and both extensions use the released judge.

Files: `v1_authors_script/`, `v2_v3/` (seed 42) and `v3_seeds/` (seeds 43 and 44) hold the results, the outputs on the 300
examples, the training logs and the change to the authors' script. Notebooks in `s2g_team/kaggle/`: `task4_train_judge.ipynb`,
`task4_judge_v2_v3.ipynb`, `task4_judge_v3_seeds.ipynb`. The adapters are not here (93 MB each).
