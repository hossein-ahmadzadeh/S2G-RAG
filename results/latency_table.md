Latency on HotpotQA with BM25, the 1,000 test questions, 2 x Tesla T4, 8 questions per batch. The first batch (warm-up) is left out.

| Method | EM | F1 | s per question | Ratio to S2G-RAG | Paper: s per question | Paper: ratio | Out-of-memory retries (batches) |
|---|---|---|---|---|---|---|---|
| Standard RAG | 36.9 | 48.4 | 2.75 | 0.25 | 0.3787 | 0.24 | 0 (0 of 125) |
| Ours w/o extractor | 43.2 | 55.9 | 15.46 | 1.41 | 1.9552 | 1.22 | 147 (42 of 125) |
| S2G-RAG (ours) | 44.0 | 56.6 | 10.99 | 1.00 | 1.6085 | 1.00 | 0 (0 of 125) |

The extractor cuts the time per question by 28.9% (paper: 17.7%). Without the extractor the prompts are longer: 147 out-of-memory retries ran parts of 42 batches again, which adds time.
