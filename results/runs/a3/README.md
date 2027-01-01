# A3: one search tool, three modes (bm25, e5, hybrid)

Scripts: `s2g_team/a2_client.py --mode` (the S2G-RAG loop through the MCP server) and `s2g_team/a3_table.py` (Table A2).
The runs are Kaggle notebooks made from `s2g_team/kaggle/`. All use the first questions of Task 1 (HotpotQA).

| Files | Notebook | What | Time |
|---|---|---|---|
| `bm25/`, `e5/`, `hybrid/`, `packages.txt` | `a3-run` v1, 2 x T4 (`a3_run.ipynb`) | bm25 on 16 questions (a check against Task 1), e5 and hybrid on 1,000 each | 6.37 h |
| `ram_run/` | `a3-ram` v1, 2 x T4 (`a3_run.ipynb` with its 16-question line) | 16 questions per mode, to measure the RAM while answering | 20 min |
| `table_a2.md`, `questions.csv` | `a3-table` v3, CPU (`a3_table.ipynb`) | Table A2, and one line per question | 94 s |

The E5 index comes from the notebook `a3-e5-index`: FAISS IVF16384,SQ8 over the 5,233,329 pages. It searches with
nprobe 1024, chosen by `a3-tune-nprobe` (recall@6 0.964 against exact search). Hybrid fuses the BM25 and E5 rankings
with reciprocal rank fusion.

## Table A2

The table is in [table_a2.md](table_a2.md).
- Its bm25 row is Task 1 itself (`results/runs/hotpotqa_s2g_bm25_n1000_t4_k6_full`). The 16 bm25 questions here only check that the client reproduces Task 1. They match on 16 of 16 answers and on correct retrieval.
- The group table splits the questions by where every gold page was seen: only by this mode, by both, only by bm25, or by neither. It shows that hybrid answers better where only it finds the gold pages, but a little worse where both modes find them.
- In the cost table, bm25's ms per search and s per question come from A2's run of the 1,000 questions (`results/runs/a2/n1000`).

## The files

- `answers_strict.jsonl.gz`: one line per question, with the answer, the turns, the judge texts, the ids of the pages seen and the seconds taken.
- `calls_strict.jsonl.gz`: one line per tool call, with the client's ms and the server's `compute_ms`, `wait_ms` and `batch_size`.
- `batches_strict.jsonl.gz`: one line per batch on the server.
- These three files are gzipped JSON lines.
- `a2.json` and `table_a1.md`: EM and F1 against Task 1, with paired 95% intervals.
- `part_strict.json`: the run's time.
- `ram.json` in `bm25/`, `e5/` and `hybrid/`: only the most RAM of the whole run, which is reached while the models load.
- `ram_run/<mode>/ram.json`: also the RAM while answering (`answering_ram_gib`).

To rebuild Table A2 you need the BM25 corpus, to turn page ids into titles. On Kaggle, run `a3_table.ipynb` with
`s2g-hotpotqa-bm25`, `a3-run` and `a3-ram` as inputs. With the corpus on your own machine:

```
gunzip -k results/runs/a3/*/*.jsonl.gz
python s2g_team/a3_table.py results/runs/a3 results/runs/a3/ram_run <corpus.pkl> <output folder>
```
