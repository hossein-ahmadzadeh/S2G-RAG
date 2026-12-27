# A2: the S2G-RAG loop as an MCP client

Script: `s2g_team/a2_client.py`, run with `s2g_team/kaggle/a1_server.ipynb` (`JOB = "a2"`) on Kaggle, 2 x T4.
Every run answers the first N questions of Task 1 (HotpotQA) through the MCP server and compares them with Task 1.

| Folder | Questions | Parts | Judge date | Time |
|---|---|---|---|---|
| `n100/` | 100 | strict, normal, HTTP, stdio | day of the run (24 Dec) | 1.54 h |
| `n8/` | 8 | strict, normal | 12 Dec 2026 (as Task 1) | 0.14 h |
| `n1000/` | 1000 | strict, normal | 12 Dec 2026 (as Task 1) | 6.58 h |

## Table A1 (n1000, transports from n100)

| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | EM diff, 95% CI | F1 diff, 95% CI | s per question |
|---|---|---|---|---|---|---|---|---|
| runner against runner | n/a | 972/1000 | n/a | n/a | n/a | n/a | n/a | n/a |
| client strict | 1000/1000 | 1000/1000 | 1000/1000 | 44.0 | 56.6 | [0.0, 0.0] | [0.0, 0.0] | 11.03 |
| client normal | 984/1000 | 980/1000 | 933/1000 | 44.1 | 56.7 | [-0.3, 0.5] | [-0.2, 0.5] | 12.32 |

Task 1: EM 44.0, F1 56.6. Runner against runner: Task 1 against Task 6, whose first judge call has the same input.

| Transport (n100) | Overhead ms per call, mean / median / p95 | Share of one question's time |
|---|---|---|
| in-memory | 3.58 / 3.23 / 6.27 | 0.03% |
| HTTP | 15.8 / 13.67 / 30.68 | 0.15% |
| stdio | 16.55 / 8.38 / 65.16 | 0.15% |

In n1000 the in-memory overhead was 3.45 / 3.17 / 6.01 ms. Overhead per call = client time - wait_ms - compute_ms.

## The judge date

The Llama 3.2 chat template writes today's date into the judge prompt. Task 1 ran on 12 Dec 2026 and `n100` on
24 Dec, so their judge inputs differed by this line. Since `n8`, the client passes the date of Task 1.
First 100 questions, compared with Task 1:

| Run | Part | Identical answers | Identical first judge text | Identical judge texts |
|---|---|---|---|---|
| n100 (24 Dec) | strict | 100 | 94 | 83 |
| n1000 (12 Dec 2026) | strict | 100 | 100 | 100 |
| n100 (24 Dec) | normal | 99 | 94 | 82 |
| n1000 (12 Dec 2026) | normal | 98 | 99 | 93 |

The `answers_*`, `calls_*` and `batches_*` files are gzipped JSON lines.
