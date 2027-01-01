# s2g_team — our code on top of the authors' S2G-RAG

Nothing in the authors' folders is edited. Everything of ours lives here.

| File | What it is |
|---|---|
| `variant_runner.py` | Runs the authors' `inference/inference_bm25.py` with on/off switches (ablations, baselines, extensions, logging, T4 settings). `python s2g_team/variant_runner.py --runner_help` lists them. |
| `kaggle/run_template.ipynb` | The one notebook for every Kaggle run: setup, index, models, run, resume, `result.json`. Edit only cell 1. |
| `tests/test_variant_runner.py` | CPU tests (fake models, fake index) for every switch. `python -m pytest s2g_team/tests -q` |
| `../s2g_mcp/` | The MCP server (Extension A, part A1), see [MCP server](#mcp-server-extension-a-part-a1). |
| `mcp_check.py` | Checks the server with the real models: tools, one shared batch, chat, parity with Task 1. |
| `mcp_throughput.py` | Experiment A-E3: questions per hour with 1, 4 and 8 clients, batcher on and off. |
| `a2_client.py` | A2: the paper's loop as an MCP client. Parity with Task 1 (strict and normal batches) and ms per call for in-memory, stdio and HTTP: Table A1. |
| `kaggle/a1_server.ipynb` | Runs these scripts on Kaggle. Choose `JOB` in cell 1. |
| `b1_labels.py` | B1: labels for a mining run. Strict rule (a supporting sentence of every gold page in the evidence) and page rule, mixed decisions, 100 decisions for the hand check. |
| `kaggle/b03_dpo_test.ipynb` | B0.3: short DPO test of the judge on Kaggle. B3 starts from it. Results in `results/runs/B0_dpo_test`. |
| `b2_pairs.py` | B2: preference pairs for DPO from the B1 decisions (early stop, late stop, useful gap). Balanced, at most 3 pairs per question and 30% written corrections, 10% of the questions held out. Doubtful labels are left out, hand labels replace the automatic ones. |
| `kaggle/b2_gap_search.ipynb` | B2, step 1 on Kaggle (no GPU): searches BM25 with every gap, checks the replay against the mining run, then builds the pairs. |
| `b4_replay.py` | B4: offline replay. Each judge answers B1's held-out decisions again, with no search: decision accuracy, early and late stops, valid JSON. Kaggle: `kaggle/b4_replay.ipynb`. Results: `results/runs/B4_replay/`. |
| `tests/test_mcp_*.py` | CPU tests for the server, with fake models. |

## Switches

| Switch | Used for | What changes |
|---|---|---|
| *(none)* | Task 1 | full S2G-RAG |
| `--no_extractor` | Task 6 | raw documents are appended instead of selected sentences; no selector call |
| `--no_sft` | Task 7 | judge = base Llama-3.2-3B-Instruct, LoRA not loaded |
| `--no_judge` | Task 8 | judge always "insufficient, no gaps": query = question, all T turns |
| `--no_judge --no_extractor` + `--max_turns 1` | Task 9 | Standard RAG: one BM25 retrieval of 6 raw docs, then answer |
| `--no_judge` + `--max_turns 0` | Task 10 | NaiveGen: answer with no context |
| `--stop_only` / `--never_stop` | Ext A1 | judge only stops / judge only writes queries |
| `--no_gap_hints` | Ext A2 | extractor always sees "MISSING FACTS: None." |
| `--max_gap_items K` | sensitivity | K gap items in the query (code default 3, TriviaQA 1) |
| `--reasoner_quant 8bit\|4bit` | Ext B2 | bitsandbytes reasoner |
| `--split train --judge_samples 4 --judge_temperature 0.8` | Ext B1 | reads `<dataset>_train.csv` without the judge's training questions (matched by question text); at each judge call also samples 4 answers, written only to the judge log with the evidence (`samples`, `votes_sufficient`). The loop still follows the greedy answer |
| `--judge_log F` `--timing_log F` `--meta_out F` | all runs | JSONL logs; outputs unchanged (tested) |
| `--fp16` `--t4x2` | Kaggle | float16 (T4 has no bf16); reasoner split over the two T4s |
| *(always on)* | all runs | a model call that runs out of GPU memory is retried with memory-saving attention, then with a halved batch; calls that fit are unchanged. Counted as `oom_retries` in `run_meta.jsonl` and `timing.jsonl` |
| `--plain` | regression | turns off the two output-preserving speed-ups and the out-of-memory retry |

## MCP server (Extension A, part A1)

`s2g_mcp/` serves the authors' search, extractor, judge and reasoner as four MCP tools: `search`,
`extract_evidence`, `judge` and `answer`. Calls from several clients share GPU batches. The inputs, outputs and all
server settings are in [docs/mcp_tools.md](../docs/mcp_tools.md). Run all commands from the repo root.

**Install on a laptop** (fake models, no GPU, Java or index needed)

```bash
python -m venv .venv                          # then activate it
pip install -r s2g_mcp/requirements.txt
pip install torch pandas scikit-learn pytest  # the CPU version of torch is enough
```

On the GPU machine, install `s2g_mcp/requirements.txt` after the packages of the runner.

**Test** (CPU, about one minute)

```bash
python -m pytest s2g_team/tests -q
```

**Start**

```bash
python s2g_mcp/server.py                                     # stdio, fake models
python s2g_mcp/server.py --transport http                    # http://127.0.0.1:8000/mcp, fake models
python s2g_mcp/server.py --backend real --transport http     # real models
python s2g_mcp/server.py --replay demo_calls.jsonl           # recorded outputs, no models
npx -y @modelcontextprotocol/inspector --cli python s2g_mcp/server.py --method tools/list    # list the tools
```

The real models need a GPU, the BM25 index, and `LLAMA_PATH` and `SUFF_BASE_PATH` as for the runner. `--judge_dir`
loads another judge. `--record` makes the file for `--replay`.

**Run the experiments**

On Kaggle, import `kaggle/a1_server.ipynb`, set `JOB` in cell 1 and use *Save & Run All*:

| `JOB` | What it does | Time on 2 × T4 |
|---|---|---|
| `"check"` | tools, one batch of 8, chat, parity with Task 1 on 16 questions | about 11 minutes |
| `"throughput"` | A-E3 with 100 questions per setting | 3.8 hours |
| `"a2"` | A2, Table A1: the client on 100 questions, strict, normal, HTTP, then stdio (set `BRANCH = "anahita"`) | about 1.5 hours (guess) |
| `"a2"`, `N_A2 = 1000`, `A2_PARTS = "strict,normal"` | A2: the long parity run, without HTTP and stdio, in its own folder `a2_n1000` | about 7 hours (guess) |

The same without the notebook:

```bash
python s2g_team/mcp_check.py --backend real --out OUT_DIR
python s2g_team/mcp_throughput.py --backend real --questions 100 --out OUT_DIR
python s2g_team/a2_client.py --backend real --out OUT_DIR --parts strict,normal,http
python s2g_team/a2_client.py --backend real --out OUT_DIR --parts stdio      # its own process: the server loads the models
```

Without `--backend real` both use the fake models, which only shows that the scripts run
(`mcp_check.py` then needs `--questions 0`).

**Result of A-E3** (20 Dec 2026, HotpotQA, 100 questions per setting, 2 × T4, no errors)

Files and Figure A2 are in `results/runs/a1_throughput/`.

| Clients | Batcher on, questions per hour | Batcher off, questions per hour |
|---|---|---|
| 1 | 143 | 144 |
| 4 | 204 | 146 |
| 8 | 268 | 144 |

Each setting gave the same answer as Task 1 on 98 or 99 of the 100 questions. The Task 1 runner made 326 questions
per hour over its 1,000 questions, but about 255 on these 100. Part of the reason is that its first searches were slow,
and the server had read the index before the test. So this does not show that the server is faster than the runner.

## Rules

- Batch size 8, first 1000 dev questions, T=4, 6 docs, `--remove_repeat_docs` for every run we compare.
- Never put a token in code or notebooks. On Kaggle use *Add-ons → Secrets → HF_TOKEN*.
- Commit results to `results/runs/<experiment>/` on your branch: `result.json`, `log.txt`, `timing.jsonl`,
  `run_meta.jsonl`, `predictions.csv.gz`, `judge_log.jsonl.gz`.
