# S2G-RAG MCP server: tool contract

Version 1 draft, 19 Dec 2026. Owner: Hossein (A1). For Anahita (A2), Sina (A3), Alessandro (A4), Giampiero (A5).

This page fixes the names, inputs and outputs of the server, so you can write your part before the server is finished. Everything on this page runs with fake models on a laptop and with the real models on Kaggle (2 T4), see [Running the server](#running-the-server). The `e5` and `hybrid` search modes come with A3. If something here does not work for you, tell Hossein before you code around it.

## What to check for your part

| You | Read |
|---|---|
| Anahita, A2 client loop | [Client loop](#client-loop-a2), [Strict batches](#strict-batches-a2) |
| Sina, A3 search modes | [search](#search), [Adding a search mode](#adding-a-search-mode-a3) |
| Alessandro, A4 agent | [Notes for the agent](#notes-for-the-agent-a4), with the default way to run the agent |
| Giampiero, A5 traces and demo | [Timings](#timings-a2-a5), [Demo without a GPU](#demo-without-a-gpu-a5) |

## Changes from the plan page

1. **`judge` takes the evidence as one string**, not a list. The repo joins the evidence into one text, and another format changes the prompt and the answers.
2. **`answer` takes the task content**, not the question and the evidence. The task content also holds the search queries, and the reasoner sees them in Task 1.
3. **`extract_evidence` takes page ids**, not full pages. The server reads the text from the corpus. The result is the same, the messages are smaller, and the agent does not have to copy pages.
4. **`FastMCP` is now `MCPServer`.** We use `mcp` version 2.3.0, which renamed it. In the client, `r.isError` is now `r.is_error` and `r.structuredContent` is now `r.structured_content`. Old FastMCP tutorials may not run.

## Tools

One server serves one dataset (`hotpotqa`, `2wikimultihopqa` or `triviaqa`). The corpus and the prompts depend on it, so it is a server setting and not a tool input.

### search

Finds pages for a query. Runs on CPU.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `query` | string | required | search text |
| `k` | integer, 1 to 50 | 6 | number of pages |
| `mode` | `bm25`, `e5` or `hybrid` | `bm25` | `e5` and `hybrid` come with A3 |
| `exclude` | list of strings | `[]` | page ids to skip, usually the pages already seen |

```json
{"pages": [{"id": "695249", "title": "Page title", "text": "Page text"}]}
```

Best page first. If nothing is found, `pages` is an empty list.

### extract_evidence

Picks the useful sentences from the pages. The prompt asks for up to 6. Uses Llama-3-8B.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `question` | string | required | the original question, not the search query |
| `page_ids` | list of strings | required | ids from `search`, in the same order |
| `gap_items` | list of gaps | `[]` | what the judge said is missing |

```json
{"evidence": "[Page title] EVIDENCE:\n- First sentence.\n- Second sentence."}
```

`evidence` is an empty string if no sentence was picked.

### judge

Says if the evidence is enough to answer. Uses the 3B judge with its LoRA.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `question` | string | required | the original question |
| `evidence` | string | `""` | all evidence so far, as one text |

```json
{
  "sufficient": false,
  "gap_items": [{"category": "bridge_entity", "target": "Home Alone", "slot": "director", "description": "who directed it"}],
  "raw_output": "the judge's own text"
}
```

- A gap has four strings: `category`, `target`, `slot`, `description`. A missing one is `""`.
- `gap_items` is empty when `sufficient` is true.
- If the judge's text is not valid JSON, the result is `sufficient: false` with no gaps, as in the repo. It is not an error.

### answer

Writes the final short answer. Uses Llama-3-8B, greedy, at most 128 new tokens.

| Input | Type | Default | Meaning |
|---|---|---|---|
| `task_content` | string | required | question, queries and evidence in the format below |

```json
{"answer": "Chris Columbus", "raw_output": "the model's full text"}
```

`answer` is not normalized. Use `normalize_answer` from `utils/evaluation.py` before you compare or save it. If the model breaks the format, `answer` is `Answer not found`, as in the repo.

**Task content format.** It starts with the first two lines. Each search with evidence adds one `Query` and `Retrieved Document` block. Every line ends with a newline.

```text
Question: <question>
Context:
Query: <search query>
Retrieved Document: <evidence from that search>
```

## Resource and prompt

- **Resource `doc://{doc_id}`**: one page of the corpus as JSON, with `id`, `title` and `text`.
- **Prompt `s2g_loop`**: input `question`. Returns the paper's loop as instructions for an agent.

## Errors

Bad input (for example `k = "six"`), an unknown page id, a search mode that is not loaded, or a failed GPU batch gives a tool error: `r.is_error` is true and the reason is in `r.content[0].text`. The server keeps running. Always check `is_error` before you read the result.

## Connecting

```python
from mcp import Client, StdioServerParameters
from s2g_mcp.server import build_server          # run from the repo root

Client(build_server())                           # in-memory, same Python process
Client(StdioServerParameters(command="python", args=["s2g_mcp/server.py"]))   # stdio
Client("http://127.0.0.1:8000/mcp")              # streamable HTTP

async with Client(target) as c:
    r = await c.call_tool("search", {"query": "Home Alone director"})
    pages = r.structured_content["pages"]
```

**Several clients:** with HTTP, all clients share one server and one set of models. With in-memory, all clients in one Python process share the loaded models, and the batcher too if the server settings are the same. With stdio, every new client starts a new server process and loads the models again, so open one client and share it between your coroutines. Parallel calls on one client work.

## Running the server

Run these from the repo root.

```bash
pip install -r s2g_mcp/requirements.txt
pip install torch pandas scikit-learn            # only on a laptop, the CPU version is enough

python s2g_mcp/server.py                         # stdio, fake models
python s2g_mcp/server.py --transport http        # http://127.0.0.1:8000/mcp
npx -y @modelcontextprotocol/inspector --cli python s2g_mcp/server.py --method tools/list
```

With stdio the server waits for a client and prints nothing, so this is normal. Usually your client starts it.

The real models need a GPU, the BM25 index, and `LLAMA_PATH` and `SUFF_BASE_PATH` as for the runner.

```bash
python s2g_mcp/server.py --backend real --transport http
```

## Demo without a GPU (A5)

`--record FILE` saves every good tool call with its full input and output. `--replay FILE` answers from that file, so a laptop shows the real outputs without models, GPU or index. It only needs `mcp`.

```bash
# on Kaggle: run any client or agent on this server, every call is added to the file
python s2g_mcp/server.py --backend real --transport http --record demo_calls.jsonl

# on a laptop: the Inspector in the browser, or any other client
npx -y @modelcontextprotocol/inspector python s2g_mcp/server.py --replay demo_calls.jsonl
```

In the same process use `build_server(backend="real", record="demo_calls.jsonl")` and `build_server(replay="demo_calls.jsonl")`.

- One line per call: `tool`, `args` (with the defaults filled in), `result`, `meta` and `dataset`. Calls with an error are not saved. A second run adds to the same file.
- Replay only knows the calls in the file. All inputs must be the same, only spaces and line ends may differ. Any other call gives a tool error that lists some recorded inputs. For the demo, copy the inputs from the file.
- The timings in `meta` are those of the recorded call, and `s2g/replay` is true.
- `doc://{id}` works for the pages of the recorded searches. Use the same `--dataset` as in the recording.
- Do not measure time with replay or with the fake models.

## Client loop (A2)

One question, the same steps as `main_batch`. Import the helpers from the repo and do not rewrite them, because small text changes can change the answers.

```python
from inference_bm25 import (append_evidence_context, build_query_from_missing,
                            should_force_first_retrieval, update_task_with_evidence)

async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    if r.is_error:
        raise RuntimeError(r.content[0].text)
    return r.structured_content

async def s2g_loop(c, question, dataset, max_turns=4, k=6):
    evidence, seen = "", []
    task = f"Question: {question}\nContext:\n"
    for turn in range(max_turns + 1):
        v = await call(c, "judge", question=question, evidence=evidence)
        enough, gaps = v["sufficient"], v["gap_items"]
        if should_force_first_retrieval(turn, evidence, enough):
            enough, gaps = False, []
        if enough or turn == max_turns:
            break
        query = build_query_from_missing(question, gaps, dataset_name=dataset)
        pages = (await call(c, "search", query=query, k=k, exclude=seen))["pages"]
        ids = [p["id"] for p in pages]
        seen += ids
        new = (await call(c, "extract_evidence", question=question, page_ids=ids, gap_items=gaps))["evidence"]
        evidence = append_evidence_context(evidence, new)
        task = update_task_with_evidence(task, query, new)
    return (await call(c, "answer", task_content=task))["answer"]
```

The client makes these choices, not the server: the forced first search, the turn limit, the search query, and which pages to exclude. The judge is also called on the last turn, as in the repo.

## Strict batches (A2)

In fp16 an answer can change when a question runs in a different batch. Strict mode lets the server build the same batches as the runner. The batch data goes in `meta`, so agents never see it in the tool inputs:

```python
await c.call_tool("judge", args, meta={
    "s2g/group": "b0-t0",   # batch 0, turn 0. The same for every call of this batch
    "s2g/size": 8,          # number of calls in this batch
    "s2g/pos": 0,           # place in the batch, from 0
})
```

- The server waits until all `size` calls of one tool and group have arrived, then runs them in `pos` order.
- Run the 8 questions in step: all judge calls first, then search and extract for the questions that need more, then answer for the finished ones. Only then do you know `size`, because it gets smaller when questions finish.
- Keep the order of the questions inside the batch, and take the batches as in Task 1: questions 1 to 8, 9 to 16, and so on.
- If a call is missing, the whole group gets an error after 60 seconds (`--group_timeout`). A wrong size or a repeated place gives an error at once.
- Start the server with `--batch_mode strict`. Then every `judge`, `extract_evidence` and `answer` call needs these three values. The other batch modes ignore them.
- `strict_loop` in `s2g_team/mcp_check.py` is a small working example. With fake models it makes the same batches as the runner.
- `search` ignores this data, because it does not use the GPU.

## Timings (A2, A5)

Every successful result has these values in `r.meta`:

| Key | Meaning |
|---|---|
| `s2g/compute_ms` | run time of the whole batch |
| `s2g/wait_ms` | time this call waited for its batch and for the GPU |
| `s2g/batch_size` | number of calls in the batch |

Overhead per call = client time - `wait_ms` - `compute_ms`. For GPU time per question, divide `compute_ms` by `batch_size`, or a batch of 8 is counted 8 times.

You can also send `"s2g/qid"` in `meta`. The server writes it in its log, so you can match the log with your traces.

By default the log goes to stderr. With `--batch_log FILE` the server writes it to a file instead, one JSON line per batch. Search calls are in it too. `peak_gib` is the highest GPU memory since the server started, one value per GPU. Giampiero, tell Hossein if you need another field.

```json
{"tool": "judge", "batch_size": 2, "compute_ms": 812.4, "wait_ms": [30.1, 12.7], "qid": ["q1", "q2"], "group": null, "error": null, "time": 1797706983.12, "peak_gib": [12.5, 12.7]}
```

## Adding a search mode (A3)

Write one function per mode. The server calls it for `search`, and the tool input and output stay the same.

```python
def search_e5(query: str, k: int, exclude: list[str]) -> list[str]:
    """Return at most k page ids, best first, without the excluded ones."""
```

- The ids must be the ids of the BM25 corpus, because `extract_evidence` and `doc://` read the text from there.
- Remove the excluded pages before you cut to `k`. For `hybrid`, remove them before the rank fusion.
- `bm25` stays the authors' `bm25_search_batch`, unchanged.

## Notes for the agent (A4)

- Remove `raw_output` from results before you show them to the LLM.
- Each page in the search result has an `id`. For `page_ids`, the agent only has to copy these ids.
- For `judge` and `answer`, your code can build `evidence` and `task_content` from the results so far. Then the LLM does not have to copy long text.
- For the variant without the judge, leave `judge` out of the tool list you show to the LLM.

**How the agent gets its model (default).** The agent uses the same Llama-3-8B as the server, and the two T4s have no room for a second copy. So the agent runs in the same Python process as the server, with the in-memory client. Hossein gives you this function:

```python
from mcp import Client
from s2g_mcp.server import build_server, chat

async with Client(build_server()) as c:                   # the server must run in this process
    text = await chat(messages, max_new_tokens=256)       # uses the loaded Llama-3-8B, greedy
```

It waits in the same line as the tools, so the GPU never does two things at once, and it is not an MCP tool. With the fake models it always returns the same text.

You do not have to do anything to choose this. If you want another way, tell Hossein before 22 Dec.

## Server settings

| Setting | Values | Default |
|---|---|---|
| `--dataset` | `hotpotqa`, `2wikimultihopqa`, `triviaqa` | `hotpotqa` |
| `--backend` | `stub` (fake models, CPU), `real` | `stub` |
| `--transport` | `stdio`, `http` | `stdio` |
| `--port` | port for `http` | 8000 |
| `--judge_dir` | folder of a LoRA adapter | the released judge |
| `--platform` | runner switches for the GPU | chosen from the GPU, `--fp16 --t4x2` on 2 T4 |
| `--batch_mode` | `off`, `normal` (8 calls or 30 ms), `strict` | `normal` |
| `--max_batch`, `--max_wait_ms` | size and longest wait of a batch | 8, 30 |
| `--group_timeout` | seconds to wait for a full strict group | 60 |
| `--batch_log` | JSONL file for the batch log | none |

For in-memory, pass the same settings to `build_server`, for example `build_server(dataset="triviaqa", batch_mode="strict")`. Transport and port are not needed there, and the timeout is called `group_timeout_s`.

With `stub` you can test your code on a laptop without GPU, Java or the index. The fake answers are not real results.
