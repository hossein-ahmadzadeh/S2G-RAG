"""Throughput of the MCP server with many clients (A1, Step 11, experiment A-E3).

    python s2g_team/mcp_throughput.py --backend real --out runs/a1_throughput     # Kaggle, see kaggle/a1_server.ipynb
    python s2g_team/mcp_throughput.py --out tp_stub --questions 8                 # laptop, fake models

Every setting is a number of clients and the batcher on or off, e.g. 8on. All settings answer the same first questions
of Task 1. Every client has its own HTTP connection and takes the next question when it is done with one. The
models load once. Files in --out:

    throughput.json           one row per setting, written after each setting
    calls.jsonl               one line per tool call, as the client sees it
    answers.jsonl             one line per question
    batches_<setting>.jsonl   the server's batch log
"""

import argparse
import asyncio
import collections
import json
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "s2g_team"))

from mcp import Client  # noqa: E402

from mcp_check import TASK1, load_reference, serve_http  # noqa: E402
from s2g_mcp import models  # noqa: E402
from s2g_mcp.server import build_server  # noqa: E402

SETTINGS = "8on,8off,4on,4off,1on,1off"  # the most important ones first


def parse_settings(text):
    """"8on,1off" -> [("8on", 8, True), ("1off", 1, False)]"""
    out = []
    for name in text.split(","):
        name = name.strip()
        n = name.removesuffix("on").removesuffix("off")
        if not n.isdigit() or int(n) < 1 or name not in (n + "on", n + "off"):
            raise ValueError(f"a setting looks like 8on or 4off, not '{name}'")
        out.append((name, int(n), name.endswith("on")))
    return out


def percentile(values, p):
    """The smallest value that is at least as large as p percent of all values."""
    values = sorted(values)
    return round(values[max(0, -(-len(values) * p // 100) - 1)], 1) if values else None


class GpuMonitor:
    """Asks nvidia-smi once per second how busy every GPU is."""

    def __enter__(self):
        try:
            self.process = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.process = None
        return self

    def __exit__(self, *_):
        values = collections.defaultdict(list)
        if self.process:
            self.process.terminate()
            for line in self.process.communicate()[0].splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and all(x.isdigit() for x in parts):
                    values[int(parts[0])].append(int(parts[1]))
        self.mean = [round(sum(values[i]) / len(values[i]), 1) for i in sorted(values)]


async def answer_question(call, s2g, question, dataset="hotpotqa", max_turns=4, k=6):
    """The client loop of docs/mcp_tools.md. Returns the normalized answer and the number of turns."""
    evidence, seen = "", []
    task = f"Question: {question}\nContext:\n"
    for turn in range(max_turns + 1):
        v = await call("judge", question=question, evidence=evidence)
        enough, gaps = v["sufficient"], v["gap_items"]
        if s2g.should_force_first_retrieval(turn, evidence, enough):
            enough, gaps = False, []
        if enough or turn == max_turns:
            break
        query = s2g.build_query_from_missing(question, gaps, dataset_name=dataset)
        ids = [p["id"] for p in (await call("search", query=query, k=k, exclude=seen))["pages"]]
        seen += ids
        new = (await call("extract_evidence", question=question, page_ids=ids, gap_items=gaps))["evidence"]
        evidence = s2g.append_evidence_context(evidence, new)
        task = s2g.update_task_with_evidence(task, query, new)
    return s2g.normalize_answer((await call("answer", task_content=task))["answer"]), turn + 1


async def run_clients(url, n_clients, refs, s2g):
    """Returns (seconds, calls, answers). calls and answers are lists of dicts."""
    todo, calls, answers = collections.deque(refs), [], []
    ready = asyncio.Barrier(n_clients + 1)

    async def client(number):
        async with Client(url) as c:
            await ready.wait()  # everybody is connected before the clock starts
            while todo:
                ref = todo.popleft()

                async def call(tool, **args):
                    t = time.perf_counter()
                    r = await c.call_tool(tool, args, meta={"s2g/qid": ref["id"]})
                    ms = (time.perf_counter() - t) * 1000
                    if r.is_error:
                        raise RuntimeError(f"{tool}: {r.content[0].text}")
                    calls.append({"client": number, "qid": ref["id"], "tool": tool, "ms": round(ms, 2),
                                  **{key.removeprefix("s2g/"): v for key, v in r.meta.items() if key.startswith("s2g/")}})
                    return r.structured_content
                t = time.perf_counter()
                row = {"qid": ref["id"]}
                try:
                    row["answer"], row["turns"] = await answer_question(call, s2g, ref["q"])
                except Exception as e:  # count it and go on with the next question
                    row["error"] = repr(e)
                row["seconds"] = round(time.perf_counter() - t, 2)
                answers.append(row)
    clients = [asyncio.create_task(client(i)) for i in range(n_clients)]
    waiting = asyncio.create_task(ready.wait())
    await asyncio.wait([waiting, *clients], return_when=asyncio.FIRST_COMPLETED)
    if not waiting.done():  # a client stopped before the start
        waiting.cancel()
        for c in clients:
            c.cancel()
        raise next((e for e in await asyncio.gather(*clients, return_exceptions=True)
                    if not isinstance(e, asyncio.CancelledError)), RuntimeError("a client could not connect"))
    t = time.perf_counter()
    await asyncio.gather(*clients)
    return time.perf_counter() - t, calls, answers


def summarize(name, n_clients, batcher, seconds, calls, answers, batches, refs, s2g, gpu_percent):
    by_id = {r["id"]: r for r in refs}
    done = [a for a in answers if "error" not in a]

    def correct(a):  # as in the runner
        gold = s2g.safe_literal_eval(by_id[a["qid"]]["gold"])
        return bool(s2g.exact_match_multiple(a["answer"], gold)) if a["answer"] else False
    tools = {}
    for tool in ("search", "judge", "extract_evidence", "answer"):
        ms = [c["ms"] for c in calls if c["tool"] == tool]
        rows = [b for b in batches if b["tool"] == tool]
        tools[tool] = {"calls": len(ms), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95),
                       "batches": len(rows), "compute_seconds": round(sum(b["compute_ms"] for b in rows) / 1000, 1),
                       "mean_batch": round(sum(b["batch_size"] for b in rows) / len(rows), 2) if rows else None}
    ms = [c["ms"] for c in calls]
    overhead = [c["ms"] - c["wait_ms"] - c["compute_ms"] for c in calls]
    gpu_seconds = sum(t["compute_seconds"] for tool, t in tools.items() if tool != "search")
    return {
        "setting": name, "clients": n_clients, "batcher": batcher, "questions": len(done),
        "errors": len(answers) - len(done), "seconds": round(seconds, 1),
        "questions_per_hour": round(len(done) / seconds * 3600, 1),
        "seconds_per_question_p50": percentile([a["seconds"] for a in done], 50),
        "call_p50_ms": percentile(ms, 50), "call_p95_ms": percentile(ms, 95),
        "overhead_p50_ms": percentile(overhead, 50),
        "gpu_batch_share": round(gpu_seconds / seconds, 3),  # part of the time in which a GPU batch was running
        "gpu_percent": gpu_percent,                          # mean of nvidia-smi, per GPU
        "EM": round(100 * sum(map(correct, done)) / len(done), 1) if done else None,
        "same_answer_as_task1": sum(a["answer"] == by_id[a["qid"]]["answer"] for a in done),
        "tools": tools,
    }


async def run(a):
    settings = parse_settings(a.settings)
    os.makedirs(a.out, exist_ok=True)
    t = time.perf_counter()
    m = models.load_all(a.backend, "hotpotqa", "", a.platform)
    report = {"backend": a.backend, "load_seconds": round(time.perf_counter() - t, 1), "n_questions": a.questions,
              "max_batch": 8, "max_wait_ms": 30, "task1_questions_per_hour": 326, "settings": []}
    if a.backend == "real":
        report["index_gib"], report["index_seconds"] = models.read_index_once()
        print(f"[throughput] read the index: {report['index_gib']} GiB in {report['index_seconds']} s", flush=True)
    refs = load_reference(a.reference, a.questions + 8)
    refs, extra = refs[:a.questions], refs[a.questions:]

    async def measure(name, n_clients, batcher, questions, port):
        log = os.path.join(a.out, f"batches_{name}.jsonl")
        if os.path.exists(log):
            os.remove(log)  # the server appends
        server = build_server(a.backend, platform=a.platform, batch_mode="normal" if batcher else "off", batch_log=log)
        async with serve_http(server, port) as url:
            with GpuMonitor() as gpu:
                seconds, calls, answers = await run_clients(url, n_clients, questions, m.s2g)
        with open(log, encoding="utf-8") as f:
            batches = [json.loads(line) for line in f]
        return calls, answers, summarize(name, n_clients, batcher, seconds, calls, answers, batches, questions,
                                         m.s2g, gpu.mean)

    if extra:  # the first GPU calls are slower, so some other questions go first and are not counted
        _, _, row = await measure("warmup", 8, True, extra, a.port)
        print(f"[throughput] warm-up: {row['seconds']} s, errors {row['errors']}", flush=True)
    with open(os.path.join(a.out, "calls.jsonl"), "w", encoding="utf-8") as calls_file, \
            open(os.path.join(a.out, "answers.jsonl"), "w", encoding="utf-8") as answers_file:
        for i, (name, n_clients, batcher) in enumerate(settings):
            calls, answers, row = await measure(name, n_clients, batcher, refs, a.port + 1 + i)
            for file, rows in ((calls_file, calls), (answers_file, answers)):
                file.writelines(json.dumps({"setting": name, **x}, ensure_ascii=False) + "\n" for x in rows)
                file.flush()
            report["settings"].append(row)
            report["peak_gib"] = m.peak_gib()
            with open(os.path.join(a.out, "throughput.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"[throughput] {name}: {json.dumps(row)}", flush=True)
    errors = sum(r["errors"] for r in report["settings"])
    print("[throughput]", "ALL DONE" if not errors else f"DONE, but {errors} questions failed", flush=True)
    return not errors


def main():
    p = argparse.ArgumentParser(description="Throughput of the S2G-RAG MCP server")
    p.add_argument("--backend", choices=["stub", "real"], default="stub")
    p.add_argument("--platform", default="auto")
    p.add_argument("--out", required=True)
    p.add_argument("--questions", type=int, default=100, help="the first N questions of Task 1, at most 992")
    p.add_argument("--settings", default=SETTINGS, help=f"default: {SETTINGS}")
    p.add_argument("--reference", default=TASK1, help="run folder with the questions (default: Task 1)")
    p.add_argument("--port", type=int, default=8000)
    sys.exit(0 if asyncio.run(run(p.parse_args())) else 1)


if __name__ == "__main__":
    main()
