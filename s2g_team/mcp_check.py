"""Checks the MCP server with the real models (A1, Step 10). Loads the models once and writes check.json.

    python s2g_team/mcp_check.py --backend real --out runs/a1_check      # Kaggle, see kaggle/a1_server.ipynb
    python s2g_team/mcp_check.py --out check_stub --questions 0          # laptop, fake models

1. tools      every tool, the resource and the prompt over HTTP
2. batch      8 HTTP clients call the judge together: one batch of 8
3. chat       8 chats together
4. parity     strict mode on the first questions of Task 1: same judge texts, searches, evidence and answers
"""

import argparse
import asyncio
import contextlib
import gzip
import json
import logging
import os
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import uvicorn  # noqa: E402
from mcp import Client  # noqa: E402

from s2g_mcp import models  # noqa: E402
from s2g_mcp.server import build_server, chat  # noqa: E402

TASK1 = os.path.join(REPO_ROOT, "results", "runs", "hotpotqa_s2g_bm25_n1000_t4_k6_full")


# --------------------------------------------------------------------------- strict client loop
async def strict_loop(c, s2g, questions, batch, dataset="hotpotqa", max_turns=4, k=6, mode="bm25"):
    """One runner batch in step, on a server in strict mode. s2g is the inference_bm25 module (loop helpers).

    Returns one dict per question with answer, turns, task, judge_raw and seen (the page ids found). The calls of a
    batch are sent in a random order on purpose: the server must put them back in the order of the runner.
    mode: the search mode, bm25 (as the paper) or, with A3, e5 or hybrid.
    """
    async def together(tool, turn, args):
        async def one(pos, a):
            r = await c.call_tool(tool, a, meta={"s2g/group": f"b{batch}-t{turn}", "s2g/size": len(args),
                                                 "s2g/pos": pos, "s2g/qid": f"b{batch}"})
            if r.is_error:
                raise RuntimeError(r.content[0].text)
            return pos, r.structured_content
        calls = [one(pos, a) for pos, a in enumerate(args)]
        random.Random(turn).shuffle(calls)
        return [r for _, r in sorted(await asyncio.gather(*calls), key=lambda x: x[0])]

    state = [{"q": q, "evidence": "", "seen": [], "task": f"Question: {q}\nContext:\n", "judge_raw": []}
             for q in questions]
    active = state
    for turn in range(max_turns + 1):
        more, done = [], []
        verdicts = await together("judge", turn, [{"question": s["q"], "evidence": s["evidence"]} for s in active])
        for s, v in zip(active, verdicts):
            s["judge_raw"].append(v["raw_output"])
            s["turns"] = turn + 1
            enough, s["gaps"] = v["sufficient"], v["gap_items"]
            if s2g.should_force_first_retrieval(turn, s["evidence"], enough):
                enough, s["gaps"] = False, []
            (done if enough or turn == max_turns else more).append(s)
        for s in more:
            s["query"] = s2g.build_query_from_missing(s["q"], s["gaps"], dataset_name=dataset)
            r = await c.call_tool("search", {"query": s["query"], "k": k, "mode": mode, "exclude": s["seen"]})
            if r.is_error:
                raise RuntimeError(r.content[0].text)
            s["ids"] = [p["id"] for p in r.structured_content["pages"]]
            s["seen"] = s["seen"] + s["ids"]
        new = await together("extract_evidence", turn, [
            {"question": s["q"], "page_ids": s["ids"], "gap_items": s["gaps"]} for s in more])
        for s, e in zip(more, new):
            s["evidence"] = s2g.append_evidence_context(s["evidence"], e["evidence"])
            s["task"] = s2g.update_task_with_evidence(s["task"], s["query"], e["evidence"])
        for s, a in zip(done, await together("answer", turn, [{"task_content": s["task"]} for s in done])):
            s["answer"] = s2g.normalize_answer(a["answer"])
        active = more
        if not active:
            break
    return state


# --------------------------------------------------------------------------- the four checks
async def check_tools(url):
    async with Client(url) as c:
        tools = [t.name for t in (await c.list_tools()).tools]
        q = "Who directed the film Home Alone?"
        out = {"tools": tools, "ms": {}}

        async def call(tool, **args):
            r = await c.call_tool(tool, args)
            if r.is_error:
                raise RuntimeError(f"{tool}: {r.content[0].text}")
            out["ms"][tool] = r.meta["s2g/compute_ms"]
            return r.structured_content
        pages = (await call("search", query=q))["pages"]
        verdict = await call("judge", question=q)
        evidence = (await call("extract_evidence", question=q, page_ids=[p["id"] for p in pages],
                               gap_items=verdict["gap_items"]))["evidence"]
        answer = await call("answer", task_content=f"Question: {q}\nContext:\nQuery: {q}\nRetrieved Document: {evidence}\n")
        doc = json.loads((await c.read_resource(f"doc://{pages[0]['id']}")).contents[0].text)
        prompt = (await c.get_prompt("s2g_loop", {"question": q})).messages[0].content.text
        bad = await c.call_tool("search", {"query": "x", "k": "six"})
        out.update(titles=[p["title"] for p in pages], judge_raw=verdict["raw_output"], evidence=evidence,
                   answer=answer["answer"])
        out["ok"] = (tools == ["search", "extract_evidence", "judge", "answer"] and len(pages) == 6
                     and doc["id"] == pages[0]["id"] and q in prompt and bad.is_error)
        return out


async def check_batch(url, n=8):
    ready = asyncio.Barrier(n)  # all clients are connected before the first call

    async def client(i):
        async with Client(url) as c:
            await ready.wait()
            t = time.perf_counter()
            r = await c.call_tool("judge", {"question": f"Who directed film number {i}?"}, meta={"s2g/qid": f"batch{i}"})
            if r.is_error:
                raise RuntimeError(r.content[0].text)
            return (time.perf_counter() - t) * 1000, r.meta
    rs = await asyncio.gather(*[client(i) for i in range(n)])
    sizes = [m["s2g/batch_size"] for _, m in rs]
    overhead = [ms - m["s2g/compute_ms"] - m["s2g/wait_ms"] for ms, m in rs]
    return {"ok": sizes == [n] * n, "batch_sizes": sizes, "compute_ms": rs[0][1]["s2g/compute_ms"],
            "overhead_ms_per_call": round(sum(overhead) / n, 1)}


async def check_chat(n=8):
    words = ["red", "blue", "green", "black", "white", "pink", "brown", "grey"][:n]
    t = time.perf_counter()
    out = await asyncio.gather(*[chat([{"role": "system", "content": "You repeat words."},
                                       {"role": "user", "content": "Say the word blue."},
                                       {"role": "assistant", "content": "blue"},
                                       {"role": "user", "content": f"Say the word {w}."}], max_new_tokens=16)
                                 for w in words])
    return {"ok": all(out), "right_word": sum(w in o.lower() for w, o in zip(words, out)), "of": n,
            "seconds": round(time.perf_counter() - t, 2), "texts": out}


def load_reference(folder, n):
    """The first n questions of a runner experiment, in order, from its committed files."""
    import pandas as pd

    df = pd.read_csv(os.path.join(folder, "predictions.csv.gz"), keep_default_na=False)
    refs = []
    for _, rows in df[df["ID"].isin(df["ID"].drop_duplicates()[:n])].groupby("ID", sort=False):
        last = rows.sort_values("Turn").iloc[-1]
        task = last["Reasoner Task Content"]
        refs.append({"id": last["ID"], "q": task[len("Question: "):task.index("\nContext:\n")], "task": task,
                     "turns": int(last["Turn"]), "answer": str(last["Reasoner Answer"]), "gold": last["Gold Answer"],
                     "judge_raw": []})
    by_question = {r["q"]: r for r in refs}
    with gzip.open(os.path.join(folder, "judge_log.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "verdict" in r and r["question"] in by_question:
                by_question[r["question"]]["judge_raw"].append(r["raw"])
    return refs


async def check_parity(c, s2g, refs, batch_size=8):
    """The same batches as the runner: questions 1 to 8, 9 to 16 and so on."""
    same = {"answer": 0, "turns": 0, "task": 0, "judge_raw": 0}
    different, seconds = [], []
    for b, i in enumerate(range(0, len(refs), batch_size)):
        batch, t = refs[i:i + batch_size], time.perf_counter()
        ours = await strict_loop(c, s2g, [r["q"] for r in batch], b)
        seconds.append(round(time.perf_counter() - t, 1))
        for o, r in zip(ours, batch):
            equal = {key: o[key] == r[key] for key in same}
            for key in same:
                same[key] += equal[key]
            if not all(equal.values()):
                different.append({"id": r["id"], "equal": equal,  # in every list: ours first, then the runner
                                  "answers": [o["answer"], r["answer"]], "turns": [o["turns"], r["turns"]],
                                  "judge_raw": [{"turn": t + 1, "texts": [x, y]} for t, (x, y)
                                                in enumerate(zip(o["judge_raw"], r["judge_raw"])) if x != y]})
        print(f"[mcp_check] parity batch {b + 1}: {seconds[-1]} s, same so far {same} of {i + len(batch)}", flush=True)
    return {"ok": all(v == len(refs) for v in same.values()), "questions": len(refs), "same": same,
            "seconds_per_batch": seconds, "different": different}


# --------------------------------------------------------------------------- main
@contextlib.asynccontextmanager
async def serve_http(server, port):
    """Run the server over HTTP in this process. Gives the URL for the clients."""
    app = server.streamable_http_app()
    logging.getLogger().setLevel(logging.WARNING)  # no line per HTTP request
    http = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(http.serve())
    while not http.started:
        if serving.done():
            raise RuntimeError(f"the HTTP server did not start on port {port}")
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        http.should_exit = True
        await asyncio.gather(serving, return_exceptions=True)


async def run(a):
    os.makedirs(a.out, exist_ok=True)
    batch_log = os.path.join(a.out, "batches.jsonl")
    settings = dict(backend=a.backend, dataset="hotpotqa", platform=a.platform, batch_log=batch_log)
    t = time.perf_counter()
    m = models.load_all(a.backend, "hotpotqa", "", a.platform)  # the servers below share these models
    report = {"backend": a.backend, "load_seconds": round(time.perf_counter() - t, 1), "checks": {}}
    if a.backend == "real":
        report["index_gib"], report["index_seconds"] = models.read_index_once()
        print(f"[mcp_check] read the index: {report['index_gib']} GiB in {report['index_seconds']} s", flush=True)

    async def check(name, coroutine):
        print(f"[mcp_check] {name} ...", flush=True)
        t = time.perf_counter()
        try:
            r = await coroutine
        except Exception as e:  # go on, so one problem does not hide the others
            r = {"ok": False, "error": repr(e)}
        r["seconds"] = r.get("seconds", round(time.perf_counter() - t, 1))
        report["checks"][name] = r
        print(f"[mcp_check] {name}: {'OK' if r['ok'] else 'NOT OK'} {json.dumps(r, ensure_ascii=False)}", flush=True)
        with open(os.path.join(a.out, "check.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    # Over HTTP, normal mode. A long wait, so slow connections cannot split the batch of 8.
    async with serve_http(build_server(**settings, max_wait_ms=500), a.port) as url:
        await check("tools", check_tools(url))
        await check("batch", check_batch(url))
        await check("chat", check_chat())

    if a.questions:
        async with Client(build_server(**settings, batch_mode="strict")) as c:
            await check("parity", check_parity(c, m.s2g, load_reference(a.reference, a.questions)))
    report["peak_gib"] = m.peak_gib()
    report["ok"] = all(r["ok"] for r in report["checks"].values())
    with open(os.path.join(a.out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[mcp_check] peak GiB {report['peak_gib']}, load {report['load_seconds']} s")
    print("[mcp_check]", "ALL OK" if report["ok"] else "SOMETHING IS NOT OK, look at check.json", flush=True)
    return report["ok"]


def main():
    p = argparse.ArgumentParser(description="Check the S2G-RAG MCP server")
    p.add_argument("--backend", choices=["stub", "real"], default="stub")
    p.add_argument("--platform", default="auto")
    p.add_argument("--out", required=True, help="folder for check.json and batches.jsonl")
    p.add_argument("--questions", type=int, default=16, help="questions for the parity check, 0 = skip it")
    p.add_argument("--reference", default=TASK1, help="run folder to compare with (default: Task 1)")
    p.add_argument("--port", type=int, default=8000)
    sys.exit(0 if asyncio.run(run(p.parse_args())) else 1)


if __name__ == "__main__":
    main()
