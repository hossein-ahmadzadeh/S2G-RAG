"""A2: the paper's loop as an MCP client. Parity with the runner and the cost of each transport (Table A1).

    # Kaggle, see kaggle/a1_server.ipynb (JOB = "a2"): two processes, because a stdio server loads its own models
    python s2g_team/a2_client.py --backend real --out runs/a2 --parts strict,normal,http
    python s2g_team/a2_client.py --backend real --out runs/a2 --parts stdio
    # laptop, fake models
    python s2g_team/a2_client.py --out a2_stub --questions 8 --parts strict,normal,http
    python s2g_team/a2_client.py --out a2_stub --questions 8 --parts stdio
    # only rebuild the table from the files in --out
    python s2g_team/a2_client.py --out runs/a2 --parts ""
    # A3: the same loop with another search mode; the server needs E5_INDEX_DIR (see s2g_mcp/e5_search.py)
    python s2g_team/a2_client.py --backend real --out runs/a3_e5 --questions 1000 --parts strict --mode e5

All parts answer the first --questions questions of Task 1 and are compared with Task 1 (results/runs/..._full).

    strict   in-memory, server in strict mode: the runner's batches (questions 1-8, 9-16, ...), strict_loop of mcp_check
    normal   in-memory, server in normal mode: 8 questions at a time, calls batched as they arrive
    http     as normal, over streamable HTTP on localhost
    stdio    as normal, over stdio: the server is a child process with its own models

The row "runner against runner" needs no GPU: it compares the first judge texts of two committed runner runs whose
first judge call has the same input (Task 1 and Task 6, no extractor).

Files in --out:
    answers_<part>.jsonl   one line per question: answer, turns, task content, all judge texts, page ids seen, seconds
    calls_<part>.jsonl     one line per tool call: client ms and the server's compute_ms, wait_ms, batch_size
    batches_<part>.jsonl   the server's batch log
    a2.json, table_a1.md   Table A1, rebuilt from the files after every part
"""

import argparse
import asyncio
import collections
import contextlib
import json
import os
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "s2g_team"))

from mcp import Client, StdioServerParameters  # noqa: E402

from mcp_check import TASK1, load_reference, serve_http, strict_loop  # noqa: E402
from s2g_mcp import models  # noqa: E402
from s2g_mcp.server import build_server  # noqa: E402

PARTS = ("strict", "normal", "http", "stdio")
TRANSPORTS = {"normal": "in-memory", "http": "HTTP", "stdio": "stdio"}  # the normal-mode parts, one per transport
SECOND_RUNNER = os.path.join(REPO_ROOT, "results", "runs", "hotpotqa_s2g_bm25_n1000_t4_k6_noext")
SERVER = os.path.join(REPO_ROOT, "s2g_mcp", "server.py")
COMPARED = ("answer", "turns", "task", "judge_raw")
# The Llama 3.2 chat template writes today's date into the judge prompt. Task 1 ran on this day, so the real judge
# gets this date too; otherwise the judge input differs from Task 1 by the date line.
JUDGE_DATE = "12 Dec 2026"


def fix_judge_date(s2g, date=JUDGE_DATE):
    """Make every judge prompt carry `date`. Returns a test prompt, after checking that it has the date."""
    tok = s2g.gate_tokenizer
    if getattr(tok, "_s2g_judge_date", None) != date:
        original = getattr(tok, "_s2g_original_template", tok.apply_chat_template)

        def apply_chat_template(*args, **kwargs):
            return original(*args, **{**kwargs, "date_string": date})
        tok.apply_chat_template = apply_chat_template
        tok._s2g_original_template, tok._s2g_judge_date = original, date
    prompt = tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False)
    if date not in prompt:
        raise RuntimeError(f"the judge prompt does not show the date {date}:\n{prompt[:500]}")
    return prompt


# --------------------------------------------------------------------------- client side
class TimedClient:
    """Wraps an MCP client: every successful call is timed and written to calls (a list of dicts)."""

    def __init__(self, client, calls):
        self.client, self.calls = client, calls

    async def call_tool(self, tool, args, meta=None):
        t = time.perf_counter()
        r = await self.client.call_tool(tool, args, meta=meta)
        ms = (time.perf_counter() - t) * 1000
        if not r.is_error:
            server = {k.removeprefix("s2g/"): v for k, v in (r.meta or {}).items() if k.startswith("s2g/")}
            self.calls.append({"qid": (meta or {}).get("s2g/qid"), "tool": tool, "ms": round(ms, 2), **server})
        return r


async def client_loop(c, s2g, question, qid, dataset="hotpotqa", max_turns=4, k=6, mode="bm25"):
    """The loop of docs/mcp_tools.md for one question, keeping what parity compares.

    Same steps as main_batch: the judge speaks first (also on empty evidence), a "sufficient" at turn 0 still forces
    one search, the pages already seen are excluded, the judge is also called on the last turn, then one answer.
    """
    async def call(tool, **args):
        r = await c.call_tool(tool, args, meta={"s2g/qid": qid})
        if r.is_error:
            raise RuntimeError(f"{tool}: {r.content[0].text}")
        return r.structured_content

    evidence, seen, judge_raw = "", [], []
    task = f"Question: {question}\nContext:\n"
    for turn in range(max_turns + 1):
        v = await call("judge", question=question, evidence=evidence)  # the evidence as one text
        judge_raw.append(v["raw_output"])
        enough, gaps = v["sufficient"], v["gap_items"]
        if s2g.should_force_first_retrieval(turn, evidence, enough):
            enough, gaps = False, []
        if enough or turn == max_turns:
            break
        query = s2g.build_query_from_missing(question, gaps, dataset_name=dataset)
        ids = [p["id"] for p in (await call("search", query=query, k=k, mode=mode, exclude=seen))["pages"]]
        seen += ids
        new = (await call("extract_evidence", question=question, page_ids=ids, gap_items=gaps))["evidence"]
        evidence = s2g.append_evidence_context(evidence, new)
        task = s2g.update_task_with_evidence(task, query, new)  # also holds the queries, as in Task 1
    answer = (await call("answer", task_content=task))["answer"]
    return {"answer": s2g.normalize_answer(answer), "turns": turn + 1, "task": task, "judge_raw": judge_raw,
            "seen": seen}


async def run_strict(c, s2g, refs, mode, batch_size=8):
    rows = []
    for b, i in enumerate(range(0, len(refs), batch_size)):
        batch, t = refs[i:i + batch_size], time.perf_counter()
        out = await strict_loop(c, s2g, [r["q"] for r in batch], b, mode=mode)
        seconds = round((time.perf_counter() - t) / len(batch), 2)  # the batch's time, shared
        rows += [{"qid": r["id"], **{key: o[key] for key in COMPARED}, "seen": o["seen"], "seconds": seconds}
                 for r, o in zip(batch, out)]
        print(f"[a2] strict batch {b + 1}: {len(rows)} of {len(refs)} questions", flush=True)
    return rows


async def run_normal(c, s2g, refs, mode, workers=8):
    """workers questions at a time on one shared client; a worker takes the next question when it is done."""
    todo, rows = collections.deque(refs), []

    async def worker():
        while todo:
            ref, t = todo.popleft(), time.perf_counter()
            row = {"qid": ref["id"]}
            try:
                row.update(await client_loop(c, s2g, ref["q"], ref["id"], mode=mode))
            except Exception as e:  # count it and go on
                row["error"] = repr(e)
            row["seconds"] = round(time.perf_counter() - t, 2)
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"[a2] {len(rows)} of {len(refs)} questions", flush=True)
    await asyncio.gather(*[worker() for _ in range(workers)])
    order = {r["id"]: i for i, r in enumerate(refs)}
    return sorted(rows, key=lambda r: order[r["qid"]])


@contextlib.asynccontextmanager
async def open_client(part, a, batch_log):
    if part == "stdio":
        args = [SERVER, "--backend", a.backend, "--batch_mode", "normal", "--platform", a.platform,
                "--batch_log", batch_log]
        # the child needs LLAMA_PATH and the rest; mcp only passes a few variables by default
        params = StdioServerParameters(command=sys.executable, args=args, env=dict(os.environ), cwd=REPO_ROOT)
        async with Client(params) as c:
            yield c
        return
    server = build_server(a.backend, platform=a.platform, batch_mode="strict" if part == "strict" else "normal",
                          batch_log=batch_log)
    if part == "http":
        async with serve_http(server, a.port) as url, Client(url) as c:
            yield c
    else:
        async with Client(server) as c:
            yield c


async def run_part(part, a, s2g, refs, judge_date=None):
    batch_log = os.path.join(a.out, f"batches_{part}.jsonl")
    for name in (batch_log, os.path.join(a.out, f"calls_{part}.jsonl"), os.path.join(a.out, f"answers_{part}.jsonl")):
        if os.path.exists(name):
            os.remove(name)  # a new run of a part replaces the old one
    calls = []
    async with open_client(part, a, batch_log) as raw:
        c = TimedClient(raw, calls)
        t = time.perf_counter()
        rows = await (run_strict(c, s2g, refs, a.mode) if part == "strict" else run_normal(c, s2g, refs, a.mode))
        seconds = time.perf_counter() - t
    write_jsonl(os.path.join(a.out, f"calls_{part}.jsonl"), calls)
    write_jsonl(os.path.join(a.out, f"answers_{part}.jsonl"), rows)
    with open(os.path.join(a.out, f"part_{part}.json"), "w", encoding="utf-8") as f:
        json.dump({"part": part, "backend": a.backend, "questions": len(refs), "seconds": round(seconds, 1),
                   "judge_date": judge_date, "mode": a.mode}, f)
    print(f"[a2] {part}: {len(rows)} questions in {seconds:.1f} s, {sum('error' in r for r in rows)} errors", flush=True)


# --------------------------------------------------------------------------- Table A1 from the files
def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def percentile(values, p):
    values = sorted(values)
    return round(values[max(0, -(-len(values) * p // 100) - 1)], 2) if values else None


def scores(answer, gold):
    from utils.evaluation import compute_f1_multiple, ensure_list, exact_match_multiple

    golds = ensure_list(gold)
    return (float(bool(exact_match_multiple(answer, golds))) if answer else 0.0), compute_f1_multiple(answer, golds)


def paired_ci(diffs, n_boot=10000, seed=0):
    """95% percentile interval of the mean of paired differences (ours minus the runner), in points."""
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(100 * means[int(0.025 * n_boot)], 1), round(100 * means[int(0.975 * n_boot) - 1], 1)]


def compare(refs, rows):
    """One row of Table A1: the client's answers against the runner's, question by question."""
    by_id = {r["qid"]: r for r in rows}
    ok = [(ref, by_id[ref["id"]]) for ref in refs if ref["id"] in by_id and "error" not in by_id[ref["id"]]]
    same = {key: sum(o[key] == ref[key] for ref, o in ok) for key in COMPARED}
    same["first_judge"] = sum(o["judge_raw"][:1] == ref["judge_raw"][:1] for ref, o in ok)
    ours = [scores(o["answer"], ref["gold"]) for ref, o in ok]
    theirs = [scores(ref["answer"], ref["gold"]) for ref, _ in ok]
    n = len(ok)
    out = {"questions": n, "errors": len(refs) - n, "same": same,
           "identical_answers_pct": round(100 * same["answer"] / n, 1) if n else None,
           "different": [{"id": ref["id"], "answers": [o["answer"], ref["answer"]], "turns": [o["turns"], ref["turns"]],
                          "same": {key: o[key] == ref[key] for key in COMPARED}}
                         for ref, o in ok if any(o[key] != ref[key] for key in COMPARED)]}
    if n:
        for i, name in enumerate(("EM", "F1")):
            out[name] = round(100 * sum(s[i] for s in ours) / n, 1)
            out[f"runner_{name}"] = round(100 * sum(s[i] for s in theirs) / n, 1)
            out[f"{name}_diff_ci"] = paired_ci([x[i] - y[i] for x, y in zip(ours, theirs)])
    return out


def runner_vs_runner(n):
    """First judge text of Task 1 against Task 6 (no extractor): same input at turn 0, another Kaggle session."""
    a, b = load_reference(TASK1, 1000), load_reference(SECOND_RUNNER, 1000)
    same = [x["judge_raw"][:1] == y["judge_raw"][:1] for x, y in zip(a, b)]
    return {"questions": n, "same": {"first_judge": sum(same[:n])}, "all_1000": {"first_judge": sum(same), "of": len(same)},
            "note": "Task 6 changes the evidence, so only the first judge text can be compared"}


def transport(calls, rows):
    """Overhead of one transport. The share is of the time one question takes from its first to its last call."""
    over = [c["ms"] - c["wait_ms"] - c["compute_ms"] for c in calls]
    done = [r for r in rows if "error" not in r]
    n, latency = len(done), sum(r["seconds"] for r in done) / max(1, len(done))
    per_question_s = sum(over) / 1000 / max(1, n)
    return {"calls": len(calls), "client_ms_p50": percentile([c["ms"] for c in calls], 50),
            "overhead_ms_mean": round(sum(over) / len(over), 2) if over else None,
            "overhead_ms_p50": percentile(over, 50), "overhead_ms_p95": percentile(over, 95),
            "overhead_s_per_question": round(per_question_s, 3), "question_latency_s": round(latency, 2),
            "overhead_share_pct": round(100 * per_question_s / latency, 2) if latency else None,
            "by_tool_overhead_ms_p50": {t: percentile([o for o, c in zip(over, calls) if c["tool"] == t], 50)
                                        for t in ("search", "judge", "extract_evidence", "answer")}}


def build_table(out, n, reference=TASK1):
    refs = load_reference(reference, n)
    report = {"questions": n, "reference": os.path.relpath(reference, REPO_ROOT),
              "rows": {"runner against runner": runner_vs_runner(n)}, "transports": {}}
    for part in PARTS:
        path = os.path.join(out, f"answers_{part}.jsonl")
        if not os.path.exists(path):
            continue
        meta = json.load(open(os.path.join(out, f"part_{part}.json"), encoding="utf-8"))
        rows = read_jsonl(path)
        row = compare(refs, rows)
        row["seconds_per_question"] = round(meta["seconds"] / meta["questions"], 2)
        row["backend"] = meta["backend"]
        row["judge_date"] = meta.get("judge_date")  # None: the date was not fixed (fake models, or older runs)
        report["rows"][f"client {part}" if part in ("strict", "normal") else f"client normal, {part}"] = row
        if part in TRANSPORTS:
            report["transports"][TRANSPORTS[part]] = transport(read_jsonl(os.path.join(out, f"calls_{part}.jsonl")), rows)
    with open(os.path.join(out, "a2.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "table_a1.md"), "w", encoding="utf-8") as f:
        f.write(markdown(report))
    return report


def markdown(rep):
    n = rep["questions"]
    lines = [f"Table A1, first {n} questions of Task 1 (HotpotQA). Differences: client minus Task 1, paired 95% "
             "bootstrap interval (10,000 resamples, seed 0).", "",
             "| Row | Identical answers | Identical first judge text | Identical judge texts | EM | F1 | "
             "EM diff CI | F1 diff CI | s per question (wall time / questions) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rep["rows"].items():
        m = r["questions"]
        if "answer" not in r["same"]:
            lines.append(f"| {name} | n/a | {r['same']['first_judge']}/{m} | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(f"| {name} | {r['same']['answer']}/{m} | {r['same']['first_judge']}/{m} | {r['same']['judge_raw']}/{m}"
                     f" | {r.get('EM')} (Task 1 {r.get('runner_EM')}) | {r.get('F1')} (Task 1 {r.get('runner_F1')})"
                     f" | {r.get('EM_diff_ci')} | {r.get('F1_diff_ci')} | {r['seconds_per_question']} |")
    dates = {name: r.get("judge_date") for name, r in rep["rows"].items() if name != "runner against runner"}
    lines += ["", "Date in the judge prompt: " + "; ".join(f"{n}: {d or 'not fixed (day of the run)'}" for n, d in dates.items())
              + f". Task 1 ran on {JUDGE_DATE}."]
    rr = rep["rows"]["runner against runner"]["all_1000"]
    lines += ["", f"Runner against runner on all 1000 questions: {rr['first_judge']}/{rr['of']} identical first judge "
              "texts (Task 1 against Task 6, which has the same first judge input).", ""]
    if rep["transports"]:
        lines += ["| Transport | Calls | Client ms (median) | Overhead ms per call (mean / median / p95) | "
                  "Overhead s per question | Share of one question's time |", "|---|---|---|---|---|---|"]
        for name, t in rep["transports"].items():
            lines.append(f"| {name} | {t['calls']} | {t['client_ms_p50']} | {t['overhead_ms_mean']} / "
                         f"{t['overhead_ms_p50']} / {t['overhead_ms_p95']} | {t['overhead_s_per_question']} | "
                         f"{t['overhead_share_pct']}% |")
        lines += ["", "Overhead per call = client time - wait_ms - compute_ms (from the server's result meta)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main
async def run(a):
    parts = [p.strip() for p in a.parts.split(",") if p.strip()]
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        raise SystemExit(f"unknown parts {unknown}, use some of: {', '.join(PARTS)}")
    if a.backend == "real" and "stdio" in parts and len(parts) > 1:
        raise SystemExit("with the real models, run stdio alone: its server loads its own copy of the models")
    os.makedirs(a.out, exist_ok=True)
    refs = load_reference(a.reference, a.questions)
    judge_date = None
    if parts == ["stdio"]:  # this process only needs the loop helpers, the models are in the child
        s2g = models.load_all("stub").s2g if a.backend == "stub" else models._authors_module()
    elif parts:
        s2g = models.load_all(a.backend, "hotpotqa", "", a.platform).s2g
        if a.backend == "real":
            if a.judge_date:
                fix_judge_date(s2g, a.judge_date)
                judge_date = a.judge_date
                print(f"[a2] judge prompts carry the date {judge_date}, as in Task 1", flush=True)
            gib, seconds = models.read_index_once()
            print(f"[a2] read the index: {gib} GiB in {seconds} s", flush=True)
    for part in parts:
        print(f"[a2] {part} ...", flush=True)
        # stdio: the server is another process with its own judge, so the date is not fixed there
        await run_part(part, a, s2g, refs, None if part == "stdio" else judge_date)
    report = build_table(a.out, a.questions, a.reference)
    print(markdown(report), flush=True)
    return all(r.get("errors", 0) == 0 for r in report["rows"].values())


def main():
    p = argparse.ArgumentParser(description="A2: S2G-RAG loop as an MCP client, parity and transports (Table A1)")
    p.add_argument("--backend", choices=["stub", "real"], default="stub")
    p.add_argument("--platform", default="auto")
    p.add_argument("--out", required=True, help="folder for the answers, calls, a2.json and table_a1.md")
    p.add_argument("--questions", type=int, default=100, help="the first N questions of Task 1")
    p.add_argument("--parts", default="strict,normal,http", help=f"some of {','.join(PARTS)}; stdio alone with real models")
    p.add_argument("--reference", default=TASK1, help="runner run folder to compare with (default: Task 1)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mode", choices=["bm25", "e5", "hybrid"], default="bm25",
                   help="search mode (A3); e5 and hybrid need E5_INDEX_DIR, see s2g_mcp/e5_search.py")
    p.add_argument("--judge_date", default=JUDGE_DATE,
                   help=f"real models: date in the judge prompt (default {JUDGE_DATE}, the day of Task 1); \"\" = today")
    sys.exit(0 if asyncio.run(run(p.parse_args())) else 1)


if __name__ == "__main__":
    main()
