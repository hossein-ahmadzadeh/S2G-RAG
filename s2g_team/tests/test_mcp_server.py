"""CPU tests for s2g_mcp/server.py with the stub backend: in-memory, stdio and HTTP.

    python -m pytest s2g_team/tests/test_mcp_server.py -q
"""

import asyncio
import inspect
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("mcp.server.mcpserver")  # needs mcp version 2
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "s2g_team"))
SERVER = os.path.join(REPO, "s2g_mcp", "server.py")

from mcp import Client, StdioServerParameters  # noqa: E402

from mcp_check import TASK1, check_batch, check_parity, load_reference, strict_loop  # noqa: E402
from mcp_throughput import parse_settings, percentile  # noqa: E402
from s2g_mcp import models  # noqa: E402
from s2g_mcp import server as server_module  # noqa: E402
from s2g_mcp.fakes import World, default_judge, install_world  # noqa: E402
from s2g_mcp.server import build_server, chat  # noqa: E402

TOOLS = ["search", "extract_evidence", "judge", "answer"]


@pytest.fixture(autouse=True)
def own_models(monkeypatch):
    monkeypatch.setattr(models, "_loaded", {})  # a test can change the models without changing the next test


async def use_every_tool(target):
    """One search round with the real tool names and fields of docs/mcp_tools.md."""
    async with Client(target) as c:
        assert [t.name for t in (await c.list_tools()).tools] == TOOLS
        q = "Who directed film number 1?"
        pages = (await c.call_tool("search", {"query": q})).structured_content["pages"]
        assert len(pages) == 6 and set(pages[0]) == {"id", "title", "text"}
        verdict = (await c.call_tool("judge", {"question": q})).structured_content
        assert verdict["sufficient"] is False and verdict["raw_output"]
        assert set(verdict["gap_items"][0]) == {"category", "target", "slot", "description"}
        evidence = (await c.call_tool("extract_evidence", {
            "question": q, "page_ids": [p["id"] for p in pages], "gap_items": verdict["gap_items"],
        })).structured_content
        assert evidence["evidence"].startswith(f"[{pages[0]['title']}] EVIDENCE:")
        r = await c.call_tool("answer", {"task_content": f"Question: {q}\nContext:\n"})
        assert r.structured_content["answer"] == "Chris Columbus" and not r.is_error


def test_in_memory():
    asyncio.run(use_every_tool(build_server()))


def test_stdio():
    asyncio.run(use_every_tool(StdioServerParameters(command=sys.executable, args=[SERVER])))


def test_http():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, SERVER, "--transport", "http", "--port", str(port),
                          "--max_wait_ms", "300"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            assert p.poll() is None, "the server stopped"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        url = f"http://127.0.0.1:{port}/mcp"
        asyncio.run(use_every_tool(url))
        assert asyncio.run(check_batch(url))["batch_sizes"] == [8] * 8  # 8 clients share one batch
    finally:
        p.terminate()
        p.wait()


def test_errors_reach_the_client_and_the_server_keeps_running():
    async def main():
        async with Client(build_server()) as c:
            async def error(tool, **args):
                r = await c.call_tool(tool, args)
                assert r.is_error
                return r.content[0].text
            assert "k" in await error("search", query="x", k="six")
            await error("search", query="x", k=0)
            await error("search", query="x", mode="google")
            await error("judge")
            assert "'e5' is not loaded" in await error("search", query="x", mode="e5")
            assert "unknown page id: zz" in await error("extract_evidence", question="q", page_ids=["zz"])
            m = models.load_all()
            m.s2g.call_reasoner_batch = lambda *a, **k: 1 / 0
            assert "ZeroDivisionError" in await error("answer", task_content="x")
            assert not (await c.call_tool("judge", {"question": "q"})).is_error
    asyncio.run(main())


def test_clients_share_the_models_and_gpu_calls_never_overlap(monkeypatch):
    loads, running, most, guard = [], [0], [0], threading.Lock()
    original = models.load_stub

    def load_stub(dataset):
        loads.append(dataset)
        m = original(dataset)
        generate = m.s2g.gate_model.generate

        def slow(*args, **kwargs):
            with guard:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.02)
            with guard:
                running[0] -= 1
            return generate(*args, **kwargs)
        m.s2g.gate_model.generate = m.s2g.model.generate = slow
        return m
    monkeypatch.setattr(models, "load_stub", load_stub)

    async def client(server):
        async with Client(server) as c:
            calls = [c.call_tool("judge", {"question": f"q{i}"}) for i in range(4)]
            calls += [c.call_tool("answer", {"task_content": "x"}) for _ in range(4)]
            return await asyncio.gather(*calls)

    async def main():
        server = build_server()
        return await asyncio.gather(client(server), client(server))
    results = asyncio.run(main())
    assert not any(r.is_error for rs in results for r in rs)
    assert loads == ["hotpotqa"] and most[0] == 1


def test_a_failed_batch_reaches_all_callers():
    async def main():
        async with Client(build_server(max_wait_ms=2000)) as c:
            m = models.load_all().s2g
            works, m.gate_model.generate = m.gate_model.generate, lambda *a, **k: 1 / 0
            rs = await asyncio.gather(*[c.call_tool("judge", {"question": f"q{i}"}) for i in range(8)])
            assert all(r.is_error and "ZeroDivisionError" in r.content[0].text for r in rs)
            m.gate_model.generate = works
            assert not (await c.call_tool("judge", {"question": "q"})).is_error
    asyncio.run(main())


def test_command_line_settings_reach_the_server(monkeypatch):
    class Server:
        def run(self, *args, **kwargs):
            ran.append((args, kwargs))
    ran, built = [], []
    signature = inspect.signature(build_server)
    monkeypatch.setattr(server_module, "build_server",
                        lambda *a, **k: built.append(signature.bind(*a, **k).arguments) or Server())
    monkeypatch.setattr(sys, "argv", "server.py --backend real --dataset triviaqa --judge_dir J --platform=--fp16 "
                        "--batch_mode strict --max_batch 4 --max_wait_ms 5 --group_timeout 7 --batch_log L "
                        "--record R "
                        "--transport http --port 9".split())
    server_module.main()
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", "server.py --backend real --replay R".split())
        with pytest.raises(SystemExit):
            server_module.main()
    assert built == [{"backend": "real", "dataset": "triviaqa", "judge_dir": "J", "platform": "--fp16",
                      "batch_mode": "strict", "max_batch": 4, "max_wait_ms": 5.0, "group_timeout_s": 7.0,
                      "batch_log": "L", "record": "R", "replay": None}]
    assert ran == [(("streamable-http",), {"host": "127.0.0.1", "port": 9})]


# --------------------------------------------------------------------------- resource, prompt, timings
def test_resource_and_prompt():
    async def main():
        async with Client(build_server()) as c:
            text = (await c.read_resource("doc://d3")).contents[0].text
            assert json.loads(text)["title"] == "Doc 3" and set(json.loads(text)) == {"id", "title", "text"}
            assert "doc://{doc_id}" in str(await c.list_resource_templates())
            with pytest.raises(Exception, match="unknown page id: zz"):
                await c.read_resource("doc://zz")
            prompt = (await c.get_prompt("s2g_loop", {"question": "Who is {x}?"})).messages[0].content.text
            assert "Question: Who is {x}?" in prompt and "at most 3 " in prompt
            assert all(tool in prompt for tool in TOOLS)
        async with Client(build_server(dataset="triviaqa")) as c:
            assert "at most 1 " in (await c.get_prompt("s2g_loop", {"question": "q"})).messages[0].content.text
    asyncio.run(main())


def test_timings_and_log(tmp_path):
    path = tmp_path / "batches.jsonl"

    async def main():
        async with Client(build_server(batch_log=str(path), max_wait_ms=5000)) as c:
            rs = await asyncio.gather(*[c.call_tool("judge", {"question": f"q{i}"}, meta={"s2g/qid": f"id{i}"})
                                        for i in range(8)])
            rs.append(await c.call_tool("search", {"query": "x"}, meta={"s2g/qid": "id9"}))
            return [r.meta for r in rs]
    metas = asyncio.run(main())
    assert all({"s2g/compute_ms", "s2g/wait_ms", "s2g/batch_size"} <= set(m) for m in metas)
    assert [m["s2g/batch_size"] for m in metas] == [8] * 8 + [1]
    judge, search = [json.loads(x) for x in open(path, encoding="utf-8")]
    assert sorted(judge["qid"]) == [f"id{i}" for i in range(8)] and search["qid"] == ["id9"]
    assert set(judge) == set(search)


def test_chat():
    world = World(chat=lambda prompt: "echo " + prompt[-3:])

    async def main():
        with pytest.raises(RuntimeError, match="no server runs"):
            await chat([{"role": "user", "content": "hi"}])
        async with Client(build_server()):
            assert await chat([{"role": "user", "content": "hi"}]) == "This is a fake chat answer."
            install_world(models.load_all().s2g, world)
            talk = [{"role": "system", "content": "s"}, {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two"}]
            out = await asyncio.gather(*[chat(talk + [{"role": "user", "content": f"u{i}!"}]) for i in range(3)])
            assert out == ["echo u0!", "echo u1!", "echo u2!"] and world.answer_calls == 0
    asyncio.run(main())


# --------------------------------------------------------------------------- strict mode = the runner's batches
def record_batches(s2g):
    """Every prompt batch that reaches the fake judge and the fake reasoner, in order."""
    batches = []
    for name, tok in (("judge", s2g.gate_tokenizer), ("reasoner", s2g.tokenizer)):
        class Recorder(type(tok)):
            def __call__(self, prompts, _name=name, **kw):
                batches.append((_name, list(prompts)))
                return super().__call__(prompts, **kw)
        tok.__class__ = Recorder
    return batches


def test_strict_mode_makes_the_same_batches_as_the_runner():
    questions = [f"Who directed film number {i}?" for i in range(11)]  # batches of 8 and 3, questions stop at
    def judge(q, c):                                                   # different turns, so batches get smaller
        rounds = int(q.split()[-1][:-1]) % 5
        return default_judge(q, "") if c.count("EVIDENCE:") < rounds else '{"sufficient": true}'
    theirs = models.load_stub(world=World(judge))
    want, answers = record_batches(theirs.s2g), {}
    for i in (0, 8):
        qs = questions[i:i + 8]
        for row in theirs.s2g.main_batch([f"Question: {q}\nContext:\n" for q in qs], "OEQ", qs, [["x"]] * len(qs),
                                         [["x"]] * len(qs), None, 4, "hotpotqa", False, 6, True, qs, False):
            answers[row["ID"]] = row["Reasoner Answer"]

    async def main():
        async with Client(build_server(batch_mode="strict", group_timeout_s=10)) as c:
            s2g = models.load_all().s2g
            install_world(s2g, World(judge))
            got = record_batches(s2g)
            out = []
            for b, i in enumerate((0, 8)):
                out += [s["answer"] for s in await strict_loop(c, s2g, questions[i:i + 8], b)]
            got = list(got)  # without the calls below
            r = await c.call_tool("judge", {"question": "q"})
            assert r.is_error and "strict mode needs s2g/group" in r.content[0].text
            assert await chat([{"role": "user", "content": "hi"}])  # chat needs no group
            return got, out
    got, out = asyncio.run(main())
    assert got == want and out == [answers[q] for q in questions]
    assert len({len(prompts) for _, prompts in want}) > 4  # many batch sizes were really used


# --------------------------------------------------------------------------- the client loop that the team copies
@pytest.mark.parametrize("dataset", ["hotpotqa", "triviaqa"])
def test_client_loop_of_the_contract_equals_the_runner(dataset):
    text = open(os.path.join(REPO, "docs", "mcp_tools.md"), encoding="utf-8").read()
    code = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "async def s2g_loop" in b][0]
    gaps = [{"target": f"T{i}", "slot": "s"} for i in range(4)]

    def judge(q, c):
        return json.dumps({"sufficient": c.count("EVIDENCE:") >= 2, "gap_items": gaps})
    theirs, ours = World(judge), World(judge)
    q = "Who directed film number 1?"
    s2g = models.load_stub(dataset, theirs).s2g
    row = s2g.main_batch([f"Question: {q}\nContext:\n"], "OEQ", ["x"], [["x"]], [["x"]], None, 4, dataset, False, 6,
                         True, [q], False)[-1]

    async def main():
        async with Client(build_server(dataset=dataset)) as c:
            install_world(models.load_all("stub", dataset).s2g, ours)
            names = {}
            exec(code, names)
            return await names["s2g_loop"](c, q, dataset)
    assert s2g.normalize_answer(asyncio.run(main())) == row["Reasoner Answer"]
    assert ours.queries == theirs.queries and len(ours.queries) == 2
    assert ours.selector_hints == theirs.selector_hints and ours.answer_prompts == theirs.answer_prompts


def test_check_script_runs_with_the_stub(tmp_path):
    p = subprocess.run([sys.executable, os.path.join(REPO, "s2g_team", "mcp_check.py"), "--out", str(tmp_path),
                        "--questions", "0", "--port", "18732"], capture_output=True, text=True, encoding="utf-8")
    report = json.load(open(tmp_path / "check.json", encoding="utf-8"))
    assert p.returncode == 0 and report["ok"] and set(report["checks"]) == {"tools", "batch", "chat"}


def test_parity_check_saves_both_texts_when_they_differ():
    refs = [{"id": i, "q": f"Who directed film number {i}?"} for i in range(3)]

    async def main():
        async with Client(build_server(batch_mode="strict")) as c:
            s2g = models.load_all().s2g
            for r, o in zip(refs, await strict_loop(c, s2g, [r["q"] for r in refs], 0)):
                r.update(answer=o["answer"], turns=o["turns"], task=o["task"], judge_raw=list(o["judge_raw"]))
            same = await check_parity(c, s2g, refs)
            ours = refs[1]["judge_raw"][1]
            refs[1]["judge_raw"][1] = "other text"
            return same, await check_parity(c, s2g, refs), ours
    same, different, ours = asyncio.run(main())
    assert same["ok"] and same["different"] == []
    assert not different["ok"] and different["same"] == {"answer": 3, "turns": 3, "task": 3, "judge_raw": 2}
    assert [d["id"] for d in different["different"]] == [1]
    assert different["different"][0]["judge_raw"] == [{"turn": 2, "texts": [ours, "other text"]}]


def test_reference_is_task_1():
    refs = load_reference(TASK1, 16)
    assert len(refs) == 16 and refs[0]["q"] == "Were Scott Derrickson and Ed Wood of the same nationality?"
    assert all(len(r["judge_raw"]) == r["turns"] and r["gold"] for r in refs)


def test_throughput_settings_and_percentile():
    assert parse_settings("8on, 1off") == [("8on", 8, True), ("1off", 1, False)]
    for bad in ("8", "on", "0on", "8onoff", "8on,"):
        with pytest.raises(ValueError):
            parse_settings(bad)
    assert percentile(range(1, 101), 50) == 50 and percentile(range(1, 101), 95) == 95
    assert percentile([7], 95) == 7 and percentile([], 50) is None


def test_throughput_script_runs_with_the_stub(tmp_path):
    p = subprocess.run([sys.executable, os.path.join(REPO, "s2g_team", "mcp_throughput.py"), "--out", str(tmp_path),
                        "--questions", "8", "--settings", "4on,2off", "--port", "18742"],
                       capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    on, off = json.load(open(tmp_path / "throughput.json", encoding="utf-8"))["settings"]
    assert (on["setting"], on["clients"], on["batcher"]) == ("4on", 4, True)
    assert on["questions"] == off["questions"] == 8 and on["errors"] == off["errors"] == 0
    assert off["tools"]["judge"]["mean_batch"] == 1 < on["tools"]["judge"]["mean_batch"]
    assert on["tools"]["answer"]["calls"] == 8 and on["questions_per_hour"] > 0
    calls = [json.loads(x) for x in open(tmp_path / "calls.jsonl", encoding="utf-8")]
    assert {c["client"] for c in calls if c["setting"] == "4on"} == {0, 1, 2, 3}
    assert len(calls) == sum(t["calls"] for r in (on, off) for t in r["tools"].values())
    assert {"ms", "compute_ms", "wait_ms", "batch_size", "qid", "tool"} <= set(calls[0])


# --------------------------------------------------------------------------- record and replay
def test_replay_gives_the_recorded_results_without_torch(tmp_path):
    path = str(tmp_path / "demo.jsonl")
    q = "Who directed film number 1?"
    asyncio.run(use_every_tool(build_server(record=path)))
    lines = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert [x["tool"] for x in lines] == ["search", "judge", "extract_evidence", "answer"]
    assert lines[0]["args"] == {"query": q, "k": 6, "mode": "bm25", "exclude": []}  # with the defaults

    # a new process where torch cannot be imported, like a laptop with only mcp installed
    code = f"import runpy, sys; sys.modules['torch'] = None; sys.argv = [{SERVER!r}, '--replay', {path!r}]; " \
           f"runpy.run_path({SERVER!r}, run_name='__main__')"
    stdio = StdioServerParameters(command=sys.executable, args=["-c", code])
    asyncio.run(use_every_tool(stdio))

    async def same_and_unknown():
        async with Client(stdio) as c:
            for x in lines:
                r = await c.call_tool(x["tool"], x["args"])
                assert r.structured_content == x["result"] and json.loads(r.content[0].text) == x["result"]
                assert r.meta["s2g/replay"] is True
                assert {k: r.meta[k] for k in x["meta"]} == x["meta"]
            r = await c.call_tool("answer", {"task_content": f"Question: {q} Context:"})  # only spaces differ
            assert not r.is_error
            for args in ({"query": "something else"}, {"query": q, "k": 5}):
                r = await c.call_tool("search", args)
                assert r.is_error and "not in the recording" in r.content[0].text and q in r.content[0].text
            page = lines[0]["result"]["pages"][0]
            r = await c.read_resource(f"doc://{page['id']}")
            assert json.loads(r.contents[0].text) == page
            with pytest.raises(Exception, match="not in the recording"):
                await c.read_resource("doc://unknown")
    asyncio.run(same_and_unknown())


def test_record_skips_errors_and_keeps_old_calls(tmp_path):
    path = str(tmp_path / "demo.jsonl")

    async def calls(server):
        async with Client(server) as c:
            assert (await c.call_tool("extract_evidence", {"question": "q", "page_ids": ["no"]})).is_error
            assert (await c.call_tool("search", {"query": "q", "k": "six"})).is_error
            assert not (await c.call_tool("judge", {"question": "q"})).is_error
    asyncio.run(calls(build_server(record=path)))
    asyncio.run(calls(build_server(record=path)))
    assert [json.loads(line)["tool"] for line in open(path, encoding="utf-8")] == ["judge", "judge"]


def test_replay_refuses_wrong_settings(tmp_path):
    path = tmp_path / "demo.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="no calls"):
        build_server(replay=str(path))
    path.write_text(json.dumps({"tool": "judge", "args": {"question": "q", "evidence": ""}, "result": {}, "meta": {},
                                "dataset": "triviaqa"}))
    with pytest.raises(ValueError, match="triviaqa"):
        build_server(replay=str(path))
    with pytest.raises(ValueError, match="not both"):
        build_server(record="a", replay="b")
