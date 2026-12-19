"""CPU tests for s2g_mcp/server.py with the stub backend: in-memory, stdio and HTTP.

    python -m pytest s2g_team/tests/test_mcp_server.py -q
"""

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("mcp.server.mcpserver")  # needs mcp version 2
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
SERVER = os.path.join(REPO, "s2g_mcp", "server.py")

from mcp import Client, StdioServerParameters  # noqa: E402

from s2g_mcp import models  # noqa: E402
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
    p = subprocess.Popen([sys.executable, SERVER, "--transport", "http", "--port", str(port)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            assert p.poll() is None, "the server stopped"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        asyncio.run(use_every_tool(f"http://127.0.0.1:{port}/mcp"))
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


async def strict_loop(c, s2g, questions, batch, max_turns=4):
    """One runner batch in step. The calls of a batch are sent in a random order on purpose."""
    async def together(tool, turn, args):
        async def one(pos, a):
            r = await c.call_tool(tool, a, meta={"s2g/group": f"b{batch}-t{turn}", "s2g/size": len(args), "s2g/pos": pos})
            assert not r.is_error, r.content[0].text
            return pos, r.structured_content
        calls = [one(pos, a) for pos, a in enumerate(args)]
        random.Random(turn).shuffle(calls)
        return [r for _, r in sorted(await asyncio.gather(*calls), key=lambda x: x[0])]

    state = [{"q": q, "evidence": "", "seen": [], "task": f"Question: {q}\nContext:\n"} for q in questions]
    active = state
    for turn in range(max_turns + 1):
        more, done = [], []
        for s, v in zip(active, await together("judge", turn, [{"question": s["q"], "evidence": s["evidence"]}
                                                               for s in active])):
            enough, s["gaps"] = v["sufficient"], v["gap_items"]
            if s2g.should_force_first_retrieval(turn, s["evidence"], enough):
                enough, s["gaps"] = False, []
            (done if enough or turn == max_turns else more).append(s)
        for s in more:
            s["query"] = s2g.build_query_from_missing(s["q"], s["gaps"], dataset_name="hotpotqa")
            r = await c.call_tool("search", {"query": s["query"], "exclude": s["seen"]})
            s["ids"] = [p["id"] for p in r.structured_content["pages"]]
            s["seen"] = s["seen"] + s["ids"]
        for s, e in zip(more, await together("extract_evidence", turn, [
                {"question": s["q"], "page_ids": s["ids"], "gap_items": s["gaps"]} for s in more])):
            s["evidence"] = s2g.append_evidence_context(s["evidence"], e["evidence"])
            s["task"] = s2g.update_task_with_evidence(s["task"], s["query"], e["evidence"])
        for s, a in zip(done, await together("answer", turn, [{"task_content": s["task"]} for s in done])):
            s["answer"] = s2g.normalize_answer(a["answer"])
        active = more
        if not active:
            break
    return [s["answer"] for s in state]


def test_strict_mode_makes_the_same_batches_as_the_runner():
    questions = [f"Who directed film number {i}?" for i in range(11)]  # batches of 8 and 3, questions stop at
    def judge(q, c):                                                   # different turns, so batches get smaller
        rounds = int(q.split()[-1][:-1]) % 5
        return default_judge(q, "") if c.count("EVIDENCE:") < 6 * rounds else '{"sufficient": true}'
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
                out += await strict_loop(c, s2g, questions[i:i + 8], b)
            r = await c.call_tool("judge", {"question": "q"})
            assert r.is_error and "strict mode needs s2g/group" in r.content[0].text
            return got, out
    got, out = asyncio.run(main())
    assert got == want and out == [answers[q] for q in questions]
    assert len({len(prompts) for _, prompts in want}) > 4  # many batch sizes were really used
