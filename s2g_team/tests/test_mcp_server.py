"""CPU tests for s2g_mcp/server.py with the stub backend: in-memory, stdio and HTTP.

    python -m pytest s2g_team/tests/test_mcp_server.py -q
"""

import asyncio
import os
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
from s2g_mcp.server import build_server  # noqa: E402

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
