"""The S2G-RAG MCP server. The tool contract is docs/mcp_tools.md.

    python s2g_mcp/server.py                                        # stdio, fake models
    python s2g_mcp/server.py --transport http --port 8000           # http://127.0.0.1:8000/mcp
    python s2g_mcp/server.py --transport http --backend real        # real models, needs a GPU
    python s2g_mcp/server.py --replay demo_calls.jsonl              # recorded outputs, no models (see replay.py)

In the same Python process (tests, agent):

    from mcp import Client
    from s2g_mcp.server import build_server, chat
    async with Client(build_server()) as c:
        r = await c.call_tool("search", {"query": "Home Alone director"})
        text = await chat([{"role": "user", "content": "Hi"}])      # the server's Llama-3-8B
"""

import argparse
import asyncio
import functools
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

if not __package__:  # started as a script: import from the repo, not from this folder
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import Context, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError  # noqa: E402
from mcp.types import CallToolResult, TextContent  # noqa: E402
from pydantic import Field  # noqa: E402
from pydantic_core import to_jsonable_python  # noqa: E402

from s2g_mcp.batcher import MODES, Group, GroupError, MicroBatcher  # noqa: E402
from s2g_mcp.models import BadInput, load_all  # noqa: E402
from s2g_mcp.replay import Recorder, Replay  # noqa: E402
from s2g_mcp.schemas import Answer, Evidence, Gap, Pages, Verdict  # noqa: E402

log = logging.getLogger("s2g_mcp")


LOOP_PROMPT = """Answer the question with the tools of this server. Follow these steps.

Question: {question}

Start with no evidence and an empty list of seen page ids.
1. Call judge with the question and all evidence so far.
2. If sufficient is true, go to step 6. But search at least once, also if the first judge call says sufficient.
3. Call search with k = 6 and exclude = all seen page ids. The query is the question, followed by "target slot" of \
the first gap_items, at most {max_gaps} (the description if target or slot is empty). With no gap_items the query is only the question. Add \
the new page ids to the seen list.
4. Call extract_evidence with the question, the new page ids in the same order, and the gap_items. Add the new \
evidence to the evidence so far, with a line "---" between two parts.
5. Go to step 1. Search at most 4 times, then go to step 6.
6. Call answer. Its task_content starts with "Question: <question>" and "Context:" on two lines. Then for every search \
that gave evidence add "Query: <search query>" and "Retrieved Document: <evidence of that search>". End every line \
with a newline.
7. Reply with the text in answer and nothing else."""

_batchers = {}
_batchers_lock = threading.Lock()
_running = []  # batchers of the servers that run in this process, the newest last


def _batcher(models, **settings):
    """One batcher per set of models and settings in this process, shared by all in-memory clients."""
    key = (id(models), *sorted(settings.items()))
    with _batchers_lock:
        if key not in _batchers:
            fns = {name: getattr(models, name) for name in ("extract_evidence", "judge", "answer", "chat")}
            _batchers[key] = MicroBatcher(fns, models.gpu_lock, log_extra=lambda: {"peak_gib": models.peak_gib()},
                                           **settings)
        return _batchers[key]


async def chat(messages, max_new_tokens=256):
    """Greedy text from the server's Llama-3-8B, for an agent in the same process. Not an MCP tool.

    It waits in the same line as the tools. Calls with the same max_new_tokens can share a batch."""
    if not _running:
        raise RuntimeError("no server runs in this process, open Client(build_server()) first")
    text, _ = await _running[-1].call("chat", {"messages": messages, "max_new_tokens": max_new_tokens},
                                      key=max_new_tokens)
    return text


def _strict_group(meta):
    name, size, pos = (meta.get(f"s2g/{x}") for x in ("group", "size", "pos"))
    if name is None or type(size) is not int or type(pos) is not int:
        raise GroupError("strict mode needs s2g/group, s2g/size and s2g/pos in the meta of the call, "
                         "size and pos as integers")
    return Group(str(name), size, pos)


def _tool_error(e):
    """Only the text of a ToolError reaches the client."""
    return ToolError(str(e) if isinstance(e, (BadInput, GroupError)) else f"{type(e).__name__}: {e}")


def _result(value, timings):
    return CallToolResult(content=[TextContent(type="text", text=value.model_dump_json())],
                          structured_content=value.model_dump(), _meta=timings)


def build_server(backend="stub", dataset="hotpotqa", judge_dir="", platform="auto", batch_mode="normal",
                 max_batch=8, max_wait_ms=30, group_timeout_s=60, batch_log=None, record=None, replay=None):
    if record and replay:
        raise ValueError("use record or replay, not both")
    recorder = Recorder(record, dataset) if record else None
    recording = Replay(replay, dataset) if replay else None

    @asynccontextmanager
    async def lifespan(server):
        if recording:
            yield recording, None
            return
        # Load here and not before run(): with stdio, prints only go to stderr once the server has started.
        m = load_all(backend, dataset, judge_dir, platform)
        batcher = _batcher(m, mode=batch_mode, max_batch=max_batch, max_wait_ms=max_wait_ms,
                           group_timeout_s=group_timeout_s, log_path=batch_log)
        _running.append(batcher)
        try:
            yield m, batcher
        finally:
            _running.remove(batcher)

    server = MCPServer("s2g-rag", lifespan=lifespan)

    def recordable(tool):
        """With replay the tool does not run, the answer comes from the file. With record a good call is saved."""
        @functools.wraps(tool)
        async def wrapper(ctx, **args):
            if recording:
                try:
                    return recording.call(tool.__name__, to_jsonable_python(args))
                except BadInput as e:
                    raise _tool_error(e) from e
            result = await tool(ctx, **args)
            if recorder:
                recorder.write(tool.__name__, to_jsonable_python(args), result)
            return result
        return wrapper

    async def gpu(ctx, tool, item):
        _, batcher = ctx.request_context.lifespan_context
        meta = ctx.request_context.meta or {}
        try:
            group = _strict_group(meta) if batch_mode == "strict" else None
            return _result(*await batcher.call(tool, item, group=group, qid=meta.get("s2g/qid")))
        except Exception as e:  # the batcher has logged it
            raise _tool_error(e) from e

    @server.tool()
    @recordable
    async def search(
        ctx: Context,
        query: Annotated[str, Field(description="Search text.")],
        k: Annotated[int, Field(ge=1, le=50, description="Number of pages.")] = 6,
        mode: Annotated[Literal["bm25", "e5", "hybrid"], Field(description="Search method.")] = "bm25",
        exclude: Annotated[list[str], Field(description="Page ids to skip, usually the pages already seen.")] = [],
    ) -> Annotated[CallToolResult, Pages]:
        """Find Wikipedia pages for a query. Best page first, empty if nothing is found."""
        m, batcher = ctx.request_context.lifespan_context
        arrived = time.perf_counter()

        def run():
            with m.search_lock:
                start = time.perf_counter()
                pages = m.search(query, k, mode, exclude)
                return pages, start, time.perf_counter()
        try:
            pages, start, end = await asyncio.to_thread(run)
        except Exception as e:
            if not isinstance(e, BadInput):
                log.exception("search failed")
            raise _tool_error(e) from e
        compute, wait = round((end - start) * 1000, 2), round((start - arrived) * 1000, 2)
        batcher.write_log({"tool": "search", "batch_size": 1, "compute_ms": compute, "wait_ms": [wait],
                           "qid": [(ctx.request_context.meta or {}).get("s2g/qid")], "group": None, "error": None,
                           "time": round(time.time(), 3)})
        return _result(Pages(pages=pages), {"s2g/compute_ms": compute, "s2g/wait_ms": wait, "s2g/batch_size": 1})

    @server.tool()
    @recordable
    async def extract_evidence(
        ctx: Context,
        question: Annotated[str, Field(description="The original question, not the search query.")],
        page_ids: Annotated[list[str], Field(description="Page ids from search, in the same order.")],
        gap_items: Annotated[list[Gap], Field(description="What the judge said is missing.")] = [],
    ) -> Annotated[CallToolResult, Evidence]:
        """Pick the sentences of the pages that help to answer the question."""
        m, _ = ctx.request_context.lifespan_context
        try:
            m.check_page_ids(page_ids)  # before the batch, so it does not fail the other calls
        except BadInput as e:
            raise _tool_error(e) from e
        return await gpu(ctx, "extract_evidence",
                         {"question": question, "page_ids": page_ids, "gap_items": gap_items})

    @server.tool()
    @recordable
    async def judge(
        ctx: Context,
        question: Annotated[str, Field(description="The original question.")],
        evidence: Annotated[str, Field(description="All evidence so far, as one text.")] = "",
    ) -> Annotated[CallToolResult, Verdict]:
        """Say if the evidence is enough to answer the question, and if not, what is missing."""
        return await gpu(ctx, "judge", {"question": question, "evidence": evidence})

    @server.tool()
    @recordable
    async def answer(
        ctx: Context,
        task_content: Annotated[str, Field(description="Question, search queries and evidence in the format "
                                                       "of docs/mcp_tools.md.")],
    ) -> Annotated[CallToolResult, Answer]:
        """Write the final short answer."""
        return await gpu(ctx, "answer", {"task_content": task_content})

    @server.resource("doc://{doc_id}", mime_type="application/json")
    async def doc(doc_id: str, ctx: Context) -> str:
        """One page of the corpus, with id, title and text."""
        m, _ = ctx.request_context.lifespan_context
        try:
            return m.page(doc_id).model_dump_json()
        except BadInput as e:
            raise ResourceNotFoundError(str(e)) from e

    @server.prompt()
    def s2g_loop(question: Annotated[str, Field(description="The question to answer.")]) -> str:
        """The S2G-RAG loop of the paper as instructions for an agent."""
        return LOOP_PROMPT.format(question=question, max_gaps=1 if dataset == "triviaqa" else 3)

    return server


def main():
    p = argparse.ArgumentParser(description="S2G-RAG MCP server")
    p.add_argument("--backend", choices=["stub", "real"], default="stub", help="stub = fake models on CPU")
    p.add_argument("--dataset", choices=["hotpotqa", "2wikimultihopqa", "triviaqa"], default="hotpotqa")
    p.add_argument("--judge_dir", default="", help="LoRA folder of the judge (default: the released judge)")
    p.add_argument("--platform", default="auto", help="runner switches, e.g. \"--fp16 --t4x2\" (default: by GPU)")
    p.add_argument("--batch_mode", choices=MODES, default="normal")
    p.add_argument("--max_batch", type=int, default=8)
    p.add_argument("--max_wait_ms", type=float, default=30, help="normal mode: longest wait for more calls")
    p.add_argument("--group_timeout", type=float, default=60, help="strict mode: seconds to wait for a full group")
    p.add_argument("--batch_log", default=None, help="JSONL file: one line per GPU batch")
    p.add_argument("--record", default=None, help="JSONL file: add every good tool call with its full input and output")
    p.add_argument("--replay", default=None, help="answer from a --record file, without models")
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if a.replay and (a.record or a.backend == "real"):
        p.error("--replay does not work with --record or --backend real")
    server = build_server(a.backend, a.dataset, a.judge_dir, a.platform, a.batch_mode, a.max_batch, a.max_wait_ms,
                          a.group_timeout, a.batch_log, a.record, a.replay)
    if a.transport == "http":
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
