"""The S2G-RAG MCP server. The tool contract is docs/mcp_tools.md.

    python s2g_mcp/server.py                                        # stdio, fake models
    python s2g_mcp/server.py --transport http --port 8000           # http://127.0.0.1:8000/mcp
    python s2g_mcp/server.py --transport http --backend real        # real models, needs a GPU

In the same Python process (tests, agent):

    from mcp import Client
    from s2g_mcp.server import build_server
    async with Client(build_server()) as c: ...

For now every GPU call runs alone. The batcher comes in Step 8.
"""

import argparse
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, Literal

if not __package__:  # started as a script: import from the repo, not from this folder
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import Context, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from pydantic import Field  # noqa: E402

from s2g_mcp.models import BadInput, load_all  # noqa: E402
from s2g_mcp.schemas import Answer, Evidence, Gap, Pages, Verdict  # noqa: E402

log = logging.getLogger("s2g_mcp")


async def _run(lock, fn, *args):
    """Run fn in a thread while holding the lock. Every failure becomes a tool error with its reason."""
    def locked():
        with lock:
            return fn(*args)
    try:
        return await asyncio.to_thread(locked)
    except BadInput as e:
        raise ToolError(str(e)) from e
    except Exception as e:
        log.exception("tool call failed")
        raise ToolError(f"{type(e).__name__}: {e}") from e


def build_server(backend="stub", dataset="hotpotqa", judge_dir="", platform="auto"):
    @asynccontextmanager
    async def lifespan(server):
        # Load here and not before run(): with stdio, prints only go to stderr once the server has started.
        yield load_all(backend, dataset, judge_dir, platform)

    server = MCPServer("s2g-rag", lifespan=lifespan)

    def models(ctx):
        return ctx.request_context.lifespan_context

    async def gpu(ctx, tool, item):
        m = models(ctx)
        return (await _run(m.gpu_lock, getattr(m, tool), [item]))[0]

    @server.tool()
    async def search(
        ctx: Context,
        query: Annotated[str, Field(description="Search text.")],
        k: Annotated[int, Field(ge=1, le=50, description="Number of pages.")] = 6,
        mode: Annotated[Literal["bm25", "e5", "hybrid"], Field(description="Search method.")] = "bm25",
        exclude: Annotated[list[str], Field(description="Page ids to skip, usually the pages already seen.")] = [],
    ) -> Pages:
        """Find Wikipedia pages for a query. Best page first, empty if nothing is found."""
        m = models(ctx)
        return Pages(pages=await _run(m.search_lock, m.search, query, k, mode, exclude))

    @server.tool()
    async def extract_evidence(
        ctx: Context,
        question: Annotated[str, Field(description="The original question, not the search query.")],
        page_ids: Annotated[list[str], Field(description="Page ids from search, in the same order.")],
        gap_items: Annotated[list[Gap], Field(description="What the judge said is missing.")] = [],
    ) -> Evidence:
        """Pick the sentences of the pages that help to answer the question."""
        return await gpu(ctx, "extract_evidence",
                         {"question": question, "page_ids": page_ids, "gap_items": gap_items})

    @server.tool()
    async def judge(
        ctx: Context,
        question: Annotated[str, Field(description="The original question.")],
        evidence: Annotated[str, Field(description="All evidence so far, as one text.")] = "",
    ) -> Verdict:
        """Say if the evidence is enough to answer the question, and if not, what is missing."""
        return await gpu(ctx, "judge", {"question": question, "evidence": evidence})

    @server.tool()
    async def answer(
        ctx: Context,
        task_content: Annotated[str, Field(description="Question, search queries and evidence in the format "
                                                       "of docs/mcp_tools.md.")],
    ) -> Answer:
        """Write the final short answer."""
        return await gpu(ctx, "answer", {"task_content": task_content})

    return server


def main():
    p = argparse.ArgumentParser(description="S2G-RAG MCP server")
    p.add_argument("--backend", choices=["stub", "real"], default="stub", help="stub = fake models on CPU")
    p.add_argument("--dataset", choices=["hotpotqa", "2wikimultihopqa", "triviaqa"], default="hotpotqa")
    p.add_argument("--judge_dir", default="", help="LoRA folder of the judge (default: the released judge)")
    p.add_argument("--platform", default="auto", help="runner switches, e.g. \"--fp16 --t4x2\" (default: by GPU)")
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    server = build_server(a.backend, a.dataset, a.judge_dir, a.platform)
    if a.transport == "http":
        server.run("streamable-http", host=a.host, port=a.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
