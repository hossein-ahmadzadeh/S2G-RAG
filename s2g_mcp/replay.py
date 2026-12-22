"""Save tool calls with their full input and output, and answer from such a file later without any model.

    python s2g_mcp/server.py --backend real --record demo_calls.jsonl      # GPU: every good call is added
    python s2g_mcp/server.py --replay demo_calls.jsonl                     # laptop: real outputs, no torch

One JSON line per call: tool, args (with the defaults filled in), result, meta (the timings) and dataset.
"""

import json
import threading

from mcp.types import CallToolResult, TextContent

from s2g_mcp.models import BadInput
from s2g_mcp.schemas import Page

MAIN_INPUT = {"search": "query", "extract_evidence": "question", "judge": "question", "answer": "task_content"}


class Recorder:
    def __init__(self, path, dataset):
        self.path, self.dataset, self._lock = path, dataset, threading.Lock()

    def write(self, tool, args, result):
        line = json.dumps({"tool": tool, "args": args, "result": result.structured_content, "meta": result.meta,
                           "dataset": self.dataset}, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _key(tool, args):
    """Spaces and line ends do not count, because a text field in the Inspector can change them."""
    def clean(x):
        if isinstance(x, str):
            return " ".join(x.split())
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        return [clean(v) for v in x] if isinstance(x, list) else x
    return tool, json.dumps(clean(args), sort_keys=True)


class Replay:
    """Takes the place of the models. It only knows the calls in the file."""

    def __init__(self, path, dataset):
        self.calls, self.pages = {}, {}  # a call that is in the file twice: the last one counts
        with open(path, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        if not lines:
            raise ValueError(f"no calls in {path}")
        for x in lines:
            if x["dataset"] != dataset:
                raise ValueError(f"{path} was recorded with --dataset {x['dataset']}, not {dataset}")
            self.calls[_key(x["tool"], x["args"])] = x
            if x["tool"] == "search":
                self.pages.update({p["id"]: p for p in x["result"]["pages"]})

    def call(self, tool, args):
        x = self.calls.get(_key(tool, args))
        if x is None:
            name = MAIN_INPUT[tool]
            known = list(dict.fromkeys(" ".join(c["args"][name].split())[:100]
                                       for c in self.calls.values() if c["tool"] == tool))
            raise BadInput(f"this {tool} call is not in the recording, all inputs must be the same as in the file. "
                           f"Recorded values of {name}: {json.dumps(known[:5], ensure_ascii=False)}"
                           + (f" and {len(known) - 5} more" if len(known) > 5 else ""))
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(x["result"], ensure_ascii=False))],
                              structured_content=x["result"], _meta={**(x["meta"] or {}), "s2g/replay": True})

    def page(self, page_id):
        if page_id not in self.pages:
            raise BadInput(f"page {page_id} is not in the recording")
        return Page(**self.pages[page_id])
