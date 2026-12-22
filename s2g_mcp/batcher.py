"""Micro-batcher: puts GPU calls that arrive at about the same time into one batch.

One worker thread runs all batches one after the other, so the GPU never runs two at once. Each tool has its
own queue, and the queue whose first call is oldest goes first. Calls that arrive during a batch wait together
and form the next one.

    off      every call runs alone
    normal   a batch leaves with max_batch calls, or max_wait_ms after its first call
    strict   the client says which calls belong together (group, size, pos). The batch leaves when the group
             is complete, in pos order, so the batches are the same as in the runner.
"""

import asyncio
import json
import logging
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

log = logging.getLogger("s2g_mcp")
MODES = ("off", "normal", "strict")


class GroupError(ValueError):
    """The client sent a wrong or incomplete strict group."""


@dataclass
class Group:
    """One strict batch, as the client describes it in the call's meta."""
    name: str
    size: int
    pos: int


@dataclass
class _Call:
    item: dict
    qid: object = None
    group: Group = None
    arrived: float = field(default_factory=time.perf_counter)
    future: Future = field(default_factory=Future)


class MicroBatcher:
    def __init__(self, fns, lock, mode="normal", max_batch=8, max_wait_ms=30, group_timeout_s=60, log_path=None,
                 log_extra=dict):
        """fns: tool name -> function(list of items) -> list of results. lock: held while a batch runs.
        log_extra: function that returns more fields for each log line."""
        if mode not in MODES:
            raise ValueError(f"batch mode must be one of {', '.join(MODES)}, not '{mode}'")
        self.fns, self.lock, self.mode = fns, lock, mode
        self.max_batch = 1 if mode == "off" else max_batch
        self.max_wait = 0 if mode == "off" else max_wait_ms / 1000
        self.group_timeout = group_timeout_s
        self.log_path, self.log_extra, self._log_lock = log_path, log_extra, threading.Lock()
        self._queues = {}  # (tool, key) -> calls that wait, oldest first
        self._wake = threading.Condition()
        threading.Thread(target=self._work, name="s2g-batcher", daemon=True).start()

    # ----------------------------------------------------------------------- for the server
    async def call(self, tool, item, group=None, key=None, qid=None):
        """Wait for the result. Returns (result, timings). Only calls with the same key share a batch."""
        return await asyncio.wrap_future(self.submit(tool, item, group, key, qid))

    def submit(self, tool, item, group=None, key=None, qid=None):
        call = _Call(item, qid, group)
        with self._wake:
            name = (tool, ("group", group.name) if group else key)
            waiting = self._queues.get(name, [])
            if group:
                self._check(tool, group, waiting)
            self._queues.setdefault(name, []).append(call)
            self._wake.notify()
        return call.future

    def _check(self, tool, group, waiting):
        where = f"strict group {group.name} of {tool}"
        if not 1 <= group.size <= self.max_batch:
            raise GroupError(f"{where}: size must be 1 to {self.max_batch}, got {group.size}")
        if not 0 <= group.pos < group.size:
            raise GroupError(f"{where}: pos must be 0 to {group.size - 1}, got {group.pos}")
        if waiting and waiting[0].group.size != group.size:
            raise GroupError(f"{where}: calls with different sizes, {waiting[0].group.size} and {group.size}")
        if any(c.group.pos == group.pos for c in waiting):
            raise GroupError(f"{where}: two calls with pos {group.pos}")

    # ----------------------------------------------------------------------- worker thread
    def _work(self):
        while True:
            with self._wake:
                while True:
                    batch, wait = self._next(time.perf_counter())
                    if batch:
                        break
                    self._wake.wait(wait)
            self._run(*batch)

    def _next(self, now):
        """The next batch as (tool, calls), or None and the seconds until one may be ready."""
        ready, wait = [], None
        for name, calls in list(self._queues.items()):
            age, group = now - calls[0].arrived, calls[0].group
            limit = self.group_timeout if group else self.max_wait
            if len(calls) >= (group.size if group else self.max_batch) or (not group and age >= limit):
                ready.append((calls[0].arrived, name))
            elif age >= limit:
                del self._queues[name]
                error = GroupError(f"strict group {group.name} of {name[0]} got {len(calls)} of {group.size} calls "
                                   f"in {limit:g} s")
                for c in calls:
                    _finish(c, error=error)
            else:
                wait = min(limit - age, limit if wait is None else wait)
        if not ready:
            return None, wait
        name = min(ready)[1]
        calls = self._queues.pop(name)
        if calls[0].group:
            calls.sort(key=lambda c: c.group.pos)
        elif len(calls) > self.max_batch:
            self._queues[name] = calls[self.max_batch:]
            calls = calls[:self.max_batch]
        return (name[0], calls), None

    def _run(self, tool, calls):
        if not calls[0].group:  # a strict batch keeps its size even if a client left
            calls = [c for c in calls if not c.future.cancelled()]
            if not calls:
                return
        error, results = None, []
        with self.lock:
            start = time.perf_counter()
            try:
                results = self.fns[tool]([c.item for c in calls])
                if len(results) != len(calls):
                    raise RuntimeError(f"{tool} returned {len(results)} results for {len(calls)} calls")
            except Exception as e:
                log.exception("%s: a batch of %d failed", tool, len(calls))
                error = e
            compute = time.perf_counter() - start
        waits = [round((start - c.arrived) * 1000, 2) for c in calls]
        record = {"tool": tool, "batch_size": len(calls), "compute_ms": round(compute * 1000, 2), "wait_ms": waits,
                  "qid": [c.qid for c in calls], "group": calls[0].group.name if calls[0].group else None,
                  "error": repr(error) if error else None, "time": round(time.time(), 3)}
        self.write_log(record)  # before the results, so the line is there when the client continues
        for i, c in enumerate(calls):
            if error:
                _finish(c, error=error)
            else:
                _finish(c, (results[i], {"s2g/compute_ms": record["compute_ms"], "s2g/wait_ms": waits[i],
                                         "s2g/batch_size": len(calls)}))

    def write_log(self, record):
        """One JSON line per batch. The server also calls this for search."""
        try:
            line = json.dumps({**record, **self.log_extra()}, ensure_ascii=False)
            if not self.log_path:
                log.info("batch %s", line)
            else:
                with self._log_lock, open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            log.exception("could not write the batch log")  # never stop the worker for a log line


def _finish(call, result=None, error=None):
    if call.future.set_running_or_notify_cancel():  # False if the client gave up
        call.future.set_exception(error) if error else call.future.set_result(result)
