"""CPU tests for s2g_mcp/batcher.py. Only the standard library and pytest are needed.

    python -m pytest s2g_team/tests/test_mcp_batcher.py -q
"""

import asyncio
import json
import os
import sys
import threading
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from s2g_mcp.batcher import Group, GroupError, MicroBatcher  # noqa: E402


class Gpu:
    """Records every batch and fails if two batches run at the same time."""

    def __init__(self, seconds=0.0):
        self.batches, self.seconds, self.busy = [], seconds, False

    def fns(self):
        return {tool: lambda items, tool=tool: self.run(tool, items) for tool in ("judge", "answer")}

    def run(self, tool, items):
        assert not self.busy, "two batches at the same time"
        self.busy = True
        time.sleep(self.seconds)
        self.busy = False
        self.batches.append((tool, list(items)))
        if "boom" in items:
            raise RuntimeError("CUDA error")
        return [f"{tool} {i}" for i in items]


def start(gpu, **settings):
    return MicroBatcher(gpu.fns(), threading.Lock(), **settings)


def test_eight_calls_make_one_batch_of_eight():
    async def main():
        gpu = Gpu()
        b = start(gpu, max_wait_ms=5000)  # so it can only leave because it is full
        out = await asyncio.wait_for(asyncio.gather(*[b.call("judge", i) for i in range(8)]), 3)
        assert [r for r, _ in out] == [f"judge {i}" for i in range(8)]
        assert gpu.batches == [("judge", list(range(8)))]
        assert all(t["s2g/batch_size"] == 8 for _, t in out)
    asyncio.run(main())


def test_three_calls_leave_after_the_wait():
    async def main():
        gpu = Gpu()
        b = start(gpu, max_wait_ms=100)
        t = time.perf_counter()
        out = await asyncio.gather(*[b.call("judge", i) for i in range(3)])
        assert time.perf_counter() - t >= 0.095
        assert gpu.batches == [("judge", [0, 1, 2])]
        assert all(t["s2g/wait_ms"] >= 95 for _, t in out)
    asyncio.run(main())


def test_twenty_calls_and_two_tools():
    async def main():
        gpu = Gpu(0.01)
        b = start(gpu)
        out = await asyncio.gather(*[b.call(tool, i) for i in range(20) for tool in ("judge", "answer")])
        assert [r for r, _ in out] == [f"{tool} {i}" for i in range(20) for tool in ("judge", "answer")]
        assert sorted(len(items) for _, items in gpu.batches) == [4, 4, 8, 8, 8, 8]
    asyncio.run(main())


def test_off_runs_every_call_alone():
    async def main():
        gpu = Gpu()
        b = start(gpu, mode="off")
        await asyncio.gather(*[b.call("judge", i) for i in range(5)])
        assert gpu.batches == [("judge", [i]) for i in range(5)]
    asyncio.run(main())


def test_only_the_same_key_shares_a_batch():
    async def main():
        gpu = Gpu()
        b = start(gpu)
        await asyncio.gather(*[b.call("judge", i, key=i % 2) for i in range(4)])
        assert sorted(gpu.batches) == [("judge", [0, 2]), ("judge", [1, 3])]
    asyncio.run(main())


def test_a_failed_batch_reaches_every_caller_and_the_next_one_works():
    async def main():
        b = start(Gpu())
        out = await asyncio.gather(*[b.call("judge", i) for i in (1, "boom", 3)], return_exceptions=True)
        assert [str(e) for e in out] == ["CUDA error"] * 3
        assert (await b.call("judge", 4))[0] == "judge 4"
    asyncio.run(main())


def test_a_wrong_number_of_results_is_an_error():
    async def main():
        b = MicroBatcher({"judge": lambda items: items[1:]}, threading.Lock())
        with pytest.raises(RuntimeError, match="returned 0 results for 1 calls"):
            await b.call("judge", 1)
    asyncio.run(main())


def test_a_cancelled_call_does_not_stop_the_others():
    async def main():
        gpu = Gpu()
        b = start(gpu, max_wait_ms=100)
        calls = [asyncio.create_task(b.call("judge", i)) for i in range(3)]
        await asyncio.sleep(0.02)
        calls[1].cancel()
        out = await asyncio.gather(*calls, return_exceptions=True)
        assert out[0][0] == "judge 0" and isinstance(out[1], asyncio.CancelledError) and out[2][0] == "judge 2"
        assert gpu.batches == [("judge", [0, 2])]
    asyncio.run(main())


def test_two_batchers_with_one_lock_never_overlap():
    async def main():
        gpu, lock = Gpu(0.01), threading.Lock()
        a, b = (MicroBatcher(gpu.fns(), lock, mode="off") for _ in range(2))
        await asyncio.gather(*[x.call("judge", i) for i in range(5) for x in (a, b)])
        assert len(gpu.batches) == 10
    asyncio.run(main())


def test_works_from_two_event_loops():
    gpu = Gpu()
    b = start(gpu)
    assert asyncio.run(b.call("judge", 1))[0] == "judge 1"
    assert asyncio.run(b.call("judge", 2))[0] == "judge 2"


def test_strict_waits_for_the_group_and_keeps_the_order():
    async def main():
        gpu = Gpu()
        b = start(gpu, mode="strict", max_wait_ms=1)
        calls = [asyncio.create_task(b.call("judge", p, Group("b0-t0", 4, p))) for p in (3, 1, 0)]
        other = asyncio.create_task(b.call("judge", "x", Group("b1-t0", 1, 0)))
        await asyncio.sleep(0.1)
        assert gpu.batches == [("judge", ["x"])] and not any(c.done() for c in calls)
        out = await asyncio.gather(*calls, b.call("judge", 2, Group("b0-t0", 4, 2)), other)
        assert gpu.batches[1] == ("judge", [0, 1, 2, 3])
        assert [r for r, _ in out] == ["judge 3", "judge 1", "judge 0", "judge 2", "judge x"]
    asyncio.run(main())


def test_strict_group_that_stays_incomplete_gets_an_error():
    async def main():
        gpu = Gpu()
        b = start(gpu, mode="strict", group_timeout_s=0.1)
        out = await asyncio.gather(*[b.call("judge", p, Group("g", 3, p)) for p in (0, 1)], return_exceptions=True)
        assert all(isinstance(e, GroupError) and "got 2 of 3 calls in 0.1 s" in str(e) for e in out)
        assert gpu.batches == []
        assert (await b.call("judge", 5, Group("g", 1, 0)))[0] == "judge 5"
    asyncio.run(main())


@pytest.mark.parametrize("group, message", [
    (Group("g", 9, 0), "size must be 1 to 8"),
    (Group("g", 2, 2), "pos must be 0 to 1"),
    (Group("g", 4, 1), "different sizes, 2 and 4"),
    (Group("g", 2, 0), "two calls with pos 0"),
])
def test_strict_wrong_group_data(group, message):
    b = start(Gpu(), mode="strict", group_timeout_s=0.1)
    b.submit("judge", 0, Group("g", 2, 0))
    with pytest.raises(GroupError, match=message):
        b.submit("judge", 1, group)


def test_log_has_one_line_per_batch(tmp_path):
    async def main():
        b = start(Gpu(), log_path=str(tmp_path / "b.jsonl"))
        await asyncio.gather(*[b.call("judge", i, qid=f"q{i}") for i in range(2)])
        with pytest.raises(RuntimeError):
            await b.call("judge", "boom")
    asyncio.run(main())
    good, bad = [json.loads(x) for x in open(tmp_path / "b.jsonl", encoding="utf-8")]
    assert good["tool"] == "judge" and good["batch_size"] == 2 and good["qid"] == ["q0", "q1"] and not good["error"]
    assert len(good["wait_ms"]) == 2 and good["compute_ms"] >= 0 and "CUDA error" in bad["error"]


def test_unknown_mode():
    with pytest.raises(ValueError, match="batch mode"):
        start(Gpu(), mode="fast")
