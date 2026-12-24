"""CPU tests for s2g_team/a2_client.py (A2) with the stub backend.

    python -m pytest s2g_team/tests/test_a2_client.py -q
"""

import asyncio
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("mcp.server.mcpserver")  # needs mcp version 2
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "s2g_team"))

from mcp import Client  # noqa: E402

import a2_client  # noqa: E402
from s2g_mcp import models  # noqa: E402
from s2g_mcp.fakes import World, install_world  # noqa: E402
from s2g_mcp.server import build_server  # noqa: E402

SCRIPT = os.path.join(REPO, "s2g_team", "a2_client.py")


@pytest.fixture(autouse=True)
def own_models(monkeypatch):
    monkeypatch.setattr(models, "_loaded", {})


@pytest.mark.parametrize("dataset", ["hotpotqa", "triviaqa"])
def test_client_loop_equals_the_runner(dataset):
    gaps = [{"target": f"T{i}", "slot": "s"} for i in range(4)]

    def judge(q, c):  # enough after two searches, so the loop really goes round
        return json.dumps({"sufficient": c.count("EVIDENCE:") >= 2, "gap_items": gaps})
    theirs, ours = World(judge), World(judge)
    q = "Who directed film number 1?"
    s2g = models.load_stub(dataset, theirs).s2g
    row = s2g.main_batch([f"Question: {q}\nContext:\n"], "OEQ", ["x"], [["x"]], [["x"]], None, 4, dataset, False, 6,
                         True, [q], False)[-1]

    async def main():
        async with Client(build_server(dataset=dataset)) as c:
            m = models.load_all("stub", dataset)
            install_world(m.s2g, ours)
            return await a2_client.client_loop(c, m.s2g, q, "q1", dataset=dataset)
    out = asyncio.run(main())
    assert out["answer"] == row["Reasoner Answer"] and out["task"] == row["Reasoner Task Content"]
    assert out["turns"] == row["Turn"] == 3 and len(out["judge_raw"]) == 3
    assert ours.queries == theirs.queries and ours.selector_hints == theirs.selector_hints
    assert ours.answer_prompts == theirs.answer_prompts


def test_compare_counts_and_paired_interval():
    refs = [{"id": i, "q": f"q{i}", "gold": "['a']", "answer": "a" if i < 3 else "b", "turns": 2, "task": "t",
             "judge_raw": ["x", "y"]} for i in range(4)]
    rows = [{"qid": r["id"], "answer": r["answer"], "turns": 2, "task": "t", "judge_raw": ["x", "y"]} for r in refs]
    rows[0]["judge_raw"] = ["x", "other"]  # same answer, another second judge text
    rows[3]["answer"] = "a"                 # now right
    out = a2_client.compare(refs, rows)
    assert out["same"] == {"answer": 3, "turns": 4, "task": 4, "judge_raw": 3, "first_judge": 4}
    assert (out["EM"], out["runner_EM"]) == (100.0, 75.0) and out["identical_answers_pct"] == 75.0
    assert [d["id"] for d in out["different"]] == [0, 3]
    low, high = out["EM_diff_ci"]
    assert 0 <= low <= 25 <= high <= 100
    assert a2_client.compare(refs, rows[:3] + [{"qid": 3, "error": "x"}])["errors"] == 1


def test_runner_against_runner_is_28_of_1000():
    r = a2_client.runner_vs_runner(100)
    assert r["all_1000"] == {"first_judge": 972, "of": 1000}  # Hossein's number: 28 of 1000 differ
    assert 90 <= r["same"]["first_judge"] <= 100


def test_script_runs_every_part_with_the_stub(tmp_path):
    def run(parts):
        p = subprocess.run([sys.executable, SCRIPT, "--out", str(tmp_path), "--questions", "8", "--parts", parts,
                            "--port", "18752"], capture_output=True, text=True, encoding="utf-8")
        assert p.returncode == 0, p.stderr[-2000:]
    run("strict,normal,http")
    run("stdio")  # a second process, as on Kaggle
    rep = json.load(open(tmp_path / "a2.json", encoding="utf-8"))
    assert list(rep["rows"]) == ["runner against runner", "client strict", "client normal", "client normal, http",
                                 "client normal, stdio"]
    assert list(rep["transports"]) == ["in-memory", "HTTP", "stdio"]
    answers = {p: [(r["qid"], r["answer"], r["task"], r["judge_raw"]) for r in
                   a2_client.read_jsonl(tmp_path / f"answers_{p}.jsonl")] for p in a2_client.PARTS}
    assert len(answers["strict"]) == 8 and all(a == answers["strict"] for a in answers.values())  # fakes: no noise
    calls = a2_client.read_jsonl(tmp_path / "calls_stdio.jsonl")
    assert {"qid", "tool", "ms", "compute_ms", "wait_ms", "batch_size"} <= set(calls[0])
    assert rep["transports"]["stdio"]["calls"] == len(calls) > 8
    assert "| client strict |" in (tmp_path / "table_a1.md").read_text(encoding="utf-8")


def test_stdio_needs_its_own_process_with_the_real_models(tmp_path):
    p = subprocess.run([sys.executable, SCRIPT, "--backend", "real", "--out", str(tmp_path), "--parts", "normal,stdio"],
                       capture_output=True, text=True, encoding="utf-8")
    assert p.returncode != 0 and "run stdio alone" in p.stderr
