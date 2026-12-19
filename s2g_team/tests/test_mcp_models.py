"""CPU tests for s2g_mcp/models.py with the stub backend. No mcp, GPU, models or index.

    python -m pytest s2g_team/tests/test_mcp_models.py -q
"""

import json
import os
import sys

import pytest

pytest.importorskip("pydantic")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from s2g_mcp import models  # noqa: E402
from s2g_mcp.fakes import GAP, World, default_judge  # noqa: E402
from s2g_mcp.models import BadInput, load_all, load_stub  # noqa: E402
from s2g_mcp.schemas import Gap  # noqa: E402

QUESTIONS = [f"Who directed film number {i}?" for i in range(5)]


def insufficient(*gaps):
    return json.dumps({"sufficient": False, "gap_items": list(gaps)})


def mixed_judge(question, context):
    """Questions stop at different turns, so the batches get smaller."""
    rounds = int(question[-2])
    return insufficient(GAP) if context.count("EVIDENCE:") < 3 * rounds else '{"sufficient": true}'


JUDGES = {
    "default": default_judge,
    "mixed": mixed_judge,
    "always enough": lambda q, c: '{"sufficient": true, "gap_items": []}',
    "never enough": lambda q, c: insufficient(GAP),
    "bad json": lambda q, c: "no json",
    "string false": lambda q, c: '{"sufficient": "false", "gap_items": []}',
    "odd gaps": lambda q, c: insufficient("text", {"target": None, "slot": "x"}, {"description": "who"}, GAP),
}


def loop_in_step(models, questions, max_turns=4):
    """The client loop of docs/mcp_tools.md for one batch, without the server in between."""
    s2g = models.s2g
    n = len(questions)
    evidence, seen, answers = [""] * n, [[] for _ in range(n)], [None] * n
    task = [f"Question: {q}\nContext:\n" for q in questions]
    active = list(range(n))
    for turn in range(max_turns + 1):
        verdicts = models.judge([{"question": questions[i], "evidence": evidence[i]} for i in active])
        more, done = [], []
        for i, v in zip(active, verdicts):
            enough, gaps = v.sufficient, v.gap_items
            if s2g.should_force_first_retrieval(turn, evidence[i], enough):
                enough, gaps = False, []
            if enough or turn == max_turns:
                done.append(i)
            else:
                more.append((i, gaps))
        items, queries = [], []
        for i, gaps in more:
            queries.append(s2g.build_query_from_missing(questions[i], [g.model_dump() for g in gaps],
                                                        dataset_name=models.dataset))
            ids = [p.id for p in models.search(queries[-1], k=6, exclude=seen[i])]
            seen[i] += ids
            items.append({"question": questions[i], "page_ids": ids, "gap_items": gaps})
        for (i, _), query, new in zip(more, queries, models.extract_evidence(items) if items else []):
            evidence[i] = s2g.append_evidence_context(evidence[i], new.evidence)
            task[i] = s2g.update_task_with_evidence(task[i], query, new.evidence)
        for i, a in zip(done, models.answer([{"task_content": task[i]} for i in done]) if done else []):
            answers[i] = s2g.normalize_answer(a.answer)
        active = [i for i, _ in more]
        if not active:
            break
    return answers, evidence


@pytest.mark.parametrize("dataset", ["hotpotqa", "triviaqa"])
@pytest.mark.parametrize("name", JUDGES)
def test_same_as_the_authors_loop(name, dataset):
    theirs, ours = World(JUDGES[name]), World(JUDGES[name])
    s2g = load_stub(dataset, theirs).s2g
    n = len(QUESTIONS)
    rows = s2g.main_batch([f"Question: {q}\nContext:\n" for q in QUESTIONS], "OEQ", list(range(n)),
                          [["Chris Columbus"]] * n, [["Doc 1"]] * n, None, 4, dataset, False, 6, True,
                          QUESTIONS, False)
    last = {r["ID"]: r for r in rows}  # rows are in turn order
    answers, evidence = loop_in_step(load_stub(dataset, ours), QUESTIONS)
    assert answers == [last[i]["Reasoner Answer"] for i in range(n)]
    assert evidence == [last[i]["Evidence Context So Far"] for i in range(n)]
    assert ours.queries == theirs.queries
    assert ours.selector_hints == theirs.selector_hints
    assert ours.answer_prompts == theirs.answer_prompts
    if name == "mixed":
        assert len({r["Turn"] for r in last.values()}) > 2


def test_search():
    m = load_stub()
    pages = m.search("Home Alone director")
    assert len(pages) == 6 and pages[0].title == "Doc " + pages[0].id[1:] and pages[0].text
    rest = m.search("Home Alone director", k=3, exclude=[p.id for p in pages])
    assert len(rest) == 3 and not {p.id for p in rest} & {p.id for p in pages}
    assert m.search("Home Alone director", exclude=list(m.s2g.corpus)) == []
    m.search_modes["e5"] = lambda query, k, exclude: ["d7", "d3"][:k]  # how A3 adds a mode
    assert [p.id for p in m.search("x", mode="e5")] == ["d7", "d3"]


def test_bad_input_has_a_clear_message():
    m = load_stub()
    with pytest.raises(BadInput, match="'hybrid' is not loaded"):
        m.search("x", mode="hybrid")
    with pytest.raises(BadInput, match="unknown page id: zz"):
        m.extract_evidence([{"question": "q", "page_ids": ["d1", "zz"], "gap_items": []}])
    with pytest.raises(BadInput, match="unknown page id: zz"):
        m.page("zz")


def test_extract_evidence_keeps_the_order_of_the_items():
    items = [{"question": "q", "page_ids": ids, "gap_items": [Gap(**GAP)]} for ids in (["d1"], [], ["d2"])]
    out = [e.evidence for e in load_stub().extract_evidence(items)]
    assert out[0].startswith("[Doc 1] EVIDENCE:\n- ") and out[1] == "" and out[2].startswith("[Doc 2]")


def test_judge_gives_raw_text_and_clean_gaps():
    raw = {"a": "no json", "b": '{"sufficient": true, "gap_items": [{"target": "x"}]}',
           "c": insufficient("text", {"target": None, "slot": "year"})}
    out = load_stub(world=World(lambda q, c: raw[q])).judge([{"question": q, "evidence": ""} for q in raw])
    assert [v.raw_output for v in out] == list(raw.values())
    assert [v.sufficient for v in out] == [False, True, False]
    assert [v.gap_items for v in out] == [[], [], [Gap(), Gap(slot="year")]]


def test_answer():
    out = load_stub().answer([{"task_content": "Question: q\nContext:\n"}] * 2)
    assert len(out) == 2 and out[0].answer == "Chris Columbus" and out[0].raw_output.startswith("Answer:")


def test_load_all_loads_once_per_process():
    assert load_all() is load_all("stub", "hotpotqa")
    assert load_all("stub", "triviaqa") is not load_all()
    with pytest.raises(ValueError):
        load_all("gpu")
    with pytest.raises(ValueError):
        load_all("stub", "nq")


# --------------------------------------------------------------------------- real backend, only what a CPU can check
def test_real_backend_stops_early_with_a_clear_message(monkeypatch, tmp_path):
    load_stub()
    with pytest.raises(RuntimeError, match="start a new one"):  # the stub replaced pyserini in this process
        load_all("real")
    monkeypatch.delitem(sys.modules, "pyserini")
    monkeypatch.delenv("LLAMA_PATH", raising=False)
    monkeypatch.setenv("SUFF_BASE_PATH", "x")
    with pytest.raises(RuntimeError, match="not set: LLAMA_PATH$"):
        load_all("real")
    monkeypatch.setenv("LLAMA_PATH", "x")
    with pytest.raises(FileNotFoundError, match="no LoRA adapter"):
        load_all("real", judge_dir=str(tmp_path))


def test_real_models_load_only_once(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "_loaded", {})
    monkeypatch.setattr(models, "load_real", lambda *a: calls.append(a) or object())
    assert load_all("real", judge_dir="a") is load_all("real", judge_dir="a") and len(calls) == 1
    with pytest.raises(RuntimeError, match="already loaded"):
        load_all("real", judge_dir="b")


@pytest.mark.parametrize("names, capability, want", [
    (["Tesla T4", "Tesla T4"], (7, 5), ["--fp16", "--t4x2"]),
    (["Tesla T4"], (7, 5), ["--fp16"]),
    (["NVIDIA L4"], (8, 9), []),
])
def test_platform_flags(monkeypatch, names, capability, want):
    monkeypatch.setattr("torch.cuda.device_count", lambda: len(names))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda i: names[i])
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda i: capability)
    assert models._platform_flags() == want


def test_platform_flags_need_a_gpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="needs a GPU"):
        models._platform_flags()
