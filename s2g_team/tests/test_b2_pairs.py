"""CPU tests for s2g_team/b2_pairs.py (B2 preference pairs). No GPU, no models, no index.

    python -m pytest s2g_team/tests/test_b2_pairs.py -q
"""

import csv
import importlib
import json
import os
import sys
from collections import Counter

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for folder in ("", "s2g_team", "inference"):
    sys.path.insert(0, os.path.join(REPO, folder))

from s2g_mcp.fakes import World, install_world, stub_heavy_packages  # noqa: E402

stub_heavy_packages()

import b2_pairs as b2  # noqa: E402
import variant_runner as vr  # noqa: E402

YES = b2.ENOUGH


def no(target):
    return json.dumps({"sufficient": False, "gap_items": [
        {"category": "attribute", "target": target, "slot": "s", "description": "d"}]})


def ans(raw, ok=True):
    return {"raw": raw, "verdict": raw == YES, "parsed_ok": ok}


def decision(qid, raws, strict, turn=1, page=None, answer="Paris", context=None, found=None, question="Where is Alpha Tower?"):
    if context is None:
        context = f"[Alpha Tower] EVIDENCE:\n- It is in {answer if strict else 'a city'}."
    return {"id": qid, "turn": turn, "question": question, "answer": answer, "context": context,
            "gold_titles": ["Alpha Tower", "Beta (city)"], "label_strict": strict, "label_page": strict if page is None else page,
            "strict_found": found or {"Alpha Tower": True, "Beta (city)": strict},
            "greedy": ans(raws[0]), "samples": [ans(r) for r in raws[1:]]}


def hit(d, raw, *titles):
    return {"id": d["id"], "turn": d["turn"], "raw": raw, "query": "q", "titles": list(titles)}


def many(n):
    """n questions, each with one early stop, one late stop and gaps to compare."""
    ds, hits = [], []
    for i in range(n):
        q = f"Where is Alpha Tower {i}?"
        early = decision(f"q{i}", [no("good"), no("bad"), no("good"), YES, YES], False, turn=1, question=q)
        late = decision(f"q{i}", [no("x"), YES, no("y"), YES, YES], True, turn=2, question=q)
        ds += [early, late]
        hits += [hit(early, no("good"), "Beta (city)", "Other"), hit(early, no("bad"), "Other")]
    return ds, hits


def test_right_and_wrong_answers_make_the_three_types():
    d = {**decision("q", [YES, no("bad"), no("good"), no("bad"), YES], False), "label": False, "label_by_hand": False}
    found = {("q", 1, no("good")): ["beta city", "Beta (City)"], ("q", 1, no("bad")): ["Alpha Tower"]}
    pairs = b2.candidates(d, found, 2)
    assert ("early_stop", "sample", 0, no("good"), YES) in pairs  # the useful gap is the chosen one
    assert ("gap", "sample", 0, no("good"), no("bad")) in pairs
    assert {p[0] for p in pairs} == {"early_stop", "gap"} and len(pairs) == 2
    assert [p[0] for p in b2.candidates(d, {}, 2)] == ["early_stop", "early_stop"]  # without step 1: no gap pairs
    late = {**decision("q", [no("a"), no("b"), YES, no("a"), YES], True), "label": True, "label_by_hand": False}
    assert b2.candidates(late, {}, 2) == [("late_stop", "sample", 0, YES, no("a")), ("late_stop", "sample", 1, YES, no("b"))]


def test_answers_that_do_not_parse_or_repeat_are_left_out():
    d = decision("q", [no("a"), no("a"), YES], False)
    d["samples"].append(ans('{"sufficient": fal', ok=False))
    assert b2.answers(d) == [(no("a"), False), (YES, True)]


def test_corrections_only_name_a_page_the_judge_could_know():
    wrong = {**decision("q", [YES] * 5, False, context="[Alpha Tower] EVIDENCE:\n- It is in Beta."), "label": False}
    (kind, source, _, chosen, rejected), = b2.candidates(wrong, {}, 2)
    gap = json.loads(chosen)["gap_items"][0]
    assert (kind, source, rejected) == ("early_stop", "correction", YES)
    assert gap["target"] == "Beta" and set(gap) == {"category", "target", "slot", "description"}
    unknown = {**decision("q", [YES] * 5, False, context="[Alpha Tower] EVIDENCE:\n- Nothing."), "label": False}
    assert b2.candidates(unknown, {}, 2) == []
    amp = {**unknown, "strict_found": {"Ernst &amp; Young": False}, "question": "Who runs Ernst & Young?"}
    assert json.loads(b2.correction(amp))["gap_items"][0]["target"] == "Ernst & Young"
    late = {**decision("q", [no("a")] * 5, True), "label": True}
    assert b2.candidates(late, {}, 2) == [("late_stop", "correction", 0, YES, no("a"))]


@pytest.mark.parametrize("strict,page,answer,context,doubtful", [
    (False, False, "Paris", "It is in Paris.", True),       # "not enough", but the answer is there
    (False, True, "Paris", "It is big.", True),             # the page rule says enough
    (False, False, "Paris", "It is in Parisian style.", False),  # whole words only
    (True, True, "Paris", "It is big.", True),              # "enough", but no answer
    (True, True, "Paris", "It is in Paris.", False),
    (True, True, "yes", "It is big.", False),               # yes/no: only the page rule
    (False, True, "no", "It is big.", True)])
def test_doubtful_labels(strict, page, answer, context, doubtful):
    d = decision("q", [YES], strict, page=page, answer=answer, context=context)
    d.update(label=strict, label_by_hand=False)
    assert b2.is_doubtful(d) is doubtful
    assert b2.is_doubtful({**d, "label_by_hand": True}) is False


def test_balance_limits_and_split():
    ds, hits = many(200)
    splits, stats = b2.build_pairs(ds, hits, seed=13)
    qids = {s: {p["qid"] for p in pairs} for s, pairs in splits.items()}
    assert not qids["train"] & qids["held_out"] and 8 <= len(qids["held_out"]) <= 35
    for pairs in splits.values():
        n = Counter(p["type"] for p in pairs)
        assert n["late_stop"] == n["early_stop"] > 0 and 0 < n["gap"] <= n["late_stop"]
        assert max(Counter(p["qid"] for p in pairs).values()) <= 3
        assert all(p["chosen"] != p["rejected"] for p in pairs)
        assert len({(p["question"], p["context"], p["chosen"], p["rejected"]) for p in pairs}) == len(pairs)
    again, _ = b2.build_pairs(list(reversed(ds)), hits, seed=13)
    assert again == splits  # the order of the input does not matter
    more, _ = b2.build_pairs(ds + many(300)[0][400:], hits, seed=13)
    assert qids["held_out"] <= {p["qid"] for p in more["held_out"]} | {f"q{i}" for i in range(200)}
    assert not qids["held_out"] & {p["qid"] for p in more["train"]}  # a question keeps its side


def test_at_most_30_percent_corrections():
    ds, _ = many(20)
    ds += [decision(f"c{i}", [no("a")] * 5, True, question=f"Late {i}?") for i in range(100)]
    ds += [decision(f"e{i}", [YES] * 5, False, question=f"Early Beta {i}?") for i in range(100)]
    splits, _ = b2.build_pairs(ds, seed=1)
    for pairs in splits.values():
        assert sum(p["source"] == "correction" for p in pairs) <= 0.3 * len(pairs)
    assert any(p["source"] == "correction" for p in splits["train"])


def test_hand_labels_replace_the_automatic_label(tmp_path):
    d = decision("q", [YES, no("a"), YES, YES, YES], False, context="It is in Paris.")  # doubtful
    assert b2.build_pairs([d])[1]["of_these_doubtful"] == 1
    path = tmp_path / "hand_check.csv"

    def write(label, turn=1):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerows([["id", "turn", "hand_label"], ["q", turn, label]])
        return [str(path)]

    assert b2.apply_hand_check([d], write("Enough ")) == {"hand_labels": 1, "hand_labels_that_change_the_label": 1}
    assert d["label"] is True and b2.candidates(d, {}, 2)[0][0] == "late_stop"
    for skipped in ("", "?"):
        assert b2.apply_hand_check([d], write(skipped))["hand_labels"] == 0 and d["label"] is False
    with pytest.raises(SystemExit):
        b2.apply_hand_check([d], write("maybe"))
    with pytest.raises(SystemExit):
        b2.apply_hand_check([d], write("enough", turn=4))


def test_command_writes_the_files(tmp_path):
    ds, hits = many(60)
    for name, rows in (("decisions.jsonl.gz", ds), ("hits.jsonl.gz", hits)):
        with b2.open_text(str(tmp_path / name), "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    b2.main(["pairs", "--decisions", str(tmp_path / "decisions.jsonl.gz"), "--gap_hits", str(tmp_path / "hits.jsonl.gz"),
             "--out", str(tmp_path / "out")])
    stats = json.load(open(tmp_path / "out" / "stats.json"))
    train = b2.read_jsonl([tmp_path / "out" / "pairs_train.jsonl"])
    assert len(train) == stats["splits"]["train"]["pairs"] and stats["gap_hits"] is True
    by_key = {(d["id"], d["turn"]): d for d in ds}
    for p in train:  # the judge's input is the one of the mining log, byte for byte
        d = by_key[p["qid"], p["turn"]]
        assert (p["question"], p["context"]) == (d["question"], d["context"])
    assert "| **train** |" in open(tmp_path / "out" / "table_b1.md").read()
    with pytest.raises(SystemExit):
        b2.read_decisions([str(tmp_path / "decisions.jsonl.gz")] * 2)


def mine(tmp_path):
    """A mining run of the authors' loop with fake models: judge log and predictions."""
    def judge(question, context):
        n = len(context.split())
        if "number 0" in question and n == 0:
            return YES  # overconfident on empty evidence: the loop forces a search
        if "number 1" in question and n == 0:
            return "not json"
        return YES if n > 60 else no(f"thing {n}")

    rows = [{"ID": f"q{i}", "Question": f"Who directed film number {i}?", "Answer": "Chris Columbus",
             "Documents": json.dumps(["Doc 1", "Doc 2"])} for i in range(5)]
    pd.DataFrame(rows).to_csv(tmp_path / "in.csv", index=False)
    sys.modules.pop("inference_bm25", None)
    s2g = importlib.import_module("inference_bm25")
    flags, _ = vr.parse_flags(["--judge_log", str(tmp_path / "log.jsonl"), "--judge_samples", "2"])
    vr.apply_patches(s2g, flags)
    install_world(s2g, World(judge=judge))
    s2g.run_system(input_file=str(tmp_path / "in.csv"), output_file=str(tmp_path / "predictions.csv"), question_type="OEQ",
                   log_file=str(tmp_path / "log.txt"), dataset_name="hotpotqa", batch_size=2, max_turns=4, top_docs=6,
                   remove_repeat_docs=True, start_index=0, end_index=5)
    ids = {r["Question"]: r["ID"] for r in rows}
    decisions = [{"id": ids[r["question"]], "turn": r["turn"], "question": r["question"], "context": r["context"],
                  "greedy": {k: r[k] for k in ("raw", "verdict", "parsed_ok")}, "samples": r["samples"]}
                 for r in b2.read_jsonl([tmp_path / "log.jsonl"]) if "verdict" in r]
    return s2g, decisions


def test_search_replays_the_mining_run(tmp_path):
    s2g, decisions = mine(tmp_path)
    s2g.searcher = b2.CachedSearcher(s2g.searcher)
    hits, titles = b2.search_gaps(decisions, s2g, log=lambda *a, **k: None)
    same, compared, first = b2.compare_with_run(titles, [str(tmp_path / "predictions.csv")])
    assert first is None and same == compared == len(decisions) > 10
    turns = {(d["id"], d["turn"]): d for d in decisions}
    assert {(d["id"]) for d in decisions if d["turn"] == 1} == {f"q{i}" for i in range(5)}
    for h in hits:
        assert len(h["titles"]) == 6 and not b2.answers(turns[h["id"], h["turn"]])[0][1]
        before = titles[h["id"], h["turn"] - 1] if h["turn"] else []
        assert not set(h["titles"]) & set(before)  # only new pages, as in the loop
        assert h["query"].startswith(turns[h["id"], h["turn"]]["question"])
    broken = [dict(d, greedy=dict(d["greedy"], raw=no("changed"))) for d in decisions]
    _, other = b2.search_gaps(broken, s2g, log=lambda *a, **k: None)
    same, compared, first = b2.compare_with_run(other, [str(tmp_path / "predictions.csv")])
    assert same < compared and first is not None  # a different run is noticed
