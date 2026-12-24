"""CPU tests for s2g_team/variant_runner.py. No GPU, no models, no index.

The authors' real loop (inference_bm25.run_system / main_batch) runs against a tiny fake world:
fake judge, fake reasoner (selector + answerer), fake BM25 searcher. We check that each switch changes
exactly what it should, and that the default runner (speed-ups + logs) leaves outputs unchanged.

    pip install torch pandas scikit-learn pytest      # CPU is enough
    python -m pytest s2g_team/tests -q
"""

import importlib
import json
import os
import sys

import pandas as pd
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "s2g_team"))
sys.path.insert(0, os.path.join(REPO, "inference"))

from s2g_mcp.fakes import GAP, FakeModel, World, default_judge, install_world, stub_heavy_packages  # noqa: E402

stub_heavy_packages()

import variant_runner as vr  # noqa: E402


# --------------------------------------------------------------------------- helpers
def fresh_module():
    sys.modules.pop("inference_bm25", None)
    return importlib.import_module("inference_bm25")


@pytest.fixture
def data_csv(tmp_path):
    rows = [{"ID": f"q{i}", "Question": f"Who directed film number {i}?", "Answer": "Chris Columbus",
             "Documents": str(["Doc 1", "Doc 2"])} for i in range(5)]
    path = tmp_path / "dev.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def run(tmp_path, data_csv, argv, world=None, max_turns=4, patch=True, name="out"):
    world = world or World()
    s2g = fresh_module()
    flags, rest = vr.parse_flags(argv)
    assert rest == [], rest
    state = vr.apply_patches(s2g, flags) if patch else {}
    install_world(s2g, world)
    out = str(tmp_path / f"{name}.csv")
    s2g.run_system(input_file=data_csv, output_file=out, question_type="OEQ", log_file=str(tmp_path / f"{name}.log"),
                   dataset_name="hotpotqa", batch_size=2, max_turns=max_turns, top_docs=6, remove_repeat_docs=True,
                   start_index=0, end_index=5)
    return pd.read_csv(out), world, state


def final_rows(df):
    return df.sort_values(["ID", "Turn"]).groupby("ID").tail(1).set_index("ID")


# --------------------------------------------------------------------------- tests
def test_parse_flags_separates_ours_from_authors():
    flags, rest = vr.parse_flags(["--no_judge", "--experiment_name", "x", "--max_turns", "1", "--fp16"])
    assert flags.no_judge and flags.fp16 and rest == ["--experiment_name", "x", "--max_turns", "1"]
    assert vr.variant_name(flags) == "nojudge"
    with pytest.raises(SystemExit):
        vr.parse_flags(["--stop_only", "--never_stop"])


def test_default_runner_and_logs_do_not_change_outputs(tmp_path, data_csv):
    plain, _, _ = run(tmp_path, data_csv, [], patch=False, name="plain")
    logs = ["--judge_log", str(tmp_path / "j.jsonl"), "--timing_log", str(tmp_path / "t.jsonl")]
    ours, _, state = run(tmp_path, data_csv, logs, name="ours")
    pd.testing.assert_frame_equal(plain, ours)
    assert len(plain) > 5  # several turns happened
    t = [json.loads(x) for x in open(tmp_path / "t.jsonl")]
    assert [r["n_questions"] for r in t] == [2, 2, 1] and state["batch_index"] == 3


def test_plain_flag_matches_too(tmp_path, data_csv):
    plain, _, _ = run(tmp_path, data_csv, [], patch=False, name="plain")
    ours, _, _ = run(tmp_path, data_csv, ["--plain"], name="ours")
    pd.testing.assert_frame_equal(plain, ours)


def test_no_judge_uses_all_turns_and_plain_question(tmp_path, data_csv):
    df, world, _ = run(tmp_path, data_csv, ["--no_judge"])
    assert df.groupby("ID")["Turn"].max().eq(5).all()          # T=4 retrievals + final answer turn
    assert len(world.queries) == 5 * 4
    assert all(q.startswith("Who directed film number") and q.endswith("?") for q in world.queries)
    assert not df["Gate Output"].any()


def test_no_judge_retrieves_new_docs_each_turn(tmp_path, data_csv):
    df, _, _ = run(tmp_path, data_csv, ["--no_judge"])
    last = final_rows(df)
    titles = last["Retrieved Titles So Far"].map(eval)
    assert titles.map(len).eq(4 * 6).all()  # 4 rounds x 6 docs, all different (de-dup on)


def test_no_extractor_appends_raw_docs(tmp_path, data_csv):
    df, world, _ = run(tmp_path, data_csv, ["--no_extractor"])
    assert world.selector_calls == 0
    last = final_rows(df)
    assert (last["Evidence Context So Far"] == last["Raw Retrieved Docs"]).all()
    assert last["Evidence Context So Far"].str.contains(r"\[Doc \d+\]\nDoc", regex=True).all()


def test_standard_rag_is_one_retrieval_of_raw_docs(tmp_path, data_csv):
    df, world, _ = run(tmp_path, data_csv, ["--no_judge", "--no_extractor"], max_turns=1)
    assert len(world.queries) == 5 and world.selector_calls == 0 and world.answer_calls == 5
    assert df.groupby("ID")["Turn"].max().eq(2).all()


def test_naive_generation_has_no_context(tmp_path, data_csv):
    df, world, _ = run(tmp_path, data_csv, ["--no_judge"], max_turns=0)
    assert len(df) == 5 and world.queries == [] and world.answer_calls == 5
    assert all(p.endswith("Context:\n") for p in world.answer_prompts)


def test_stop_only_keeps_stopping_but_query_is_question(tmp_path, data_csv):
    full, wf, _ = run(tmp_path, data_csv, [], name="full")
    so, ws, _ = run(tmp_path, data_csv, ["--stop_only"], name="so")
    assert any("Home Alone director" in q for q in wf.queries)
    assert not any("Home Alone" in q for q in ws.queries)
    assert so["Gate Output"].any()                                   # the judge still stops some questions
    assert any("Home Alone director" in h for h in ws.selector_hints)  # hints still reach the extractor


def test_never_stop_keeps_gap_queries_and_runs_to_budget(tmp_path, data_csv):
    df, world, _ = run(tmp_path, data_csv, ["--never_stop"])
    assert df.groupby("ID")["Turn"].max().eq(5).all()
    assert not df["Gate Output"].any()
    # gap items only exist while the judge says insufficient, so the first query is gap-guided
    assert any("Home Alone director" in q for q in world.queries)


def test_no_gap_hints_only_changes_extractor_prompt(tmp_path, data_csv):
    _, world, _ = run(tmp_path, data_csv, ["--no_gap_hints"])
    assert world.selector_hints and all(h == "None." for h in world.selector_hints)
    assert any("Home Alone director" in q for q in world.queries)  # queries still use the gaps


def test_max_gap_items(tmp_path, data_csv):
    many = [dict(GAP, target=f"T{i}", slot=f"s{i}") for i in range(4)]
    judge = lambda q, c: json.dumps({"sufficient": False, "gap_items": many})
    _, w3, _ = run(tmp_path, data_csv, [], world=World(judge), max_turns=1, name="a")
    _, w1, _ = run(tmp_path, data_csv, ["--max_gap_items", "1"], world=World(judge), max_turns=1, name="b")
    assert w3.queries[0].endswith("T0 s0 T1 s1 T2 s2") and w1.queries[0].endswith("? T0 s0")


def test_judge_log_records_string_booleans_and_forced_retrieval(tmp_path, data_csv):
    # The judge says "sufficient": "false" (a string). bool("false") is True in Python, so the authors'
    # code stops. The log must show it; the outputs must equal a run without logging.
    judge = lambda q, c: '{"sufficient": "false", "gap_items": []}'
    plain, _, _ = run(tmp_path, data_csv, [], world=World(judge), patch=False, name="p")
    log = tmp_path / "judge.jsonl"
    ours, _, state = run(tmp_path, data_csv, ["--judge_log", str(log)], world=World(judge), name="o")
    pd.testing.assert_frame_equal(plain, ours)
    recs = [json.loads(x) for x in open(log)]
    verdicts = [r for r in recs if "verdict" in r]
    forced = [r for r in recs if r.get("event") == "forced_first_retrieval"]
    assert len(forced) == 5 and state["forced_first_retrievals"] == 5  # turn 0, empty context
    assert all(r["string_bool"] and r["sufficient_raw"] == "false" and r["verdict"] for r in verdicts)
    assert {r["turn"] for r in verdicts} == {0, 1}


def test_judge_log_marks_unparseable_output(tmp_path, data_csv):
    log = tmp_path / "judge.jsonl"
    run(tmp_path, data_csv, ["--judge_log", str(log)], world=World(lambda q, c: "I think yes"), max_turns=1)
    recs = [json.loads(x) for x in open(log) if "verdict" in x]
    assert recs and all(not r["parsed_ok"] and r["verdict"] is False for r in recs)


def test_no_sft_skips_lora():
    import peft
    original = peft.PeftModel.from_pretrained
    try:
        s2g = fresh_module()
        vr.apply_patches(s2g, vr.parse_flags(["--no_sft"])[0])
        assert peft.PeftModel.from_pretrained("BASE", "path") == "BASE"
    finally:
        peft.PeftModel.from_pretrained = original


def test_fp16_flag_disables_bf16():
    original = torch.cuda.is_bf16_supported
    try:
        vr.apply_patches(fresh_module(), vr.parse_flags(["--fp16"])[0])
        assert torch.cuda.is_bf16_supported() is False
    finally:
        torch.cuda.is_bf16_supported = original


# --------------------------------------------------------------------------- out-of-memory retry
class OomModel(FakeModel):
    """Raises out-of-memory above `max_prompts` prompts, or for the first `fail_first` calls."""

    def __init__(self, max_prompts=99, fail_first=0):
        self.max_prompts, self.fail_first, self.calls = max_prompts, fail_first, 0

    def generate(self, input_ids, attention_mask=None, **kw):
        self.calls += 1
        if self.calls <= self.fail_first or input_ids.shape[0] > self.max_prompts:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.73 GiB. GPU 0 has ...")
        return super().generate(input_ids, attention_mask, **kw)


@pytest.fixture
def saving_used(monkeypatch):
    import contextlib
    used = []

    @contextlib.contextmanager
    def fake():
        used.append(1)
        yield
    monkeypatch.setattr(vr, "_memory_saving_attention", fake)  # the real one needs transformers
    return used


def run_with_models(monkeypatch, tmp_path, data_csv, argv, reasoner=None, judge=None, name="oom"):
    original = install_world

    def patched(s2g, world):
        original(s2g, world)
        s2g.model, s2g.gate_model = reasoner or s2g.model, judge or s2g.gate_model
    monkeypatch.setitem(globals(), "install_world", patched)
    try:
        return run(tmp_path, data_csv, argv, name=name)
    finally:
        monkeypatch.setitem(globals(), "install_world", original)


def test_oom_retry_gives_the_same_outputs_and_logs(monkeypatch, tmp_path, data_csv, saving_used):
    log_a, log_b, timing = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "t.jsonl"
    normal, _, st = run(tmp_path, data_csv, ["--judge_log", str(log_a)], name="normal")
    assert st["oom_retries"] == 0 and not saving_used
    ours, _, st = run_with_models(monkeypatch, tmp_path, data_csv,
                                  ["--judge_log", str(log_b), "--timing_log", str(timing)],
                                  reasoner=OomModel(max_prompts=1), judge=OomModel(max_prompts=1))
    pd.testing.assert_frame_equal(normal, ours)
    assert open(log_a).read() == open(log_b).read()  # every judge text once, in the same order
    assert st["oom_retries"] > 0 and saving_used
    assert any("oom_retries" in json.loads(x) for x in open(timing))


def test_oom_retry_does_not_split_when_memory_saving_attention_is_enough(monkeypatch, tmp_path, data_csv, saving_used):
    _, _, st = run_with_models(monkeypatch, tmp_path, data_csv, [], reasoner=OomModel(fail_first=1))
    assert st["oom_retries"] == 1 and len(saving_used) == 1


def test_oom_on_a_single_prompt_is_raised(monkeypatch, tmp_path, data_csv, saving_used):
    with pytest.raises(torch.OutOfMemoryError):
        run_with_models(monkeypatch, tmp_path, data_csv, [], reasoner=OomModel(max_prompts=0))


def test_plain_has_no_oom_retry(monkeypatch, tmp_path, data_csv, saving_used):
    with pytest.raises(torch.OutOfMemoryError):
        run_with_models(monkeypatch, tmp_path, data_csv, ["--plain"], reasoner=OomModel(fail_first=1))
    assert not saving_used


# --------------------------------------------------------------------------- B1 mining flags
class SamplingJudgeModel(FakeModel):
    """Records the generate() settings; while sampling, the fake judge below says 'sufficient'."""

    def __init__(self, mode):
        self.mode, self.calls = mode, []

    def generate(self, input_ids, attention_mask=None, **kw):
        self.calls.append({k: kw.get(k) for k in ("do_sample", "temperature", "top_p", "top_k")})
        self.mode["sampling"] = bool(kw.get("do_sample"))
        return super().generate(input_ids, attention_mask, **kw)


def sampling_world(mode):
    def judge(question, context):
        if mode.get("sampling"):
            return '{"sufficient": true, "gap_items": []}'
        return default_judge(question, context)
    return World(judge)


def test_mining_flags_parse_and_name():
    flags, _ = vr.parse_flags(["--split", "train", "--judge_samples", "4", "--judge_log", "j.jsonl"])
    assert flags.judge_temperature == 0.8 and vr.variant_name(flags) == "train+s4t0.8"
    # The notebook names the run from VARIANT_FLAGS alone, before it adds --judge_log: that must parse.
    alone, _ = vr.parse_flags(["--split", "train", "--judge_samples", "4", "--judge_temperature", "0.8"])
    assert vr.variant_name(alone) == "train+s4t0.8"
    with pytest.raises(SystemExit):
        vr.main(["--judge_samples", "4"])  # a real run still needs the judge log: samples go only there
    with pytest.raises(SystemExit):
        vr.parse_flags(["--judge_samples", "4", "--judge_log", "j", "--no_judge"])


def test_judge_samples_go_only_to_the_judge_log(monkeypatch, tmp_path, data_csv):
    plain_log, mine_log = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    mode = {}
    model = SamplingJudgeModel(mode)
    original = install_world

    def patched(s2g, world):
        original(s2g, world)
        s2g.gate_model = model
    monkeypatch.setitem(globals(), "install_world", patched)
    try:
        normal, _, _ = run(tmp_path, data_csv, ["--judge_log", str(plain_log)], world=sampling_world(mode),
                           name="normal")
        model.calls.clear()
        torch.manual_seed(123)
        expected_next = torch.rand(1)
        torch.manual_seed(123)
        mined, _, _ = run(tmp_path, data_csv, ["--judge_log", str(mine_log), "--judge_samples", "4",
                                               "--judge_temperature", "0.8"], world=sampling_world(mode), name="mined")
    finally:
        monkeypatch.setitem(globals(), "install_world", original)

    pd.testing.assert_frame_equal(normal, mined)          # the loop follows the greedy judge only
    assert torch.equal(torch.rand(1), expected_next)      # the random state is restored after sampling
    greedy = [c for c in model.calls if not c["do_sample"]]
    sampled = [c for c in model.calls if c["do_sample"]]
    assert len(sampled) == 4 * len(greedy)                # 4 sampled calls per judge call, same batch
    assert all(c == {"do_sample": True, "temperature": 0.8, "top_p": 1.0, "top_k": 0} for c in sampled)

    a = [json.loads(x) for x in open(plain_log) if '"verdict"' in x]
    b = [json.loads(x) for x in open(mine_log) if '"verdict"' in x]
    assert [r["raw"] for r in a] == [r["raw"] for r in b]  # greedy texts unchanged
    for r in b:
        assert len(r["samples"]) == 4 and all(s["verdict"] and s["parsed_ok"] for s in r["samples"])
        assert r["votes_total"] == 5 and r["votes_sufficient"] == 4 + int(r["verdict"])
        assert "context" in r and r["context_words"] == len((r["context"] or "").split())
    assert any(not r["verdict"] for r in b)                # so some decisions are mixed (right and wrong votes)


def test_split_train_reads_train_file_and_drops_seen_questions(tmp_path, data_csv):
    train = tmp_path / "hotpotqa_train.csv"
    rows = [{"ID": f"t{i}", "Question": f"Who directed film number {i}?", "Answer": "Chris Columbus",
             "Documents": str(["Doc 1", "Doc 2"])} for i in range(6)]
    pd.DataFrame(rows).to_csv(train, index=False)
    seen = tmp_path / "judge_train.jsonl"
    with open(seen, "w") as f:  # matched by question text, ignoring case and spacing
        for q in ["who directed  FILM number 1?", "Who directed film number 4?"]:
            f.write(json.dumps({"id": "x", "question": q, "sufficient": False}) + "\n")
    df, _, state = run(tmp_path, data_csv, ["--split", "train", "--seen_questions", str(seen)], name="train")
    assert sorted(df.ID.unique()) == ["t0", "t2", "t3", "t5"]   # dev.csv was replaced by the train file
    assert state["data"]["kept"] == 4 and state["data"]["dropped_seen"] == 2


def test_real_judge_training_questions_are_loaded():
    seen = vr.load_seen_questions(os.path.join(REPO, "data", "hotpotqa_lora", "train.jsonl"))
    assert 0 < len(seen) <= 3000


def test_seen_questions_take_several_files_and_default_to_judge_train_and_validation(tmp_path):
    folder = os.path.join(REPO, "data", "hotpotqa_lora")
    flags, _ = vr.parse_flags(["--split", "train"])
    assert flags.seen_questions == [os.path.join(folder, "train.jsonl"), os.path.join(folder, "validation.jsonl")]
    train, validation = (vr.load_seen_questions(os.path.join(folder, f)) for f in ("train.jsonl", "validation.jsonl"))
    assert vr.load_seen_questions(flags.seen_questions) == train | validation
    assert len(validation - train) > 0  # the validation file really adds questions
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"question": "Q one?"}) + "\n")
    b.write_text(json.dumps({"question": "q  ONE?"}) + "\n" + json.dumps({"question": "Q two?"}) + "\n")
    flags, rest = vr.parse_flags(["--seen_questions", str(a), str(b), "--max_turns", "4"])
    assert flags.seen_questions == [str(a), str(b)] and rest == ["--max_turns", "4"]
    assert vr.load_seen_questions(flags.seen_questions) == {"q one?", "q two?"}
