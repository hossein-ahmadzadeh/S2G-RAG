"""CPU tests for s2g_team/b1_labels.py (B1 oracle labels).

    python -m pytest s2g_team/tests/test_b1_labels.py -q
"""

import csv
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "s2g_team"))

import b1_labels  # noqa: E402

SUPPORT = {"Golf Magazine": ['Golf Magazine is a monthly golf magazine owned by "Time Inc." It was started in 1959.'],
           "Time Inc.": ["Time Inc. is an American media company."]}


def write_train(path, questions):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Question", "Answer", "Documents", "SupportingFacts", "SupportingTexts", "DistractorDocs",
                    "DistractorDocTexts"])
        for i, q in enumerate(questions):
            facts = [[t, 0] for t in SUPPORT]
            w.writerow([f"t{i}", q, "Golf Magazine", json.dumps(list(SUPPORT)), json.dumps(facts),
                        json.dumps([SUPPORT[t][0] for t in SUPPORT]), "[]", "[]"])


def evidence(*sections):
    return "\n\n---\n\n".join(f"[{t}] EVIDENCE:\n" + "\n".join(f"- {s}" for s in sents) for t, sents in sections)


def judge_line(q, turn, context, greedy, samples):
    return {"batch": 0, "turn": turn, "question": q, "raw": "{}", "parsed_ok": True, "verdict": greedy,
            "context": context, "samples": [{"raw": "{}", "parsed_ok": True, "verdict": v} for v in samples]}


def test_labels_strict_page_and_votes(tmp_path):
    q = "Which one is owned by Time Inc?"
    write_train(tmp_path / "train.csv", [q, "Another question?"])
    run = tmp_path / "run"
    run.mkdir()
    lines = [
        judge_line(q, 0, "", False, [False] * 4),                                      # nothing yet
        judge_line(q, 1, evidence(("Golf Magazine", ["Golf is a sport."]),            # both pages, wrong sentence
                                  ("Time Inc.", ["Time Inc. is an American media company."])), True, [True, False, True, True]),
        judge_line(q, 2, evidence(("Golf Magazine", ['Golf Magazine is a monthly golf magazine owned by "Time Inc."']),
                                  ("Time Inc.", ["Time Inc. is an American media company."])), False, [True, False, False, False]),
    ]
    with open(run / "judge_log.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines + [{"batch": 0, "note": "not a judge output"}])
    decisions, summary = b1_labels.build([str(run)], str(tmp_path / "train.csv"), seen={"another question?"})
    assert [(d["label_strict"], d["label_page"]) for d in decisions] == [(False, False), (False, True), (True, True)]
    assert decisions[2]["label_all_sentences"] is True  # one part of a two-sentence HotpotQA "sentence" is enough
    assert [d["mixed"] for d in decisions] == [False, True, True]
    assert decisions[1]["votes_right"] == 1 and decisions[2]["votes_right"] == 1  # right = agrees with strict
    assert summary["page_enough_strict_not"] == 1 and summary["seen_questions_mined"] == 0
    assert decisions[0]["id"] == "t0" and decisions[0]["votes_total"] == 5


def test_sentence_match_allows_split_and_spaces_but_not_other_text():
    s = SUPPORT["Golf Magazine"][0]
    assert b1_labels.same_sentence(s, 'Golf  Magazine is a monthly golf magazine owned by "Time Inc."')
    assert b1_labels.same_sentence(s, "It was started in 1959.")
    assert b1_labels.same_sentence(" The film stars A and B.", "The film stars A and B.")
    assert not b1_labels.same_sentence(s, "Golf Magazine is a magazine.")


def test_script_writes_files_and_checks_dev_overlap(tmp_path):
    q = "Which one is owned by Time Inc?"
    write_train(tmp_path / "train.csv", [q])
    write_train(tmp_path / "dev.csv", ["A dev question?"])
    run = tmp_path / "run"
    run.mkdir()
    ev = evidence(("Golf Magazine", [SUPPORT["Golf Magazine"][0]]), ("Time Inc.", [SUPPORT["Time Inc."][0]]))
    with open(run / "judge_log.jsonl", "w") as f:
        for turn in (1, 2):
            f.write(json.dumps(judge_line(q, turn, ev if turn == 2 else "", turn == 2, [True, False, True, True])) + "\n")
    p = subprocess.run([sys.executable, os.path.join(REPO, "s2g_team", "b1_labels.py"), "--runs", str(run),
                        "--train_csv", str(tmp_path / "train.csv"), "--dev_csv", str(tmp_path / "dev.csv"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert summary["decisions"] == 2 and summary["strict_enough"] == 1 and summary["dev_1_1000_mined"] == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "hand_check.csv", encoding="utf-8")))
    assert len(rows) == 2 and {r["label_strict"] for r in rows} == {"enough", "not enough"}
    assert all(r["hand_label"] == "" for r in rows) and "[Golf Magazine]" in rows[0]["supporting_sentences"]
