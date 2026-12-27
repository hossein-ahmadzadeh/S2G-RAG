"""B1: oracle labels for the judge decisions of a mining run (--split train --judge_samples 4).

    python s2g_team/b1_labels.py --runs RUN_DIR [RUN_DIR ...] --train_csv data/original/hotpotqa_train.csv --out OUT

A decision is one judge call: the greedy answer plus the sampled ones. Each decision gets two labels:

    strict  "enough" only if, for every gold page, one of its supporting sentences is in the evidence
    page    "enough" if every gold page has sentences in the evidence (any sentences)
    (also saved: all_sentences, "enough" only if every supporting sentence is in the evidence)

The strict label is the one B1 uses; the page label is kept to compare them. A vote is right if it says what the
strict label says. A decision is mixed if its votes disagree: then it has a right and a wrong answer.

Files in --out:
    decisions.jsonl    one line per decision, with both labels and the votes
    summary.json       counts, label agreement, mixed decisions, overlap checks
    hand_check.csv     100 decisions to label by hand (50 strict "enough", 50 "not enough", turn 1 or later)
"""

import argparse
import csv
import glob
import gzip
import json
import os
import random
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "s2g_team"))

HEADER = re.compile(r"^\[(.+?)\] EVIDENCE:\s*$")


def norm(text):
    return " ".join(str(text).lower().split())


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def find_file(folder, name):
    for candidate in (os.path.join(folder, name), os.path.join(folder, name + ".gz")):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"no {name}(.gz) in {folder}")


def evidence_sections(context):
    """{page title: [sentences]} from the evidence text built by append_evidence_context."""
    sections, title = {}, None
    for line in (context or "").splitlines():
        m = HEADER.match(line.strip())
        if m:
            title = m.group(1)
            sections.setdefault(title, [])
        elif title is not None and line.strip().startswith("- "):
            sections[title].append(line.strip()[2:])
    return sections


SPLIT = re.compile(r'(?<=[.!?])["\u201d]?\s+(?=["\u201c]?[A-Z])')


def same_sentence(supporting, picked):
    """The extractor copies sentences; allow small edits at the ends (spaces, a cut-off tail). A HotpotQA
    "sentence" can hold two sentences that the extractor splits, so each part also counts."""
    a, b = norm(supporting), norm(picked)
    if not a or not b:
        return False
    if a == b or a in b or (b in a and len(b) >= 0.8 * len(a)):
        return True
    quotes = '"\u201c\u201d '
    return any(norm(part).strip(quotes) == b.strip(quotes) for part in SPLIT.split(str(supporting).strip()) if part.strip())


def load_gold(train_csv):
    """{normalised question: gold row}. Rows: id, answer, gold titles, supporting sentences per title."""
    csv.field_size_limit(sys.maxsize)
    gold = {}
    with open(train_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            titles = json.loads(row["Documents"])
            support = {t: [] for t in titles}
            for (title, _), text in zip(json.loads(row["SupportingFacts"]), json.loads(row["SupportingTexts"])):
                if text:
                    support.setdefault(title, []).append(text)
            gold.setdefault(norm(row["Question"]), {"id": row["ID"], "answer": row["Answer"], "titles": titles,
                                                    "support": support})
    return gold


def label(context, g):
    sections = evidence_sections(context)
    page = {t: t in sections and bool(sections[t]) for t in g["titles"]}
    strict, every = {}, {}
    for t in g["titles"]:
        sents = g["support"].get(t) or []
        if not sents:  # no supporting sentence known for this page: fall back to the page rule
            strict[t] = every[t] = page[t]
        else:
            found = [any(same_sentence(s, p) for p in sections.get(t, [])) for s in sents]
            strict[t], every[t] = any(found), all(found)
    return all(strict.values()), all(page.values()), strict, page, all(every.values())


def read_decisions(run_dir):
    with open_text(find_file(run_dir, "judge_log.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if "verdict" in r:  # one line per judge output
                yield r


def build(runs, train_csv, dev_csv=None, seen=None):
    gold = load_gold(train_csv)
    decisions, missing = [], 0
    for run_dir in runs:
        for r in read_decisions(run_dir):
            g = gold.get(norm(r["question"]))
            if g is None:
                missing += 1
                continue
            strict, page, strict_found, page_found, every = label(r.get("context"), g)
            votes = [bool(r["verdict"])] + [bool(s["verdict"]) for s in r.get("samples", [])]
            decisions.append({
                "id": g["id"], "question": r["question"], "answer": g["answer"], "run": os.path.basename(run_dir.rstrip("/")),
                "batch": r.get("batch"), "turn": r["turn"], "context": r.get("context"), "gold_titles": g["titles"],
                "label_strict": strict, "label_page": page, "label_all_sentences": every, "strict_found": strict_found, "page_found": page_found,
                "greedy": {"raw": r["raw"], "verdict": bool(r["verdict"]), "parsed_ok": r.get("parsed_ok")},
                "samples": r.get("samples", []), "votes_sufficient": sum(votes), "votes_total": len(votes),
                "votes_right": sum(v == strict for v in votes), "mixed": 0 < sum(votes) < len(votes),
            })
    questions = {d["id"] for d in decisions}
    summary = {
        "runs": [os.path.basename(r.rstrip("/")) for r in runs], "decisions": len(decisions), "questions": len(questions),
        "decisions_without_gold": missing,
        "strict_enough": sum(d["label_strict"] for d in decisions), "page_enough": sum(d["label_page"] for d in decisions),
        "labels_agree": sum(d["label_strict"] == d["label_page"] for d in decisions),
        "page_enough_strict_not": sum(d["label_page"] and not d["label_strict"] for d in decisions),
        "all_sentences_enough": sum(d["label_all_sentences"] for d in decisions),
        "mixed": sum(d["mixed"] for d in decisions),
        "greedy_right_strict": sum(d["greedy"]["verdict"] == d["label_strict"] for d in decisions),
        "greedy_right_page": sum(d["greedy"]["verdict"] == d["label_page"] for d in decisions),
    }
    if seen is not None:  # the judge's training and validation questions must not be mined
        summary["seen_questions_mined"] = len({norm(d["question"]) for d in decisions} & seen)
    if dev_csv:  # test questions (dev 1-1000) and tuning questions (dev 1001-1200) must not be mined
        with open(dev_csv, encoding="utf-8", newline="") as f:
            dev = [norm(row["Question"]) for _, row in zip(range(1200), csv.DictReader(f))]
        mined = {norm(d["question"]) for d in decisions}
        summary["dev_1_1000_mined"] = len(mined & set(dev[:1000]))
        summary["dev_1001_1200_mined"] = len(mined & set(dev[1000:1200]))
    return decisions, summary


def hand_check_sample(decisions, n=100, seed=13):
    later = [d for d in decisions if d["turn"] >= 1]
    rng = random.Random(seed)
    pick = []
    for want in (True, False):
        group = [d for d in later if d["label_strict"] == want]
        pick += rng.sample(group, min(n // 2, len(group)))
    return pick


def write(out, decisions, summary, sample, train_csv):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "decisions.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    support = {g["id"]: g["support"] for g in load_gold(train_csv).values()}
    with open(os.path.join(out, "hand_check.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "id", "turn", "question", "answer", "gold_titles", "supporting_sentences", "evidence",
                    "label_strict", "hand_label"])
        for i, d in enumerate(sample, 1):
            sents = "\n".join(f"[{t}] {s}" for t in d["gold_titles"] for s in support.get(d["id"], {}).get(t, []))
            w.writerow([i, d["id"], d["turn"], d["question"], d["answer"], "; ".join(d["gold_titles"]), sents,
                        d["context"], "enough" if d["label_strict"] else "not enough", ""])


def main():
    p = argparse.ArgumentParser(description="B1: oracle labels for mined judge decisions")
    p.add_argument("--runs", nargs="+", required=True, help="run folders with judge_log.jsonl(.gz), or glob patterns")
    p.add_argument("--train_csv", default=os.path.join(REPO_ROOT, "data", "original", "hotpotqa_train.csv"))
    p.add_argument("--dev_csv", default=None, help="check that no dev question 1-1200 was mined")
    p.add_argument("--out", required=True)
    p.add_argument("--hand_check", type=int, default=100)
    a = p.parse_args()
    runs = [r for pattern in a.runs for r in (sorted(glob.glob(pattern)) or [pattern])]
    import variant_runner

    seen = variant_runner.load_seen_questions(variant_runner.parse_flags([])[0].seen_questions)
    decisions, summary = build(runs, a.train_csv, a.dev_csv, seen)
    write(a.out, decisions, summary, hand_check_sample(decisions, a.hand_check), a.train_csv)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
