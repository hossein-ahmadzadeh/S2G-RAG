"""A3, part 9: the three search modes side by side on the 1,000 test questions of Task 1. CPU only, a few minutes.
    python s2g_team/a3_table.py <a3_run folder of part 8> <a3_run folder of the RAM run> <corpus.pkl> <output folder>

For each mode (bm25, e5, hybrid) it counts:
    - EM and F1 of the answers
    - correct retrieval: the share of questions where every gold page was seen at least once (the authors' rule)
    - EM when every gold page was seen, and EM when not: does the loop use the right pages it finds?
    - against bm25, question by question: where only this mode is right, and where only bm25 is right
    - EM against bm25 in 4 groups of questions: all gold pages seen only here, in both, only with bm25, in neither
    - the cost: ms per search, seconds per question, and RAM
bm25 = Task 1 itself: the client with bm25 gives the same answers as Task 1 (A2, and part 8's 16-question check).
The RAM run = the same notebook with 16 questions per mode, which also keeps the RAM while answering.
Writes table_a2.md and questions.csv (one line per question) in the output folder.
"""

import json
import math
import os
import pickle
import random
import sys

import pandas as pd

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repo folder (above s2g_team)
sys.path.insert(0, repo)  # so that Python finds the folder utils
from utils.evaluation import compute_f1_multiple, ensure_list, exact_match_multiple  # the authors' EM and F1

runs_dir = sys.argv[1]
ram_dir = sys.argv[2]
corpus_path = sys.argv[3]
out_dir = sys.argv[4]
os.makedirs(out_dir, exist_ok=True)
MODES = ["bm25", "e5", "hybrid"]


def em_f1(answer, gold):  # the scores of Table A1 (a2_client.py)
    golds = ensure_list(gold)
    em = float(bool(exact_match_multiple(answer, golds))) if answer else 0.0
    return em, compute_f1_multiple(answer, golds)


def found_all(titles, gold_titles):  # the authors' correct retrieval: every gold page is among the titles seen
    return all(exact_match_multiple(gold, titles) for gold in gold_titles)


def paired_ci(diffs, n_boot=10000, seed=0):  # 95% interval of the mean difference, in points (as in a2_client.py)
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return f"[{100 * means[int(0.025 * n_boot)]:.1f}, {100 * means[int(0.975 * n_boot) - 1]:.1f}]"


def mcnemar_p(b, c):  # exact McNemar test: are b questions "only this mode" against c "only bm25" more than chance?
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


# 1. Task 1 = bm25. The last turn of each question has its answer, gold answers, gold pages and correct retrieval
task1 = pd.read_csv(repo + "/results/runs/hotpotqa_s2g_bm25_n1000_t4_k6_full/predictions.csv.gz",
                    keep_default_na=False)
task1 = task1.sort_values("Turn").groupby("ID", sort=False).tail(1)
questions = []
for _, row in task1.iterrows():
    q = {"id": row["ID"], "gold": row["Gold Answer"], "gold_pages": ensure_list(row["Gold Retrieved Docs"])}
    q["bm25_em"], q["bm25_f1"] = em_f1(str(row["Reasoner Answer"]), q["gold"])
    q["bm25_found"] = row["Correct Retrieval"] in (True, "True")
    questions.append(q)
print("Task 1 questions:", len(questions), flush=True)

# 2. page id -> title, from the BM25 corpus (the same 5.2M pages for every mode)
with open(corpus_path, "rb") as f:
    corpus = pickle.load(f)
print("pages in the corpus:", len(corpus), flush=True)


def seen_titles(page_ids):  # the titles of the pages a question saw
    return [corpus[i].get("title") or "" for i in page_ids]


def read_answers(mode):  # part 8's answers of one mode: question id -> its line
    rows = {}
    with open(f"{runs_dir}/{mode}/answers_strict.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert "error" not in row, row
            rows[row["qid"]] = row
    return rows


# 3. Check: part 8's 16 bm25 questions must give Task 1's correct retrieval (same pages, same rule)
bm25_part8 = read_answers("bm25")
same = sum(found_all(seen_titles(bm25_part8[q["id"]]["seen"]), q["gold_pages"]) == q["bm25_found"]
           for q in questions if q["id"] in bm25_part8)
print(f"check: part 8's bm25 has Task 1's correct retrieval on {same} of {len(bm25_part8)} questions", flush=True)
assert same == len(bm25_part8), "the titles or the rule are not the ones of Task 1"

# 4. e5 and hybrid, question by question
for mode in ["e5", "hybrid"]:
    rows = read_answers(mode)
    for q in questions:
        row = rows[q["id"]]
        q[mode + "_em"], q[mode + "_f1"] = em_f1(row["answer"], q["gold"])
        q[mode + "_found"] = found_all(seen_titles(row["seen"]), q["gold_pages"])
pd.DataFrame(questions).to_csv(out_dir + "/questions.csv", index=False)

# 5. The tables
quality = ["| Mode | EM | F1 | Correct retrieval | EM diff vs bm25 | F1 diff vs bm25 | Correct retrieval diff vs bm25 |",
           "|---|---|---|---|---|---|---|"]
where = ["| Mode | EM when all gold pages seen | EM when not | Right only here / only with bm25 (McNemar p) "
         "| All gold pages seen only here / only with bm25 (McNemar p) |", "|---|---|---|---|---|"]
for mode in MODES:
    em = [q[mode + "_em"] for q in questions]
    f1 = [q[mode + "_f1"] for q in questions]
    found = [float(q[mode + "_found"]) for q in questions]
    em_seen = [q[mode + "_em"] for q in questions if q[mode + "_found"]]
    em_not = [q[mode + "_em"] for q in questions if not q[mode + "_found"]]
    line = f"| {mode} | {100 * sum(em) / len(em):.1f} | {100 * sum(f1) / len(f1):.1f} | {100 * sum(found) / len(found):.1f} |"
    detail = f"| {mode} | {100 * sum(em_seen) / len(em_seen):.1f} ({len(em_seen)} q) | {100 * sum(em_not) / len(em_not):.1f} ({len(em_not)} q) |"
    if mode == "bm25":
        quality.append(line + " | | |")
        where.append(detail + " | |")
        continue
    base_em = [q["bm25_em"] for q in questions]
    base_f1 = [q["bm25_f1"] for q in questions]
    base_found = [float(q["bm25_found"]) for q in questions]
    quality.append(line + f" {paired_ci([a - b for a, b in zip(em, base_em)])} | "
                   f"{paired_ci([a - b for a, b in zip(f1, base_f1)])} | "
                   f"{paired_ci([a - b for a, b in zip(found, base_found)])} |")
    em_only = sum(a > b for a, b in zip(em, base_em))  # right here, wrong with bm25
    em_base_only = sum(a < b for a, b in zip(em, base_em))
    found_only = sum(a > b for a, b in zip(found, base_found))
    found_base_only = sum(a < b for a, b in zip(found, base_found))
    where.append(detail + f" {em_only} / {em_base_only} ({mcnemar_p(em_only, em_base_only):.3f}) | "
                 f"{found_only} / {found_base_only} ({mcnemar_p(found_only, found_base_only):.3f}) |")

# 6. EM in 4 groups of questions: where was every gold page seen, here and with bm25?
# Does a mode answer better on the questions where it finds the gold pages that bm25 misses?
GROUPS = [("only here", True, False), ("both", True, True), ("only with bm25", False, True), ("neither", False, False)]
groups = ["| Mode | All gold pages seen | Questions | EM here | EM with bm25 | EM diff vs bm25 |",
          "|---|---|---|---|---|---|"]
for mode in ["e5", "hybrid"]:
    for name, seen_here, seen_bm25 in GROUPS:
        group = [q for q in questions if q[mode + "_found"] == seen_here and q["bm25_found"] == seen_bm25]
        if not group:  # no question in this group
            groups.append(f"| {mode} | {name} | 0 | | | |")
            continue
        em = [q[mode + "_em"] for q in group]
        base_em = [q["bm25_em"] for q in group]
        diffs = [a - b for a, b in zip(em, base_em)]
        groups.append(f"| {mode} | {name} | {len(group)} | {100 * sum(em) / len(group):.1f} | "
                      f"{100 * sum(base_em) / len(group):.1f} | {100 * sum(diffs) / len(group):.1f} {paired_ci(diffs)} |")


# 7. The cost of each mode: the time of one search, the time of one question, and RAM
def search_ms(calls_path):  # the number of searches and their mean time on the server, in ms
    calls = pd.read_json(calls_path, lines=True)  # one line per tool call (a .gz file is read too)
    ms = calls[calls["tool"] == "search"]["compute_ms"]
    return len(ms), ms.mean()


cost = ["| Mode | Searches | ms per search | s per question | RAM while answering (GiB) | Most RAM in the run (GiB) |",
        "|---|---|---|---|---|---|"]
for mode in MODES:
    if mode == "bm25":  # Task 1 through the tool: A2's run of the 1,000 questions, in the repo
        calls_path = repo + "/results/runs/a2/n1000/calls_strict.jsonl.gz"
        a2_path = repo + "/results/runs/a2/n1000/a2.json"
    else:  # part 8
        calls_path = f"{runs_dir}/{mode}/calls_strict.jsonl"
        a2_path = f"{runs_dir}/{mode}/a2.json"
    searches, ms = search_ms(calls_path)
    with open(a2_path, encoding="utf-8") as f:
        seconds = json.load(f)["rows"]["client strict"]["seconds_per_question"]  # the whole loop (Table A1)
    with open(f"{ram_dir}/{mode}/ram.json", encoding="utf-8") as f:
        ram = json.load(f)
    cost.append(f"| {mode} | {searches} | {ms:.1f} | {seconds:.1f} | {ram['answering_ram_gib']:.1f} | "
                f"{ram['peak_ram_gib']:.1f} |")

text = (f"Table A2, the {len(questions)} test questions of Task 1 (HotpotQA). bm25 = Task 1. "
        "Differences: mode minus bm25, paired 95% bootstrap interval (10,000 resamples, seed 0).\n\n"
        + "\n".join(quality) + "\n\nWhere the differences come from, question by question:\n\n" + "\n".join(where)
        + "\n\nEM in 4 groups of questions, by where every gold page was seen (here, with bm25). "
          "EM diff: mean and paired 95% bootstrap interval, in points.\n\n" + "\n".join(groups)
        + "\n\nThe cost of each mode. ms per search: the mean time of one search on the server (bm25: A2's run of the "
          "1,000 questions, the same machine in another session). s per question: the whole loop. RAM: the run of 16 "
          "questions per mode; while answering = once the models and the index are loaded; the most = while the "
          "models load.\n\n" + "\n".join(cost) + "\n")
with open(out_dir + "/table_a2.md", "w", encoding="utf-8") as f:
    f.write(text)
print(text)
