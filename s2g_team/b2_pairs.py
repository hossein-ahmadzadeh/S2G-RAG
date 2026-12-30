"""B2: preference pairs for DPO from the labelled judge decisions of B1.

    1. (Java and the BM25 index, no GPU) which pages does the query of each "not enough" answer find?
       python s2g_team/b2_pairs.py search --decisions DECISIONS [...] --out gap_hits.jsonl.gz --check predictions.csv.gz [...]
    2. (any laptop) build the pairs:
       python s2g_team/b2_pairs.py pairs --decisions DECISIONS [...] --gap_hits gap_hits.jsonl.gz [...] --out OUT

DECISIONS is labels/decisions.jsonl(.gz) from b1_labels.py. A decision has 5 answers of the judge (greedy + 4 samples)
and one label. Both answers of a pair get the same input. Three types:

    early_stop  the label is "not enough": chosen says "not enough", rejected says "enough"
    late_stop   the label is "enough":     chosen says "enough", rejected says "not enough"
    gap         the label is "not enough" and both answers say it: the query of the chosen one finds a missing gold page
                in the top 6 new pages of BM25, the query of the rejected one does not (needs step 1)

Source "sample": both answers come from the judge. Source "correction": no answer was right, so the chosen one is written
by us. For an early stop this is only done if the title of the missing page is in the question or in the evidence;
if not, the judge could not know it.

Doubtful labels are left out (--keep_doubtful keeps them): "not enough" although the answer text is in the evidence or the
page rule says "enough", and "enough" although the answer text is not in the evidence. For yes/no questions only the page
rule is used. A label from --hand_check is never doubtful and replaces the automatic one.

Selection: late_stop, early_stop and gap take turns, so the two stop types stay balanced. At most 3 pairs per question and
30% corrections. 10% of the questions are held out; the split depends only on the question id and the seed, so a question
keeps its side when more runs are added.

Files in --out: pairs_train.jsonl, pairs_held_out.jsonl, stats.json, table_b1.md. A pair holds the question and the evidence;
the training script builds the prompt from them with the judge prompt of inference_bm25.py.
"""

import argparse
import ast
import csv
import gzip
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter, defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (REPO_ROOT, os.path.join(REPO_ROOT, "inference")):
    sys.path.insert(0, path)

from utils.evaluation import normalize_answer  # noqa: E402

ENOUGH = '{"sufficient": true, "gap_items": []}'
TYPES = ("late_stop", "early_stop", "gap")
MAX_TURNS, TOP_DOCS = 4, 6  # as in the mining run


# --------------------------------------------------------------------------- reading
def open_text(path, mode="rt"):
    opener = gzip.open if str(path).endswith(".gz") else open
    return opener(path, mode, encoding="utf-8", newline="")


def read_jsonl(paths):
    rows = []
    for path in paths:
        with open_text(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def read_decisions(paths):
    decisions = read_jsonl(paths)
    keys = Counter((d["id"], d["turn"]) for d in decisions)
    twice = [k for k, n in keys.items() if n > 1]
    if twice:
        raise SystemExit(f"{len(twice)} decisions are in the files twice, for example {twice[0]}")
    return decisions


def answers(d):
    """The judge's answers that parse, greedy first, each text once: [(text, says enough)]."""
    seen = {}
    for a in [d["greedy"], *d["samples"]]:
        if a["parsed_ok"]:
            seen.setdefault(a["raw"].strip(), bool(a["verdict"]))
    return list(seen.items())


# --------------------------------------------------------------------------- step 1: what does each gap find?
class CachedSearcher:
    """The hits of a query do not depend on the pages seen before (the authors filter them later)."""

    def __init__(self, searcher):
        self.searcher, self.hits = searcher, {}

    def search(self, query, k=10):
        if (query, k) not in self.hits:
            self.hits[query, k] = self.searcher.search(query, k=k)
        return self.hits[query, k]


def search_gaps(decisions, s2g, dataset="hotpotqa", log=print):
    """Replays the retrieval of the mining run and searches with every "not enough" answer from the same state.

    Returns the hits, and the titles found so far after each turn: {(id, turn): [titles]}, to compare with the run."""
    by_question = defaultdict(list)
    for d in decisions:
        by_question[d["id"]].append(d)
    hits, titles_so_far = [], {}
    for n, (qid, rows) in enumerate(by_question.items(), 1):
        past_ids, past_titles = [], []
        s2g.searcher.hits.clear()

        def search(items):
            query = s2g.build_query_from_missing(rows[0]["question"], items, dataset_name=dataset)
            titles, _, ids = s2g.bm25_search_batch([query], [past_ids], k=TOP_DOCS, remove_repeat_docs=True)
            return query, titles[0], ids[0]

        for d in sorted(rows, key=lambda r: r["turn"]):
            for text, enough in answers(d):
                if not enough:
                    query, titles, _ = search(s2g.extract_gap_items(s2g.safe_json_load(text)))
                    hits.append({"id": qid, "turn": d["turn"], "raw": text, "query": query, "titles": titles})
            greedy = d["greedy"]
            forced = s2g.should_force_first_retrieval(d["turn"], d["context"], greedy["verdict"])
            if d["turn"] < MAX_TURNS and (forced or not greedy["verdict"]):  # the loop follows the greedy answer
                parsed = s2g.safe_json_load((greedy["raw"] or "").strip())
                items = s2g.extract_gap_items(parsed) if isinstance(parsed, dict) and not forced else []
                _, titles, ids = search(items if isinstance(items, list) else [])
                past_ids += [i for i in ids if i and i not in past_ids]
                past_titles += [t for t in dict.fromkeys(titles) if t not in past_titles and t != "No results found."]
            titles_so_far[qid, d["turn"]] = list(past_titles)
        if n % 100 == 0:
            log(f"{n} of {len(by_question)} questions, {len(hits)} answers searched", flush=True)
    return hits, titles_so_far


def compare_with_run(titles_so_far, prediction_files):
    """How many turns have the same retrieved titles as the mining run? Returns (same, compared, first difference)."""
    csv.field_size_limit(2**31 - 1)
    same, compared, first = 0, 0, None
    for path in prediction_files:
        with open_text(path) as f:
            for row in csv.DictReader(f):
                key = (row["ID"], int(row["Turn"]) - 1)
                if key not in titles_so_far:
                    continue
                compared += 1
                run = ast.literal_eval(row["Retrieved Titles So Far"])
                same += run == titles_so_far[key]
                if first is None and run != titles_so_far[key]:
                    first = {"key": key, "run": run, "replay": titles_so_far[key]}
    return same, compared, first


# --------------------------------------------------------------------------- step 2: pairs
def norm(text):
    return " ".join(str(text or "").lower().split())


def simple(text):
    """Lower case, no punctuation or articles. Some HotpotQA titles have "&amp;" for "&"."""
    return normalize_answer(html.unescape(str(text or "")))


def contains(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {text} "


def is_doubtful(d):
    """The label and a simple look at the evidence do not agree (see the top of the file)."""
    if d["label_by_hand"]:
        return False
    if d["label"] is False and d["label_page"]:
        return True
    answer = simple(d["answer"])
    if answer in ("yes", "no"):
        return False
    return contains(simple(d["context"]), answer) != d["label"]


def missing_titles(d):
    return [t for t, found in d["strict_found"].items() if not found]


def correction(d):
    """A right answer for a decision without one, or None."""
    if d["label"]:
        return ENOUGH
    known = simple(f"{d['question']} {d['context'] or ''}")
    for title in missing_titles(d):
        name = re.sub(r"\s*\([^)]*\)$", "", html.unescape(title))
        if contains(known, simple(name)):
            gap = {"category": "bridge_entity", "target": name, "slot": "identity",
                   "description": f"Information about {name} that is needed to answer the question."}
            return json.dumps({"sufficient": False, "gap_items": [gap]}, ensure_ascii=False)
    return None


def candidates(d, hits, per_decision):
    """All pairs one decision can give: [(type, source, rank, chosen, rejected)], rank 0 first."""
    texts = answers(d)
    right = [t for t, enough in texts if enough == d["label"]]
    wrong = [t for t, enough in texts if enough != d["label"]]
    out = []
    useful, useless = [], []
    if not d["label"]:
        missing = {simple(t) for t in missing_titles(d)}
        for t in right:
            found = hits.get((d["id"], d["turn"], t))
            if found is not None:
                (useful if missing & {simple(x) for x in found} else useless).append(t)
    if right and wrong:
        kind = "late_stop" if d["label"] else "early_stop"
        good = useful or right  # do not teach a gap that finds nothing if there is a better one
        for rank in range(min(per_decision, max(len(good), len(wrong)))):
            out.append((kind, "sample", rank, good[rank % len(good)], wrong[rank % len(wrong)]))
    elif wrong:
        fixed = correction(d)
        if fixed:
            out.append(("late_stop" if d["label"] else "early_stop", "correction", 0, fixed, wrong[0]))
    if useful and useless:
        for rank in range(min(per_decision, max(len(useful), len(useless)))):
            out.append(("gap", "sample", rank, useful[rank % len(useful)], useless[rank % len(useless)]))
    return out


def number(*parts):
    """A fixed pseudo-random number in [0, 1) for these values."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:13], 16) / 16**13


def select(pool, max_per_question=3, max_corrections=0.3):
    """The types take turns until one of the two stop types has nothing left. pool: {type: pairs, best first}."""
    queues = {t: list(pool.get(t, [])) for t in TYPES}
    chosen, per_question, corrections, seen = [], Counter(), 0, set()

    def take(kind):
        nonlocal corrections
        for i, p in enumerate(queues[kind]):
            text = (p["question"], p["context"], p["chosen"], p["rejected"])
            is_correction = p["source"] == "correction"
            if per_question[p["qid"]] >= max_per_question or text in seen:
                continue
            if is_correction and corrections + 1 > max_corrections * len(chosen):
                continue
            del queues[kind][i]
            chosen.append(p)
            per_question[p["qid"]] += 1
            corrections += is_correction
            seen.add(text)
            return True
        return False

    while take("late_stop"):
        if not take("early_stop"):
            chosen.pop()  # keep the two stop types equal
            break
        take("gap")
    return chosen


def apply_hand_check(decisions, files):
    """Reads hand_check.csv: hand_label is "enough" or "not enough"; empty rows and "?" (not sure) are skipped."""
    by_key = {(d["id"], d["turn"]): d for d in decisions}
    for d in decisions:
        d["label"], d["label_by_hand"] = bool(d["label_strict"]), False
    used = changed = 0
    for path in files:
        with open_text(path) as f:
            for row in csv.DictReader(f):
                hand = norm(row["hand_label"])
                if hand in ("", "?"):
                    continue
                if hand not in ("enough", "not enough"):
                    raise SystemExit(f"{path}: hand_label must be 'enough' or 'not enough', not {row['hand_label']!r}")
                d = by_key.get((row["id"], int(row["turn"])))
                if d is None:
                    raise SystemExit(f"{path}: decision {row['id']} turn {row['turn']} is not in --decisions")
                used += 1
                changed += (hand == "enough") != d["label"]
                d["label"], d["label_by_hand"] = hand == "enough", True
    return {"hand_labels": used, "hand_labels_that_change_the_label": changed}


def build_pairs(decisions, hits=(), hand_check=(), seed=13, held_out=0.1, per_decision=2, max_per_question=3,
                max_corrections=0.3, keep_doubtful=False):
    stats = {"decisions": len(decisions), **apply_hand_check(decisions, hand_check)}
    found = {(h["id"], h["turn"], h["raw"]): h["titles"] for h in hits}
    pool = {"train": defaultdict(list), "held_out": defaultdict(list)}
    counts = Counter()
    for d in decisions:
        pairs = candidates(d, found, per_decision)
        if not pairs:
            continue
        counts["decisions_with_a_pair"] += 1
        if is_doubtful(d):
            counts["of_these_doubtful"] += 1
            if not keep_doubtful:
                continue
        split = "held_out" if number(seed, "split", d["id"]) < held_out else "train"
        for kind, source, rank, good, bad in pairs:
            order = (rank, number(seed, kind, d["id"], d["turn"], rank))
            pool[split][kind].append((order, {
                "qid": d["id"], "turn": d["turn"], "type": kind, "source": source, "question": d["question"],
                "context": d["context"] or "", "chosen": good, "rejected": bad}))
    splits, available = {}, {}
    for split, kinds in pool.items():
        kinds = {k: [p for _, p in sorted(v, key=lambda x: x[0])] for k, v in kinds.items()}
        available[split] = {k: len(kinds.get(k, [])) for k in TYPES}
        splits[split] = select(kinds, max_per_question, max_corrections)
    stats.update(counts, doubtful_kept=keep_doubtful, seed=seed, available_pairs=available)
    stats["splits"] = {s: describe(p) for s, p in splits.items()}
    return splits, stats


def describe(pairs):
    corrections = sum(p["source"] == "correction" for p in pairs)
    return {"pairs": len(pairs), "questions": len({p["qid"] for p in pairs}),
            "by_type_and_source": {k: {s: sum(p["type"] == k and p["source"] == s for p in pairs)
                                       for s in ("sample", "correction")} for k in TYPES},
            "by_turn": {str(t): n for t, n in sorted(Counter(p["turn"] for p in pairs).items())},
            "corrections_%": round(100 * corrections / len(pairs), 1) if pairs else 0.0}


def table(stats):
    lines = ["| Pairs | Type | Judge sample | Written correction | Total |", "|---|---|---|---|---|"]
    for split, s in stats["splits"].items():
        for kind, n in s["by_type_and_source"].items():
            lines.append(f"| {split} | {kind} | {n['sample']} | {n['correction']} | {n['sample'] + n['correction']} |")
        samples = sum(n["sample"] for n in s["by_type_and_source"].values())
        lines.append(f"| **{split}** | **all**, {s['questions']} questions | {samples} | {s['pairs'] - samples} | **{s['pairs']}** |")
    return "\n".join(lines) + "\n"


def write(out, splits, stats):
    os.makedirs(out, exist_ok=True)
    for split, pairs in splits.items():
        with open(os.path.join(out, f"pairs_{split}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(out, "table_b1.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(table(stats))


# --------------------------------------------------------------------------- command line
def main(argv=None):
    p = argparse.ArgumentParser(description="B2: preference pairs from the labelled judge decisions of B1")
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("search", help="step 1: search BM25 with the gaps of every 'not enough' answer")
    s.add_argument("--decisions", nargs="+", required=True)
    s.add_argument("--dataset", default="hotpotqa")
    s.add_argument("--check", nargs="+", default=[], help="predictions.csv(.gz) of the mining runs: the replay must find the same pages")
    s.add_argument("--out", required=True)
    b = sub.add_parser("pairs", help="step 2: build the pairs")
    b.add_argument("--decisions", nargs="+", required=True)
    b.add_argument("--gap_hits", nargs="+", default=[], help="from step 1; without it there are no gap pairs")
    b.add_argument("--hand_check", nargs="+", default=[], help="hand_check.csv files with hand_label filled in")
    b.add_argument("--keep_doubtful", action="store_true")
    b.add_argument("--per_decision", type=int, default=2, help="at most this many pairs of one type from one decision")
    b.add_argument("--max_per_question", type=int, default=3)
    b.add_argument("--max_corrections", type=float, default=0.3)
    b.add_argument("--held_out", type=float, default=0.1)
    b.add_argument("--seed", type=int, default=13)
    b.add_argument("--out", required=True)
    a = p.parse_args(argv)
    decisions = read_decisions(a.decisions)

    if a.step == "search":
        import inference_bm25 as s2g

        s2g.corpus, searcher = s2g.load_corpus_and_searcher(a.dataset)
        s2g.searcher = CachedSearcher(searcher)
        hits, titles_so_far = search_gaps(decisions, s2g, a.dataset)
        with open_text(a.out, "wt") as f:
            f.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hits)
        print(f"{len(hits)} answers searched, written to {a.out}")
        if a.check:
            same, compared, first = compare_with_run(titles_so_far, a.check)
            print(f"same pages as the mining run: {same} of {compared} turns ({len(titles_so_far)} decisions)")
            if same != compared or compared != len(titles_so_far):
                raise SystemExit(f"the replay is not the mining run, do not use the hits; first difference: {first}")
        return

    splits, stats = build_pairs(decisions, read_jsonl(a.gap_hits), a.hand_check, a.seed, a.held_out, a.per_decision,
                                a.max_per_question, a.max_corrections, a.keep_doubtful)
    stats["gap_hits"] = bool(a.gap_hits)
    write(a.out, splits, stats)
    print(json.dumps(stats, indent=2))
    print(table(stats))


if __name__ == "__main__":
    main()
