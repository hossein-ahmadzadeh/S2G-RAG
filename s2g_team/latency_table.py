"""The latency table (the paper's Table 3): seconds per question of Standard RAG, S2G-RAG without the extractor,
and S2G-RAG, from the timing logs of our runs (HotpotQA, BM25, the 1,000 test questions). CPU only, one second.
    python s2g_team/latency_table.py

Timing rule: the first batch is left out (warm-up); seconds per question = the time of the other batches / their
questions. Times depend on the hardware, so all runs must be on the same GPUs with the same batch size, and we
compare ratios with the paper, not the seconds themselves.
Writes results/latency_table.md.
"""

import json
import os

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repo folder (above s2g_team)
RUNS = [  # (name in the paper, our run folder, the paper's seconds per question in Table 3)
    ("Standard RAG", "hotpotqa_s2g_bm25_n1000_t1_k6_noext+nojudge", 0.3787),
    ("Ours w/o extractor", "hotpotqa_s2g_bm25_n1000_t4_k6_noext", 1.9552),
    ("S2G-RAG (ours)", "hotpotqa_s2g_bm25_n1000_t4_k6_full", 1.6085),
]

# 1. Each run: EM, F1, GPUs and batch size (result.json), and the time of each batch (timing.jsonl)
rows = []
for name, folder, paper_seconds in RUNS:
    with open(f"{repo}/results/runs/{folder}/result.json", encoding="utf-8") as f:
        result = json.load(f)
    with open(f"{repo}/results/runs/{folder}/timing.jsonl", encoding="utf-8") as f:
        batches = [json.loads(line) for line in f]  # one line per batch of questions
    after_warmup = batches[1:]  # the first batch is the warm-up
    seconds = sum(b["seconds"] for b in after_warmup) / sum(b["n_questions"] for b in after_warmup)
    retries = sum(len(b.get("oom_retries", [])) for b in batches)  # out-of-memory retries: each one adds time
    retry_batches = sum(1 for b in batches if b.get("oom_retries"))
    rows.append({"name": name, "EM": result["EM"], "F1": result["F1"], "seconds": seconds, "paper": paper_seconds,
                 "retries": retries, "retry_batches": retry_batches, "batches": len(batches),
                 "gpu": result["gpu"], "batch_size": result["batch_size"]})
    print(f"{name}: {folder}, {result['gpu']}, batch size {result['batch_size']}, {len(batches)} batches")

# 2. Same GPUs and same batch size, or the times cannot be compared
for row in rows:
    assert row["gpu"] == rows[0]["gpu"] and row["batch_size"] == rows[0]["batch_size"], row["name"]

# 3. The table. Ratio = seconds per question / those of S2G-RAG (the last run)
full, no_extractor = rows[2], rows[1]
lines = ["| Method | EM | F1 | s per question | Ratio to S2G-RAG | Paper: s per question | Paper: ratio "
         "| Out-of-memory retries (batches) |", "|---|---|---|---|---|---|---|---|"]
for row in rows:
    lines.append(f"| {row['name']} | {row['EM']:.1f} | {row['F1']:.1f} | {row['seconds']:.2f} | "
                 f"{row['seconds'] / full['seconds']:.2f} | {row['paper']:.4f} | {row['paper'] / full['paper']:.2f} | "
                 f"{row['retries']} ({row['retry_batches']} of {row['batches']}) |")
cut = 100 * (1 - full["seconds"] / no_extractor["seconds"])  # how much faster the extractor makes the loop
paper_cut = 100 * (1 - full["paper"] / no_extractor["paper"])
text = (f"Latency on HotpotQA with BM25, the 1,000 test questions, {len(full['gpu'])} x {full['gpu'][0]}, "
        f"{full['batch_size']} questions per batch. The first batch (warm-up) is left out.\n\n"
        + "\n".join(lines)
        + f"\n\nThe extractor cuts the time per question by {cut:.1f}% (paper: {paper_cut:.1f}%). "
          f"Without the extractor the prompts are longer: {no_extractor['retries']} out-of-memory retries ran parts "
          f"of {no_extractor['retry_batches']} batches again, which adds time.\n")
with open(repo + "/results/latency_table.md", "w", encoding="utf-8") as f:
    f.write(text)
print(text)
