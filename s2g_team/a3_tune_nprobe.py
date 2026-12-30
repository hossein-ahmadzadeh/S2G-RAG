"""A3, part 7: picks nprobe, the number of groups one search looks at. CPU only, about 10 min.
    python s2g_team/a3_tune_nprobe.py <folder of the Task 9 vectors> <index folder> <output folder>

Why: the index is fast because a search looks at only 32 of the 16,384 groups.
    But if a good page is in another group, it is not found.
This file finds out if 32 groups are enough, or if a search must look at more groups:
    - For 200 practice questions (dev 1,001-1,200, not the test questions 1-1,000), it compares the
      6 best pages of the index with the full answer. Full answer = looking at all 5.2M pages.
    - It keeps the smallest nprobe that finds at least 95% of the same pages (written in settings.json).
More groups: fewer pages missed, but a slower search.
"""

import json
import os
import sys
import time

import faiss
import numpy as np
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repo folder (above s2g_team)
sys.path.insert(0, repo)  # so that Python finds the folder s2g_mcp
from s2g_mcp import e5_search  # the server's E5 search (parts 1-5)

vectors_dir = sys.argv[1]
index_dir = sys.argv[2]
out_dir = sys.argv[3]

# 1. The 200 practice questions as E5 vectors, made by the server's own encode_query()
dev = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
questions = dev[1000:1200]["question"]  # dev questions 1,001-1,200 (the first row is row 0)
e5_search.tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")  # encode_query() uses these two;
e5_search.model = AutoModel.from_pretrained("intfloat/e5-base-v2")          # in the server add_modes() loads them
query_vectors = []
for question in questions:
    query_vectors.append(e5_search.encode_query(question))
queries = np.vstack(query_vectors)  # one table: 200 rows (one per question) x 768 numbers
print("query vectors:", queries.shape, flush=True)

# 2. The full answer: the 6 best pages of each question, comparing it with all 5.2M pages (slow but exact)
vectors = np.load(vectors_dir + "/doc_embeddings.npy", mmap_mode="r")  # the Task 9 page vectors, read when needed
exact = faiss.IndexFlatIP(768)  # no groups: a search compares the query with every page (score = dot product)
for start in range(0, len(vectors), 100_000):  # 100k pages at a time
    exact.add(vectors[start:start + 100_000].astype(np.float32))
scores, true_rows = exact.search(queries, 6)  # true_rows[i] = the rows of the 6 best pages of question i
del exact  # throws away this 16 GB index: it is not needed any more
print("full answer: 6 pages for each of", len(true_rows), "questions", flush=True)

# 3. For each nprobe: how many of the 6 true pages the index finds, and how long one search takes
index = faiss.read_index(index_dir + "/index.faiss")  # the index of part 6
table = []
for nprobe in [8, 16, 32, 64, 128, 256, 512, 1024]:
    faiss.extract_index_ivf(index).nprobe = nprobe  # how many groups a search looks at
    found = 0
    start_time = time.time()
    for i in range(len(queries)):
        scores, rows = index.search(queries[i:i + 1], 100)  # one search of 100 pages, like best_100()
        found = found + len(set(rows[0][:6]) & set(true_rows[i]))  # how many of its first 6 are true pages
    ms = (time.time() - start_time) * 1000 / len(queries)  # milliseconds per search (FAISS only, not E5)
    recall = found / (6 * len(queries))  # recall@6: the share of the true pages that were found
    table.append({"nprobe": nprobe, "recall_at_6": round(recall, 4), "ms_per_search": round(ms, 2)})
    print(table[-1], flush=True)

# 4. Keep the smallest nprobe with recall@6 of at least 95%, and save it for the server
chosen = table[-1]["nprobe"]  # if no nprobe reaches 95%: the largest one
for row in table:
    if row["recall_at_6"] >= 0.95:
        chosen = row["nprobe"]
        break  # the table goes from small to large nprobe, so the first one found is the smallest
with open(out_dir + "/settings.json", "w") as f:
    json.dump({"nprobe": chosen}, f)  # read by the server (add_modes() in e5_search.py)
with open(out_dir + "/nprobe_table.json", "w") as f:
    json.dump(table, f, indent=1)  # the whole table, for the report
print("nprobe:", chosen, "saved in", out_dir, flush=True)
