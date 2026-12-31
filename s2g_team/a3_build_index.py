"""A3, part 6: builds the E5 index of the search tool from the Task 9 page vectors. CPU only, about 1-2 h.

    python s2g_team/a3_build_index.py <folder of the Task 9 vectors> <output folder>

Input (from Task 9): doc_embeddings.npy (5.23M pages x 768 numbers) and doc_ids.pkl (the page id of each row).
Output: index.faiss (~4 GB), doc_ids.pkl and settings.json. The server loads this folder (E5_INDEX_DIR).
"""

import json
import shutil
import sys

import faiss
import numpy as np

vectors_dir = sys.argv[1]
out_dir = sys.argv[2]

# 1. Open the page vectors. mmap_mode="r": read from the disk only when needed, so the 8 GB do not fill the RAM
vectors = np.load(vectors_dir + "/doc_embeddings.npy", mmap_mode="r")
n_pages = vectors.shape[0]
print("pages:", n_pages, flush=True)

# 2. The empty index: 16,384 groups (IVF16384), each number in 1 byte instead of 4 (SQ8), score = dot product
index = faiss.index_factory(768, "IVF16384,SQ8", faiss.METRIC_INNER_PRODUCT)

# 3. Train: K-means on 300k random pages finds the 16,384 group centres
rows = np.random.default_rng(0).choice(n_pages, 300_000, replace=False)
rows.sort()  # reading the rows in order is faster
index.train(vectors[rows].astype(np.float32))
print("trained", flush=True)

# 4. Add all pages, 100k at a time: each page goes into the group of its closest centre
for start in range(0, n_pages, 100_000):
    index.add(vectors[start:start + 100_000].astype(np.float32))
    print("added", min(start + 100_000, n_pages), "of", n_pages, flush=True)

# 5. Save the folder for the server
faiss.write_index(index, out_dir + "/index.faiss")
shutil.copy(vectors_dir + "/doc_ids.pkl", out_dir + "/doc_ids.pkl")
with open(out_dir + "/settings.json", "w") as f:
    json.dump({"nprobe": 32}, f)  # groups a query looks at; part 7 tunes it on dev questions 1,001-1,200
print("saved in", out_dir, flush=True)
