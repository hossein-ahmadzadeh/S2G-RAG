"""A3: the search modes e5 and hybrid of the server's search tool (docs/mcp_tools.md, "Adding a search mode").

e5: E5 turns a text into a vector of 768 numbers with length 1. Texts with close meaning get close vectors.
    The page vectors were made once in Task 9. At search time only the query is turned into a vector.
    score = query vector · page vector (dot product). The pages with the highest scores are the best.
The index (IVF, part 6): K-means put the 5.23M pages into 16,384 groups of close pages (~320 each).
    A query looks only at the 1,024 closest groups (nprobe, picked in part 7), about 330k pages: much faster,
    but a good page in another group can be missed.
hybrid: the best pages of BM25 (same words) and of E5 (same meaning), joined by rrf().
"""

import json
import pickle

import faiss
import torch
from transformers import AutoModel, AutoTokenizer

# Filled once by add_modes(), then used by every search
index = None        # the FAISS index with the page vectors
doc_ids = None      # doc_ids[row] = the page id of that row of the index
tokenizer = None    # E5 part 1: text -> tokens
model = None        # E5 part 2: tokens -> vectors
bm25_search = None  # the server's BM25 search (the authors' code, unchanged)
cache = {}          # query -> its 100 best pages, so the same query is not searched twice


def rrf(rankings, top=6):
    """Reciprocal rank fusion (Cormack et al., 2009): joins several rankings into one.
    A page gets 1 / (60 + rank) from every ranking it is in, so a page high in both wins.
    Example: 3rd and 4th = 1/63 + 1/64 = 0.0315, more than 1st in one ranking only = 1/61 = 0.0164."""
    score = {}
    for ranking in rankings:
        rank = 1
        for page in ranking:
            score[page] = score.get(page, 0) + 1 / (60 + rank)  # get(page, 0) gives 0 for a new page
            rank = rank + 1
    pages = sorted(score, key=score.get, reverse=True)  # highest score first
    return pages[:top]


def encode_query(query):
    """The query as an E5 vector, made exactly like the Task 9 page vectors (_e5_encode() in inference_e5.py)."""
    tokens = tokenizer(["query: " + query.strip()], truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():                                       # only use the model, no training
        token_vectors = model(**tokens).last_hidden_state[0]  # one vector per token
    vector = token_vectors.mean(dim=0)                          # the mean of the token vectors
    vector = vector / vector.norm()                             # length 1
    return vector.numpy().reshape(1, 768)                       # FAISS wants a table of vectors: here 1 row


def best_100(query):
    """The 100 pages closest to the query, best first."""
    if query in cache:
        return cache[query]
    scores, rows = index.search(encode_query(query), 100)  # FAISS: the 100 closest rows
    pages = []
    for row in rows[0]:
        if row != -1:  # -1 = FAISS found no page for this place
            pages.append(doc_ids[row])
    cache[query] = pages
    return pages


def search_e5(query, k, exclude):
    """Mode e5: the k best pages of E5 that are not in exclude (the pages already seen)."""
    result = []
    for page in best_100(query):
        if page not in exclude:
            result.append(page)
        if len(result) == k:
            break
    return result


def search_hybrid(query, k, exclude):
    """Mode hybrid: the 50 best pages of BM25 and of E5, without the pages in exclude, joined by rrf()."""
    bm25_pages = bm25_search(query, 50, exclude)
    e5_pages = search_e5(query, 50, exclude)
    return rrf([bm25_pages, e5_pages], top=k)


def add_modes(models, index_dir):
    """Loads the index folder (parts 6 and 7) and adds the modes e5 and hybrid to the server's search tool."""
    global index, doc_ids, tokenizer, model, bm25_search  # the variables at the top of this file
    index = faiss.read_index(index_dir + "/index.faiss")
    with open(index_dir + "/settings.json") as f:
        faiss.extract_index_ivf(index).nprobe = json.load(f)["nprobe"]  # how many groups a query looks at
    with open(index_dir + "/doc_ids.pkl", "rb") as f:
        doc_ids = pickle.load(f)
    tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")
    model = AutoModel.from_pretrained("intfloat/e5-base-v2")
    bm25_search = models._bm25
    models.search_modes["e5"] = search_e5
    models.search_modes["hybrid"] = search_hybrid


# The flow, from the start:
# 1. Task 9: E5 turned each of the 5,233,329 pages into a vector.
# 2. Part 6 (a3_build_index.py): K-means on 300k random pages found 16,384 group centres.
# 3. Each page went into the group of its closest centre (~320 pages per group).
#    Saved as index.faiss (4 GB: each number in 1 byte).
# 4. Part 7 (a3_tune_nprobe.py): a search will look in 1,024 groups. It then finds 96.4% of the pages that
#    a search of all 5.2M pages finds. Saved in settings.json.
# 5. The server starts: add_modes() loads the index and E5.
# 6. A search: encode_query() turns the query into a vector. best_100() looks only in the 1,024 closest
#    groups (~330k pages, not 5.2M) and keeps the 100 pages with the highest dot product.
# 7. Mode e5: the first k of them not seen yet. Mode hybrid: the 50 best of BM25 and of E5, joined by rrf().
