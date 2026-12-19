"""The models behind the tools. load_all() gives one Models object with the authors' functions inside.

The GPU functions (extract_evidence, judge, answer) take a list of items and return one result per item, in
the same order. They are not safe to run at the same time: the batcher runs them one by one.
"""

import importlib.util
import os
import sys
import threading

from s2g_mcp.schemas import Answer, Evidence, Gap, Page, Verdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class BadInput(ValueError):
    """The caller sent something wrong. The server shows this message to the client."""


class Models:
    def __init__(self, s2g, dataset):
        from variant_runner import _RecordingTokenizer  # keeps the judge's raw text

        self.s2g = s2g  # the authors' inference_bm25 module with models, searcher and corpus loaded
        self.dataset = dataset
        self._recording_tokenizer = _RecordingTokenizer
        # A3 adds "e5" and "hybrid" here: fn(query, k, exclude) -> page ids, best first
        self.search_modes = {"bm25": self._bm25}

    # ----------------------------------------------------------------------- CPU
    def _bm25(self, query, k, exclude):
        _, _, ids = self.s2g.bm25_search_batch([query], [exclude], k=k, remove_repeat_docs=True)
        return [i for i in ids[0] if i]  # the repo returns one page with id "" if nothing is found

    def search(self, query, k=6, mode="bm25", exclude=()):
        if mode not in self.search_modes:
            raise BadInput(f"search mode '{mode}' is not loaded, use one of: {', '.join(self.search_modes)}")
        return [self.page(i) for i in self.search_modes[mode](query, k, list(exclude))]

    def check_page_ids(self, page_ids):
        """Call this before a request joins a batch, so one bad id does not fail the other requests."""
        for i in page_ids:
            if i not in self.s2g.corpus:
                raise BadInput(f"unknown page id: {i}")

    def page(self, page_id):
        self.check_page_ids([page_id])
        doc = self.s2g.corpus[page_id]
        return Page(id=page_id, title=doc.get("title") or "", text=doc.get("text") or "")

    # ----------------------------------------------------------------------- GPU, in batches
    def extract_evidence(self, items):
        """Items: {"question": str, "page_ids": [str], "gap_items": [Gap]}"""
        pages = []
        for item in items:
            self.check_page_ids(item["page_ids"])
            pages.append([self.s2g.corpus[i] for i in item["page_ids"]])
        titles = [[p.get("title", "No results found.") for p in ps] for ps in pages]  # defaults as in the repo
        texts = [[p.get("text", "No results found.") for p in ps] for ps in pages]
        picked = self.s2g.concat_and_pick_sentences_batch(
            questions=[item["question"] for item in items],
            titles_batch=titles,
            texts_batch=texts,
            missing_facts_batch=[[g.model_dump() for g in item["gap_items"]] for item in items],
            dataset_name=self.dataset,
            return_top_k=6,
            max_sents_per_doc=40,
        )
        return [Evidence(evidence=self.s2g.merge_evidence_only(*x)) for x in zip(titles, texts, picked)]

    def judge(self, items):
        """Items: {"question": str, "evidence": str}"""
        tokenizer = self._recording_tokenizer(self.s2g.gate_tokenizer)
        verdicts, gaps = self.s2g.call_suff_gate_batch(
            [item["question"] for item in items], [item["evidence"] for item in items],
            self.s2g.gate_model, tokenizer)
        return [Verdict(sufficient=v, gap_items=[Gap.from_judge(g) for g in gs], raw_output=raw or "")
                for v, gs, raw in zip(verdicts, gaps, tokenizer.last_texts)]

    def answer(self, items):
        """Items: {"task_content": str}"""
        outputs = self.s2g.call_reasoner_batch(
            system_prefixes=self.s2g.get_answer_system_prompt(self.dataset),
            task_contents=[item["task_content"] for item in items],
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=128,
            do_sample=False,
        )
        return [Answer(answer=self.s2g.extract_final_answer_and_rationale(o, "OEQ")[0], raw_output=o) for o in outputs]


# --------------------------------------------------------------------------- loading
def _authors_module():
    """Our own copy of inference_bm25, so nobody else's patches or models in this process can change it."""
    for folder in ("inference", "s2g_team"):  # for variant_runner, and for clients that import the loop helpers
        path = os.path.join(REPO_ROOT, folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location(
        "s2g_mcp_inference_bm25", os.path.join(REPO_ROOT, "inference", "inference_bm25.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_stub(dataset="hotpotqa", world=None):
    """Fake models on CPU. Tests can pass their own World."""
    from s2g_mcp import fakes

    fakes.stub_heavy_packages()
    s2g = _authors_module()
    fakes.install_world(s2g, world or fakes.World())
    return Models(s2g, s2g.infer_dataset_name(dataset))


def load_real(dataset="hotpotqa"):
    raise NotImplementedError("the real backend is not built yet (Step 5), use backend='stub'")


_loaded = {}
_load_lock = threading.Lock()


def load_all(backend="stub", dataset="hotpotqa"):
    """Load once per process and share it: in-memory clients start the server's lifespan again each time."""
    loaders = {"stub": load_stub, "real": load_real}
    if backend not in loaders:
        raise ValueError(f"backend must be stub or real, not '{backend}'")
    with _load_lock:
        if (backend, dataset) not in _loaded:
            _loaded[backend, dataset] = loaders[backend](dataset)
        return _loaded[backend, dataset]
