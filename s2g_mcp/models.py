"""The models behind the tools. load_all() gives one Models object with the authors' functions inside.

The GPU functions (extract_evidence, judge, answer, chat) take a list of items and return one result per item, in
the same order. They are not safe to run at the same time, so the caller must hold gpu_lock.
"""

import contextlib
import importlib.util
import os
import pickle
import shlex
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

from s2g_mcp.schemas import Answer, Evidence, Gap, Page, Verdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class BadInput(ValueError):
    """The caller sent something wrong. The server shows this message to the client."""


class Models:
    def __init__(self, s2g, dataset):
        from variant_runner import _cuda, _oom_safe, _RecordingTokenizer  # the second one keeps the judge's raw text

        self.s2g = s2g  # the authors' inference_bm25 module with models, searcher and corpus loaded
        self.dataset = dataset
        self._recording_tokenizer = _RecordingTokenizer
        self._oom_safe = _oom_safe
        self._cuda = _cuda
        self.gpu_lock = threading.Lock()  # all GPU functions share the two GPUs
        self.search_lock = threading.Lock()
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

    def peak_gib(self):
        """Highest GPU memory since the start, per GPU, measured as in the runner. Empty on CPU."""
        cuda = self._cuda()
        return [round(cuda.max_memory_allocated(d) / 2**30, 2) for d in range(cuda.device_count())] if cuda else []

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

    def chat(self, items):
        """Free text from the reasoner, greedy, for the agent (A4). Not an MCP tool.
        Items: {"messages": [{"role": str, "content": str}], "max_new_tokens": int}, all with the same limit."""
        import torch

        s2g = self.s2g
        prompts = [s2g.tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True, tokenize=False)
                   for item in items]

        def call(indices):  # the same steps as call_reasoner_batch, which only takes one system and one user text
            inputs = s2g.tokenizer([prompts[i] for i in indices], padding=True, truncation=True,
                                   return_tensors="pt").to(s2g.accelerator.device)
            with torch.no_grad():
                out = s2g.model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                         max_new_tokens=items[0]["max_new_tokens"],
                                         eos_token_id=s2g.tokenizer.eos_token_id, do_sample=False)
            texts = s2g.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            return [t.strip() for t in texts]

        def on_retry(action, n_prompts, error):
            print(f"[s2g_mcp] out of GPU memory in chat ({n_prompts} prompts) -> {action}", flush=True)

        return self._oom_safe(call, len(items), on_retry)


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


def _platform_flags():
    """The runner switches for this machine, as in the Kaggle notebook (Task 1: --fp16 --t4x2)."""
    import torch

    gpus = range(torch.cuda.device_count())
    if not gpus:
        raise RuntimeError("the real backend needs a GPU, use backend='stub' on a laptop")
    if len(gpus) >= 2 and all("T4" in torch.cuda.get_device_name(i) for i in gpus):
        return ["--fp16", "--t4x2"]  # the memory caps 6GiB and 12GiB are the runner's defaults
    if min(torch.cuda.get_device_capability(i) for i in gpus) < (8, 0):
        return ["--fp16"]  # no native bf16
    return []


def load_real(dataset="hotpotqa", judge_dir="", platform="auto"):
    """The real models, loaded by the authors' code with the runner's patches, so they sit as in Task 1.

    Needs LLAMA_PATH, SUFF_BASE_PATH and the BM25 index, like the runner. judge_dir is the judge's LoRA
    folder; "" means SUFF_LORA_PATH, or the released LoraCheckpoint if that is not set either.
    """
    if getattr(sys.modules.get("pyserini"), "_is_stub", False):
        raise RuntimeError("the stub backend was used in this process, start a new one for the real backend")
    missing = [name for name in ("LLAMA_PATH", "SUFF_BASE_PATH") if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"not set: {', '.join(missing)}")
    judge_dir = os.path.abspath(judge_dir or os.getenv("SUFF_LORA_PATH") or os.path.join(REPO_ROOT, "LoraCheckpoint"))
    if not os.path.isfile(os.path.join(judge_dir, "adapter_config.json")):
        raise FileNotFoundError(f"no LoRA adapter in {judge_dir}")
    os.environ["SUFF_LORA_PATH"] = judge_dir
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # as in the authors' main()

    s2g = _authors_module()
    dataset = s2g.infer_dataset_name(dataset)
    import variant_runner

    argv = _platform_flags() if platform == "auto" else shlex.split(platform)
    flags, unknown = variant_runner.parse_flags(argv)
    if unknown:
        raise ValueError(f"unknown platform switches: {unknown}")
    state = variant_runner.apply_patches(s2g, flags)

    s2g.accelerator = s2g.Accelerator()
    with contextlib.chdir(REPO_ROOT):  # the index paths are relative to the repo
        s2g.corpus, s2g.searcher = s2g.load_corpus_and_searcher(dataset)
    s2g.tokenizer, s2g.model, s2g.gate_tokenizer, s2g.gate_model = \
        s2g.load_reasoner_and_gate(types.SimpleNamespace(gpt=False))
    if not state["models"]["judge"]["has_lora"] and not flags.no_sft:
        raise RuntimeError(f"the judge has no LoRA, expected {judge_dir}")
    print(f"[s2g_mcp] loaded: dataset={dataset} pages={len(s2g.corpus)} judge_dir={judge_dir} switches={argv}",
          flush=True)
    m = Models(s2g, dataset)
    if os.getenv("E5_INDEX_DIR"):  # A3: also the modes e5 and hybrid; without it the server is as before
        from s2g_mcp.e5_search import add_modes
        add_modes(m, os.environ["E5_INDEX_DIR"])
    return m


def read_index_once(dataset="hotpotqa"):
    """Read every file of the BM25 index, so it is in memory before something is timed. The first searches on
    Kaggle took up to 9 s, because the index is on a slow disk. Returns (GiB, seconds)."""
    from utils.corpus_selection import get_bm25_resource_paths

    with contextlib.chdir(REPO_ROOT):
        with open(get_bm25_resource_paths(dataset)[1], "rb") as f:
            folder = os.path.abspath(pickle.load(f)["index_dir"])
    step = 64 * 2**20
    parts = [(os.path.join(root, name), start) for root, _, names in os.walk(folder) for name in names
             for start in range(0, os.path.getsize(os.path.join(root, name)), step)]

    def read(part):
        with open(part[0], "rb") as f:
            f.seek(part[1])
            return len(f.read(step))
    t = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        size = sum(pool.map(read, parts))
    return round(size / 2**30, 2), round(time.perf_counter() - t, 1)


_loaded = {}
_load_lock = threading.Lock()


def load_all(backend="stub", dataset="hotpotqa", judge_dir="", platform="auto"):
    """Load once per process and share it: in-memory clients start the server's lifespan again each time."""
    if backend not in ("stub", "real"):
        raise ValueError(f"backend must be stub or real, not '{backend}'")
    key = (backend, dataset) if backend == "stub" else (backend, dataset, judge_dir, platform)
    with _load_lock:
        if key not in _loaded:
            if backend == "stub":
                _loaded[key] = load_stub(dataset)
            elif any(k[0] == "real" for k in _loaded):
                raise RuntimeError("the real models are already loaded with other settings, start a new process")
            else:
                _loaded[key] = load_real(dataset, judge_dir, platform)
        return _loaded[key]
