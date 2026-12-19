"""Fake models, searcher and corpus. Used by the runner tests, the server tests and the stub backend.

No GPU, Java, index or model files are needed. This file must not import mcp or pydantic, so the runner
tests also run where they are not installed. Never import it for a real run: stub_heavy_packages()
replaces the packages that the real models need.
"""

import hashlib
import json
import re
import sys
import types

import torch


# --------------------------------------------------------------------------- stub heavy packages
def _stub(name, **attrs):
    if name in sys.modules and not getattr(sys.modules[name], "_is_stub", False):
        return
    mod = types.ModuleType(name)
    mod._is_stub = True
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


class _FakePeftModel:
    @staticmethod
    def from_pretrained(base, path, **kw):
        return ("LORA", base)


def stub_heavy_packages():
    """Call this before inference_bm25 is imported."""
    _stub("accelerate", Accelerator=type("Accelerator", (), {"device": "cpu"}))
    _stub("openai", OpenAI=object)
    _stub("pyserini")
    _stub("pyserini.search")
    _stub("pyserini.search.lucene", LuceneSearcher=object)
    _stub("peft", PeftModel=_FakePeftModel)


# --------------------------------------------------------------------------- fake world
GAP = {"category": "bridge", "target": "Home Alone", "slot": "director", "description": "who directed it"}


def default_judge(question, context):
    """Insufficient with one gap until the context has > 40 words, then sufficient."""
    if len(context.split()) > 40:
        return '{"sufficient": true, "gap_items": []}'
    return json.dumps({"sufficient": False, "gap_items": [GAP]})


class World:
    def __init__(self, judge=default_judge, chat=lambda prompt: "This is a fake chat answer."):
        self.judge = judge
        self.chat = chat  # only for the agent's chat(), gets the whole prompt as text
        self.queries = []
        self.selector_calls = 0
        self.selector_hints = []
        self.answer_calls = 0
        self.answer_prompts = []
        self.corpus = {
            f"d{i}": {"title": f"Doc {i}",
                      "text": f"Doc {i} first sentence has words. Doc {i} second sentence. Doc {i} third one."}
            for i in range(40)
        }


class _Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self, respond):
        self.respond = respond
        self.pending = []

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
        return "\n<<USER>>\n".join(m["content"] for m in msgs)

    def __call__(self, prompts, **kw):
        self.pending = list(prompts)
        n = len(prompts)
        return _Batch(input_ids=torch.zeros(n, 3, dtype=torch.long), attention_mask=torch.ones(n, 3, dtype=torch.long))

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.respond(p) for p in self.pending]


class FakeModel:
    def generate(self, input_ids, attention_mask=None, **kw):
        return torch.zeros(input_ids.shape[0], input_ids.shape[1] + 2, dtype=torch.long)


class FakeSearcher:
    def __init__(self, world):
        self.world = world

    def search(self, q, k=10):
        self.world.queries.append(q)
        ranked = sorted(self.world.corpus, key=lambda d: hashlib.md5((q + d).encode()).hexdigest())
        return [types.SimpleNamespace(docid=d) for d in ranked[:k]]


def install_world(s2g, world):
    def judge_respond(prompt):
        m = re.search(r"QUESTION:\n(.*?)\n\nCONTEXT:\n(.*?)\n\nPlease ONLY", prompt, re.S)
        return world.judge(m.group(1), m.group(2))

    def reasoner_respond(prompt):
        if "NUMBERED SENTENCES" in prompt:
            world.selector_calls += 1
            world.selector_hints.append(re.search(r"MISSING FACTS TO FILL:\n(.*?)\n\n", prompt, re.S).group(1))
            return '{"evidence_global_ids": [1, 2]}'
        if not prompt.startswith((s2g.force_answer_prompt, s2g.TRIVIAQA_FORCE_ANSWER_PROMPT)):
            return world.chat(prompt)
        world.answer_calls += 1
        world.answer_prompts.append(prompt)
        return "Answer: Chris Columbus Rationale: it says so"

    s2g.accelerator = types.SimpleNamespace(device="cpu")
    s2g.gate_tokenizer = FakeTokenizer(judge_respond)
    s2g.gate_model = FakeModel()
    s2g.tokenizer = FakeTokenizer(reasoner_respond)
    s2g.model = FakeModel()
    s2g.searcher = FakeSearcher(world)
    s2g.corpus = world.corpus
