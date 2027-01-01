"""B4, step 1: offline replay. Each judge answers the held-out decisions of B1 again, with no search. Minutes, not hours.
    python s2g_team/b4_replay.py <decisions.jsonl.gz of B1 session 1> <decisions.jsonl.gz of session 2> <output folder>
                                 [<judge name>=<LoRA folder> ...]

A decision = one judge call in B1's mining run (HotpotQA train questions): the question, the evidence so far, the
answer of the released judge, and Anahita's strict label ("enough" only if the evidence has a supporting sentence
of every gold page).
    - held out: the 10% of the questions that B2 keeps out of the DPO pairs (the same rule), so no judge trained on them
    - turn 0 is left out: the evidence is still empty, the label is always "not enough", and the loop searches anyway
For each judge it counts, against the label:
    - decision accuracy: the judge says what the label says
    - early stop: the label says "not enough", but the judge says "enough" (it stops too soon)
    - late stop: the label says "enough", but the judge says "not enough" (it searches again for nothing)
    - valid JSON: the judge's answer can be read
The first row is the released judge's answers in B1's log (no GPU needed). Each judge on the command line answers the
decisions again on the GPU (Llama-3.2-3B in SUFF_BASE_PATH + its LoRA), through the authors' own judge call and prompt.
The released judge itself should give the same answers as in B1's log: that checks the replay.
Writes states.jsonl (the held-out decisions), answers_<judge>.jsonl and table_b4_replay.md in the output folder.
"""

import gzip
import hashlib
import json
import os
import sys
import time

decision_files = [sys.argv[1], sys.argv[2]]
out_dir = sys.argv[3]
judges = [arg.split("=", 1) for arg in sys.argv[4:]]  # [[name, LoRA folder], ...]
os.makedirs(out_dir, exist_ok=True)


def held_out(question_id):  # B2's split (b2_pairs.py, seed 13): a fixed number in [0, 1) per question, below 0.1
    number = int(hashlib.sha256(f"13|split|{question_id}".encode()).hexdigest()[:13], 16) / 16**13
    return number < 0.1


def score(name, answers, states):  # one row of the table: answers[i] is the judge's answer to states[i]
    labels = [s["label"] for s in states]
    n = len(labels)
    right = sum(a["verdict"] == label for a, label in zip(answers, labels))
    early = sum(a["verdict"] for a, label in zip(answers, labels) if not label)  # "enough" too soon
    late = sum(not a["verdict"] for a, label in zip(answers, labels) if label)  # "not enough" for nothing
    not_enough = labels.count(False)
    enough = labels.count(True)
    valid = sum(a["parsed_ok"] for a in answers)
    same = sum(a["verdict"] == s["released_answer"]["verdict"] for a, s in zip(answers, states))
    return (f"| {name} | {100 * right / n:.1f} | {early} / {not_enough} ({100 * early / not_enough:.1f}%) | "
            f"{late} / {enough} ({100 * late / enough:.1f}%) | {100 * valid / n:.1f} | {same} / {n} |")


class KeepTexts:  # the judge's tokenizer, but it also keeps the answers it decodes (the authors' call returns only
    def __init__(self, tokenizer):  # the decisions, and we also want the text, to check that it can be read)
        self.tokenizer = tokenizer
        self.texts = []

    def __call__(self, *args, **kwargs):  # text -> tokens
        return self.tokenizer(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):  # the chat format of Llama
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):  # tokens -> text, and keep a copy
        self.texts = self.tokenizer.batch_decode(*args, **kwargs)
        return self.texts


# 1. The held-out decisions of B1, from turn 1 on
states = []
for path in decision_files:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if held_out(d["id"]) and d["turn"] >= 1:
                states.append({"id": d["id"], "turn": d["turn"], "question": d["question"], "context": d["context"],
                               "label": d["label_strict"],
                               "released_answer": d["greedy"]})  # the answer the loop followed: raw, verdict, parsed_ok
questions = len({s["id"] for s in states})
print("held-out decisions:", len(states), "from", questions, "questions", flush=True)
with open(os.path.join(out_dir, "states.jsonl"), "w", encoding="utf-8") as f:
    for s in states:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

# 2. The released judge, from its answers in B1's log (no GPU)
rows = [score("released (B1 log)", [s["released_answer"] for s in states], states)]

# 3. Each judge on the command line answers the same decisions again, on the GPU
if judges:  # only here: steps 1 and 2 need none of these packages
    import torch
    from accelerate import Accelerator
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repo folder (above s2g_team)
    sys.path.insert(0, os.path.join(repo, "inference"))
    import inference_bm25 as s2g  # the authors' code: their judge prompt and judge call

    s2g.accelerator = Accelerator()  # the authors' call sends its inputs to accelerator.device (the first GPU)
    base = os.environ["SUFF_BASE_PATH"]  # Llama-3.2-3B-Instruct, the same variable as for the authors' code
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left", use_fast=False)  # as the authors load it
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    keep = KeepTexts(tokenizer)

for name, lora_dir in judges:
    start = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)  # float16, as in B1 (a T4 has no bfloat16)
    model = PeftModel.from_pretrained(model, lora_dir)  # the judge's LoRA on top of the base model
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(s2g.accelerator.device).eval()
    answers = []
    for i in range(0, len(states), 8):  # 8 decisions at a time, as B1 judged the 8 questions of a batch together
        batch = states[i:i + 8]
        verdicts, _ = s2g.call_suff_gate_batch([s["question"] for s in batch], [s["context"] for s in batch], model, keep)
        for raw, verdict in zip(keep.texts, verdicts):  # verdict: the authors' reading of the answer (True = enough)
            answers.append({"raw": raw, "verdict": verdict, "parsed_ok": isinstance(s2g.safe_json_load(raw.strip()), dict)})
    with open(os.path.join(out_dir, f"answers_{name}.jsonl"), "w", encoding="utf-8") as f:
        for s, a in zip(states, answers):
            f.write(json.dumps({"id": s["id"], "turn": s["turn"], **a}, ensure_ascii=False) + "\n")
    rows.append(score(name, answers, states))
    same_text = sum(a["raw"] == s["released_answer"]["raw"] for a, s in zip(answers, states))
    print(f"{name}: {time.time() - start:.0f} s; the same text as the released judge's answer in B1's log: "
          f"{same_text} of {len(states)}", flush=True)
    del model  # free the GPU for the next judge
    torch.cuda.empty_cache()

# 4. The table
text = (f"Offline replay on the {len(states)} held-out decisions of B1 (turn 1 on, {questions} questions). "
        "Label: Anahita's strict rule. Early stop: share of the \"not enough\" decisions where the judge says \"enough\". "
        "Late stop: share of the \"enough\" decisions where the judge says \"not enough\". The last column compares "
        "each decision with the released judge's in B1's log.\n\n"
        "| Judge | Decision accuracy % | Early stop | Late stop | Valid JSON % | Same decision as B1's log |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
with open(os.path.join(out_dir, "table_b4_replay.md"), "w", encoding="utf-8") as f:
    f.write(text)
print(text)
