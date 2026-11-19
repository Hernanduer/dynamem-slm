"""Shared helpers for the outside benchmarks (data/bench/<name>/items.jsonl): load a model from a frozen code copy,
let it answer prompts closed-loop, normalise and score replies.

Run with the frozen code on the path, never the tree's:
    cd runs/diag/code-gn9 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:../bench ../../../.venv/bin/python ../bench/score.py ...

The model answers each item as the first turn of a fresh conversation, through `slm.harness.run` with one
`slm.harness.Stream` per item (the loop `evaluate.closed_loop` and `chat.py`'s `Session.send` use): it writes its reply token
by token, running its own loop passes and halt gate (thr 0.5, temperature 0). The streams have an empty in-memory file
system and no memory sets, so a tool call gets an error back; an item whose reply made a tool call is scored wrong.
"""
import json
import re

import torch

from text import has_words, norm  # noqa: F401  (re-exported)

from slm.harness import MemFS, Stream, run
from slm.model import load

def read_items(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_tokens(tok, prompt):
    """Tokens the model reads for a prompt as the first turn: <bos><user> PROMPT <asst>."""
    return len(tok.enc(prompt)) + 3


def spelled_share(tok, text):
    """(words spelled letter by letter, words) of a text: a word (a run of letters) is a token when its lower-case form is
    on the list and it is written lower-case or capitalised (`Vocab.enc`)."""
    words = re.findall(r"[A-Za-z]+", text)
    bad = sum(1 for w in words if not (w.lower() in tok and w in (w.lower(), w.capitalize())))
    return bad, len(words)


@torch.no_grad()
def answer(model, prompts, batch=48, max_gen=64, thr=0.5, think=False):
    """-> [(reply text, number of tool calls, truncated, thoughts or None)] in the order of prompts.

    Prompts are run in batches of similar length (each a fresh conversation in lockstep). max_gen: a reply longer than
    this many tokens is cut and counted truncated (every accepted answer here is under 20 tokens)."""
    dev = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        streams = [Stream(MemFS(), {}, model.tok, max_gen=max_gen) for _ in part]
        for st, i in zip(streams, part):
            st.user(prompts[i])
        state = model.init_state(len(part), dev)
        thoughts = [[] for _ in part] if think else None
        run(model, streams, state, thr=thr, thoughts=thoughts)
        for k, (st, i) in enumerate(zip(streams, part)):
            tt = None
            if think:
                tt = " / ".join(" | ".join(model.tok.dec(x).strip() for x in chain) for chain in thoughts[k])
            out[i] = (model.tok.dec(st.answer), len(st.calls), st.truncated, tt)
    return out


def load_model(path):
    torch.manual_seed(0)
    return load(path, "cpu")
