"""The data of 17 November (the user's decision of that morning), the model driving: its own
thoughts, its own gate; a question counts when every token of its answer is right.

  chain_not   rules whose second thing must NOT be true (`slm.tasks.both(w, nots=0.5)`), by kind
  var_if      a variable followed to its number, then compared, then a word chosen (`slm.tasks.var_if`)
  reading     who / what color / where: what the passage says, and what it does not ("it does not say")
  wordings    every task that is asked in more than one way: its first wording against the others

argv: checkpoint... (from a code folder that has these tasks, with PYTHONPATH=.)"""
import random
import re
import sys

import torch

from hops import score
from probe import Script
from slm.data import as_tensor
from slm.model import load
from slm.tasks import TASKS, both, say, t_apart, t_passage, var_if

GEN = {name: gen for name, gen, _ in TASKS}
FIRST = {  # a task -> its question in the wording it had before (lower case, the last sentence of the prompt)
    **dict.fromkeys(("chain", "chain_multi", "chain_and", "chain_not"), r"is .+ true\?"),
    "gives": r"what gives .+\?", "with": r"what goes with .+\?",
    "order": r"who is (biggest|smallest)\?", "bigger": r"is \S+ > \S+\?",
    "arith": r"(max|min) of [\d ]+|is \d+ (even|odd)\?|is \d+ [<>] \d+\?",
    "deref": r"(?!what is ).+(?<! = )\?", "deref_multi": r"(?!what is ).+(?<! = )\?",
    "if": r"if .+", "var_if": r"(if|is) .+",
    "who": r"who (has the|likes) .+\?", "color": r"what color is the .+\?", "where": r"where is the .+\?",
}


def asked(prompt):
    return (prompt[prompt.rfind(". ") + 2:] if ". " in prompt else prompt).lower()


def fill(model, make, n, seed):
    """n conversations of the turns `make(script, i)` gives ((task, prompt, policy, label) or None), as many as fit."""
    scripts, labels, rows = [], [], []
    for i in range(n):
        s, row, miss = Script(random.Random(f"data1-{seed}-{i}"), model.c.chunk, model.tok), [], 0
        while miss < 20:
            got = make(s, len(row))
            if got is None:
                miss += 1
                continue
            task, prompt, policy, label = got
            if s.n + len(model.tok.enc(prompt)) + 12 > 1024:
                break
            s.turn(task, prompt, policy)
            rows.append({**label, "answer": s.turns[-1].answer})
            row.append(len(rows) - 1)
        scripts.append(s.conv())
        labels.append(row)
    return score(model, as_tensor(scripts, 1024, model.c.chunk), labels), rows


def table(sc, rows, lines):
    for title, which in lines:
        mine = [i for i, q in enumerate(rows) if which(q)]
        if mine:
            print(f"  {title:66s} {sum(sc[i, 'gate'] for i in mine) / len(mine):6.1%} of {len(mine):4d}, {sum(sc[i, 'passes'] for i in mine) / len(mine):.2f} passes")


def chain_not(s, k):
    prompt, answer, kind, path, met = both(s.w, nots=0.5)
    return "chain_not", prompt, say(answer), {"kind": kind.replace(", hard", ""), "steps": len(path), "nots": sum("needs it not to be" in x or "as the rule needs" in x for x in met["steps"])}


def chain_if(s, k):
    prompt, answer, kind, steps = var_if(s.w)
    return "var_if", prompt, say(answer), {"kind": kind.split(",")[0], "vars": len(steps) - 1}


def reading(s, k):
    name = ("who", "color", "where", "passage")[k % 4]
    s.w.trace, s.w.spots = {}, {}
    got = (t_passage if name == "passage" else t_apart(name))(s.w)
    if got is None:
        return None
    q = asked(got[0])
    return name, got[0], got[1], {"task": name, "wh": q.startswith(("who has", "who owns", "who likes", "what color", "which color", "what is the color", "where "))}


def wordings(s, k):
    name = list(FIRST)[k % len(FIRST)]
    s.w.trace, s.w.spots = {}, {}
    got = GEN[name](s.w)
    if got is None:
        return None
    return name, got[0], got[1], {"task": name, "first": bool(re.fullmatch(FIRST[name], asked(got[0])))}


for ckpt in sys.argv[1:]:
    model = load(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    print(ckpt)
    sc, rows = fill(model, chain_not, 96, "not")
    print(f" chain_not: {len(rows)} questions; always no would score {sum(q['answer'] == 'no' for q in rows) / len(rows):.1%}")
    table(sc, rows, (
        ("every question", lambda q: True),
        ("yes", lambda q: q["kind"].startswith("yes")),
        ("  no rule on the way needs a thing not to be true", lambda q: q["kind"].startswith("yes") and not q["nots"]),
        ("  one or more does", lambda q: q["kind"].startswith("yes") and q["nots"]),
        ("  1-3 steps", lambda q: q["kind"].startswith("yes") and q["steps"] <= 3),
        ("  4-7 steps", lambda q: q["kind"].startswith("yes") and q["steps"] >= 4),
        ("no: a rule's second thing is true and must not be", lambda q: "must not be" in q["kind"]),
        ("no: a rule lacks its second thing", lambda q: "lacks" in q["kind"]),
        ("no: asked backwards", lambda q: "backwards" in q["kind"]),
        ("no: not linked", lambda q: "not linked" in q["kind"]),
    ))
    sc, rows = fill(model, chain_if, 64, "if")
    print(f" var_if: {len(rows)} questions")
    table(sc, rows, (
        ("every question", lambda q: True),
        ("is the comparison true? (yes / no)", lambda q: q["kind"] == "the comparison alone"),
        ("  yes", lambda q: q["kind"] == "the comparison alone" and q["answer"] == "yes"),
        ("  no", lambda q: q["kind"] == "the comparison alone" and q["answer"] == "no"),
        ("the word the comparison picks", lambda q: q["kind"] != "the comparison alone"),
        ("1 variable on the way to the number", lambda q: q["vars"] == 1),
        ("2-3 variables", lambda q: 2 <= q["vars"] <= 3),
        ("4 or more", lambda q: q["vars"] >= 4),
    ))
    sc, rows = fill(model, reading, 96, "read")
    print(f" reading: {len(rows)} questions")
    lost = lambda q: q["answer"] == "it does not say"
    table(sc, rows, [("who / what color / where: the passage says it", lambda q: q["wh"] and not lost(q)),
                     ("who / what color / where: it does not say", lambda q: q["wh"] and lost(q))]
          + [(f"  {name}: {what}", lambda q, name=name, no=no: q["task"] == name and q["wh"] and lost(q) == no)
             for name in ("who", "color", "where", "passage") for what, no in (("the passage says it", False), ("it does not say", True))]
          + [("passage: its other questions (yes / no, what does P have or like)", lambda q: not q["wh"])])
    sc, rows = fill(model, wordings, 192, "word")
    print(f" wordings: {len(rows)} questions")
    table(sc, rows, [("the first wording, every task", lambda q: q["first"]), ("another wording, every task", lambda q: not q["first"])]
          + [(f"  {name}: {what}", lambda q, name=name, first=first: q["task"] == name and q["first"] == first)
             for name in FIRST for what, first in (("first", True), ("another", False))])
