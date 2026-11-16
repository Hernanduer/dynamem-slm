"""Which kinds of question inside a task go wrong: turns right (teacher-forced, gate deciding)
by task and by the form of the prompt. argv: checkpoint [conversations]"""
import re, sys
from collections import Counter
import torch
from slm.data import as_tensor, fixed_convs
from slm.model import load
from slm.tasks import task_name

FORMS = [  # (task, label, pattern on the prompt)
    ("arith", "a + b", r"^(what is )?\d+ \+ \d+"), ("arith", "a - b", r"^(what is )?\d+ - \d+"), ("arith", "a * b", r"\*"),
    ("arith", "max / min of a list", r"^(max|min) of"), ("arith", "even / odd", r"(even|odd)\?$"), ("arith", "is a < b", r"^is \d+ [<>]"),
    ("str", "reverse", r"^reverse"), ("str", "upper", r"^upper"), ("str", "length", r"^length"), ("str", "count a digit", r"^count"), ("str", "sort words", r"^sort"), ("str", "first / last of a list", r"^(first|last) of"), ("str", "join two strings", r"^join"),
    ("exists", "file is there", None), ("exists", "file is missing", None),
    ("cond", "word is in the file", None), ("cond", "word is not", None),
    ("fileq", "how many lines", r"^how many"), ("fileq", "first / last line", r"^(first|last) line"), ("fileq", "contains", r"contain"),
    ("sum", "answer", r"^add \S+ and \S+$"), ("sum", "into a file", r" into "),
    ("order", "biggest / smallest", r"who is"), ("order", "is a > b", r"\. is "),
    ("passage", "what color is the X", r"hat color is the \w+\?$"), ("passage", "who has the X", r"ho has the"), ("passage", "where is the X", r"here is the"),
    ("passage", "what does X like", r"hat does \w+ like"), ("passage", "who likes X", r"ho likes"),
    ("passage", "yes/no: is the X <color>", r"[Ii]s the \w+ (red|blue|green|yellow|pink|white|black|brown|purple|orange|gray)\?$"),
    ("passage", "yes/no: is the X <place>", r"[Ii]s the \w+ (in|on|under|by) "), ("passage", "yes/no: does X have the Y", r"oes \w+ have the"),
    ("passage", "yes/no: does X like Y", r"oes \w+ like"),
    ("bool", "any", r"."), ("if", "any", r"."), ("numq", "any", r"."),
]
model = load(sys.argv[1], "cpu")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
convs = fixed_convs(n, 1024, model.c.chunk, "test", model.tok)
data = as_tensor(convs, 1024, model.c.chunk)[0][:, :4].long()
st = Counter()
with torch.no_grad():
    for s in range(0, len(data), 8):
        idx, mask, _, turn = data[s:s + 8].unbind(1)
        logits, _ = model(idx)
        wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
        for b in range(len(idx)):
            bad = set(turn[b, 1:][wrong[b]].tolist())
            for j, t in enumerate(convs[s + b].turns, 1):
                name = task_name(t.tid)
                if name == "exists":
                    label = "file is there" if t.answer == "yes" else "file is missing"
                elif name == "cond":
                    f, wd = re.match(r"if (\S+) has (\S+) ", t.prompt).groups()
                    label = "word is in the file" if wd in t.fs_before.get(f, "").split() else "word is not"
                else:
                    label = next((lab for task, lab, pat in FORMS if task == name and pat and re.search(pat, t.prompt)), None)
                if label:
                    extra = ""
                    if name == "passage":
                        extra = (", yes" if t.answer == "yes" else ", no" if t.answer == "no" else "") + (", after a 'gave'" if " gave the " in t.prompt and ("has the" in t.prompt or "have the" in t.prompt) else "")
                    if name == "arith" and label in ("a + b", "a - b", "a * b"):
                        extra = f", answer of {len(t.answer.lstrip('-'))} digits" + (", negative" if t.answer.startswith("-") else "")
                    st[name, label + extra, "n"] += 1; st[name, label + extra, "ok"] += j not in bad
keys = sorted({k[:2] for k in st})
print(sys.argv[1])
for name, label in keys:
    print(f"  {name:8s} {label:38s} {st[name, label, 'ok'] / st[name, label, 'n']:6.0%}  ({st[name, label, 'n']})")
