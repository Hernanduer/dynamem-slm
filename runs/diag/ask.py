"""Ask a model a list of prompts, each in a fresh conversation. argv: checkpoint, then prompts as 'prompt=>expected'"""
import sys, torch
from slm.harness import MemFS, Session
from slm.model import load
model = load(sys.argv[1], "cpu")
ok = 0
for item in sys.argv[2:]:
    prompt, _, want = item.partition("=>")
    fs = MemFS()
    sess = Session(model, fs)
    answer, calls = sess.send(prompt)
    n = sess.state["pos"]
    ok += answer == want
    print(f"{prompt!r:34s} -> {answer!r:14s} want {want!r:10s} {'ok ' if answer == want else 'BAD'} [{float(sess.state['passes']) / n:.2f} loops/token]")
print(f"{ok}/{len(sys.argv) - 2}")
