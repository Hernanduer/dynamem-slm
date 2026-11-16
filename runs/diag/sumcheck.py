"""Ask 'add a.txt and b.txt' with given file contents and show the calls. argv: checkpoint, then a,b pairs"""
import sys
from slm.harness import MemFS, Session
from slm.model import load
from slm.tok import SPECIAL
model = load(sys.argv[1], "cpu")
for pair in sys.argv[2:]:
    a, b = pair.split(",")
    fs = MemFS(); fs.files.update({"a.txt": a, "b.txt": b})
    sess = Session(model, fs)
    answer, calls = sess.send("add a.txt and b.txt")
    print(f"{a} + {b} -> {answer!r} (want {int(a) + int(b)}) calls: " + " ".join(f"{SPECIAL[op]}{model.tok.dec(args)}->{result!r}" for op, args, ok, result in calls))
