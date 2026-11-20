# scratch: the compile-worker wrapper (cw.py) and its laps at the head of the queue; emptied after use
import hashlib, os
P = "/content/slmx/pack-2026-11-20"
md5 = lambda b: hashlib.md5(b).hexdigest()
CW = '''"""Runs the train.py of the current folder with two extra options taken off the command line first. Timing aids for
Colab (20 November 2026): the model, the batches and the numbers are untouched, frozen code folders stay as they are.
    python /content/slmx/pack-2026-11-20/cw.py train.py [train.py's options] [--compile-workers N] [--fresh-cache]
  --compile-workers N   torch.compile's kernel-compile workers (SLM.compile_conv's `workers`; train.py leaves it at 1,
                        the home machine's limit)
  --fresh-cache         an empty compile cache for this run: a cold start
"""
import os
import sys
import tempfile

_a = sys.argv[2:] if sys.argv[1:2] == ["train.py"] else sys.argv[1:]
_n = 0
if "--compile-workers" in _a:
    _i = _a.index("--compile-workers")
    _n = int(_a[_i + 1])
    del _a[_i:_i + 2]
if "--fresh-cache" in _a:
    _a.remove("--fresh-cache")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="inductor-fresh-")
    print("cw.py: a fresh compile cache,", os.environ["TORCHINDUCTOR_CACHE_DIR"], flush=True)
sys.path[0] = os.getcwd()
if _n > 0:
    import slm.model as _m
    _cc = _m.SLM.compile_conv

    def _compile_conv(self, *p, **k):
        if p:
            p = (_n,) + p[1:]
        else:
            k["workers"] = _n
        return _cc(self, *p, **k)

    _m.SLM.compile_conv = _compile_conv
    print(f"cw.py: {_n} compile workers", flush=True)
sys.argv = ["train.py"] + _a
__file__ = os.path.abspath("train.py")
exec(compile(open(__file__).read(), __file__, "exec"))
'''
assert md5(CW.encode()) == "e45db250b3eb5524557c6a2b953abf64"
open(P + "/cw.py", "w").write(CW)
for f, old, new in (("laps.sh", "98b937c8944a1ea75029a468e905544e", "de3c43fad1e120bc1e8fcb2b4da7c8ef"),
                    ("colab_w4.sh", "5f2ceeb014ce66e20842750b9fa2edad", "691065cf903111677df97decf4ba2f37")):
    s = open(P + "/" + f, "rb").read()
    if md5(s) == new:
        print(f, "already calls cw.py"); continue
    assert md5(s) == old, (f, md5(s))
    t = s.replace(b"$PY train.py --out", b"$PY $P/cw.py train.py --out")
    assert md5(t) == new, (f, md5(t))
    open(P + "/" + f + ".new", "wb").write(t); os.replace(P + "/" + f + ".new", P + "/" + f)
    print(f, "now calls train.py through cw.py")
L = P + "/chain10.list"
JOB = "lap laps-cw 300 first:exp-mx8-cot2 all:--thin-mlp,--compile-rows,--compile-prelude,--no-adapt w1:code-cot3ds:--fresh-cache w8:code-cot3ds:--compile-workers,8,--fresh-cache w24:code-cot3ds:--compile-workers,24,--fresh-cache warm:code-cot3ds:--compile-workers,8"
lines = open(L).read().split("\n")
if JOB not in lines:
    i = next(k for k, l in enumerate(lines) if l.strip() and not l.startswith("#"))
    lines.insert(i, JOB)
    open(L + ".new", "w").write("\n".join(lines)); os.replace(L + ".new", L)
print("order:", [l.split()[1] for l in lines if l.strip() and not l.startswith("#")])
print(os.popen("tail -n 4 " + P + "/chain10.out | cut -c1-170").read())
