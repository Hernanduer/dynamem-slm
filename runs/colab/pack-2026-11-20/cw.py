"""Runs the train.py of the current folder with two extra options taken off the command line first. Timing aids for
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
