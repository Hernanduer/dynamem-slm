"""Checks of runs/diag/code-o6 (18 November, evening), on the CPU, small models, 64 bits. code-o6 is code-o5 with a pass
of the token-a-call path (`SLM.step`) run only for the streams that are still thinking once some have stopped (`few`),
and nothing read back when all have (docs/reviews/2026-11-18-model-performance-gemini-neon.md, C4). Exact.

    cd runs/diag/code-o5 && PYTHONPATH=. python -B ../o6_checks.py dump FILE     the code before
    cd runs/diag/code-o6 && PYTHONPATH=. python -B ../o6_checks.py FILE

Eight streams of 80 tokens (five chunks, so the windows slide twice), two of them ending in padding, fed a token a
call. For each model: the outputs of every call, the overlay, the passes counted, the thoughts and the places collected,
and every block's window of keys|values at the end are the code before's; and they are the whole conversation's at once
(`forward`). Models: the read inside a chunk on and off; tokens that go on past `max_loops`; the read gate; turn
numbers; a token's own earlier passes (which keeps the pass for every stream); the block key code; a threshold a stream.
In the new code the passes run for some streams only are counted: there must be many.

(With O6_KW="anchor=True, halt_delta=True" in both commands, dumped from code-n3 and compared in code-c2: the same with
those switches on in every model.)"""
import inspect
import os
import sys

import torch

import slm.model as M
from slm.model import SLM, Config
from slm.tok import PAD, USER, VOCAB

torch.set_num_threads(2)
KW = dict(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, expand=256, active=8, words=50, in_proj=True, slots=2, feed=True,
          point=16, ahead=True, nowhere=True, kv_heads=2, n_pre=2, no_m=True, small_emb=True, after_spot=True, near=True)
CASES = [dict(), dict(near=False), dict(cap=12), dict(cap=12, read_gate=True), dict(turn_decay=True), dict(turn_decay=True, cap=12),
         dict(own_past=True), dict(block_keys=True, cap=12), dict(thr="each"), dict(cap=12, thr="each")]
MORE = eval("dict(" + os.environ.get("O6_KW", "") + ")")  # switches for every case, e.g. O6_KW="anchor=True, halt_delta=True": code-n3 (dump) against code-c2
CASES = [{**kw, **MORE} for kw in CASES if all(k == "thr" or k in Config.__dataclass_fields__ for k in kw) and not (kw.get("own_past") and MORE.get("static_kv"))]  # those two do not go together
NEW = "few = " in inspect.getsource(SLM.step)
COUNT = {"some": 0, "all": 0}


def model(seed=4, **kw):
    torch.manual_seed(seed)
    m = SLM(Config(**{**KW, **kw})).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.says.bias[-1] = 1.0
        m.fed.normal_(std=0.5)
        m.aimed.normal_(std=0.5)
        m.after.weight.normal_(std=0.3)
        m.none.normal_(std=0.3)
        m.mem.gate.bias.fill_(1.0)  # most tokens write
        m.mem.eta.fill_(0.3)
        if kw.get("anchor"):
            m.anchor.normal_(std=0.3)
        if kw.get("halt_delta"):
            m.halt_d.normal_(std=0.5)
        if kw.get("pass_scale"):
            m.scales.normal_(std=0.3)
        if kw.get("write_rank"):
            m.mem.wb.normal_(std=0.5)
        if "cap" in kw:  # few tokens stop early, and passes that say nothing are rarer: chains past `max_loops`
            m.halt.bias.fill_(-1.5)
            m.says.bias[-1] = -2.0
    return m


def talk(B=8, T=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.where(torch.rand(B, T, generator=g) < 0.3, VOCAB + torch.randint(0, 50, (B, T), generator=g), torch.randint(0, 256, (B, T), generator=g))
    idx[torch.rand(B, T, generator=g) < 0.12] = USER  # turns, some of them short
    idx[:, 0] = USER
    idx[2, 50:], idx[5, 70:] = PAD, PAD
    return idx


def run(kw):
    kw = dict(kw)
    thr = torch.linspace(-1.0, 1.0, 8).sigmoid() if kw.pop("thr", None) else 0.5
    m, idx = model(**kw), talk()
    said, aimed = [], []
    with torch.no_grad():
        st = m.init_state(len(idx), "cpu")
        out = torch.stack([m.step(idx[:, t], st, thr=thr, said=said, aimed=aimed) for t in range(idx.shape[1])], 1)
        whole, info = m(idx, thr=thr[:, None].expand(-1, idx.shape[1]) if torch.is_tensor(thr) else thr)  # a threshold a token, as `beyond` reads it
    return {"out": out, "dM": st["dM"], "passes": int(st["passes"]), "said": torch.stack(said), "aimed": torch.stack(aimed), "kv": [w.clone() for w in st["kv"]],
            "whole": float((out - whole)[idx != PAD].abs().max()), "whole dM": float((st["dM"] - info["dM"]).abs().max()), "whole passes": int(info["passes"])}


def main():
    if sys.argv[1] == "dump":
        assert not NEW, "dump from the code before"
        torch.save({repr(kw): run(kw) for kw in CASES}, sys.argv[2])
        return print(f"{len(CASES)} cases written to {sys.argv[2]}")
    assert NEW, "compare from code-o6"
    pick = M.Overlay.pick
    def counted(self, q, z, dM, own):
        COUNT["some"] += 1
        return pick(self, q, z, dM, own)
    M.Overlay.pick = counted
    old, bad = torch.load(sys.argv[1]), []
    for kw in CASES:
        before = COUNT["some"]
        b = run(kw)
        a = old.get(repr(kw), b)  # a switch the code before does not have: against the whole conversation alone
        some = COUNT["some"] - before
        gap = max(float((a["out"] - b["out"]).abs().max()), float((a["dM"] - b["dM"]).abs().max()), max(float((x - y).abs().max()) for x, y in zip(a["kv"], b["kv"])))
        same = a["passes"] == b["passes"] and torch.equal(a["said"], b["said"]) and torch.equal(a["aimed"], b["aimed"])
        whole = b["whole"] < 1e-9 and b["whole dM"] < 1e-9 and b["passes"] == b["whole passes"]
        took = some > 50 or kw.get("own_past")  # with a token's own earlier passes the pass stays whole
        ok = gap < 1e-10 and same and whole and took and b["passes"] > 640 and int((b["said"][..., 0] >= 0).sum()) > 20
        bad += [] if ok else [kw]
        print(f"{'ok ' if ok else 'BAD'} {kw}: outputs, overlay and windows differ from the code before by {gap if a is not b else float('nan'):.1e}; passes, thoughts and places {'equal' if same else 'DIFFER'}; "
              f"from the whole conversation by {b['whole']:.1e}; {b['passes']} passes for 640 tokens, {int((b['said'][..., 0] >= 0).sum())} thoughts, "
              f"{int((b['aimed'][..., 0] >= 0).sum())} places; {some} passes run for some streams only", flush=True)
    print(f"ALL OK, {len(CASES)} cases" if not bad else f"FAILED: {bad}")


if __name__ == "__main__":
    main()
