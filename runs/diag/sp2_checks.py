"""Checks of runs/diag/code-sp2 (= code-sp1 + the own-chain and pass-cost switches of code-own1; 18 November, D087):

    python -B runs/diag/sp2_checks.py            (.venv's python, from the repository's root; CPU, two threads)

1. With the switches off, code-sp2's training loss is code-sp1's to the last bit (the same model, batch and draws), on
   conversations of `sort` with the letter chain and on mixed conversations; the gradients' norm agrees to 1 part in a
   million (two runs of code-sp1 itself differ in the ninth digit: sums in 32 bits over two threads).
2. With --own the loss runs, counts the tokens with a chain, and where the model's own chain is taken the chain taught
   is what the free run said (shorter or equal, never longer); with --pass-cost the stop gate's loss moves and the
   token loss does not.
Each code folder runs in a process of its own (the two `slm` packages cannot share one)."""
import json
import os
import subprocess
import sys

R = "/home/lucas/agents/slm"
CKPT = f"{R}/runs/exp-long2-ref/model.pt"

if len(sys.argv) > 1:  # the child: CODE is the working directory
    import random
    import torch
    import torch.nn.functional as F
    import slm.data as D
    import slm.tasks as T
    from slm.model import load
    from slm.tok import PAD
    torch.set_num_threads(2)
    model = load(CKPT)
    tok, c = model.tok, model.c
    model.train()
    model.mem.fast_crowd = True
    T.REACH = 24
    out = {}
    for only in ("sort", "all"):
        cum = T.boosted({name: 0 for name, _, _ in T.TASKS if name != "sort"}) if only == "sort" else T.CUM
        convs = [T.conversation(random.Random(f"sp2-{only}-{i}"), 512, c.chunk, tok, cum) for i in range(2)]
        conv, sheets, load_at = D.as_tensor(convs, 512, c.chunk)
        used, rows, far = D.chunks_used(sheets, c.chunk), D.pointed(conv), D.afar(conv, c.max_loops)
        thoughts, points = (t.long() for t in T.unpack(conv))
        idx, mask = conv[:, 0].long(), conv[:, 1].float()
        weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
        think = F.pad(mask[:, 1:], (0, 1)) > 0
        for name, kw in (("off", {}), ("own", dict(own=True)), ("own sure", dict(own=True, sure=0.9)), ("cost", dict(pass_cost=0.05)), ("own cost", dict(own=True, sure=0.9, pass_cost=0.05))):
            if kw and sys.argv[1] != "code-sp2":
                continue
            torch.manual_seed(1)
            model.zero_grad(set_to_none=True)
            loss, stats = model.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25, write_cost=0.0, thoughts=thoughts, p_chain=0.0, slot_weight=8.0,
                                     sheets_used=used, points=points, point_rows=rows, point_weight=8.0, calm=None, regret=4.0, rest=False, far=far, **kw)
            loss.backward()
            g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).double()
            out[f"{only} {name}"] = dict(loss=loss.item().hex(), tok=float(stats["tok"]), halt=float(stats["halt"]), grad=g.norm().item().hex(), gsum=g.sum().item().hex(),
                                         finite=bool(torch.isfinite(g).all()), own=None if stats.get("own") is None else stats["own"].tolist())
        if sys.argv[1] == "code-sp2":  # what `own_chains` hands the loss, looked at directly
            given = F.pad(thoughts[..., 1:], (0, 1), value=-1)
            aim = F.pad(points[..., 1:], (0, 1), value=-1)
            sets = model.write_sets(sheets.long(), used=used)
            mine, place, counts = model.own_chains(idx, given, aim, sets, load_at.long(), 0.0)
            had, has = (given[:, :, 0] >= 0).sum(1), (mine[:, :, 0] >= 0).sum(1)
            changed = (mine != given).flatten(1, 2).any(1)
            out[f"{only} chains"] = dict(tokens=int((had > 0).sum()), counts=counts.tolist(), longer=int((has > had).sum()), changed=int(changed.sum()), outside=int((changed & (had == 0)).sum()),
                                         none_at_all=int(((has == 0) & (had > 0)).sum()), steps_data=int(had.sum()), steps_taught=int(has.sum()))
    print("RESULT " + json.dumps(out))
    sys.exit(0)

res = {}
for code in ("code-sp1", "code-sp2"):
    r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), code], cwd=f"{R}/runs/diag/{code}", capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "SLM_SORT_CHAIN": "1"})
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, r.stderr[-1500:]
    res[code] = json.loads(line[0][7:])
ok = True


def check(name, cond, more=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name + (": " + more if more else ""))


a, b = res["code-sp1"], res["code-sp2"]
for only in ("sort", "all"):
    x, y = a[f"{only} off"], b[f"{only} off"]
    gx, gy = float.fromhex(x["grad"]), float.fromhex(y["grad"])
    check(f"{only}: with the switches off, the loss is code-sp1's to the last bit and the gradients' norm to 1 part in a million", x["loss"] == y["loss"] and abs(gx - gy) < 1e-6 * gx and x["finite"],
          f"loss {float.fromhex(x['loss']):.6f}, gradient norm {gx:.6f} and {gy:.6f}")
    ch = b[f"{only} chains"]
    n, right, same, shorter, other = ch["counts"]
    check(f"{only}: own chains are taken only at tokens with a chain, and never longer than the data's", ch["longer"] == 0 and ch["outside"] == 0 and n == ch["tokens"] and n > 0,
          f"{n} tokens with a chain, {right} right in a free run; taught the model's own: the data's itself {same}, shorter {shorter} (of them no chain at all {ch['none_at_all']}), another as long {other}; "
          f"steps {ch['steps_data']} -> {ch['steps_taught']}")
    for name in ("own", "own sure", "cost", "own cost"):
        z = b[f"{only} {name}"]
        check(f"{only}: --{name.replace(' ', ' + ')} runs with finite gradients", z["finite"], f"loss {float.fromhex(z['loss']):.4f} (off {float.fromhex(y['loss']):.4f}), tok {z['tok']:.4f} (off {y['tok']:.4f}), halt {z['halt']:.4f} (off {y['halt']:.4f})"
              + (f", counts {z['own']}" if z["own"] else ""))
    z = b[f"{only} cost"]
    check(f"{only}: the pass cost moves the stop gate's loss and leaves the token loss", abs(z["tok"] - y["tok"]) < 1e-6 and z["halt"] != y["halt"])
print("ALL OK" if ok else "SOMETHING FAILED")
