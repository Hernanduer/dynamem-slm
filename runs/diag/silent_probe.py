"""Silent reasoning & thought-muting probe for U2 + U4b (N313 #3).

Draws a deterministic set of conversations from `slm.data.fixed_convs` and scores each task in two regimes:
  1. Normal (spoken thoughts enabled): 1p, gated (avg_p, >1p%, >8p%, max_p), and forced 8p.
  2. Silent (spoken thoughts muted by setting `says.bias -= 100`, so `reread` and `repoint` feed zero and all
     multi-pass work must stay in the loop's hidden state): 1p, gated (avg_p, >1p%, >8p%, max_p), forced 4p,
     forced 8p, and (if `silent_on > 0`) forced 8+silent_on passes.

This directly measures whether U2 (`step_drop` + `whole_drop` + `self_feed` + `silent_on`) and U4b (`anchor`)
teach genuine silent multi-pass computation rather than relying solely on teacher-forced spoken thoughts.

Usage:
    cd WORKTREE && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv/bin/python -B runs/diag/silent_probe.py CKPT [CKPT ...] [--n 64]
"""
import argparse
import torch

import evaluate as E
import slm.tasks as T
from slm.data import as_tensor, fixed_convs
from slm.model import load

FOCUS = ("deref", "deref_multi", "chain", "chain_multi", "add", "sub", "mul", "if", "arith", "order", "str", "sort")


@torch.no_grad()
def run_mode(model, convs, conv, mode, mute=False):
    c = model.c
    old_max, old_cap = c.max_loops, c.cap
    old_bias = model.says.bias.detach().clone() if (mute and hasattr(model, "says")) else None
    ok, tot = {}, {}
    psum, pgt1, pgt8, ptok, pmax = {}, {}, {}, {}, {}
    try:
        if mute and hasattr(model, "says"):
            model.says.bias.fill_(-100.0)
        if mode == "1p":
            thr = 0.0
        elif mode == "gated":
            thr = 0.5
        else:
            k = int(mode[:-1])
            c.max_loops, c.cap, thr = k, max(k, old_cap), 1.0
        for s in range(0, len(conv), 8):
            part = conv[s:s + 8].long()
            idx, mask = part[:, :2].unbind(1)
            cnt = torch.zeros_like(idx) if mode == "gated" else None
            at, blocks, _ = E.spoken(model, idx, mask, thr=thr, count=cnt)
            got = torch.cat([b.argmax(-1) for b in blocks]) if len(at) else at.new_zeros(0)
            wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put((at[:, 0], at[:, 1]), got != idx[at[:, 0], at[:, 1] + 1])
            for b in range(len(idx)):
                pos = 1
                for t in convs[s + b].turns:
                    span = slice(pos - 1, pos - 1 + len(t.toks))
                    pos += len(t.toks)
                    name = T.task_name(t.tid)
                    if name not in FOCUS:
                        continue
                    mine = mask[b, 1:][span] > 0
                    tot[name] = tot.get(name, 0) + 1
                    ok[name] = ok.get(name, 0) + int(not wrong[b, span][mine].any().item())
                    if cnt is not None:
                        ps = cnt[b, span][mine].tolist()
                        psum[name] = psum.get(name, 0) + sum(ps)
                        pgt1[name] = pgt1.get(name, 0) + sum(1 for x in ps if x > 1)
                        pgt8[name] = pgt8.get(name, 0) + sum(1 for x in ps if x > old_max)
                        ptok[name] = ptok.get(name, 0) + len(ps)
                        pmax[name] = max(pmax.get(name, 0), max(ps, default=0))
    finally:
        c.max_loops, c.cap = old_max, old_cap
        if old_bias is not None:
            model.says.bias.copy_(old_bias)
    return ok, tot, psum, pgt1, pgt8, ptok, pmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    for ckpt in a.ckpts:
        model = load(ckpt, "cpu")
        model.eval()
        old_reach = T.REACH
        T.REACH = model.c.cap
        try:
            convs = fixed_convs(a.n, 1024, model.c.chunk, seed="silent-probe", tok=model.tok)
        finally:
            T.REACH = old_reach
        conv, _, _ = as_tensor(convs, 1024, model.c.chunk)
        print(f"=== {'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}, anchor={model.c.anchor}, silent_on={model.c.silent_on}) | {a.n} convs ===")

        for label, mute, modes in (
            ("NORMAL (thoughts enabled)", False, ["1p", "gated", "8p"]),
            ("SILENT (thoughts muted)", True, ["1p", "gated", "4p", "8p"]),
        ):
            res = {m: run_mode(model, convs, conv, m, mute=mute) for m in modes}
            _, tot, psum, pgt1, pgt8, ptok, pmax = res["gated"]
            hdr = " ".join(f"{m:>7s}" for m in modes)
            print(f"  -- {label} --")
            print(f"  {'task':12s} {'n':>4s} | {hdr} | {'avg_p':>6s} {'>1p%':>6s} {'>8p%':>6s} {'max_p':>5s}")
            tot_ok = {m: 0 for m in modes}
            tot_n = 0
            for name in FOCUS:
                n_t = tot.get(name, 0)
                if not n_t:
                    continue
                tot_n += n_t
                accs = []
                for m in modes:
                    c_ok = res[m][0].get(name, 0)
                    tot_ok[m] += c_ok
                    accs.append(f"{100.0 * c_ok / n_t:6.1f}%")
                ap_ = psum.get(name, 0) / max(ptok.get(name, 0), 1)
                gt1 = 100.0 * pgt1.get(name, 0) / max(ptok.get(name, 0), 1)
                gt8 = 100.0 * pgt8.get(name, 0) / max(ptok.get(name, 0), 1)
                print(f"  {name:12s} {n_t:4d} | {' '.join(accs)} | {ap_:6.2f} {gt1:5.1f}% {gt8:5.1f}% {pmax.get(name, 0):5d}")
            all_accs = " ".join(f"{100.0 * tot_ok[m] / max(tot_n, 1):6.1f}%" for m in modes)
            all_tok = sum(ptok.values())
            print(f"  {'ALL_FOCUS':12s} {tot_n:4d} | {all_accs} | {sum(psum.values())/max(all_tok,1):6.2f} {100.0*sum(pgt1.values())/max(all_tok,1):5.1f}% {100.0*sum(pgt8.values())/max(all_tok,1):5.1f}% {max(pmax.values(), default=0):5d}")


if __name__ == "__main__":
    main()
