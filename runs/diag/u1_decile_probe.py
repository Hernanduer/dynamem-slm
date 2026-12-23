"""Coda-aware Phase-0 decile probe for U1-H open-text looping (N313 / N334).

Scores one or more checkpoints on held-out open-text sources from a `-held.json` spec (default: data/mix/mix5-held.json),
reporting:
  1. Per-source summary: 1p bpc, gated bpc, 2p bpc, 3p bpc, (gated - 1p) bpc delta, avg_p, and >1p%.
  2. Pooled decile table (deciles 0..9) sorted by pass-0 predictive entropy H(p0) (observable!) AND by pass-0 ce0(y)
     (matching N313/N334): per-decile p0_ce, p1_ce, p2_ce, gated_ce, avg_p, and pass-0 stop probability / median logit.
  3. Phase-0 Gate verdict:
     - Easy deciles (0..2) avg_p <= 1.02
     - Gated bpc strictly better than 1p bpc (gated < 1p)
     - Clear stop-gate separability (dec 9 stop_prob < dec 0..2 stop_prob)

Usage:
    cd WORKTREE && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv/bin/python -B runs/diag/u1_decile_probe.py CKPT [CKPT ...] [--rows 32]
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from slm.data import fixed_stories
from slm.layers import wide
from slm.model import load, rope
from slm.stories import Corpus
from slm.tok import PAD

DEFAULT_PICK = ("tinystories", "simplestories", "boolq", "esnli", "qasc", "squad2", "helen-textbook", "cosmopedia")


@torch.no_grad()
def eval_source(model, idx, mask, chars, batch=16):
    """Run pass-0..2 (through coda!) and gated inference on a held-out open-text tensor (N, T)."""
    c = model.c
    table = model.table()
    ob = model._out_bias()
    ce0_all, ce1_all, ce2_all, ceg_all, ent0_all, p_all, logit0_all = [], [], [], [], [], [], []
    old_ml, old_cap = c.max_loops, c.cap
    for s in range(0, len(idx), batch):
        x_in = idx[s:s + batch].long()
        m_in = mask[s:s + batch]
        y = x_in[:, 1:]
        keep = (m_in[:, 1:] > 0) & (y != PAD)
        B, T = x_in.shape

        # 1) Gated inference (exact model forward thr=0.5)
        cnt = torch.zeros_like(x_in)
        lg_g, _ = model(x_in, thr=0.5, count=cnt)
        ce_g = F.cross_entropy(wide(lg_g[:, :-1]).reshape(-1, lg_g.shape[-1]), y.reshape(-1), reduction="none").view(B, T - 1)

        # 2) Forced 1p, 2p, 3p (and pass-0 stop logit + pass-0 entropy)
        # Pass-0 stop logit from forward(deep=True) with max_loops=3, explore=all True
        c.max_loops, c.cap = 3, 3
        cis = rope(0, T, c.hd, x_in.device)
        out = model(x_in, explore=torch.ones(B, T, dtype=torch.bool), deep=True, cis=cis)
        h_all, stop_all, ran_all = out[0], out[1], out[2]
        if c.coda:
            xs, fin = out[-1]
            # Exact inference-matched coda: neighbors held at xs[0], query token at xs[r] (matches `said()` and gated inference!)
            coda_h = model.coda_passes(xs, xs[0], cis)
        else:
            coda_h = h_all[:3]
        c.max_loops, c.cap = old_ml, old_cap

        ces = []
        for r in range(3):
            lg = wide(F.linear(coda_h[r, :, :-1], table, ob))
            ces.append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").view(B, T - 1))
            if r == 0:
                lp = F.log_softmax(lg, -1)
                ent0 = -(lp.exp() * lp.clamp(min=-1e4)).sum(-1)

        k_flat = keep.reshape(-1)
        ce0_all.append(ces[0].reshape(-1)[k_flat])
        ce1_all.append(ces[1].reshape(-1)[k_flat])
        ce2_all.append(ces[2].reshape(-1)[k_flat])
        ceg_all.append(ce_g.reshape(-1)[k_flat])
        ent0_all.append(ent0.reshape(-1)[k_flat])
        p_all.append(cnt[:, :-1].reshape(-1)[k_flat].float())
        logit0_all.append(wide(stop_all[0, :, :-1]).reshape(-1)[k_flat])

    return (
        torch.cat(ce0_all), torch.cat(ce1_all), torch.cat(ce2_all), torch.cat(ceg_all),
        torch.cat(ent0_all), torch.cat(p_all), torch.cat(logit0_all), chars,
    )


def print_deciles(label, key, ce0, ce1, ce2, ceg, ps, logit0):
    order = key.argsort()
    n = len(order)
    print(f"  -- Deciles by {label} ({n:,} tokens) --")
    print(f"  {'dec':>3s} | {'key':>6s} | {'p0_ce':>6s} {'p1_ce':>6s} {'p2_ce':>6s} {'g_ce':>6s} {'g-p0':>7s} | {'avg_p':>6s} {'>1p%':>6s} {'p_stp':>6s} {'med_lg':>7s}")
    for d in range(10):
        idx = order[d * n // 10:(d + 1) * n // 10]
        c0, c1, c2, cg = ce0[idx].mean().item(), ce1[idx].mean().item(), ce2[idx].mean().item(), ceg[idx].mean().item()
        ap, gt1 = ps[idx].mean().item(), 100.0 * (ps[idx] > 1).float().mean().item()
        sp, ml = torch.sigmoid(logit0[idx]).mean().item(), logit0[idx].median().item()
        print(f"  {d:3d} | {key[idx].mean().item():6.3f} | {c0:6.3f} {c1:6.3f} {c2:6.3f} {cg:6.3f} {cg - c0:+7.4f} | {ap:6.3f} {gt1:5.1f}% {sp:6.3f} {ml:+7.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--held", default="/home/lucas/agents/slm/data/mix/mix5-held.json")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--sources", default=",".join(DEFAULT_PICK))
    a = ap.parse_args()
    spec_path = Path(a.held)
    spec = json.loads(spec_path.read_text())
    want_srcs = [s.strip() for s in a.sources.split(",") if s.strip() in spec]

    cache = {}
    for ckpt in a.ckpts:
        m = load(ckpt, "cpu").eval()
        tk = len(m.tok)
        if tk not in cache:
            cache[tk] = {}
            for name in want_srcs:
                d = spec[name]
                f = (spec_path.parent / d["file"]).resolve()
                (conv, _, _), chars = fixed_stories(Corpus(str(f), d["how"]), a.rows, 512, m.c.chunk, m.tok)
                cache[tk][name] = (conv[:, 0], conv[:, 1], chars)
        print(f"=== {'/'.join(ckpt.split('/')[-2:])} ({m.n_params():,}, ponder_calm={m.c.ponder_calm}, ent={m.c.explore_ent}, rand={m.c.explore_rand}) ===")
        print(f"  {'source':16s} | {'1p':>7s} {'gated':>7s} {'g-1p':>8s} {'2p':>7s} {'3p':>7s} | {'avg_p':>6s} {'>1p%':>6s}")
        all_parts = [[] for _ in range(7)]
        tot_chars = 0
        for name in want_srcs:
            idx, mask, chars = cache[tk][name]
            ce0, ce1, ce2, ceg, ent0, ps, lg0, ch = eval_source(m, idx, mask, chars)
            b = lambda x: x.sum().item() / (ch * math.log(2))
            b0, b1, b2, bg = b(ce0), b(ce1), b(ce2), b(ceg)
            print(f"  {name:16s} | {b0:7.4f} {bg:7.4f} {bg - b0:+8.4f} {b1:7.4f} {b2:7.4f} | {ps.mean().item():6.3f} {100*(ps>1).float().mean().item():5.1f}%")
            for j, t in enumerate((ce0, ce1, ce2, ceg, ent0, ps, lg0)):
                all_parts[j].append(t)
            tot_chars += ch
        ce0, ce1, ce2, ceg, ent0, ps, lg0 = [torch.cat(p) for p in all_parts]
        b = lambda x: x.sum().item() / (tot_chars * math.log(2))
        b0, b1, b2, bg = b(ce0), b(ce1), b(ce2), b(ceg)
        print(f"  {'POOLED':16s} | {b0:7.4f} {bg:7.4f} {bg - b0:+8.4f} {b1:7.4f} {b2:7.4f} | {ps.mean().item():6.3f} {100*(ps>1).float().mean().item():5.1f}%")
        gt1 = ps > 1
        if gt1.any():
            better = (ceg[gt1] < ce0[gt1]).float().mean().item() * 100
            print(f"  Tokens >1p: {int(gt1.sum()):,} ({100*gt1.float().mean().item():.2f}%) | ce0 {ce0[gt1].mean():.3f} -> ceg {ceg[gt1].mean():.3f} ({ceg[gt1].mean()-ce0[gt1].mean():+.4f} nats; gated better on {better:.1f}%)")
        print_deciles("pass-0 entropy H(p0)", ent0, ce0, ce1, ce2, ceg, ps, lg0)
        print_deciles("pass-0 ce0(y)", ce0, ce0, ce1, ce2, ceg, ps, lg0)


if __name__ == "__main__":
    main()
