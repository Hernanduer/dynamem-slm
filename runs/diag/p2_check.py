"""Empirical check of observable pass-0 exploration selectors on mix5 open-text sources:
Compare top-20% by Shannon entropy H(p0), runner-up probability p_(2), and ratio p_(2)/p_(1)
on how well they capture tokens where pass 1 actually beats pass 0 (ce0 - ce1 > 0.015).

Usage:
    PYTHONPATH=. .venv/bin/python runs/diag/p2_check.py runs/exp-mix5-loop2d-2k/model.pt
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from slm.data import fixed_stories
from slm.layers import rope, wide
from slm.model import load
from slm.stories import Corpus
from slm.tok import PAD

HELD = Path("/home/lucas/agents/slm/data/mix/mix5-held.json")
SOURCES = ("boolq", "squad2", "qasc", "esnli", "socialiqa", "fairytaleqa", "tinystories", "cosmopedia")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--rows", type=int, default=32)
    a = ap.parse_args()
    m = load(a.ckpt, a.dev).eval()
    c, tok, table = m.c, m.tok, m.table()
    spec = json.loads(HELD.read_text())
    old_ml, old_cap = c.max_loops, c.cap

    all_h, all_p2, all_r21, all_gain = [], [], [], []
    by_src = {}
    for src in SOURCES:
        d = spec[src]
        f = (HELD.parent / d["file"]).resolve()
        (conv, _, _), _ = fixed_stories(Corpus(str(f), d["how"]), a.rows, 512, c.chunk, tok)
        idx_all, mask_all = conv[:, 0], conv[:, 1]
        hs, p2s, r21s, gs = [], [], [], []
        for s in range(0, len(idx_all), 16):
            x_in = idx_all[s:s + 16].long().to(a.dev)
            m_in = mask_all[s:s + 16].to(a.dev)
            y = x_in[:, 1:]
            keep = (m_in[:, 1:] > 0) & (y != PAD)
            b_, t_ = keep.nonzero(as_tuple=True)
            if not len(b_):
                continue
            c.max_loops, c.cap = 2, 2
            cis = rope(0, x_in.shape[1], c.hd, a.dev)
            out = m(x_in, explore=torch.ones_like(x_in, dtype=torch.bool), deep=True, cis=cis)
            c.max_loops, c.cap = old_ml, old_cap
            z = m.coda_passes(out[-1][0], out[-1][0][0], cis) if c.coda else out[0]
            lg0 = wide(F.linear(z[0, b_, t_], table))
            lg1 = wide(F.linear(z[1, b_, t_], table))
            tgt = y[b_, t_]
            ce0 = F.cross_entropy(lg0, tgt, reduction="none")
            ce1 = F.cross_entropy(lg1, tgt, reduction="none")
            gain = ce0 - ce1

            lse = torch.logsumexp(lg0, -1)
            lp = lg0 - lse[:, None]
            ent = -(lp.exp() * lp.clamp(min=-1e4)).sum(-1)
            top2 = lg0.topk(2, -1).values
            p1 = (top2[:, 0] - lse).exp()
            p2 = (top2[:, 1] - lse).exp()
            r21 = p2 / p1.clamp(min=1e-6)

            hs.append(ent.cpu())
            p2s.append(p2.cpu())
            r21s.append(r21.cpu())
            gs.append(gain.cpu())
        by_src[src] = (torch.cat(hs), torch.cat(p2s), torch.cat(r21s), torch.cat(gs))
        all_h.append(by_src[src][0])
        all_p2.append(by_src[src][1])
        all_r21.append(by_src[src][2])
        all_gain.append(by_src[src][3])

    H = torch.cat(all_h)
    P2 = torch.cat(all_p2)
    R21 = torch.cat(all_r21)
    G = torch.cat(all_gain)

    thr_h = torch.quantile(H, 1.0 - a.frac).item()
    thr_p2 = torch.quantile(P2, 1.0 - a.frac).item()
    thr_r21 = torch.quantile(R21, 1.0 - a.frac).item()

    print(f"Checkpoint: {a.ckpt}  (pooled N={len(G)} tokens, top-{int(a.frac*100)}% thresholds: H>{thr_h:.2f}, p2>{thr_p2:.3f}, p2/p1>{thr_r21:.3f})")
    print(f"{'Source':18s} {'N':>5s} {'meanG':>8s} | {'H sel%':>6s} {'H gain':>8s} | {'p2 sel%':>7s} {'p2 gain':>8s} | {'r21 sel%':>8s} {'r21 gain':>8s}")
    print("-" * 94)
    for src in SOURCES:
        h, p2, r21, g = by_src[src]
        mh, mp2, mr = h >= thr_h, p2 >= thr_p2, r21 >= thr_r21
        print(f"{src:18s} {len(g):5d} {g.mean().item():+8.4f} | "
              f"{100*mh.float().mean().item():5.1f}% {(g[mh].mean().item() if mh.any() else 0):+8.4f} | "
              f"{100*mp2.float().mean().item():6.1f}% {(g[mp2].mean().item() if mp2.any() else 0):+8.4f} | "
              f"{100*mr.float().mean().item():7.1f}% {(g[mr].mean().item() if mr.any() else 0):+8.4f}")
    mh, mp2, mr = H >= thr_h, P2 >= thr_p2, R21 >= thr_r21
    print("-" * 94)
    print(f"{'POOLED':18s} {len(G):5d} {G.mean().item():+8.4f} | "
          f"{100*mh.float().mean().item():5.1f}% {G[mh].mean().item():+8.4f} | "
          f"{100*mp2.float().mean().item():6.1f}% {G[mp2].mean().item():+8.4f} | "
          f"{100*mr.float().mean().item():7.1f}% {G[mr].mean().item():+8.4f}")

    pos = G > 0.015
    print(f"\nPositive gain (>0.015 nats): {pos.sum().item()}/{len(G)} ({100*pos.float().mean().item():.1f}%)")
    for name, score in (("H(p0)", H), ("p_(2)", P2), ("p2/p1", R21)):
        order = torch.argsort(score)
        ranks = torch.empty_like(score, dtype=torch.float64)
        ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.float64)
        np_ = int(pos.sum().item())
        nn_ = len(G) - np_
        auc = (ranks[pos].sum().item() - np_ * (np_ + 1) / 2.0) / max(np_ * nn_, 1)
        sel = score >= torch.quantile(score, 1.0 - a.frac)
        recall = int((sel & pos).sum().item()) / max(np_, 1)
        print(f"  {name:8s}: AUROC(gain>0.015)={auc:.4f} | top-{int(a.frac*100)}% recall={100*recall:.1f}% | mean_gain_on_sel={G[sel].mean().item():+.4f}")


if __name__ == "__main__":
    main()
