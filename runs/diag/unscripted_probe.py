"""Unscripted multi-step composition probe (D164 #8 / N313 #3) + sort & recall controls.

Measures pure unscripted reasoning (NO chain of thought supplied, NO scratchpad in the answer) using the
exact in-distribution primitive phrasings from `slm/tasks.py`:
  1. recall_ctl: sanity check — recalls one of the chunk-0 facts directly ("what is <k>?" -> "<val>").
  2. recall_cmp: two facts stored in chunk 0 (2+ chunks earlier, overlay-only); asked directly
     "is <k1> <op> <k2>?" -> "yes" / "no" (must recall BOTH numbers from overlay + compare silently).
  3. deref_cmp:  two 1-hop variable chains in view ("a=42. b=a. c=37. d=c. is b > d?" -> "yes" / "no").
  4. recall_add: a fact stored in chunk 0 (overlay-only) + a small delta (1-9); asked directly
     "what is <k> + <d>?" -> "<sum>" (no written expression, pure silent recall + add).
  5. sort:       the existing 0%-chain alphabetical sort task from `slm.tasks.t_sort` ("sort w1 w2 ..." -> "w1 w2 ...").

For each task, reports accuracy under 1p (thr=0.0), gated (thr=0.5), forced 4p, and forced 8p,
plus gated average passes, >1p%, and max passes on answer tokens.

Usage:
    cd WORKTREE && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -B runs/diag/unscripted_probe.py CKPT [CKPT ...] [--n 64]
"""
import argparse
import random
import torch

import evaluate as E
import slm.tasks as T
from slm.model import load
from slm.tok import ASST, EOT, USER


def _make_turn(tok, prompt, answer, tid):
    head = [USER] + tok.enc(prompt) + [ASST]
    tail = tok.enc(answer) + [EOT]
    return T.Turn(tid, prompt, answer, head + tail, [0] * len(head) + [1] * len(tail), {}, {}, [])


def _plain(r, tok, lo=2, hi=6):
    while True:
        s = "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randint(lo, hi)))
        if s not in tok:
            return s


def build_probe_convs(tok, n, max_len=1024, chunk=128):
    """Build deterministic probe conversations using exact in-distribution primitive phrasings."""
    convs = []
    names = ["amy", "ben", "cal", "dan", "eva", "fay", "gus", "hal", "ivy", "jay", "kim", "leo",
             "mia", "ned", "ora", "pam", "ray", "sam", "tom", "uma", "val", "wes", "zoe", "max"]
    attrs = ["age", "pin", "code", "id", "rank", "score"]
    if len(tok):
        names = [x for x in names if x in tok] or names[:12]
        attrs = [x for x in attrs if x in tok] or attrs[:4]

    for i in range(n):
        r = random.Random(f"unscripted-probe-v2-{i}")
        turns = []
        pos = 1

        # 1) Plant 4 numeric facts in chunk 0 (exact WORDED["remember"][0] syntax)
        p_names = r.sample(names, 4)
        p_attrs = [r.choice(attrs) for _ in range(4)]
        facts = []
        for nm, at in zip(p_names, p_attrs):
            val = r.randint(10, 89)
            facts.append((f"{nm} {at}", val))
            t = _make_turn(tok, f"remember {nm} {at} is {val}", "ok", 0)
            turns.append(t)
            pos += len(t.toks)

        # 2) Pad across 2 full chunks with deref_cmp & sort turns so chunk-0 facts leave attention window
        while pos < 2 * chunk + 16:
            if len(turns) % 2 == 0:
                # deref_cmp (tid=2): exact t_deref "v=u" + WORDED["cmp"][0] "is a < b?"
                vs = r.sample(["a", "b", "c", "d", "e", "f", "g", "h", "p", "q", "x", "y"], 4)
                n1 = r.randint(10, 95)
                n2 = n1 + r.choice((-1, 1)) * r.randint(1, 9)
                n2 = max(1, min(99, n2))
                if n2 == n1:
                    n2 += 1
                op = r.choice("<>")
                holds = n1 < n2 if op == "<" else n1 > n2
                rules = [f"{vs[0]}={n1}", f"{vs[1]}={vs[0]}", f"{vs[2]}={n2}", f"{vs[3]}={vs[2]}"]
                r.shuffle(rules)
                pr = f"{'. '.join(rules)}. is {vs[1]} {op} {vs[3]}?"
                t = _make_turn(tok, pr, "yes" if holds else "no", 2)
            else:
                # sort (tid=4): exact t_sort syntax (space-separated, 75% T.WORDS + 25% plain byte strings)
                ws = [r.choice(T.WORDS) if r.random() < 0.75 else _plain(r, tok, 2, 6) for _ in range(r.randint(3, 5))]
                t = _make_turn(tok, f"sort {' '.join(ws)}", " ".join(sorted(ws)), 4)
            if pos + len(t.toks) > max_len - 160:
                break
            turns.append(t)
            pos += len(t.toks)

        # 3) Chunk-0 facts are now >= 2 chunks away (overlay-only!)
        (k1, v1), (k2, v2), (k3, v3), (k4, v4) = facts

        # Recall control (tid=5) on k4 BEFORE recall_add uses k4 (or use k3/k4 independently):
        # Put recall_cmp (k1, k2), recall_add (k3), recall_ctl (k4) so no fact is echoed into attention before its unscripted test!
        if v1 == v2:
            v2 = v1 + 1
        op1 = r.choice("<>")
        h1 = v1 < v2 if op1 == "<" else v1 > v2
        for prompt, ans, tid in (
            (f"is {k1} {op1} {k2}?", "yes" if h1 else "no", 1),
            (f"what is {k3} + {r.randint(1, 9)}?", None, 3),
            (f"what is {k4}?", str(v4), 5),
        ):
            if tid == 3:
                d = int(prompt.split("+ ")[1][:-1])
                ans = str(v3 + d)
            t = _make_turn(tok, prompt, ans, tid)
            if pos + len(t.toks) <= max_len:
                turns.append(t)
                pos += len(t.toks)

        convs.append(T.Conv(turns, {}, {}, tok))
    return convs


NAMES = {5: "recall_ctl", 1: "recall_cmp", 2: "deref_cmp", 3: "recall_add", 4: "sort"}


@torch.no_grad()
def score_mode(model, convs, conv, mode):
    c = model.c
    old_max, old_cap = c.max_loops, c.cap
    ok_by = {k: 0 for k in NAMES}
    tot_by = {k: 0 for k in NAMES}
    p_sum = {k: 0 for k in NAMES}
    p_gt1 = {k: 0 for k in NAMES}
    p_tok = {k: 0 for k in NAMES}
    p_max = {k: 0 for k in NAMES}
    try:
        if mode == "1p":
            thr = 0.0
        elif mode == "gated":
            thr = 0.5
        else:
            k = int(mode[:-1])
            c.max_loops, c.cap, thr = k, k, 1.0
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
                    if t.tid not in NAMES:
                        continue
                    mine = mask[b, 1:][span] > 0
                    tot_by[t.tid] += 1
                    ok_by[t.tid] += int(not wrong[b, span][mine].any().item())
                    if cnt is not None:
                        ps = cnt[b, span][mine].tolist()
                        p_sum[t.tid] += sum(ps)
                        p_gt1[t.tid] += sum(1 for x in ps if x > 1)
                        p_tok[t.tid] += len(ps)
                        p_max[t.tid] = max(p_max[t.tid], max(ps, default=0))
    finally:
        c.max_loops, c.cap = old_max, old_cap
    return ok_by, tot_by, p_sum, p_gt1, p_tok, p_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    for ckpt in a.ckpts:
        model = load(ckpt, "cpu")
        model.eval()
        convs = build_probe_convs(model.tok, a.n, 1024, model.c.chunk)
        conv, _, _ = E.as_tensor(convs, 1024, model.c.chunk)
        modes = ["1p", "gated", "4p", "8p"]
        res = {m: score_mode(model, convs, conv, m) for m in modes}
        print(f"=== {'/'.join(ckpt.split('/')[-2:])} ({model.n_params():,}) | {a.n} convs ===")
        print(f"  {'task':12s} {'n':>4s} | {'1p':>7s} {'gated':>7s} {'4p':>7s} {'8p':>7s} | {'avg_p':>6s} {'>1p%':>6s} {'max_p':>5s}")
        _, tot, psum, pgt1, ptok, pmax = res["gated"]
        for tid, name in NAMES.items():
            n_t = tot[tid]
            accs = [100.0 * res[m][0][tid] / max(n_t, 1) for m in modes]
            ap_ = psum[tid] / max(ptok[tid], 1)
            gt1 = 100.0 * pgt1[tid] / max(ptok[tid], 1)
            print(f"  {name:12s} {n_t:4d} | {accs[0]:6.1f}% {accs[1]:6.1f}% {accs[2]:6.1f}% {accs[3]:6.1f}% | {ap_:6.2f} {gt1:5.1f}% {pmax[tid]:5d}")


if __name__ == "__main__":
    main()
