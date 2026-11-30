"""Word-Order & Retrospective-Binder Diagnostic Probe (D230, v17).

Tests cleared-context saved-set recall (`write_set` + `<load>`, ZERO sheet tokens in KV window)
split cleanly by clause word order so we can measure `retro_bind` directly:
  1. `fwd_svo`: Subject-before-Value (`"{s} was born in {yr} in {c1}."`, `"{s} invented a new {th} made of {mt}."`, ...)
  2. `inv_vs`:  Value-before-Subject (`"Born in {c1} in {yr}, {s} grew up..."`, `"A famous {mt} {th} was built by {s}."`,
                `"For {yrs} years, {s} served as a {job}."`, `"In {yr2}, {s} published a famous book called {bk}."`)
  3. `adj_n`:   Adjective/modifier-before-head-noun (`"{s} kept a {col} {an} named {pet}."` -> color,
                `"{s} led the {tm} team and won the {aw} prize."` -> team/prize)
  4. `cross_unans`: Cross-subject adversarial unanswerables ("it does not say").

Also reports `g_fwd` / `g_retro` gate activity and (when `retro_bind > 0`) top pointer targets on an inverted clause.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/lucas/agents/slm")
if not Path("slm").is_dir() and str(ROOT / "build/wt-main") not in sys.path:
    sys.path.insert(0, str(ROOT / "build/wt-main"))

from slm.layers import rope
from slm.model import load
from slm.tasks import (
    CHAT_JOBS, CHAT_PETS, COLORS, THINGS, World, _PROSE_AWARDS, _PROSE_BOOKS,
    _PROSE_CITIES, _PROSE_MATS, _sheet_pools, cap, pack_sheets,
)
from slm.tok import ASST, BOS, END, EOT, LOAD, PAD, RES, USER


def _pad_chunk(ids, chunk):
    r = len(ids) % chunk
    return ids + [PAD] * ((chunk - r) % chunk)


def build_word_order_cases(tok, n_sheets=16, seed=230):
    """Build matched multi-subject prose sheets with explicit per-question word-order tags."""
    rng = random.Random(seed)
    w = World(random.Random(seed + 1), 0, tok)
    _, _, name_pool, anim_pool = _sheet_pools(w, tok)
    cases = []
    for si in range(n_sheets):
        subjs = [cap(x) for x in rng.sample(name_pool, 3)]
        paras, qs = [], []
        # Alternate forward vs inverted across sheets/subjects cleanly, all multi-subject (3 people per sheet!)
        for idx_s, s in enumerate(subjs):
            c1 = rng.choice(_PROSE_CITIES)
            yr = str(rng.randint(1840, 2005))
            job = rng.choice(CHAT_JOBS)
            yrs = str(rng.randint(4, 35))
            yr2 = str(rng.randint(1870, 2020))
            bk = rng.choice(_PROSE_BOOKS)
            th = rng.choice(THINGS)
            mt = rng.choice(_PROSE_MATS)
            col = rng.choice(COLORS)
            an = rng.choice(anim_pool)
            pet = rng.choice(CHAT_PETS)
            tm = rng.choice(THINGS)
            aw = rng.choice(_PROSE_AWARDS)

            if (si + idx_s) % 2 == 0:
                sents = [
                    f"{s} was born in {yr} in {c1}.",
                    f"{s} worked as a {job} for {yrs} years.",
                    f"{s} wrote the book {bk}, first published in {yr2}.",
                    f"{s} invented a new {th} made of {mt}.",
                ]
                tag_born = tag_job = tag_bk = tag_inv = "fwd_svo"
            else:
                sents = [
                    f"Born in {c1} in {yr}, {s} grew up near the coast.",
                    f"For {yrs} years, {s} served as a {job}.",
                    f"In {yr2}, {s} published a famous book called {bk}.",
                    f"A famous {mt} {th} was built by {s}.",
                ]
                tag_born = tag_inv = "inv_vs"
                tag_job = "inv_vs"
                tag_bk = "inv_vs"

            # Add adjective-before-noun clause on subjects 0 and 1; omit on subject 2 for cross-subject unanswerables
            if idx_s < 2:
                sents.append(f"{s} kept a {col} {an} named {pet}.")
                sents.append(f"{s} led the {tm} team and won the {aw} prize.")
                qs.append((f"What color was {s}'s {an}?", col, "adj_n"))
                qs.append((f"Which team did {s} lead?", tm, "adj_n"))
                qs.append((f"What prize did {s} win?", aw, "adj_n"))
            else:
                qs.append((f"What prize did {s} win?", "it does not say", "cross_unans"))
                qs.append((f"Which team did {s} lead?", "it does not say", "cross_unans"))

            qs.append((f"When was {s} born?", yr, tag_born))
            qs.append((f"Where was {s} born?", c1, tag_born))
            qs.append((f"How many years did {s} work as a {job}?", yrs, tag_job))
            qs.append((f"When did {s} publish {bk}?", yr2, tag_bk))
            qs.append((f"What did {s} invent?", th, tag_inv))
            qs.append((f"What was {s}'s {th} made of?", mt, tag_inv))
            paras.append(" ".join(sents))

        rng.shuffle(qs)
        head = subjs[0].lower() if len(tok.enc(subjs[0].lower())) == 1 else "notes"
        cases.append({"head": head, "sheet": "\n\n".join(paras), "qs": qs})
    return cases


@torch.no_grad()
def eval_word_orders(model, dev, cases, sweeps=1, overlay=True):
    tok, C = model.tok, model.c.chunk
    buckets = {k: {"ok": 0, "tok_ok": 0, "tok_n": 0, "n": 0, "nll": 0.0}
               for k in ("fwd_svo", "inv_vs", "adj_n", "cross_unans")}

    for case in cases:
        head, sheet_txt, qs = case["head"], case["sheet"], case["qs"]
        sh = torch.tensor(pack_sheets([sheet_txt], C, tok), dtype=torch.long, device=dev)
        dM = model.write_set(sh, sweeps=sweeps) if overlay else model.mem.q.weight.new_zeros(1, model.c.expand or model.c.dk, model.c.dv)
        sets = dM[:, None]

        # Split questions into batches of 8 turns so conv stays comfortably <= 512 tokens
        for off in range(0, len(qs), 8):
            chunk_qs = qs[off:off + 8]
            conv_ids = [BOS]
            load_pos = -1
            spans = []
            for ti, (q, ans, tag) in enumerate(chunk_qs):
                u_txt = f"from the {head} notes: {q}" if ti == 0 else q
                conv_ids += [USER] + tok.enc(u_txt) + [ASST]
                if ti == 0:
                    conv_ids += [LOAD] + tok.enc(head) + [END]
                    load_pos = len(conv_ids) - 1
                    conv_ids += [RES] + tok.enc("ok") + [END]
                a_ids = tok.enc(ans)
                a0 = len(conv_ids)
                conv_ids += a_ids + [EOT]
                spans.append((a0, a0 + len(a_ids), tag))

            idx = torch.tensor([_pad_chunk(conv_ids, C)], dtype=torch.long, device=dev)
            load_at = torch.tensor([[load_pos if overlay else -1]], dtype=torch.long, device=dev)
            logits, _ = model(idx, overlay=overlay, sets=sets if overlay else None, load_at=load_at if overlay else None)

            for a0, a1, tag in spans:
                lg = logits[0, a0 - 1:a1 - 1].float()
                tgt = idx[0, a0:a1]
                pred = lg.argmax(-1)
                b = buckets[tag]
                b["n"] += 1
                b["ok"] += int((pred == tgt).all())
                b["tok_ok"] += int((pred == tgt).sum())
                b["tok_n"] += len(tgt)
                b["nll"] += float(F.cross_entropy(lg, tgt, reduction="mean"))

    out = {}
    for k, b in buckets.items():
        out[k] = {
            "exact": round(100.0 * b["ok"] / max(b["n"], 1), 1),
            "tok": round(100.0 * b["tok_ok"] / max(b["tok_n"], 1), 1),
            "nll": round(b["nll"] / max(b["n"], 1), 3),
            "n": b["n"],
        }
    return out


@torch.no_grad()
def inspect_retro_pointer(model, dev):
    """Print gate values & top retrospective pointer targets on sample inverted clauses."""
    if not getattr(model.mem, "retro_d", 0):
        return None
    tok, C = model.tok, model.c.chunk
    sample = "Born in Miami in 1961, Peter grew up near the coast. A famous silver cup was built by Peter. Peter kept a red fox named Coco."
    ids = tok.enc(sample)
    sh = torch.tensor([_pad_chunk(ids, C)], dtype=torch.long, device=dev)
    x, cis, v0 = model._open(sh, keep_v=True)
    begin = x + model.anchor * x if model.c.anchor else x
    y = begin + model.passes[0]
    for blk in model.loop:
        y = blk(y, cis, C, v0=v0)
    h, _, _ = model.mem.query(y)
    _, g_f = model.mem.record(h, sh != PAD)
    cis_r = rope(0, sh.shape[1], model.mem.retro_d, dev)
    qp, kp = model.mem._retro_qk(h, cis_r, h.dtype)
    g_r = torch.sigmoid(model.mem.retro_g(h).float()) * (sh != PAD)[..., None]

    L = len(ids)
    H = getattr(model.mem, "retro_h", 1)
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))
    probs_h = []
    for hi in range(H):
        scores = (qp[0, hi, :L].float() @ kp[0, hi, :L].float().T) / (model.mem.retro_d ** 0.5)
        probs_h.append(scores.masked_fill(~causal, float("-inf")).softmax(-1))
    toks = [tok.dec([i], specials=False) for i in ids]
    rows = []
    for t in range(L):
        gf = float(g_f[0, t, 0])
        grs = [float(g_r[0, t, hi]) for hi in range(H)]
        if H == 1:
            topv, topi = probs_h[0][t, :t + 1].topk(min(2, t + 1))
            ptrs = [(toks[int(j)], round(float(v), 2)) for v, j in zip(topv, topi)]
            rows.append({"t": t, "tok": toks[t], "g_fwd": round(gf, 3), "g_retro": round(grs[0], 3), "ptrs": ptrs})
        else:
            ptrs = []
            for hi in range(H):
                topv, topi = probs_h[hi][t, :t + 1].topk(min(2, t + 1))
                ptrs.append((f"h{hi}:{grs[hi]:.2f}", [(toks[int(j)], round(float(v), 2)) for v, j in zip(topv, topi)]))
            rows.append({"t": t, "tok": toks[t], "g_fwd": round(gf, 3), "g_retro": round(max(grs), 3), "ptrs": ptrs})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--sheets", type=int, default=16)
    ap.add_argument("--json", help="optional JSON output path")
    a = ap.parse_args()

    t0 = time.time()
    m = load(a.ckpt, a.dev).eval()
    cases = build_word_order_cases(m.tok, n_sheets=a.sheets)
    r1 = eval_word_orders(m, a.dev, cases, sweeps=1, overlay=True)
    r4 = eval_word_orders(m, a.dev, cases, sweeps=4, overlay=True)
    roff = eval_word_orders(m, a.dev, cases, sweeps=1, overlay=False)

    print(f"=== WORD-ORDER BINDER PROBE: {a.ckpt} ({m.n_params():,} base, retro_bind={getattr(m.c, 'retro_bind', 0)}x{getattr(m.c, 'retro_heads', 1)}, dev={a.dev}) ===")
    for k in ("fwd_svo", "inv_vs", "adj_n", "cross_unans"):
        a1, a4, ao = r1[k], r4[k], roff[k]
        print(f"  {k:11s} (n={a1['n']:3d}) | 1s: exact={a1['exact']:5.1f}% tok={a1['tok']:5.1f}% nll={a1['nll']:.3f} | "
              f"4s: exact={a4['exact']:5.1f}% nll={a4['nll']:.3f} | off: exact={ao['exact']:4.1f}% nll={ao['nll']:.3f}")

    rows = inspect_retro_pointer(m, a.dev)
    if rows:
        print("\n--- [Retrospective Pointer Inspection (top g_retro tokens)] ---")
        top_rows = sorted(rows, key=lambda r: r["g_retro"], reverse=True)[:12]
        for r in top_rows:
            print(f"  t={r['t']:2d} {r['tok']!r:10s} | g_retro={r['g_retro']:.3f} (g_fwd={r['g_fwd']:.3f}) -> {r['ptrs']}")
    print(f"\nDone in {time.time() - t0:.1f}s.")
    if a.json:
        Path(a.json).write_text(json.dumps({"ckpt": str(a.ckpt), "params": m.n_params(), "retro_bind": getattr(m.c, "retro_bind", 0),
                                            "s1": r1, "s4": r4, "off": roff, "inspect": rows}, indent=2))


if __name__ == "__main__":
    main()
