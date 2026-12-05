"""Sequential `<load>` Memory-Set Stacking, Forgetting & Dense Saturation Probe (R003).

Evaluates a checkpoint's effective dM capacity & forgetting behavior honoring `model.c.set_decay`
(or an explicit `--set-decay` override for zero-shot comparison):
  1. Single dense `kv` sheet saturation (N = 100, 200, 400, 600, 800 facts, 1-sweep).
  2. Sequential `<load>` stacking of disjoint `kv_50` sheets (S = 1, 4, 8, 16, 24 = 50..1,200 facts):
     reports newest (`S-1`), previous (`S-2`), oldest (`0`), and unseen miss (`"unknown"`).
  3. Same-key sequential `<load>` overwrite (`set_0` -> `6x kv_50` -> `set_7` updates `set_0`'s 20 keys).
  4. Sequential `<load>` stacking of held-out Wikipedia sections (S = 1, 4, 8, 12, 1-sweep).

Usage:
  python runs/diag/stack_probe.py CKPT [--set-decay D] [--device cuda] [--json OUT.json]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import sheet_probe as sp
import slm.tasks as tasks
from slm.layers import wide
from slm.model import load
from slm.tok import ASST, BOS, END, EOT, LOAD, PAD, RES, USER


@torch.no_grad()
def _score_dm(m, dev, dM, qs, head="notes"):
    tok, C, table = m.tok, m.c.chunk, m.table()
    seqs, metas, load_ats = [], [], []
    for q, ans, is_pos in qs:
        pre = [BOS, USER] + tok.enc(f"load {head}") + [ASST, LOAD] + tok.enc(head) + [END, RES] + tok.enc("ok") + [END]
        lp = len(pre)
        pre += tok.enc("loaded.") + [EOT, USER] + tok.enc(q) + [ASST]
        at = tok.enc(ans) + [EOT]
        seqs.append(pre + at)
        metas.append((len(pre), len(at), is_pos))
        load_ats.append(lp)
    L = ((max(len(x) for x in seqs) + C - 1) // C) * C
    B = len(seqs)
    idx = torch.full((B, L), PAD, dtype=torch.long, device=dev)
    for b, s in enumerate(seqs):
        idx[b, :len(s)] = torch.tensor(s, dtype=torch.long)
    # dM is already the post-decay stacked overlay; load at chunk 0 into zeros (unaffected by set_decay!)
    sets = dM.expand(B, -1, -1)[:, None].contiguous()
    la = torch.tensor(load_ats, dtype=torch.long, device=dev)[:, None]
    pos_ok = pos_n = neg_ok = neg_n = 0
    pos_nll = neg_nll = 0.0
    for s0 in range(0, B, 32):
        s1 = min(B, s0 + 32)
        st, _ = m(idx[s0:s1], sets=sets[s0:s1], load_at=la[s0:s1], thr=0.5, head=False)
        for bi in range(s1 - s0):
            plen, al, is_pos = metas[s0 + bi]
            pos = torch.arange(plen - 1, plen + al - 1, device=dev)
            tgt = idx[s0 + bi, plen:plen + al]
            lg = wide(F.linear(st[bi, pos], table))
            nll = F.cross_entropy(lg, tgt, reduction="mean").item()
            ok = int((lg.argmax(-1) == tgt).all().item())
            if is_pos:
                pos_ok += ok; pos_n += 1; pos_nll += nll
            else:
                neg_ok += ok; neg_n += 1; neg_nll += nll
    return (
        100.0 * pos_ok / max(pos_n, 1), pos_nll / max(pos_n, 1),
        100.0 * neg_ok / max(neg_n, 1), neg_nll / max(neg_n, 1),
    )


def _make_disjoint_sheets(tok, n_sheets=24, facts_per=50, seed=777):
    rng = random.Random(seed)
    ents_pool = [w for w in (list(tasks.NAMES) + list(tasks.PEOPLE) + list(tasks.THINGS)) if len(tok.enc(w)) == 1 and w != "unknown"]
    _ban = {"unknown", "nothing", "the", "and", "for", "that", "with", "this", "from", "have", "are", "was", "were",
            "not", "but", "what", "when", "where", "who", "why", "how", "can", "will", "would", "could", "should",
            "they", "them", "their", "there", "here", "then", "than", "into", "over", "about", "after", "before",
            "because", "while", "since", "very", "just", "also", "more", "most", "some", "any", "all", "each", "its",
            "his", "her", "our", "your", "she", "him", "you", "one", "two", "out", "off", "too", "yet", "now", "has", "had"}
    cand_attrs = (
        list(tasks.ATTRS) + list(tasks._EXTRA_ATTR_NOUNS) + list(tasks.THINGS) + list(tasks.FOODS) + list(tasks.ANIMALS)
        + list(tasks.T4_ST_ITEMS) + list(tasks.T4_ST_PLACES) + list(tasks.T4_ROOMS)
        + list(tasks.CHAT_JOBS) + list(tasks.CHAT_HOBBIES) + list(tasks.CHAT_SUBJS)
    )
    attrs_pool = list(dict.fromkeys([w for w in cand_attrs if w in tok and len(tok.enc(w)) == 1 and w.isalpha() and len(w) >= 3 and w not in _ban]))
    used, w, sheets = set(), tasks.World(rng, 0, tok), []
    for _ in range(n_sheets):
        facts = []
        while len(facts) < facts_per:
            e, a = rng.choice(ents_pool), rng.choice(attrs_pool)
            if (e, a) in used:
                continue
            used.add((e, a))
            facts.append((e, a, w.value(a)))
        txt = "\n".join(f"{e} {a} is {v}" for e, a, v in facts)
        qs = [(f"what is {e} {a}?", v, True) for e, a, v in facts[:12]]
        sheets.append({"txt": txt, "facts": facts, "qs": qs})
    misses = []
    while len(misses) < 24:
        e, a = rng.choice(ents_pool), rng.choice(attrs_pool)
        if (e, a) not in used:
            used.add((e, a))
            misses.append((f"what is {e} {a}?", "unknown", False))
    return sheets, misses


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--set-decay", type=float, default=None, help="override model.c.set_decay")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", help="optional JSON output path")
    a = ap.parse_args()

    t0 = time.time()
    m = load(a.ckpt, a.device).eval()
    sd = float(getattr(m.c, "set_decay", 0.0) if a.set_decay is None else a.set_decay)
    gamma = 1.0 - sd
    tok, C = m.tok, m.c.chunk
    res = {"ckpt": str(a.ckpt), "expand": m.c.expand, "lex_ent": m.c.lex_ent,
           "set_decay": sd, "mem_decay": float(getattr(m.c, "mem_decay", 0.0)),
           "lex_decay": float(getattr(m.c, "lex_decay", 0.0))}

    print(f"=== STACK & CAPACITY PROBE ({a.ckpt}, K={m.c.expand}, lex={m.c.lex_ent}, set_decay={sd:g}, mem_decay={res['mem_decay']:g}, lex_decay={res['lex_decay']:g}) ===")

    # 1. Single dense kv sheet saturation
    dense = {}
    parts = []
    for nf in (100, 200, 400, 600, 800):
        cases = sp.build_kv_cases(tok, nf, n_sheets=4, n_ask=15, n_miss=4, seed=42)
        pa = na = pn = 0.0
        for c in cases:
            sh = torch.tensor(tasks.pack_sheets([c["sheet"]], C, tok), dtype=torch.long, device=a.device)
            dM = m.write_set(sh, sweeps=1)
            a_p, n_p, a_n, _ = _score_dm(m, a.device, dM, c["qs"], c["head"])
            pa += a_p; pn += n_p; na += a_n
        k = len(cases)
        dense[f"kv{nf}"] = {"exact": pa / k, "nll": pn / k, "miss": na / k}
        parts.append(f"kv{nf}:{pa/k:4.1f}%/{pn/k:.2f}(u{na/k:3.0f})")
    res["dense_kv"] = dense
    print("DENSE KV (1s): " + " | ".join(parts))

    # 2. Sequential <load> stacking
    raw_sheets, misses = _make_disjoint_sheets(tok, 24, 50, seed=777)
    dMs = [m.write_set(torch.tensor(tasks.pack_sheets([s["txt"]], C, tok), dtype=torch.long, device=a.device), sweeps=1) for s in raw_sheets]
    dM = torch.zeros_like(dMs[0])
    stack = {}
    row = []
    for si in range(24):
        dM = dM * gamma + dMs[si]
        S = si + 1
        if S in (1, 4, 8, 16, 24):
            na, nn, _, _ = _score_dm(m, a.device, dM, raw_sheets[si]["qs"])
            p1 = _score_dm(m, a.device, dM, raw_sheets[si - 1]["qs"])[0] if S >= 2 else na
            oa = _score_dm(m, a.device, dM, raw_sheets[0]["qs"])[0]
            ua = _score_dm(m, a.device, dM, misses[:16])[2]
            stack[f"S{S}"] = {"new": na, "new_nll": nn, "prev1": p1, "old0": oa, "miss": ua}
            row.append(f"S{S:2d}({S*50:4d}f):n{na:3.0f}/p{p1:3.0f}/o{oa:3.0f}/u{ua:3.0f}")
    res["stack_kv50"] = stack
    print("STACK KV50   : " + " | ".join(row))

    # 3. Same-key update
    rng, w = random.Random(999), tasks.World(random.Random(999), 0, tok)
    base_f = raw_sheets[0]["facts"][:20]
    upd_f = []
    for e, at, ov in base_f:
        nv = next((cand for _ in range(20) if (cand := w.value(at)) != ov), ov)
        upd_f.append((e, at, nv))
    dM_u = torch.zeros_like(dMs[0])
    for x in dMs[:7]:
        dM_u = dM_u * gamma + x
    dM_upd = m.write_set(torch.tensor(tasks.pack_sheets(["\n".join(f"{e} {at} is {v}" for e, at, v in upd_f)], C, tok), dtype=torch.long, device=a.device), sweeps=1)
    dM_u = dM_u * gamma + dM_upd
    ua, un, _, _ = _score_dm(m, a.device, dM_u, [(f"what is {e} {at}?", nv, True) for e, at, nv in upd_f])
    oa, on, _, _ = _score_dm(m, a.device, dM_u, [(f"what is {e} {at}?", ov, True) for e, at, ov in base_f])
    res["same_key_update"] = {"new": ua, "new_nll": un, "stale_old": oa, "stale_nll": on}
    print(f"SAME-KEY UPD : new={ua:5.1f}% (nll {un:.2f}) | stale_old={oa:5.1f}% (nll {on:.2f})")

    # 4. Held-out Wikipedia stacking
    wcases = sp.build_wiki_cases(tok, n_sections=12, max_qs=6, seed=77)
    wdMs = [m.write_set(torch.tensor(tasks.pack_sheets([c["sheet"]], C, tok), dtype=torch.long, device=a.device), sweeps=1) for c in wcases]
    dM_w = torch.zeros_like(wdMs[0])
    wstack, wrow = {}, []
    for si in range(12):
        dM_w = dM_w * gamma + wdMs[si]
        S = si + 1
        if S in (1, 4, 8, 12):
            _, nn, _, _ = _score_dm(m, a.device, dM_w, [q for q in wcases[si]["qs"] if q[2]], wcases[si]["head"])
            _, on, _, _ = _score_dm(m, a.device, dM_w, [q for q in wcases[0]["qs"] if q[2]], wcases[0]["head"])
            wstack[f"S{S}"] = {"new_nll": nn, "old0_nll": on}
            wrow.append(f"S{S:2d}:new={nn:.2f}/old={on:.2f}")
    res["stack_wiki"] = wstack
    print("STACK WIKI   : " + " | ".join(wrow) + f"  ({time.time() - t0:.1f}s)")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
