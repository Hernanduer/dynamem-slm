"""Out-Of-Window (OOW) & Long-Prompt Fact Retrieval Probe (R003).

Tests accurate fact retrieval across 4 length regimes (at chunk=256, 2*chunk=512):
  - in_chunk  (~60-130 tok): same-chunk sanity baseline
  - cross_512 (~310-420 tok): cross-chunk, still inside 2*chunk=512 attention/pointer window
  - oow_650   (~600-720 tok): strictly OOW (early facts in chunk 0, query in chunk 2; overlay=True vs False)
  - oow_1050  (~980-1120 tok): deep strictly OOW (early facts in chunk 0, query in chunk 4; overlay=True vs False)

Across 6 diverse task families (held-out disjoint seeds, 0 OOV on 16k vocab, 0 D105 overlap):
  1. passage_fact : early who/color/where facts (+ ownership transfers) + filler -> exact answer
  2. story_mc     : 4-choice reading comprehension (early facts + filler + 4 options at end) -> MC + exact
  3. world_state  : early container contents & person/object locations + filler -> exact state
  4. rules_fact   : early OOW base fact(s) + filler + in-window deduction rule + query -> OOW->loop bridge
  5. kv_prose     : single-turn key-value fact embedded early inside long prose filler -> exact value
  6. multi_q      : one ~680-tok passage with 5 early facts followed by 3 consecutive turns asking 3 distinct OOW facts

Also measures dM write-gate selectivity (`g_fact` vs `g_fill`) on OOW prompts.

Usage:
  python runs/diag/oow_probe.py CKPT [--n 32] [--json OUT.json] [--compare BASE.json]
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

import slm.tasks as tasks
from slm.layers import wide
from slm.model import load
from slm.tok import ASST, BOS, EOT, PAD, USER

# Rich neutral filler pools strictly from SLM's 16k vocab, disjoint from task entities via `avoid`
_PPL = ("Owen", "Nora", "Miles", "Clara", "Hugo", "Vera", "Caleb", "Mina", "Theo", "Iris",
        "James", "Lina", "Arthur", "Grace", "Henry", "Hazel", "Oscar", "Ruby", "Simon", "Alice")
_PLACES = ("road", "bench", "gate", "fence", "wall", "porch", "yard", "hill", "stream", "pond",
           "field", "bridge", "lane", "path", "meadow", "orchard", "garden", "harbor", "valley", "square")
_FOODS = ("bread", "fruit", "tea", "soup", "cake", "cheese", "apple", "honey", "milk", "rice", "pie", "toast")
_GEAR = ("coat", "hat", "boots", "gloves", "blanket", "towel", "rope", "bell", "book", "note", "bag", "lamp", "scarf")
_ROLES = ("neighbor", "teacher", "baker", "farmer", "miller", "driver", "singer", "painter", "clerk", "guard")
_SEASONS = ("morning", "afternoon", "evening", "sunset", "noon", "dusk", "dawn")
_WEATHER = ("cool breeze", "soft wind", "warm sun", "light rain", "bright sky", "thin mist", "gentle fog")


def _make_filler(rng, tok, target_toks, avoid=()):
    if target_toks <= 0:
        return ""
    av = {w.lower() for w in avoid}
    ppl = [x for x in _PPL if x.lower() not in av] or list(_PPL[:4])
    pls = [x for x in _PLACES if x.lower() not in av] or list(_PLACES[:4])
    fds = [x for x in _FOODS if x.lower() not in av] or list(_FOODS[:4])
    grs = [x for x in _GEAR if x.lower() not in av] or list(_GEAR[:4])
    rls = [x for x in _ROLES if x.lower() not in av] or list(_ROLES[:4])

    def _sent():
        k = rng.randrange(12)
        p1, p2 = rng.sample(ppl, 2)
        pl1, pl2 = rng.sample(pls, 2)
        f1, f2 = rng.sample(fds, 2)
        g1, g2 = rng.sample(grs, 2)
        rl = rng.choice(rls)
        tm = rng.choice(_SEASONS)
        wt = rng.choice(_WEATHER)
        if k == 0:
            return f"Later that {tm}, {p1} and {p2} walked slowly along the narrow {pl1} beside the tall trees."
        if k == 1:
            return f"A {wt} moved through the leaves while bright clouds drifted above the quiet {pl1}."
        if k == 2:
            return f"Near the wooden {pl1}, {p1} paused on a stone bench to listen to birds singing in the grass."
        if k == 3:
            return f"{p2} opened a small basket and neatly folded a clean {g1} beside a dry {g2}."
        if k == 4:
            return f"Soon a friendly {rl} came down the {pl1} bringing fresh {f1} and sweet {f2} for the {tm}."
        if k == 5:
            return f"They rested in the cool shade near the {pl2} and shared warm {f1} with a slice of {f2}."
        if k == 6:
            return f"Before {tm}, a helpful {rl} waved from the {pl1} and checked a neat {g1} tied with string."
        if k == 7:
            return f"Everyone chatted quietly for a while until the air turned cool around the wide {pl1}."
        if k == 8:
            return f"Bright stars appeared slowly over the dark {pl1} as the small group headed home past the {pl2}."
        if k == 9:
            return f"Along the edge of the {pl1}, {p1} picked up two smooth stones and looked across the calm {pl2}."
        if k == 10:
            return f"Under a tall willow near the {pl1}, the {rl} set down a warm jug of {f1} beside the {g2}."
        return f"At the end of the long {tm}, {p2} glanced back toward the quiet {pl1} and adjusted a warm {g1}."

    sents, n_tok = [], 0
    fast_est = target_toks > 10000
    while n_tok < target_toks:
        s = _sent()
        sents.append(s)
        n_tok += (len(s.split()) + 2) if fast_est else len(tok.enc(s + " "))
    if fast_est:
        # Calibrate exact token length with at most 2 encodes on the full filler string
        cur = len(tok.enc(" ".join(sents) + " "))
        while cur < target_toks:
            need = max(1, (target_toks - cur) // 18)
            for _ in range(need):
                sents.append(_sent())
            cur = len(tok.enc(" ".join(sents) + " "))
    return " ".join(sents)


def _cap(s):
    return s[0].upper() + s[1:]


def build_cases(tok, n_per=32, long_ctx=False, ctx32k=False):
    """Build deterministic held-out probe cases across all 6 families and 4 (or 7 with long_ctx=True,
    or 9 with ctx32k=True adding oow_16384 and oow_32768) length buckets."""
    old_split = tasks.SPLIT
    tasks.SPLIT = "held"
    try:
        buckets = (
            ("in_chunk", 0),
            ("cross_512", 240),
            ("oow_650", 540),
            ("oow_1050", 920),
        )
        if long_ctx or ctx32k:
            buckets = buckets + (
                ("oow_2048", 1850),
                ("oow_4096", 3850),
                ("oow_8192", 7850),
            )
        if ctx32k:
            buckets = buckets + (
                ("oow_16384", 15850),
                ("oow_32768", 31850),
            )
        data = {bk: {fam: [] for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose")} for bk, _ in buckets}

        for bk, pad in buckets:
            # 1. passage_fact (who / color / where, positive factual retrieval)
            for i in range(n_per):
                r = random.Random(f"oowprobe-pas-{bk}-{i}")
                w = tasks.World(r, 2, tok)
                # Generate a clean positive passage fact (no "it does not say" so exact retrieval is strictly tested)
                for _ in range(30):
                    fn = (tasks.t_who, tasks.t_color, tasks.t_where)[i % 3]
                    out = fn(w)
                    p_orig, pol = out
                    ans = pol(None)
                    if ans != "it does not say":
                        break
                cut = p_orig.rfind(". ") + 1
                body, q = p_orig[:cut], p_orig[cut:]
                avoid = [x.strip(".,?!") for x in body.split()]
                fill = (" " + _make_filler(r, tok, pad, avoid)) if pad else ""
                data[bk]["passage_fact"].append({"prompt": body + fill + q, "answer": ans, "fact_end": len(body)})

            # 2. story_mc (4-option MC reading comprehension)
            for i in range(n_per):
                r = random.Random(f"oowprobe-smc-{bk}-{i}")
                w = tasks.World(r, 2, tok)
                ppl_raw = r.sample(w.open("name", tasks.PEOPLE), 4)
                ppl = [_cap(x) for x in ppl_raw]
                places = r.sample(tasks.T4_ST_PLACES, 4)
                items = r.sample(tasks.T4_ST_ITEMS, 4)
                cols = r.sample(tasks.COLORS[:8], 4)
                animals = r.sample(tasks.T4_ANIMALS, 4)
                s0 = f"{ppl[0]} walked to the {places[0]} carrying a {cols[0]} {items[0]}."
                s1 = f"{ppl[1]} spotted a {animals[1]} near the {places[1]} while holding a {cols[1]} {items[1]}."
                s2 = f"{ppl[2]} fetched a {cols[2]} {items[2]} from the {places[2]}."
                core = f"{s0} {s1} {s2}"
                avoid = ppl_raw + list(places) + list(items) + list(cols) + list(animals)
                fill = (" " + _make_filler(r, tok, pad, avoid)) if pad else ""
                qt = i % 4
                wi = i % 3
                if qt == 0:
                    q_txt = f"Who carried the {cols[wi]} {items[wi]}?"
                    opts, gold = list(ppl), ppl[wi]
                elif qt == 1:
                    q_txt = f"Where did {ppl[wi]} go with the {items[wi]}?"
                    opts, gold = list(places), places[wi]
                elif qt == 2:
                    q_txt = f"What color was {ppl[wi]}'s {items[wi]}?"
                    opts, gold = list(cols), cols[wi]
                else:
                    q_txt = f"What item did {ppl[wi]} hold?"
                    opts, gold = [f"a {cols[j]} {items[j]}" for j in range(4)], f"a {cols[wi]} {items[wi]}"
                r.shuffle(opts)
                q_str = f" {q_txt} which one: {opts[0]}, {opts[1]}, {opts[2]} or {opts[3]}?"
                data[bk]["story_mc"].append({"prompt": core + fill + q_str, "answer": gold, "opts": opts, "fact_end": len(core)})

            # 3. world_state (early containers / room locations + filler -> retrieve exact state)
            for i in range(n_per):
                r = random.Random(f"oowprobe-ws-{bk}-{i}")
                w = tasks.World(r, 2, tok)
                if i % 2 == 0:
                    # Numbered containers (untouched early container queried after long filler)
                    cname = r.choice(tasks.T4_NUM_CONTAINERS)
                    keys = [str(k) for k in range(1, 5)]
                    things = r.sample(w.open("thing", tasks.THINGS), 6)
                    sents = [
                        f"{_cap(cname)} 1 contains the {things[0]}.",
                        f"{_cap(cname)} 2 contains the {things[1]} and the {things[2]}.",
                        f"{_cap(cname)} 3 contains the {things[3]}.",
                        f"{_cap(cname)} 4 contains nothing.",
                    ]
                    r.shuffle(sents)
                    core = " ".join(sents)
                    pick = i % 3
                    if pick == 0:
                        q_str, ans = f" What does {cname} 1 contain?", f"the {things[0]}"
                    elif pick == 1:
                        q_str, ans = f" What does {cname} 2 contain?", f"the {things[1]} and the {things[2]}"
                    else:
                        q_str, ans = f" What does {cname} 3 contain?", f"the {things[3]}"
                    avoid = list(things) + [cname]
                else:
                    # Person movement / location
                    ppl_raw = r.sample(w.open("name", tasks.PEOPLE), 3)
                    ppl = [_cap(x) for x in ppl_raw]
                    rooms = r.sample(tasks.T4_ROOMS, 4)
                    core = f"{ppl[0]} walked into the {rooms[0]}. {ppl[1]} stepped into the {rooms[1]}. {ppl[2]} waited in the {rooms[2]}."
                    wi = i % 3
                    q_str, ans = f" Where is {ppl[wi]}?", f"in the {rooms[wi]}"
                    avoid = list(ppl_raw) + list(rooms)
                fill = (" " + _make_filler(r, tok, pad, avoid)) if pad else ""
                data[bk]["world_state"].append({"prompt": core + fill + q_str, "answer": ans, "fact_end": len(core)})

            # 4. rules_fact (OOW base facts in chunk 0 + filler + symmetric non-leaking 2-rule in-window + yes/no query)
            for i in range(n_per):
                r = random.Random(f"oowprobe-rf-{bk}-{i}")
                w = tasks.World(r, 2, tok)
                ppl_raw = r.sample(w.open("name", tasks.PEOPLE), 3)
                ppl = [_cap(x) for x in ppl_raw]
                adjs = r.sample(tasks.T4_ADJS, 8)
                a0, a1, g0, d0, d1 = adjs[:5]
                yes = (i % 2 == 0)
                p0_a, p1_a = (a0, a1) if yes else (a1, a0)
                facts = [f"{ppl[0]} is {p0_a}.", f"{ppl[1]} is {p1_a}.", f"{ppl[2]} is {d0}."]
                r.shuffle(facts)
                rules_l = [f"All {a0} people are {g0}.", f"All {a1} people are not {g0}."]
                r.shuffle(rules_l)
                rule = " ".join(rules_l)
                ans = "yes" if yes else "no"
                core = " ".join(facts)
                avoid = list(ppl_raw) + list(adjs)
                fill = (" " + _make_filler(r, tok, pad, avoid)) if pad else ""
                q_str = f" {rule} Is {ppl[0]} {g0}?"
                data[bk]["rules_fact"].append({"prompt": core + fill + q_str, "answer": ans, "fact_end": len(core)})

            # 5. kv_prose (single-turn remember-style fact early inside prose filler; clean 16k-vocab values, 0 OOV)
            for i in range(n_per):
                r = random.Random(f"oowprobe-kv-{bk}-{i}")
                w = tasks.World(r, 2, tok)
                h1, h2 = r.sample(w.open("name", tasks.PEOPLE), 2)
                kv_attrs = ("pet", "color", "age", "pin")
                a1 = kv_attrs[i % 4]
                a2 = kv_attrs[(i + 1) % 4]
                def _kv_val(ak):
                    if ak == "pet":
                        return r.choice(tasks.ANIMALS)
                    if ak == "color":
                        return r.choice(tasks.COLORS)
                    if ak == "age":
                        return str(r.randint(10, 95))
                    return str(r.randint(100, 999))
                v1, v2 = _kv_val(a1), _kv_val(a2)
                core = f"Remember that {h1}'s {a1} is {v1}. Note that {h2}'s {a2} is {v2}."
                avoid = [h1, a1, v1, h2, a2, v2]
                fill = (" " + _make_filler(r, tok, pad, avoid)) if pad else ""
                q_str = f" What is {h1}'s {a1}?"
                data[bk]["kv_prose"].append({"prompt": core + fill + q_str, "answer": v1, "fact_end": len(core)})

        # 6. multi_q: one ~680-tok passage with 5 early facts, followed by 3 consecutive OOW turns
        multi_q = []
        for i in range(n_per):
            r = random.Random(f"oowprobe-mq-{i}")
            w = tasks.World(r, 2, tok)
            ppl_raw = r.sample(w.open("name", tasks.PEOPLE), 5)
            ppl = [_cap(x) for x in ppl_raw]
            things = r.sample(w.open("thing", tasks.THINGS), 5)
            cols = r.sample(tasks.COLORS[:8], 5)
            rooms = r.sample(tasks.T4_ROOMS, 5)
            sents = [
                f"{ppl[0]} has a {cols[0]} {things[0]}.",
                f"{ppl[1]} owns a {cols[1]} {things[1]}.",
                f"{ppl[2]} holds a {cols[2]} {things[2]}.",
                f"{ppl[3]} is in the {rooms[0]}.",
                f"{ppl[4]} is in the {rooms[1]}.",
            ]
            r.shuffle(sents)
            core = " ".join(sents)
            avoid = list(ppl_raw) + list(things) + list(cols) + list(rooms)
            fill = _make_filler(r, tok, 560, avoid)
            turns = [
                (f"{core} {fill} What color is the {things[0]}?", cols[0]),
                (f"Who has the {things[1]}?", ppl[1]),
                (f"Where is {ppl[3]}?", f"in the {rooms[0]}"),
            ]
            multi_q.append({"turns": turns, "fact_end": len(core)})
        return data, multi_q
    finally:
        tasks.SPLIT = old_split


@torch.inference_mode()
def score_exact(model, dev, cases, overlay=True, batch_size=16):
    c, tok, table, ob = model.c, model.tok, model.table(), model._out_bias()
    ok = 0
    gnll = 0.0
    plens = []
    for s in range(0, len(cases), batch_size):
        sub = cases[s:s + batch_size]
        seqs, meta = [], []
        for it in sub:
            pt = [BOS, USER] + tok.enc(it["prompt"]) + [ASST]
            at = tok.enc(it["answer"]) + [EOT]
            seqs.append(pt + at)
            meta.append((len(pt), len(at)))
            plens.append(len(pt))
        L = ((max(len(x) for x in seqs) + c.chunk - 1) // c.chunk) * c.chunk
        idx = torch.full((len(seqs), L), PAD, dtype=torch.long, device=dev)
        for b, seq in enumerate(seqs):
            idx[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        st, _ = model(idx, thr=0.5, overlay=overlay, head=False)
        for b, (plen, al) in enumerate(meta):
            pos = torch.arange(plen - 1, plen + al - 1, device=dev)
            tgt = idx[b, plen:plen + al]
            lg = wide(F.linear(st[b, pos], table, ob))
            gnll += F.cross_entropy(lg, tgt, reduction="mean").item()
            ok += int((lg.argmax(-1) == tgt).all().item())
    n = len(cases)
    return {"exact": 100.0 * ok / n, "gnll": gnll / n, "med_len": sorted(plens)[n // 2]}


@torch.inference_mode()
def score_mc(model, dev, cases, overlay=True, batch_size=16):
    c, tok, table, ob = model.c, model.tok, model.table(), model._out_bias()
    seqs, meta = [], []
    plens = []
    for i_it, it in enumerate(cases):
        pt = [BOS, USER] + tok.enc(it["prompt"]) + [ASST]
        plens.append(len(pt))
        for opt in it["opts"]:
            at = tok.enc(opt) + [EOT]
            seqs.append(pt + at)
            meta.append((i_it, len(pt), len(at), opt == it["answer"]))
    by_it = {}
    for s in range(0, len(seqs), batch_size):
        sub, sub_m = seqs[s:s + batch_size], meta[s:s + batch_size]
        L = ((max(len(x) for x in sub) + c.chunk - 1) // c.chunk) * c.chunk
        idx = torch.full((len(sub), L), PAD, dtype=torch.long, device=dev)
        for b, seq in enumerate(sub):
            idx[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        st, _ = model(idx, thr=0.5, overlay=overlay, head=False)
        for b, (i_it, plen, al, is_gold) in enumerate(sub_m):
            pos = torch.arange(plen - 1, plen + al - 1, device=dev)
            tgt = idx[b, plen:plen + al]
            lg = wide(F.linear(st[b, pos], table, ob))
            ces = F.cross_entropy(lg, tgt, reduction="none")
            exact = int((lg.argmax(-1) == tgt).all().item())
            by_it.setdefault(i_it, []).append((ces.mean().item(), ces.sum().item(), exact, is_gold))
    n = len(by_it)
    mc_m = 100.0 * sum(1 for chs in by_it.values() if min(chs, key=lambda x: x[0])[3]) / n
    mc_s = 100.0 * sum(1 for chs in by_it.values() if min(chs, key=lambda x: x[1])[3]) / n
    ex = 100.0 * sum(next(x[2] for x in chs if x[3]) for chs in by_it.values()) / n
    gn = sum(next(x[0] for x in chs if x[3]) for chs in by_it.values()) / n
    return {"exact": ex, "mc_mean": mc_m, "mc_sum": mc_s, "gnll": gn, "med_len": sorted(plens)[n // 2]}


@torch.inference_mode()
def score_multi_q(model, dev, multi_q, overlay=True, batch_size=16):
    c, tok, table, ob = model.c, model.tok, model.table(), model._out_bias()
    per_turn_ok = [0, 0, 0]
    per_turn_gn = [0.0, 0.0, 0.0]
    all3_ok = 0
    for s in range(0, len(multi_q), batch_size):
        sub = multi_q[s:s + batch_size]
        seqs, spans = [], []
        for it in sub:
            seq = [BOS]
            t_sp = []
            for pr, ans in it["turns"]:
                seq += [USER] + tok.enc(pr) + [ASST]
                a0 = len(seq)
                at = tok.enc(ans) + [EOT]
                seq += at
                t_sp.append((a0, len(at)))
            seqs.append(seq)
            spans.append(t_sp)
        L = ((max(len(x) for x in seqs) + c.chunk - 1) // c.chunk) * c.chunk
        idx = torch.full((len(seqs), L), PAD, dtype=torch.long, device=dev)
        for b, seq in enumerate(seqs):
            idx[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        st, _ = model(idx, thr=0.5, overlay=overlay, head=False)
        for b, t_sp in enumerate(spans):
            hits = 0
            for ti, (a0, al) in enumerate(t_sp):
                pos = torch.arange(a0 - 1, a0 + al - 1, device=dev)
                tgt = idx[b, a0:a0 + al]
                lg = wide(F.linear(st[b, pos], table, ob))
                per_turn_gn[ti] += F.cross_entropy(lg, tgt, reduction="mean").item()
                ok = int((lg.argmax(-1) == tgt).all().item())
                per_turn_ok[ti] += ok
                hits += ok
            all3_ok += int(hits == 3)
    n = len(multi_q)
    return {
        "t1": 100.0 * per_turn_ok[0] / n,
        "t2": 100.0 * per_turn_ok[1] / n,
        "t3": 100.0 * per_turn_ok[2] / n,
        "avg": 100.0 * sum(per_turn_ok) / (3 * n),
        "all3": 100.0 * all3_ok / n,
        "gnll": sum(per_turn_gn) / (3 * n),
    }


@torch.inference_mode()
def measure_write_gates(model, dev, data):
    c, tok = model.c, model.tok
    captured, captured_r = [], []
    orig_record = model.mem.record
    orig_retro = model.mem.retro_record if model.mem.retro_d else None

    def wrapped_record(h, valid):
        v, g = orig_record(h, valid)
        captured.append(g.detach().cpu())
        return v, g

    def wrapped_retro(*args, **kwargs):
        out_r = orig_retro(*args, **kwargs)
        captured_r.append(out_r[3].detach().cpu())
        return out_r

    model.mem.record = wrapped_record
    if orig_retro is not None:
        model.mem.retro_record = wrapped_retro
    out = {}
    try:
        for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
            gf, gl, rf, rl = [], [], [], []
            for it in data["oow_650"][fam][:12]:
                pt = [BOS, USER] + tok.enc(it["prompt"]) + [ASST]
                ft = len(tok.enc(it["prompt"][:it["fact_end"]]))
                L = ((len(pt) + c.chunk - 1) // c.chunk) * c.chunk
                idx = torch.full((1, L), PAD, dtype=torch.long, device=dev)
                idx[0, :len(pt)] = torch.tensor(pt, dtype=torch.long)
                captured.clear()
                captured_r.clear()
                model(idx, thr=0.0, head=False)
                g = captured[0][0, :len(pt), 0]
                gf.append(g[2:2 + ft])
                gl.append(g[2 + ft:len(pt) - 20])
                if captured_r:
                    rg = captured_r[0].view(1, -1, model.mem.retro_h, 1).mean(-2)[0, :len(pt), 0]
                    rf.append(rg[2:2 + ft])
                    rl.append(rg[2 + ft:len(pt) - 20])
            mf = torch.cat(gf).mean().item()
            ml = torch.cat(gl).mean().item()
            entry = {"g_fact": mf, "g_fill": ml, "ratio": mf / max(ml, 1e-4)}
            if rf:
                rmf = torch.cat(rf).mean().item()
                rml = torch.cat(rl).mean().item()
                entry.update({"rg_fact": rmf, "rg_fill": rml, "rg_ratio": rmf / max(rml, 1e-4)})
            out[fam] = entry
    finally:
        model.mem.record = orig_record
        if orig_retro is not None:
            model.mem.retro_record = orig_retro
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="model.pt path")
    ap.add_argument("--n", type=int, default=32, help="cases per family per length bucket")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", help="write full metrics JSON")
    ap.add_argument("--compare", help="baseline JSON to print deltas against")
    ap.add_argument("--long", action="store_true", help="also evaluate extended OOW buckets (oow_2048, oow_4096, oow_8192); default OOW_AVG unchanged")
    ap.add_argument("--ctx32k", action="store_true", help="also evaluate 16k and 32k OOW buckets (oow_16384, oow_32768; implies --long)")
    ap.add_argument("--closed-loop", action="store_true", help="also evaluate closed-loop generation (allowing <think>...<end>) on OOW buckets")
    a = ap.parse_args()
    if a.ctx32k:
        a.long = True

    t0 = time.time()
    m = load(a.ckpt, a.device).eval()
    data, multi_q = build_cases(m.tok, a.n, long_ctx=a.long, ctx32k=a.ctx32k)
    res = {"ckpt": str(a.ckpt), "n": a.n, "chunk": m.c.chunk, "buckets": {}, "multi_q": {}, "gates": {}}

    long_bks = (("oow_2048", "oow_4096", "oow_8192") if a.long else ()) + (("oow_16384", "oow_32768") if a.ctx32k else ())
    bk_order = ("in_chunk", "cross_512", "oow_650", "oow_1050") + long_bks
    for bk in bk_order:
        res["buckets"][bk] = {}
        ov_list = (True, False) if bk in ("oow_650", "oow_1050") else (True,)
        bs = (
            16 if bk in ("in_chunk", "cross_512", "oow_650", "oow_1050") else
            8 if bk == "oow_2048" else
            4 if bk == "oow_4096" else
            2 if bk == "oow_8192" else 1
        )
        for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
            res["buckets"][bk][fam] = {}
            for ov in ov_list:
                key = "ov_on" if ov else "ov_off"
                if fam == "story_mc":
                    res["buckets"][bk][fam][key] = score_mc(m, a.device, data[bk][fam], overlay=ov, batch_size=bs)
                else:
                    res["buckets"][bk][fam][key] = score_exact(m, a.device, data[bk][fam], overlay=ov, batch_size=bs)

    res["multi_q"]["ov_on"] = score_multi_q(m, a.device, multi_q, overlay=True)
    res["multi_q"]["ov_off"] = score_multi_q(m, a.device, multi_q, overlay=False)
    res["gates"] = measure_write_gates(m, a.device, data)

    # Compute summary aggregates (using mc_sum for story_mc and exact for others, plus pure exact avg)
    def bk_score(bk, key="ov_on", use_mc=True):
        vals = []
        for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
            d = res["buckets"][bk][fam][key]
            vals.append(d["mc_sum"] if (use_mc and fam == "story_mc") else d["exact"])
        return sum(vals) / len(vals)

    def bk_gnll(bk, key="ov_on"):
        return sum(res["buckets"][bk][fam][key]["gnll"] for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose")) / 5.0

    oow650_on = bk_score("oow_650", "ov_on")
    oow650_off = bk_score("oow_650", "ov_off")
    oow1050_on = bk_score("oow_1050", "ov_on")
    oow1050_off = bk_score("oow_1050", "ov_off")
    oow_all_on = (oow650_on * 5 + oow1050_on * 5 + res["multi_q"]["ov_on"]["avg"]) / 11.0
    oow_all_off = (oow650_off * 5 + oow1050_off * 5 + res["multi_q"]["ov_off"]["avg"]) / 11.0

    res["summary"] = {
        "in_chunk": bk_score("in_chunk"),
        "cross_512": bk_score("cross_512"),
        "oow_650": oow650_on,
        "oow_650_off": oow650_off,
        "oow_1050": oow1050_on,
        "oow_1050_off": oow1050_off,
        "multi_q": res["multi_q"]["ov_on"]["avg"],
        "multi_q_off": res["multi_q"]["ov_off"]["avg"],
        "oow_avg": oow_all_on,
        "oow_dm_gain": oow_all_on - oow_all_off,
        "oow_650_gnll": bk_gnll("oow_650", "ov_on"),
        "oow_650_gnll_off": bk_gnll("oow_650", "ov_off"),
        "oow_1050_gnll": bk_gnll("oow_1050", "ov_on"),
        "oow_1050_gnll_off": bk_gnll("oow_1050", "ov_off"),
        "g_fact_mean": sum(v["g_fact"] for v in res["gates"].values()) / len(res["gates"]),
        "g_fill_mean": sum(v["g_fill"] for v in res["gates"].values()) / len(res["gates"]),
        **({
            "rg_fact_mean": sum(v["rg_fact"] for v in res["gates"].values()) / len(res["gates"]),
            "rg_fill_mean": sum(v["rg_fill"] for v in res["gates"].values()) / len(res["gates"]),
        } if "rg_fact" in next(iter(res["gates"].values())) else {}),
        **({
            "lex_eta0": float(m.lex_ent.eta0.item()),
            "lex_eta1": float(m.lex_ent.eta1.item()),
            "lex_gain0": float(m.lex_ent.eta_min + (2.0 - m.lex_ent.eta_min) * torch.sigmoid(m.lex_ent.eta0).item()),
            "lex_gain1": float(m.lex_ent.eta_min + (2.0 - m.lex_ent.eta_min) * torch.sigmoid(m.lex_ent.eta1).item()),
        } if getattr(m.c, "lex_ent", 0) else {}),
    }

    base = json.loads(Path(a.compare).read_text()) if a.compare else None
    def _d(k, val, fmt="+.1f"):
        if not base or k not in base.get("summary", {}):
            return ""
        return f" ({val - base['summary'][k]:{fmt}})"

    print(f"=== OOW PROBE ({a.ckpt}, chunk={m.c.chunk}, n={a.n}, {time.time() - t0:.1f}s on {a.device}) ===")
    s = res["summary"]
    print(f"SUMMARY: in_chunk={s['in_chunk']:.1f}%{_d('in_chunk', s['in_chunk'])} | "
          f"cross_512={s['cross_512']:.1f}%{_d('cross_512', s['cross_512'])} | "
          f"oow_650={s['oow_650']:.1f}%{_d('oow_650', s['oow_650'])} (off {s['oow_650_off']:.1f}%) | "
          f"oow_1050={s['oow_1050']:.1f}%{_d('oow_1050', s['oow_1050'])} (off {s['oow_1050_off']:.1f}%) | "
          f"multi_q={s['multi_q']:.1f}%{_d('multi_q', s['multi_q'])} (off {s['multi_q_off']:.1f}%)")
    print(f"OOW_AVG={s['oow_avg']:.1f}%{_d('oow_avg', s['oow_avg'])} (dM_gain {s['oow_dm_gain']:+.1f}pt) | "
          f"oow_650 gNLL={s['oow_650_gnll']:.3f} (off {s['oow_650_gnll_off']:.3f}, dM {s['oow_650_gnll']-s['oow_650_gnll_off']:+.3f}) | "
          f"oow_1050 gNLL={s['oow_1050_gnll']:.3f} (off {s['oow_1050_gnll_off']:.3f}, dM {s['oow_1050_gnll']-s['oow_1050_gnll_off']:+.3f})")
    print(f"WRITE GATE g: fact={s['g_fact_mean']:.3f} vs fill={s['g_fill_mean']:.3f} (ratio {s['g_fact_mean']/max(s['g_fill_mean'],1e-4):.1f}x)"
          + (f" | RETRO g: fact={s['rg_fact_mean']:.3f} vs fill={s['rg_fill_mean']:.3f} (ratio {s['rg_fact_mean']/max(s['rg_fill_mean'],1e-4):.1f}x)" if "rg_fact_mean" in s else "")
          + (f" | LEX eta=({s['lex_eta0']:+.2f},{s['lex_eta1']:+.2f}) gain=({s['lex_gain0']:.2f},{s['lex_gain1']:.2f})" if "lex_eta0" in s else ""))
    print(f"\n{'family':14s} | {'in_chunk':>14s} | {'cross_512':>14s} | {'oow_650 (off)':>21s} | {'oow_1050 (off)':>21s} | {'g_fact/fill':>13s}")
    for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
        def fmt_cell(bk, ov=True):
            d = res["buckets"][bk][fam]["ov_on" if ov else "ov_off"]
            v = d["mc_sum"] if fam == "story_mc" else d["exact"]
            return f"{v:5.1f}%/{d['gnll']:.2f}"
        def fmt_oow(bk):
            on = res["buckets"][bk][fam]["ov_on"]
            off = res["buckets"][bk][fam]["ov_off"]
            von = on["mc_sum"] if fam == "story_mc" else on["exact"]
            voff = off["mc_sum"] if fam == "story_mc" else off["exact"]
            return f"{von:5.1f}/{on['gnll']:.2f} ({voff:4.1f}/{off['gnll']:.2f})"
        g = res["gates"][fam]
        print(f"{fam:14s} | {fmt_cell('in_chunk'):>14s} | {fmt_cell('cross_512'):>14s} | {fmt_oow('oow_650'):>21s} | {fmt_oow('oow_1050'):>21s} | {g['g_fact']:.3f}/{g['g_fill']:.3f}")
    mq_on, mq_off = res["multi_q"]["ov_on"], res["multi_q"]["ov_off"]
    print(f"{'multi_q(3t)':14s} | {'-':>14s} | {'-':>14s} | "
          f"avg {mq_on['avg']:5.1f}% [t1:{mq_on['t1']:.0f} t2:{mq_on['t2']:.0f} t3:{mq_on['t3']:.0f}, all3:{mq_on['all3']:.0f}%] "
          f"(off {mq_off['avg']:.1f}%, gNLL {mq_on['gnll']:.2f} vs {mq_off['gnll']:.2f})")
    if a.long:
        for lb in long_bks:
            res["summary"][lb] = bk_score(lb, "ov_on")
            res["summary"][f"{lb}_gnll"] = bk_gnll(lb, "ov_on")
        hdr = " | ".join(f"{lb}={res['summary'][lb]:.1f}%{_d(lb, res['summary'][lb])} ({res['summary'][f'{lb}_gnll']:.3f})" for lb in long_bks)
        print(f"\nLONG OOW: {hdr}")
        for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
            row = " | ".join(f"{lb}:{fmt_cell(lb):>12s}" for lb in long_bks)
            print(f"  {fam:14s} | {row}")

    if a.closed_loop:
        from slm.harness import MemFS, Stream, run as run_harness
        cl_bks = ("oow_650", "oow_1050") + (("oow_2048", "oow_8192") if a.long else ()) + (("oow_16384", "oow_32768") if a.ctx32k else ())
        res["closed_loop"] = {}
        print("\n=== CLOSED-LOOP OOW (allows <think>...<end>) ===")
        with torch.no_grad():
            for bk in cl_bks:
                res["closed_loop"][bk] = {}
                cells = []
                for fam in ("passage_fact", "story_mc", "world_state", "rules_fact", "kv_prose"):
                    cases = data[bk][fam]
                    streams = []
                    for it in cases:
                        s = Stream(MemFS(), tok=m.tok, max_gen=4608, max_think=4096)
                        s.user(it["prompt"])
                        streams.append(s)
                    st = m.init_state(len(streams), a.device)
                    run_harness(m, streams, st, overlay=True, thr=0.5, max_steps=40960 if a.ctx32k else 16384, align=True, compact=True)
                    ok = sum(int(m.tok.dec(s.answer, specials=False).strip() == it["answer"].strip()) for it, s in zip(cases, streams))
                    th_n = sum(int(bool(s.think_blocks)) for s in streams)
                    acc = 100.0 * ok / len(cases)
                    res["closed_loop"][bk][fam] = {"exact": acc, "think_pct": 100.0 * th_n / len(cases)}
                    cells.append(f"{fam[:5]}={acc:5.1f}%(th:{100*th_n/len(cases):2.0f}%)")
                avg_cl = sum(v["exact"] for v in res["closed_loop"][bk].values()) / 5.0
                res["closed_loop"][bk]["avg"] = avg_cl
                print(f"  {bk:8s} avg={avg_cl:5.1f}% | " + " | ".join(cells))

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
