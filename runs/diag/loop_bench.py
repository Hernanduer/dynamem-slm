"""Unified Loop-Reasoning Benchmark Suite (`loop_bench.py`).

Evaluates one or more SLM checkpoints across 7 fixed, deterministic axes of loop reasoning
so every architectural and objective change can be judged apples-to-apples against baselines:
  1. eval       : Core teacher-forced gated / 1-loop / every-loop accuracy, weak tasks
                  (sort, sub, mul, sum, str, var_if, order, evalto), and forced-loop drift.
  2. reach      : Depth generalization (reach=24, n=96): answer %, chain %, correct-only mean
                  passes, and L>=8 failure anatomy (early_stop, wrong_thought, point_err, hit_cap).
  3. tier3      : Compositional transfer on held-out word_math (1/2/3-step) & mem_math.
  4. l0_loop    : Unscripted (L=0, no scripted chain) iterative gain on sort, str, word_math,
                  recall_write, who: p0 vs p1 vs p7 vs gated CE and gated avg_p.
  5. open_text  : Coda-aware open-text deliberation across 8 mix5 held sources (squad2, boolq,
                  qasc, esnli, tinystories, simplestories, helen-textbook, cosmopedia):
                  1p / gated / 2p / 3p bpc, gated-1p delta, >1p%, easy deciles 0-2 avg_p.
  6. silent     : Thought-muted latent reasoning on FOCUS tasks (normal vs muted 1p/4p/8p/gated).
  7. outside    : Zero-shot TEST-ONLY (D105) multi-choice accuracy & gold-answer NLL (1p/gated/2p)
                  on ProofWriter (depth 0-5), bAbI, and MCTest (human stories).

Usage:
    cd WORKTREE && PYTHONPATH=. .venv/bin/python -B runs/diag/loop_bench.py CKPT [CKPT ...] \
        [--json OUT.json] [--compare BASE.json] [--dev cuda|cpu] [--no-outside]
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

import evaluate as E
import slm.tasks as T
from slm.data import as_tensor, fixed_convs, fixed_stories
from slm.layers import rope, wide
from slm.model import SLM, load
from slm.stories import Corpus
from slm.tok import ASST, BOS, EOT, LOAD, PAD, USER

_DFLT = Path(__file__).resolve().parent.parent.parent
ROOT = Path(os.environ.get("SLM_ROOT") or (_DFLT if (_DFLT / "data").exists() else "/home/lucas/agents/slm"))
HELD_JSON = ROOT / "data/mix/mix5-held.json"
BENCH_DIR = ROOT / "data/bench"
OPEN_SRCS = ("tinystories", "simplestories", "boolq", "esnli", "qasc", "squad2", "helen-textbook", "cosmopedia")
WEAK_TASKS = ("sort", "sub", "mul", "sum", "str", "var_if", "order", "evalto")
DRIFT_TASKS = ("concat", "copy", "recall_write")
SILENT_FOCUS = ("deref", "deref_multi", "chain", "chain_multi", "add", "sub", "mul", "if", "arith", "order", "str", "sort")
BANDS = ((1, 3), (4, 7), (8, 11), (12, 15), (16, 99))


def _band(L):
    return next(f"{lo}-{hi}" if hi < 99 else f"{lo}+" for lo, hi in BANDS if lo <= L <= hi)


@torch.no_grad()
def axis_eval(model, dev, n=64):
    """Axis 1: Core gated vs 1-loop vs every-loop + weak loop tasks + forced-loop drift."""
    c, tok = model.c, model.tok
    convs = fixed_convs(n, 1024, c.chunk, seed="loopbench-eval", tok=tok)
    data = as_tensor(convs, 1024, c.chunk)
    got = E.teacher_forced_many(model, data, [dict(), dict(thr=E.ONE_LOOP), dict(thr=E.ALL_LOOPS)])
    sc_g, loops_g = got[0]
    sc_1, _ = got[1]
    sc_all, _ = got[2]

    def task_acc(sc, name):
        r, n_t = 0, 0
        for (k, col), v in sc.items():
            if T.KINDS[k].split("/")[0] == name:
                if col == 0:
                    r += v
                else:
                    n_t += v
        return (100.0 * r / n_t) if n_t else None

    gr_g, gr_1, gr_all = E.grouped(sc_g), E.grouped(sc_1), E.grouped(sc_all)
    weak = {t: round(task_acc(sc_g, t), 1) for t in WEAK_TASKS if task_acc(sc_g, t) is not None}
    drift = {}
    for t in DRIFT_TASKS:
        ag, aa = task_acc(sc_g, t), task_acc(sc_all, t)
        if ag is not None and aa is not None:
            drift[t] = round(aa - ag, 1)
    return {
        "all": round(100.0 * gr_g["all"], 2),
        "logic": round(100.0 * gr_g["logic"], 2),
        "english": round(100.0 * gr_g["english"], 2),
        "tools": round(100.0 * gr_g["tools"], 2),
        "memory_far": round(100.0 * gr_g["memory/far"], 2),
        "one_loop": round(100.0 * gr_1["all"], 2),
        "every_loop": round(100.0 * gr_all["all"], 2),
        "loop_gain": round(100.0 * (gr_g["all"] - gr_1["all"]), 2),
        "loops_per_tok": round(float(loops_g), 3),
        "weak": weak,
        "drift_all_minus_gated": drift,
    }


@torch.no_grad()
def axis_reach(model, dev, n=96, reach=24):
    """Axis 2: Depth generalization (1-3..16+), correct-only passes, and L>=8 failure anatomy."""
    c, tok = model.c, model.tok
    T.REACH = reach
    convs = [T.conversation(random.Random(f"reach-test-{i}"), 1024, c.chunk, tok) for i in range(n)]
    T.REACH = T.STEPS
    conv, sheets, load_at = as_tensor(convs, 1024, c.chunk)
    out = Counter()
    err_cause = Counter()
    for s in range(0, len(convs), 16):
        part = conv[s:s + 16].to(dev).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        thoughts, points = T.unpack(part)
        sets = model.write_sets(sheets[s:s + 16].to(dev).long()) if sheets.shape[1] else None
        said, aimed, cnt = [], [], torch.zeros_like(idx)
        states, info = model(idx, sets=sets, load_at=load_at[s:s + 16].to(dev).long() if sets is not None else None,
                             said=said, aimed=aimed, count=cnt, head=False)
        b_, t_ = (mask[:, 1:] > 0).nonzero().unbind(1)
        pred = torch.full_like(idx[:, 1:], -1)
        pred[b_, t_] = F.linear(states[b_, t_], info["table"]).argmax(-1)
        wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put((b_, t_), pred[b_, t_] != idx[b_, t_ + 1])

        gold, spot = (x[..., 1:].permute(1, 0, 3, 2) for x in (thoughts, points))
        did = [torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1]]
        m_len = max(len(gold), len(did[0]))
        even = lambda x: torch.cat((x, x.new_full((m_len - len(x), *x.shape[1:]), -1)))
        miss = E.chain_misses(even(gold), even(spot), *map(even, did))

        wrong_c, miss_c, cnt_c, turn_c = wrong.cpu(), miss.cpu(), cnt.cpu(), turn.cpu()
        thoughts_c, points_c = thoughts.cpu(), points.cpu()
        said_t, aimed_t = torch.stack(said, 1).cpu(), torch.stack(aimed, 1).cpu()
        for b, cv in enumerate(convs[s:s + 16]):
            for j, t in enumerate(cv.turns, 1):
                L = max((len(ch) for ch in t.trace.values()), default=0)
                if not L:
                    continue
                mine = turn_c[b, 1:] == j
                bd = _band(L)
                ans_ok = not bool(wrong_c[b][mine].any())
                ch_ok = not bool(miss_c[b][mine].any())
                mine_idx = mine.nonzero()[:, 0].tolist()
                best_p = max(mine_idx, key=lambda p: int((thoughts_c[b, :, 0, p + 1] >= 0).sum().item()))
                p_run = int(cnt_c[b, best_p].item())
                out[bd, "n"] += 1
                out[bd, "ans"] += int(ans_ok)
                out[bd, "chain"] += int(ch_ok)
                if ans_ok:
                    out[bd, "ok_passes"] += p_run
                elif L >= 8:
                    first_t = first_pt = None
                    for r in range(min(L, said_t.shape[1])):
                        gs = [x.item() for x in thoughts_c[b, r, :, best_p + 1] if x.item() >= 0]
                        ps = [x.item() for x in said_t[b, r, best_p] if x.item() >= 0]
                        if gs != ps and first_t is None:
                            first_t = (r, gs, ps)
                        gp = [x.item() for x in points_c[b, r, :, best_p + 1]]
                        pp = [x.item() for x in aimed_t[b, r, best_p]]
                        if gp[0] >= 0 and gp != pp and first_pt is None:
                            first_pt = (r, gp, pp)
                    if p_run >= c.top:
                        err_cause["hit_cap"] += 1
                    elif first_pt is not None and (first_t is None or first_pt[0] < first_t[0]):
                        err_cause["point_err"] += 1
                    elif first_t is not None and not first_t[2] and p_run <= L:
                        err_cause["early_stop"] += 1
                    elif first_t is not None:
                        err_cause["wrong_thought"] += 1
                    elif p_run <= L:
                        err_cause["early_stop"] += 1
                    else:
                        err_cause["final_ans_err"] += 1
    bands = {}
    for lo, hi in BANDS:
        bd = _band(lo)
        cnt_b = out[bd, "n"]
        if cnt_b:
            ok_n = out[bd, "ans"]
            bands[bd] = {
                "n": cnt_b,
                "ans": round(100.0 * ok_n / cnt_b, 1),
                "chain": round(100.0 * out[bd, "chain"] / cnt_b, 1),
                "ok_p": round(out[bd, "ok_passes"] / max(ok_n, 1), 2),
            }
    return {"bands": bands, "err_L8": dict(err_cause)}


@torch.no_grad()
def axis_tier3(model, dev, n=64):
    """Axis 3: Held-out word_math (1/2/3-step) and mem_math (overall/recalled/final)."""
    c, tok = model.c, model.tok
    T.SPLIT = "held"
    cum = T.boosted({**T.TRAIN, "word_math": 30, "mem_math": 40})
    convs = [T.conversation(random.Random(f"tier3-{i}"), 1024, c.chunk, tok, cum) for i in range(n)]
    T.SPLIT = "train"
    conv, sheets, load_at = as_tensor(convs, 1024, c.chunk)
    right, total, last_ok, expr_ok = Counter(), Counter(), Counter(), Counter()
    for s in range(0, len(conv), 16):
        part = conv[s:s + 16].to(dev).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        sets = model.write_sets(sheets[s:s + 16].to(dev).long(), 1) if sheets.shape[1] else None
        states, info = model(idx, sets=sets, load_at=load_at[s:s + 16].to(dev).long() if sets is not None else None, head=False)
        b_, t_ = (mask[:, 1:] > 0).nonzero().unbind(1)
        wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put(
            (b_, t_), F.linear(states[b_, t_], info["table"]).argmax(-1) != idx[b_, t_ + 1]).cpu()
        turn_c = turn.cpu()
        for b, cv in enumerate(convs[s:s + 16]):
            for j, t in enumerate(cv.turns, 1):
                name = T.task_name(t.tid)
                if name not in ("word_math", "mem_math"):
                    continue
                mine = (turn_c[b, 1:] == j).nonzero()[:, 0]
                ok = not bool(wrong[b, mine].any())
                total[name] += 1
                right[name] += int(ok)
                if name == "word_math":
                    steps = t.answer.count("=")
                    k = f"wm_{steps}step"
                    total[k] += 1
                    right[k] += int(ok)
                    tail = t.answer.rsplit("= ", 1)[-1]
                    tail_ids = tok.enc(tail)
                    pos = mine[-len(tail_ids) - 1:-1] if len(mine) > len(tail_ids) else mine
                    last_ok[name] += int(not bool(wrong[b, pos].any()))
                else:
                    sep = " = " if " = " in t.answer else ", "
                    left, tail = t.answer.rsplit(sep, 1)
                    ans_ids, tail_ids = tok.enc(t.answer), tok.enc(tail)
                    n_pre = len(tok.enc(left + sep))
                    pre_toks = next((p for p in (n_pre, n_pre - 1) if p >= 0 and ans_ids[p:p + len(tail_ids)] == tail_ids), n_pre)
                    ans_toks = len(t.toks) - t.start - 1
                    pos = mine[-ans_toks:]
                    expr_ok[name] += int(not bool(wrong[b, pos[:pre_toks]].any()))
                    last_ok[name] += int(not bool(wrong[b, pos[pre_toks:]].any()))
    pct = lambda num, den: round(100.0 * num / den, 1) if den else 0.0
    return {
        "wm_all": pct(right["word_math"], total["word_math"]),
        "wm_1step": pct(right["wm_1step"], total["wm_1step"]),
        "wm_2step": pct(right["wm_2step"], total["wm_2step"]),
        "wm_3step": pct(right["wm_3step"], total["wm_3step"]),
        "wm_last": pct(last_ok["word_math"], total["word_math"]),
        "mm_all": pct(right["mem_math"], total["mem_math"]),
        "mm_expr": pct(expr_ok["mem_math"], total["mem_math"]),
        "mm_last": pct(last_ok["mem_math"], total["mem_math"]),
    }


@torch.no_grad()
def axis_l0_loop(model, dev, n=24):
    """Axis 4: Unscripted (L=0, no scripted chain) iterative gain on sort, str, word_math, recall_write, who."""
    c, tok = model.c, model.tok
    T.SPLIT = "held"
    cum = T.boosted({**T.TRAIN, "word_math": 40, "sort": 25, "str": 25, "recall_write": 15})
    convs = [T.conversation(random.Random(f"l0-bench-{i}"), 1024, c.chunk, tok, cum) for i in range(n)]
    T.SPLIT = "train"
    conv, sheets, load_at = as_tensor(convs, 1024, c.chunk)
    table = model.table()
    acc = defaultdict(lambda: [[], [], [], [], []])  # p0, p1, p7, gated, passes
    for s in range(0, len(convs), 8):
        part = conv[s:s + 8].to(dev).long()
        idx, mask, tid, _ = part[:, :4].unbind(1)
        thoughts, _ = T.unpack(part)
        sets = model.write_sets(sheets[s:s + 8].to(dev).long(), 1) if sheets.shape[1] else None
        la = load_at[s:s + 8].to(dev).long() if sets is not None else None
        cis = rope(0, idx.shape[1], c.hd, dev)
        # Gated run
        cnt = torch.zeros_like(idx)
        st_g, _ = model(idx, sets=sets, load_at=la, thr=0.5, count=cnt, head=False)
        # All 8 passes forced
        old_cap = c.cap
        c.cap = c.max_loops
        out = model(idx, sets=sets, load_at=la, explore=torch.ones_like(idx, dtype=torch.bool), deep=True, cis=cis)
        c.cap = old_cap
        z = model.coda_passes(out[-1][0], out[-1][0][0], cis) if c.coda else out[0]
        tgt = idx[:, 1:]
        no_chain = (thoughts[:, :, 0, 1:] < 0).all(1)
        valid = (mask[:, 1:] > 0) & no_chain
        vb, vt = valid.nonzero(as_tuple=True)
        if not len(vb):
            continue
        ce_p0 = F.cross_entropy(wide(F.linear(z[0, vb, vt], table)), tgt[vb, vt], reduction="none").cpu()
        ce_p1 = F.cross_entropy(wide(F.linear(z[1, vb, vt], table)), tgt[vb, vt], reduction="none").cpu()
        ce_p7 = F.cross_entropy(wide(F.linear(z[-1, vb, vt], table)), tgt[vb, vt], reduction="none").cpu()
        ce_g = F.cross_entropy(wide(F.linear(st_g[vb, vt], table)), tgt[vb, vt], reduction="none").cpu()
        ps_g = cnt[vb, vt].float().cpu()
        for i_k, ti in enumerate(tid[vb, vt + 1].cpu().tolist()):
            name = T.task_name(ti).split("/")[0]
            if name in ("sort", "str", "word_math", "recall_write", "who"):
                for j, vec in enumerate((ce_p0, ce_p1, ce_p7, ce_g, ps_g)):
                    acc[name][j].append(vec[i_k].item())
    out = {}
    for name in ("sort", "str", "word_math", "recall_write", "who"):
        if acc[name][0]:
            m0, m1, m7, mg, mp = [sum(v) / len(v) for v in acc[name]]
            out[name] = {"n": len(acc[name][0]), "p0": round(m0, 3), "p1": round(m1, 3), "p7": round(m7, 3),
                         "gated": round(mg, 3), "g_minus_p0": round(mg - m0, 4), "avg_p": round(mp, 3)}
    return out


def _auroc(scores, labels):
    """Exact AUROC of `scores` predicting binary `labels` (1D tensors)."""
    pos = labels.bool()
    n_pos = int(pos.sum().item())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(labels) + 1, dtype=torch.float64)
    return round(((ranks[pos].sum().item() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)), 4)


def _budget_gain(ce0, ce1, lg0, chars, frac=0.10):
    """BPC delta (gated_at_budget - 1p) if we open the top `frac` tokens by lowest stop logit lg0,
    plus the oracle BPC delta if we opened the top `frac` tokens by largest (ce0 - ce1)."""
    k = max(1, int(len(ce0) * frac))
    top_g = (-lg0).topk(k).indices
    top_o = (ce0 - ce1).topk(k).indices
    scale = chars * math.log(2)
    g_delta = (ce1[top_g] - ce0[top_g]).sum().item() / scale
    o_delta = (ce1[top_o] - ce0[top_o]).sum().item() / scale
    return round(g_delta, 4), round(o_delta, 4)


@torch.no_grad()
def axis_open_text(model, dev, rows=32):
    """Axis 5: Coda-aware open-text deliberation & gate calibration across 8 mix5 sources."""
    c, tok, table = model.c, model.tok, model.table()
    spec = json.loads(HELD_JSON.read_text())
    per_src = {}
    all_parts = [[] for _ in range(7)]
    tot_chars = 0
    for name in OPEN_SRCS:
        d = spec[name]
        f = (HELD_JSON.parent / d["file"]).resolve()
        (conv, _, _), chars = fixed_stories(Corpus(str(f), d["how"]), rows, 512, c.chunk, tok)
        idx_all, mask_all = conv[:, 0], conv[:, 1]
        ce0_l, ce1_l, ce2_l, ceg_l, ent0_l, p_l, lg0_l = [], [], [], [], [], [], []
        old_ml, old_cap = c.max_loops, c.cap
        for s in range(0, len(idx_all), 16):
            x_in = idx_all[s:s + 16].long().to(dev)
            m_in = mask_all[s:s + 16].to(dev)
            y = x_in[:, 1:]
            keep = (m_in[:, 1:] > 0) & (y != PAD)
            B, Tlen = x_in.shape
            cnt = torch.zeros_like(x_in)
            lg_g, _ = model(x_in, thr=0.5, count=cnt)
            ce_g = F.cross_entropy(wide(lg_g[:, :-1]).reshape(-1, lg_g.shape[-1]), y.reshape(-1), reduction="none").view(B, Tlen - 1)
            c.max_loops, c.cap = 3, 3
            cis = rope(0, Tlen, c.hd, dev)
            out = model(x_in, explore=torch.ones(B, Tlen, dtype=torch.bool, device=dev), deep=True, cis=cis)
            coda_h = model.coda_passes(out[-1][0], out[-1][0][0], cis) if c.coda else out[0][:3]
            c.max_loops, c.cap = old_ml, old_cap
            ces = []
            for r in range(3):
                lg = wide(F.linear(coda_h[r, :, :-1], table))
                ces.append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").view(B, Tlen - 1))
                if r == 0:
                    lp = F.log_softmax(lg, -1)
                    ent0 = -(lp.exp() * lp.clamp(min=-1e4)).sum(-1)
            kf = keep.reshape(-1)
            for lst, src in ((ce0_l, ces[0]), (ce1_l, ces[1]), (ce2_l, ces[2]), (ceg_l, ce_g),
                             (ent0_l, ent0), (p_l, cnt[:, :-1].float()), (lg0_l, wide(out[1][0, :, :-1]))):
                lst.append(src.reshape(-1)[kf].cpu())
        parts = [torch.cat(lst) for lst in (ce0_l, ce1_l, ce2_l, ceg_l, ent0_l, p_l, lg0_l)]
        bpc = lambda x: round(x.sum().item() / (chars * math.log(2)), 4)
        b10, o10 = _budget_gain(parts[0], parts[1], parts[6], chars, 0.10)
        per_src[name] = {
            "1p": bpc(parts[0]), "gated": bpc(parts[3]), "g_minus_1p": round(bpc(parts[3]) - bpc(parts[0]), 4),
            "2p": bpc(parts[1]), "3p": bpc(parts[2]),
            "avg_p": round(parts[5].mean().item(), 3), "gt1_pct": round(100.0 * (parts[5] > 1).float().mean().item(), 2),
            "auroc": _auroc(-parts[6], parts[1] < parts[0]),
            "b10_g": b10, "b10_oracle": o10,
        }
        for j in range(7):
            all_parts[j].append(parts[j])
        tot_chars += chars
    ce0, ce1, ce2, ceg, ent0, ps, lg0 = [torch.cat(p) for p in all_parts]
    bpc = lambda x: round(x.sum().item() / (tot_chars * math.log(2)), 4)
    order = ent0.argsort()
    n_tok = len(order)
    easy_p = ps[order[:3 * n_tok // 10]].mean().item()
    hard_p = ps[order[9 * n_tok // 10:]].mean().item()
    gt1 = ps > 1
    gt1_nats = round((ceg[gt1].mean() - ce0[gt1].mean()).item(), 4) if gt1.any() else 0.0
    b5, o5 = _budget_gain(ce0, ce1, lg0, tot_chars, 0.05)
    b10, o10 = _budget_gain(ce0, ce1, lg0, tot_chars, 0.10)
    return {
        "pooled": {
            "1p": bpc(ce0), "gated": bpc(ceg), "g_minus_1p": round(bpc(ceg) - bpc(ce0), 4),
            "2p": bpc(ce1), "3p": bpc(ce2),
            "avg_p": round(ps.mean().item(), 3), "gt1_pct": round(100.0 * gt1.float().mean().item(), 2),
            "easy_dec02_p": round(easy_p, 4), "hard_dec9_p": round(hard_p, 4),
            "gt1_net_nats": gt1_nats, "gt1_count": int(gt1.sum().item()),
            "auroc": _auroc(-lg0, ce1 < ce0),
            "b5_g": b5, "b5_oracle": o5, "b10_g": b10, "b10_oracle": o10,
        },
        "key_sources": {k: per_src[k] for k in ("squad2", "boolq", "qasc", "esnli", "tinystories", "cosmopedia")},
    }


@torch.no_grad()
def axis_silent(model, dev, n=48):
    """Axis 6: Normal vs thought-muted (says.bias=-100) accuracy on FOCUS tasks."""
    c, tok = model.c, model.tok
    convs = fixed_convs(n, 1024, c.chunk, seed="loopbench-silent", tok=tok)
    conv, _, _ = as_tensor(convs, 1024, c.chunk)

    def run(mode, mute):
        old_ml, old_cap = c.max_loops, c.cap
        old_bias = model.says.bias.detach().clone() if (mute and hasattr(model, "says")) else None
        ok = tot = 0
        try:
            if mute and hasattr(model, "says"):
                model.says.bias.fill_(-100.0)
            thr = 0.0 if mode == "1p" else 0.5 if mode == "gated" else 1.0
            if mode.endswith("p") and mode != "1p":
                k = int(mode[:-1])
                c.max_loops, c.cap = k, max(k, old_cap)
            for s in range(0, len(conv), 16):
                part = conv[s:s + 16].to(dev).long()
                idx, mask = part[:, :2].unbind(1)
                states, info = model(idx, thr=thr, head=False)
                b_, t_ = (mask[:, 1:] > 0).nonzero().unbind(1)
                wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put(
                    (b_, t_), F.linear(states[b_, t_], info["table"]).argmax(-1) != idx[b_, t_ + 1]).cpu()
                mask_c = mask.cpu()
                for b in range(len(idx)):
                    pos = 1
                    for t in convs[s + b].turns:
                        span = slice(pos - 1, pos - 1 + len(t.toks))
                        pos += len(t.toks)
                        if T.task_name(t.tid) not in SILENT_FOCUS:
                            continue
                        mine = mask_c[b, 1:][span] > 0
                        tot += 1
                        ok += int(not wrong[b, span][mine].any().item())
        finally:
            c.max_loops, c.cap = old_ml, old_cap
            if old_bias is not None:
                model.says.bias.copy_(old_bias)
        return round(100.0 * ok / max(tot, 1), 1)

    return {
        "normal_gated": run("gated", False),
        "muted_1p": run("1p", True),
        "muted_gated": run("gated", True),
        "muted_4p": run("4p", True),
        "muted_8p": run("8p", True),
    }


@torch.no_grad()
def axis_outside(model, dev, n_per=120):
    """Axis 7 (TEST ONLY, D105): Zero-shot multi-choice accuracy & gold NLL (1p vs gated vs 2p)
    on ProofWriter (depth 0-5), bAbI, MCTest, StepGame (k01-k10), CLUTRR (hops02-10),
    plus exact TF match & gold NLL on Boxes (ops0-ops5+)."""
    c, tok, table = model.c, model.tok, model.table()
    res = {}
    mc_specs = (
        ("proofwriter", n_per),
        ("babi", n_per),
        ("mctest", n_per),
        ("stepgame", min(n_per, 100)),
        ("clutrr", min(n_per, 90)),
    )
    for name, cap_n in mc_specs:
        path = BENCH_DIR / name / "items.jsonl"
        if not path.exists():
            continue
        items = []
        with open(path) as f:
            for line in f:
                it = json.loads(line)
                if it.get("choices") and it.get("label") in it["choices"]:
                    items.append(it)
        if not items:
            continue
        # Stratified deterministic sample by group
        by_g = defaultdict(list)
        for it in items:
            by_g[it.get("group", "all")].append(it)
        sample = []
        groups = sorted(by_g)
        k_g = max(1, cap_n // len(groups))
        for g in groups:
            rng = random.Random(f"loopbench-{name}-{g}")
            pool = by_g[g]
            sample.extend(rng.sample(pool, min(k_g, len(pool))))
        sample = sample[:cap_n]

        # Build (prompt + choice) sequences for each item and score under 1p, gated, 2p
        seqs, meta = [], []  # meta: (item_i, is_gold, ans_start, ans_len)
        for i_it, it in enumerate(sample):
            p_toks = [BOS, USER] + tok.enc(it["prompt"]) + [ASST]
            if len(p_toks) > 900:
                continue
            gold_lbl = it["label"]
            for lbl, texts in it["choices"].items():
                a_toks = tok.enc(texts[0]) + [EOT]
                full = p_toks + a_toks
                if len(full) <= 1024:
                    seqs.append(full)
                    meta.append((i_it, lbl == gold_lbl, len(p_toks), len(a_toks)))
        if not seqs:
            continue

        # Score all sequences in chunks of 32 under 1p, gated, 2p (both mean-NLL and sum-NLL for multi-token choices)
        nll = {"1p": [], "gated": [], "2p": []}
        snll = {"1p": [], "gated": [], "2p": []}
        pass_sum = pass_tok = gt1_tok = 0
        for s in range(0, len(seqs), 32):
            sub = seqs[s:s + 32]
            sub_m = meta[s:s + 32]
            L = ((max(len(x) for x in sub) + c.chunk - 1) // c.chunk) * c.chunk
            idx = torch.full((len(sub), L), PAD, dtype=torch.long, device=dev)
            for b, seq in enumerate(sub):
                idx[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            for mode in ("1p", "gated", "2p"):
                old_ml, old_cap = c.max_loops, c.cap
                cnt = torch.zeros_like(idx) if mode == "gated" else None
                if mode == "1p":
                    st, _ = model(idx, thr=0.0, head=False)
                elif mode == "gated":
                    st, _ = model(idx, thr=0.5, count=cnt, head=False)
                else:
                    c.max_loops, c.cap = 2, 2
                    st, _ = model(idx, thr=1.0, head=False)
                    c.max_loops, c.cap = old_ml, old_cap
                for b, (_, is_gold, a0, al) in enumerate(sub_m):
                    # positions a0-1 .. a0+al-2 predict tokens a0 .. a0+al-1
                    pos = torch.arange(a0 - 1, a0 + al - 1, device=dev)
                    tgt = idx[b, a0:a0 + al]
                    lg = wide(F.linear(st[b, pos], table))
                    ces = F.cross_entropy(lg, tgt, reduction="none")
                    nll[mode].append(ces.mean().item())
                    snll[mode].append(ces.sum().item())
                    if mode == "gated" and is_gold:
                        ps = cnt[b, pos]
                        pass_sum += int(ps.sum().item())
                        pass_tok += len(pos)
                        gt1_tok += int((ps > 1).sum().item())
        by_item = defaultdict(list)
        for idx_s, (i_it, is_gold, _, _) in enumerate(meta):
            by_item[i_it].append((is_gold, nll["1p"][idx_s], nll["gated"][idx_s], nll["2p"][idx_s],
                                  snll["1p"][idx_s], snll["gated"][idx_s], snll["2p"][idx_s]))
        out_m = {"n": len(by_item)}
        for mi, mode in enumerate(("1p", "gated", "2p"), 1):
            acc = sum(1 for chs in by_item.values() if min(chs, key=lambda x: x[mi])[0]) / len(by_item)
            sacc = sum(1 for chs in by_item.values() if min(chs, key=lambda x: x[mi + 3])[0]) / len(by_item)
            gnll = sum(next(x[mi] for x in chs if x[0]) for chs in by_item.values()) / len(by_item)
            out_m[f"{mode}_mc"] = round(100.0 * acc, 1)
            out_m[f"{mode}_sum_mc"] = round(100.0 * sacc, 1)
            out_m[f"{mode}_nll"] = round(gnll, 3)
        out_m["avg_p"] = round(pass_sum / max(pass_tok, 1), 3)
        out_m["gt1_pct"] = round(100.0 * gt1_tok / max(pass_tok, 1), 2)
        res[name] = out_m

    # Boxes: open-set state tracking (ops0..ops5+) -> TF exact match & gold NLL
    bpath = BENCH_DIR / "boxes" / "items.jsonl"
    if bpath.exists():
        by_g = defaultdict(list)
        with open(bpath) as f:
            for line in f:
                it = json.loads(line)
                if it.get("answer"):
                    by_g[it.get("group", "all")].append(it)
        sample = []
        groups = sorted(by_g)
        k_g = max(1, n_per // len(groups))
        for g in groups:
            rng = random.Random(f"loopbench-boxes-{g}")
            pool = by_g[g]
            sample.extend(rng.sample(pool, min(k_g, len(pool))))
        sample = sample[:n_per]
        seqs, meta = [], []
        for it in sample:
            p_toks = [BOS, USER] + tok.enc(it["prompt"]) + [ASST]
            a_toks = tok.enc(it["answer"][0]) + [EOT]
            full = p_toks + a_toks
            if len(full) <= 1024:
                seqs.append(full)
                meta.append((len(p_toks), len(a_toks)))
        if seqs:
            nll = {"1p": [], "gated": [], "2p": []}
            ex = {"1p": [], "gated": [], "2p": []}
            pass_sum = pass_tok = gt1_tok = 0
            for s in range(0, len(seqs), 32):
                sub = seqs[s:s + 32]
                sub_m = meta[s:s + 32]
                L = ((max(len(x) for x in sub) + c.chunk - 1) // c.chunk) * c.chunk
                idx = torch.full((len(sub), L), PAD, dtype=torch.long, device=dev)
                for b, seq in enumerate(sub):
                    idx[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                for mode in ("1p", "gated", "2p"):
                    old_ml, old_cap = c.max_loops, c.cap
                    cnt = torch.zeros_like(idx) if mode == "gated" else None
                    if mode == "1p":
                        st, _ = model(idx, thr=0.0, head=False)
                    elif mode == "gated":
                        st, _ = model(idx, thr=0.5, count=cnt, head=False)
                    else:
                        c.max_loops, c.cap = 2, 2
                        st, _ = model(idx, thr=1.0, head=False)
                        c.max_loops, c.cap = old_ml, old_cap
                    for b, (a0, al) in enumerate(sub_m):
                        pos = torch.arange(a0 - 1, a0 + al - 1, device=dev)
                        tgt = idx[b, a0:a0 + al]
                        lg = wide(F.linear(st[b, pos], table))
                        nll[mode].append(F.cross_entropy(lg, tgt, reduction="mean").item())
                        ex[mode].append(int((lg.argmax(-1) == tgt).all().item()))
                        if mode == "gated":
                            ps = cnt[b, pos]
                            pass_sum += int(ps.sum().item())
                            pass_tok += len(pos)
                            gt1_tok += int((ps > 1).sum().item())
            out_b = {"n": len(seqs)}
            for mode in ("1p", "gated", "2p"):
                out_b[f"{mode}_mc"] = round(100.0 * sum(ex[mode]) / len(seqs), 1)
                out_b[f"{mode}_nll"] = round(sum(nll[mode]) / len(seqs), 3)
            out_b["avg_p"] = round(pass_sum / max(pass_tok, 1), 3)
            out_b["gt1_pct"] = round(100.0 * gt1_tok / max(pass_tok, 1), 2)
            res["boxes"] = out_b
    return res


@torch.no_grad()
def axis_decode(model, dev, B=16, prefill_len=128, gen_len=32, reps=3):
    """Axis 8: Real incremental `step()` decode latency (1p vs 4p vs gated) in ms/step."""
    c, tok = model.c, model.tok
    convs = fixed_convs(B, prefill_len + gen_len + 64, c.chunk, seed="loopbench-decode", tok=tok)
    conv, _, _ = as_tensor(convs, ((prefill_len + gen_len + c.chunk - 1) // c.chunk) * c.chunk, c.chunk)
    prompt = conv[:B, 0, :prefill_len].long().to(dev)
    nexts = conv[:B, 0, prefill_len:prefill_len + gen_len].long().to(dev)
    sync = torch.cuda.synchronize if str(dev).startswith("cuda") else (lambda: None)

    def bench_mode(thr, cap_override=None):
        old_ml, old_cap = c.max_loops, c.cap
        if cap_override is not None:
            c.max_loops, c.cap = cap_override, cap_override
        times, avg_ps = [], []
        try:
            for r in range(reps + 1):
                st = model.init_state(B, dev)
                taken = model.prefill(prompt, st)
                for i in range(taken, prefill_len):
                    model.step(prompt[:, i], st, thr=thr, head=False)
                p0_tok = float(st["tokens"].item()) if torch.is_tensor(st["tokens"]) else float(st["tokens"])
                p0_pas = float(st["passes"].item()) if torch.is_tensor(st["passes"]) else float(st["passes"])
                sync()
                t0 = time.perf_counter()
                for i in range(gen_len):
                    model.step(nexts[:, i], st, thr=thr)
                sync()
                dt = (time.perf_counter() - t0) * 1000.0 / gen_len
                if r > 0:
                    times.append(dt)
                    p1_tok = float(st["tokens"].item()) if torch.is_tensor(st["tokens"]) else float(st["tokens"])
                    p1_pas = float(st["passes"].item()) if torch.is_tensor(st["passes"]) else float(st["passes"])
                    avg_ps.append(max(p1_pas - p0_pas, 1.0) / max(p1_tok - p0_tok, 1.0))
        finally:
            c.max_loops, c.cap = old_ml, old_cap
        times.sort()
        return round(times[len(times) // 2], 3), round(sum(avg_ps) / len(avg_ps), 3)

    ms_1p, _ = bench_mode(0.0)
    ms_4p, _ = bench_mode(1.0, cap_override=4)
    ms_g, avg_p = bench_mode(0.5)
    return {"B": B, "ms_1p": ms_1p, "ms_4p": ms_4p, "ms_gated": ms_g, "gated_avg_p": avg_p}


def print_report(name, data, base=None):
    def fmt(val, bval=None, invert=False, suffix=""):
        s = f"{val}{suffix}"
        if bval is not None:
            d = val - bval
            sign = "+" if d >= 0 else ""
            s += f" ({sign}{d:.2f})" if isinstance(val, float) else f" ({sign}{d})"
        return s

    print(f"\n==================== LOOP BENCHMARK: {name} ({data['params']:,} base weights, {data['elapsed_s']:.1f}s) ====================")
    ev = data["eval"]
    bev = base["eval"] if base else {}
    print(f"  [1. EVAL] all {fmt(ev['all'], bev.get('all'), suffix='%')} | logic {fmt(ev['logic'], bev.get('logic'), suffix='%')} | "
          f"1-loop {fmt(ev['one_loop'], bev.get('one_loop'), suffix='%')} | every-loop {fmt(ev['every_loop'], bev.get('every_loop'), suffix='%')} | "
          f"mem/far {fmt(ev['memory_far'], bev.get('memory_far'), suffix='%')} | loops/tok {ev['loops_per_tok']}")
    print(f"            weak:  " + "  ".join(f"{k}={v}%" for k, v in ev["weak"].items()))
    print(f"            drift (8p-gated): " + "  ".join(f"{k}={v:+.1f}" for k, v in ev["drift_all_minus_gated"].items()))

    rc = data["reach"]
    brc = base["reach"]["bands"] if base else {}
    print("  [2. REACH=24] " + " | ".join(
        f"{bd}: {v['ans']}%/{v['chain']}% ({v['ok_p']}p)" + (f" [{v['ans'] - brc[bd]['ans']:+.1f}]" if bd in brc else "")
        for bd, v in rc["bands"].items()))
    print(f"            L>=8 errors: {rc['err_L8']}")

    t3 = data["tier3"]
    bt3 = base["tier3"] if base else {}
    print(f"  [3. TIER3] word_math {fmt(t3['wm_all'], bt3.get('wm_all'), suffix='%')} "
          f"(1s={t3['wm_1step']}% 2s={t3['wm_2step']}% 3s={fmt(t3['wm_3step'], bt3.get('wm_3step'), suffix='%')} last={t3['wm_last']}%) | "
          f"mem_math {fmt(t3['mm_all'], bt3.get('mm_all'), suffix='%')} (expr={t3['mm_expr']}% last={t3['mm_last']}%)")

    l0 = data["l0_loop"]
    print("  [4. L=0 LOOP] " + " | ".join(
        f"{k}: p0={v['p0']} p1={v['p1']} p7={v['p7']} g={v['gated']} ({v['g_minus_p0']:+.4f}, {v['avg_p']}p)"
        for k, v in l0.items()))

    ot = data["open_text"]
    po = ot["pooled"]
    bpo = base["open_text"]["pooled"] if base else {}
    print(f"  [5. OPEN TEXT] POOLED 1p={po['1p']} gated={po['gated']} (g-1p={po['g_minus_1p']:+.4f}) 2p={po['2p']} 3p={po['3p']} | "
          f">1p={po['gt1_pct']}% ({po['gt1_count']} tok, net {po['gt1_net_nats']:+.4f} nats) | dec0-2={po['easy_dec02_p']}p dec9={po['hard_dec9_p']}p")
    if "auroc" in po:
        print(f"            selectivity: AUROC={po['auroc']:.4f} | @5% budget {po['b5_g']:+.4f} (oracle {po['b5_oracle']:+.4f}) | "
              f"@10% budget {po['b10_g']:+.4f} (oracle {po['b10_oracle']:+.4f})")
    ks = ot["key_sources"]
    print("            key: " + " | ".join(
        f"{k} 1p={v['1p']} g={v['gated']} ({v['g_minus_1p']:+.4f}) 2p={v['2p']} >1p={v['gt1_pct']}%"
        + (f" auc={v['auroc']:.2f}" if "auroc" in v else "")
        for k, v in ks.items()))

    si = data["silent"]
    bsi = base["silent"] if base else {}
    print(f"  [6. SILENT] normal={si['normal_gated']}% | muted: 1p={si['muted_1p']}% gated={fmt(si['muted_gated'], bsi.get('muted_gated'), suffix='%')} "
          f"4p={si['muted_4p']}% 8p={si['muted_8p']}%")

    if data.get("outside"):
        print("  [7. OUTSIDE (TEST ONLY, D105)] " + " | ".join(
            f"{k}(n={v['n']}): MC 1p={v['1p_mc']}% g={v['gated_mc']}%"
            + (f"(s={v['gated_sum_mc']}%)" if "gated_sum_mc" in v else "")
            + f" 2p={v['2p_mc']}% | NLL 1p={v['1p_nll']} g={v['gated_nll']} 2p={v['2p_nll']} ({v['avg_p']}p)"
            for k, v in data["outside"].items()))

    if data.get("decode"):
        dc = data["decode"]
        bdc = base.get("decode", {}) if base else {}
        print(f"  [8. DECODE (B={dc['B']})] 1p={fmt(dc['ms_1p'], bdc.get('ms_1p'), suffix='ms')} | "
              f"4p={fmt(dc['ms_4p'], bdc.get('ms_4p'), suffix='ms')} | "
              f"gated={fmt(dc['ms_gated'], bdc.get('ms_gated'), suffix='ms')} ({dc['gated_avg_p']}p)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", help="write full benchmark JSON here")
    ap.add_argument("--compare", help="baseline JSON to diff against")
    ap.add_argument("--no-outside", action="store_true")
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()
    if a.dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    base_data = None
    if a.compare:
        loaded = json.loads(Path(a.compare).read_text())
        base_data = loaded[next(iter(loaded))] if isinstance(loaded, dict) and "eval" not in loaded else loaded
    all_res = {}
    for ckpt in a.ckpts:
        t0 = time.time()
        m = load(ckpt, a.dev).eval()
        label = "/".join(Path(ckpt).parts[-2:])
        out = {
            "ckpt": ckpt,
            "params": m.n_params(),
            "cfg": {k: getattr(m.c, k) for k in ("anchor", "lanes", "halt_best", "halt_delta", "step_gate",
                                                 "attn_gate", "loop_mid_kv", "v_res", "pre_canon", "explore_mode",
                                                 "ponder_calm", "explore_ent", "explore_rand", "calm_later", "step_drop", "whole_drop", "self_feed", "silent_on")
                    if hasattr(m.c, k)},
            "eval": axis_eval(m, a.dev),
            "reach": axis_reach(m, a.dev),
            "tier3": axis_tier3(m, a.dev),
            "l0_loop": axis_l0_loop(m, a.dev),
            "open_text": axis_open_text(m, a.dev),
            "silent": axis_silent(m, a.dev),
            "outside": {} if a.no_outside else axis_outside(m, a.dev),
            "decode": {} if a.no_decode else axis_decode(m, a.dev),
            "elapsed_s": round(time.time() - t0, 1),
        }
        all_res[label] = out
        print_report(label, out, base_data)
        del m
        if a.dev == "cuda":
            torch.cuda.empty_cache()
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(all_res, indent=2))
        print(f"\nSaved benchmark JSON -> {a.json}")


if __name__ == "__main__":
    main()
