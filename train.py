"""Train the model on freshly generated conversations.

    python train.py --out runs/v23                                   # a new model, the whole recipe
    python train.py --out runs/v23 --stop-at 14000                   # ... its first stage (14,000 steps)
    python train.py --out runs/v23 --resume runs/v23/model.pt --start-step 14000     # ... carried on as if it had not stopped
    python train.py --out runs/x --resume runs/v23/model.pt --steps 2000   # a fine-tune: the second stage
    python train.py --out runs/x --cap 0                             # eight passes and no more, one stage (the recipe until 17 November)

With no options a run is the recipe of 17 November: the word list and the stories of this
folder, 26,000 steps (D164), the task mix of `slm.tasks` (its training weights, no boosts), adapted after
every evaluation, and two stages: until step 14,000 the small problems of chains of up to 7 steps,
on which the loop is learned, then chains as long as a question has room for (24 steps),
under a cap of 100 passes that is a backstop and not a length (the user, 17 November). From
19 November the first stage keeps a chain of its small problems whole up to 24 passes (`--flex`),
where until then a chain of more than 7 steps was cut, drawn again or left out.
What a model is made of (how it thinks, points and reads words) is not an
option: a new model gets all of it, and a checkpoint from before gets the parts it lacks,
starting at nothing. From 18 November a new model has two blocks before the loop, the four
savings, the read inside a chunk and normed attention (`BASE`): 1,004,127 base weights with
the word list. From 19 November a word's row is a learned idea and a name tag made from its
spelling, and training swaps words for fresh ones (`TABLE`, `SWAP`): 1,013,855 base weights.
From 20 November a position whose next token is given runs one pass, and at a later pass a token
reads the memory only where a gate of its own opens (`BASE`: E1, E2): 1,014,024 base weights.
From the user's design of 20 November (D143) a new model is 192 wide, with squared ReLUs and a block
added after the loop (`BASE`): 1,400,104 base weights; every run trains its hidden matrices with Muon
(`MUON`), the learning rate flat at 2e-3 in both stages and falling over the last 20% of the second (`wsd`).
From 21 November (D164, D165) the schedule is 14,000 steps of the first stage, with p_seq's curriculum laid over them
(`curriculum`), 12,000 of the second, and the rate's fall over the last 4,000, in a line to 0.05 of it; and a run
stopped at any step and carried on with --start-step is given the batches, the mix and the random draws of the run
that did not stop (the batches are drawn by their steps, `slm.data.Batches`; optim.pt keeps the rest).
"""
import argparse
import json
import math
import os
if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import re
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, DEFAULT_NS_STEPS, EPS, _adjust_lr
from torch.optim.optimizer import _to_scalar

from collections import Counter

from evaluate import ALL_LOOPS, ONE_LOOP, by_name, grouped, teacher_forced, teacher_forced_many, text_loss
from slm.data import Scan, as_tensor, fixed_convs, fixed_convs_mix, fixed_sheets, fixed_stories, loader
from slm.model import HEAD, SLM, Config, grow, load, save
from slm.stories import Corpus, WikiSheets, pairs as story_pairs
from slm.swap import draw, standing
import slm.memory as memory
import slm.tasks as tasks
from slm.tasks import KINDS, OVERLAY_ONLY, SHEET_MODES, SLOTS, STEPS, TASKS, TRAIN, V2_NAMES, boosted, unpack
from slm.tok import END, LOAD, PAD, SYMBOLS, THINK, VOCAB, Vocab


def oow_loss_weights(conv, hard, ctx_weight, chunk, oow_weight, oow_ctx_norm, story_tid):
    """Compute v13b `(hard, ctx_w)` for long/strictly-OOW task turns while leaving story batches (`tid == story_tid`)
    100% untouched (both `hard` and `ctx_w` stay bit-exact to base training on open text)."""
    ctx_w = ctx_weight
    if oow_weight <= 0.0 and not oow_ctx_norm:
        return hard, ctx_w
    tid = conv[:, 2].long()
    turn_id = conv[:, 3].long()
    is_task = (turn_id > 0) & (tid != story_tid)
    pos_idx = torch.arange(turn_id.shape[1], device=turn_id.device)[None, :].expand_as(turn_id)
    new_t = F.pad(turn_id[:, 1:] != turn_id[:, :-1], (1, 0), value=True)
    my_start = torch.where(new_t, pos_idx, 0).cummax(1).values
    if oow_weight > 0.0:
        pred_base = (((pos_idx - 1).clamp(min=0) // chunk) - 1).clamp(min=0) * chunk
        # First prompt token sits at `my_start + 1` (after `<user>`), matching `pos + 1 < base` in `slm.tasks`
        oow_long = is_task & ((my_start + 1) < pred_base)
        # Also boost short follow-up turns immediately following an OOW long turn (same task id, <=180 tok after OOW turn end)
        last_oow_pos = torch.where(oow_long, pos_idx, -10000).cummax(1).values
        last_oow_tid = tid.gather(1, last_oow_pos.clamp(min=0))
        oow_fu = is_task & (pos_idx - last_oow_pos <= 180) & (tid == last_oow_tid) & (my_start >= last_oow_pos)
        oow_turn = oow_long | oow_fu
        hard = torch.where(oow_turn, hard.clamp(min=oow_weight), hard)
    if oow_ctx_norm:
        # Normalize read-only prompt LM weight on long task turns (>128 tok) so a 700-tok OOW prompt
        # gets the same ~12.8 total prompt LM weight as a 128-tok prompt (0 open-text drift, stronger OOW ratio)
        T_len = turn_id.shape[1]
        end_t = F.pad(turn_id[:, :-1] != turn_id[:, 1:], (0, 1), value=True)
        my_end = (T_len - 1) - torch.where(end_t, (T_len - 1) - pos_idx, 0).flip(1).cummax(1).values.flip(1)
        t_len = (my_end - my_start + 1).clamp(min=1).float()
        ctx_w = ctx_weight * torch.where(is_task & (t_len > 128.0), 128.0 / t_len, 1.0)
    return hard, ctx_w


# Tasks excluded from teacher-forced `--adapt` error scaling (stay at clean 1.0x multiplier, subject to
# `s2_min` floors): phrasing-variable ack tasks (`chat_mem`, `think`, `remember`), `w.training`-only
# `<think>` tasks (`word_math`, `mem_math`, `div`, Tier-4) whose frozen `w.training=False` eval strips `<think>`,
# and OOW English core (`passage`, `who`, `color`, `where`) whose 99.7% in-window eval would otherwise crush
# strictly-OOW 4k..32k training down to 0.30x!
ADAPT_EXCLUDE = frozenset({
    "chat_mem", "think", "remember",
    "word_math", "mem_math", "div",
    "passage", "who", "color", "where",
    "rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick",
})
_EVW0_ADAPT_NAMES = frozenset(name for name, _, w in TASKS if w == 0 and name not in ADAPT_EXCLUDE)


def _adapt_extra_cum(weights):
    """Cumulative weights for evaluating verifiable `EvW == 0` tasks (Tier-4, word/mem math, Tasks v2 CoT)
    that legacy `held_out` (`CUM`) does not draw. Returns None if no such tasks have positive weight."""
    wmap = {}
    has_any = False
    for name, _, evw in TASKS:
        if evw == 0 and name not in ADAPT_EXCLUDE and weights.get(name, 0) > 0:
            wmap[name] = max(1, int(weights[name]))
            has_any = True
        else:
            wmap[name] = 0
    if not has_any:
        return None
    if wmap.get("mem_math", 0) > 0:
        wmap["remember"] = max(wmap["mem_math"] * 2, 12)  # supply remembered facts so mem_math turns fire
    return boosted(wmap)


def _merge_adapt_score(base_score, extra_score):
    """Merge verifiable `EvW == 0` scores from `extra_score` into `base_score` without touching legacy `EvW > 0`
    counts or phrasing-variable `ADAPT_EXCLUDE` tasks (`chat_mem`, `think`)."""
    out = Counter(base_score)
    if not extra_score:
        return out
    for (tid, col), cnt in extra_score.items():
        nm = KINDS[tid].split("/")[0]
        if nm in _EVW0_ADAPT_NAMES:
            out[tid, col] += cnt
    return out


def remix(score, before=None, lo=0.3, hi=5.0, base_weights=None):
    """How to shift the task mix after an evaluation. -> (each task's error rate, each task's
    weight multiplier): its error over the mean error of the mix, within [lo, hi].

    Tasks the model has are shown a third as often and the ones it gets wrong up to five times
    as often, which is where the examples do something. While everything is still wrong the
    multipliers are all near one. `before`: the error rates from the last evaluation; the new
    ones are averaged with them, because a small task has only a hundred held-out turns.
    Any task absent from `score` (`n == 0`: e.g. `chat_mem`, `think`, or `EvW=0` tasks when not
    supplied) keeps multiplier 1.0 so random phrasing variance cannot hijack `--adapt-max`.
    When `base_weights` is provided, the mean error is weighted by the active training mix over
    all scored tasks (`(n > 0) & (weight > 0)`); otherwise it uses legacy `TASKS` EvW weights."""
    right, n = torch.zeros(len(TASKS), dtype=torch.float64), torch.zeros(len(TASKS), dtype=torch.float64)
    names = [t[0] for t in TASKS]
    for (kind, col), count in score.items():
        base_nm = KINDS[kind].split("/")[0]
        if base_nm in names and base_nm not in ADAPT_EXCLUDE:  # "recall/far" counts under "recall"; exclude phrasing-variable ack tasks
            (n if col else right)[names.index(base_nm)] += count
    errors = 1 - right / n.clamp(min=1)
    if before is not None:
        errors = (errors + before) / 2
    if base_weights is not None:
        weight = torch.as_tensor(base_weights, dtype=torch.float64, device="cpu")
    else:
        weight = torch.tensor([float(t[2]) for t in TASKS], dtype=torch.float64)
    w_act = torch.where((n > 0) & (weight > 0), weight, 0.0)
    mean = (errors * w_act).sum() / w_act.sum().clamp(min=1e-9)
    return errors, torch.where(n > 0, ((errors + 0.01) / (mean + 0.01)).clamp(lo, hi), 1.0)


def task_weighted_err(score, base_weights):
    """Single-eval weighted mean error rate in `[0, 1]` across active scored tasks (no EMA; used by `remix_streams`)."""
    right, n = torch.zeros(len(TASKS), dtype=torch.float64), torch.zeros(len(TASKS), dtype=torch.float64)
    names = [t[0] for t in TASKS]
    for (kind, col), count in score.items():
        base_nm = KINDS[kind].split("/")[0]
        if base_nm in names and base_nm not in ADAPT_EXCLUDE:
            (n if col else right)[names.index(base_nm)] += count
    errs = 1.0 - right / n.clamp(min=1)
    weight = torch.as_tensor(base_weights, dtype=torch.float64, device="cpu")
    w_act = torch.where((n > 0) & (weight > 0), weight, 0.0)
    if float(w_act.sum().item()) <= 0.0:
        return 0.0
    return float(((errs * w_act).sum() / w_act.sum()).item())


def score_sheets(model, held_sheets):
    """Score fixed per-mode sheet eval batches -> `{mode: (right, total)}` using teacher-forced answer accuracy
    (`after_think=True` so `<think>` modes like `dm_compute`/`hop2`/`wiki_grounded` are graded on their final answer,
    not free-form rationale phrasing; non-`<think>` modes are identical)."""
    out = {}
    for mode, data_m in held_sheets.items():
        sc, _ = teacher_forced(model, data_m, chains=False, after_think=True)
        right = sum(v for (_, col), v in sc.items() if col == 0)
        total = sum(v for (_, col), v in sc.items() if col == 1)
        out[mode] = (int(right), int(total))
    return out


def remix_sheet(mode_scores, base_weights, before=None, lo=0.4, hi=3.0):
    """Error-driven balancing across the `len(SHEET_MODES)` fact-sheet sub-modes.
    -> `(errors_t, mult_t, raw_mean_err)` where `raw_mean_err` is this eval's weighted sheet error in `[0, 1]`."""
    right = torch.zeros(len(SHEET_MODES), dtype=torch.float64)
    n = torch.zeros(len(SHEET_MODES), dtype=torch.float64)
    for i, nm in enumerate(SHEET_MODES):
        if nm in mode_scores:
            r_i, t_i = mode_scores[nm]
            right[i], n[i] = float(r_i), float(t_i)
    raw_errs = 1.0 - right / n.clamp(min=1)
    w = torch.as_tensor(base_weights, dtype=torch.float64, device="cpu")
    w_act = torch.where((n > 0) & (w > 0), w, 0.0)
    raw_mean = float(((raw_errs * w_act).sum() / w_act.sum()).item()) if float(w_act.sum().item()) > 0.0 else 0.0
    errors = raw_errs if before is None else (raw_errs + before) / 2.0
    mean = (errors * w_act).sum() / w_act.sum().clamp(min=1e-9)
    mult = torch.where((n > 0) & (w > 0), ((errors + 0.02) / (mean + 0.02)).clamp(lo, hi), 1.0)
    return errors, mult, raw_mean


def remix_streams(task_err, sheet_err, base_p, before_err=None, err_ref=0.20, task_floor=None, anneal=False):
    """Bounded dynamic stream balancer across `(p_story, p_sheet, p_task)` (`--adapt-streams`).
    Balances `task` vs `sheet` directly by their true `[0, 1]` error rates and flows surplus budget into `story`
    as both converge, while enforcing hard floors/ceilings so neither prose nor tasks/sheets can ever be starved.
    During LR anneal (`anneal=True`), task/sheet floors tighten (`>=38%` / `0.91x` task, `>=8%` / `0.70x` sheet)
    and story caps at `<=54%` / `1.18x` so low late-anneal task error cannot starve reasoning updates."""
    p_st0, p_sh0, p_tk0 = (float(x) for x in base_p)
    cur = torch.tensor([float(task_err), float(sheet_err)], dtype=torch.float64)
    ema = cur if before_err is None else (cur + torch.as_tensor(before_err, dtype=torch.float64)) / 2.0
    e_tk, e_sh = float(ema[0].item()), float(ema[1].item())

    if anneal:
        sh_lo = min(p_sh0, max(0.08, 0.70 * p_sh0)) if p_sh0 > 0.0 else 0.0
        sh_hi = max(p_sh0, min(0.22, 1.85 * p_sh0)) if p_sh0 > 0.0 else 0.0
        tk_lo_def = min(p_tk0, max(0.38, 0.91 * p_tk0)) if p_tk0 > 0.0 else 0.0
        st_lo = min(p_st0, max(0.36, 0.88 * p_st0)) if p_st0 > 0.0 else 0.0
        st_hi = max(p_st0, min(0.54, 1.18 * p_st0)) if p_st0 > 0.0 else 0.0
    else:
        sh_lo = min(p_sh0, max(0.06, 0.55 * p_sh0)) if p_sh0 > 0.0 else 0.0
        sh_hi = max(p_sh0, min(0.22, 1.85 * p_sh0)) if p_sh0 > 0.0 else 0.0
        tk_lo_def = min(p_tk0, max(0.24, 0.85 * p_tk0)) if p_tk0 > 0.0 else 0.0
        st_lo = min(p_st0, max(0.36, 0.88 * p_st0)) if p_st0 > 0.0 else 0.0
        st_hi = max(p_st0, min(0.60, 1.35 * p_st0)) if p_st0 > 0.0 else 0.0

    if p_tk0 > 0.0:
        tk_lo = min(p_tk0, max(0.0, float(task_floor))) if task_floor is not None else tk_lo_def
        tk_hi = max(p_tk0, min(0.56, 1.30 * p_tk0))
    else:
        tk_lo, tk_hi = 0.0, 0.0

    d_tk = max(0.55, min(1.35, (e_tk + 0.05) / (err_ref + 0.05)))
    d_sh = max(0.50, min(2.00, (e_sh + 0.05) / (err_ref + 0.05)))
    p_tk = max(tk_lo, min(tk_hi, p_tk0 * d_tk)) if p_tk0 > 0.0 else 0.0
    p_sh = max(sh_lo, min(sh_hi, p_sh0 * d_sh)) if p_sh0 > 0.0 else 0.0

    non_st = p_tk + p_sh
    max_non_st = 1.0 - st_lo
    min_non_st = 1.0 - st_hi
    if p_st0 > 0.0:
        if non_st > max_non_st and non_st > 0.0:
            # Trim proportionally above floors so story never drops below `st_lo`
            slack_tk = max(0.0, p_tk - tk_lo)
            slack_sh = max(0.0, p_sh - sh_lo)
            slack = slack_tk + slack_sh
            excess = non_st - max_non_st
            if slack > 1e-9:
                cut = min(1.0, excess / slack)
                p_tk -= cut * slack_tk
                p_sh -= cut * slack_sh
            else:
                s = max_non_st / non_st
                p_tk *= s
                p_sh *= s
        elif non_st < min_non_st:
            # Top up proportionally toward ceilings so story never exceeds `st_hi`
            room_tk = max(0.0, tk_hi - p_tk)
            room_sh = max(0.0, sh_hi - p_sh)
            room = room_tk + room_sh
            need = min_non_st - non_st
            if room > 1e-9:
                add = min(1.0, need / room)
                p_tk += add * room_tk
                p_sh += add * room_sh
        p_st = max(0.0, 1.0 - p_tk - p_sh)
    else:
        tot = p_tk + p_sh
        if tot > 0.0:
            p_tk, p_sh = p_tk / tot, p_sh / tot
        p_st = 0.0
    return ema, torch.tensor([p_st, p_sh, p_tk], dtype=torch.float64)


HERE = Path(__file__).resolve().parent
# What a new model is built with beside `Config`'s own values (the user, 18 November: "yes" to the two-block prelude and
# the four savings as the base). A second block before the loop; the memory's query 168 wide and no trained matrix beside
# the overlay; what follows a place worked out from its pointer key; and, where there is a word list, byte and protocol
# vectors as wide as the words' (`small_emb`, set where the model is built). With MLPs 408 wide (--mlp): 1,003,806 base
# weights against 945,294 for one block, MLPs of 504 and none of the savings. Measured from scratch on 17-18 November
# (README, "Two blocks before the loop, and four savings"): the savings alone cost the one-block model 3.8 points, the
# second block alone gains 1.1 at 1,071,966 weights, and both together score as the second block alone.
# `qk_norm` (the user, 18 November, 22:47, on a review's finding: "adopt the improvements as they come in"): attention's
# queries and keys, and the pointer's, are normed before they are scored, with a gain a unit; 321 weights, so 1,004,127.
# From scratch on the mixed text (12,000 + 2,000 steps, README "Two reviews of the model's cost"): 95.5 / 95.8 on the two
# test sets against 91.9 / 91.8, chains of 8-11 steps answered 95.6% against 83.8%, 6% slower in both stages.
# E1 and E2 (the user, 20 November: "go ahead and adopt E1 and E2 in"; docs/reviews/2026-11-19-cot-gemini.md): a position whose
# next token is given (the prompt, a tool's result) runs pass 0 alone, in training, scoring and chat (`fed_once`; no weights), and
# at a pass after the first a running token reads the memory only where its own gate opens (`mem_gate`, `SLM.reads`: 169 weights,
# so 1,014,024), the read's cost in the loss --read-cost. A checkpoint keeps its own (an older one has neither).
# The user's design of 20 November ("I want this to replace the entire design, so no flags or anything"; D143;
# docs/designs/2026-11-20-design-192.md): 192 wide, memory keys of 160, the squared ReLU in every block's MLP; two blocks
# before the loop (6 query heads over 2 of keys and values, 32 wide, MLPs of 384: --mlp), two looped (MLPs of 512) and one
# block of its own added after the loop (2 / 1 heads, MLP 384; `Config.coda`, gated): 1,400,104 base weights with the word list.
BASE = dict(n_pre=2, dk=160, after_spot=True, qk_norm=True, fed_once=True, mem_gate=True,
            d=192, relu2=True, loop_mlp=512, coda=1, coda_mlp=384, coda_n_head=2, coda_kv_heads=1)
# The split table and swap training (the user, 19 November, on exp-mxh-sf-g0: "Yeah we should keep a variant of this"; D109).
# A word's row is a learned idea of 48 numbers followed by a name tag of 32 made from its spelling (`slm.model.hash_id`), of a
# fixed length (`Config.id_scale`, the one place of its value); bytes and protocol rows are learned whole, 80 wide. In every
# training batch up to 64 words the batch shows before it asks for them stand in the table as fresh words: their own idea and
# a fresh random tag (`slm.swap`; a = 1). 1,013,855 base weights (+9,728: 16 more numbers a row through `word`, `word_in` and
# the byte and protocol rows). From scratch on the mixed text (docs/RESULTS.md, "The split table with the tag's length
# fixed"): a word never trained, given a known word's idea and its own tag, is written 89.6% of the time (the tree 12.5%), the
# model's own words 88.5%; the newer test set 0.2 to 0.6 lower over three runs, stories 0.008 bits a character worse.
# --id-dim 0 builds the table of before (one learned vector of 64 a word) and, with it, no swap training.
TABLE = dict(dw=80, id_dim=32)
SWAP = 64  # fresh rows a batch, with a split table
# Colab GPU runtime preset (the user, 28 November, D218): folded behind `--colab` so local RTX 4080 defaults stay untouched.
# All runtimes (local RTX 4080 & Colab) match at 1 x 40,960 tok/step (grad_accum=1, swap=107, D300; exact multiple of 512..8192).
LOCAL_RUNTIME = dict(batch_tokens=40960, grad_accum=1, lr=2e-3, swap=107, workers=2, compile_workers=1, gpu_gb=12.0)
COLAB_RUNTIME = dict(batch_tokens=40960, grad_accum=1, lr=2e-3, swap=107, workers=8, compile_workers=8, gpu_gb=48.0)


def resolve_runtime(a):
    """Fill unset runtime options from LOCAL_RUNTIME (default) or COLAB_RUNTIME (--colab); explicit CLI flags win."""
    preset = COLAB_RUNTIME if getattr(a, "colab", False) else LOCAL_RUNTIME
    for k in ("batch_tokens", "grad_accum", "lr", "workers", "compile_workers", "gpu_gb"):
        if getattr(a, k, None) is None:
            setattr(a, k, preset[k])
    return preset["swap"]


def build_config(a, tok, old=None, second=False, default_swap=SWAP):
    """Build and validate `Config` from parsed CLI/`configs/train.json` args `a` (shared by `train()` and benchmarks)."""
    point = 0 if a.no_feed else a.point
    cap = (old.c.cap if old else 100) if a.cap is None else a.cap
    if a.reach is None:
        a.reach = 24 if cap > STEPS + 1 else 0
    think = dict(max_loops=STEPS + 1, cap=cap, slots=SLOTS, feed=not a.no_feed, point=point, ahead=bool(point), nowhere=bool(point))
    assert not a.reach or STEPS < a.reach < cap, "--reach is the longest chain of the second stage: more than 7 steps, and the cap has to be above it (--cap)"
    expand = 4096 if a.expand is None else a.expand
    dw, id_dim, id_scale, a.swap = word_table(a.dw, a.id_dim, a.id_scale, a.swap, old, bool(len(tok)), default_swap=default_swap)
    cfg = (replace(old.c, expand=old.c.expand if a.expand is None else a.expand, **think) if old else
           Config(**BASE, small_emb=bool(len(tok)), expand=expand, words=len(tok), in_proj=bool(len(tok)),
                  untied_vocab=bool(a.untied_vocab and len(tok)), d_out=a.d_out, out_bias=bool(a.out_bias),
                  head=a.head, kv_heads=a.kv_heads,
                  mlp=384 if a.mlp is None else a.mlp,
                  dw=dw, id_dim=id_dim, id_scale=id_scale,
                  lex_min_id=(tok.lex_min_id if getattr(tok, "is_unigram", False) else 0), **think))
    if old and a.untied_vocab:
        assert old.c.untied_vocab, "--untied-vocab cannot be added on --resume to a tied checkpoint"
    if old and a.d_out:
        assert old.c.d_out == a.d_out, f"--d-out ({a.d_out}) cannot change on --resume (old {old.c.d_out})"
    if old and a.out_bias:
        assert old.c.out_bias, "--out-bias cannot be added on --resume to an unbiased checkpoint"
    if a.d is not None:
        assert not old or a.d == old.c.d, f"--d ({a.d}) cannot change on --resume (old {old.c.d})"
        cfg.d = a.d
    if a.n_head is not None:
        assert not old or a.n_head == old.c.n_head, f"--n-head ({a.n_head}) cannot change on --resume (old {old.c.n_head})"
        cfg.n_head = a.n_head
    if a.coda_n_head is not None:
        assert not old or a.coda_n_head == old.c.coda_n_head, f"--coda-n-head ({a.coda_n_head}) cannot change on --resume (old {old.c.coda_n_head})"
        cfg.coda_n_head = a.coda_n_head
    if a.coda_kv_heads is not None:
        assert not old or a.coda_kv_heads == old.c.coda_kv_heads, f"--coda-kv-heads ({a.coda_kv_heads}) cannot change on --resume (old {old.c.coda_kv_heads})"
        cfg.coda_kv_heads = a.coda_kv_heads
    if a.n_pre is not None:
        assert a.n_pre >= 0, f"--n-pre ({a.n_pre}) must be >= 0"
        assert not old or a.n_pre == old.c.n_pre, f"--n-pre ({a.n_pre}) cannot change on --resume (old {old.c.n_pre})"
        cfg.n_pre = a.n_pre
    if a.coda is not None:
        assert a.coda >= 0, f"--coda ({a.coda}) must be >= 0"
        assert not old or a.coda == old.c.coda, f"--coda ({a.coda}) cannot change on --resume (old {old.c.coda})"
        cfg.coda = a.coda
    if a.n_loop is not None:
        assert a.n_loop >= 0, f"--n-loop ({a.n_loop}) must be >= 0"
        if old:
            assert a.n_loop >= old.c.n_loop, f"--n-loop ({a.n_loop}) must be >= checkpoint's ({old.c.n_loop})"
        cfg.n_loop = a.n_loop
    for k_mlp in ("mlp", "loop_mlp", "coda_mlp"):
        v_mlp = getattr(a, k_mlp)
        if v_mlp is not None:
            if old:
                old_v = getattr(old.c, k_mlp) or old.c.mlp
                assert v_mlp >= old_v, f"--{k_mlp.replace('_', '-')} ({v_mlp}) must be >= checkpoint's ({old_v})"
            setattr(cfg, k_mlp, v_mlp)
    for name in ("chunk", "anchor", "lanes", "lane_k", "pass_attn", "pass_attn_heads", "loopback",
                 "step_drop", "whole_drop", "self_feed",
                 "ponder_calm", "explore_ent", "explore_rand", "calm_later",
                 "halt_best", "halt_delta", "step_gate", "attn_gate", "v_res", "explore_mode", "loop_mid_kv", "pre_canon",
                 "step_gate_dx", "calm_focus", "rand_is", "gate_drop", "point_mid", "point_ctx", "aim_mlp",
                 "point_pos", "point_pos_cap", "point_span", "point_span_mono", "point_vis", "point_vis_cap", "lex_ent", "lex_eta_min", "retro_bind", "retro_heads", "dv", "mem_read_heads",
                 "set_decay", "mem_decay", "lex_decay",
                 "block_attn_res", "moe_experts", "moe_top_k", "moe_dim", "moe_shared", "moe_pre0", "moe_loop", "loop_split_gates",
                 "sg_pre_norm", "moe_center_logits", "loop_regimes",
                 "spell_dim", "spell_out", "spell_slots"):
        if getattr(a, name) is not None:
            setattr(cfg, name, getattr(a, name))
    assert cfg.loop_regimes >= 1, f"--loop-regimes ({cfg.loop_regimes}) must be >= 1"
    if old and a.loop_regimes is not None:
        assert a.loop_regimes >= old.c.loop_regimes, f"--loop-regimes ({a.loop_regimes}) must be >= checkpoint's ({old.c.loop_regimes})"
    if old:
        for k_s in ("block_attn_res", "moe_experts", "moe_top_k", "moe_dim", "moe_shared", "moe_pre0", "moe_loop", "loop_split_gates",
                    "sg_pre_norm", "moe_center_logits",
                    "spell_dim", "spell_out", "spell_slots"):
            if getattr(a, k_s) is not None:
                assert getattr(cfg, k_s) == getattr(old.c, k_s), f"--{k_s.replace('_', '-')} cannot change on --resume (old {getattr(old.c, k_s)})"
    if old and a.lex_eta_min is not None:
        assert a.lex_eta_min == old.c.lex_eta_min, f"--lex-eta-min ({a.lex_eta_min}) cannot change on --resume (old {old.c.lex_eta_min})"
    if not old and a.ponder_calm is None and cfg.explore_ent > 0:
        cfg.ponder_calm = 0.005
    if a.pass0_full is not None:
        cfg.pass0_full = {"stories": 1, "calm": 2}[a.pass0_full]
    return cfg


def configure_model(model, a, dev, compile_model=True):
    """Apply `train.py` runtime fast-path flags and compilation from parsed args `a` (single source of truth)."""
    model.mem.half = a.bf16
    model.mem.fast_crowd = True
    model.alone, model.split, model.mem.one_back, model.alone_fed, model.thin_fed, model.thin_mlp = (
        a.alone, a.split_rows, a.one_back, a.alone_fed, a.thin_fed, a.thin_mlp,
    )
    model.thin_once = a.thin_once
    model.HARD_PASSES = int(a.hard_passes)
    model.multi_sweep = a.multi_sweep
    memory.TRITON = a.triton_overlap
    if dev == "cuda" and float(getattr(a, "gpu_gb", 0) or 0) >= 24.0:
        # High-VRAM GPUs (e.g. 24-96 GB Colab G4/A100/H100): disable exact activation checkpointing while keeping compact KV
        model.pre_ckpt = False
        model.thin_ckpt = False
        model.coda_ckpt = False
        model.think_ckpt_p0 = False
        model.coda_row_chunk = 65536 if float(getattr(a, "gpu_gb", 0) or 0) >= 40.0 else 32768
        model.beyond_cg_u_min = min(int(getattr(a, "batch_tokens", 0) or 0), 65536)
        model._SHEET_UNCKPT_TOKENS = 131072
        model._SHEET_CKPT_TOKENS = 65536
        model._SHEET_UNCKPT_SWEEPS = 4
        memory.TOP_MEM_ELEMS = 2048 * 16384  # blk=2048 @ K=16384 (proven optimal L2 tile on Blackwell G4)
    HEAD.update(block=a.head_block, fold=a.head_fold)
    assert not (model.c.mem_gate and dev == "cuda" and a.compile == "whole"), "a read gate (Config.mem_gate) counts its reads in Python: not in the whole pass compiled"
    compile_sig = (a.compile == "whole", a.compile_rows, True if a.compile_dynamic else None, a.compile_prelude, a.compile_graphs, a.compile_coda, a.doc_mask)
    if compile_model and a.compile != "off" and dev == "cuda" and not model.is_compiled(compile_sig):
        model.compile_conv(
            workers=a.compile_workers, whole=a.compile == "whole", rows=a.compile_rows,
            dynamic=True if a.compile_dynamic else None, prelude=a.compile_prelude,
            graphs=a.compile_graphs, coda=a.compile_coda, doc_mask=a.doc_mask,
        )
    return model


def build_optimizer(model, a, dev):
    """Build `(opt, opt_names, lr_adam, wd_muon)` from parsed args `a` (shared by `train()` and benchmarks)."""
    hidden = [(name, p) for name, p in model.named_parameters() if MUON.fullmatch(name)]
    decay_np = [(name, p) for name, p in model.named_parameters() if p.ndim >= 2 and name not in ("vocab", "vocab_in", "vocab_bias") and not MUON.fullmatch(name)]
    rest_np = [(name, p) for name, p in model.named_parameters() if p.ndim < 2 or name in ("vocab", "vocab_in", "vocab_bias")]
    decay, rest = [p for _, p in decay_np], [p for _, p in rest_np]
    opt_names = [[[n for n, _ in decay_np], [n for n, _ in rest_np]], [[n for n, _ in hidden]]]
    lr_adam = a.lr if a.lr_adam is None else a.lr_adam
    wd_muon = a.wd if a.wd_muon is None else a.wd_muon
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.wd, "lr_scale": lr_adam / a.lr if a.lr else 1.0},
         {"params": rest, "weight_decay": 0.0, "lr_scale": lr_adam / a.lr if a.lr else 1.0}],
        lr=lr_adam, betas=(0.9, 0.95), fused=dev == "cuda",
    )
    assert hidden and all(p.ndim in (2, 3) for _, p in hidden)
    muon = dict(lr=a.lr, weight_decay=wd_muon, adjust_lr_fn="match_rms_adamw")
    muon_alg = getattr(a, "muon_alg", "ns5")
    muon_aol = False
    if muon_alg == "polar5":
        from slm.muon_kernel import POLAR_EXPRESS_5
        muon["ns_coefficients"] = POLAR_EXPRESS_5
        muon["ns_steps"] = 5
    elif muon_alg == "aol4":
        muon["ns_steps"] = 4
        muon_aol = True
    use_custom_muon = a.muon_fused or a.normuon or model.c.moe_experts > 0 or muon_alg != "ns5"
    opt = Both(
        opt,
        Muon([p for _, p in hidden], compiled=a.compile_muon and dev == "cuda" and a.compile != "off",
             normuon=a.normuon, normuon_beta2=a.normuon_beta2, aol=muon_aol, **muon) if use_custom_muon else
        torch.optim.Muon([p for _, p in hidden], **muon),
    )
    return opt, opt_names, lr_adam, wd_muon


def word_table(dw=None, id_dim=None, id_scale=None, swap=None, old=None, words=True, default_swap=SWAP):
    """A run's word table and swap training -> (dw, id_dim, id_scale, swap), from the options (None: not given).

    A new model with a word list gets `TABLE` and the tag's length `Config.id_scale`; `id_dim` 0 is the table of before,
    64 wide unless `dw` says otherwise; without a word list there is no table. A checkpoint (`old`) keeps its own and
    refuses other values. Swap training follows the table: `default_swap` (`SWAP` locally, `128` under `--colab`) rows
    a batch with a name tag, none without one (a fresh row of an unsplit table at a = 1 would be its word's own row)."""
    if old:
        has = old.c.dw, old.c.id_dim, old.c.id_scale
        assert dw in (None, has[0]) and id_dim in (None, has[1]) and id_scale in (None, has[2] if has[1] else None), \
            "a checkpoint keeps its own --dw, --id-dim and --id-scale"
        dw, id_dim, id_scale = has
    else:
        id_dim = (TABLE["id_dim"] if words else 0) if id_dim is None else id_dim
        dw = (TABLE["dw"] if id_dim else Config.dw) if dw is None else dw
        assert id_dim or id_scale is None, "--id-scale: only a split table has a name tag (--id-dim)"
        id_scale = Config.id_scale if id_scale is None else id_scale
    return dw, id_dim, id_scale, (default_swap if id_dim else 0) if swap is None else swap


# The hidden matrices Muon trains (the user's design, 20 November): the blocks' four, the memory's three, the pointer's
# three. NOT word, word_in, emb, vocab, the pass vectors or the gates, which have two dimensions too: AdamW trains those.
MUON = re.compile(r"(pre|loop|coda)\.\d+\.(qkv|proj|fc|out)\.weight|loop_extra\.\d+\.\d+\.(qkv|proj)\.weight|(pre|loop|coda)\.\d+\.moe\.(sh_fc\.weight|sh_out\.weight|w_fc|w_out)|mem\.(q|q_extra|v|o|o_extra|retro_qp|retro_kp|retro_k)\.weight|(spot|aim|after|out_fc)\.weight|lex_ent\.(v_self|v_sh1|o_ent)\.weight")


class Both:
    """Two optimizers stepped as one (AdamW and Muon); the learning rate is set through `param_groups`."""

    def __init__(self, *opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, states):
        for o, s in zip(self.opts, states, strict=True):
            o.load_state_dict(s)


def orthogonal(stacks, coefficients, steps, eps):
    """(--muon-fused) torch.optim.Muon's Newton-Schulz (`torch.optim._muon._zeropower_via_newtonschulz`) for stacks of matrices of
    one shape, (N, A, B) each, with no more rows than columns (`Muon.step` transposes the others, as torch's does): in bfloat16 as
    torch's, each divided by its own norm (at least eps), then `steps` times X <- a X + (b G + c G G) X with G = X X^T.
    -> the stacks, (N, A, B), bfloat16. A matrix padded with zero rows and columns gives its own result padded with zeros: the
    zeros add nothing to its norm or to G, G's rows and columns of padding are zero, so are X's after every step."""
    a, b, c = coefficients
    outs = []
    for g in stacks:
        x = g.bfloat16()
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
        for _ in range(steps):
            gram = x @ x.mT
            x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
        outs.append(x)
    return outs


def normuon_bucket(ob, v_b, inv_in, inv_bc, reduce_dim: int, b2: float):
    """Batched per-bucket NorMuon (arXiv:2510.05491): neuron-wise second-moment EMA + Frobenius norm preservation
    on zero-padded `(N, A, B)` Newton-Schulz buckets (`reduce_dim` in {1, 2}). Zero padding stays exact 0."""
    o_f = ob.float()
    orig_n = o_f.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-10)
    sq_mean = o_f.square().sum(dim=reduce_dim, keepdim=True) * inv_in
    v_new = v_b * b2 + sq_mean * (1.0 - b2)
    o_n = o_f * (v_new * inv_bc).add(1e-10).rsqrt()
    new_n = o_n.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-10)
    return o_n * (orig_n / new_n), v_new


DEFAULT_COMPILE_MUON = True
FAST_STEP_PREP = True
USE_TRITON_MUON = True


class Muon(torch.optim.Optimizer):
    """(--muon-fused) Batched Newton-Schulz Muon with optional NorMuon (arXiv:2510.05491, neuron-wise second-moment
    normalization + norm preservation) and native 3D stacked MoE expert support `(E, in, out)` (each expert slice
    orthogonalized & normalized independently). State dict is drop-in compatible with `torch.optim.Muon`."""

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
                 ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C), eps=EPS, ns_steps=DEFAULT_NS_STEPS,
                 adjust_lr_fn=None, compiled=False, normuon=False, normuon_beta2=0.95,
                 use_triton=None, aol=False):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError(f"Muon expects 2D or 3D (E, in, out) params, got {tuple(p.shape)}")
        self.use_triton = USE_TRITON_MUON if use_triton is None else bool(use_triton)
        self.aol = bool(aol)
        self.orth = torch.compile(orthogonal, fullgraph=True, dynamic=False) if compiled else orthogonal
        self._normuon_fn = torch.compile(normuon_bucket, fullgraph=True, dynamic=False) if (compiled and normuon) else normuon_bucket
        self.normuon = bool(normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self._step_cache = {}
        self._triton_plans = {}

    def state_dict(self):
        sd = super().state_dict()
        # Ensure aliased normuon_v views are saved as compact standalone contiguous tensors (drop-in checkpoint parity)
        for st in sd["state"].values():
            if "normuon_v" in st and torch.is_tensor(st["normuon_v"]):
                st["normuon_v"] = st["normuon_v"].detach().contiguous().clone()
        return sd

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._step_cache.clear()
        self._triton_plans.clear()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None, "Muon (--muon-fused): no closure"
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue
            for p in ps:
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                if self.normuon and "normuon_v" not in st:
                    v_shape = (p.size(0), 1) if p.ndim == 2 else (p.size(0), 1, p.size(2))
                    st["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                    st["normuon_step"] = 0
            bufs = [self.state[p]["momentum_buffer"] for p in ps]
            all_ps = group["params"]
            if self.use_triton and all_ps[0].is_cuda:
                from slm import muon_kernel as _mk
                all_grads = [p.grad for p in all_ps]
                if (_mk.can_triton_muon(all_ps[0].device, all_ps[0].dtype)
                        and all(p.is_contiguous() and p.dtype == torch.float32 for p in all_ps)
                        and all(g is None or (g.is_contiguous() and g.dtype == torch.float32) for g in all_grads)
                        and all(b.is_contiguous() and b.dtype == torch.float32 for b in bufs)):
                    pkey = (tuple(id(p) for p in all_ps), group["adjust_lr_fn"], self.normuon)
                    plan = self._triton_plans.get(pkey)
                    if plan is None:
                        plan = _mk.FusedMuonPlan(all_ps, group["adjust_lr_fn"], _adjust_lr, self.normuon)
                        self._triton_plans[pkey] = plan
                    plan.step(
                        all_grads, self.state,
                        lr=_to_scalar(group["lr"]),
                        wd=float(group["weight_decay"]),
                        mom=float(group["momentum"]),
                        nesterov=bool(group["nesterov"]),
                        ns_coeffs=group["ns_coefficients"],
                        ns_steps=int(group["ns_steps"]),
                        eps=float(group["eps"]),
                        normuon_beta2=self.normuon_beta2,
                        aol=self.aol,
                    )
                    continue
            key = (tuple(id(p) for p in ps), tuple(id(b) for b in bufs), group["adjust_lr_fn"], self.normuon)
            cached = self._step_cache.get(key)
            if cached is None:
                # Flatten 2D params and 3D `(E, A, B)` expert stacks into a flat list of 2D slices for Newton-Schulz
                slices = []  # (p_idx, e_idx_or_None, a_orig, b_orig, tall, red_dim, in_dim)
                for pi, p in enumerate(ps):
                    if p.ndim == 2:
                        a, b = p.shape
                        t_flag = a > b
                        # Linear (out=a, in=b): after optional .mT, in-axis is dim 2 if not tall else dim 1
                        slices.append((pi, None, a, b, t_flag, 1 if t_flag else 2, b))
                    else:
                        E, a, b = p.shape
                        t_flag = a > b
                        # MoE (E, in=a, out=b): after optional .mT, in-axis is dim 1 if not tall else dim 2
                        red = 2 if t_flag else 1
                        for ei in range(E):
                            slices.append((pi, ei, a, b, t_flag, red, a))
                ns_sizes = [(b, a) if t else (a, b) for _, _, a, b, t, _, _ in slices]
                max_a = max(a for a, _ in ns_sizes)
                max_b = max(b for _, b in ns_sizes)
                actual_el = sum(a * b for a, b in ns_sizes)
                split_size = max_b >= 512 and len(slices) * max_a * max_b > 2 * actual_el
                grps = {}
                for si, (a, b) in enumerate(ns_sizes):
                    sz_k = ((0, 0) if a <= 128 else ((1, 0) if b <= 512 else (2, b))) if split_size else (0, 0)
                    bk = (sz_k, slices[si][5]) if self.normuon else sz_k
                    grps.setdefault(bk, []).append(si)
                buckets = [grps[k] for k in sorted(grps)]

                dev0 = ps[0].device
                batches, into_pairs, out_meta, nm_meta = [], [], [], []
                v_buf_views, v_state_views = [], []
                slice_loc = {}  # si -> (bi, j)
                for bi, ix in enumerate(buckets):
                    ba = max(ns_sizes[si][0] for si in ix)
                    bb = max(ns_sizes[si][1] for si in ix)
                    bt = ps[0].new_zeros((len(ix), ba, bb), dtype=torch.bfloat16)
                    batches.append(bt)
                    for j, si in enumerate(ix):
                        a, b = ns_sizes[si]
                        into_pairs.append((si, bt[j, :a, :b]))
                        slice_loc[si] = (bi, j)
                    out_meta.append((ix, [(ns_sizes[si][0], ns_sizes[si][1], slices[si][4]) for si in ix]))
                    if self.normuon:
                        red = slices[ix[0]][5]
                        v_b = torch.zeros((len(ix), ba, 1) if red == 2 else (len(ix), 1, bb), device=dev0, dtype=torch.float32)
                        inv_in = torch.tensor([1.0 / slices[si][6] for si in ix], device=dev0, dtype=torch.float32).view(-1, 1, 1)
                        p_idxs = [slices[si][0] for si in ix]
                        bc_cpu = torch.empty((len(ix), 1, 1), dtype=torch.float32, pin_memory=(dev0.type == "cuda"))
                        bc_gpu = torch.empty((len(ix), 1, 1), device=dev0, dtype=torch.float32)
                        for j, si in enumerate(ix):
                            pi, ei, a_o, b_o, t_flag, _, _ = slices[si]
                            out_n = a_o if ei is None else b_o
                            v_st = self.state[ps[pi]]["normuon_v"]
                            sv = v_st.view(out_n) if ei is None else v_st[ei].view(out_n)
                            bv = v_b[j, :out_n, 0] if red == 2 else v_b[j, 0, :out_n]
                            v_buf_views.append(bv)
                            v_state_views.append(sv)
                        nm_meta.append((red, v_b, inv_in, p_idxs, bc_cpu, bc_gpu))
                into_pairs.sort(key=lambda x: x[0])
                into = [v for _, v in into_pairs]
                # Precompute fast zero-copy unpack recipe per parameter (supports contiguous 3D views!)
                unpack = []  # per pi: (is_3d, bi, j0, count, a, b, tall)
                si = 0
                for pi, p in enumerate(ps):
                    if p.ndim == 2:
                        bi, j0 = slice_loc[si]
                        a, b = ns_sizes[si]
                        unpack.append((False, bi, j0, 1, a, b, slices[si][4]))
                        si += 1
                    else:
                        E = p.size(0)
                        bi, j0 = slice_loc[si]
                        a, b = ns_sizes[si]
                        # Guaranteed consecutive in same bucket because all E slices share shape/tall/red
                        assert all(slice_loc[si + e] == (bi, j0 + e) for e in range(E))
                        unpack.append((True, bi, j0, E, a, b, slices[si][4]))
                        si += E
                rgrp = {}
                for i, p in enumerate(ps):
                    rgrp.setdefault(_adjust_lr(1.0, group["adjust_lr_fn"], p.shape[-2:]), []).append(i)
                cached = (slices, batches, into, out_meta, nm_meta, v_buf_views, v_state_views, unpack, list(rgrp.items()))
                self._step_cache[key] = cached
            slices, batches, into, out_meta, nm_meta, v_buf_views, v_state_views, unpack, rgrp = cached
            grads = [p.grad for p in ps]
            lr, m = _to_scalar(group["lr"]), group["momentum"]
            torch._foreach_lerp_(bufs, grads, 1 - m)
            ups = torch._foreach_lerp(grads, bufs, m) if group["nesterov"] else bufs
            torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
            src_slices = [
                (ups[pi].mT if t else ups[pi]) if ei is None else (ups[pi][ei].mT if t else ups[pi][ei])
                for pi, ei, _, _, t, _, _ in slices
            ]
            torch._foreach_copy_(into, src_slices)  # (padding stays exact 0 across steps)
            outs = self.orth(batches, group["ns_coefficients"], group["ns_steps"], group["eps"])
            dt = ps[0].dtype
            if self.normuon:
                b2 = self.normuon_beta2
                for p in ps:
                    st = self.state[p]
                    st["normuon_step"] = int(st.get("normuon_step", 0)) + 1
                inv_bc_by_p = [1.0 / (1.0 - (b2 ** self.state[p]["normuon_step"])) for p in ps]
                torch._foreach_copy_(v_buf_views, v_state_views)
                ofs = []
                for ob, (red, v_b, inv_in, p_idxs, bc_cpu, bc_gpu) in zip(outs, nm_meta):
                    bc_cpu.view(-1).copy_(torch.tensor([inv_bc_by_p[pi] for pi in p_idxs], dtype=torch.float32))
                    bc_gpu.copy_(bc_cpu, non_blocking=True)
                    o_scaled, v_new = self._normuon_fn(ob, v_b, inv_in, bc_gpu, red, b2)
                    v_b.copy_(v_new)
                    ofs.append(o_scaled.to(dt))
                torch._foreach_copy_(v_state_views, v_buf_views)
            else:
                ofs = [ob.to(dt) for ob in outs]
            # Zero-copy unpack for both 2D Linear and 3D stacked MoE expert params
            mine = [None] * len(ps)
            for pi, (is_3d, bi, j0, cnt, a, b, t) in enumerate(unpack):
                sl = ofs[bi][j0:j0 + cnt, :a, :b] if is_3d else ofs[bi][j0, :a, :b]
                mine[pi] = sl.mT if t else sl
            for mult, ix in rgrp:
                torch._foreach_add_([ps[i] for i in ix], [mine[i] for i in ix], alpha=-(lr * mult))


def _normuon_v_shape(p):
    """Exact reduced second-moment shape for NorMuon (`(rows, 1)` for 2D, `(E, 1, cols)` for 3D expert stacks)."""
    return (p.shape[0], 1) if p.ndim == 2 else (p.shape[0], 1, p.shape[2])


def fits(opt, saved):
    """(a second stage, --carry-optim) Why the optimizer state `saved` (optim.pt's "opt") is not this run's optimizer's, or None
    where it fits: AdamW and Muon, each of its kind, the same groups of the same numbers of weights, every running average of its
    weight's shape."""
    if not isinstance(saved, list) or len(saved) != len(opt.opts):
        return "it holds AdamW's state alone (a checkpoint from before the design)"
    for o, s in zip(opt.opts, saved):
        name = type(o).__name__
        if not all(set(g) - {"lr_scale"} == set(o.param_groups[0]) - {"lr_scale"} for g in s["param_groups"]):
            return f"its {name}'s groups are not a {name}'s"
        sizes, held = [len(g["params"]) for g in o.param_groups], [len(g["params"]) for g in s["param_groups"]]
        if sizes != held:
            return f"its {name} has groups of {held} weights, this run's of {sizes}"
        for p, i in zip([p for g in o.param_groups for p in g["params"]], [i for g in s["param_groups"] for i in g["params"]]):
            for k, v in s["state"].get(i, {}).items():
                if torch.is_tensor(v) and v.ndim:
                    if k == "normuon_v":
                        if v.shape != _normuon_v_shape(p):
                            return f"its {name}'s {k} is of shape {tuple(v.shape)} for a weight of shape {tuple(p.shape)}"
                    elif v.shape != p.shape:
                        return f"its {name}'s {k} is of shape {tuple(v.shape)} for a weight of shape {tuple(p.shape)}"
    return None


def carry(opt, saved):
    """(a second stage, --carry-optim) The first stage's optimizer state `saved` (it `fits`) loaded into this run's `opt`. Only the
    state is carried: the settings (the rate, decay, betas, fused, ...) stay this run's (`load_state_dict` would take the saved ones).
    They are put into the saved groups before the load, as torch places each state by the groups it loads (AdamW's `step`: as a
    float32 on the weight's device where fused): set after it, a state was placed by the saved run's, and a fused AdamW given an
    unfused run's state kept its `step` as saved, of its type and where it was loaded (20 November, evening: a review of the
    changes, finding 4). The running averages go to the weights' device, so `saved` may be loaded on the CPU."""
    mine = lambda o, s: [{**{k: v for k, v in g.items() if k != "params"}, "params": sg["params"]}
                         for g, sg in zip(o.param_groups, s["param_groups"], strict=True)]
    opt.load_state_dict([{**s, "param_groups": mine(o, s)} for o, s in zip(opt.opts, saved, strict=True)])


def carry_partial(opt, saved, names, saved_names=None, clone_loop_from=None):
    """Carry optimizer state for every parameter that existed in `saved` (matched by exact name when `saved_names` is present,
    else by dropping newly-added optional v4/delib params whose prefixes are known and verifying every remaining shape 1-to-1).
    When `clone_loop_from` is set (e.g. `"loop."` on `loop_regimes` growth), deep-clones independent optimizer moments from the
    source regime into newly added `loop_extra.*` params; otherwise new weights start with fresh zero momentum while all
    existing Muon + AdamW momentum stays warm. Returns number of carried tensors, or 0 if structure does not align cleanly."""
    if not isinstance(saved, list) or len(saved) != len(opt.opts):
        return 0
    _NEW = ("step_dx.", "aimed_mid", "ares_", "aim_span.", "aim_vis.", "loop_extra.")

    def _target_st_shape(sk, p):
        return _normuon_v_shape(p) if sk == "normuon_v" else p.shape

    def _st_val_fits(sk, sv, p):
        if not torch.is_tensor(sv) or sv.ndim == 0:
            return True
        return sv.shape == _target_st_shape(sk, p)

    def _clone_st(st):
        return {sk: (sv.detach().clone() if torch.is_tensor(sv) else sv) for sk, sv in st.items()}

    carried, built = 0, []
    for oi, (o, s) in enumerate(zip(opt.opts, saved)):
        if not all(set(g) - {"lr_scale"} == set(o.param_groups[0]) - {"lr_scale"} for g in s["param_groups"]):
            return 0
        if len(o.param_groups) != len(s["param_groups"]):
            return 0
        cur_groups = names[oi]
        old_groups = saved_names[oi] if saved_names is not None else None
        new_state = {}
        new_pgs = []
        idx_next = 0
        for gi, (g, sg) in enumerate(zip(o.param_groups, s["param_groups"])):
            cur_ns = cur_groups[gi]
            if old_groups is not None:
                old_map = {n: pid for n, pid in zip(old_groups[gi], sg["params"])}
            else:
                kept = [n for n in cur_ns if not n.startswith(_NEW)]
                if len(kept) != len(sg["params"]):
                    return 0
                old_map = {n: pid for n, pid in zip(kept, sg["params"])}
            pg_ids = []
            for p, n in zip(g["params"], cur_ns):
                pid = idx_next
                idx_next += 1
                pg_ids.append(pid)
                oid = old_map.get(n)
                if oid is None and clone_loop_from is not None and n.startswith("loop_extra."):
                    parts = n.split(".", 2)
                    if len(parts) == 3:
                        oid = old_map.get(clone_loop_from + parts[2])
                if oid is not None and oid in s["state"]:
                    st = s["state"][oid]
                    if any(not _st_val_fits(sk, sv, p) for sk, sv in st.items()):
                        # Allow widening MLP fc/out weights (zero-pad new neurons) or mHC lanes (fresh momentum on mhc_* only)
                        if n.startswith("mhc_") or n == "none":
                            continue
                        if (n in ("vocab", "vocab_in", "vocab_bias") or n.endswith((".fc.weight", ".out.weight"))) and all(
                            _st_val_fits(sk, sv, p) or (
                                torch.is_tensor(sv) and sv.ndim == len(_target_st_shape(sk, p))
                                and all(a <= b for a, b in zip(sv.shape, _target_st_shape(sk, p)))
                            ) for sk, sv in st.items()
                        ):
                            padded = {}
                            for sk, sv in st.items():
                                if not _st_val_fits(sk, sv, p):
                                    tgt = _target_st_shape(sk, p)
                                    buf = torch.zeros(tgt, dtype=sv.dtype, device=sv.device)
                                    buf[tuple(slice(0, m) for m in sv.shape)] = sv
                                    padded[sk] = buf
                                else:
                                    padded[sk] = sv.detach().clone() if torch.is_tensor(sv) else sv
                            st = padded
                        else:
                            return 0
                    else:
                        st = _clone_st(st)
                    new_state[pid] = st
                    carried += 1
            new_pgs.append({**{k: v for k, v in g.items() if k != "params"}, "params": pg_ids})
        built.append((o, {"state": new_state, "param_groups": new_pgs}))
    for o, sd in built:
        o.load_state_dict(sd)
    return carried


def stages(resume, start_step, steps, second_at, fall=None):
    """-> whether a run is a fine-tune (`fine_tune`), whether it is in the second stage from its first step, and the steps its
    learning rate falls over at the end of `steps` (`wsd`). A fine-tune is in the second stage from its start, and by default
    its rate falls over its last 20%. A run on the schedule, new or carried on (--start-step), is in the second stage after
    step `second_at`, and by default its rate falls over the last 2/13 of `steps`: 4,000 of 26,000 (D164). A run carried on
    from a step past `second_at` is in the second stage from its first step, as the run that did not stop is there (until 20
    November, evening, such a run began in the first stage again: a review of the changes, finding 4)."""
    tune = fine_tune(resume, start_step)
    if fall is None:
        fall = round(0.2 * steps) if tune else round(steps * 2 / 13)
    return tune, tune or start_step > second_at, fall


def fine_tune(resume, start_step):
    """Whether a run is a fine-tune, in the second stage from its start (its rate falls over the last 20% of --steps, p_seq has
    no curriculum, the second stage is not begun again): one from a checkpoint (--resume) without --start-step, and one carried
    on with it from a fine-tune's checkpoint, whose model.pt says so ("tune", saved from 20 November). Until then a fine-tune
    carried on (runs/diag/exp-one8.sh's restart after a stop) was taken for a first stage carried on: its rate's fall halved,
    p_seq back on the curriculum, the second stage begun again (a second review of 20 November, part 1, item 4)."""
    return bool(resume) and (not start_step or bool(torch.load(resume, map_location="cpu").get("tune")))


def save_swa(model, swa_sum, swa_n, folder, **extra):
    """Write the CPU-averaged SWA state dict (`swa_sum / swa_n`) in `save()`'s exact format without mutating `model`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    avg = {k: ((swa_sum[k] / swa_n).to(v.dtype) if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}
    cfg = asdict(model.c)
    del cfg["id_scale"]
    cfg["mem_pre_loop"] = True
    cfg["no_m"] = True
    cfg["pass_emb"] = True
    cfg["simple_hc"] = True
    torch.save({"cfg": cfg, "model": {k: v for k, v in avg.items() if k not in ("vocab", "vocab_in", "vocab_bias")}, "swa_n": swa_n, **extra}, folder / "model.pt")
    if model.c.words:
        vdata = {**model.tok.to_dict(), "vectors": avg["vocab"]}
        if model.c.untied_vocab:
            vdata["vectors_in"] = avg["vocab_in"]
        if model.c.out_bias:
            vdata["bias"] = avg["vocab_bias"]
        torch.save(vdata, folder / "vocab.pt")


def wsd(step, steps, fall, floor=0.05, cosine=False):
    """The learning rate's factor after the warm-up: 1 until the last `fall` steps of `steps`, then a line (or cosine
    when `cosine=True`) down to `floor` at step `steps` (the user's design: "lr stays stable through stage 1 and stage 2
    and only decays in final 20% of stage 2"; D164, 21 November: the last 4,000 of 26,000 steps, from 2e-3 to 1e-4)."""
    start = steps - fall
    if fall <= 0 or step <= start:
        return 1.0
    t = min(1.0, max(0.0, (step - start) / fall))
    frac = 0.5 * (1.0 + math.cos(math.pi * t)) if cosine else (1.0 - t)
    return max(floor, floor + (1.0 - floor) * frac)


def curriculum(step, first, p_seq):
    """The share of a new run's task rows in which every token runs every pass, at `step` of a first stage of `first` steps:
    1 for its first 40%, so the loop learns to be useful; then the rows that obey the stop gate come in, in a line to
    1 - `p_seq` of them at 70%, held from there on (D164: from step 5,600 to 9,800 of 14,000). Until 21 November it was laid
    over --steps, the whole schedule, so a first stage stopped at 12,000 of 36,000 never left 1 (D164, item 3)."""
    return 1 - (1 - p_seq) * min(1.0, max(0.0, (step / max(first, 1) - 0.4) / 0.3))


def rng_state(dev):
    """The trainer's random generators (the CPU's and the card's): saved with the optimizer, so that a run carried on draws
    as the run that did not stop (`calm`, the rows that explore, `SLM.loss`'s own draws)."""
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if dev == "cuda" else None}


def set_rng_state(state, dev):
    """Puts back what `rng_state` saved, the card's where both are on one."""
    torch.set_rng_state(state["cpu"])
    if dev == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"])


def mix_fits(saved, base_mix, adapt_by):
    """Whether `saved` (optim.pt from a stopped run) has a task mix and error rates this run can carry on directly, or why
    they must be recomputed: a different number of tasks (a branch that added one, as `define`), different base weights
    (--boost), or a different --adapt-by (D164: `chains` -> `answers` at step 16,000). Older optim.pt files without
    `base_mix` / `adapt_by` still pass as long as the mix's length matches."""
    if saved["mix"].shape != base_mix.shape:
        return f"its mix has {len(saved['mix'])} tasks, this run has {len(base_mix)}"
    if "base_mix" in saved and not torch.equal(saved["base_mix"], base_mix):
        return "the base task weights changed (--boost)"
    if "adapt_by" in saved and saved["adapt_by"] != adapt_by:
        return f"--adapt-by changed ({saved['adapt_by']} -> {adapt_by})"
    return None


def build_parser():
    """Build the training CLI parser (shared by `train.py`, benchmarks, and tests)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=[], metavar="PATH",
                    help="JSON file(s) of training defaults (applied in order before CLI flags; explicit CLI flags win; keys starting with '_' are ignored)")
    ap.add_argument("--out", default="runs/v0")
    ap.add_argument("--colab", action="store_true",
                    help="Colab GPU runtime preset (D218/D300): defaults --batch-tokens 40960, --grad-accum 1, --lr 2e-3, --swap 107 (with split table), "
                         "--workers 8, --compile-workers 8, --gpu-gb 48; explicit CLI flags still override")
    ap.add_argument("--steps", type=int, default=40000,
                    help="the steps the schedule is laid out for: the first stage (capped at 14,000 by default), the second, and the rate's "
                         "fall at the end of it (D248: 14,000 + 19,846 + 6,154 = 40,000). --stop-at ends a run before it; --start-step carries one on")
    ap.add_argument("--batch-tokens", type=int, default=None, help="tokens per micro-batch (default: 40960 on all runtimes, D300)")
    ap.add_argument("--grad-accum", type=int, default=None,
                    help="micro-batches accumulated per optimizer step (default: 1 on all runtimes for 40,960 tokens/step, D300)")
    ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096],
                    help="conversation lengths in tokens, one drawn per batch; multiples of the chunk size")
    ap.add_argument("--lr", type=float, default=None, help="learning rate for Muon (and AdamW unless --lr-adam is set; default: 2e-3, unscaled under --colab per D218)")
    ap.add_argument("--lr-adam", type=float, default=None, help="optional decoupled peak learning rate for AdamW param groups (default: match --lr)")
    ap.add_argument("--warmup", type=int, help="steps of the learning rate's warm-up. Default: 500; 100 for a fine-tune (--resume without "
                                               "--start-step), which starts a fresh optimizer")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--wd-muon", type=float, default=None, help="optional decoupled weight decay for Muon hidden matrices (default: match --wd)")
    ap.add_argument("--ctx-weight", type=float, default=0.1, help="loss weight on tokens the model only reads")
    ap.add_argument("--far-weight", type=float, default=4.0, help="loss weight on answers only the overlay can supply")
    ap.add_argument("--oow-weight", type=float, default=0.0,
                    help="v13: loss weight on answer tokens of turns whose prompt start scrolled strictly outside the 2*chunk window (0 = off / 1.0)")
    ap.add_argument("--oow-ctx-norm", action="store_true",
                    help="v13: normalize read-only prompt --ctx-weight by min(1, 128/turn_len) on long task turns (>128 tok) so long OOW filler never drowns OOW answers or bloats open-text drift")
    ap.add_argument("--wake-retro", type=float, default=None,
                    help="warm-start only: clamp mem.retro_g.bias >= this logit (e.g. -1.2) on resume to wake dormant retro_bind gates (+0 base weights)")
    ap.add_argument("--no-long-oow", action="store_true",
                    help="v13: disable tasks.LONG_OOW expansion (for clean non-OOW factorial ablations from the same frozen tree)")
    ap.add_argument("--p-seq", type=float, default=0.5,
                    help="share of sequences in which every token runs every loop, by the end of training (it starts at 1)")
    ap.add_argument("--p-think", type=float, default=0.25,
                    help="in the other sequences, share of thinking positions that run every loop anyway")
    ap.add_argument("--halt-regret", type=float, default=4.0,
                    help="the stop gate's loss counts a stop that costs by 1 + this * the weighted nats it costs, and a position by its loss weight (0 = every explored position alike)")
    ap.add_argument("--p-chain", type=float, default=0.0,
                    help="share of the positions with a chain of thought that run every pass whatever the gate says, on top of the above")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None, help="data loader workers (default: 2 locally, 8 with --colab)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--resume", help="checkpoint to continue from (weights, and its vocabulary if it has one)")
    ap.add_argument("--start-step", type=int, default=0,
                    help="with --resume: the checkpoint's step, to carry on that run (its learning-rate schedule and curriculum, or a fine-tune's: "
                         "the checkpoint says which) rather than start a new one: with the optim.pt saved beside it, the batches, mix, "
                         "optimizer and random draws of the run that did not stop, to the bit on the CPU (21 November)")
    ap.add_argument("--carry-optim", action=argparse.BooleanOptionalAction, default=True,
                    help="a second stage (--resume without --start-step) carries the first stage's optimizer from the optim.pt beside the "
                         "checkpoint, with no warm-up: the rate is --lr from the first step (20 November). Where it is missing or does not "
                         "fit (an older checkpoint), a fresh optimizer with the warm-up. --no-carry-optim: a fresh one always")
    ap.add_argument("--stop-at", type=int, default=0, help="stop after this step, with the schedule still laid out for --steps")
    ap.add_argument("--expand", type=int, help="size of the overlay's expanded key space (0 = off). Default: 4096 for a new model, a checkpoint's own")
    ap.add_argument("--dv", type=int, default=None, metavar="D",
                    help="overlay dM & LexEnt value dimension (default 64; 128 doubles dM & LexEnt capacity, FlashAttention-2 native with --retro-bind 128)")
    ap.add_argument("--words", default=str(HERE / "slm" / "words.txt"),
                    help="word list or Unigram JSON vocab for a new model (default: slm/words.txt); '' = the model reads bytes only")
    ap.add_argument("--unigram", default="",
                    help="path to a 3-band UTF-8 Unigram JSON vocabulary (overrides --words for a fresh run)")
    ap.add_argument("--d", type=int, default=None, help="new model: residual width d (default BASE 192)")
    ap.add_argument("--n-head", type=int, default=None, help="new model: query heads (default BASE 6; must divide d/head if head is given)")
    ap.add_argument("--n-pre", "--pre", dest="n_pre", type=int, default=None, help="new model: prelude blocks before the loop (default BASE 2)")
    ap.add_argument("--n-loop", type=int, default=None, help="number of weight-tied loop blocks (default Config.n_loop=2; with --resume may add >= old zero-init residual layers)")
    ap.add_argument("--coda", type=int, default=None, help="new model: coda blocks after the loop (default BASE 1)")
    ap.add_argument("--head", type=int, default=32, help="new model: width of an attention head (a multiple of 8 keeps 16-bit attention fast)")
    ap.add_argument("--kv-heads", type=int, default=2,
                    help="new model: heads of keys and values shared by the 6 query heads (default 2: 1,400,104 base weights with the other defaults; 3 works "
                         "too; 0 = one for each query head)")
    ap.add_argument("--coda-n-head", type=int, default=None, help="new model: query heads in coda block(s) (default BASE 2)")
    ap.add_argument("--coda-kv-heads", type=int, default=None, help="new model: KV heads in coda block(s) (default BASE 1)")
    ap.add_argument("--mlp", type=int, default=None, help="width of prelude MLPs (default 384 for new model; with --resume may widen >= old)")
    ap.add_argument("--loop-mlp", type=int, default=None, help="width of loop MLPs (default BASE 512 for new model; with --resume may widen >= old)")
    ap.add_argument("--coda-mlp", type=int, default=None, help="width of coda MLPs (default BASE 384 for new model; with --resume may widen >= old)")
    ap.add_argument("--dw", type=int, help="new model: width of a token's own vector, a word's idea and its name tag together (default 80; 64 "
                                           "with --id-dim 0). A checkpoint keeps its own")
    ap.add_argument("--id-dim", type=int, help="new model: a word's row is a learned idea of dw - this many numbers followed by a name tag of "
                                               "this many made from its spelling (slm.model.hash_id), never saved, of a fixed length (default "
                                               "32: `TABLE`). 0: one learned vector a word, 64 wide, and no swap training: the tree before 19 "
                                               "November. A checkpoint keeps its own")
    ap.add_argument("--id-scale", type=float, help="new model with a name tag: its length (default `Config.id_scale`; fixed, not learned). "
                                                   "A checkpoint keeps its own")
    ap.add_argument("--untied-vocab", action="store_true",
                    help="new model: separate non-base input (`vocab_in`) and output (`vocab`) word idea tables (+0 base weights)")
    ap.add_argument("--d-out", type=int, default=0,
                    help="new model: decoupled nonlinear output head width (`0` = legacy `d`; >0 adds SwiGLU `d -> d_out` + RMSNorm + `d_out`-wide output table)")
    ap.add_argument("--out-bias", action=argparse.BooleanOptionalAction, default=False,
                    help="new model: per-token scalar output logit bias (`emb_bias` base + `vocab_bias` non-base in `vocab.pt`)")
    ap.add_argument("--spell-dim", type=int, default=None, metavar="H",
                    help="D320: folded byte/positional-char spelling encoder hidden width added to word ideas (0 = off; 128 = +94,561 base weights)")
    ap.add_argument("--spell-out", action=argparse.BooleanOptionalAction, default=None,
                    help="D320: also project spelling encoder features into output `vocab` (+71,681 base weights at d=dw=384, id_dim=64, spell_dim=128)")
    ap.add_argument("--spell-slots", type=int, default=None, metavar="S",
                    help="N649: proportional positional pooling slots in SpellEncoder (1 = legacy global sum; 4 = prefix/early-mid/late-mid/suffix)")
    ap.add_argument("--sg-pre-norm", action=argparse.BooleanOptionalAction, default=None,
                    help="N660 Fix 1: apply SplitCondGates mlp_delta before n2 (`n2(x + sg_m)`, residual x untouched) to bound r>=1 |xn|")
    ap.add_argument("--moe-center-logits", action=argparse.BooleanOptionalAction, default=None,
                    help="N660 Fix 2: mean-center MoE router logits before sigmoid (`lg - mean(lg)`) to prevent dead top_w saturation")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="train in 16-bit floats on a GPU (weights stay 32-bit), the memory's products and top-k included")
    ap.add_argument("--calm-cost", type=float, default=0.02, metavar="NATS",
                    help="the stop gate learns on the tokens that never explore (stories) from the passes it let them run: going on after a "
                         "pass was right if it bought more than the gate's 0.1 nats and this many nats for each further pass; nothing is "
                         "forced (the user, 18 November). 0: the gate learns nothing there, and a batch of stories runs every pass")
    ap.add_argument("--explore", nargs="*", default=["story=0"], metavar="TASK=SHARE",
                    help="share of the forced passes (--p-seq, --p-think) a task's tokens keep: 1 = all, 0 = they always obey the stop "
                         "gate, in training as in use. Default story=0: story text stops after 1.08 passes a token, and forcing every "
                         "pass on it bought 1%% for most of a story batch's time. Give the option with no value to force every task alike")
    ap.add_argument("--grow", metavar="WORDS", help="with --resume: add the words of this list that the model does not have to its vocabulary "
                    "(the table is memory, not base weights; old words keep their tokens)")
    ap.add_argument("--boost", nargs="*", default=[], metavar="TASK=WEIGHT",
                    help="a test, not the recipe: train on more (or less) of some tasks than the training weights give "
                         "(slm.tasks.TRAIN), e.g. if=12, to see whether a task can be learned; evaluation keeps its mix")
    ap.add_argument("--adapt", action=argparse.BooleanOptionalAction, default=True,
                    help="after each evaluation, move the task mix towards the tasks the model still gets wrong")
    ap.add_argument("--adapt-by", choices=("chains", "answers"), default="chains",
                    help="with --adapt: what counts as getting a turn wrong. `chains` (the default from 16 November, night): a wrong answer, or a "
                         "chain of thought the data has for the turn that the model does not say whole (its last step may be left "
                         "unsaid, from 18 November: `evaluate.chain_misses`). `answers`: the answer alone, as before: "
                         "a task whose answers can be had without its chain then looks learned and gets a third of its share")
    ap.add_argument("--adapt-max", type=float, default=5.0,
                    help="with --adapt: the most a task's weight is multiplied by. A skill that needs two things learned at once does not start at a few turns in a hundred")
    ap.add_argument("--adapt-streams", action=argparse.BooleanOptionalAction, default=False,
                    help="dynamically balance top-level Stage-2 stream shares (story/sheet/task) and fact-sheet sub-modes at each --eval-every using inline task & sheet error rates")
    ap.add_argument("--stream-err-ref", type=float, default=0.20,
                    help="with --adapt-streams: calibration error rate (default 0.20) where task/sheet keep baseline share; lower errors shed surplus into story")
    ap.add_argument("--stream-task-floor", type=float, default=None,
                    help="with --adapt-streams: optional explicit lower floor on task stream share (default: 0.85x base, tightening to >=0.38 / 0.91x base during LR anneal)")
    ap.add_argument("--stories", default=str(HERE / "data" / "tinystories" / "TinyStoriesV2-GPT4-train.txt"),
                    help="text corpus of stories to train on next to the tasks (default: data/tinystories/TinyStoriesV2-GPT4-train.txt); '' = the tasks alone")
    ap.add_argument("--stories-eval", help="held-out stories (default: the corpus path with 'train' replaced by 'valid')")
    ap.add_argument("--p-story", type=float, default=0.5, help="share of batches that hold stories")
    ap.add_argument("--held", help="held-out text of every source of the open text, scored at each evaluation in bits a character: a JSON "
                                   "{name: {\"file\": PATH, \"how\": HOW}} (PATH relative to it; HOW as slm.stories.given says). Default: the "
                                   "--stories file's -held.json beside it, where there is one (data/mix/mix1-held.json). '' = none")
    ap.add_argument("--held-rows", type=int, default=64, help="rows of 512 tokens each held-out source is scored on (--stories-eval's: 256)")
    ap.add_argument("--lean", action="store_true", help="does nothing now: the loss never keeps its logits (older run scripts pass it)")
    ap.add_argument("--compile", nargs="?", const="pass", default="pass", choices=("pass", "whole", "off"),
                    help="what torch.compile compiles on a GPU. `pass` (the default): one loop pass's blocks, about 50 s of compiling (15 s once "
                         "cached) for about a seventh more tokens a second. `whole`: the whole conversation pass, about ten minutes for a quarter more")
    ap.add_argument("--no-compile", dest="compile", action="store_const", const="off", help="compile nothing (on a CPU nothing is compiled anyway)")
    ap.add_argument("--gpu-gb", type=float, default=None,
                    help="most GPU memory the run may hold (default: 12 locally, 48 with --colab); past the card's own memory training slows more than tenfold")
    ap.add_argument("--no-feed", action="store_true", help="the loop does not read back the thoughts its passes say")
    ap.add_argument("--slot-weight", type=float, default=8.0, help="loss weight of a thought token in a slot after the first")
    ap.add_argument("--point", type=int, default=32,
                    help="width of the key a pass points with at a step that stands in the prompt; 0 = passes do not point")
    ap.add_argument("--point-weight", type=float, default=8.0, help="loss weight of the place a pass points at, and of the gate that says it points")
    ap.add_argument("--write-cost", type=float, default=0.0,
                    help="loss per unit of mean write gate; makes the model store only what later turns need")
    ap.add_argument("--retro-write-cost", type=float, default=0.0,
                    help="hinge excess-rate penalty on conversation retro_g write gate: cost * relu(mean(g_r) - target) (+0 base weights)")
    ap.add_argument("--retro-write-target", type=float, default=0.08,
                    help="safe target mean write rate below which --retro-write-cost applies zero penalty (default 0.08)")
    ap.add_argument("--swap", type=int, metavar="K",
                    help="swap training (slm/swap.py): in every training batch up to K words that the batch shows before it asks for "
                         "them stand in the word table under fresh vectors, their own rows kept as decoys; the rest of the K rows are decoys "
                         "made from words not in the batch. No base weights. Default: 64 with a split table (`SWAP`), 0 without one. 0 = off")
    ap.add_argument("--swap-a", default="1,1", metavar="LO,HI",
                    help="with --swap: a fresh row is |v| (a v^ + sqrt(1 - a^2) u^), v its word's own row, u^ random at right angles "
                         "to it, a uniform in [LO, HI], drawn for each row of each batch. With a split table v is the word's idea, and the "
                         "row ends in a fresh random name tag; the default 1,1 keeps the idea exactly. A table without tags needs LO below 1 "
                         "(exp-mxh-vw ran 0.5,0.95)")
    ap.add_argument("--swap-asked", action=argparse.BooleanOptionalAction, default=True,
                    help="with --swap: draw the K first among the words the batch shows and also asks for (a target or a thought after "
                         "the showing), then among the other words it shows. --no-swap-asked: among all the words it shows alike")
    ap.add_argument("--cap", type=int,
                    help="the most passes a token can take, where that is more than the 8 every token can be made to run: a backstop for a "
                         "loop that does not stop itself, e.g. 100. The later passes are run for the few tokens that take them, share the "
                         "last pass vector and add no base weights. 0 = 8 passes and no more. Default: 100 for a new model, a checkpoint's own")
    ap.add_argument("--reach", type=int,
                    help="the most steps a chain of thought has in the data of the second stage (slm.tasks.REACH); what bounds a chain "
                         "then is the room of a question (about 20 steps). 0 = one stage: chains of up to 7 steps. Default: 24 where the "
                         "model has a cap above its 8 passes, else 0")
    ap.add_argument("--reach-from", type=float, default=None,
                    help="the share of --steps after which the second stage begins (default: min(14000, round(7/13 * --steps)) so long 32k-40k "
                         "runs keep Stage 1 at 14k and spend extra budget in Stage 2, D248; explicit --reach-from overrides without cap). "
                         "A run started from a checkpoint without --start-step is a fine-tune: it is in the second stage from step 1")
    ap.add_argument("--second-at", type=int, help="the step after which the second stage begins, in place of --reach-from's share")
    ap.add_argument("--fall", type=int, help="the steps at the end of --steps over which the rate falls in a line to --floor of --lr. "
                                             "Default: 2/13 of --steps (4,000 of 26,000, D164); a fine-tune's, the last 20%% of its "
                                             "--steps. 0: no fall")
    ap.add_argument("--floor", type=float, default=0.05, help="the rate's factor at the last step of the fall (D164: 2e-3 to 1e-4)")
    ap.add_argument("--cosine-fall", action="store_true", help="use half-cosine instead of linear decay over the last --fall steps")
    ap.add_argument("--flex", action=argparse.BooleanOptionalAction, default=True,
                    help="with --reach: the first stage keeps a chain of thought whole up to --reach passes where it used to be cut, drawn "
                         "again or left out past 7; its problems stay small (slm.tasks.FIT; the user, 19 November: the first stage's cap is "
                         "\"really only there to prevent run away looping in the initial learning\"). The evaluation's conversations are made "
                         "without it. --no-flex: at most 7, as before")
    # Exact rewrites of 19 November that only the card can time (build/es1): off unless given.
    ap.add_argument("--split-rows", action="store_true",
                    help="from the second pass on, the rows of a task batch that explore whole run as a pass over everything, the other rows' "
                         "running tokens by themselves (SLM.split): the same numbers; a sync a pass")
    ap.add_argument("--one-back", action=argparse.BooleanOptionalAction, default=True,
                    help="every read of a step's overlays shares one backward (Overlay.one_back via compiled-safe slm::bag_hook): "
                         "eliminates ~20 full 100 MB overlay gradient zero+add passes per step, the same numbers")
    ap.add_argument("--triton-overlap", action=argparse.BooleanOptionalAction, default=memory.TRITON,
                    help="on a GPU with Triton: enable custom Triton kernels (memory.TRITON, SLM_TRITON=0 in the environment: off)")
    ap.add_argument("--compile-rows", action=argparse.BooleanOptionalAction, default=True,
                    help="on a GPU: compile the pass of tokens run by themselves in training (`beyond`, the later passes of a batch of "
                         "stories) for any number of them (SLM.quick_rows; the same numbers to rounding, timed 20 November)")
    ap.add_argument("--alone", type=float, default=SLM.alone,
                    help="a pass after the first is run for its running tokens by themselves where they are at most this share of the batch "
                         "(stories, scoring, and with --split-rows the rows that do not explore): the same numbers either way")
    ap.add_argument("--alone-fed", type=float, default=SLM.alone_fed,
                    help="with a model's given positions held to one pass (Config.fed_once, a new model's): in a batch of tasks a pass after the "
                         "first is run for its running tokens by themselves where they are at most this share of the batch (SLM.alone_fed; "
                         "0: never): the same numbers either way")
    ap.add_argument("--thin-fed", action=argparse.BooleanOptionalAction, default=SLM.thin_fed,
                    help="with Config.fed_once: in a batch of tasks where more than --alone-fed of the tokens run a pass after the first, the "
                         "pass's blocks run over everything and only the running tokens work out the memory's key code (SLM.thin_fed): the "
                         "same numbers either way")
    ap.add_argument("--thin-once", action=argparse.BooleanOptionalAction, default=SLM.thin_once,
                    help="with --thin-fed: the running tokens are looked up once, at pass 1, and kept for passes 2-7, those that stop since "
                         "held as they are (SLM.thin_once): six waits for the card fewer a step, the same numbers to rounding")
    ap.add_argument("--thin-mlp", action=argparse.BooleanOptionalAction, default=True,
                    help="with --thin-fed: the MLPs of those passes also run for the running tokens alone, the attention over everything "
                         "(SLM.thin_mlp; as every scored run of E1 and E2 trained): the same numbers to rounding. Scoring keeps it off")
    ap.add_argument("--read-cost", type=float, default=1e-3,
                    help="with a model's read gate (Config.mem_gate, a new model's): the loss's cost of a read, times the mean read "
                         "probability of the running tokens at the passes after the first")
    ap.add_argument("--calm-draws", action=argparse.BooleanOptionalAction, default=True,
                    help="draw `calm` for every batch, as before. --no-calm-draws: only where its draw is read (not a batch of stories, where every "
                         "token is calm, nor one where no token can be): fewer random numbers, so the draws after them move (a review's E2-2; the "
                         "same distribution, other draws)")
    ap.add_argument("--compile-dynamic", action="store_true", help="compile the pass with open sizes from the start: one graph for every batch length")
    ap.add_argument("--compile-graphs", action="store_true", help="replay training's uncheckpointed dense pass (`quick`, n_loop < 3) as CUDA graphs "
                    "(torch.compile mode reduce-overhead; n_loop >= 3 uses `quick_think_ckpt` without graph capture)")
    ap.add_argument("--compile-prelude", action=argparse.BooleanOptionalAction, default=True,
                    help="compile the blocks before the loop too, for training (the same numbers, timed 20 November)")
    ap.add_argument("--compile-coda", action=argparse.BooleanOptionalAction, default=True,
                    help="compile the blocks after the loop too, for training (SLM.quick_coda_kv, quick_coda_rows; 20 November)")
    ap.add_argument("--muon-fused", action=argparse.BooleanOptionalAction, default=True,
                    help="Muon's step with torch.optim.Muon's math in a few launches (train.Muon: the matrices of one shape as one batch; "
                         "20 November). --no-muon-fused: torch.optim.Muon's own step")
    ap.add_argument("--compile-muon", action=argparse.BooleanOptionalAction, default=DEFAULT_COMPILE_MUON,
                    help="with --muon-fused, on a GPU: its Newton-Schulz compiled too (default True; --no-compile-muon to disable)")
    ap.add_argument("--muon-alg", choices=("ns5", "polar5", "aol4"), default="ns5",
                    help="Muon orthogonalization schedule: ns5=standard 5-step quintic NS (default, exact), "
                         "polar5=Polar Express 5-step minimax polynomial (same speed, 2.1x tighter orthogonality), "
                         "aol4=Turbo-Muon AOL preconditioner + 4-step NS (-0.59ms OPT)")
    ap.add_argument("--compile-workers", type=int, default=None,
                    help="processes that compile the kernels at a start (default: 1 locally, 8 with --colab). 1 is the home machine's limit "
                         "(each is a process of its own; one for every core ran 15 GB of memory out). Where memory is free, 8 take about a "
                         "quarter off a cold start (Colab, 20 November: 3 min 48 s against 4 min 59 s for a start and 300 steps); 24 add nothing")
    ap.add_argument("--head-block", type=int, default=HEAD["block"], help="rows the loss head scores at a time (slm.model.HEAD): the same numbers to rounding")
    ap.add_argument("--head-fold", action=argparse.BooleanOptionalAction, default=HEAD["fold"],
                    help="the head takes each row's coefficient into its gradient once, inside the softmax kernel (slm.model.HEAD): the same numbers to rounding")
    # U4b, U2 & N325 (D164 / N313 / N325): off unless given; a checkpoint keeps its own.
    ap.add_argument("--anchor", action=argparse.BooleanOptionalAction, default=None,
                    help="U4b: add anchor * x_prelude at the start of every loop pass (+d weights, starts at 0)")
    ap.add_argument("--lanes", type=int, metavar="K",
                    help="N325: mHC multi-lane loop residual streams (1 = off; 4 = 3 private scratchpad lanes, +4,047 base weights at d=192)")
    ap.add_argument("--step-drop", type=float, metavar="P",
                    help="U2(a): from Stage 2 on, withhold each intermediate step of a chain with chance P")
    ap.add_argument("--whole-drop", type=float, metavar="P",
                    help="N313 #3: from Stage 2 on, withhold every step of a multi-step chain with chance P (chain runs as long, graded on final answer)")
    ap.add_argument("--self-feed", type=float, metavar="P",
                    help="U2(b): from Stage 2 on, this share of chains read back their own argmax thought/place straight-through")
    # U1-H (N334): observable pass-0 entropy exploration + calm-only PonderNet on open text (off unless given).
    ap.add_argument("--ponder-calm", type=float, metavar="BETA",
                    help="U1-H: PonderNet price (nats/pass) on calm/open-text tokens (task halt untouched); default 0.005 when --explore-ent > 0 on a new model, else 0 (off)")
    ap.add_argument("--explore-ent", type=float, metavar="SHARE",
                    help="U1-H: on open-text batches, force the top SHARE highest pass-0 entropy H(p0) tokens through passes 1..HARD_PASSES")
    ap.add_argument("--explore-rand", type=float, metavar="SHARE",
                    help="U1-H: on open-text batches, also force SHARE of remaining tokens through passes 1..HARD_PASSES for easy-token gate calibration")
    ap.add_argument("--hard-passes", type=int, default=SLM.HARD_PASSES, metavar="N",
                    help="U1-H: forced extra passes (1..N) for uncertain/random open-text exploration tokens (default 1, D307; 2 = legacy)")
    ap.add_argument("--pass0-full", choices=("stories", "calm"),
                    help="U1-H: pass 0 keeps its full token loss weight on calm tokens when going past pass 0")
    ap.add_argument("--calm-later", type=float, metavar="W",
                    help="U1-H2: weight on calm passes r>=1 (in units of w/w.sum(), requires --pass0-full; 0: default 1/n share)")
    # Loop-3 reasoning upgrades (D183+): off unless given; a checkpoint keeps its own.
    ap.add_argument("--halt-best", action=argparse.BooleanOptionalAction, default=None,
                    help="compare each pass against best strictly later pass (not ce[-1]); cost-sensitive BCE on calm (no vanishing grad)")
    ap.add_argument("--halt-delta", action=argparse.BooleanOptionalAction, default=None,
                    help="U4c: halt gate sees relative state change (x_r - x_{r-1})/x_rms and its norm (+d+1 weights, exact 0 at init)")
    ap.add_argument("--step-gate", type=int, metavar="R",
                    help="low-rank fixed-point residual gate width on passes r>=1 (0 = off; e.g. 16 = +6,336 weights)")
    ap.add_argument("--attn-gate", action=argparse.BooleanOptionalAction, default=None,
                    help="Qwen head-wise sigmoid gate on SDPA output (+5,018 weights, near-identity init sigmoid(4.0)=0.982)")
    ap.add_argument("--v-res", action=argparse.BooleanOptionalAction, default=None,
                    help="ResFormer value residuals: mix pre[0] values into pre[1:] and loop[:] (+6 weights, exact 0 at init)")
    ap.add_argument("--explore-mode", choices=("ent", "p2"), default=None,
                    help="U1-H open-text uncertainty metric: ent=Shannon entropy H(p0), p2=runner-up probability p_(2)")
    ap.add_argument("--loop-mid-kv", action=argparse.BooleanOptionalAction, default=None,
                    help="align loop[1:] frozen K/V: stopped tokens expose their last loop[i-1] output instead of x_frozen+passes[r] (0 weights)")
    ap.add_argument("--pre-canon", action=argparse.BooleanOptionalAction, default=None,
                    help="Prelude-only width-4 causal depthwise conv residual (Allen-Zhu Canon-A, +1,536 weights, exact 0 at init)")
    # v4/delib upgrades: off unless given; a checkpoint keeps its own.
    ap.add_argument("--step-gate-dx", action=argparse.BooleanOptionalAction, default=None,
                    help="update-aware step_gate: also sees rms_norm(x_new - x) (+d*step_gate weights, exact 0 at init)")
    ap.add_argument("--calm-focus", action=argparse.BooleanOptionalAction, default=None,
                    help="calm_later pass r>=1 token loss excludes u1_rand easy tokens & weights by normalized pass-0 uncertainty")
    ap.add_argument("--rand-is", type=float, metavar="CAP",
                    help="IS weight cap for u1_rand easy calibration tokens in calm halt (0 = legacy 20.0 if halt_best else 2.0)")
    ap.add_argument("--gate-drop", type=float, metavar="P",
                    help="training-only: share of explore_ent open-text tokens bypassing step_gate (alpha=1.0) to prevent dead-gate collapse")
    ap.add_argument("--point-mid", action=argparse.BooleanOptionalAction, default=None,
                    help="v5: span-mean pointer readback over [p0..p1] (+d weights, exact 0.0 identity warm-start)")
    ap.add_argument("--lane-k", type=int, metavar="K",
                    help="v6 xHC sparse-update lanes: 0 = dense update of all lanes-1 private lanes; 0 < K < lanes-1 = top-K sparse write (dense read)")
    ap.add_argument("--pass-attn", type=int, metavar="R",
                    help="v6 Pass-AttnRes: low-rank dim R softmax depth attention over x_pre + last 3 passes (0 = off; 32 = +12,480 weights at d=192)")
    ap.add_argument("--pass-attn-heads", type=int, metavar="H",
                    help="MHAR (arXiv:2607.27230): H per-subspace depth-attention heads for Pass-AttnRes / Loopback (+0 weights; default 1)")
    ap.add_argument("--loopback", action=argparse.BooleanOptionalAction, default=None,
                    help="Loopback (arXiv:2611.07226): delta-decoupled Pass-AttnRes over norm(delta) with learned geometric decay + prelude bias")
    ap.add_argument("--chunk", type=int, metavar="C",
                    help="chunk size C (exact attention + pointer window = C..2C tokens; 0 extra weights; default 128)")
    ap.add_argument("--point-ctx", action=argparse.BooleanOptionalAction, default=None,
                    help="v7: ±1 causal boundary context around pointed span [p0-1, p1+1] (+2*d weights, exact 0.0 identity warm-start)")
    ap.add_argument("--aim-mlp", type=int, metavar="R",
                    help="v8: ReLU^2 residual MLP dim R before pointer query `aim` (+2*d*R weights, exact 0.0 identity warm-start; 0 = off)")
    ap.add_argument("--point-pos", action=argparse.BooleanOptionalAction, default=None,
                    help="v10: query-conditioned 8-band log+linear relative-distance bias in `SLM.aims` (+16*d+16 weights, exact 0.0 at init)")
    ap.add_argument("--point-pos-cap", type=float, metavar="C",
                    help="v10: zero-mean + `C * tanh(pb / C)` + re-center on `aim_pos` over valid window (0 = unbounded)")
    ap.add_argument("--point-pos-drop", type=float, default=0.0, metavar="P",
                    help="v10: training-only stochastic dropout of `aim_pos` bias per query (0.0 at eval)")
    ap.add_argument("--point-span", action=argparse.BooleanOptionalAction, default=None,
                    help="v11: query-conditioned 8-band log+linear span-length bias on `w - first` in `score[:, 1]` (+8*d+8 weights, exact 0.0 at init)")
    ap.add_argument("--point-span-mono", action=argparse.BooleanOptionalAction, default=None,
                    help="v13: non-oscillating multi-scale decaying basis for `aim_span` (+0 extra weights; eliminates Fourier rebound at d=64..128)")
    ap.add_argument("--point-vis", action=argparse.BooleanOptionalAction, default=None,
                    help="v23: 2-channel signed query-conditioned visited-span pointer bias [v_prev, v_hist] (+4*d+4 weights, exact 0.0 at init)")
    ap.add_argument("--point-vis-cap", type=float, default=None, metavar="CAP",
                    help="v23/v25: tanh soft clamp on `_aim_vis_bias` (default 1.0 calibrated tie-breaker cap)")
    ap.add_argument("--lex-ent", type=int, metavar="K", default=None,
                    help="v14: pre-loop signed-CountSketch lexical entity overlay size K (0 = off; 1024 = +37,444 base weights at d=192, dv=64, exact 0.0 at init)")
    ap.add_argument("--lex-eta-min", type=float, default=None, metavar="LO",
                    help="minimum LexEntOverlay write step gain in [0, 1): gain = LO + (2 - LO)*sigmoid(eta) (0 = legacy [0, 2]; 0.6 prevents eta collapse, +0 weights)")
    ap.add_argument("--lex-ent-stage2", action=argparse.BooleanOptionalAction, default=True,
                    help="v15: keep LexEntOverlay bypassed during Stage 1 (step <= second_at, zero compute & exact init) and activate at Stage 2 when LONG_OOW begins")
    ap.add_argument("--task-ls", type=float, default=0.0, metavar="E",
                    help="v9: training-only label smoothing on task token/thought CE (strictly 0.0 on open text/stories; 0 = off)")
    ap.add_argument("--task-zloss", type=float, default=0.0, metavar="Z",
                    help="v12: training-only logit z-loss Z*logsumexp(logits)^2 on task token/thought CE (strictly 0.0 on open text/stories; 0 = off)")
    ap.add_argument("--task-zloss-s1", type=float, default=None, metavar="Z",
                    help="v16: optional Stage-1 (step <= second_at) logit z-loss override (default None = use --task-zloss throughout)")
    ap.add_argument("--point-ls", type=float, default=0.0, metavar="E",
                    help="v9: training-only masked label smoothing on pointer CE over valid window + nowhere (0 = off)")
    ap.add_argument("--aim-drop", type=float, default=0.0, metavar="P",
                    help="v9: training-only dropout inside pointer query `_aim_q` & `aim_mlp` (0.0 at eval & on open text)")
    ap.add_argument("--story-says", action=argparse.BooleanOptionalAction, default=True,
                    help="supervise `says` gate to 0 on open-text (`rest` & interleaved chat) tokens (default True; --no-story-says leaves thoughts unforced on open text)")
    ap.add_argument("--mix-chat", type=float, default=0.0, metavar="SHARE",
                    help="share of task conversations that interleave real chat turns from --stories inside the same sequence (default 0.0)")
    ap.add_argument("--think-story", type=float, default=0.0, metavar="SHARE",
                    help="share of rationale-bearing open-text QA turns (GSM8K/e-SNLI/QASC/SciQ) wrapped in <think>...<end> (default 0.0)")
    ap.add_argument("--init-think", action="store_true",
                    help="on --resume from a pre-THINK checkpoint, rescale emb.weight[THINK] to protocol norm and zero its carried Adam moments")
    ap.add_argument("--add-symbols", action="store_true",
                    help="add slm.tok.SYMBOLS (e.g. '->') to the word table (via grow on --resume; +0 base weights)")
    ap.add_argument("--p-sheet", type=float, default=0.0, metavar="SHARE",
                    help="Stage-2 share of dedicated cleared-context fact-sheet recall batches (split 50/50 from stories and tasks; default 0.0)")
    ap.add_argument("--p-oov-task", type=float, default=-1.0, metavar="SHARE",
                    help="D231 Phase 2: share of Stage-2 task batches using byte-spelled OOV-in-task reasoning with <load>def_x_y<end> + thoughts (-1 = auto 0.12 when --p-sheet > 0 and OOV defs exist; 0 = off)")
    ap.add_argument("--wiki-sheets", default=None, metavar="PATH",
                    help="optional SQuAD-style QA text file for wiki_sheet recall batches (default: SQuAD v2 slice of --stories)")
    ap.add_argument("--retro-bind", type=int, default=None, metavar="D",
                    help="v17 (D230): causal retrospective pointer-gathered dM binder head dim (0 = off; 64 = +55,617 base weights, FlashAttention-2 native)")
    ap.add_argument("--retro-heads", type=int, default=None, metavar="H",
                    help="v18 (D235): number of independent retrospective pointer heads (default 1; 2 x 64 = +55,617 over v17)")
    ap.add_argument("--mem-read-heads", type=int, default=None, metavar="H",
                    help="v19: parallel dM read query heads (default 1; 2 = +q_extra/+o_extra decoupled read head, zero write gate)")
    ap.add_argument("--multi-sweep", action="store_true",
                    help="v19/v26: train sheet `compact_sets` across sweeps in {1 (75%), 2 (12.5%), 4 (12.5%)} (reuses `plan`, +0 weights)")
    ap.add_argument("--set-decay", type=float, default=None, metavar="D",
                    help="fraction decayed from dM right before adding each loaded memory set via <load>: dM <- (1 - D)*dM + set (+0 weights; default 0.0)")
    ap.add_argument("--mem-decay", type=float, default=None, metavar="D",
                    help="per-chunk decay fraction applied to dM right before consolidating a conversation chunk (static write_set untouched; +0 weights; default 0.0)")
    ap.add_argument("--lex-decay", type=float, default=None, metavar="D",
                    help="per-chunk decay fraction applied to LexEntOverlay.dM right before folding chunk s-2 (+0 weights; default 0.0)")
    ap.add_argument("--story-max", type=int, default=4096, metavar="L",
                    help="max sequence length cap for open-text story batches (default 4096; previously hard-capped at 1024)")
    ap.add_argument("--swa-cooldown", action="store_true",
                    help="Stage-3 SWA (N370): accumulate CPU weight average over the second half of cooldown (steps - fall//2 .. steps) into OUT/swa/")
    ap.add_argument("--swa-from", type=int, default=0, metavar="STEP",
                    help="accumulate CPU weight average (SWA) from STEP to --steps into OUT/swa/ (overrides --swa-cooldown; 0 = off)")
    ap.add_argument("--swa-every", type=int, default=100, metavar="N",
                    help="with --swa-cooldown / --swa-from: sample weights into the SWA running sum every N steps (default: 100)")
    ap.add_argument("--normuon", action=argparse.BooleanOptionalAction, default=False,
                    help="NorMuon (arXiv:2510.05491): neuron-wise second-moment normalization + norm preservation after Muon Newton-Schulz (+0 base weights)")
    ap.add_argument("--normuon-beta2", type=float, default=0.95, metavar="B",
                    help="second-moment EMA decay beta2 for --normuon (default: 0.95)")
    ap.add_argument("--doc-mask", action=argparse.BooleanOptionalAction, default=False,
                    help="training-only document-boundary masking across packed story docs (FlexAttention + pre_canon + Overlay dM + LexEntOverlay; +0 base weights)")
    ap.add_argument("--block-attn-res", action=argparse.BooleanOptionalAction, default=None,
                    help="Moonshot Block Attention Residuals across pre blocks and coda blocks (+(n_pre+coda)*d base weights, zero-init)")
    ap.add_argument("--moe-experts", type=int, default=None, metavar="E",
                    help="Sparse ReLU^2 MoE routed experts in pre[1:] & coda[:] (0 = off; e.g. 8)")
    ap.add_argument("--moe-top-k", type=int, default=None, metavar="K",
                    help="routed MoE experts active per token (default: 2)")
    ap.add_argument("--moe-dim", type=int, default=None, metavar="D",
                    help="hidden width per routed MoE expert (default: 512)")
    ap.add_argument("--moe-shared", type=int, default=None, metavar="D",
                    help="always-on shared MoE expert hidden width (default: 512; 0 = none)")
    ap.add_argument("--moe-pre0", action=argparse.BooleanOptionalAction, default=None,
                    help="if set, also make pre[0] an MoE block (default False keeps pre[0] dense like Gemini 4 Neon)")
    ap.add_argument("--moe-loop", action=argparse.BooleanOptionalAction, default=None,
                    help="if set, also make loop[:] MoE blocks when --moe-experts > 0 (Inkling-style per-pass re-routing)")
    ap.add_argument("--loop-split-gates", type=int, default=None, metavar="R",
                    help="Inkling-style low-rank split cross-pass conditioning gates (Q, K, V, MLP) on loop passes r >= 1 (0 = off; e.g. 64)")
    ap.add_argument("--loop-regimes", type=int, default=None, metavar="R",
                    help="MiMiMo expert-tied untied loop pass regimes: 1 = standard tied loop (default), 3 = untied attention/norms/routers for passes 0, 1, 2+ with 100%% tied MoE/FFN experts")
    ap.add_argument("--no-clone-loop-optim", action="store_true",
                    help="when growing --loop-regimes on --resume, leave extra-regime optimizer moments cold instead of cloning independent copies from the source regime")
    ap.add_argument("--aux-sample", type=float, default=1.0, metavar="P",
                    help="unbiased subsampling share of pass-0 prompt-auxiliary targets (0 < w <= 0.15) with 1/P weight scaling; retains 100%% of answer/reasoning/prose targets (default: 1.0)")
    ap.add_argument("--sparse-coda", action=argparse.BooleanOptionalAction, default=False,
                    help="compute full KV in final coda[-1] but run Q/SDPA/proj/MoE only on supervised rows when <75%% of batch tokens are supervised (default: False)")
    ap.add_argument("--moe-bias-rate", type=float, default=1e-3, metavar="G",
                    help="auxiliary-loss-free router bias update rate per optimizer step (default: 1e-3)")
    ap.add_argument("--then", metavar="OPTIONS",
                    help="when this run ends, run train.py with these options (one string) in this process, on this model: the second stage after the "
                         "first, with no new process, compile or loader start; its --resume must be this run's checkpoint. The same numbers as "
                         "a second process (19 November, build/es1)")
    ap.add_argument("--then-log", metavar="FILE", help="with --then: where the second run's output goes (appended), as a second process's would")
    return ap


def parse_args(argv=None):
    """Parse `train.py` CLI args with optional `--config PATH` JSON preset layering (explicit CLI flags always override)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", action="append", default=[])
    known, _ = pre.parse_known_args(argv)
    ap = build_parser()
    if known.config:
        valid_dests = {act.dest for act in ap._actions if act.dest != "help"}
        merged = {}
        for cfg_path in known.config:
            data = json.loads(Path(cfg_path).read_text())
            if not isinstance(data, dict):
                raise ValueError(f"--config {cfg_path} must contain a JSON object")
            bad = sorted(k for k in data if not k.startswith("_") and k not in valid_dests)
            if bad:
                raise ValueError(f"unknown key(s) in --config {cfg_path}: {', '.join(bad)}")
            for k, v in data.items():
                if not k.startswith("_"):
                    merged[k] = v
        ap.set_defaults(**merged)
    return ap.parse_args(argv)


def main(argv=None, carried=None):
    """A run of training. argv: its options (None: the command line's). carried: the model the run before ended with, in this
    process (`--then`): it takes the place of the model this run builds from --resume, as the same object, so that what was
    compiled for it is not compiled again. Everything else is made as a fresh process makes it: the checkpoint is read and a
    model built from it (the random numbers drawn on the way are those of a fresh process), then its weights, which are the
    carried model's to the bit, are put into the carried one."""
    a = parse_args(argv)
    default_swap = resolve_runtime(a)
    if a.config:
        print(f"config: {', '.join(a.config)}", flush=True)
    # Set Inductor compile-thread env BEFORE any torch._inductor import (avoids 16x450MB compile_worker storm on 15 GB host!)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(a.compile_workers))

    last = a.stop_at or a.steps
    assert a.start_step >= 0 and a.stop_at >= 0, "--start-step and --stop-at cannot be negative"
    assert not a.start_step or a.resume, "--start-step continues a checkpoint: give --resume"
    if a.start_step >= last:
        print(f"already at step {a.start_step} (target {last}): nothing to do", flush=True)
        if a.then:  # the next run still goes, from its own --resume (this run's last checkpoint), as no model is carried
            then(a, None)
        return
    torch.manual_seed(a.seed + a.start_step)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":  # fail loudly at the cap rather than spill into shared memory and crawl
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    old = load(a.resume, dev) if a.resume else None
    if a.grow:
        assert old and len(old.tok), "--grow adds words to a trained model with word tokens: give --resume"
        had, old = len(old.tok), grow(old, Path(a.grow).read_text().split())
        print(f"{len(old.tok) - had:,} new words, {len(old.tok):,} in all")
    if a.add_symbols and old and len(old.tok) and not getattr(old.tok, "is_unigram", False):
        missing = [s for s in SYMBOLS if s not in old.tok]
        if missing:
            had, old = len(old.tok), grow(old, missing)
            print(f"added {len(missing)} symbol token(s) {missing} to vocab table ({had:,} -> {len(old.tok):,}, +0 base weights)", flush=True)
    vocab_src = a.unigram or a.words
    tok = old.tok if old else Vocab.load_file(vocab_src) if vocab_src else Vocab()
    if a.add_symbols and not old and len(tok) and not getattr(tok, "is_unigram", False):
        missing = [s for s in SYMBOLS if s not in tok]
        if missing:
            tok = Vocab(tok.words + missing)
    # The second stage: longer chains, the read inside a chunk. A fine-tune is in it from the start, and so is a run carried on past
    # where it begins. Default Stage-1 length caps at 14,000 steps (D248) so 32k-40k runs spend extra budget in Stage 2.
    if a.second_at is not None:
        second_at = a.second_at
    elif a.reach_from is not None:
        second_at = round(a.reach_from * a.steps)
    else:
        second_at = min(14000, round((7 / 13) * a.steps))
    tune, second, fall = stages(a.resume, a.start_step, a.steps, second_at, a.fall)
    assert 0 <= fall <= a.steps and 0 < a.floor <= 1, "--fall: at most --steps; --floor: in (0, 1]"
    if a.warmup is None:
        a.warmup = 100 if tune else 500
    cfg = build_config(a, tok, old=old, second=second, default_swap=default_swap)
    if a.colab:
        print(f"colab preset (D218): batch_tokens={a.batch_tokens} lr={a.lr:g} swap={a.swap} workers={a.workers} compile_workers={a.compile_workers} gpu_gb={a.gpu_gb:g}", flush=True)
    assert cfg.chunk >= 16 and all(L % cfg.chunk == 0 for L in a.lens), f"--chunk ({cfg.chunk}) must divide every length in --lens ({a.lens})"
    assert a.batch_tokens >= max(a.lens), f"--batch-tokens ({a.batch_tokens}) must be >= max(--lens) ({max(a.lens)})"
    assert all(min(L, a.story_max) % cfg.chunk == 0 for L in a.lens), f"--chunk ({cfg.chunk}) must divide min(L, --story-max={a.story_max}) for every L in --lens ({a.lens})"
    assert cfg.retro_bind == 0 or (cfg.retro_bind > 0 and cfg.retro_bind % 8 == 0 and cfg.retro_bind <= 128), \
        f"--retro-bind ({cfg.retro_bind}) must be 0 or a multiple of 8 in [8, 128]"
    assert cfg.retro_heads >= 1, f"--retro-heads ({cfg.retro_heads}) must be >= 1"
    assert cfg.mem_read_heads >= 1, f"--mem-read-heads ({cfg.mem_read_heads}) must be >= 1"
    for _dn in ("set_decay", "mem_decay", "lex_decay"):
        _dv = float(getattr(cfg, _dn))
        assert 0.0 <= _dv < 1.0, f"--{_dn.replace('_', '-')} ({_dv}) must be in [0.0, 1.0)"
    assert a.story_max >= cfg.chunk, f"--story-max ({a.story_max}) must be >= --chunk ({cfg.chunk})"
    assert cfg.aim_mlp >= 0 and (not cfg.aim_mlp or cfg.point > 0), "--aim-mlp requires --point > 0 and R >= 0"
    assert a.hard_passes >= 1, "--hard-passes must be >= 1"
    assert not cfg.point_pos or cfg.point > 0, "--point-pos requires --point > 0"
    assert not cfg.point_span or cfg.point > 0, "--point-span requires --point > 0"
    assert not cfg.point_span_mono or cfg.point_span, "--point-span-mono requires --point-span"
    assert not cfg.point_vis or cfg.point > 0, "--point-vis requires --point > 0"
    assert cfg.point_vis_cap >= 0.0, "--point-vis-cap must be >= 0"
    assert cfg.point_pos_cap >= 0.0 and (not cfg.point_pos_cap or cfg.point_pos or cfg.point_span), "--point-pos-cap >= 0 and requires --point-pos or --point-span"
    assert cfg.lex_ent == 0 or (cfg.lex_ent > 0 and cfg.lex_ent % 8 == 0 and ((cfg.lex_ent // 8) & ((cfg.lex_ent // 8) - 1)) == 0), \
        "--lex-ent must be 0 or a positive multiple of 8 with power-of-2 block size (e.g. 1024)"
    assert cfg.lanes >= 1, "--lanes: at least 1"
    assert cfg.lane_k == 0 or (cfg.lanes > 1 and 0 < cfg.lane_k < cfg.lanes - 1), "--lane-k: 0 or in 1..lanes-2"
    assert cfg.pass_attn >= 0, "--pass-attn: >= 0"
    assert cfg.pass_attn_heads >= 1 and cfg.d % cfg.pass_attn_heads == 0, "--pass-attn-heads must be >= 1 and divide --d"
    assert not cfg.loopback or cfg.pass_attn > 0, "--loopback requires --pass-attn > 0"
    assert not cfg.pass_attn or cfg.pass_attn % cfg.pass_attn_heads == 0, "--pass-attn must be divisible by --pass-attn-heads"
    assert cfg.loop_split_gates >= 0, "--loop-split-gates must be >= 0"
    assert not cfg.moe_loop or cfg.moe_experts > 0, "--moe-loop requires --moe-experts > 0"
    assert 0.0 < a.aux_sample <= 1.0, "--aux-sample must be in (0, 1]"
    assert cfg.spell_dim >= 0, "--spell-dim must be >= 0"
    assert not cfg.spell_out or cfg.spell_dim > 0, "--spell-out requires --spell-dim > 0"
    assert cfg.spell_slots >= 1, "--spell-slots must be >= 1"
    assert cfg.step_gate >= 0 and cfg.rand_is >= 0 and 0 <= cfg.gate_drop <= 1, "--step-gate, --rand-is: >= 0; --gate-drop in [0, 1]"
    assert not cfg.step_gate_dx or cfg.step_gate > 0, "--step-gate-dx requires --step-gate > 0"
    assert not cfg.point_mid or cfg.point > 0, "--point-mid requires --point > 0"
    assert not cfg.point_ctx or cfg.point > 0, "--point-ctx requires --point > 0"
    assert a.swa_from >= 0 and a.swa_every >= 1, "--swa-from >= 0, --swa-every >= 1"
    assert not a.swa_cooldown or a.swa_from or fall > 0, "--swa-cooldown requires --fall > 0 (or give --swa-from STEP)"
    swa_from = a.swa_from or (max(1, a.steps - fall // 2) if a.swa_cooldown else 0)
    assert 0 <= cfg.step_drop < 1 and 0 <= cfg.whole_drop < 1 and 0 <= cfg.self_feed <= 1, \
        "--step-drop, --whole-drop, --self-feed: shares"
    assert cfg.ponder_calm >= 0 and 0 <= cfg.explore_ent < 1 and 0 <= cfg.explore_rand < 1 and cfg.calm_later >= 0, \
        "--ponder-calm, --calm-later: >= 0; --explore-ent, --explore-rand: shares in [0, 1)"
    assert not ((cfg.explore_ent or cfg.explore_rand) and a.compile == "whole" and dev == "cuda"), "--explore-ent/--explore-rand: not with --compile whole"
    assert not old or old.c.max_loops <= cfg.max_loops
    model = SLM(cfg).to(dev)
    model.tok = tok
    if old:
        state = old.state_dict()
        more = cfg.max_loops - old.c.max_loops  # a checkpoint with fewer passes gets the new ones as copies of its last
        state["passes"] = torch.cat((state["passes"], state["passes"][-1:].expand(more, -1)))
        # A checkpoint from before the loop said several tokens a pass, or read them back, starts those parts as a new model does.
        fresh = model.state_dict()
        for k in ("order", "flip", "fed", "says.weight", "says.bias"):  # with a different number of slots, the ones both have are kept
            if k in state and k in fresh and state[k].shape != fresh[k].shape:
                n = min(len(state[k]), len(fresh[k]))
                state[k] = torch.cat((state[k][:n], fresh[k][n:]))
        widened = 0
        widened_lanes = False
        merged = {}
        S_old = old.c.lanes - 1
        S_new = cfg.lanes - 1
        reset_span_mono = bool(cfg.point_span and old.c.point_span and old.c.point_span_mono != cfg.point_span_mono)
        for k, v in fresh.items():
            if reset_span_mono and k.startswith("aim_span."):
                # Basis changed (Fourier <-> monotonic): exact 0.0 identity warm-start on aim_span
                merged[k] = v.clone()
            elif k in state and state[k].shape == v.shape:
                merged[k] = state[k]
            elif k in state and k.endswith(".fc.weight") and state[k].ndim == 2 and state[k].shape[1] == v.shape[1] and state[k].shape[0] < v.shape[0]:
                # Exact zero-init MLP widening: preserve old neurons [:m_old], keep random init on new [m_old:] to break symmetry
                w_new = v.clone()
                w_new[:state[k].shape[0]] = state[k]
                merged[k] = w_new
                widened += 1
            elif k in state and k.endswith(".out.weight") and state[k].ndim == 2 and state[k].shape[0] == v.shape[0] and state[k].shape[1] < v.shape[1]:
                # Exact 0.0 identity warm-start on new out columns [:, m_old:] so step 0 matches checkpoint bit-for-bit
                w_new = torch.zeros_like(v)
                w_new[:, :state[k].shape[1]] = state[k]
                merged[k] = w_new
            elif k == "mhc_in" and k in state and S_old > 0 and S_new > S_old:
                # Preserve old lanes [:S_old], zero-init new lanes [S_old:] -> 0.0 read perturbation from new lanes at step 0
                w_new = torch.zeros_like(v)
                w_new[:S_old] = state[k]
                merged[k] = w_new
                widened_lanes = True
            elif k == "mhc_out" and k in state and S_old > 0 and S_new > S_old:
                w_new = v.clone()
                w_new[:S_old] = state[k]
                merged[k] = w_new
            elif k == "mhc_gate.weight" and k in state and S_old > 0 and S_new > S_old:
                w_old = state[k]
                w_new = torch.zeros_like(v)
                w_new[:S_old] = w_old[:S_old]
                w_new[S_new:S_new + S_old] = w_old[S_old:2 * S_old]
                merged[k] = w_new
            elif k == "mhc_gate.bias" and k in state and S_old > 0 and S_new > S_old:
                b_old = state[k]
                b_new = torch.zeros_like(v)
                b_new[:S_old] = b_old[:S_old]
                b_new[S_new:S_new + S_old] = b_old[S_old:2 * S_old]
                if cfg.lane_k > 0:
                    # Non-destructive sparse xHC warm-start: keep trained old lanes in top-k at step 0 while new lanes wake smoothly
                    b_new[S_new + S_old:2 * S_new] = -2.0
                merged[k] = b_new
            elif k in ("ares_q.weight", "ares_k.weight") and k in state and state[k].ndim == 2 and state[k].shape[0] < v.shape[0] and state[k].shape[1] == v.shape[1]:
                # N569: widen pass_attn per head with exact 0.0 logit parity ((hd_new/hd_old)**0.25 scale, zero-init new k dims)
                nh = cfg.pass_attn_heads
                hd_old, hd_new = state[k].shape[0] // nh, v.shape[0] // nh
                w_new = torch.zeros_like(v) if k == "ares_k.weight" else v.clone()
                scale = (hd_new / hd_old) ** 0.25
                for hi in range(nh):
                    w_new[hi * hd_new : hi * hd_new + hd_old] = state[k][hi * hd_old : (hi + 1) * hd_old] * scale
                merged[k] = w_new
            elif k in ("step_down.weight", "step_dx.weight") and k in state and state[k].ndim == 2 and state[k].shape[0] < v.shape[0] and state[k].shape[1] == v.shape[1]:
                w_new = v.clone() if k == "step_down.weight" else torch.zeros_like(v)
                w_new[:state[k].shape[0]] = state[k]
                merged[k] = w_new
            elif k == "step_up.weight" and k in state and state[k].ndim == 2 and state[k].shape[1] < v.shape[1] and state[k].shape[0] == v.shape[0]:
                w_new = torch.zeros_like(v)
                w_new[:, :state[k].shape[1]] = state[k]
                merged[k] = w_new
            elif k == "none" and k in state and state[k].ndim == 1 and state[k].shape[0] < v.shape[0]:
                w_new = torch.zeros_like(v)
                w_new[:state[k].shape[0]] = state[k]
                merged[k] = w_new
            elif k == "mem.retro_k.weight" and k not in state and "mem.q.weight" in state and state["mem.q.weight"].shape[1] == v.shape[1] and v.shape[0] % state["mem.q.weight"].shape[0] == 0:
                # Warm-start retro_k inside the trained `mem.q` key subspace so sparse top-k codes overlap from step 0
                reps = v.shape[0] // state["mem.q.weight"].shape[0]
                merged[k] = state["mem.q.weight"].repeat(reps, 1).clone()
            elif k == "mem.q_extra.weight" and "mem.q.weight" in state and state["mem.q.weight"].shape[1] == v.shape[1] and v.shape[0] % state["mem.q.weight"].shape[0] == 0 and (k not in state or state[k].shape[0] < v.shape[0]):
                # Warm-start extra read queries (1->H or H_old->H_new) near trained `mem.q` key manifold with symmetry-breaking noise
                reps = v.shape[0] // state["mem.q.weight"].shape[0]
                q0 = state["mem.q.weight"].repeat(reps, 1).clone()
                noise = torch.randn_like(q0) * (q0.std().clamp(min=1e-3) * 0.45)
                w_new = q0 * 0.8 + noise
                if k in state and state[k].shape[1] == v.shape[1]:
                    w_new[:state[k].shape[0]] = state[k]
                merged[k] = w_new
            elif k == "mem.o_extra.weight" and k in state and state[k].ndim == 2 and state[k].shape[1] < v.shape[1] and state[k].shape[0] == v.shape[0]:
                # Warm-start widened mem_read_heads readout (e.g. 2->3): preserve trained readout in [:, :old], tiny 1e-3 in new cols
                w_new = torch.randn_like(v) * 1e-3
                w_new[:, :state[k].shape[1]] = state[k]
                merged[k] = w_new
            elif k in ("mem.v.weight", "lex_ent.v_self.weight", "lex_ent.v_sh1.weight") and k in state and state[k].ndim == 2 and state[k].shape[0] < v.shape[0] and state[k].shape[1] == v.shape[1]:
                # Warm-start widened dv (e.g. 64 -> 128): preserve trained value channels in [:dv_old], random init in [dv_old:]
                w_new = v.clone()
                w_new[:state[k].shape[0]] = state[k]
                merged[k] = w_new
            elif k in ("mem.o.weight", "lex_ent.o_ent.weight") and k in state and state[k].ndim == 2 and state[k].shape[1] < v.shape[1] and state[k].shape[0] == v.shape[0]:
                # Warm-start widened dv readout: preserve trained readout in [:, :dv_old], tiny 1e-3 init in [:, dv_old:] for near-identity + instant grad
                w_new = torch.randn_like(v) * 1e-3
                w_new[:, :state[k].shape[1]] = state[k]
                merged[k] = w_new
            elif k.startswith("mem.retro_") and k in state and state[k].ndim == v.ndim and state[k].shape != v.shape and state[k].shape[1:] == v.shape[1:]:
                # Warm-start retro_bind head count / dim changes (e.g. 64x2 -> 128x1 or 64x1 -> 64x2):
                # extract the strongest active head(s) when shrinking H, and place into [:dp_old] when widening dp!
                h_old = state["mem.retro_g.weight"].shape[0] if "mem.retro_g.weight" in state else 1
                h_new = cfg.retro_heads
                sz_old = state[k].shape[0] // h_old
                sz_new = v.shape[0] // h_new
                if h_old > h_new and "mem.retro_g.weight" in state:
                    order = torch.argsort(state["mem.retro_g.weight"].norm(dim=1), descending=True).tolist()
                else:
                    order = list(range(h_old))
                w_new = v.clone()
                if k in ("mem.retro_qp.weight", "mem.retro_kp.weight"):
                    w_new.normal_(0, 0.01)
                elif k in ("mem.retro_gq", "mem.retro_gk"):
                    w_new.mul_(0.1)
                for hi_new in range(min(h_old, h_new)):
                    src_h = order[hi_new]
                    src_slice = state[k][src_h * sz_old : (src_h + 1) * sz_old]
                    n_cp = min(sz_old, sz_new)
                    dst_off = hi_new * sz_new
                    if k in ("mem.retro_gq", "mem.retro_gk") and sz_new > sz_old:
                        # Compensate rms_norm + 1/sqrt(dp) scale when widening dp so step-0 attention logits match!
                        w_new[dst_off : dst_off + n_cp] = src_slice[:n_cp] * ((sz_old / sz_new) ** 0.25)
                    else:
                        w_new[dst_off : dst_off + n_cp] = src_slice[:n_cp]
                if h_new > h_old and k == "mem.retro_k.weight" and "mem.q.weight" in state and state["mem.q.weight"].shape[1] == v.shape[1]:
                    dk0 = state["mem.q.weight"].shape[0]
                    for hi_new in range(h_old, h_new):
                        w_new[hi_new * sz_new : hi_new * sz_new + dk0] = state["mem.q.weight"]
                merged[k] = w_new
            elif k not in state and cfg.n_loop > old.c.n_loop and (
                (k.startswith("loop.") and len(k.split(".", 2)) >= 3 and k.split(".", 2)[1].isdigit() and int(k.split(".", 2)[1]) >= old.c.n_loop)
                or (k.startswith("loop_extra.") and len(k.split(".", 3)) >= 4 and k.split(".", 3)[2].isdigit() and int(k.split(".", 3)[2]) >= old.c.n_loop)
            ) and k.endswith((".proj.weight", ".out.weight", ".moe.w_out", ".moe.sh_out.weight")):
                # Exact 0.0 identity warm-start on added loop blocks (`[old.c.n_loop:]`) across all regimes & dense/MoE outputs
                merged[k] = torch.zeros_like(v)
            else:
                merged[k] = v
        if cfg.loop_regimes > old.c.loop_regimes:
            # Warm-start clone newly added untied loop regimes from last existing regime (after new loop blocks are zero-init)
            src_prefix = "loop." if old.c.loop_regimes <= 1 else f"loop_extra.{old.c.loop_regimes - 2}."
            first_new_ri = max(0, old.c.loop_regimes - 1)
            for k in list(merged):
                if k not in state and k.startswith("loop_extra."):
                    parts = k.split(".", 2)
                    if len(parts) == 3 and parts[1].isdigit() and int(parts[1]) >= first_new_ri:
                        src_k = src_prefix + parts[2]
                        if src_k in merged and merged[src_k].shape == merged[k].shape:
                            merged[k] = merged[src_k].clone()
        model.load_state_dict(merged)
        if cfg.loop_regimes > old.c.loop_regimes:
            le_w = sum(p.numel() for n, p in model.named_parameters() if n.startswith("loop_extra."))
            print(f"MiMiMo loop_regimes warm-start cloned {old.c.loop_regimes} -> {cfg.loop_regimes} (exact step-0 parity; +{le_w:,} base weights, total {model.n_params():,})", flush=True)
        if cfg.n_loop > old.c.n_loop:
            print(f"added {cfg.n_loop - old.c.n_loop} loop block(s) with exact 0.0 residual warm-start (n_loop {old.c.n_loop} -> {cfg.n_loop}; {model.n_params():,} base weights)", flush=True)
        if widened:
            print(f"widened {widened} block MLPs with exact 0.0 identity warm-start ({old.c.mlp}/{old.c.loop_mlp}/{old.c.coda_mlp} -> {cfg.mlp}/{cfg.loop_mlp}/{cfg.coda_mlp}; {model.n_params():,} base weights)")
        if widened_lanes:
            print(f"widened mHC lanes {old.c.lanes} -> {cfg.lanes} (lane_k={cfg.lane_k}, old {S_old} lanes preserved, new {S_new - S_old} lanes zero-read init; {model.n_params():,} base weights)")
    if a.wake_retro is not None and not a.start_step and cfg.retro_bind > 0 and hasattr(model.mem, "retro_g"):
        with torch.no_grad():
            before_b = model.mem.retro_g.bias.detach().float().tolist()
            model.mem.retro_g.bias.clamp_(min=float(a.wake_retro))
            after_b = model.mem.retro_g.bias.detach().float().tolist()
        print(f"wake-retro: mem.retro_g.bias {before_b} -> {after_b} (min={a.wake_retro:g}, +0 base weights)", flush=True)
    if a.init_think:
        with torch.no_grad():
            proto = 0.5 * (model.emb.weight[LOAD] + model.emb.weight[END])
            g_init = torch.Generator(device=proto.device).manual_seed(271)
            noise = torch.randn(proto.shape, generator=g_init, device=proto.device, dtype=proto.dtype) * 0.05
            target_norm = 0.5 * (model.emb.weight[LOAD].norm() + model.emb.weight[END].norm())
            vec = proto + noise
            model.emb.weight[THINK].copy_(vec * (target_norm / vec.norm().clamp(min=1e-6)))
        print(f"hybrid-think: initialized emb.weight[THINK={THINK}] to protocol norm {model.emb.weight[THINK].norm().item():.3f}", flush=True)
    if carried is not None:  # (`--then`): the carried model, as the one just built: the same weights, the same settings
        carried_sd = carried.state_dict()
        old_sd = old.state_dict() if old else {}
        assert old and set(old_sd) == set(carried_sd) and all(torch.equal(v.detach().cpu(), carried_sd[k].detach().cpu()) for k, v in old_sd.items()), "--then: --resume must be the run's own last checkpoint"
        new_sd = model.state_dict()
        if set(carried_sd) == set(new_sd) and all(carried_sd[k].shape == new_sd[k].shape for k in new_sd):
            carried.load_state_dict(new_sd)
            carried.c, carried.tok, model = model.c, tok, carried
        else:
            print("  --then: model topology changed; using newly constructed model instead of carried instance", flush=True)
            del carried
    configure_model(model, a, dev)
    from slm import fastpaths
    if dev == "cuda":
        print(fastpaths.describe_config(model), flush=True)
    fp_logged = set()
    if a.mlp is None and a.loop_mlp is None and a.coda_mlp is None and a.n_pre is None and a.n_loop is None and a.coda is None and a.d is None and a.n_head is None and a.coda_n_head is None and a.coda_kv_heads is None and not a.d_out and a.loop_regimes is None:
        assert model.n_params() <= 1_500_000, model.n_params()  # default architecture guard (design-192: 1,400,104; explicit --mlp/--loop-mlp/--coda-mlp/--n-loop/--d may scale wider)
    print(f"{model.n_params():,} base weights, {len(tok):,} word tokens, on {dev}")
    if cfg.anchor:
        print(f"U4b: prelude anchor active (+{cfg.d} weights)", flush=True)
    if cfg.lanes > 1:
        mhc_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith("mhc_"))
        print(f"N325: mHC {cfg.lanes} loop lanes ({cfg.lanes - 1} private scratchpad lanes, +{mhc_n:,} weights)", flush=True)
    if cfg.step_drop or cfg.whole_drop or cfg.self_feed:
        print(f"U2 (Stage 2+): step_drop={cfg.step_drop:g} whole_drop={cfg.whole_drop:g} self_feed={cfg.self_feed:g}", flush=True)
    if cfg.ponder_calm or cfg.explore_ent or cfg.explore_rand or cfg.pass0_full or cfg.calm_later:
        p0s = ("off", "stories", "calm")[cfg.pass0_full]
        print(f"U1-H (open text): ponder_calm={cfg.ponder_calm:g} explore_ent={cfg.explore_ent:g} explore_rand={cfg.explore_rand:g} pass0_full={p0s} calm_later={cfg.calm_later:g}", flush=True)
    if cfg.halt_best or cfg.halt_delta or cfg.step_gate or cfg.attn_gate or cfg.v_res or cfg.explore_mode != "ent" or cfg.loop_mid_kv or cfg.pre_canon:
        l3_n = sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith(("halt_delta", "halt_mag", "step_down", "step_up")) or ".agate." in n or n.endswith((".v_lam", ".canon")))
        print(f"Loop-3: halt_best={cfg.halt_best} halt_delta={cfg.halt_delta} step_gate={cfg.step_gate} attn_gate={cfg.attn_gate} v_res={cfg.v_res} loop_mid_kv={cfg.loop_mid_kv} pre_canon={cfg.pre_canon} explore_mode={cfg.explore_mode} (+{l3_n:,} weights)", flush=True)
    if cfg.step_gate_dx or cfg.calm_focus or cfg.rand_is or cfg.gate_drop:
        d_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith("step_dx"))
        print(f"v4/delib: step_gate_dx={cfg.step_gate_dx} calm_focus={cfg.calm_focus} rand_is={cfg.rand_is:g} gate_drop={cfg.gate_drop:g} (+{d_n:,} weights)", flush=True)
    if cfg.point_mid:
        print(f"v5/reasoning: point_mid=True (+{cfg.d} weights)", flush=True)
    if cfg.lane_k or cfg.pass_attn or cfg.lanes > 1 or cfg.point_ctx or cfg.aim_mlp:
        a_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("ares_", "lb_")))
        c_n = sum(p.numel() for n, p in model.named_parameters() if n == "aimed_ctx")
        m_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("aim_up.", "aim_down.")))
        res_tags = []
        if cfg.lanes > 1: res_tags.append("SimpleHC")
        if cfg.loopback: res_tags.append(f"Loopback(H={cfg.pass_attn_heads})")
        elif cfg.pass_attn_heads > 1: res_tags.append(f"MHAR(H={cfg.pass_attn_heads})")
        r_str = (" [" + "+".join(res_tags) + "]") if res_tags else ""
        print(f"v6/v7/v8/arch: chunk={cfg.chunk} lanes={cfg.lanes} lane_k={cfg.lane_k} pass_attn={cfg.pass_attn} point_ctx={cfg.point_ctx} aim_mlp={cfg.aim_mlp}{r_str} (+{a_n:,} ares/res, +{c_n:,} ctx, +{m_n:,} aim_mlp weights)", flush=True)
    if cfg.explore_ent > 0 or cfg.explore_rand > 0 or a.hard_passes != SLM.HARD_PASSES:
        print(f"U1-H hard_passes={a.hard_passes} (open-text forced passes 1..{a.hard_passes}, +0 base weights)", flush=True)
    if cfg.point_pos or cfg.point_span:
        pp_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("aim_pos.", "aim_span.")))
        print(f"v10/v11/v13/point: point={cfg.point} pos={cfg.point_pos} span={cfg.point_span} span_mono={cfg.point_span_mono} cap={cfg.point_pos_cap:g} pos_drop={a.point_pos_drop:g} (+{pp_n:,} pos/span weights)", flush=True)
    if cfg.point_vis:
        vis_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith("aim_vis."))
        print(f"v23/point_vis: point_vis=True cap={cfg.point_vis_cap:g} (+{vis_n:,} aim_vis weights, 2-ch signed [v_prev, v_hist])", flush=True)
    if cfg.lex_ent:
        le_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith("lex_ent."))
        model._lex_active = not (a.lex_ent_stage2 and not second)
        s_desc = "Stage-2 gated (bypassed in Stage 1)" if (a.lex_ent_stage2 and not second) else "active"
        print(f"v14/v15 lex_ent: K={cfg.lex_ent} A=8 dv={cfg.dv} eta_min={cfg.lex_eta_min:g} (+{le_n:,} base weights, strict 0..c-2 OOW-lag, causal write-IDF, {s_desc})", flush=True)
    if cfg.retro_bind:
        rb_n = sum(p.numel() for n, p in model.named_parameters() if n.startswith("mem.retro_"))
        rc_desc = f", retro_write_cost={a.retro_write_cost:g} (target={a.retro_write_target:g})" if a.retro_write_cost > 0 else ""
        print(f"v17/v18 retro_bind (D230/D235): heads={cfg.retro_heads} dp={cfg.retro_bind} dv={cfg.dv} (+{rb_n:,} base weights, causal 2-chunk pointer-gathered dM write{rc_desc})", flush=True)
    if cfg.mem_read_heads > 1:
        mr_n = sum(p.numel() for n, p in model.named_parameters() if n in ("mem.q_extra.weight", "mem.o_extra.weight"))
        print(f"v19 mem_read_heads: heads={cfg.mem_read_heads} dk={cfg.dk} dv={cfg.dv} (+{mr_n:,} base weights, parallel decoupled dM read, zero write gate)", flush=True)
    if cfg.set_decay or cfg.mem_decay or cfg.lex_decay or a.story_max != 1024:
        print(f"long-ctx/decay: expand={cfg.expand} lex_ent={cfg.lex_ent} set_decay={cfg.set_decay:g} mem_decay={cfg.mem_decay:g} lex_decay={cfg.lex_decay:g} story_max={a.story_max} (+0 base weights)", flush=True)
    if a.multi_sweep:
        print("v19/v26 multi_sweep: compact_sets training across sweeps in {1 (75%), 2 (12.5%), 4 (12.5%)} (+0 weights)", flush=True)
    assert 0.0 <= a.task_ls < 1.0 and 0.0 <= a.task_zloss and (a.task_zloss_s1 is None or a.task_zloss_s1 >= 0.0) and 0.0 <= a.point_ls < 1.0 and 0.0 <= a.aim_drop < 1.0 and 0.0 <= a.point_pos_drop < 1.0, "--task-ls, --point-ls, --aim-drop, --point-pos-drop must be in [0, 1) and --task-zloss/--task-zloss-s1 >= 0"
    if a.task_ls or a.task_zloss or a.task_zloss_s1 or a.point_ls or a.aim_drop:
        zs1 = f" task_zloss_s1={a.task_zloss_s1:g}" if a.task_zloss_s1 is not None else ""
        print(f"v9/v12/v16 reg: task_ls={a.task_ls:g} task_zloss={a.task_zloss:g}{zs1} point_ls={a.point_ls:g} aim_drop={a.aim_drop:g} (0 extra weights, 0 on open text)", flush=True)
    if not a.story_says:
        print("v16-t3: --no-story-says active (says gate unsupervised on open-text rest & mixed-chat tokens; +0 weights)", flush=True)
    if a.mix_chat > 0:
        print(f"v16-chat: --mix-chat {a.mix_chat:g} active (interleaving real chat turns into task conversations; +0 weights)", flush=True)
    if cfg.id_dim:
        print(f"a word's row: a learned idea of {cfg.dw - cfg.id_dim} numbers and a name tag of {cfg.id_dim} from its spelling, of length "
              f"{float(model.id_scale):.4g}", flush=True)
    if cfg.spell_dim:
        sp_w = sum(p.numel() for p in model.spell.parameters())
        print(f"D320/N649 spell_proj: spell_dim={cfg.spell_dim} spell_out={cfg.spell_out} spell_slots={cfg.spell_slots} (+{sp_w:,} base weights, 0 decode overhead)", flush=True)
    if cfg.sg_pre_norm or cfg.moe_center_logits:
        print(f"N660 MoE stability: sg_pre_norm={cfg.sg_pre_norm} moe_center_logits={cfg.moe_center_logits} (+0 base weights)", flush=True)
    if a.swap:  # swap training (slm/swap.py): no weights; the fresh rows are made for each batch and gone after its loss
        lo, hi = map(float, a.swap_a.split(","))
        assert cfg.words and cfg.small_emb, "--swap: every table the model reads has to go through SLM.vectors (a word list and small_emb)"
        assert 0 < a.swap <= len(tok) and 0 <= lo <= hi <= 1, "--swap K: at most the words there are; --swap-a LO,HI: within [0, 1]"
        assert cfg.id_dim or lo < 1, "--swap on a table without name tags: a fresh row at a = 1 is its word's own row; give --swap-a below 1"
        assert not (dev == "cuda" and a.compile == "whole"), "--swap has not been tried with --compile whole"
        swapper = torch.Generator(device=dev)  # seeded from the run's seed and the step, batch by batch: a run carried on draws as it would have
        fixed = None  # legacy: endings & symbols; Unigram: Band 0 (non-lex) & Band 1 (continuation subwords) are never swapped
        fixed_ids = tok.fixed_ids()
        if fixed_ids:
            fixed = torch.zeros(len(tok), dtype=torch.bool, device=dev)
            fixed[[i - VOCAB for i in fixed_ids]] = True
        tally = torch.zeros(2, 5, device=dev)  # task batches, story batches: batches, real swaps, eligible words, word tokens, swapped tokens
        print(f"swap training: {a.swap} fresh rows a batch, a in [{lo}, {hi}], " + ("the words asked for first" if a.swap_asked else "--no-swap-asked"), flush=True)

    opt, opt_names, lr_adam, wd_muon = build_optimizer(model, a, dev)
    if a.normuon or a.doc_mask or cfg.block_attn_res or cfg.moe_experts or cfg.loop_split_gates or cfg.loop_regimes > 1:
        ptb = []
        if a.normuon:
            ptb.append(f"NorMuon(b2={a.normuon_beta2:g}, +0w)")
        if a.doc_mask:
            ptb.append("doc_mask(attn+canon+dM+lex, +0w)")
        if cfg.block_attn_res:
            ar_w = sum(p.numel() for n, p in model.named_parameters() if n in ("pre_ar_q", "coda_ar_q"))
            ptb.append(f"BlockAttnRes(+{ar_w:,}w)")
        if cfg.moe_experts:
            moe_n = sum(1 for b in (*model.pre, *model.loop, *(model.coda if cfg.coda else ())) if b.moe is not None and b.moe._tied_src is None)
            moe_w = sum(p.numel() for n, p in model.named_parameters() if ".moe." in n)
            act_w = cfg.moe_shared + cfg.moe_top_k * cfg.moe_dim
            tot_w = cfg.moe_shared + cfg.moe_experts * cfg.moe_dim
            ltag = f"+loop[{cfg.loop_regimes}reg]" if (cfg.moe_loop and cfg.loop_regimes > 1) else ("+loop" if cfg.moe_loop else "")
            ptb.append(f"MoE({moe_n}blks{ltag}, sh={cfg.moe_shared}+{cfg.moe_experts}x{cfg.moe_dim}@top{cfg.moe_top_k} [act={act_w}/tot={tot_w}], {moe_w:,}w, bias_r={a.moe_bias_rate:g})")
        if cfg.loop_regimes > 1:
            lr_w = sum(p.numel() for n, p in model.named_parameters() if n.startswith("loop_extra."))
            ptb.append(f"LoopRegimes(R={cfg.loop_regimes}, +{lr_w:,}w)")
        if cfg.loop_split_gates:
            sg_w = sum(p.numel() for n, p in model.named_parameters() if ".sg." in n)
            ptb.append(f"SplitGates(r={cfg.loop_split_gates}, +{sg_w:,}w)")
        if a.aux_sample < 1.0 or a.sparse_coda:
            ptb.append(f"SparseAux(p={a.aux_sample:g}, sparse_coda={a.sparse_coda})")
        print("ptb upgrades: " + " | ".join(ptb), flush=True)
    if a.lr_adam is not None or a.wd_muon is not None or a.cosine_fall:
        print(f"decoupled opt: lr_muon={a.lr:g} lr_adam={lr_adam:g} wd_muon={wd_muon:g} wd_adam={a.wd:g} cosine={a.cosine_fall}", flush=True)
    # The optimizer's running averages, where the run that saved the checkpoint left them beside it: a run carried on (--start-step)
    # takes them at its step; a second stage (--carry-optim) the first stage's as it ended, at the checkpoint's step (20 November:
    # until then it began with empty averages, no momentum and a fresh warm-up; a review of that day, part 1, item 2). Either way
    # the state alone, in this run's settings (`fits`, `carry`: until 20 November, evening, a run carried on loaded the saved
    # settings too, AdamW's fused or not and --wd with them; a second review's part 1, item 4)
    kept = Path(a.resume).with_name("optim.pt") if a.start_step or second and a.carry_optim else None
    saved = torch.load(kept, map_location="cpu") if kept and kept.exists() else None
    restored = partial = False
    if kept:
        at = a.start_step or torch.load(a.resume, map_location="cpu").get("step")
        why = ("there is none beside the checkpoint" if saved is None else fits(opt, saved["opt"]) if saved["step"] == at else
               f"it is of step {saved['step']} and the checkpoint of step {at}")
        if why is None:
            carry(opt, saved["opt"])  # (loaded on the CPU above: `carry` places it on this run's device, by this run's settings)
            if old and cfg.point_span and old.c.point_span and old.c.point_span_mono != cfg.point_span_mono:
                for p in model.aim_span.parameters():
                    for sub in opt.opts:
                        sub.state.pop(p, None)
                print("v13: reset aim_span weights & optimizer state for Fourier -> monotonic span basis switch", flush=True)
            restored = True
        elif saved is not None and saved["step"] == at:
            clone_loop_from = (
                ("loop." if old.c.loop_regimes <= 1 else f"loop_extra.{old.c.loop_regimes - 2}.")
                if (old and cfg.loop_regimes > old.c.loop_regimes and not a.no_clone_loop_optim)
                else None
            )
            if carry_partial(opt, saved["opt"], opt_names, saved.get("opt_names"), clone_loop_from=clone_loop_from):
                restored = partial = True
                if clone_loop_from is not None:
                    print(f"partially carried existing optimizer state from {kept} (step {at}; cloned independent moments from {clone_loop_from} into loop_extra.*)", flush=True)
                else:
                    print(f"partially carried existing optimizer state from {kept} (step {at}; fresh momentum for new params only)", flush=True)
        if a.init_think and restored:
            st_emb = opt.opts[0].state.get(model.emb.weight)
            if st_emb:
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st_emb and st_emb[key].shape[0] > THINK:
                        st_emb[key][THINK].zero_()
                print(f"hybrid-think: zeroed carried Adam moments for emb.weight[THINK={THINK}]", flush=True)
        if not a.start_step:  # a fine-tune's start says what it carried; a run carried on, only what is amiss (the warm-up: the next line)
            print(f"the optimizer carried from {kept} (step {at}): no warm-up, the rate {a.lr:g} from the first step" if why is None else
                  f"a fresh optimizer: {kept}: {why}" if not partial else "", flush=True)
        elif why is not None and not partial:
            print(f"a fresh optimizer, the rate eased back in over 50 steps: {kept}: {why}", flush=True)
    # The warm-up. A new run's is its first --warmup steps (none where a second stage carries the first stage's optimizer); a run
    # carried on with its optimizer's state keeps the warm-up of the run it carries on (optim.pt's "warm"; until 21 November it
    # had none, so a run stopped inside its warm-up went on at the full rate); one without that state eases back in over 50 steps.
    ease = 50 if a.start_step and not restored else 0
    warm = 0 if ease else (saved or {}).get("warm", 0) if a.start_step else 0 if restored else a.warmup
    muon_ps = [p for g in opt.opts[1].param_groups for p in g["params"]]
    adam_ps = [p for g in opt.opts[0].param_groups for p in g["params"]]
    print(f"Muon for {len(muon_ps)} hidden matrices ({sum(p.numel() for p in muon_ps):,} weights), AdamW for "
          f"{sum(p.numel() for p in adam_ps):,} (with the word rows); the learning rate {a.lr:g} "
          + (f"eased back in over {ease} steps" if ease else f"after a warm-up to step {warm}" if warm > a.start_step else
             "from the first step" + (" (the optimizer carried)" if restored else " (--warmup 0)"))
          + (f", falling in a line from step {a.steps - fall} to {a.floor:g} of it at step {a.steps}" if fall else f", flat to step {a.steps}")
          + ("" if tune else f"; the second stage after step {second_at}"), flush=True)
    # The evaluation sets: the short chains' while a run has first-stage steps left, the longer chains' once it reaches the
    # second (`has_first` is False at start_step == second_at: step second_at + 1 enters the second stage on its first step,
    # while `second` stays False so that step runs the stage transition and resets Stage-1 `errors` to None as an uninterrupted
    # run does). Each set is made from its own seeds, so what the others are does not depend on it.
    has_first = not second and a.start_step < second_at
    held_out = None if not has_first and a.reach else as_tensor(fixed_convs(262144 // max(a.lens), max(a.lens), cfg.chunk, tok=tok), max(a.lens), cfg.chunk)
    held_long = None  # the same conversations' seeds with the second stage's longer chains: what a run is scored on once it is there
    if a.reach and (second or last > second_at):  # ... where the run reaches the second stage
        tasks.REACH = a.reach
        held_long = as_tensor(fixed_convs(262144 // max(a.lens), max(a.lens), cfg.chunk, tok=tok), max(a.lens), cfg.chunk)
        tasks.REACH = STEPS  # before any loader starts: the stream begins with the first stage's data
    unseen = None  # the same kind of questions on the held split: the pairs of numbers no training turn asks (slm.tasks.aside), with the one word
    # in eight that training left out until 19 November. Rules learned, or the questions themselves?
    if len(tok):
        tasks.SPLIT = "held"
        unseen = as_tensor(fixed_convs(65536 // max(a.lens), max(a.lens), cfg.chunk, "unseen", tok), max(a.lens), cfg.chunk)
        tasks.SPLIT = "train"  # before any loader starts: the training stream never asks those pairs
    is_overlay_only = torch.zeros(len(KINDS), dtype=torch.bool, device=dev)
    is_overlay_only[OVERLAY_ONLY] = True
    story_tid = KINDS.index("story")
    assert not a.stories or Path(a.stories).exists(), f"no stories at {a.stories}: give --stories PATH, or --stories '' to train on the tasks alone"
    stories = Corpus(a.stories) if a.stories else None
    if stories:
        valid_path = a.stories_eval or (re.sub(r"-train\.json$", "-valid.txt", a.stories) if a.stories.endswith("-train.json") else a.stories.replace("train", "valid"))
        held_stories, story_chars = fixed_stories(Corpus(valid_path), 256, 512, cfg.chunk, tok)
        print(f"stories validation: {valid_path} ({Path(valid_path).resolve().name}, 256 rows @ 512, {story_chars:,} chars)", flush=True)
    # Each source's held-out text, as training lays its texts out (21 November, D167: --stories-eval is TinyStories' alone, so
    # training never saw how it does on dialogues, instructions or lessons). The --stories-eval file is scored above, whole.
    held_sets, spec = [], a.held if a.held is not None else re.sub(r"-train\.(txt|json)$", "-held.json", a.stories) if a.stories else ""
    assert a.held is None or not spec or Path(spec).exists(), f"no held-out sets at {spec}"
    if spec and spec != a.stories and Path(spec).exists():
        whole = Path(valid_path).resolve() if stories else None
        max_h_len = max(max(a.lens), 1024)
        promoted = []
        for name, d in json.loads(Path(spec).read_text()).items():
            f = (Path(spec).parent / d["file"]).resolve()
            if f != whole:
                hc = Corpus(str(f), d["how"])
                h_len = 512
                if d["how"] in ("qa", "ask", "talk", "code") and max_h_len >= 1024:
                    sample_lens = []
                    for si in range(min(len(hc), 32)):
                        ps_s = story_pairs(random.Random(si), hc[si], d["how"], tok)
                        if ps_s:
                            u0, a0 = ps_s[0]
                            sample_lens.append(1 + len(tok.enc(u0)) + 2 + len(tok.enc(a0)) + 1)
                    if sample_lens and sum(1 for sl in sample_lens if sl <= 512) < 0.8 * len(sample_lens):
                        h_len = 1024
                d_h, c_h = fixed_stories(hc, a.held_rows, h_len, cfg.chunk, tok)
                ans_rows = int((d_h[0][:, 1] > 0).any(dim=1).sum().item())
                if (c_h == 0 or ans_rows < int(0.8 * a.held_rows)) and h_len < max_h_len:
                    h_len = max_h_len
                    d_h, c_h = fixed_stories(hc, a.held_rows, h_len, cfg.chunk, tok)
                    ans_rows = int((d_h[0][:, 1] > 0).any(dim=1).sum().item())
                if c_h > 0:
                    held_sets.append((name, d_h, c_h))
                    if h_len > 512 or ans_rows < a.held_rows:
                        promoted.append(f"{name}@{h_len}({ans_rows}/{a.held_rows}r)")
        extra_h = f" | long/partial: {', '.join(promoted)}" if promoted else ""
        print(f"held-out text of {len(held_sets)} sources, {a.held_rows} rows each: {spec}{extra_h}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, seen, lap = time.time(), 0, (time.time(), 0)
    boost = {**TRAIN, **{name: int(weight) for name, weight in (item.split("=") for item in a.boost)}}
    # Active equalizer eval set for verifiable EvW=0 tasks (Tier-4, word/mem math, Tasks v2 CoT).
    # Sized proportionally to `held_out` (64k tokens in full runs; 2 rows when unit tests shrink `fixed_convs`).
    adapt_cum = _adapt_extra_cum(boost) if a.adapt else None
    adapt_extra = adapt_extra_long = None
    if adapt_cum is not None:
        n_held = len(held_out[0]) if held_out is not None else len(held_long[0])
        n_adapt = min(max(2, 65536 // max(a.lens)), max(2, n_held))
        if has_first or not a.reach:
            adapt_extra = as_tensor(fixed_convs_mix(n_adapt, max(a.lens), cfg.chunk, adapt_cum, "adapt-v2", tok), max(a.lens), cfg.chunk)
        if a.reach and (second or last > second_at):
            tasks.REACH = a.reach
            adapt_extra_long = as_tensor(fixed_convs_mix(n_adapt, max(a.lens), cfg.chunk, adapt_cum, "adapt-v2", tok), max(a.lens), cfg.chunk)
            tasks.REACH = STEPS
        if second and adapt_extra_long is not None:
            adapt_extra = adapt_extra_long
    keep = torch.ones(len(KINDS), device=dev)  # per task: the share of its forced passes it keeps
    for name, share in (item.split("=") for item in a.explore):
        keep[KINDS.index(name)] = float(share)
    unforced = [KINDS.index("story")] if keep[KINDS.index("story")] == 0 else []  # whole batches are of this kind: see `rest` below
    calmable = keep.cpu() < 1  # the tasks whose tokens can be drawn to obey the gate (`calm`), read on the CPU
    # what each step reads from its batch on the CPU, read in the loader's workers (a third review of the speed, item E): after the draws
    scan = Scan(cfg.chunk, cfg.max_loops if cfg.cap > cfg.max_loops else None, bool(a.swap), unforced[0] if unforced else None, calmable)
    if a.no_long_oow:
        tasks.LONG_OOW = 0.0
        print("v13: LONG_OOW disabled (--no-long-oow)", flush=True)
    elif a.oow_weight > 0.0 or a.oow_ctx_norm:
        print(f"v13/oow: LONG_OOW={tasks.LONG_OOW:g} oow_weight={a.oow_weight:g} oow_ctx_norm={a.oow_ctx_norm}", flush=True)
    wiki_sheets = None
    p_oov_task = 0.0
    if a.p_sheet > 0.0 or a.p_oov_task > 0.0:
        wiki_sheets = WikiSheets.from_file(a.wiki_sheets, tok) if a.wiki_sheets else WikiSheets.from_corpus(stories, tok)
        n_oov = len(getattr(wiki_sheets, "oov_defs", ())) if wiki_sheets else 0
        p_oov_task = (0.12 if (a.p_sheet > 0.0 and n_oov >= 40) else 0.0) if a.p_oov_task < 0.0 else (a.p_oov_task if n_oov >= 40 else 0.0)
        p_st_s2 = max(0.0, a.p_story - 0.5 * a.p_sheet) if a.p_story > 0 else 0.0
        p_tk_s2 = max(0.0, 1.0 - p_st_s2 - a.p_sheet)
        if wiki_sheets and len(wiki_sheets):
            n_pos = sum(len(x[2]) for x in wiki_sheets.items)
            n_neg = sum(len(x[3]) for x in wiki_sheets.items)
            n_ex = len(getattr(wiki_sheets, "extra_items", ()))
            mix_desc = "20% kv + 32% prose + 30% wiki + 18% oov_def (2-letter prefix + named)" if n_oov >= 40 else "32% kv + 26% prose + 42% wiki"
            print(f"sheet recall (--p-sheet {a.p_sheet:g}, Stage-2 split {100*p_st_s2:.1f}% story / {100*a.p_sheet:.1f}% sheet / {100*p_tk_s2:.1f}% task [oov_task {100*p_oov_task:.1f}%]): "
                  f"{mix_desc} ({len(wiki_sheets):,} SQuAD2 [{n_pos:,} pos/{n_neg:,} unans] + {n_ex:,} FairytaleQA/CoQA + {n_oov:,} OOV defs)", flush=True)
        else:
            print(f"sheet recall (--p-sheet {a.p_sheet:g}): 100% dense kv_sheet (no wiki_sheets found)", flush=True)
    if a.think_story > 0:
        print(f"hybrid-think: --think-story {a.think_story:g} active (wrapping mix11 GSM8K/e-SNLI/StrategyQA/QASC/SciQ rationales in <think>...<end>; +0 weights)", flush=True)
    grad_accum = a.grad_accum
    assert grad_accum >= 1, "--grad-accum must be >= 1"
    if grad_accum > 1:
        print(f"grad_accum={grad_accum} (micro-batch {a.batch_tokens:,} x {grad_accum} = {a.batch_tokens * grad_accum:,} effective tokens/step)", flush=True)
    # The batches of the steps from --start-step + 1 on, each drawn by the seed and its micro-step (`Batches`, 21 November)
    batches = loader(a.seed, a.batch_tokens, a.lens, cfg.chunk, tok, a.workers, stories, a.p_story, boost, scan, start=a.start_step * grad_accum,
                     mix_chat=a.mix_chat, wiki_sheets=wiki_sheets, p_sheet=a.p_sheet, p_oov_task=p_oov_task, story_max=a.story_max,
                     think_story=a.think_story, doc_mask=a.doc_mask, adapt_streams=a.adapt_streams)
    data = batches.dataset  # (what the workers read: shared memory, or set here before they start)
    mix, errors = data.mix.clone(), None  # the mix the run was given, and each task's error rate so far
    base_stream_p, base_sheet_mix = data.stream_p.clone(), data.sheet_mix.clone()
    stream_err = sheet_err = None
    held_sheets = None
    _tf_note = f", task_floor={a.stream_task_floor:g}" if a.stream_task_floor is not None else ""
    if a.adapt_streams and a.p_sheet > 0.0:
        sh_len = max(512, cfg.chunk)
        held_sheets = fixed_sheets(8, sh_len, cfg.chunk, tok, wiki_sheets)
        print(f"dynamic stream balancing (--adapt-streams, err_ref={a.stream_err_ref:g}{_tf_note}): "
              f"base story/sheet/task = {100*base_stream_p[0]:.1f}%/{100*base_stream_p[1]:.1f}%/{100*base_stream_p[2]:.1f}% | "
              f"sheet_eval: {len(held_sheets)} modes x 8 @ {sh_len}", flush=True)
    elif a.adapt_streams:
        print(f"dynamic stream balancing (--adapt-streams, err_ref={a.stream_err_ref:g}{_tf_note}, no sheet stream): "
              f"base story/task = {100*base_stream_p[0]:.1f}%/{100*base_stream_p[2]:.1f}%", flush=True)
    if a.flex and a.reach and cfg.cap > cfg.max_loops and has_first:
        # The first stage's chains are kept whole up to the second stage's reach, its problems drawn by REACH as before (19 November).
        # Only the workers read it, as they read the reach: every conversation of the evaluation above was made without it, and from the
        # second stage on REACH is the reach itself, so the data there is what it was.
        data.fit.fill_(a.reach)
        print(f"the first stage keeps chains of thought whole up to {a.reach} passes (--flex)", flush=True)
    if a.reach:
        data.stage2 = (0 if second else second_at * grad_accum, a.reach)  # the batches of the steps after it have the second stage's chains
        if second:
            held_out = held_long
    if (a.adapt or a.adapt_streams) and a.eval_every > 0:
        data.every = a.eval_every * grad_accum  # a batch is drawn with the mix/stream shares of the evaluation before its step
    # A run carried on (--start-step) takes up the run that did not stop: the mix and error rates its last evaluation left, and the
    # state of the trainer's random generators (with the batches, drawn by their steps, and the optimizer above). `exact`: why not.
    exact = why_mix = None
    if a.start_step:
        exact = ("there is no optim.pt beside the checkpoint" if saved is None else f"its optim.pt is of step {saved['step']}"
                 if saved["step"] != a.start_step else "its optim.pt is from before 21 November (no generators, mix or error rates in it)"
                 if "rng" not in saved else f"its optim.pt used grad_accum={saved.get('grad_accum', 1)} (this run has {grad_accum})"
                 if saved.get("grad_accum", 1) != grad_accum else "its optimizer's state does not fit this run's" if not restored else None)
    # Stage-2 OOW adapt floor + Tier-3 turn-squeeze compensation (applied deterministically inside Batches by `step > second_at`, zero prefetch race):
    # - short-turn held_long eval cannot see OOW difficulty, so keep passage/who/color/where >= 0.70x & recall >= 0.85x base weight
    # - long OOW prompts squeeze ~45% of Stage-2 word_math turns & ~18% of mem_math turns, so compensate in Stage 2 only (Stage 1 untouched!)
    if tasks.LONG_OOW > 0.0:
        s2_min = torch.zeros_like(mix)
        for i, (nm, _, _) in enumerate(TASKS):
            if nm in ("passage", "who", "color", "where"):
                s2_min[i] = 0.70 * mix[i]
            elif nm == "recall":
                s2_min[i] = 0.85 * mix[i]
            elif nm == "word_math":
                s2_min[i] = (5.0 / 3.0) * mix[i]
            elif nm == "mem_math":
                s2_min[i] = (5.0 / 4.0) * mix[i]
            elif nm in ("world_track", "rules_branch", "grid_steps", "rel_compose", "story_pick", "chat_mem"):
                s2_min[i] = 1.15 * mix[i]
            elif nm in V2_NAMES:
                s2_min[i] = 1.00 * mix[i]
        data.stage2_min = s2_min
    if (a.adapt or a.adapt_streams) and old:
        why_mix = mix_fits(saved, mix, a.adapt_by) if a.start_step and exact is None else None
        init_score = None
        if a.adapt:
            if a.start_step and exact is None and why_mix is None:
                errors = saved["errors"]
                data.mix.copy_(saved["mix"])
            else:  # a trained model's mix is set before the first step, not at the first evaluation
                model.eval()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev == "cuda"):
                    init_score = teacher_forced(model, held_out if held_out is not None else held_long, chains=a.adapt_by == "chains")[0]
                    init_adapt = adapt_extra if adapt_extra is not None else adapt_extra_long
                    if init_adapt is not None:
                        init_extra = teacher_forced_many(
                            model, init_adapt,
                            [dict(chains=a.adapt_by == "chains", after_think=a.adapt_by == "answers")],
                        )[0][0]
                        init_score = _merge_adapt_score(init_score, init_extra)
                errors, times = remix(init_score, hi=a.adapt_max, base_weights=mix)
                model.train()
                data.mix.copy_(mix * times)
        if a.adapt_streams:
            if (a.start_step and exact is None and saved is not None and "stream_p" in saved
                    and saved.get("base_stream_p") is not None and torch.allclose(saved["base_stream_p"], base_stream_p)):
                data.stream_p.copy_(saved["stream_p"])
                stream_err = saved.get("stream_err")
                if "sheet_mix" in saved and saved["sheet_mix"].shape == base_sheet_mix.shape:
                    data.sheet_mix.copy_(saved["sheet_mix"])
                    sheet_err = saved.get("sheet_err")
            else:
                model.eval()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev == "cuda"):
                    if init_score is None:
                        init_score = teacher_forced(model, held_out if held_out is not None else held_long, chains=a.adapt_by == "chains")[0]
                        init_adapt = adapt_extra if adapt_extra is not None else adapt_extra_long
                        if init_adapt is not None:
                            init_extra = teacher_forced_many(
                                model, init_adapt,
                                [dict(chains=a.adapt_by == "chains", after_think=a.adapt_by == "answers")],
                            )[0][0]
                            init_score = _merge_adapt_score(init_score, init_extra)
                    init_sh_scores = score_sheets(model, held_sheets) if held_sheets else {}
                model.train()
                tk_e0 = task_weighted_err(init_score, mix)
                sh_e0 = 0.0
                if held_sheets:
                    sheet_err, sh_mult, sh_e0 = remix_sheet(init_sh_scores, base_sheet_mix)
                    data.sheet_mix.copy_(base_sheet_mix * sh_mult)
                in_anneal0 = bool(fall > 0 and a.start_step >= a.steps - fall)
                stream_err, new_sp = remix_streams(tk_e0, sh_e0, base_stream_p, err_ref=a.stream_err_ref,
                                                   task_floor=a.stream_task_floor, anneal=in_anneal0)
                data.stream_p.copy_(new_sp)
                print(f"  init streams (task_err={tk_e0:.1%}, sheet_err={sh_e0:.1%}{', anneal' if in_anneal0 else ''}): "
                      f"story {100*new_sp[0]:.1f}% / sheet {100*new_sp[1]:.1f}% / task {100*new_sp[2]:.1f}%", flush=True)
    swa_sum, swa_n = None, 0
    if swa_from:
        swa_note = ""
        if a.start_step and exact is None and saved is not None and "swa" in saved:
            sw = saved["swa"]
            sd = model.state_dict()
            if sw.get("from") == swa_from and sw.get("every") == a.swa_every and sw.get("n", 0) > 0:
                if all(k in sw["sum"] and sw["sum"][k].shape == v.shape for k, v in sd.items() if v.is_floating_point()):
                    swa_sum, swa_n = {k: v.float().clone() for k, v in sw["sum"].items()}, int(sw["n"])
                    swa_note = f" (carried {swa_n} snapshots)"
                elif old and cfg.loop_regimes > old.c.loop_regimes:
                    src_prefix = "loop." if old.c.loop_regimes <= 1 else f"loop_extra.{old.c.loop_regimes - 2}."
                    first_new_ri = max(0, old.c.loop_regimes - 1)
                    mig = {}
                    ok_mig = True
                    for k, v in sd.items():
                        if not v.is_floating_point():
                            continue
                        if k in sw["sum"] and sw["sum"][k].shape == v.shape:
                            mig[k] = sw["sum"][k].float().clone()
                        elif k.startswith("loop_extra."):
                            parts = k.split(".", 2)
                            src_k = src_prefix + parts[2] if (len(parts) == 3 and parts[1].isdigit() and int(parts[1]) >= first_new_ri) else None
                            if src_k is not None and src_k in sw["sum"] and sw["sum"][src_k].shape == v.shape:
                                mig[k] = sw["sum"][src_k].float().clone()
                            else:
                                ok_mig = False
                                break
                        else:
                            ok_mig = False
                            break
                    if ok_mig:
                        swa_sum, swa_n = mig, int(sw["n"])
                        swa_note = f" (carried {swa_n} snapshots, migrated loop_extra)"
                    else:
                        swa_sum, swa_n = None, 0
                        swa_note = " (topology changed; restarting SWA accumulator)"
                else:
                    swa_sum, swa_n = None, 0
                    swa_note = " (topology changed; restarting SWA accumulator)"
        print(f"SWA: averaging every {a.swa_every} steps from step {swa_from} -> {out / 'swa'}{swa_note}", flush=True)
    it = iter(batches)  # (the loader's start draws a number from the CPU's generator: before the state below is put back)
    try:
        if a.start_step:
            if exact is None:
                set_rng_state(saved["rng"], dev)
                if "sweep_ctr" in saved:
                    model._sweep_ctr = int(saved["sweep_ctr"])
                elif a.multi_sweep:
                    print("  note: checkpoint optim.pt has no sweep_ctr (multi-sweep phase starts at 0)", flush=True)
            print(f"carried on from step {a.start_step}: " + (
                  f"the batches and random draws of the run that did not stop (task mix recomputed: {why_mix})" if exact is None and why_mix is not None
                  else "the batches, mix and random draws of the run that did not stop" if exact is None
                  else f"the batches of the run that did not stop, but not its other draws: {exact}"), flush=True)
        for step in range(a.start_step + 1, last + 1):
            if not second and step > second_at:
                second = True
                had_lex = model._lex_active
                if cfg.lex_ent and not had_lex:
                    model._lex_active = True
                if a.reach:
                    held_out, errors = held_long, None  # the error rates so far are of the short chains' test
                    if adapt_extra_long is not None:
                        adapt_extra = adapt_extra_long
                print(f"step {step}: the second stage." + f" Chains of thought of up to {a.reach} steps from here on, "
                      f"and the evaluation is of conversations that have them." * bool(a.reach)
                      + " LexEnt overlay active from here on." * (cfg.lex_ent and not had_lex), flush=True)
            # the warm-up, or the ease back in of a run carried on without its optimizer's state (above)
            ramp = min(1.0, (step - a.start_step) / ease) if ease else min(1.0, step / warm) if warm else 1.0
            lr = a.lr * min(ramp, wsd(step, a.steps, fall, a.floor, cosine=a.cosine_fall))
            for group in opt.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            # Curriculum, for a fresh model: every token loops for the first 40% of the first stage, so the loop learns to be
            # useful; then sequences that obey the halt gate are phased in until 70% of it (`curriculum`).
            fresh = not tune  # a run carried on keeps its curriculum; a new run on old weights (a fine-tune, carried on or not) has none
            p_seq = curriculum(step, second_at, a.p_seq) if fresh else a.p_seq
            opt.zero_grad(set_to_none=True)
            model.reset_regime_usage()
            step_stats = [] if (grad_accum > 1 and step % 100 == 0) else None
            for micro in range(grad_accum):
                mstep = (step - 1) * grad_accum + micro + 1
                conv, sheets, load_at, got = next(it)
                assert got["step"] == mstep, f"the loader gave the batch of micro-step {got['step']} at {mstep}"
                # read from the batch on the CPU, in the loader's worker (`Scan`); the copies below are queued, not waited for
                used, rows, held, feeding = got["used"], got["rows"], got["held"], got["feeding"]  # (`feeding`: thoughts or places the next pass reads back)
                story, far = got["story"], got["far"]  # (`story`: for the swap's counts alone; `far`: the tokens whose chains go past the passes every token runs)
                rest = got["rest"]  # a batch of stories, none forced (turn 0: <bos>, padding)
                quiet = got["quiet"]  # some token can be calm; where none can, the draw below is kept and its all-false result not passed
                conv, sheets, load_at, rows = (t.to(dev, non_blocking=True) for t in (conv, sheets, load_at, rows))
                far = None if far is None else far.to(dev, non_blocking=True)
                doc_id = got.get("doc_id")
                doc_id = None if doc_id is None else doc_id.to(dev, non_blocking=True)
                thoughts, points = (t.long() for t in unpack(conv))
                idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
                if a.swap:  # the words this batch shows before it asks for them get fresh ids, everywhere the batch holds token ids
                    swapper.manual_seed(1_000_003 * a.seed + mstep)
                    sheets = sheets.long()
                    # (no thoughts given where none is a token, as in a batch of stories, nor sheets where none is loaded: the same plan, without
                    # their scatters of -1s: a third review of the speed, item E)
                    plan = draw(idx, mask > 0, thoughts if got["thinks"] else None, sheets if len(held) else None, load_at if len(held) else None,
                                len(tok), a.swap, lo, hi, swapper, cfg.dw - cfg.id_dim, a.swap_asked, cfg.id_dim, fixed)
                    words = (idx >= tok.word_min_id).sum()
                    idx = plan.remap(idx)  # (the thoughts and sheets only where the draw had them: elsewhere they are all -1s and PAD, which it keeps as they are)
                    thoughts, sheets = (plan.remap(t) if had else t for t, had in ((thoughts, got["thinks"]), (sheets, len(held))))
                    tally[int(story)] += torch.stack([t.float() for t in (words.new_ones(()), plan.real.sum(), plan.eligible.sum(), words, (idx >= VOCAB + len(tok)).sum())])
                if rest:  # pure open-text batch: no OVERLAY_ONLY tokens and `is_task` is all False (exact no-op for `oow_loss_weights`)
                    hard, ctx_w = 1.0, a.ctx_weight
                else:
                    hard = torch.where(is_overlay_only[tid.long()], a.far_weight, 1.0)
                    hard, ctx_w = oow_loss_weights(conv, hard, a.ctx_weight, cfg.chunk, a.oow_weight, a.oow_ctx_norm, story_tid)
                weight = (mask * hard + ctx_w * (1 - mask)) * (idx != PAD)
                if not rest and quiet:  # cap interleaved real-chat reply weight inside task batches so synthetic/OOW share stays intact
                    weight = torch.where(tid == story_tid, weight * 0.30, weight)
                if a.swap:  # a swapped word where a row first shows it is no target, not even at --ctx-weight: nothing before it says what it is
                    weight = weight * ~plan.blind
                think = F.pad(mask[:, 1:], (0, 1)) > 0  # positions whose next token the model must produce
                drawn = a.explore and (a.calm_draws or quiet and not rest)  # (--no-calm-draws: no draw where none is read)
                calm = torch.rand(tid.shape, device=dev) >= keep[tid.long()] if drawn else torch.zeros(tid.shape, dtype=torch.bool, device=dev) if a.explore else None  # these obey the gate whatever is drawn
                if rest:  # and so does the <bos> that starts each row of such a batch: one forced token would keep every pass running
                    calm = torch.ones_like(calm)
                elif not quiet:  # a batch in which no token can be calm (tasks only, --explore story=0): nothing of `calm` is worked out (19 November)
                    calm = None
                if a.compile_graphs and dev == "cuda":  # a new micro-step for the CUDA graphs: the last outputs may be written over
                    torch.compiler.cudagraph_mark_step_begin()
                no_says = (F.pad(tid[:, 1:], (0, 1), value=0) == story_tid) if (not a.story_says and not rest and quiet) else None
                if a.swap:
                    _id_sc = model.id_scale if cfg.id_dim else None
                    _sp_out = model.spell_delta(read=False, rows=plan.words) if cfg.spell_dim else None
                    _sp_in = model.spell_delta(read=True, rows=plan.words) if cfg.spell_dim else None
                    _need_in = cfg.untied_vocab or (_sp_in is not None)
                    _v_in = model.vocab_in if cfg.untied_vocab else model.vocab
                    _swap_ctx = standing(model, plan.rows(model.vocab, _id_sc, extra=_sp_out),
                                         plan.rows(_v_in, _id_sc, extra=_sp_in) if _need_in else None,
                                         bias_rows=model.vocab_bias[plan.words] if cfg.out_bias else None)
                else:
                    _swap_ctx = nullcontext()
                fp_key = (2 if second else 1, "STORY" if rest else "TASK")
                want_fp = (dev == "cuda" and fp_key not in fp_logged and (rest or far is not None or step >= a.start_step + 10))
                fp_ctx = fastpaths.capture() if want_fp else nullcontext()
                with _swap_ctx, fp_ctx as _fp_rep, torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev == "cuda"):
                    loss, stats = model.loss(idx, weight, think, sheets.long(), load_at.long(), p_seq, a.p_think,
                                             write_cost=a.write_cost, thoughts=(None if ((rest or (got.get("sheet") and not got.get("thinks"))) and not a.story_says) else thoughts), p_chain=a.p_chain, slot_weight=a.slot_weight, sheets_used=used,
                                             points=points if cfg.point else None, point_rows=rows, point_weight=a.point_weight, calm=calm,
                                             regret=a.halt_regret, rest=rest, far=far, loads=held, calm_cost=a.calm_cost, fed_rows=feeding, read_cost=a.read_cost,
                                             task_ls=a.task_ls, task_zloss=(a.task_zloss if (second or a.task_zloss_s1 is None) else a.task_zloss_s1), point_ls=a.point_ls, aim_drop=a.aim_drop,
                                             point_pos_drop=a.point_pos_drop, no_says=no_says, doc_id=doc_id,
                                             retro_write_cost=a.retro_write_cost, retro_write_target=a.retro_write_target,
                                             aux_sample=a.aux_sample, sparse_coda=a.sparse_coda,
                                             **({"step_drop": model.c.step_drop, "whole_drop": model.c.whole_drop, "self_feed": model.c.self_feed}
                                                if second and (model.c.step_drop or model.c.whole_drop or model.c.self_feed) else {}))
                if want_fp and _fp_rep is not None:
                    fp_logged.add(fp_key)
                    print(_fp_rep.format(f"step={step} stage={fp_key[0]} kind={fp_key[1]}"), flush=True)
                    for w_msg in _fp_rep.warnings(model):
                        print(f"WARNING [fastpaths]: {w_msg}", flush=True)
                (loss / grad_accum if grad_accum > 1 else loss).backward()
                seen += idx.numel()
                if step_stats is not None:
                    step_stats.append(stats)
            if step_stats:
                mean_k = ("tok", "halt", "says", "write", "retro_write", "reads")
                sum_k = ("u1_ent", "u1_rand", "u1_open")
                merged = {}
                for k in mean_k:
                    vs = [s[k] for s in step_stats if k in s]
                    if vs:
                        merged[k] = sum(vs) / len(vs)
                for k in sum_k:
                    vs = [s[k] for s in step_stats if k in s]
                    if vs:
                        merged[k] = sum(vs)
                stats = merged
            model.clear_unused_regime_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if cfg.moe_experts:
                model.update_moe_biases(rate=a.moe_bias_rate)
            if swa_from and step >= swa_from and ((step - swa_from) % a.swa_every == 0 or step == a.steps):
                with torch.no_grad():
                    if swa_sum is None:
                        swa_sum = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
                    else:
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                swa_sum[k].add_(v.detach().cpu().float())
                    swa_n += 1

            if step % 100 == 0:
                if dev == "cuda":
                    torch.cuda.empty_cache()  # batches differ in shape; unused blocks would otherwise pile up
                now = time.time()  # the statistics are tensors: reading them here is the print's wait, not every step's
                print(f"step {step:6d}  loss {stats['tok']:.4f}  halt {stats['halt']:.3f}  says {stats['says']:.4f}  write {stats['write']:.2f}  "
                      + (f"rwrite {stats['retro_write']:.3f}  " if "retro_write" in stats else "")
                      + f"lr {lr:.1e}  p_seq {p_seq:.2f}  "
                      + (f"reads {stats['reads']:.3f}  " if "reads" in stats else "")
                      + f"{seen / (now - t0) / 1e3:.0f}k tok/s, {(seen - lap[1]) / (now - lap[0]) / 1e3:.0f}k over the last 100"
                      + (f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else "")
                      + (f"  | u1: {int(stats['u1_ent'])} ent, {int(stats['u1_rand'])} rand, {int(stats['u1_open'])} open"
                         if "u1_ent" in stats else ""), flush=True)
                lap = (now, seen)
                if a.swap:
                    print("  swap: " + "  ".join(f"{kind} batches {b:.0f}: {r / max(b, 1):.1f} of {a.swap} rows swapped words ({e / max(b, 1):.0f} eligible), "
                                                 f"{s / max(w, 1):.1%} of word tokens" for kind, (b, r, e, w, s) in zip(("task", "story"), tally.tolist())), flush=True)
                    tally.zero_()
            if (a.eval_every > 0 and step % a.eval_every == 0) or step == last:
                drawn = rng_state(dev)  # (the evaluation takes nothing from training's random draws: their state is put back after it)
                model.eval()
                # The five columns in one call: the sets written once a batch, the turns with their chains counted from the pass that
                # scores them without (the same numbers as a call a column; 19 November, build/es1)
                chains = a.adapt and a.adapt_by == "chains"
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev == "cuda"):
                    got = teacher_forced_many(model, held_out, [dict(), dict(overlay=False), dict(thr=ONE_LOOP), dict(thr=ALL_LOOPS)] + [dict(chains=True)] * chains)
                    (score, loops), blind, one, full = got[0], *(grouped(r[0]) for r in got[1:4])
                    strict = got[4][0] if chains else score  # what the mix goes by
                    ex_strict = ex_ans = None
                    if adapt_extra is not None:
                        ex_cols = [dict(chains=chains), dict(after_think=True)]
                        ex_got = teacher_forced_many(model, adapt_extra, ex_cols)
                        ex_strict, ex_ans = ex_got[0][0], ex_got[1][0]
                    new = grouped(teacher_forced(model, unseen)[0]) if unseen else None
                    sh_scores = score_sheets(model, held_sheets) if held_sheets else None
                    if stories:
                        nats, n = text_loss(model, held_stories)
                        print(f"  eval stories: {nats / n:.3f} nats/token, {nats / story_chars / math.log(2):.3f} bits/character", flush=True)
                    if held_sets:
                        print("  eval held-out bits/character: " + "  ".join(f"{name} {text_loss(model, d)[0] / c / math.log(2):.3f}"
                                                                            for name, d, c in held_sets), flush=True)
                model.train()
                set_rng_state(drawn, dev)
                print("  eval turns correct: " + "  ".join(f"{k} {v:.1%}" for k, v in grouped(score).items())
                      + f"  | loops/token {loops:.2f}  | far, no overlay {blind['memory/far']:.1%}\n"
                      + f"       logic/all with one loop {one['logic']:.1%}/{one['all']:.1%}, with every loop {full['logic']:.1%}/{full['all']:.1%}"
                      + (f", on the held split {new['logic']:.1%}/{new['all']:.1%}" if new else ""), flush=True)
                if ex_strict is not None:
                    ex_g = grouped(ex_strict, extra=True)
                    ex_ga = grouped(ex_ans, extra=True)
                    bn = by_name(ex_strict)
                    fmt_p = lambda v: "n/a" if math.isnan(v) else f"{v:.1%}"
                    v2_bits = " ".join(f"{nm}:{bn[nm, 0]/bn[nm, 1]:.0%}" for nm in V2_NAMES if bn[nm, 1])
                    print(f"  eval v2: tier4 {fmt_p(ex_g['tier4'])}  | cot_v2 {fmt_p(ex_g['cot_v2'])} (ans {fmt_p(ex_ga['cot_v2'])})"
                          + (f"  [{v2_bits}]" if v2_bits else ""), flush=True)
                # The mix moves at the evaluations every --eval-every steps alone: one at a --stop-at between them leaves it, so that a
                # run carried on from there is given what the run that did not stop had
                if (a.adapt or a.adapt_streams) and a.eval_every > 0 and step % a.eval_every == 0:
                    ex_for_mix = ex_strict if chains else ex_ans
                    strict_all = _merge_adapt_score(strict, ex_for_mix) if ex_for_mix is not None else strict
                    if a.adapt:
                        errors, times = remix(strict_all, errors, hi=a.adapt_max, base_weights=mix)
                        data.mix.copy_(mix * times)  # the workers read it from shared memory ...
                        print("  mix: " + "  ".join(f"{TASKS[i][0]} x{times[i]:.1f}" for i in times.argsort(descending=True)[:8].tolist())
                              + f"  | {int((times < 0.5).sum())} tasks under x0.5", flush=True)
                    if a.adapt_streams:
                        tk_e = task_weighted_err(strict_all, mix)
                        sh_e = 0.0
                        sh_mult = None
                        if held_sheets and sh_scores is not None:
                            sheet_err, sh_mult, sh_e = remix_sheet(sh_scores, base_sheet_mix, before=sheet_err)
                            data.sheet_mix.copy_(base_sheet_mix * sh_mult)
                            sh_bits = " ".join(f"{nm}:{r_i/max(1,t_i):.0%}" for nm, (r_i, t_i) in sh_scores.items() if t_i > 0)
                            print(f"  eval sheets: {1.0 - sh_e:.1%}  [{sh_bits}]", flush=True)
                        in_anneal = bool(fall > 0 and step >= a.steps - fall)
                        stream_err, new_sp = remix_streams(tk_e, sh_e, base_stream_p, before_err=stream_err, err_ref=a.stream_err_ref,
                                                           task_floor=a.stream_task_floor, anneal=in_anneal)
                        data.stream_p.copy_(new_sp)
                        sh_top = ("  | sheet_mix: " + " ".join(
                            f"{SHEET_MODES[i]} x{sh_mult[i]:.1f}" for i in sh_mult.argsort(descending=True)[:4].tolist() if base_sheet_mix[i] > 0
                        )) if sh_mult is not None else ""
                        print(f"  streams: story {100*new_sp[0]:.1f}% (base {100*base_stream_p[0]:.1f}%)  "
                              f"sheet {100*new_sp[1]:.1f}% (base {100*base_stream_p[1]:.1f}%)  "
                              f"task {100*new_sp[2]:.1f}% (base {100*base_stream_p[2]:.1f}%)  "
                              f"[err tk={tk_e:.1%} sh={sh_e:.1%}]{' [anneal]' if in_anneal else ''}{sh_top}", flush=True)
                    data.mix_at.fill_(step * grad_accum)  # ... for the batches of the steps after this one, which wait for it
                save(model, out, step=step, tune=tune)  # (tune: a fine-tune, for --start-step)
                # what --start-step needs to carry on exactly: the optimizer, the random generators, the mix, the error rates, the warm-up
                opt_ckpt = {"step": step, "opt": opt.state_dict(), "opt_names": opt_names, "rng": rng_state(dev), "mix": data.mix.clone(),
                            "base_mix": mix.clone(), "errors": errors, "warm": warm, "adapt_by": a.adapt_by,
                            "sweep_ctr": int(getattr(model, "_sweep_ctr", 0)), "grad_accum": grad_accum}
                if a.adapt_streams:
                    opt_ckpt.update({
                        "stream_p": data.stream_p.clone(), "base_stream_p": base_stream_p.clone(), "stream_err": stream_err,
                        "sheet_mix": data.sheet_mix.clone(), "base_sheet_mix": base_sheet_mix.clone(), "sheet_err": sheet_err,
                    })
                if swa_n:
                    save_swa(model, swa_sum, swa_n, out / "swa", step=step, tune=tune)
                    opt_ckpt["swa"] = {"sum": swa_sum, "n": swa_n, "from": swa_from, "every": a.swa_every}
                    print(f"  saved SWA average of {swa_n} snapshots -> {out / 'swa' / 'model.pt'}", flush=True)
                torch.save(opt_ckpt, out / "optim.pt")
                if dev == "cuda":
                    torch.cuda.empty_cache()  # evaluation's batch shapes would otherwise stay reserved
                    torch.cuda.reset_peak_memory_stats()  # the peak printed with each step is training's
                lap = (time.time(), seen)
            if step >= last:
                break
    finally:
        data.mix_at.fill_(2**62)  # (no worker waits for a mix any more: they are let go, even on error or interrupt)
    if a.then:  # the next run, in this process, on this model: this run's loader and optimizer are let go first
        import gc
        del batches, it, data, opt, swa_sum
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        then(a, model)


def then(a, carried):
    """(`--then`) The next run, in this process: on the carried model, or from its own --resume where there is none."""
    import contextlib
    import shlex
    with open(a.then_log, "a") if a.then_log else contextlib.nullcontext() as log, contextlib.redirect_stdout(log) if log else contextlib.nullcontext():
        main(shlex.split(a.then), carried=carried)


if __name__ == "__main__":
    main()
