"""Practical Parallel Teacher-Forced RLVR (GRPO) for SLM.

Draws all latent loop decisions (stop gate, says slots, thought words, pointer span) in parallel
across (B_q * K, L) inside ONE `SLM.forward(..., pick=PickTF(...))` pass — ~10x faster than
token-by-token closed-loop `SLM.step` rollouts, with zero host-bound tail.

Supports all modern SLM features:
  - mHC cross-pass lanes (`lanes`, `lane_k`)
  - Pass-AttnRes (`pass_attn`)
  - Start-conditioned pointer spans (`point_pos`, `point_span`, `point_span_mono`, `aim_mlp`, `nowhere`)
  - Span readback (`point_mid`, `point_ctx`)
  - Step gate (`step_gate`, `step_gate_dx`), halt delta (`halt_delta`), coda (`coda`)
  - Multi-head memory read (`mem_read_heads`), retro-bind (`retro_bind`), LexEnt (`lex_ent`)
  - Deep chains past `max_loops` (`beyond`)

Provides:
  - `PickTF`: vectorized sampler + compact trajectory recorder (`T=0` is bit-identical to greedy `forward()`)
  - `rollout_tf`: ONE-pass parallel rollout + exact-match verifiable reward grading + GRPO advantages
  - `replay` & `decision_logp`: ONE-pass differentiable teacher-forced log-prob recomputation
    (`replay_logp == sampled_logp` verified to <1e-9 in fp64)
  - `grpo_loss`: PPO/GRPO clipped surrogate + exact Schulman k3 KL-to-ref penalty + optional coda answer CE
"""
from collections import Counter
from dataclasses import dataclass
import math
import random
import time

import torch
import torch.nn.functional as F

from slm import tasks
from slm.data import as_tensor, most_sheets
from slm.model import SPAN, rope, stop_cut, wide
from slm.tok import CAP, HARNESS_ONLY, LOAD, PAD, VOCAB

DEFAULT_TASKS = (
    "grid_steps",
    "rel_compose",
    "world_track",
    "rules_branch",
    "sort",
    "word_math",
)

FREEZE_BASE_PREFIXES = (
    "emb.", "word.", "word_in.", "vocab",
    "pre.", "lex_ent.",
    "mem.v.", "mem.gate.", "mem.eta",
    "mem.retro_",
)


def freeze_base_params(model):
    """Freeze prelude, token embeddings, LexEnt, and overlay-write/retro-binder parameters during RLVR.

    Leaves 100% of reasoning loop, pointers, halt/says gates, mHC/Pass-AttnRes, memory-read, and coda
    trainable while keeping OOW, fact-sheet, word-order, and open-text base representations locked.
    Returns `(trainable_params, frozen_params)`.
    """
    n_train = n_frozen = 0
    for name, p in model.named_parameters():
        if any(name == pref or name.startswith(pref) for pref in FREEZE_BASE_PREFIXES):
            p.requires_grad_(False)
            n_frozen += p.numel()
        else:
            p.requires_grad_(True)
            n_train += p.numel()
    return n_train, n_frozen


def make_ban(model, device):
    """Output token mask matching `evaluate.py` (bans harness-only tokens & CAP without words)."""
    ban = torch.zeros(VOCAB + model.c.words, device=device)
    ban_cap = (not model.c.words) or getattr(model.tok, "is_unigram", False)
    bad = [t for t in range(256, VOCAB) if t in HARNESS_ONLY or (t == CAP and ban_cap)]
    if bad:
        ban[bad] = float("-inf")
    return ban


def _mask_topk(logits, top_k):
    """Keep top-k entries per row (in-place-safe copy) when `top_k > 0`; unchanged when `top_k <= 0`."""
    if not top_k or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    kth = logits.topk(top_k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


@dataclass
class Traj:
    """Compact teacher-forced rollout trajectories for differentiable `replay` & GRPO updates."""
    idx: torch.Tensor             # (B, L) long
    ran: torch.Tensor             # (B, L) long: passes run at each position (PAD = 1)
    thoughts: torch.Tensor        # (B, P, slots, L) long (-1 = none)
    points: torch.Tensor          # (B, P, 2, L) long (-1 = none)
    far: torch.Tensor             # (F, 2) long or None: positions with ran > max_loops
    # Sparse drawn decision records (only at `mine` positions that ran pass r):
    d_r: torch.Tensor             # (M,) long
    d_b: torch.Tensor             # (M,) long
    d_t: torch.Tensor             # (M,) long
    d_hgo: torch.Tensor           # (M,) bool
    d_has: torch.Tensor           # (M, slots) bool
    d_words: torch.Tensor         # (M, slots) long
    d_point: torch.Tensor         # (M,) long (-1 = not asked, 0/1 = drawn)
    d_first: torch.Tensor         # (M,) long (-1 = none, -2 = nowhere, >=0 = abs pos)
    d_last: torch.Tensor          # (M,) long (-1 = none, -2 = nowhere, >=0 = abs pos)
    d_lp: torch.Tensor            # (M,) float64: exact rollout log-prob per drawn event
    old_per: torch.Tensor         # (B, L) float64: sum of rollout log-probs per position
    # Turn reward / advantage metadata:
    mine: torch.Tensor            # (B, L) bool: positions whose next token is model-owned
    adv: torch.Tensor = None      # (B, L) float32: GRPO group-relative advantage per position
    good: torch.Tensor = None     # (B, L) bool: model-owned positions of exact-match turns
    pos_good: torch.Tensor = None # (B, L) bool: model-owned positions of exact-match turns with adv > 0
    turns: int = 0
    n_good: int = 0
    n_active: int = 0
    sets: torch.Tensor = None     # optional (B, S, keys, dv)
    load_at: torch.Tensor = None  # optional (B, S)
    ref_per: torch.Tensor = None  # optional (B, L) float32: frozen reference policy log-probs
    K: int = 1

    def slice_rows(self, rows):
        """Return a sub-Traj containing only batch rows `rows` (1D long tensor or slice), preserving groups."""
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.idx.device)
        B = self.idx.shape[0]
        row_map = torch.full((B,), -1, dtype=torch.long, device=self.idx.device)
        row_map[rows] = torch.arange(len(rows), device=self.idx.device)
        dm = row_map[self.d_b] >= 0
        nb = row_map[self.d_b[dm]]
        far = None
        if self.far is not None and len(self.far):
            fm = row_map[self.far[:, 0]] >= 0
            if fm.any():
                far = torch.stack((row_map[self.far[fm, 0]], self.far[fm, 1]), 1)
        return Traj(
            idx=self.idx[rows],
            ran=self.ran[rows],
            thoughts=self.thoughts[rows],
            points=self.points[rows],
            far=far,
            d_r=self.d_r[dm],
            d_b=nb,
            d_t=self.d_t[dm],
            d_hgo=self.d_hgo[dm],
            d_has=self.d_has[dm],
            d_words=self.d_words[dm],
            d_point=self.d_point[dm],
            d_first=self.d_first[dm],
            d_last=self.d_last[dm],
            d_lp=self.d_lp[dm],
            old_per=self.old_per[rows],
            mine=self.mine[rows],
            adv=None if self.adv is None else self.adv[rows],
            good=None if self.good is None else self.good[rows],
            pos_good=None if self.pos_good is None else self.pos_good[rows],
            turns=self.turns,
            n_good=self.n_good,
            n_active=self.n_active or (0 if self.adv is None else int((self.adv != 0.0).sum().item())),
            sets=None if self.sets is None else self.sets[rows],
            load_at=None if self.load_at is None else self.load_at[rows],
            ref_per=None if self.ref_per is None else self.ref_per[rows],
            K=self.K,
        )


class PickTF:
    """Vectorized pass-by-pass decision sampler for `SLM.forward(..., pick=...)` and `SLM.beyond(..., pick=...)`.

    Draws decisions stochastically only where `mine[b, t]` is True (model-owned reply positions);
    everywhere else takes the exact greedy decision of `SLM.forward` (`temp == 0` takes greedy
    everywhere, matching `SLM.forward()` bit-for-bit).
    """

    def __init__(self, mine, temp=0.7, stop_temp=None, says_temp=None, top_k=0, seed=0, device=None):
        self.mine = mine
        self.temp = float(temp)
        self.stop_temp = self.temp if stop_temp is None else float(stop_temp)
        self.says_temp = self.temp if says_temp is None else float(says_temp)
        self.top_k = int(top_k)
        dev = mine.device if device is None else torch.device(device)
        self.gen = torch.Generator(device=dev).manual_seed(int(seed))
        B, L = mine.shape
        self.B, self.L = B, L
        self.ran = torch.zeros((B, L), dtype=torch.long, device=dev)
        self.feed_recs = []   # per pass: (r, b_go, t_go, words_go, first_go, last_go) for real going rows
        self.drawn_recs = []  # per pass: (r, b_m, t_m, hgo_m, has_m, words_m, point_m, first_m, last_m, lp_m)
        self.max_r = 0
        self.stats = Counter()
        self._pts = None  # v23: lazy (B, top, 2, L) int32 visited-span history when c.point_vis

    def _bern(self, logit, T, greedy):
        if T <= 0.0:
            return greedy, torch.zeros_like(logit, dtype=torch.float32)
        z = wide(logit) / T
        x = torch.rand(z.shape, generator=self.gen, device=z.device) < torch.sigmoid(z)
        return x, F.logsigmoid(torch.where(x, z, -z))

    def _cat(self, scores, T):
        if T <= 0.0:
            x = scores.argmax(-1)
            return x, torch.zeros(len(x), dtype=torch.float32, device=scores.device)
        z = _mask_topk(wide(scores) / T, self.top_k)
        probs = torch.softmax(z, -1)
        x = torch.multinomial(probs, 1, generator=self.gen)[:, 0]
        lp = F.log_softmax(z, -1).gather(1, x[:, None])[:, 0]
        return x, lp

    def _tally(self, kind, drawn, greedy):
        # Keep GPU tensor tallies (zero per-pass `.item()` CUDA syncs during rollout!).
        self.stats[kind, "drawn"] = self.stats.get((kind, "drawn"), 0) + drawn.numel()
        diff = (drawn != greedy).sum()
        prev = self.stats.get((kind, "differ"))
        self.stats[kind, "differ"] = diff if prev is None else (prev + diff)

    def counts(self):
        return Counter({k: (int(v.item()) if torch.is_tensor(v) else int(v)) for k, v in self.stats.items()})

    def _decide(self, model, r, b, t, h_rows, stop_rows, cut_rows, real_rows, once_rows, table, keys, kn_full=None, top=None):
        """Core vectorized decision step shared by `main_step` and `beyond_step`."""
        c, D = model.c, model.c.max_loops
        top = c.top if top is None else int(top)
        N, dev = len(b), h_rows.device
        self.max_r = max(self.max_r, r)

        # Count pass execution for real positions (zero `.item()` CUDA syncs).
        if real_rows is None:
            self.ran.index_put_((b, t), torch.ones(N, dtype=torch.long, device=dev), accumulate=True)
            real_m = torch.ones(N, dtype=torch.bool, device=dev)
        else:
            real_m = real_rows
            self.ran.index_put_((b, t), real_m.to(torch.long), accumulate=True)

        mine_m = self.mine[b, t] & real_m
        if r == 0 and once_rows is not None:
            mine_m = mine_m & ~once_rows

        lp = torch.zeros(N, dtype=torch.float64, device=dev)
        late = (r >= D - 1) and (top > D)
        cut_r = cut_rows.clamp(max=0) if late else cut_rows

        # 1. Stop gate
        if r >= top - 1:
            hgo = torch.zeros(N, dtype=torch.bool, device=dev)
        else:
            greedy_stop = stop_rows > cut_r
            stopped = greedy_stop.clone()
            if mine_m.any():
                xs, lps = self._bern(stop_rows[mine_m] - cut_r[mine_m] if cut_r.ndim > 0 else stop_rows[mine_m] - cut_r,
                                     self.stop_temp, greedy_stop[mine_m])
                self._tally("stop", xs, greedy_stop[mine_m])
                stopped[mine_m] = xs
                lp[mine_m] += lps.double()
            hgo = ~stopped
            if r == 0 and once_rows is not None:
                hgo = hgo & ~once_rows

        has = torch.zeros((N, c.slots), dtype=torch.bool, device=dev)
        words = torch.full((N, c.slots), -1, dtype=torch.long, device=dev)
        point = torch.full((N,), -1, dtype=torch.long, device=dev)
        first = torch.full((N,), -1, dtype=torch.long, device=dev)
        last = torch.full((N,), -1, dtype=torch.long, device=dev)
        go = hgo.clone()

        # 2. Says slots, point? bit, onward gating, thought words, pointer span
        if c.feed and r < top - 1 and hgo.any():
            idx_go = hgo.nonzero()[:, 0]
            h_go = h_rows[idx_go]
            mg = mine_m[idx_go]
            g = model.says(h_go)
            g_has = (g[:, :c.slots] > 0).cumprod(-1).bool()
            has_go = g_has.clone()
            if mg.any():
                if self.says_temp > 0.0:
                    has_go[mg] = False
                    open_ = mg.clone()
                    lp_go = torch.zeros(len(idx_go), dtype=torch.float64, device=dev)
                    for k in range(c.slots):
                        if not open_.any():
                            break
                        om = open_.nonzero()[:, 0]
                        xk, lk = self._bern(g[om, k], self.says_temp, g[om, k] > 0)
                        self._tally("says", xk, g[om, k] > 0)
                        lp_go.index_add_(0, om, lk.double())
                        has_go[om, k] = xk
                        nxt_open = torch.zeros_like(open_)
                        nxt_open[om] = xk
                        open_ = nxt_open
                    lp.index_add_(0, idx_go, lp_go)
                else:
                    open_ = mg.clone()
                    for k in range(c.slots):
                        if not open_.any():
                            break
                        om = open_.nonzero()[:, 0]
                        self._tally("says", g_has[om, k], g_has[om, k])
                        nxt_open = torch.zeros_like(open_)
                        nxt_open[om] = g_has[om, k]
                        open_ = nxt_open

            pointing_go = None
            if c.point:
                pg = (g[:, 0] > 0) & (g[:, -1] > 0)
                pointing_go = pg.clone()
                asked = mg & has_go[:, 0]
                if asked.any():
                    am = asked.nonzero()[:, 0]
                    xp, lpp = self._bern(g[am, -1], self.says_temp, g[am, -1] > 0)
                    self._tally("point?", xp, g[am, -1] > 0)
                    lp.index_add_(0, idx_go[am], lpp.double())
                    point[idx_go[am]] = xp.long()
                    pointing_go[am] = xp
                pointing_go = pointing_go & has_go[:, 0]

            if late:
                if c.silent_on and r < D - 1 + c.silent_on:
                    need_go = torch.ones(len(idx_go), dtype=torch.bool, device=dev)
                else:
                    need_go = has_go[:, 0]
                go[idx_go] = need_go
                has_go = has_go & need_go[:, None]
                if c.point:
                    pointing_go = pointing_go & need_go

            has[idx_go] = has_go

            # 3. Thought words
            for k in range(c.slots):
                mk = has_go[:, k]
                if not mk.any():
                    continue
                rows_k = idx_go[mk]
                scores = F.linear(model.project_out(model.slot(h_rows[rows_k], k)), table, model.out_bias())
                w_g = scores.argmax(-1)
                is_m = mine_m[rows_k]
                if is_m.any() and self.temp > 0.0:
                    xm, lmw = self._cat(scores[is_m], self.temp)
                    self._tally("word", xm, w_g[is_m])
                    w_out = w_g.clone()
                    w_out[is_m] = xm
                    lp.index_add_(0, rows_k[is_m], lmw.double())
                else:
                    if is_m.any():
                        self._tally("word", w_g[is_m], w_g[is_m])
                    w_out = w_g
                words[rows_k, k] = w_out

            # 4. Pointer span (single-call `aims_split` + start-conditioned `aims_span_end` with cached `kn_full`)
            if c.point and pointing_go.any():
                rows_p = idx_go[pointing_go]
                bp, tp, hp = b[rows_p], t[rows_p], h_rows[rows_p]
                vis_p = None
                if c.point_vis and self._pts is not None and r > 0:
                    base_p = (tp // c.chunk - 1).clamp(min=0) * c.chunk
                    vis_p = model.vis_from_points(self._pts, bp, torch.full_like(bp, r), tp, base_p)
                s0_all, s1_pos, hq_p, base, valid_p, null_all = model.aims_split(
                    hp, keys, bp, tp, with_null=c.nowhere, kn_full=kn_full, vis=vis_p
                )
                W = s0_all.shape[-1]
                wi = torch.arange(W, device=dev)
                max_span = max(SPAN, 2 * c.chunk)
                f_g = s0_all.argmax(-1)
                keep_g = (s0_all.max(-1).values.float() > null_all[:, 0].float()) if c.nowhere else torch.ones_like(f_g, dtype=torch.bool)
                s1_g = model.aims_span_end(s1_pos, hq_p, base, valid_p, f_g)
                l_g = s1_g.masked_fill((wi < f_g[:, None]) | (wi >= f_g[:, None] + max_span), float("-inf")).argmax(-1)
                f_out = torch.where(keep_g, base + f_g, -1)
                l_out = torch.where(keep_g, base + l_g, -1)

                is_m = mine_m[rows_p]
                if is_m.any():
                    if self.temp <= 0.0:
                        f_m = torch.where(keep_g[is_m], base[is_m] + f_g[is_m], -2)
                        l_m = torch.where(keep_g[is_m], base[is_m] + l_g[is_m], -2)
                        self._tally("first", f_m, f_m)
                        f_out[is_m], l_out[is_m] = f_m, l_m
                    else:
                        s0 = wide(s0_all[is_m])
                        if c.nowhere:
                            s0 = torch.cat((s0, wide(null_all[is_m, 0])[:, None]), -1)
                        x0, lp0 = self._cat(s0, self.temp)
                        nowhere = (x0 == W) if c.nowhere else torch.zeros_like(x0, dtype=torch.bool)
                        self._tally("first", torch.where(nowhere, -1, x0), torch.where(keep_g[is_m], f_g[is_m], -1))
                        lp_pt = lp0.double()
                        base_m = base[is_m]
                        f_abs = torch.where(nowhere, -2, base_m + x0)
                        l_abs = torch.full_like(f_abs, -2)
                        there = ~nowhere
                        if there.any():
                            th_i = there.nonzero()[:, 0]
                            f_th_w = x0[th_i]
                            s1_th = model.aims_span_end(
                                s1_pos[is_m][th_i], hq_p[is_m][th_i], base_m[th_i], valid_p[is_m][th_i], f_th_w
                            )
                            s1 = wide(s1_th).masked_fill((wi < f_th_w[:, None]) | (wi >= f_th_w[:, None] + max_span), float("-inf"))
                            x1, lp1 = self._cat(s1, self.temp)
                            self._tally("last", x1, l_g[is_m][th_i])
                            l_abs[th_i] = base_m[th_i] + x1
                            lp_pt[th_i] += lp1.double()
                        f_out[is_m], l_out[is_m] = f_abs, l_abs
                        lp.index_add_(0, rows_p[is_m], lp_pt)
                first[rows_p], last[rows_p] = f_out, l_out
        elif late and hgo.any():
            if not (c.silent_on and r < D - 1 + c.silent_on):
                go = torch.zeros_like(go)

        # Record compact feed state (for replay `thoughts`/`points` on real going positions)
        if c.feed and r < top - 1:
            fg = go & real_m & (has[:, 0] | (first >= 0))
            if fg.any():
                self.feed_recs.append((
                    r,
                    b[fg],
                    t[fg],
                    torch.where(has[fg], words[fg], -1),
                    torch.where(first[fg] >= 0, first[fg], -1),
                    torch.where(first[fg] >= 0, last[fg], -1),
                ))
            if c.point and c.point_vis:
                fp = go & real_m & (first >= 0)
                if fp.any():
                    if self._pts is None:
                        self._pts = torch.full((self.B, top, 2, self.L), -1, dtype=torch.int32, device=dev)
                    self._pts[b[fp], r, 0, t[fp]] = first[fp].to(torch.int32)
                    self._pts[b[fp], r, 1, t[fp]] = last[fp].to(torch.int32)

        # Record sparse drawn events (strictly on `mine_m`)
        if mine_m.any():
            self.drawn_recs.append((
                r,
                b[mine_m],
                t[mine_m],
                hgo[mine_m],
                has[mine_m],
                words[mine_m],
                point[mine_m],
                first[mine_m],
                last[mine_m],
                lp[mine_m],
            ))

        given = torch.where(has & go[:, None], words, -1)
        where_on = (first >= 0) & go
        where = torch.stack((torch.where(where_on, first, -1), torch.where(where_on, last, -1)), 1)
        return go, given, where

    def main_step(self, model, r, h, stop, cut, active, real, once, table, place, keys, kn_full=None, top=None):
        """Hook called inside `SLM.forward` main loop at pass `r`."""
        B, T, _ = h.shape
        c, dev = model.c, h.device
        # At r == 0 every position (including PAD) runs pass 0; for r >= 1 `active & real` runs.
        if r == 0:
            b = torch.arange(B, device=dev)[:, None].expand(B, T).reshape(-1)
            t = torch.arange(T, device=dev)[None, :].expand(B, T).reshape(-1)
            h_r, s_r = h.reshape(-1, h.shape[-1]), stop.reshape(-1)
            cut_r = cut if cut.ndim == 0 else cut.reshape(-1)
            real_r = real.reshape(-1)
            once_r = None if once is None else once.reshape(-1)
            go, given_k, where_k = self._decide(model, r, b, t, h_r, s_r, cut_r, real_r, once_r, table, keys, kn_full=kn_full, top=top)
            active_next = go.view(B, T)
            given = given_k.view(B, T, c.slots)
            where = where_k.view(B, T, 2).transpose(1, 2)  # (B, 2, T)
            return active_next, given, where

        sel = active & real
        if not sel.any():
            return (torch.zeros_like(active),
                    torch.full((B, T, c.slots), -1, dtype=torch.long, device=dev),
                    torch.full((B, 2, T), -1, dtype=torch.long, device=dev))
        b, t = sel.nonzero(as_tuple=True)
        cut_r = cut if cut.ndim == 0 else cut[b, t]
        go, given_k, where_k = self._decide(model, r, b, t, h[b, t], stop[b, t], cut_r, None, None, table, keys, kn_full=kn_full, top=top)
        active_next = torch.zeros_like(active)
        active_next[b, t] = go
        given = torch.full((B, T, c.slots), -1, dtype=torch.long, device=dev)
        given[b, t] = given_k
        where = torch.full((B, 2, T), -1, dtype=torch.long, device=dev)
        where[b, 0, t] = where_k[:, 0]
        where[b, 1, t] = where_k[:, 1]
        return active_next, given, where

    def beyond_step(self, model, r, b, t, h, stop, cut, on, table, place, keys, kn_full=None, top=None):
        """Hook called inside `SLM.beyond` loop at pass `r` for rows `(b, t)`."""
        c, dev = model.c, h.device
        K = len(b)
        if not on.any():
            return (torch.zeros_like(on),
                    torch.full((K, c.slots), -1, dtype=torch.long, device=dev),
                    torch.full((K, 2), -1, dtype=torch.long, device=dev))
        idx_on = on.nonzero()[:, 0]
        cut_r = cut if cut.ndim == 0 else cut[idx_on]
        go_sub, given_sub, where_sub = self._decide(
            model, r, b[idx_on], t[idx_on], h[idx_on], stop[idx_on], cut_r, None, None, table, keys, kn_full=kn_full, top=top
        )
        on_next = torch.zeros_like(on)
        on_next[idx_on] = go_sub
        given_k = torch.full((K, c.slots), -1, dtype=torch.long, device=dev)
        given_k[idx_on] = given_sub
        where_k = torch.full((K, 2), -1, dtype=torch.long, device=dev)
        where_k[idx_on] = where_sub
        return on_next, given_k, where_k

    def build_traj(self, model, idx, sets=None, load_at=None, K=1):
        """Pack recorded rollout into a `Traj` ready for differentiable `replay`."""
        c, D = model.c, model.c.max_loops
        B, L = idx.shape
        dev = idx.device
        ran = self.ran.clone()
        ran = torch.where(idx == PAD, torch.ones_like(ran), ran)
        P = max(D - 1, self.max_r)
        thoughts = torch.full((B, P, c.slots, L), -1, dtype=torch.long, device=dev)
        points = torch.full((B, P, 2, L), -1, dtype=torch.long, device=dev)
        for r, br, tr_, wr, f0, f1 in self.feed_recs:
            if r < P:
                thoughts[br, r, :, tr_] = wr
                has_pt = f0 >= 0
                if has_pt.any():
                    points[br[has_pt], r, 0, tr_[has_pt]] = f0[has_pt]
                    points[br[has_pt], r, 1, tr_[has_pt]] = f1[has_pt]
        far = (ran > D).nonzero()
        far = far if len(far) else None

        if self.drawn_recs:
            d_r = torch.cat([torch.full((len(rec[1]),), rec[0], dtype=torch.long, device=dev) for rec in self.drawn_recs])
            d_b = torch.cat([rec[1] for rec in self.drawn_recs])
            d_t = torch.cat([rec[2] for rec in self.drawn_recs])
            d_hgo = torch.cat([rec[3] for rec in self.drawn_recs])
            d_has = torch.cat([rec[4] for rec in self.drawn_recs])
            d_words = torch.cat([rec[5] for rec in self.drawn_recs])
            d_point = torch.cat([rec[6] for rec in self.drawn_recs])
            d_first = torch.cat([rec[7] for rec in self.drawn_recs])
            d_last = torch.cat([rec[8] for rec in self.drawn_recs])
            d_lp = torch.cat([rec[9] for rec in self.drawn_recs])
        else:
            d_r = torch.empty(0, dtype=torch.long, device=dev)
            d_b = torch.empty(0, dtype=torch.long, device=dev)
            d_t = torch.empty(0, dtype=torch.long, device=dev)
            d_hgo = torch.empty(0, dtype=torch.bool, device=dev)
            d_has = torch.empty((0, c.slots), dtype=torch.bool, device=dev)
            d_words = torch.empty((0, c.slots), dtype=torch.long, device=dev)
            d_point = torch.empty(0, dtype=torch.long, device=dev)
            d_first = torch.empty(0, dtype=torch.long, device=dev)
            d_last = torch.empty(0, dtype=torch.long, device=dev)
            d_lp = torch.empty(0, dtype=torch.float64, device=dev)

        old_per = torch.zeros((B, L), dtype=torch.float64, device=dev)
        if len(d_b):
            old_per.index_put_((d_b, d_t), d_lp, accumulate=True)
        return Traj(
            idx=idx, ran=ran, thoughts=thoughts, points=points, far=far,
            d_r=d_r, d_b=d_b, d_t=d_t, d_hgo=d_hgo, d_has=d_has, d_words=d_words,
            d_point=d_point, d_first=d_first, d_last=d_last, d_lp=d_lp,
            old_per=old_per, mine=self.mine, sets=sets, load_at=load_at, K=K,
        )


def decision_logp(model, r, b, t, hs, stops, tr, table, keys, temp, stop_temp, says_temp=None, thr=0.5, top_k=0, kn_full=None, top=None):
    """Differentiable exact log-probability of drawn decisions at `(r, b, t)`.

    Written independently from `PickTF` so unit tests verify `replay == recorded` to <1e-9 in fp64.
    """
    c, D = model.c, model.c.max_loops
    top = c.top if top is None else int(top)
    dev = hs.device
    if len(r) == 0:
        return hs.new_zeros((0,), dtype=torch.float32)
    T, Ts = float(temp), float(stop_temp)
    Tg = T if says_temp is None else float(says_temp)
    assert T > 0.0 and Ts > 0.0 and Tg > 0.0, "decision_logp requires temp, stop_temp, says_temp > 0"

    hgo, has, words, point = tr.d_hgo, tr.d_has, tr.d_words, tr.d_point
    first, last = tr.d_first, tr.d_last
    cut = stop_cut(thr, dev)
    late = (r >= D - 1) & (top > D)
    cut_r = torch.where(late, cut.clamp(max=0), cut)
    decides = r < top - 1

    # 1. Stop gate
    zs = (wide(stops) - cut_r) / Ts
    lp = torch.where(decides, F.logsigmoid(torch.where(hgo, -zs, zs)), zs.new_zeros(()))

    if not c.feed:
        return lp

    # 2. Says gate + point? bit (only on decides & hgo rows)
    says_m = (decides & hgo).nonzero()[:, 0]
    if len(says_m):
        gate = wide(model.says(hs[says_m]))
        has_s = has[says_m]
        open_ = torch.ones(len(says_m), dtype=torch.bool, device=dev)
        s_lp = gate.new_zeros((len(says_m),))
        for k in range(c.slots):
            zk = gate[:, k] / Tg
            s_lp = s_lp + torch.where(open_, F.logsigmoid(torch.where(has_s[:, k], zk, -zk)), 0.0)
            open_ = open_ & has_s[:, k]
        if c.point:
            asked = has_s[:, 0]
            zp = gate[:, -1] / Tg
            s_lp = s_lp + torch.where(asked, F.logsigmoid(torch.where(point[says_m] == 1, zp, -zp)), 0.0)
        lp = lp.index_add(0, says_m, s_lp)

    # 3. Thought words
    says = decides & hgo
    for k in range(c.slots):
        m = (says & has[:, k]).nonzero()[:, 0]
        if len(m):
            z = _mask_topk(wide(F.linear(model.project_out(model.slot(hs[m], k)), table, model.out_bias())) / T, top_k)
            lp = lp.index_add(0, m, F.log_softmax(z, -1).gather(1, words[m, k][:, None])[:, 0])

    # 4. Pointer span (with exact start-conditioned `first_at` for `point_span` + cached `kn_full`)
    if c.point:
        m = (says & has[:, 0] & (point == 1)).nonzero()[:, 0]
        if len(m):
            f = first[m]
            vis_m = None
            if c.point_vis:
                bm, rm, tm = b[m], r[m], t[m]
                base_m = (tm // c.chunk - 1).clamp(min=0) * c.chunk
                vis_m = model.vis_from_points(tr.points, bm, rm, tm, base_m)
            if c.nowhere:
                score, base, null_all = model.aims(hs[m], keys, b[m], t[m], with_null=True, first_at=f, kn_full=kn_full, vis=vis_m)
            else:
                score, base = model.aims(hs[m], keys, b[m], t[m], with_null=False, first_at=f, kn_full=kn_full, vis=vis_m)
            W = score.shape[-1]
            s0 = wide(score[:, 0])
            if c.nowhere:
                s0 = torch.cat((s0, wide(null_all[:, 0])[:, None]), -1)
            i0 = torch.where(f == -2, W, f - base)
            lp = lp.index_add(0, m, F.log_softmax(_mask_topk(s0 / T, top_k), -1).gather(1, i0[:, None])[:, 0])
            there = (f >= 0).nonzero()[:, 0]
            if len(there):
                wi = torch.arange(W, device=dev)
                fi = (f - base)[there][:, None]
                max_span = max(SPAN, 2 * c.chunk)
                s1 = wide(score[there, 1]).masked_fill((wi < fi) | (wi >= fi + max_span), float("-inf"))
                lp = lp.index_add(0, m[there], F.log_softmax(_mask_topk(s1 / T, top_k), -1).gather(1, (last[m][there] - base[there])[:, None])[:, 0])
    return lp


def replay(model, tr, temp, stop_temp=None, says_temp=None, thr=0.5, top_k=0, answer=False, answer_pos_only=False, cap=None):
    """One differentiable teacher-forced forward pass over `tr`.

    Returns:
      - per: (B, L) per-position sum of decision log-probs (with grad)
      - missed: int count of real positions whose pass count differed from rollout (0 for exact replay)
      - ce: scalar answer cross-entropy on correct rollouts (through `coda` when present), or None
      - ev_lp: (M,) per-event decision log-probs (for exact verification / event-level diagnostics)
    """
    c, D = model.c, model.c.max_loops
    top = c.top if cap is None else min(c.top, max(D, int(cap)))
    B, L = tr.idx.shape
    dev = tr.idx.device
    stop_temp = temp if stop_temp is None else stop_temp
    says_temp = temp if says_temp is None else says_temp
    cis = rope(0, L, c.hd, dev)
    out = model(
        tr.idx, thr=thr, deep=True, sets=tr.sets, load_at=tr.load_at,
        thoughts=tr.thoughts, points=tr.points if c.point else None,
        far=tr.far, ran=tr.ran, cis=cis, head=False, cap=cap,
    )
    h, stop, ran, _, *rest = out
    keys = rest.pop(0) if c.point else None
    late = rest.pop(0) if tr.far is not None else None
    coda_pair = rest.pop(0) if c.coda else None
    table = model.table()
    kn_full = model._spots_kn_full(keys) if keys is not None else None
    R = len(h)

    passes = ran.sum(0)
    if late is not None:
        lb, lt, lh, lstop, lran = late[:5]
        passes = passes.index_put((lb, lt), lran.sum(0), accumulate=True)
    real = tr.idx != PAD
    missed = int(((passes != tr.ran) & real).sum().item())

    # Gather (hs, stops) at every drawn event (d_r, d_b, d_t) in original event order
    M = len(tr.d_r)
    if M > 0:
        in_main = tr.d_r < D
        hs = h.new_empty((M, h.shape[-1]))
        stops = stop.new_empty((M,))
        if in_main.any():
            im = in_main.nonzero()[:, 0]
            hs[im] = h[tr.d_r[im], tr.d_b[im], tr.d_t[im]]
            stops[im] = stop[tr.d_r[im], tr.d_b[im], tr.d_t[im]]
        if (~in_main).any():
            assert late is not None, "drawn events past max_loops require `late` records"
            il = (~in_main).nonzero()[:, 0]
            row_idx = torch.full((B, L), -1, dtype=torch.long, device=dev)
            row_idx[lb, lt] = torch.arange(len(lb), device=dev)
            k = row_idx[tr.d_b[il], tr.d_t[il]]
            s = tr.d_r[il] - D
            hs[il] = lh[s, k]
            stops[il] = lstop[s, k]
        ev_lp = decision_logp(
            model, tr.d_r, tr.d_b, tr.d_t, hs, stops, tr, table, keys,
            temp, stop_temp, says_temp=says_temp, thr=thr, top_k=top_k, kn_full=kn_full, top=top,
        )
        per = torch.zeros((B, L), dtype=ev_lp.dtype, device=dev).index_put((tr.d_b, tr.d_t), ev_lp, accumulate=True)
    else:
        ev_lp = h.new_zeros((0,), dtype=torch.float32)
        per = h.new_zeros((B, L), dtype=torch.float32)

    ce = None
    ans_mask = tr.pos_good if answer_pos_only else tr.good
    if answer and ans_mask is not None and ans_mask.any():
        gb, gt = ans_mask.nonzero(as_tuple=True)
        if c.coda:
            _, x_final = coda_pair
            z_final = model.norm(model._coda(x_final, cis))
            hl = z_final[gb, gt]
        else:
            lastp = tr.ran[gb, gt] - 1
            hl = h[lastp.clamp(max=R - 1), gb, gt]
            if late is not None and (lastp >= R).any():
                row_idx = torch.full((B, L), -1, dtype=torch.long, device=dev)
                row_idx[lb, lt] = torch.arange(len(lb), device=dev)
                k = row_idx[gb, gt]
                hl = torch.where((lastp >= R)[:, None], lh[(lastp - R).clamp(0, len(lh) - 1), k.clamp(min=0)], hl)
        y = tr.idx[gb, (gt + 1).clamp(max=L - 1)]
        denom = max(1, int(ans_mask.sum().item()))
        ce = F.cross_entropy(wide(F.linear(model.project_out(hl), table, model.out_bias())), y, reduction="sum") / denom
    return per, missed, ce, ev_lp


def make_questions(n, seed, tok, max_len=512, chunk=256, names=DEFAULT_TASKS, reach=36,
                   narrow=None, near=None, follow=None, prose_cmp=None, varied_body=None, long_oow=None):
    """Sample `n` conversations drawn from `names` (using `tasks.TASKS` relative weights) and pack as tensors."""
    want = set(names)
    known = {t[0] for t in tasks.TASKS}
    bad = want - known
    assert not bad, f"unknown RLVR tasks: {sorted(bad)}"
    cum = tasks.boosted({name: (tasks.TRAIN.get(name, w) if name in want else 0) for name, _, w in tasks.TASKS})
    was_reach = tasks.REACH
    tasks.REACH = reach
    try:
        convs = [
            tasks.conversation(
                random.Random(f"{seed}-{i}"), max_len, chunk, tok, cum=cum,
                narrow=tasks.NARROW if narrow is None else narrow,
                near=tasks.NEAR if near is None else near,
                follow=tasks.FOLLOW_RATE if follow is None else follow,
                prose_cmp=tasks.PROSE_CMP if prose_cmp is None else prose_cmp,
                varied_body=tasks.VARIED_BODY if varied_body is None else varied_body,
                long_oow=tasks.LONG_OOW if long_oow is None else long_oow,
            )
            for i in range(n)
        ]
    finally:
        tasks.REACH = was_reach
    return as_tensor(convs, max_len, chunk, most_sheets(max_len))


@torch.no_grad()
def rollout_tf(model, conv, sheets=None, load_at=None, K=4, temp=0.7, stop_temp=None, says_temp=None,
               top_k=0, thr=0.5, alpha=0.005, most=0.35, gated=True, scale=True,
               soft=0.0, seed=0, cast=None, cap=None):
    """Run K parallel teacher-forced rollouts per conversation in ONE forward pass, grade exact-match
    verifiable rewards per turn, and compute GRPO group-relative advantages.

    Returns `(traj, stats)` where `stats` is a dict with overall & per-task EM, passes, moved%, timing.
    """
    t0 = time.time()
    c = model.c
    dev = next(model.parameters()).device
    B_q, L = conv.shape[0], conv.shape[-1]
    idx_q = conv[:, 0].long().to(dev)
    mask_q = conv[:, 1].to(dev) > 0
    tid_q = conv[:, 2].long().to(dev)
    turn_q = conv[:, 3].long().to(dev)

    # Positions whose next token is model-owned (answer tokens + <eot>)
    mine_q = F.pad(mask_q[:, 1:], (0, 1), value=False) & (idx_q != PAD)
    turn_pred_q = F.pad(turn_q[:, 1:], (0, 1), value=0)
    tid_pred_q = F.pad(tid_q[:, 1:], (0, 1), value=0)

    # Repeat each conversation K times (contiguous groups: q*K .. q*K + K - 1)
    idx = idx_q.repeat_interleave(K, dim=0)
    mine = mine_q.repeat_interleave(K, dim=0)

    sets = None
    la = None
    if sheets is not None and load_at is not None and (load_at >= 0).any():
        sh = sheets.long().to(dev)
        la_q = load_at.long().to(dev)
        with (cast() if cast is not None else torch.no_grad()):
            sets_q = model.write_sets(sh)
        sets = sets_q.repeat_interleave(K, dim=0)
        la = la_q.repeat_interleave(K, dim=0)

    pick = PickTF(mine, temp=temp, stop_temp=stop_temp, says_temp=says_temp, top_k=top_k, seed=seed, device=dev)
    cis = rope(0, L, c.hd, dev)
    if cast is not None:
        with cast():
            h_final, info = model(idx, thr=thr, sets=sets, load_at=la, cis=cis, head=False, pick=pick, cap=cap)
    else:
        h_final, info = model(idx, thr=thr, sets=sets, load_at=la, cis=cis, head=False, pick=pick, cap=cap)

    # Score ONLY model-owned reply positions (avoids materializing full (B, L, V) logits -> ~25x less VRAM!)
    ban = make_ban(model, dev)
    table = info["table"]
    ob = info.get("out_bias")
    ok_tok = torch.zeros((B_q * K, L - 1), dtype=torch.bool, device=dev)
    mine_pred = mine[:, :-1]
    if mine_pred.any():
        mb, mt = mine_pred.nonzero(as_tuple=True)
        h_sel = h_final[mb, mt]
        tgt_sel = idx[mb, mt + 1]
        # Chunk matmul over reply tokens so even huge batches stay tiny in VRAM
        blk = 2048
        preds = []
        for s in range(0, len(mb), blk):
            lg = F.linear(h_sel[s:s + blk], table, ob).float() + ban
            preds.append(lg.argmax(-1))
        ok_tok[mb, mt] = (torch.cat(preds) == tgt_sel)

    tr = pick.build_traj(model, idx, sets=sets, load_at=la, K=K)

    # Vectorized exact-match grading + GRPO group advantages per (conversation, turn) on CPU, then ONE transfer to GPU
    B = B_q * K
    adv_cpu = torch.zeros((B, L), dtype=torch.float32)
    good_cpu = torch.zeros((B, L), dtype=torch.bool)
    pos_good_cpu = torch.zeros((B, L), dtype=torch.bool)

    st = Counter()
    per_task = {}  # task_name -> [right, total, moved_groups, total_groups, passes_sum]
    mine_q_cpu = mine_q.cpu()
    turn_q_cpu = turn_pred_q.cpu()
    tid_q_cpu = tid_pred_q.cpu()
    ok_cpu = ok_tok.cpu()
    ran_cpu = tr.ran.cpu()

    for q in range(B_q):
        mq = mine_q_cpu[q]
        if not mq.any():
            continue
        tq = turn_q_cpu[q]
        turns_present = torch.unique(tq[mq]).tolist()
        s0, s1 = q * K, (q + 1) * K
        for j in turns_present:
            if j <= 0:
                continue
            pos = (tq == j) & mq
            pos_idx = pos.nonzero()[:, 0]
            pos_idx = pos_idx[pos_idx < L - 1]
            if len(pos_idx) == 0:
                continue
            tname = tasks.task_name(int(tid_q_cpu[q, pos_idx[0]].item()))
            ok_j = ok_cpu[s0:s1][:, pos_idx]            # (K, P_len)
            em_k = ok_j.all(dim=-1)                     # (K,) bool
            tacc_k = ok_j.float().mean(dim=-1)          # (K,)
            passes_k = ran_cpu[s0:s1][:, pos_idx].sum(dim=-1).float()  # (K,)
            n_pos = float(len(pos_idx))
            cost_k = (alpha * (passes_k - n_pos).clamp(min=0.0)).clamp(max=most)
            wrong_r = (soft * tacc_k) if soft > 0.0 else (torch.zeros_like(cost_k) if gated else -cost_k)
            R = torch.where(em_k, 1.0 - cost_k, wrong_r)
            mean_r = R.mean()
            A = R - mean_r
            sd = A.pow(2).mean().sqrt()
            moved = bool((A.abs() > 1e-7).any().item())
            if scale:
                A = A / (sd + 1e-6) if sd > 1e-6 else torch.zeros_like(A)

            st["turns"] += 1
            st["moved"] += int(moved)
            st["right"] += int(em_k.sum().item())
            st["rollouts"] += K
            st["passes"] += float(passes_k.sum().item())
            st["reward_sum"] += float(R.sum().item())
            pt = per_task.setdefault(tname, [0, 0, 0, 0, 0.0])
            pt[0] += int(em_k.sum().item())
            pt[1] += K
            pt[2] += int(moved)
            pt[3] += 1
            pt[4] += float(passes_k.sum().item())

            adv_cpu[s0:s1, pos_idx] = A[:, None]
            good_cpu[s0:s1, pos_idx] |= em_k[:, None]
            pos_good_cpu[s0:s1, pos_idx] |= (em_k & (A > 0.0))[:, None]

    tr.adv = adv_cpu.to(dev)
    tr.good = good_cpu.to(dev)
    tr.pos_good = pos_good_cpu.to(dev)
    tr.turns = int(st["turns"])
    tr.n_good = int(good_cpu.sum().item())
    tr.n_active = int((adv_cpu != 0.0).sum().item())

    return tr, {
        "turns": int(st["turns"]),
        "moved": int(st["moved"]),
        "right": int(st["right"]),
        "rollouts": int(st["rollouts"]),
        "passes": float(st["passes"]),
        "reward": float(st["reward_sum"]) / max(1, int(st["rollouts"])),
        "seconds": time.time() - t0,
        "per_task": per_task,
        "pick_counts": pick.counts(),
    }


def grpo_loss(model, tr, temp, stop_temp=None, says_temp=None, thr=0.5, top_k=0,
              clip_eps=0.2, kl_beta=0.0, kl_clip=2.0, answer_weight=0.0, answer_pos_only=False, on_policy=False, cap=None):
    """Compute GRPO/PPO clipped surrogate + optional Schulman k3 KL penalty + optional coda answer CE.

    When `on_policy=True` (epoch 0 / single-epoch GRPO), uses `per.detach()` as `old_per` so BF16
    Triton-vs-PyTorch rollout/replay rounding never causes spurious ratio clipping, while keeping
    exact unbiased policy gradient `-A * d(per)/d(theta)`.

    When `kl_clip > 0`, the positive Schulman k3 tail (`diff = ref - cur > kl_clip`) is C1-linearized
    with continuous slope `exp(kl_clip) - 1`, preserving exact k3 on `[-10, kl_clip]` while preventing
    rare high-ratio tail draws from exploding `kl` and gradients by `exp(10) ~= 22,000x`.

    Returns `(total_loss, info_dict)` where `info_dict` contains `pg`, `kl`, `kl_clip_frac`, `ans`,
    `clip_frac`, `missed`, `per`.
    """
    per, missed, ce, _ = replay(
        model, tr, temp, stop_temp=stop_temp, says_temp=says_temp, thr=thr, top_k=top_k,
        answer=(answer_weight > 0.0), answer_pos_only=answer_pos_only, cap=cap,
    )
    active = (tr.adv != 0.0)
    denom = max(1, tr.n_active or int(active.sum().item()))

    if active.any():
        old_p = per.detach()[active] if on_policy else tr.old_per[active].to(per.dtype)
        log_ratio = (per[active] - old_p).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        a_act = tr.adv[active].to(per.dtype)
        surr1 = ratio * a_act
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_act
        pg = -torch.minimum(surr1, surr2).sum() / denom
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    else:
        pg = per.sum() * 0.0
        clip_frac = 0.0

    kl = per.new_zeros(())
    kl_clip_frac = 0.0
    if kl_beta > 0.0 and tr.ref_per is not None:
        # Unbiased non-negative Schulman k3 KL estimator on drawn positions: exp(ref - cur) - (ref - cur) - 1.
        # C1-linearize above `kl_clip` so single rare tail draws keep bounded slope instead of exp(10) blowups.
        dm = tr.mine & (tr.old_per != 0.0)
        if dm.any():
            diff = (tr.ref_per[dm].to(per.dtype) - per[dm]).clamp(-10.0, 10.0)
            if kl_clip is not None and kl_clip > 0.0:
                c_kl = float(kl_clip)
                d_lo = diff.clamp(max=c_kl)
                k3 = (torch.exp(d_lo) - d_lo - 1.0) + (math.exp(c_kl) - 1.0) * (diff - d_lo)
                kl_clip_frac = float((diff > c_kl).float().mean().item())
            else:
                k3 = torch.exp(diff) - diff - 1.0
            kl = k3.mean()

    total = pg + kl_beta * kl
    ans_val = 0.0
    if ce is not None and answer_weight > 0.0:
        total = total + answer_weight * ce
        ans_val = float(ce.detach().item())

    return total, {
        "pg": float(pg.detach().item()),
        "kl": float(kl.detach().item()),
        "kl_clip_frac": kl_clip_frac,
        "ans": ans_val,
        "clip_frac": clip_frac,
        "missed": missed,
        "per": per.detach(),
    }
