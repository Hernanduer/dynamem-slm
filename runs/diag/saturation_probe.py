"""Consistent, architecture-agnostic saturation & bottleneck analyzer for SLM checkpoints.

Designed to carry forward across checkpoints, training budgets, and model scales (e.g., E272, E273,
E274, and future width/depth/memory changes) with identical metrics and `--compare` table output.

Five orthogonal saturation lenses:
  1. Weight Spectral Saturation (SVD): normalized effective rank, stable rank, top-10% energy, RMS
     per subsystem (pre, loop, coda, mem, lex_ent, pointer, loop_ctrl, io, vocab).
  2. Live Activation & ReLU^2 MLP Utilization (on fixed held-out open prose + reasoning prompts):
     dead-neuron %, active firing density %, hyper-active %, and residual-stream effective rank.
  3. Loop-Depth & Memory Utility Ablations: NLL/bpc vs loop-pass cap (1, 2, 4, 8) and overlay
     (dM + lex_ent) ON vs OFF on 512-tok and 2048-tok held-out stories + reasoning turns.
  4. Empirical Parameter-Starvation Pressure (read-only held-out gradient / 1st-order Taylor share):
     `starvation_idx = taylor_share% / param_share%` (>1.5x = parameter-starved; <0.7x = headroom)
     measured separately on open prose and hard reasoning prompts.
  5. Training Scaling Trajectory (optional `--logs`): tokens/param ratio and bpc decay per token
     doubling across early / mid / late training intervals.

Usage:
    PYTHONPATH=build/wt-main .venv/bin/python runs/diag/saturation_probe.py \
        runs/local/mix14-e272-pre50k/s2c/swa/model.pt \
        --logs runs/local/mix14-e272-pre50k/train_s12a.log runs/local/mix14-e272-pre50k/train_s2c.log \
        --dev cuda --json runs/local/mix14-e272-pre50k/eval/saturation.json

    PYTHONPATH=build/wt-main .venv/bin/python runs/diag/saturation_probe.py \
        --compare a.json b.json [c.json ...]
"""
import argparse
import itertools
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_DATA = _REPO / "data" if (_REPO / "data").exists() else Path("/home/lucas/agents/slm/data")

import torch
import torch.nn.functional as F

import slm.tasks as T
from slm.data import as_tensor, fixed_stories
from slm.model import load
from slm.stories import Corpus
from slm.tok import PAD, THINK

SUBSYSTEM_ORDER = (
    "io.in", "io.out",
    "pre.attn", "pre.mlp",
    "loop.attn", "loop.mlp",
    "coda.attn", "coda.mlp",
    "mem", "lex_ent", "pointer", "loop_ctrl", "norms", "vocab", "vocab_in",
)


def classify_param(name):
    """Map any SLM parameter name into a canonical subsystem bucket (1D RMSNorm scales isolated in `norms`)."""
    if name in ("vocab", "vocab_bias"):
        return "vocab"
    if name == "vocab_in":
        return "vocab_in"
    if name in ("norm.w", "out_norm.w") or name.endswith((".n1.w", ".n2.w", ".norm.w", ".in_norm.w", ".feat_norm.w")):
        return "norms"
    if name.startswith(("word_in.", "emb.")):
        return "io.in"
    if name.startswith("spell."):
        return "io.out" if (".proj_out." in name or ".scale_out" in name) else "io.in"
    if name.startswith(("word.", "says.", "out_fc.", "emb_out.")) or name == "emb_bias":
        return "io.out"
    if name.startswith("loop_extra."):
        if ".sg." in name:
            return "loop_ctrl"
        if any(k in name for k in (".fc.", ".out.", ".moe.")):
            return "loop.mlp"
        return "loop.attn"
    for blk in ("pre", "loop", "coda"):
        if name.startswith(f"{blk}."):
            if ".sg." in name:
                return "loop_ctrl"
            if any(k in name for k in (".fc.", ".out.", ".moe.")):
                return f"{blk}.mlp"
            return f"{blk}.attn"
    if name == "pre_ar_q":
        return "pre.attn"
    if name == "coda_ar_q":
        return "coda.attn"
    if name.startswith("mem."):
        return "mem"
    if name.startswith("lex_ent."):
        return "lex_ent"
    if any(name.startswith(p) for p in ("aim", "spot", "after", "none")):
        return "pointer"
    if any(name.startswith(p) for p in ("passes", "mhc", "ares", "lb_", "halt", "step_", "anchor", "reads", "fed")):
        return "loop_ctrl"
    return "io.out"


def matrix_spectral_stats(t, center=False):
    """SVD spectral capacity stats for a 2D weight matrix (or per-expert mean for 3D `(E, A, B)` MoE weights)."""
    w = t.detach().float().cpu()
    if w.ndim == 3 and w.shape[1] >= 2 and w.shape[2] >= 2:
        parts = [matrix_spectral_stats(w[e], center=center) for e in range(w.shape[0])]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        return {
            "k": parts[0]["k"],
            **{key: sum(p[key] for p in parts) / len(parts) for key in ("erank_norm", "srank_norm", "top10_e", "rms", "near_zero")},
        }
    if w.ndim > 2:
        w = w.reshape(w.shape[0], -1)
    if center:
        w = w - w.mean(dim=0, keepdim=True)
    m, n = w.shape
    k = min(m, n)
    if k < 2:
        return None
    s = torch.linalg.svdvals(w)
    e = s * s
    tot = float(e.sum())
    if tot <= 1e-18:
        return dict(k=k, erank_norm=0.0, srank_norm=0.0, top10_e=1.0, rms=0.0, near_zero=1.0)
    p = (e / tot).clamp_min(1e-18)
    ent = float(-(p * p.log()).sum())
    erank = math.exp(ent)
    srank = tot / float(e[0].clamp_min(1e-18))
    top10_k = max(1, int(math.ceil(0.10 * k)))
    top10_e = float(e[:top10_k].sum() / tot)
    rms = float(w.pow(2).mean().sqrt())
    near_zero = float((w.abs() < 0.05 * rms).float().mean()) if rms > 0 else 1.0
    return dict(
        k=k,
        erank_norm=erank / k,
        srank_norm=srank / k,
        top10_e=top10_e,
        rms=rms,
        near_zero=near_zero,
    )


def iter_attn_slices(model):
    """Yield `(key, weight_tensor, grad_or_none)` for each block group's Q, K, V, and O projections."""
    seqs = [(grp, getattr(model, grp, None)) for grp in ("pre", "loop", "coda")]
    loop_extra = getattr(model, "loop_extra", None)
    if loop_extra is not None:
        for ri, rseq in enumerate(loop_extra):
            seqs.append((f"loop.r{ri + 1}", rseq))
    for grp, seq in seqs:
        if seq is None:
            continue
        for blk in seq:
            if not (hasattr(blk, "qkv") and hasattr(blk, "proj") and hasattr(blk, "h") and hasattr(blk, "g") and hasattr(blk, "hd")):
                continue
            qd = blk.h * blk.hd
            kvd = blk.g * blk.hd
            w = blk.qkv.weight
            g = blk.qkv.weight.grad
            yield f"{grp}.Q", w[:qd], (None if g is None else g[:qd])
            yield f"{grp}.K", w[qd:qd + kvd], (None if g is None else g[qd:qd + kvd])
            yield f"{grp}.V", w[qd + kvd:], (None if g is None else g[qd + kvd:])
            yield f"{grp}.O", blk.proj.weight, blk.proj.weight.grad


def analyze_weights(model):
    """Lens 1: Parameter share and SVD spectral saturation per subsystem + Q/K/V/O attention breakout."""
    base_total = int(model.n_params())
    groups = defaultdict(lambda: {"params": 0, "mats": []})
    per_matrix = {}
    for name, p in model.named_parameters():
        g = classify_param(name)
        groups[g]["params"] += p.numel()
        if p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 2:
            st = matrix_spectral_stats(p, center=(name in ("vocab", "vocab_in", "emb.weight", "emb_out.weight")))
            if st is not None:
                st["shape"] = list(p.shape)
                st["numel"] = p.numel()
                groups[g]["mats"].append(st)
                per_matrix[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}

    def _summarize(info, is_vocab=False):
        mats = info["mats"]
        wsum = sum(m["numel"] for m in mats) or 1
        if mats:
            er = sum(m["erank_norm"] * m["numel"] for m in mats) / wsum
            sr = sum(m["srank_norm"] * m["numel"] for m in mats) / wsum
            t10 = sum(m["top10_e"] * m["numel"] for m in mats) / wsum
            rms = sum(m["rms"] * m["numel"] for m in mats) / wsum
            nz = sum(m["near_zero"] * m["numel"] for m in mats) / wsum
        else:
            er = sr = t10 = rms = nz = 0.0
        return {
            "params": info["params"],
            "base_share_pct": round(100.0 * info["params"] / max(base_total, 1), 2) if not is_vocab else 0.0,
            "n_mats": len(mats),
            "erank_pct": round(100.0 * er, 1),
            "srank_pct": round(100.0 * sr, 1),
            "top10_energy_pct": round(100.0 * t10, 1),
            "rms": round(rms, 4),
            "near_zero_pct": round(100.0 * nz, 1),
        }

    out = {g: _summarize(groups[g], is_vocab=(g in ("vocab", "vocab_in"))) for g in SUBSYSTEM_ORDER if g in groups}

    # Attention Q / K / V / O breakout
    qkv_groups = defaultdict(lambda: {"params": 0, "mats": []})
    qkv_order = []
    for kname, wt, _ in iter_attn_slices(model):
        if kname not in qkv_groups:
            qkv_order.append(kname)
        qkv_groups[kname]["params"] += wt.numel()
        st = matrix_spectral_stats(wt)
        if st is not None:
            st["shape"] = list(wt.shape)
            st["numel"] = wt.numel()
            qkv_groups[kname]["mats"].append(st)
    attn_qkv = {k: _summarize(qkv_groups[k]) for k in qkv_order}

    # Per-expert MoE weight spectral breakdown (once per physical owner; tied extra regimes record tied_to + router_bias)
    moe_weights = {}
    owner_name_by_id = {}
    moe_seqs = [(grp, getattr(model, grp, None)) for grp in ("pre", "loop", "coda")]
    loop_extra = getattr(model, "loop_extra", None)
    if loop_extra is not None:
        for ri, rseq in enumerate(loop_extra):
            moe_seqs.append((f"loop.r{ri + 1}", rseq))
    for grp, seq in moe_seqs:
        if seq is None:
            continue
        for bi, blk in enumerate(seq):
            moe = getattr(blk, "moe", None)
            if moe is None:
                continue
            bname = f"{grp}.{bi}"
            is_tied = getattr(moe, "_tied_src", None) is not None
            if is_tied:
                owner = moe._src()
                moe_weights[bname] = {
                    "tied_to": owner_name_by_id.get(id(owner), f"loop.{bi}"),
                    "n_experts": moe.n_experts,
                    "top_k": moe.top_k,
                    "expert_dim": moe.expert_dim,
                    "shared_dim": moe.shared_dim,
                    "shared": None,
                    "experts": [
                        {
                            "e": e,
                            "router_bias": round(float(moe.router_bias[e].detach().cpu()), 4),
                        }
                        for e in range(moe.n_experts)
                    ],
                }
                continue
            owner_name_by_id[id(moe)] = bname
            sh_info = None
            if getattr(moe, "sh_fc", None) is not None and getattr(moe, "sh_out", None) is not None:
                sfc = matrix_spectral_stats(moe.sh_fc.weight)
                sout = matrix_spectral_stats(moe.sh_out.weight)
                sh_info = {
                    "fc_erank_pct": round(100.0 * sfc["erank_norm"], 1),
                    "out_erank_pct": round(100.0 * sout["erank_norm"], 1),
                    "erank_pct": round(50.0 * (sfc["erank_norm"] + sout["erank_norm"]), 1),
                    "srank_pct": round(50.0 * (sfc["srank_norm"] + sout["srank_norm"]), 1),
                    "top10_energy_pct": round(50.0 * (sfc["top10_e"] + sout["top10_e"]), 1),
                    "rms": round(0.5 * (sfc["rms"] + sout["rms"]), 4),
                }
            exps = []
            for e in range(moe.n_experts):
                efc = matrix_spectral_stats(moe.w_fc[e])
                eout = matrix_spectral_stats(moe.w_out[e])
                exps.append({
                    "e": e,
                    "fc_erank_pct": round(100.0 * efc["erank_norm"], 1),
                    "out_erank_pct": round(100.0 * eout["erank_norm"], 1),
                    "erank_pct": round(50.0 * (efc["erank_norm"] + eout["erank_norm"]), 1),
                    "srank_pct": round(50.0 * (efc["srank_norm"] + eout["srank_norm"]), 1),
                    "top10_energy_pct": round(50.0 * (efc["top10_e"] + eout["top10_e"]), 1),
                    "rms": round(0.5 * (efc["rms"] + eout["rms"]), 4),
                    "router_bias": round(float(moe.router_bias[e].detach().cpu()), 4),
                })
            moe_weights[bname] = {
                "n_experts": moe.n_experts,
                "top_k": moe.top_k,
                "expert_dim": moe.expert_dim,
                "shared_dim": moe.shared_dim,
                "shared": sh_info,
                "experts": exps,
            }

    return {
        "base_params": base_total,
        "total_params": sum(p.numel() for p in model.parameters()),
        "subsystems": out,
        "attn_qkv": attn_qkv,
        "moe_experts": moe_weights,
        "matrices": per_matrix,
    }


def build_reasoning_batches(model, n_convs=24, seq_len=1024, seed=20261210):
    """Fixed deterministic held-out synthetic reasoning conversations (answer-only, syntax-agnostic so
    checkpoints with different <think> styles compare apples-to-apples and latent loops are exercised)."""
    tok, chunk = model.tok, model.c.chunk
    old_split, old_reach, old_fit = T.SPLIT, T.REACH, T.FIT
    T.SPLIT = "held"
    T.REACH = 36
    T.FIT = None
    try:
        focus = {"rules_branch": 5, "world_track": 5, "grid_steps": 5, "rel_compose": 5, "story_pick": 4}
        w_vec = [focus.get(name, 0) for name, *_ in T.TASKS]
        cum = list(itertools.accumulate(w_vec))
        rng = random.Random(seed)
        convs = [T.conversation(rng, seq_len, chunk, tok=tok, cum=cum, narrow=0.0, near=0.0, varied_body=T.VARIED_BODY) for _ in range(n_convs)]
        batch, _, _ = as_tensor(convs, seq_len, chunk, 1)
        # batch: (N, 4+, L): col 0=idx, col 1=mask (answer supervised tokens)
        return batch[:, 0].long(), batch[:, 1].bool()
    finally:
        T.SPLIT, T.REACH, T.FIT = old_split, old_reach, old_fit


def activation_erank_pct(acts_2d):
    """Normalized effective rank (%) of token representations (N, d) after mean-centering."""
    x = acts_2d.float()
    if x.shape[0] < x.shape[1]:
        return 0.0
    x = x - x.mean(dim=0, keepdim=True)
    # Covariance eigenvalues via (d, d) Gram matrix (fast even for N=16k!)
    cov = (x.T @ x) / max(x.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(1e-18)
    p = eig / eig.sum()
    ent = float(-(p * p.log()).sum())
    return 100.0 * math.exp(ent) / x.shape[1]


@torch.no_grad()
def analyze_activations(model, dev, prose_idx, reason_idx):
    """Lens 2: Live MLP ReLU^2 sparsity / dead neurons & residual activation effective rank."""
    results = {}
    for domain, idx_all in (("prose", prose_idx), ("reasoning", reason_idx)):
        mlp_stats = {}
        act_samples = defaultdict(list)
        moe_stats = {}
        hooks = []

        def _make_fc_hook(bname):
            def _hook(_mod, _inp, out):
                # ReLU^2 MLP: firing condition is pre-activation > 0
                y = out.detach()
                flat = y.reshape(-1, y.shape[-1])
                fired = (flat > 0)
                st = mlp_stats.get(bname)
                if st is None:
                    st = {
                        "count": 0,
                        "fired_per_unit": torch.zeros(flat.shape[-1], dtype=torch.long, device=flat.device),
                        "relu2_sum": 0.0,
                        "calls": 0,
                    }
                    mlp_stats[bname] = st
                st["count"] += flat.shape[0]
                st["fired_per_unit"] += fired.sum(dim=0)
                st["relu2_sum"] += float(F.relu(flat.float()).pow(2).mean().item())
                st["calls"] += 1
            return _hook

        def _make_moe_hook(bname, moe_mod):
            def _hook(_mod, inp, _out):
                x2 = inp[0].detach().reshape(-1, inp[0].shape[-1])
                N = x2.shape[0]
                if N == 0:
                    return
                E, K = moe_mod.n_experts, moe_mod.top_k
                st = moe_stats.get(bname)
                if st is None:
                    st = {
                        "n_experts": E,
                        "top_k": K,
                        "total_slots": 0,
                        "total_tokens": 0,
                        "n_all_calls": 0,
                        "dead_tw_tokens": 0,
                        "xn_norm_sum": 0.0,
                        "xn_norm_max": 0.0,
                        "lg_min_sum": 0.0,
                        "lg_max_sum": 0.0,
                        "lg_max_tok_min": float("inf"),
                        "counts": [0] * E,
                        "call_imbs": [],
                        "call_sat": [],
                        "fired_per_unit": [torch.zeros(moe_mod.expert_dim, dtype=torch.long, device=x2.device) for _ in range(E)],
                        "act_samples": [[] for _ in range(E)],
                        "sh_count": 0,
                        "sh_fired": torch.zeros(moe_mod.shared_dim, dtype=torch.long, device=x2.device) if moe_mod.shared_dim > 0 else None,
                        "sh_samples": [],
                    }
                    moe_stats[bname] = st
                xf = x2.to(moe_mod.w_fc.dtype)
                lg = moe_mod.router(xf)[:, :E].float()
                if getattr(moe_mod, "center_logits", False):
                    lg = lg - lg.mean(dim=-1, keepdim=True)
                raw_sc = torch.sigmoid(lg)
                sc = raw_sc + moe_mod.router_bias
                if K == 2 and E <= 16:
                    i0 = sc.argmax(dim=-1, keepdim=True)
                    i1 = sc.scatter(-1, i0, float("-inf")).argmax(dim=-1, keepdim=True)
                    top_idx = torch.cat((i0, i1), dim=-1)  # matches MoEMLP two-argmax tie-breaking
                else:
                    top_idx = sc.topk(K, dim=-1).indices  # (N, K)
                tw_sum = raw_sc.gather(-1, top_idx).sum(dim=-1)
                n_dead_tw = int((tw_sum < 1e-6).sum().item())
                xn_norms = xf.float().norm(dim=-1)
                xn_norm = float(xn_norms.mean().item())
                xn_max = float(xn_norms.max().item())
                lg_min = float(lg.min(dim=-1).values.mean().item())
                lg_max_tok = lg.max(dim=-1).values
                lg_max = float(lg_max_tok.mean().item())
                lg_max_min = float(lg_max_tok.min().item())
                st["total_slots"] += N * K
                st["total_tokens"] += N
                st["n_all_calls"] += 1
                st["dead_tw_tokens"] += n_dead_tw
                st["xn_norm_sum"] += xn_norm * N
                if xn_max > st["xn_norm_max"]:
                    st["xn_norm_max"] = xn_max
                st["lg_min_sum"] += lg_min * N
                st["lg_max_sum"] += lg_max * N
                if lg_max_min < st["lg_max_tok_min"]:
                    st["lg_max_tok_min"] = lg_max_min
                if N >= 4:
                    st["call_sat"].append((100.0 * n_dead_tw / N, xn_norm, lg_min, lg_max, N))
                if moe_mod.sh_fc is not None:
                    sh_pre = moe_mod.sh_fc(xf)
                    st["sh_count"] += N
                    st["sh_fired"] += (sh_pre > 0).sum(dim=0)
                    sh_y = moe_mod.sh_out(moe_mod.act(sh_pre))
                    if len(st["sh_samples"]) < 8:
                        sub = sh_y if sh_y.shape[0] <= 256 else sh_y[::max(1, sh_y.shape[0] // 256)][:256]
                        st["sh_samples"].append(sub.float().cpu())
                call_counts = []
                for e in range(E):
                    tok_e = (top_idx == e).any(dim=-1).nonzero(as_tuple=True)[0]
                    ne = int(tok_e.numel())
                    call_counts.append(ne)
                    if ne == 0:
                        continue
                    xe = xf.index_select(0, tok_e)
                    pre_e = xe @ moe_mod.w_fc[e]
                    st["counts"][e] += ne
                    st["fired_per_unit"][e] += (pre_e > 0).sum(dim=0)
                    if sum(t.shape[0] for t in st["act_samples"][e]) < 1536:
                        ye = moe_mod.act(pre_e) @ moe_mod.w_out[e]
                        sub = ye if ne <= 256 else ye[::max(1, ne // 256)][:256]
                        st["act_samples"][e].append(sub.float().cpu())
                if N >= 32 and E > 0:
                    call_imb = max(call_counts) / max((N * K) / float(E), 1e-9)
                    st["call_imbs"].append((call_imb, N))
            return _hook

        def _make_blk_hook(bname):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                flat = h.detach().reshape(-1, h.shape[-1])
                if flat.shape[0] > 512:
                    step = max(1, flat.shape[0] // 512)
                    flat = flat[::step][:512]
                act_samples[bname].append(flat.float().cpu())
            return _hook

        act_seqs = [(grp, getattr(model, grp, None)) for grp in ("pre", "loop", "coda")]
        loop_extra = getattr(model, "loop_extra", None)
        if loop_extra is not None:
            for ri, rseq in enumerate(loop_extra):
                act_seqs.append((f"loop.r{ri + 1}", rseq))
        moe_bnames = []
        for grp, seq in act_seqs:
            if seq is None:
                continue
            for bi, blk in enumerate(seq):
                bname = f"{grp}.{bi}"
                if getattr(blk, "moe", None) is not None:
                    moe_bnames.append(bname)
                    hooks.append(blk.moe.register_forward_hook(_make_moe_hook(bname, blk.moe)))
                elif getattr(blk, "_tied_ffn_src", None) is None and getattr(blk, "fc", None) is not None:
                    hooks.append(blk.fc.register_forward_hook(_make_fc_hook(bname)))
                hooks.append(blk.register_forward_hook(_make_blk_hook(bname)))

        try:
            bs = 8
            for i in range(0, min(idx_all.shape[0], 32), bs):
                x = idx_all[i:i + bs].to(dev)
                rem = x.shape[1] % model.c.chunk
                if rem:
                    x = F.pad(x, (0, model.c.chunk - rem), value=PAD)
                model(x, overlay=True)
        finally:
            for h in hooks:
                h.remove()

        dom_out = {}
        for bname, st in mlp_stats.items():
            rate = st["fired_per_unit"].float().cpu() / max(st["count"], 1)
            dead_pct = float((rate < 0.005).float().mean() * 100.0)
            active_pct = float(rate.mean() * 100.0)
            hyper_pct = float((rate > 0.50).float().mean() * 100.0)
            acts = torch.cat(act_samples[bname], dim=0) if act_samples[bname] else None
            er_pct = activation_erank_pct(acts) if acts is not None else 0.0
            dom_out[bname] = {
                "width": int(rate.numel()),
                "dead_pct": round(dead_pct, 2),
                "active_pct": round(active_pct, 1),
                "hyper_pct": round(hyper_pct, 1),
                "act_erank_pct": round(er_pct, 1),
                "calls": st["calls"],
            }
        # Populate per-regime shared-FFN utilization for MoE blocks directly from isolated per-regime moe_stats
        for bname in moe_bnames:
            st = moe_stats.get(bname)
            if st is None or st["sh_fired"] is None or st["sh_count"] <= 0:
                continue
            srate = st["sh_fired"].float().cpu() / st["sh_count"]
            acts = torch.cat(act_samples[bname], dim=0) if act_samples[bname] else None
            dom_out[bname] = {
                "width": int(srate.numel()),
                "dead_pct": round(float((srate < 0.005).float().mean() * 100.0), 2),
                "active_pct": round(float(srate.mean() * 100.0), 1),
                "hyper_pct": round(float((srate > 0.50).float().mean() * 100.0), 1),
                "act_erank_pct": round(activation_erank_pct(acts) if acts is not None else 0.0, 1),
                "calls": st["n_all_calls"],
            }
        results[domain] = dom_out

        if moe_bnames:
            dom_moe = {}
            for bname in moe_bnames:
                st = moe_stats.get(bname)
                if st is None or st["total_tokens"] == 0:
                    dom_moe[bname] = {
                        "observed": False,
                        "total_tokens": 0,
                        "n_all_calls": 0,
                        "n_calls": 0,
                        "shared": None,
                        "experts": None,
                        "routing": None,
                    }
                    continue
                tot_s = max(st["total_slots"], 1)
                sh_info = None
                if st["sh_fired"] is not None and st["sh_count"] > 0:
                    srate = st["sh_fired"].float().cpu() / st["sh_count"]
                    sacts = torch.cat(st["sh_samples"], dim=0) if st["sh_samples"] else None
                    sh_info = {
                        "dead_pct": round(float((srate < 0.005).float().mean() * 100.0), 2),
                        "active_pct": round(float(srate.mean() * 100.0), 1),
                        "hyper_pct": round(float((srate > 0.50).float().mean() * 100.0), 1),
                        "act_erank_pct": round(activation_erank_pct(sacts) if sacts is not None else 0.0, 1),
                    }
                exps = []
                for e, cnt in enumerate(st["counts"]):
                    if cnt > 0:
                        erate = st["fired_per_unit"][e].float().cpu() / cnt
                        dead_e = float((erate < 0.005).float().mean() * 100.0)
                        act_e = float(erate.mean() * 100.0)
                        hyp_e = float((erate > 0.50).float().mean() * 100.0)
                        eacts = torch.cat(st["act_samples"][e], dim=0) if st["act_samples"][e] else None
                        er_e = activation_erank_pct(eacts) if eacts is not None else 0.0
                    else:
                        dead_e, act_e, hyp_e, er_e = 100.0, 0.0, 0.0, 0.0
                    exps.append({
                        "e": e,
                        "routed_tokens": cnt,
                        "load_pct": round(100.0 * cnt / tot_s, 1),
                        "dead_pct": round(dead_e, 2),
                        "active_pct": round(act_e, 1),
                        "hyper_pct": round(hyp_e, 1),
                        "act_erank_pct": round(er_e, 1),
                    })
                E_b = max(len(st["counts"]), 1)
                K_b = max(int(st.get("top_k", 1)), 1)
                mean_c = tot_s / float(E_b)
                probs = [cnt / float(tot_s) for cnt in st["counts"]]
                load_pcts = [100.0 * p for p in probs]
                max_imb = max(st["counts"]) / max(mean_c, 1e-9)
                min_imb = min(st["counts"]) / max(mean_c, 1e-9)
                hot_e = max(range(E_b), key=lambda e_i: st["counts"][e_i])
                mean_p = 1.0 / E_b
                cv = math.sqrt(sum((p - mean_p) ** 2 for p in probs) / E_b) / mean_p
                ent = -sum(p * math.log(p) for p in probs if p > 1e-18)
                eff_experts = math.exp(ent) if st["total_slots"] > 0 else 0.0
                dead_experts = sum(1 for lp in load_pcts if lp < 1.0)
                if st["call_imbs"]:
                    peak_call_imb, peak_call_n = max(st["call_imbs"], key=lambda x: x[0])
                    imbs_s = sorted(x[0] for x in st["call_imbs"])
                    median_call_imb = round(imbs_s[len(imbs_s) // 2], 2)
                    p90_call_imb = round(imbs_s[min(len(imbs_s) - 1, int(0.9 * len(imbs_s)))], 2)
                else:
                    peak_call_imb, peak_call_n = max_imb, 0
                    median_call_imb = None
                    p90_call_imb = None
                tot_tok = max(st["total_tokens"], 1)
                dead_tw_pct = 100.0 * st["dead_tw_tokens"] / tot_tok
                xn_norm_mean = st["xn_norm_sum"] / tot_tok
                lg_min_mean = st["lg_min_sum"] / tot_tok
                lg_max_mean = st["lg_max_sum"] / tot_tok
                if st["call_sat"]:
                    peak_dead_tw_pct, _, _, _, peak_dead_tw_n = max(st["call_sat"], key=lambda x: (x[0], x[4]))
                    peak_xn_norm = max(x[1] for x in st["call_sat"])
                    worst_lg_min = min(x[2] for x in st["call_sat"])
                    worst_lg_max = min(x[3] for x in st["call_sat"])
                else:
                    peak_dead_tw_pct, peak_dead_tw_n = dead_tw_pct, 0
                    peak_xn_norm = xn_norm_mean
                    worst_lg_min = lg_min_mean
                    worst_lg_max = lg_max_mean
                tok_max_xn = st["xn_norm_max"]
                tok_min_lg_max = st["lg_max_tok_min"] if math.isfinite(st["lg_max_tok_min"]) else lg_max_mean
                routing = {
                    "n_experts": E_b,
                    "top_k": K_b,
                    "total_tokens": int(st["total_tokens"]),
                    "max_possible_imb": round(float(E_b) / K_b, 2),
                    "uniform_load_pct": round(100.0 / E_b, 2),
                    "max_imb": round(max_imb, 2),
                    "min_imb": round(min_imb, 2),
                    "max_load_pct": round(max(load_pcts), 1),
                    "min_load_pct": round(min(load_pcts), 1),
                    "cv": round(cv, 3),
                    "eff_experts": round(eff_experts, 2),
                    "eff_pct": round(100.0 * eff_experts / E_b, 1),
                    "hot_expert": int(hot_e),
                    "dead_experts": int(dead_experts),
                    "peak_call_imb": round(peak_call_imb, 2),
                    "peak_call_n": int(peak_call_n),
                    "median_call_imb": median_call_imb,
                    "p90_call_imb": p90_call_imb,
                    "n_all_calls": int(st["n_all_calls"]),
                    "n_calls": len(st["call_imbs"]),
                    "dead_tw_pct": round(dead_tw_pct, 2),
                    "peak_dead_tw_pct": round(peak_dead_tw_pct, 1),
                    "peak_dead_tw_n": int(peak_dead_tw_n),
                    "xn_norm_mean": round(xn_norm_mean, 2),
                    "peak_xn_norm": round(peak_xn_norm, 2),
                    "max_xn_norm": round(tok_max_xn, 2),
                    "logit_min_mean": round(lg_min_mean, 2),
                    "logit_max_mean": round(lg_max_mean, 2),
                    "worst_logit_min": round(worst_lg_min, 2),
                    "worst_logit_max": round(worst_lg_max, 2),
                    "min_logit_max": round(tok_min_lg_max, 2),
                }
                dom_moe[bname] = {
                    "observed": True,
                    "total_tokens": int(st["total_tokens"]),
                    "n_all_calls": int(st["n_all_calls"]),
                    "n_calls": len(st["call_imbs"]),
                    "shared": sh_info,
                    "experts": exps,
                    "routing": routing,
                }
            results[f"{domain}_moe"] = dom_moe
    return results


@torch.no_grad()
def eval_nll_and_passes(model, dev, idx_all, mask_all=None, overlay=True, max_loops_cap=None, thr=0.5, bs=8, mask_think=False):
    """Exact cross-entropy NLL over valid (or masked) next-token positions + true passes per scored token."""
    orig_loops, orig_cap = model.c.max_loops, model.c.cap
    if max_loops_cap is not None:
        cap_v = int(max_loops_cap)
        model.c.max_loops = min(orig_loops, cap_v)
        model.c.cap = min(orig_cap, cap_v)
    total_nll = 0.0
    total_toks = 0
    passes_sum = 0.0
    try:
        for i in range(0, idx_all.shape[0], bs):
            x = idx_all[i:i + bs].to(dev)
            T_orig = x.shape[1]
            rem = T_orig % model.c.chunk
            x_in = F.pad(x, (0, model.c.chunk - rem), value=PAD) if rem else x
            count = torch.zeros_like(x_in, dtype=torch.long)
            logits, _ = model(x_in, overlay=overlay, thr=thr, count=count)
            if rem:
                logits = logits[:, :T_orig]
                count = count[:, :T_orig]
            tgt = x[:, 1:]
            lg = logits[:, :-1].float()
            if mask_think:
                lg = lg.clone()
                lg[..., THINK] = -1e9
            if mask_all is not None:
                valid = mask_all[i:i + bs, 1:].to(dev) & (tgt != PAD)
            else:
                valid = tgt != PAD
            if valid.any():
                total_nll += float(F.cross_entropy(lg[valid], tgt[valid], reduction="sum").item())
                total_toks += int(valid.sum().item())
                passes_sum += float(count[:, :-1][valid].sum().item())
    finally:
        model.c.max_loops = orig_loops
        model.c.cap = orig_cap
    mean_nll = total_nll / max(total_toks, 1)
    passes_per_scored = passes_sum / max(total_toks, 1) if total_toks > 0 else 1.0
    return mean_nll, total_toks, passes_per_scored


def analyze_ablations(model, dev, prose_512_idx, prose_512_mask, chars_512, prose_2048_idx, prose_2048_mask, reason_idx, reason_mask):
    """Lens 3: Loop-pass scaling (1, 2, 4, 8) and dM/lex_ent memory overlay utility."""
    orig_loops = model.c.max_loops
    caps = sorted({k for k in (1, 2, 4, orig_loops) if k <= orig_loops})

    # 1. Valid-adult 512 (matches standard valid-adult benchmark exactly!)
    nll_512_on, tok_512, pass_512 = eval_nll_and_passes(model, dev, prose_512_idx, prose_512_mask, overlay=True, thr=0.5, bs=16)
    nll_512_off, _, _ = eval_nll_and_passes(model, dev, prose_512_idx, prose_512_mask, overlay=False, thr=0.5, bs=16)
    bpc_512_on = (nll_512_on * tok_512) / max(chars_512, 1) / math.log(2)
    bpc_512_off = (nll_512_off * tok_512) / max(chars_512, 1) / math.log(2)

    # 2. Long-context 2048 prose (tests OOW dM + lex_ent gain across 4 chunks!)
    nll_2048_on, _, _ = eval_nll_and_passes(model, dev, prose_2048_idx, prose_2048_mask, overlay=True, thr=0.5, bs=4)
    nll_2048_off, _, _ = eval_nll_and_passes(model, dev, prose_2048_idx, prose_2048_mask, overlay=False, thr=0.5, bs=4)

    # 3. Loop-pass cap sweep on prose_512 (subset 64 rows) and reasoning (THINK masked -> pure latent-loop gain!)
    sub_p, sub_pm = prose_512_idx[:64], prose_512_mask[:64]
    loop_prose = {}
    loop_reason = {}
    loop_reason_forced = {}
    for k in caps:
        np_k, _, pp_k = eval_nll_and_passes(model, dev, sub_p, sub_pm, overlay=True, max_loops_cap=k, thr=0.5, bs=16)
        nr_k, _, pr_sc = eval_nll_and_passes(model, dev, reason_idx, reason_mask, overlay=True, max_loops_cap=k, thr=0.5, bs=8, mask_think=True)
        # thr=1.01 prevents early halting so every assistant token takes all `k` loop passes!
        nf_k, _, pf_sc = eval_nll_and_passes(model, dev, reason_idx, reason_mask, overlay=True, max_loops_cap=k, thr=1.01, bs=8, mask_think=True)
        loop_prose[str(k)] = {"nll": round(np_k, 4), "mean_passes": round(pp_k, 2)}
        loop_reason[str(k)] = {"nll": round(nr_k, 4), "mean_passes": round(pr_sc, 2)}
        loop_reason_forced[str(k)] = {"nll": round(nf_k, 4), "mean_passes": round(pf_sc, 2)}

    # Reasoning overlay ON vs OFF (THINK masked) at BOTH matched loop cap (`orig_loops`) and full default cap (`None`)
    nr_off_matched, _, pr_off_m = eval_nll_and_passes(
        model, dev, reason_idx, reason_mask, overlay=False, max_loops_cap=orig_loops, thr=0.5, bs=8, mask_think=True
    )
    nr_on_full, _, pr_on_f = eval_nll_and_passes(
        model, dev, reason_idx, reason_mask, overlay=True, max_loops_cap=None, thr=0.5, bs=8, mask_think=True
    )
    nr_off_full, _, pr_off_f = eval_nll_and_passes(
        model, dev, reason_idx, reason_mask, overlay=False, max_loops_cap=None, thr=0.5, bs=8, mask_think=True
    )

    return {
        "valid_512": {
            "nll_on": round(nll_512_on, 4),
            "bpc_on": round(bpc_512_on, 4),
            "nll_off": round(nll_512_off, 4),
            "bpc_off": round(bpc_512_off, 4),
            "overlay_nll_gain": round(nll_512_off - nll_512_on, 4),
            "mean_passes": round(pass_512, 2),
        },
        "prose_2048": {
            "nll_on": round(nll_2048_on, 4),
            "nll_off": round(nll_2048_off, 4),
            "overlay_nll_gain": round(nll_2048_off - nll_2048_on, 4),
        },
        "reasoning_overlay_nll_gain": round(nr_off_matched - loop_reason[str(orig_loops)]["nll"], 4),
        "reasoning_overlay_matched_cap": {
            "cap": int(orig_loops),
            "nll_on": loop_reason[str(orig_loops)]["nll"],
            "nll_off": round(nr_off_matched, 4),
            "overlay_nll_gain": round(nr_off_matched - loop_reason[str(orig_loops)]["nll"], 4),
            "mean_passes_on": loop_reason[str(orig_loops)]["mean_passes"],
            "mean_passes_off": round(pr_off_m, 2),
        },
        "reasoning_overlay_full_cap": {
            "nll_on": round(nr_on_full, 4),
            "nll_off": round(nr_off_full, 4),
            "overlay_nll_gain": round(nr_off_full - nr_on_full, 4),
            "mean_passes_on": round(pr_on_f, 2),
            "mean_passes_off": round(pr_off_f, 2),
        },
        "loop_cap_prose": loop_prose,
        "loop_cap_reasoning_adaptive": loop_reason,
        "loop_cap_reasoning_forced": loop_reason_forced,
    }


def analyze_gradient_pressure(model, dev, prose_idx, prose_mask, reason_idx, reason_mask, base_shares):
    """Lens 4: Empirical held-out gradient / 1st-order Taylor parameter-starvation profile."""
    results = {}
    for domain, idx_all, mask_all, n_use, bs in (
        ("prose", prose_idx, prose_mask, min(16, prose_idx.shape[0]), 2),
        ("reasoning", reason_idx, reason_mask, min(24, reason_idx.shape[0]), 4),
    ):
        model.zero_grad(set_to_none=True)
        n_batches = 0
        # Accumulate mean loss gradient across held-out batches (read-only: never steps optimizer!)
        for i in range(0, min(idx_all.shape[0], n_use), bs):
            x = idx_all[i:i + bs].to(dev)
            logits, _ = model(x, overlay=True, thr=0.5)
            tgt = x[:, 1:]
            lg = logits[:, :-1].float()
            valid = (mask_all[i:i + bs, 1:].to(dev) & (tgt != PAD)) if mask_all is not None else (tgt != PAD)
            if not valid.any():
                continue
            loss = F.cross_entropy(lg[valid], tgt[valid], reduction="mean")
            loss.backward()
            n_batches += 1

        agg = defaultdict(lambda: {"g2": 0.0, "w2": 0.0, "taylor": 0.0, "n": 0})
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = classify_param(name)
            gr = p.grad.detach().float() / max(n_batches, 1)
            wt = p.detach().float()
            agg[g]["g2"] += float(gr.pow(2).sum().item())
            agg[g]["w2"] += float(wt.pow(2).sum().item())
            agg[g]["taylor"] += float((gr * wt).abs().sum().item())
            agg[g]["n"] += p.numel()

        qkv_agg = defaultdict(lambda: {"g2": 0.0, "w2": 0.0, "taylor": 0.0, "n": 0})
        qkv_order = []
        for kname, wt_s, gr_s in iter_attn_slices(model):
            if gr_s is None:
                continue
            if kname not in qkv_agg:
                qkv_order.append(kname)
            gr = gr_s.detach().float() / max(n_batches, 1)
            wt = wt_s.detach().float()
            qkv_agg[kname]["g2"] += float(gr.pow(2).sum().item())
            qkv_agg[kname]["w2"] += float(wt.pow(2).sum().item())
            qkv_agg[kname]["taylor"] += float((gr * wt).abs().sum().item())
            qkv_agg[kname]["n"] += wt.numel()
        moe_grad_agg = {}
        for grp in ("pre", "loop", "coda"):
            seq = getattr(model, grp, None)
            if seq is None:
                continue
            for bi, blk in enumerate(seq):
                moe = getattr(blk, "moe", None)
                if moe is None or getattr(moe, "_tied_src", None) is not None or moe.w_fc.grad is None or moe.w_out.grad is None:
                    continue
                bname = f"{grp}.{bi}"
                gfc = moe.w_fc.grad.detach().float() / max(n_batches, 1)
                gout = moe.w_out.grad.detach().float() / max(n_batches, 1)
                wfc = moe.w_fc.detach().float()
                wout = moe.w_out.detach().float()
                sh_t = sh_n = 0
                if getattr(moe, "sh_fc", None) is not None and moe.sh_fc.weight.grad is not None and moe.sh_out.weight.grad is not None:
                    gsf = moe.sh_fc.weight.grad.detach().float() / max(n_batches, 1)
                    gso = moe.sh_out.weight.grad.detach().float() / max(n_batches, 1)
                    sh_t = float((gsf * moe.sh_fc.weight.detach().float()).abs().sum().item() + (gso * moe.sh_out.weight.detach().float()).abs().sum().item())
                    sh_n = moe.sh_fc.weight.numel() + moe.sh_out.weight.numel()
                e_rows = []
                for e in range(moe.n_experts):
                    et = float((gfc[e] * wfc[e]).abs().sum().item() + (gout[e] * wout[e]).abs().sum().item())
                    en = wfc[e].numel() + wout[e].numel()
                    e_rows.append((e, et, en))
                moe_grad_agg[bname] = (sh_t, sh_n, e_rows)
        model.zero_grad(set_to_none=True)

        base_taylor = sum(v["taylor"] for k, v in agg.items() if k not in ("vocab", "vocab_in", "norms")) or 1e-12
        base_n = sum(v["n"] for k, v in agg.items() if k not in ("vocab", "vocab_in", "norms")) or 1
        dom_out = {}
        for g in SUBSYSTEM_ORDER:
            if g not in agg:
                continue
            v = agg[g]
            g_norm = math.sqrt(v["g2"])
            w_norm = math.sqrt(v["w2"])
            g_rms = g_norm / math.sqrt(max(v["n"], 1))
            rel = g_norm / (w_norm + 1e-8)
            t_share = 100.0 * v["taylor"] / base_taylor
            p_share = (100.0 * v["n"] / base_n) if g in ("vocab", "vocab_in") else base_shares.get(g, 0.0)
            starv = (t_share / p_share) if (p_share > 0 and g != "norms") else 0.0
            dom_out[g] = {
                "grad_rms": round(g_rms, 6),
                "rel_pressure": round(rel, 4),
                "taylor_share_pct": round(t_share, 2),
                "param_share_pct": round(p_share, 2),
                "starvation_idx": round(starv, 2),
            }
        qkv_out = {}
        for kname in qkv_order:
            v = qkv_agg[kname]
            g_norm = math.sqrt(v["g2"])
            w_norm = math.sqrt(v["w2"])
            g_rms = g_norm / math.sqrt(max(v["n"], 1))
            rel = g_norm / (w_norm + 1e-8)
            t_share = 100.0 * v["taylor"] / base_taylor
            p_share = 100.0 * v["n"] / base_n
            starv = (t_share / p_share) if p_share > 0 else 0.0
            qkv_out[kname] = {
                "grad_rms": round(g_rms, 6),
                "rel_pressure": round(rel, 4),
                "taylor_share_pct": round(t_share, 2),
                "param_share_pct": round(p_share, 2),
                "starvation_idx": round(starv, 2),
            }
        results[domain] = dom_out
        results[f"{domain}_qkv"] = qkv_out
        if moe_grad_agg:
            moe_g_out = {}
            for bname, (sh_t, sh_n, e_rows) in moe_grad_agg.items():
                sh_st = ((100.0 * sh_t / base_taylor) / (100.0 * sh_n / base_n)) if sh_n > 0 else 0.0
                moe_g_out[bname] = {
                    "shared_starv": round(sh_st, 2),
                    "experts": [
                        {
                            "e": e,
                            "starvation_idx": round(((100.0 * et / base_taylor) / (100.0 * en / base_n)) if en > 0 else 0.0, 2),
                        }
                        for e, et, en in e_rows
                    ],
                }
            results[f"{domain}_moe"] = moe_g_out
    return results


def parse_training_logs(log_paths, base_params, batch_tokens=49152):
    """Lens 5: Extract valid-adult bpc scaling trajectory and tokens/param from train logs."""
    if not log_paths:
        return None
    points = []
    cum_steps = 0
    for lp in log_paths:
        p = Path(lp)
        if not p.exists():
            continue
        stage_max = 0
        cur_step = 0
        for line in p.read_text(errors="replace").splitlines():
            m_st = re.search(r"\bstep\s+(\d+)\b", line)
            if m_st:
                cur_step = int(m_st.group(1))
                stage_max = max(stage_max, cur_step)
            m_bpc = re.search(r"([0-9]+\.[0-9]+)\s+(?:bpc|bits/character)\b", line)
            if m_bpc and cur_step > 0:
                points.append((cum_steps + cur_step, float(m_bpc.group(1)), p.name))
        cum_steps += stage_max
    if not points:
        return None
    # Deduplicate by cumulative step (keep latest)
    by_s = {}
    for s, bpc, src in points:
        by_s[s] = (bpc, src)
    ordered = sorted((s, bpc, src) for s, (bpc, src) in by_s.items())
    max_step = ordered[-1][0]
    total_tok = max_step * batch_tokens
    tpp = total_tok / max(base_params, 1)

    def _slope(lo_frac, hi_frac):
        s_lo, s_hi = max_step * lo_frac, max_step * hi_frac
        sub = [x for x in ordered if s_lo <= x[0] <= s_hi]
        if len(sub) < 2:
            return None
        s0, b0, _ = sub[0]
        s1, b1, _ = sub[-1]
        if s1 <= s0 or s0 <= 0:
            return None
        doublings = math.log2(s1 / s0)
        return {
            "steps": [s0, s1],
            "bpc": [round(b0, 4), round(b1, 4)],
            "delta_bpc": round(b1 - b0, 4),
            "bpc_per_doubling": round((b1 - b0) / max(doublings, 1e-6), 4),
        }

    return {
        "total_steps": max_step,
        "est_tokens_B": round(total_tok / 1e9, 3),
        "tokens_per_base_param": round(tpp, 1),
        "n_valid_points": len(ordered),
        "first_point": {"step": ordered[0][0], "bpc": round(ordered[0][1], 4)},
        "last_point": {"step": ordered[-1][0], "bpc": round(ordered[-1][1], 4)},
        "early_10_40pct": _slope(0.08, 0.42),
        "mid_40_84pct": _slope(0.38, 0.85),
        "late_anneal": _slope(0.82, 1.01),
    }


def print_report(rep):
    m = rep["meta"]
    print(f"\n=== SATURATION & BOTTLENECK PROFILE: {m['ckpt']} ===")
    reg_s = f" reg={m['loop_regimes']}" if m.get("loop_regimes", 1) > 1 else ""
    print(
        f"  Arch: d={m['d']} n_pre={m['n_pre']} n_loop={m['n_loop']}x{m['max_loops']}{reg_s} coda={m['coda']} "
        f"mlp={m['mlp']}/{m['loop_mlp']}/{m['coda_mlp']} K={m['expand']} lex={m['lex_ent']} | "
        f"base={m['base_params']:,} (total={m['total_params']:,}, vocab={m['vocab_size']:,})"
    )

    print("\n--- [1] Weight Spectral Saturation & [4] Parameter-Starvation Pressure ---")
    print(f"  {'Subsystem':10s} {'Params':>9s} {'Share':>6s} | {'eRank%':>6s} {'sRank%':>6s} {'Top10E':>6s} | {'Prose Starv':>11s} {'Reas Starv':>10s} {'Prose gRMS':>10s}")
    wsub = rep["weights"]["subsystems"]
    gp = rep["gradients"]["prose"]
    gr = rep["gradients"]["reasoning"]
    for g in SUBSYSTEM_ORDER:
        if g not in wsub:
            continue
        w = wsub[g]
        ps = gp.get(g, {}).get("starvation_idx", 0.0)
        rs = gr.get(g, {}).get("starvation_idx", 0.0)
        prms = gp.get(g, {}).get("grad_rms", 0.0)
        flag = " <-- STARVED" if (g not in ("vocab", "vocab_in", "norms") and max(ps, rs) >= 1.45) else (" (headroom)" if (g not in ("vocab", "vocab_in", "norms") and 0 < max(ps, rs) <= 0.70) else "")
        print(
            f"  {g:10s} {w['params']:9,d} {w['base_share_pct']:5.1f}% | "
            f"{w['erank_pct']:5.1f}% {w['srank_pct']:5.1f}% {w['top10_energy_pct']:5.1f}% | "
            f"{ps:10.2f}x {rs:9.2f}x {prms:10.5f}{flag}"
        )

    wqkv = rep["weights"].get("attn_qkv")
    if wqkv:
        gp_q = rep["gradients"].get("prose_qkv", {})
        gr_q = rep["gradients"].get("reasoning_qkv", {})
        print("\n--- [1b] Attention Q / K / V / O Breakout (GQA Head Pressure) ---")
        print(f"  {'Attn Slice':10s} {'Params':>9s} {'Share':>6s} | {'eRank%':>6s} {'sRank%':>6s} {'Top10E':>6s} | {'Prose Starv':>11s} {'Reas Starv':>10s} {'Prose gRMS':>10s}")
        for k, w in wqkv.items():
            ps = gp_q.get(k, {}).get("starvation_idx", 0.0)
            rs = gr_q.get(k, {}).get("starvation_idx", 0.0)
            prms = gp_q.get(k, {}).get("grad_rms", 0.0)
            flag = " <-- STARVED" if max(ps, rs) >= 1.45 else (" (headroom)" if 0 < max(ps, rs) <= 0.70 else "")
            print(
                f"  {k:10s} {w['params']:9,d} {w['base_share_pct']:5.2f}% | "
                f"{w['erank_pct']:5.1f}% {w['srank_pct']:5.1f}% {w['top10_energy_pct']:5.1f}% | "
                f"{ps:10.2f}x {rs:9.2f}x {prms:10.5f}{flag}"
            )

    print("\n--- [2] Live MLP ReLU^2 Utilization & Residual Stream Effective Rank ---")
    print(f"  {'Block':8s} {'Width':>5s} | {'Prose dead/act/hyp':>20s} {'eRank':>6s} | {'Reas dead/act/hyp':>20s} {'eRank':>6s}")
    ap = rep["activations"]["prose"]
    ar = rep["activations"]["reasoning"]
    act_keys = list(ap) + [b for b in ar if b not in ap]
    for b in act_keys:
        p, r = ap.get(b), ar.get(b)
        w_val = p["width"] if p is not None else r["width"]
        p_s = f"{p['dead_pct']:4.1f}/{p['active_pct']:4.1f}/{p['hyper_pct']:4.1f}%" if p is not None else "n/a"
        p_e = f"{p['act_erank_pct']:5.1f}%" if p is not None else "   n/a"
        r_s = f"{r['dead_pct']:4.1f}/{r['active_pct']:4.1f}/{r['hyper_pct']:4.1f}%" if r is not None else "n/a"
        r_e = f"{r['act_erank_pct']:5.1f}%" if r is not None else "   n/a"
        print(f"  {b:8s} {w_val:5d} | {p_s:>20s} {p_e:>6s} | {r_s:>20s} {r_e:>6s}")

    wmoe = rep["weights"].get("moe_experts")
    amoe_p = rep["activations"].get("prose_moe", {})
    amoe_r = rep["activations"].get("reasoning_moe", {})
    gmoe_p = rep["gradients"].get("prose_moe", {})
    gmoe_r = rep["gradients"].get("reasoning_moe", {})
    if wmoe:
        print("\n--- [2b] Per-Expert MoE Spectral eRank%, Hyperactivity & Starvation ---")
        for bname, wb in wmoe.items():
            ap_b = amoe_p.get(bname, {})
            ar_b = amoe_r.get(bname, {})
            gp_b = gmoe_p.get(bname, {})
            gr_b = gmoe_r.get(bname, {})
            rp = ap_b.get("routing")
            rr = ar_b.get("routing")
            tied_to = wb.get("tied_to")
            p_imb_lbl = f"{rp['max_imb']:.2f}x(pk={rp['peak_call_imb']:.2f}x)" if rp else "n/a"
            r_imb_lbl = f"{rr['max_imb']:.2f}x(pk={rr['peak_call_imb']:.2f}x)" if rr else "n/a"
            imb_s = f" | imb P={p_imb_lbl} R={r_imb_lbl}"
            tied_s = f" (tied->{tied_to})" if tied_to else ""
            print(f"  [{bname}]{tied_s} sh={wb['shared_dim']} + {wb['n_experts']}x{wb['expert_dim']}@top{wb['top_k']}{imb_s}")
            print(f"    {'Unit':6s} {'wER%':>5s} {'bias':>6s} | {'P:ld%':>5s} {'dead/act/hyp%':>17s} {'aER%':>5s} {'stP':>5s} | {'R:ld%':>5s} {'dead/act/hyp%':>17s} {'aER%':>5s} {'stR':>5s}")
            if wb.get("shared") is not None:
                ws = wb["shared"]
                ps = ap_b.get("shared")
                rs = ar_b.get("shared")
                p_u = f"{ps['dead_pct']:4.1f}/{ps['active_pct']:4.1f}/{ps['hyper_pct']:4.1f}%" if ps else "n/a"
                r_u = f"{rs['dead_pct']:4.1f}/{rs['active_pct']:4.1f}/{rs['hyper_pct']:4.1f}%" if rs else "n/a"
                p_ae = f"{ps['act_erank_pct']:5.1f}" if ps else "  n/a"
                r_ae = f"{rs['act_erank_pct']:5.1f}" if rs else "  n/a"
                print(
                    f"    {'shared':6s} {ws['erank_pct']:5.1f} {'   -  ':>6s} | "
                    f"{'100.0' if ps else '  n/a':>5s} {p_u:>17s} {p_ae:>5s} {gp_b.get('shared_starv', 0):4.2f}x | "
                    f"{'100.0' if rs else '  n/a':>5s} {r_u:>17s} {r_ae:>5s} {gr_b.get('shared_starv', 0):4.2f}x"
                )
            p_ex = {x["e"]: x for x in (ap_b.get("experts") or [])}
            r_ex = {x["e"]: x for x in (ar_b.get("experts") or [])}
            gp_ex = {x["e"]: x for x in gp_b.get("experts", [])}
            gr_ex = {x["e"]: x for x in gr_b.get("experts", [])}
            for we in wb["experts"]:
                e = we["e"]
                pe = p_ex.get(e)
                re_ = r_ex.get(e)
                wer_s = f"{we['erank_pct']:5.1f}" if "erank_pct" in we else " tied"
                p_ld = f"{pe['load_pct']:5.1f}" if pe is not None else "  n/a"
                p_u = f"{pe['dead_pct']:4.1f}/{pe['active_pct']:4.1f}/{pe['hyper_pct']:4.1f}%" if pe is not None else "n/a"
                p_ae = f"{pe['act_erank_pct']:5.1f}" if pe is not None else "  n/a"
                p_st = " tied" if tied_to else f"{gp_ex.get(e, {}).get('starvation_idx', 0):4.2f}x"
                r_ld = f"{re_['load_pct']:5.1f}" if re_ is not None else "  n/a"
                r_u = f"{re_['dead_pct']:4.1f}/{re_['active_pct']:4.1f}/{re_['hyper_pct']:4.1f}%" if re_ is not None else "n/a"
                r_ae = f"{re_['act_erank_pct']:5.1f}" if re_ is not None else "  n/a"
                r_st = " tied" if tied_to else f"{gr_ex.get(e, {}).get('starvation_idx', 0):4.2f}x"
                print(
                    f"    {'e' + str(e):6s} {wer_s:>5s} {we['router_bias']:+6.3f} | "
                    f"{p_ld:>5s} {p_u:>17s} {p_ae:>5s} {p_st:>5s} | "
                    f"{r_ld:>5s} {r_u:>17s} {r_ae:>5s} {r_st:>5s}"
                )

        print("\n--- [2c] MoE Routing Split-Imbalance (uniform=1.00x, max=E/K) ---")
        print(
            f"  {'Block':8s} {'Cfg':9s} | {'Prose imb (pk@N)':>18s} {'eff/E':>6s} {'min..max%':>11s} {'hot':>3s} | "
            f"{'Reas  imb (pk@N)':>18s} {'eff/E':>6s} {'min..max%':>11s} {'hot':>3s} | Status"
        )
        for bname, wb in wmoe.items():
            rp = amoe_p.get(bname, {}).get("routing")
            rr = amoe_r.get(bname, {}).get("routing")
            E_b = wb["n_experts"]
            K_b = wb["top_k"]
            cfg_s = f"{E_b}x{wb['expert_dim']}@t{K_b}"
            if not (rp or rr):
                print(
                    f"  {bname:8s} {cfg_s:9s} | {'n/a':>18s} {'n/a':>6s} {'n/a':>11s} {'-':>3s} | "
                    f"{'n/a':>18s} {'n/a':>6s} {'n/a':>11s} {'-':>3s} | UNOBSERVED"
                )
                continue
            p_imb_s = f"{rp['max_imb']:.2f}x({rp['peak_call_imb']:.2f}x@{rp['peak_call_n']})" if rp else "n/a"
            r_imb_s = f"{rr['max_imb']:.2f}x({rr['peak_call_imb']:.2f}x@{rr['peak_call_n']})" if rr else "n/a"
            p_eff = f"{rp['eff_experts']:.1f}/{E_b}" if rp else "n/a"
            r_eff = f"{rr['eff_experts']:.1f}/{E_b}" if rr else "n/a"
            p_mm = f"{rp['min_load_pct']:.1f}..{rp['max_load_pct']:.1f}%" if rp else "n/a"
            r_mm = f"{rr['min_load_pct']:.1f}..{rr['max_load_pct']:.1f}%" if rr else "n/a"
            p_hot = f"e{rp['hot_expert']}" if rp else "-"
            r_hot = f"e{rr['hot_expert']}" if rr else "-"
            max_poss = max(
                (rp or {}).get("max_possible_imb", float(E_b) / max(K_b, 1)),
                (rr or {}).get("max_possible_imb", float(E_b) / max(K_b, 1)),
            )
            obs_r = [x for x in (rp, rr) if x is not None]
            worst = max(max(x.get("max_imb", 0.0), x.get("peak_call_imb", 0.0)) for x in obs_r)
            dead = max(x.get("dead_experts", 0) for x in obs_r)
            agg_dtw = max(x.get("dead_tw_pct", 0.0) for x in obs_r)
            pk_dtw = max(x.get("peak_dead_tw_pct", 0.0) for x in obs_r)
            if worst >= 0.75 * max_poss or dead > 0:
                status = f"<-- SEVERE IMB (pk {worst:.2f}/{max_poss:.1f}x" + (f", dead={dead})" if dead > 0 else ")")
            elif worst >= 0.50 * max_poss:
                status = f"<-- IMBALANCED (pk {worst:.2f}/{max_poss:.1f}x)"
            else:
                status = "OK"
            if pk_dtw >= 25.0 or agg_dtw >= 5.0:
                sat_tag = f"SATURATED(deadTW pk {pk_dtw:.1f}%)"
                status = f"<-- {sat_tag}" if status == "OK" else f"{status} + {sat_tag}"
            print(
                f"  {bname:8s} {cfg_s:9s} | {p_imb_s:>18s} {p_eff:>6s} {p_mm:>11s} {p_hot:>3s} | "
                f"{r_imb_s:>18s} {r_eff:>6s} {r_mm:>11s} {r_hot:>3s} | {status}"
            )

        has_sat = any(
            "dead_tw_pct" in (amoe_p.get(b, {}).get("routing") or {}) or "dead_tw_pct" in (amoe_r.get(b, {}).get("routing") or {})
            for b in wmoe
        )
        if has_sat:
            print("\n--- [2d] MoE Router Saturation & Input Norm (deadTW = sum(top_w) < 1e-6) ---")
            print(
                f"  {'Block':8s} | {'P:|xn|(max)':>11s} {'P:lg[min..max](tMin)':>21s} {'P:deadTW%(pk@N)':>18s} | "
                f"{'R:|xn|(max)':>11s} {'R:lg[min..max](tMin)':>21s} {'R:deadTW%(pk@N)':>18s} | Status"
            )
            for bname in wmoe:
                rp = amoe_p.get(bname, {}).get("routing")
                rr = amoe_r.get(bname, {}).get("routing")
                has_p = bool(rp and "dead_tw_pct" in rp)
                has_r = bool(rr and "dead_tw_pct" in rr)
                if not (has_p or has_r):
                    print(
                        f"  {bname:8s} | {'n/a':>11s} {'n/a':>21s} {'n/a':>18s} | "
                        f"{'n/a':>11s} {'n/a':>21s} {'n/a':>18s} | UNOBSERVED"
                    )
                    continue
                p_xn = f"{rp['xn_norm_mean']:4.1f}({rp.get('max_xn_norm', rp.get('peak_xn_norm', 0)):4.1f})" if has_p else "n/a"
                r_xn = f"{rr['xn_norm_mean']:4.1f}({rr.get('max_xn_norm', rr.get('peak_xn_norm', 0)):4.1f})" if has_r else "n/a"
                p_lg = f"{rp['logit_min_mean']:+5.1f}..{rp['logit_max_mean']:+5.1f}({rp.get('min_logit_max', rp.get('worst_logit_max', 0)):+5.1f})" if has_p else "n/a"
                r_lg = f"{rr['logit_min_mean']:+5.1f}..{rr['logit_max_mean']:+5.1f}({rr.get('min_logit_max', rr.get('worst_logit_max', 0)):+5.1f})" if has_r else "n/a"
                p_dtw = f"{rp['dead_tw_pct']:4.1f}%({rp['peak_dead_tw_pct']:5.1f}%@{rp['peak_dead_tw_n']})" if has_p else "n/a"
                r_dtw = f"{rr['dead_tw_pct']:4.1f}%({rr['peak_dead_tw_pct']:5.1f}%@{rr['peak_dead_tw_n']})" if has_r else "n/a"
                obs_s = [x for ok, x in ((has_p, rp), (has_r, rr)) if ok]
                agg_dtw = max(x["dead_tw_pct"] for x in obs_s)
                pk_dtw = max(x["peak_dead_tw_pct"] for x in obs_s)
                max_xn = max(x.get("max_xn_norm", x.get("peak_xn_norm", 0.0)) for x in obs_s)
                mean_xn = max(min(x["xn_norm_mean"] for x in obs_s), 1e-6)
                if pk_dtw >= 25.0 or agg_dtw >= 5.0:
                    s_st = f"<-- SATURATED (agg {agg_dtw:.1f}%, pk {pk_dtw:.1f}%, |xn| max {max_xn:.1f})"
                elif pk_dtw >= 1.0 or agg_dtw >= 0.5:
                    s_st = f"<-- WARN deadTW (pk {pk_dtw:.1f}%)"
                elif max_xn >= 15.0 and max_xn / mean_xn >= 2.5:
                    s_st = f"<-- WARN |xn| spike (max {max_xn:.1f})"
                else:
                    s_st = "OK"
                print(
                    f"  {bname:8s} | {p_xn:>11s} {p_lg:>21s} {p_dtw:>18s} | "
                    f"{r_xn:>11s} {r_lg:>21s} {r_dtw:>18s} | {s_st}"
                )

    print("\n--- [3] Depth (Loop Passes) & Memory Overlay Utility ---")
    ab = rep["ablations"]
    v5 = ab["valid_512"]
    v2 = ab["prose_2048"]
    print(f"  valid-adult 512 : bpc={v5['bpc_on']:.4f} (off={v5['bpc_off']:.4f}) | overlay NLL gain={v5['overlay_nll_gain']:+.4f} nats | mean_passes={v5['mean_passes']:.2f}")
    print(f"  prose 2048 (OOW): nll={v2['nll_on']:.4f} (off={v2['nll_off']:.4f}) | overlay NLL gain={v2['overlay_nll_gain']:+.4f} nats")
    print(f"  reasoning (held): overlay NLL gain={ab['reasoning_overlay_nll_gain']:+.4f} nats")
    lp = "  ".join(f"p<={k}:{v['nll']:.4f}({v['mean_passes']:.1f}p)" for k, v in ab["loop_cap_prose"].items())
    lr = "  ".join(f"p<={k}:{v['nll']:.4f}({v['mean_passes']:.1f}p)" for k, v in ab["loop_cap_reasoning_adaptive"].items())
    lf = "  ".join(f"p<={k}:{v['nll']:.4f}" for k, v in ab["loop_cap_reasoning_forced"].items())
    print(f"  loop cap prose  : {lp}")
    print(f"  loop cap reas   : {lr}")
    print(f"  loop cap forced : {lf}")

    tr = rep.get("trajectory")
    if tr:
        print("\n--- [5] Training Scaling Trajectory ---")
        print(f"  total_steps={tr['total_steps']:,} (~{tr['est_tokens_B']:.2f}B tok = {tr['tokens_per_base_param']:.0f} tok/base_param) | valid bpc {tr['first_point']['bpc']:.4f} -> {tr['last_point']['bpc']:.4f}")
        for lbl in ("early_10_40pct", "mid_40_84pct", "late_anneal"):
            sl = tr.get(lbl)
            if sl:
                print(f"  {lbl:15s}: steps {sl['steps'][0]:6d}->{sl['steps'][1]:6d} | bpc {sl['bpc'][0]:.4f}->{sl['bpc'][1]:.4f} ({sl['delta_bpc']:+.4f}, {sl['bpc_per_doubling']:+.4f} bpc/2x tok)")


def print_compare(paths):
    reps = [json.loads(Path(p).read_text()) for p in paths]
    names = [Path(p).parent.parent.name if Path(p).parent.name == "eval" else Path(p).stem for p in paths]
    print("\n=== SATURATION COMPARISON ===")
    hdr = f"  {'Metric':28s} " + " ".join(f"{n[:18]:>18s}" for n in names)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def row(label, fn):
        vals = [fn(r) for r in reps]
        print(f"  {label:28s} " + " ".join(f"{v:>18s}" for v in vals))

    row("base_params", lambda r: f"{r['meta']['base_params']:,}")
    row("valid_512 bpc (on)", lambda r: f"{r['ablations']['valid_512']['bpc_on']:.4f}")
    row("valid_512 overlay gain", lambda r: f"{r['ablations']['valid_512']['overlay_nll_gain']:+.4f}")
    row("prose_2048 overlay gain", lambda r: f"{r['ablations']['prose_2048']['overlay_nll_gain']:+.4f}")
    row("reas overlay gain", lambda r: f"{r['ablations']['reasoning_overlay_nll_gain']:+.4f}")
    row("reas NLL p<=1 -> p<=max", lambda r: (
        lambda d: f"{d['1']['nll']:.3f}->{d[str(r['meta']['max_loops'])]['nll']:.3f}"
    )(r["ablations"]["loop_cap_reasoning_adaptive"]))
    for g in ("io.in", "io.out", "pre.mlp", "loop.attn", "loop.mlp", "coda.attn", "coda.mlp", "mem", "lex_ent", "pointer", "vocab"):
        row(f"{g} eRank%", lambda r, g=g: f"{r['weights']['subsystems'].get(g, {}).get('erank_pct', 0):.1f}%")
    for g in ("io.in", "io.out", "pre.attn", "pre.mlp", "loop.attn", "loop.mlp", "coda.attn", "coda.mlp", "mem", "lex_ent", "pointer", "vocab"):
        row(f"{g} starv (P/R)", lambda r, g=g: (
            f"{r['gradients']['prose'].get(g, {}).get('starvation_idx', 0):.2f}/"
            f"{r['gradients']['reasoning'].get(g, {}).get('starvation_idx', 0):.2f}x"
        ))
    qkv_keys = []
    for r in reps:
        for k in r["weights"].get("attn_qkv", {}):
            if k not in qkv_keys:
                qkv_keys.append(k)
    for k in qkv_keys:
        def _qkv_cell(r, k=k):
            w_k = r["weights"].get("attn_qkv", {}).get(k)
            if w_k is None:
                return "-"
            gp_k = r["gradients"].get("prose_qkv", {}).get(k)
            gr_k = r["gradients"].get("reasoning_qkv", {}).get(k)
            ps = f"{gp_k['starvation_idx']:.1f}" if gp_k is not None else "n/a"
            rs = f"{gr_k['starvation_idx']:.1f}" if gr_k is not None else "n/a"
            return f"{w_k['erank_pct']:4.1f}% {ps}/{rs}x"
        row(f"{k} eRank | st(P/R)", _qkv_cell)
    row("loop.0 dead/act% (P)", lambda r: (
        lambda a: f"{a['dead_pct']:.1f}/{a['active_pct']:.1f}%" if a is not None else "n/a"
    )(r["activations"]["prose"].get("loop.0")))
    row("loop.0 act eRank% (P/R)", lambda r: (
        f"{r['activations']['prose'].get('loop.0', {}).get('act_erank_pct', 0):.1f}/"
        f"{r['activations']['reasoning'].get('loop.0', {}).get('act_erank_pct', 0):.1f}%"
    ))
    if any(r["weights"].get("moe_experts") for r in reps):
        all_moe_blks = sorted({b for r in reps for b in r["weights"].get("moe_experts", {})})
        for b in all_moe_blks:
            def _moe_sum(r, b=b):
                wb = r["weights"].get("moe_experts", {}).get(b)
                if not wb:
                    return "-"
                ers = [x["erank_pct"] for x in wb["experts"] if "erank_pct" in x]
                pe = r["activations"].get("prose_moe", {}).get(b, {}).get("experts")
                er_s = f"{min(ers):.0f}-{max(ers):.0f}%" if ers else "tied"
                hyp_s = f"{max(x['hyper_pct'] for x in pe):.0f}%" if pe else "n/a"
                return f"eR {er_s} h {hyp_s}"
            def _moe_imb(r, b=b):
                wb = r["weights"].get("moe_experts", {}).get(b)
                if not wb:
                    return "-"
                p_b = r["activations"].get("prose_moe", {}).get(b, {})
                r_b = r["activations"].get("reasoning_moe", {}).get(b, {})
                rp = p_b.get("routing")
                rr = r_b.get("routing")
                if rp or rr:
                    pi = f"{rp['max_imb']:.2f}" if rp else "n/a"
                    ri = f"{rr['max_imb']:.2f}" if rr else "n/a"
                    pk = max(rp.get("peak_call_imb", 0.0) if rp else 0.0, rr.get("peak_call_imb", 0.0) if rr else 0.0)
                    return f"{pi}/{ri}x(pk{pk:.1f})"
                if p_b.get("observed") is False or r_b.get("observed") is False:
                    return "n/a"
                # Fallback for older saturation JSONs without "routing"
                pe = p_b.get("experts") or []
                re_ = r_b.get("experts") or []
                if not (pe or re_):
                    return "n/a"
                pi = (max(x["load_pct"] for x in pe) / (100.0 / len(pe))) if pe else 0.0
                ri = (max(x["load_pct"] for x in re_) / (100.0 / len(re_))) if re_ else 0.0
                return f"{pi:.2f}/{ri:.2f}x"
            row(f"moe[{b}] eR / maxHyp", _moe_sum)
            row(f"moe[{b}] imb (P/R)", _moe_imb)
            if any(
                "dead_tw_pct" in (r["activations"].get("prose_moe", {}).get(b, {}).get("routing") or {})
                or "dead_tw_pct" in (r["activations"].get("reasoning_moe", {}).get(b, {}).get("routing") or {})
                for r in reps
            ):
                def _moe_sat(r, b=b):
                    rp = r["activations"].get("prose_moe", {}).get(b, {}).get("routing")
                    rr = r["activations"].get("reasoning_moe", {}).get(b, {}).get("routing")
                    has_p = bool(rp and "dead_tw_pct" in rp)
                    has_r = bool(rr and "dead_tw_pct" in rr)
                    if not (has_p or has_r):
                        return "n/a" if b in r["weights"].get("moe_experts", {}) else "-"
                    pd = f"{rp['dead_tw_pct']:.0f}" if has_p else "n/a"
                    rd = f"{rr['dead_tw_pct']:.0f}" if has_r else "n/a"
                    obs_s = [x for ok, x in ((has_p, rp), (has_r, rr)) if ok]
                    pk = max(x["peak_dead_tw_pct"] for x in obs_s)
                    xn = max(x.get("max_xn_norm", x.get("peak_xn_norm", 0.0)) for x in obs_s)
                    return f"{pd}/{rd}%(p{pk:.0f}) x{xn:.0f}"
                row(f"moe[{b}] dTW% |xn|", _moe_sat)


def main():
    ap = argparse.ArgumentParser(description="Consistent saturation & bottleneck analyzer for SLM checkpoints.")
    ap.add_argument("ckpt", nargs="?", help="Path to model.pt checkpoint")
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--valid-file", default=str(_DATA / "mix/mix11-valid.txt"))
    ap.add_argument("--logs", nargs="*", default=[], help="Optional train_*.log files for scaling trajectory")
    ap.add_argument("--batch-tokens", type=int, default=49152, help="Effective tokens/step for log trajectory")
    ap.add_argument("--json", default=None, help="Output JSON report path")
    ap.add_argument("--compare", nargs="+", default=None, help="Compare 2+ saved saturation JSON reports")
    a = ap.parse_args()

    if a.compare:
        print_compare(a.compare)
        return
    if not a.ckpt:
        ap.error("Provide a checkpoint path or --compare JSON files.")

    t0 = time.time()
    m = load(a.ckpt, a.dev).eval()
    c = m.c

    # 1. Weight spectral saturation (CPU SVD, ~1s)
    w_rep = analyze_weights(m)
    base_shares = {g: v["base_share_pct"] for g, v in w_rep["subsystems"].items()}

    # Build deterministic fixed evaluation batches
    corp = Corpus(a.valid_file)
    (p512_conv, _, _), chars_512 = fixed_stories(corp, 256, 512, c.chunk, m.tok)
    prose_512_idx, prose_512_mask = p512_conv[:, 0].long(), p512_conv[:, 1].bool()
    oow_len = max(2048, 3 * c.chunk)
    (p2048_conv, _, _), _ = fixed_stories(corp, 32 if oow_len <= 2048 else 16, oow_len, c.chunk, m.tok)
    prose_2048_idx, prose_2048_mask = p2048_conv[:, 0].long(), p2048_conv[:, 1].bool()
    reason_idx, reason_mask = build_reasoning_batches(m, n_convs=24, seq_len=1024, seed=20261210)

    # 2. Live activations & ReLU^2 utilization
    act_rep = analyze_activations(m, a.dev, prose_512_idx, reason_idx)

    # 3. Depth & memory ablations
    abl_rep = analyze_ablations(m, a.dev, prose_512_idx, prose_512_mask, chars_512, prose_2048_idx, prose_2048_mask, reason_idx, reason_mask)

    # 4. Empirical parameter-starvation gradient pressure (read-only; use prose_2048 so OOW dM + lex_ent are active!)
    grad_rep = analyze_gradient_pressure(m, a.dev, prose_2048_idx, prose_2048_mask, reason_idx, reason_mask, base_shares)

    # 5. Optional training scaling trajectory
    traj_rep = parse_training_logs(a.logs, w_rep["base_params"], batch_tokens=a.batch_tokens)

    sec = round(time.time() - t0, 1)
    rep = {
        "schema": "slm-saturation-v1",
        "elapsed_s": sec,
        "meta": {
            "ckpt": str(a.ckpt),
            "base_params": w_rep["base_params"],
            "total_params": w_rep["total_params"],
            "vocab_size": len(m.tok),
            "d": c.d,
            "n_pre": c.n_pre,
            "n_loop": c.n_loop,
            "loop_regimes": getattr(c, "loop_regimes", 1),
            "max_loops": c.max_loops,
            "coda": c.coda,
            "mlp": c.mlp,
            "loop_mlp": c.loop_mlp,
            "coda_mlp": c.coda_mlp,
            "chunk": c.chunk,
            "expand": c.expand,
            "lex_ent": c.lex_ent,
        },
        "weights": w_rep,
        "activations": act_rep,
        "ablations": abl_rep,
        "gradients": grad_rep,
        "trajectory": traj_rep,
    }
    print_report(rep)
    print(f"\nDone in {sec:.1f}s.")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rep, indent=2))
        print(f"SAVED -> {a.json}")


if __name__ == "__main__":
    main()
