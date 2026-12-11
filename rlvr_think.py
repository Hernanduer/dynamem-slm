"""Closed-Loop Outcome-Level RLVR (GRPO) Trainer for Hybrid Thinking (`slm/rlvr_think.py`).

Example (local RTX 4080, off E266):
    .venv/bin/python -u rlvr_think.py \
      --resume runs/local/mix12-e266-boxes-cherry/s2c/swa/model.pt \
      --out runs/local/mix12-e267-rlvr-think \
      --pool tier4 --steps 240 --prompts 8 --K 8 --micro 16 \
      --max-gen 224 --max-think 160 --temp 0.75 --temp-asst 1.0 --top-k 0 \
      --beta-think 0.0012 --kl 0.04 --lr 2e-5 --freeze-base \
      --sft-every 4 --sft-weight 0.25 --sft-len 1024 --sft-tokens 4096 \
      --stories data/mix/mix12-adult-anneal.json --gpu-gb 10.5 --seed 267
"""
import argparse
from collections import Counter
import copy
import json
import os
if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from slm import tasks
from slm.data import as_tensor, most_sheets
from slm.model import load
from slm.rlvr_think import (
    ThinkTaskPool,
    compound_mc_sft_conv,
    freeze_think_rlvr_base,
    grpo_think_loss,
    replay_tokens,
    replay_tokens_per_pass,
    rollout_closed_loop,
)
from slm.stories import Corpus, story_conv
from slm.tok import PAD
import train as T


@torch.no_grad()
def eval_greedy_think(model, val_problems, thr=0.5, max_gen=224, max_think=160, cast=None):
    """Evaluate greedy (temp=0) verifiable accuracy and `<asst>` routing selectivity on held-out problems."""
    was = model.training
    model.eval()
    _, st = rollout_closed_loop(
        model, val_problems, K=1, temp=0.0, temp_asst=0.0, top_k=0, thr=thr,
        max_gen=max_gen, max_think=max_think, beta_think=0.0, seed=0, cast=cast,
    )
    if was:
        model.train()
    acc = st["right"] / max(1, st["rollouts"])
    detail = "  ".join(
        f"{k}:{v[0]/max(1,v[1]):.0%}(th{v[4]/max(1,v[1]):.0%})"
        for k, v in sorted(st["per_kind"].items())
    )
    return acc, st["hard_acc"], st["easy_acc"], st["hard_th"], st["easy_th"], detail


def sft_anchor_step(model, tok, stories, step, seed, max_len, tokens, p_story, think_story, chunk, dev, cast, mix_compound_mc=False):
    """Lightweight interleaved SFT anchor (mix15-english + Tier-4/OOW tasks at 1024 tok) keeping prose & OOW locked."""
    rng = random.Random(f"rlth-sft-{seed}-{step}")
    n_rows = max(2, tokens // max_len)
    is_story = (stories is not None) and (rng.random() < p_story)
    if is_story:
        n_st = (n_rows - 1) if (mix_compound_mc and n_rows >= 4) else n_rows
        convs = [story_conv(rng, stories, max_len, tok, think_story=think_story) for _ in range(n_st)]
        if mix_compound_mc and n_rows >= 4:
            convs.append(compound_mc_sft_conv(rng, max_len, tok))
    else:
        cum = tasks.boosted(tasks.TRAIN)
        n_task = (n_rows - 1) if (mix_compound_mc and n_rows >= 2) else n_rows
        convs = [
            tasks.conversation(
                rng, max_len, chunk, tok, cum=cum, narrow=tasks.NARROW, near=tasks.NEAR,
                long_oow=0.10, stories=stories, mix_chat=0.25 if stories is not None else 0.0,
                think_story=think_story,
            )
            for _ in range(n_task)
        ]
        if mix_compound_mc and n_rows >= 2:
            convs.append(compound_mc_sft_conv(rng, max_len, tok))
    conv, sheets, load_at = as_tensor(convs, max_len, chunk, most_sheets(max_len))
    conv, sheets, load_at = conv.to(dev), sheets.long().to(dev), load_at.long().to(dev)
    thoughts, points = (t.long() for t in tasks.unpack(conv))
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    weight = (mask + 0.1 * (1.0 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    with cast():
        loss, _ = model.loss(
            idx, weight, think, sheets, load_at,
            p_seq=0.0 if is_story else 0.5,
            p_think=0.0 if is_story else 0.25,
            thoughts=None if is_story else thoughts,
            points=None if (is_story or not model.c.point) else points,
            calm=torch.ones_like(idx, dtype=torch.bool) if is_story else None,
            rest=is_story,
        )
    return loss


def main(argv=None):
    ap = argparse.ArgumentParser(description="Closed-Loop Outcome-Level RLVR (GRPO) for Hybrid Thinking")
    ap.add_argument("--resume", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", choices=("tier4", "all", "general", "grounded"), default="tier4")
    ap.add_argument("--save-winners", action=argparse.BooleanOptionalAction, default=False,
                    help="log winning clean <think> rollouts to <out>/winners.jsonl for STaR self-distillation")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--prompts", type=int, default=8, help="verifiable prompts per GRPO step")
    ap.add_argument("--K", type=int, default=8, help="closed-loop rollouts per prompt (group size)")
    ap.add_argument("--micro", type=int, default=16, help="max rollouts per replay micro-batch (auto-scaled on long L)")
    ap.add_argument("--micro-tokens", type=int, default=0, help="max padded tokens per replay micro-batch (0 = auto: micro*512 on <=16GB, micro*1024 on >16GB)")
    ap.add_argument("--epochs", type=int, default=1, help="GRPO epochs per rollout batch (1 = pure on-policy)")
    ap.add_argument("--max-gen", type=int, default=448)
    ap.add_argument("--max-think", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.90)
    ap.add_argument("--temp-asst", type=float, default=1.25, help="sampling temp right at <asst> routing token")
    ap.add_argument("--explore-think", type=int, default=2, help="counterfactual opposite-mode [ASST] rollouts per prompt (0=off)")
    ap.add_argument("--explore-depth", type=int, default=2, help="counterfactual latent-depth rollouts per prompt (half 1-pass thr=0, half max_loops thr=1; 0=off)")
    ap.add_argument("--depth-mode", choices=("direct", "free"), default="direct", help="ASST mode for depth-probe rollouts: direct (no-<think>, fast) or free")
    ap.add_argument("--per-pass", action=argparse.BooleanOptionalAction, default=True,
                    help="enable per-pass differentiable replay, per-pass GRPO, per-pass KL anchor, and PonderNet halt supervision")
    ap.add_argument("--pass-pg-weight", type=float, default=0.35, help="weight of per-token-normalized GRPO surrogate on intermediate passes")
    ap.add_argument("--pass-kl-weight", type=float, default=1.0, help="relative KL weight on intermediate passes vs ref_model (multiplied by --kl)")
    ap.add_argument("--halt-weight", type=float, default=0.15, help="weight of PonderNet halt loss on winning multi-pass tokens")
    ap.add_argument("--halt-beta", type=float, default=0.02, help="per-pass compute cost (nats) inside PonderNet halt loss")
    ap.add_argument("--beta-pass", type=float, default=0.0, help="optional per-extra-pass reward penalty on winning rollouts")
    ap.add_argument("--hard-p", type=float, default=0.80, help="share of Tier-4 prompts filtered to hard multi-hop/multi-op frontier")
    ap.add_argument("--top-k", type=int, default=0, help="top-k truncation (0 = exact full softmax, zero-NaN KL)")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--beta-think", type=float, default=0.0006, help="per-<think>-token cost on right rollouts")
    ap.add_argument("--max-think-pen", type=float, default=0.20)
    ap.add_argument("--unclosed-pen", type=float, default=0.25)
    ap.add_argument("--rep-pen", type=float, default=0.30, help="penalty on right rollouts with degenerate repeating/stutter/tautology <think>")
    ap.add_argument("--dsl-pen", type=float, default=0.45, help="penalty on right rollouts leaking synthetic DSL inside <think>")
    ap.add_argument("--contra-pen", type=float, default=0.45, help="penalty on right rollouts whose <think> conclusion contradicts the final answer")
    ap.add_argument("--ungrounded-pen", type=float, default=0.30, help="penalty on right rollouts whose <think> shares zero content with the prompt")
    ap.add_argument("--latent-bonus", type=float, default=0.0, help="extra reward on correct direct latent-loop rollouts (explicit->latent CoT transfer)")
    ap.add_argument("--mc-format-bonus", type=float, default=0.15, help="gentle cold-start shaping reward on complete listed compound_mc options")
    ap.add_argument("--scale", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.04)
    ap.add_argument("--kl-clip", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--fall", type=int, default=None)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--freeze-base", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sft-every", type=int, default=2)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--sft-tokens", type=int, default=4096)
    ap.add_argument("--sft-len", type=int, default=1024)
    ap.add_argument("--sft-p-story", type=float, default=0.35)
    ap.add_argument("--think-story", type=float, default=0.85)
    ap.add_argument("--stories", default="data/mix/mix17-anneal.json" if Path("data/mix/mix17-anneal.json").exists() else "data/mix/mix15-english-anneal.json")
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-n", type=int, default=80)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--swa-from", type=int, default=None)
    ap.add_argument("--swa-every", type=int, default=15)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gpu-gb", type=float, default=10.5)
    ap.add_argument("--seed", type=int, default=267)
    a = ap.parse_args(argv)

    tasks.REACH = 36
    tasks.FIT = 36

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and a.gpu_gb > 0:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (2 ** 30)
        torch.cuda.set_per_process_memory_fraction(min(0.95, a.gpu_gb / total_gb))

    torch.manual_seed(a.seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fall = max(1, int(0.35 * a.steps)) if a.fall is None else a.fall
    swa_from = max(1, int(0.50 * a.steps)) if a.swa_from is None else a.swa_from

    model = load(a.resume, device=dev)
    if dev == "cuda":
        # Match train.py's VRAM-efficient overlay & sparse-pass settings (`thin_*` also accelerates `sft_anchor_step`)
        model.mem.one_back = True
        model.mem.fast_near = True
        model.mem.half = bool(a.bf16)
        model.mem.near_half = bool(a.bf16)
        model.thin_fed = True
        model.thin_mlp = True
        model.thin_once = True
        model.back_reuse = True
    tok = model.tok
    ref_model = None
    if a.kl > 0.0:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    freeze_msg = ""
    if a.freeze_base:
        n_tr, n_fr = freeze_think_rlvr_base(model)
        freeze_msg = f" | freeze_base ({n_tr:,} trainable / {n_fr:,} frozen)"

    pool = ThinkTaskPool(tok, mode=a.pool, hard_p=a.hard_p)
    stories = Corpus(a.stories) if (a.sft_every > 0 and a.stories and Path(a.stories).exists()) else None
    cast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.bf16 and dev == "cuda"))

    use_pp = bool(a.per_pass)
    eff_pass_pg = a.pass_pg_weight if use_pp else 0.0
    eff_pass_kl = a.pass_kl_weight if use_pp else 0.0
    eff_halt_w = a.halt_weight if use_pp else 0.0
    eff_exp_depth = a.explore_depth if use_pp else 0
    eff_cap = model.c.max_loops if use_pp else None

    print(
        f"RLVR-THINK (Closed-Loop GRPO, pool={a.pool}, hard_p={a.hard_p}, per_pass={use_pp}): resume={a.resume} ({model.n_params():,} base) -> {out} on {dev}{freeze_msg}\n"
        f"  real pool: folio={len(pool.folio_tr):,} read_mc={len(pool.read_mc):,} race={len(pool.race_mc):,} "
        f"logic_mc={len(pool.logic_mc):,} hotpot={len(pool.hotpot_qa):,} sci_cs={len(pool.sci_cs_mc):,} drop={len(pool.drop_num):,} gsm={len(pool.gsm8k):,} | "
        f"prompts={a.prompts} K={a.K} micro={a.micro} steps={a.steps} max_gen={a.max_gen} max_think={a.max_think}\n"
        f"  temp={a.temp} temp_asst={a.temp_asst} explore_think={a.explore_think} explore_depth={eff_exp_depth}({a.depth_mode}) top_k={a.top_k} "
        f"beta_think={a.beta_think} rep={a.rep_pen} dsl={a.dsl_pen} contra={a.contra_pen} ungr={a.ungrounded_pen} latent_bonus={a.latent_bonus} mc_fmt={a.mc_format_bonus} beta_pass={a.beta_pass}\n"
        f"  kl={a.kl} pp_pg={eff_pass_pg} pp_kl={eff_pass_kl} halt={eff_halt_w}(b={a.halt_beta}) lr={a.lr:.1e} "
        f"sft_every={a.sft_every}(w={a.sft_weight},p_st={a.sft_p_story},len={a.sft_len},stories={Path(a.stories).name if stories else 'none'}) save_winners={a.save_winners}",
        flush=True,
    )

    val_problems = pool.sample(a.eval_n, seed=f"rlth-val-{a.seed}")
    acc0, h0, e0, hth0, eth0, det0 = eval_greedy_think(model, val_problems, thr=a.thr, max_gen=a.max_gen, max_think=a.max_think, cast=cast)
    print(f"  eval step    0 (base): acc={acc0:.1%} (hard={h0:.1%} easy={e0:.1%}) <think> hard={hth0:.1%} easy={eth0:.1%} (gap={100*(hth0-eth0):+.1f}pt)\n    {det0}", flush=True)
    best_acc = acc0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    swa_sum, swa_n = None, 0
    win = Counter()
    win_kinds = {}
    winners_path = (out / "winners.jsonl") if a.save_winners else None
    n_winners_tot = 0
    t_start = time.time()

    for step in range(1, a.steps + 1):
        ramp = min(1.0, step / max(1, a.warmup)) if a.warmup > 0 else 1.0
        lr = a.lr * min(ramp, T.wsd(step, a.steps, fall, a.floor))
        for g in opt.param_groups:
            g["lr"] = lr

        problems = pool.sample(a.prompts, seed=f"rlth-tr-{a.seed}-{step}")

        # 1. Fast aligned closed-loop batched rollouts (fp32 eager step)
        model.eval()
        tr, st = rollout_closed_loop(
            model, problems, K=a.K, temp=a.temp, temp_asst=a.temp_asst, top_k=a.top_k, thr=a.thr,
            max_gen=a.max_gen, max_think=a.max_think, beta_think=a.beta_think,
            max_think_pen=a.max_think_pen, unclosed_pen=a.unclosed_pen,
            rep_pen=a.rep_pen, dsl_pen=a.dsl_pen, contra_pen=a.contra_pen, ungrounded_pen=a.ungrounded_pen,
            latent_bonus=a.latent_bonus, mc_format_bonus=a.mc_format_bonus,
            scale=a.scale, seed=1_000_003 * a.seed + step, cast=cast,
            explore_think=a.explore_think, explore_depth=eff_exp_depth, depth_mode=a.depth_mode,
            beta_pass=a.beta_pass, cap_loops=eff_cap, collect_winners=a.save_winners,
        )
        if winners_path is not None and st.get("winners"):
            with winners_path.open("a", encoding="utf-8") as wf:
                for rec in st["winners"]:
                    rec["step"] = step
                    wf.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    n_winners_tot += 1

        # Dynamic replay micro-batch capped by token budget so long L=1536/2048 batches never OOM
        L_cur = tr.idx.shape[1]
        tok_cap = a.micro_tokens if a.micro_tokens > 0 else (a.micro * (1024 if a.gpu_gb > 16 else 512))
        eff_micro = max(1, min(a.micro, tok_cap // max(1, L_cur)))

        # 2. Frozen reference log-probs (final pass + per-pass when `--per-pass`) + global batch denominators
        t_ref0 = time.time()
        D_max = model.c.max_loops
        if st["moved"] > 0 and (ref_model is not None or (use_pp and tr.idx.shape[0] > eff_micro)):
            B_tot = tr.idx.shape[0]
            ref_parts = []
            ref_pp_parts = []
            ref_pm_parts = []
            count_model = ref_model if ref_model is not None else model
            with torch.no_grad(), cast():
                for s0 in range(0, B_tot, eff_micro):
                    sub = tr.slice_rows(range(s0, min(B_tot, s0 + eff_micro)))
                    if use_pp:
                        rpr = replay_tokens_per_pass(count_model, sub, thr=a.thr, top_k=a.top_k, cap=eff_cap)
                        R_cur = rpr.pass_logp.shape[0]
                        if R_cur < D_max:
                            pad_n = D_max - R_cur
                            plp = F.pad(rpr.pass_logp, (0, 0, 0, 0, 0, pad_n), value=0.0)
                            pmk = F.pad(rpr.pass_mask, (0, 0, 0, 0, 0, pad_n), value=False)
                        else:
                            plp, pmk = rpr.pass_logp[:D_max], rpr.pass_mask[:D_max]
                        ref_pm_parts.append(pmk)
                        if ref_model is not None:
                            ref_parts.append(rpr.cur)
                            ref_pp_parts.append(plp)
                    elif ref_model is not None:
                        ref_parts.append(replay_tokens(ref_model, sub, thr=a.thr, top_k=a.top_k, cap=eff_cap))
            if ref_model is not None and ref_parts:
                tr.ref_logp = torch.cat(ref_parts, dim=0)
            if use_pp and ref_pm_parts:
                all_pm = torch.cat(ref_pm_parts, dim=1)
                if ref_model is not None and ref_pp_parts:
                    tr.ref_pass_logp = torch.cat(ref_pp_parts, dim=1)
                    tr.ref_pass_mask = all_pm
                # Exact global multi-pass denominators across full batch (micro-batch-size invariant!)
                ref_tp = all_pm.sum(0)  # (B, L)
                mp_all = ref_tp >= 2
                tr.n_mp_active = int((mp_all & (tr.adv[:, None] != 0.0)).sum().item())
                tr.n_mid_kl = int((ref_tp - 1).clamp(min=0).sum().item())
                tr.win_mp_adv_sum = float(
                    torch.where(mp_all & (tr.adv[:, None] > 0.0), tr.adv[:, None].clamp(min=0.0).float(), 0.0).sum().item()
                )
        ref_s = time.time() - t_ref0

        # 3. Differentiable GRPO updates (+ per-pass supervision + optional SFT anchor)
        t_rep0 = time.time()
        model.train()
        pg_sum = pg_p_sum = kl_sum = kl_p_sum = halt_sum = clip_sum = mp_sum = passes_sum = gnorm_sum = sft_val = 0.0
        n_upd = 0
        if st["moved"] > 0:
            B_tot = tr.idx.shape[0]
            for ep in range(a.epochs):
                opt.zero_grad(set_to_none=True)
                ep0_pp_parts = [] if (ep == 0 and a.epochs > 1 and use_pp) else None
                for s0 in range(0, B_tot, eff_micro):
                    s1 = min(B_tot, s0 + eff_micro)
                    w_mb = float(s1 - s0) / float(B_tot)
                    sub = tr.slice_rows(range(s0, s1))
                    with cast():
                        # Global batch denominators live on `tr`, so pass unscaled weights (micro-batch invariant!)
                        loss, info = grpo_think_loss(
                            model, sub, thr=a.thr, top_k=a.top_k, clip_eps=a.clip_eps,
                            kl_beta=a.kl, kl_clip=a.kl_clip, on_policy=(ep == 0), cap=eff_cap,
                            per_pass=use_pp,
                            pass_pg_weight=eff_pass_pg,
                            pass_kl_weight=eff_pass_kl,
                            halt_weight=eff_halt_w,
                            halt_beta=a.halt_beta,
                        )
                    if loss.requires_grad and torch.isfinite(loss):
                        loss.backward()
                    elif not torch.isfinite(loss):
                        continue
                    if ep0_pp_parts is not None and info.get("pass_logp") is not None:
                        plp_e = info["pass_logp"]
                        R_e = plp_e.shape[0]
                        ep0_pp_parts.append(F.pad(plp_e, (0, 0, 0, 0, 0, D_max - R_e), value=0.0) if R_e < D_max else plp_e[:D_max])
                    pg_sum += info["pg"]
                    pg_p_sum += info["pg_pass"]
                    kl_sum += info["kl"]
                    kl_p_sum += info["kl_pass"]
                    halt_sum += info["halt"]
                    clip_sum += info["clip_frac"] * w_mb
                    mp_sum += info["multi_frac"] * w_mb
                    passes_sum += info["mean_passes"] * w_mb
                if ep0_pp_parts:
                    tr.old_pass_logp = torch.cat(ep0_pp_parts, dim=1)
                if ep == 0 and a.sft_every > 0 and step % a.sft_every == 0:
                    s_loss = sft_anchor_step(
                        model, tok, stories, step, a.seed, a.sft_len, a.sft_tokens,
                        a.sft_p_story, a.think_story, model.c.chunk, dev, cast,
                        mix_compound_mc=(a.pool == "grounded"),
                    )
                    (a.sft_weight * s_loss).backward()
                    sft_val = float(s_loss.detach().item())
                gnorm_sum += float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
                opt.step()
                n_upd += 1
        elif a.sft_every > 0 and step % a.sft_every == 0:
            opt.zero_grad(set_to_none=True)
            s_loss = sft_anchor_step(
                model, tok, stories, step, a.seed, a.sft_len, a.sft_tokens,
                a.sft_p_story, a.think_story, model.c.chunk, dev, cast,
                mix_compound_mc=(a.pool == "grounded"),
            )
            (a.sft_weight * s_loss).backward()
            sft_val = float(s_loss.detach().item())
            gnorm_sum += float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
            opt.step()
            n_upd += 1
        rep_s = time.time() - t_rep0

        if step >= swa_from and ((step - swa_from) % a.swa_every == 0 or step == a.steps):
            with torch.no_grad():
                if swa_sum is None:
                    swa_sum = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            swa_sum[k].add_(v.detach().cpu().float())
                swa_n += 1

        win["steps"] += 1
        win["prompts"] += st["prompts"]
        win["moved"] += st["moved"]
        win["right"] += st["right"]
        win["rollouts"] += st["rollouts"]
        win["used_think"] += st["used_think"]
        win["think_toks"] += st["think_toks"]
        win["unclosed"] += st["unclosed"]
        win["dsl_leaks"] += st.get("dsl_leaks", 0)
        win["rep_hits"] += st.get("rep_hits", 0)
        win["contra_hits"] += st.get("contra_hits", 0)
        win["ungrounded_hits"] += st.get("ungrounded_hits", 0)
        win["sh_ok"] += st.get("sh_ok", 0)
        win["sh_n"] += st.get("sh_n", 0)
        win["dp_ok"] += st.get("dp_ok", 0)
        win["dp_n"] += st.get("dp_n", 0)
        win["roll_s"] += st["seconds"]
        win["ref_s"] += ref_s
        win["rep_s"] += rep_s
        win["pg"] += pg_sum / max(1, n_upd)
        win["pg_p"] += pg_p_sum / max(1, n_upd)
        win["kl"] += kl_sum / max(1, n_upd)
        win["kl_p"] += kl_p_sum / max(1, n_upd)
        win["halt"] += halt_sum / max(1, n_upd)
        win["mp"] += mp_sum / max(1, n_upd)
        win["passes"] += passes_sum / max(1, n_upd)
        win["gnorm"] += gnorm_sum / max(1, n_upd)
        if sft_val > 0:
            win["sft_sum"] += sft_val
            win["sft_n"] += 1
        for k, vals in st["per_kind"].items():
            pk = win_kinds.setdefault(k, [0] * 7)
            for j in range(7):
                pk[j] += vals[j]

        if step % a.log_every == 0 or step == a.steps:
            ns = max(1, win["steps"])
            acc = win["right"] / max(1, win["rollouts"])
            mv = win["moved"] / max(1, win["prompts"])
            th_r = win["used_think"] / max(1, win["rollouts"])
            avg_t = win["think_toks"] / max(1, win["used_think"])
            peak = f" pk={torch.cuda.max_memory_allocated()/2**30:.1f}G" if dev == "cuda" else ""
            sft_s = f" sft={win['sft_sum']/win['sft_n']:.3f}" if win["sft_n"] else ""
            pp_s = (
                f" pp={win['pg_p']/ns:+.3f}/{win['kl_p']/ns:.3f} hlt={win['halt']/ns:.3f} mp={100*win['mp']/ns:.0f}%({win['passes']/ns:.2f}p)"
                if use_pp else ""
            )
            dp_s = (
                f" sh/dp={100*win['sh_ok']/max(1,win['sh_n']):.0f}%/{100*win['dp_ok']/max(1,win['dp_n']):.0f}%"
                if win["dp_n"] else ""
            )
            qa_s = f" qa={win['dsl_leaks']}d/{win['rep_hits']}r/{win['contra_hits']}c/{win['ungrounded_hits']}u" if win["used_think"] else ""
            print(
                f"step {step:4d}/{a.steps}  acc={acc:.1%}  mv={mv:.0%}  <think>={th_r:.0%}({avg_t:.1f}t,unc={win['unclosed']}){qa_s}{dp_s}  "
                f"pg={win['pg']/ns:+.4f}  kl={win['kl']/ns:.4f}{pp_s}{sft_s}  g={win['gnorm']/ns:.2f}  lr={lr:.1e}  "
                f"t={win['roll_s']/ns:.2f}+{win['ref_s']/ns:.2f}+{win['rep_s']/ns:.2f}s{peak}",
                flush=True,
            )
            kd = "  ".join(
                f"{k}:{v[0]/max(1,v[1]):.0%}(mv{v[2]/max(1,v[3]):.0%},th{v[4]/max(1,v[1]):.0%})"
                for k, v in sorted(win_kinds.items())
            )
            print(f"    kinds: {kd}", flush=True)
            win.clear()
            win_kinds.clear()

        if (a.eval_every > 0 and step % a.eval_every == 0) or step == a.steps:
            acc_v, hv, ev, hth, eth, det_v = eval_greedy_think(model, val_problems, thr=a.thr, max_gen=a.max_gen, max_think=a.max_think, cast=cast)
            print(
                f"  eval step {step:4d}: acc={acc_v:.1%} ({acc_v-acc0:+.1%}) hard={hv:.1%} easy={ev:.1%} "
                f"<think> hard={hth:.1%} easy={eth:.1%} (gap={100*(hth-eth):+.1f}pt)\n    {det_v}",
                flush=True,
            )
            T.save(model, out, step=step, tune=True)
            if acc_v > best_acc:
                best_acc = acc_v
                (out / "best").mkdir(parents=True, exist_ok=True)
                T.save(model, out / "best", step=step, tune=True)
                print(f"  saved new best greedy acc {acc_v:.1%} -> {out / 'best' / 'model.pt'}", flush=True)
            if swa_n:
                T.save_swa(model, swa_sum, swa_n, out / "swa", step=step, tune=True)
            if dev == "cuda":
                torch.cuda.empty_cache()

    if swa_n:
        swa_m = load(str(out / "swa" / "model.pt"), device=dev)
        acc_s, hs, es, hths, eths, det_s = eval_greedy_think(swa_m, val_problems, thr=a.thr, max_gen=a.max_gen, max_think=a.max_think, cast=cast)
        print(
            f"  eval SWA ({swa_n} snaps): acc={acc_s:.1%} ({acc_s-acc0:+.1%}) hard={hs:.1%} easy={es:.1%} "
            f"<think> hard={hths:.1%} easy={eths:.1%} (gap={100*(hths-eths):+.1f}pt)\n    {det_s}",
            flush=True,
        )
    if winners_path is not None:
        print(f"Captured {n_winners_tot} winning <think> traces -> {winners_path}", flush=True)
    print(f"Done in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
