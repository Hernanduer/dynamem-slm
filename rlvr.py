"""Practical Parallel Teacher-Forced RLVR (GRPO) Trainer for SLM.

Post-trains any SLM checkpoint with verifiable exact-match rewards over latent loop decisions
(stop gate, says slots, thought words, pointer spans) using ONE-pass parallel teacher-forced
rollouts (`slm/rlvr.py`), PPO/GRPO clipping, exact Schulman k3 KL regularization against the
frozen initial checkpoint, optional coda answer CE, and optional interleaved SFT anchor batches.

Example:
    python -u rlvr.py \\
      --resume /path/to/swa/model.pt \\
      --out runs/slm-rlvr-smoke \\
      --tasks grid_steps,rel_compose,world_track,rules_branch,sort,word_math \\
      --K 8 --convs 8 --len 512 --micro 4 --steps 150 --lr 1e-4 \\
      --temp 0.85 --top-k 16 --kl 0.02 --answer 0.05 \\
      --sft-every 4 --stories data/mix/mix9-train.json --gpu-gb 10
"""
import argparse
from collections import Counter
import copy
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from slm import tasks
from slm.data import as_tensor, most_sheets
from slm.model import load, rope
from slm.rlvr import DEFAULT_TASKS, freeze_base_params, grpo_loss, make_questions, replay, rollout_tf
from slm.stories import Corpus, story_conv
from slm.tok import PAD
import train as T


def parse_tasks(spec):
    """Parse `--tasks` spec: 'all' or comma-separated `name` / `name=weight` entries -> (names, weight_map)."""
    all_w = {name: float(tasks.TRAIN.get(name, w)) for name, _, w in tasks.TASKS}
    if spec.strip().lower() == "all":
        return tuple(all_w.keys()), dict(all_w)
    names, weights = [], {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, w = item.split("=", 1)
            name, w = name.strip(), float(w)
        else:
            name, w = item, float(all_w[item])
        assert name in all_w, f"unknown task '{name}'; known: {sorted(all_w)}"
        names.append(name)
        weights[name] = w
    assert names, "--tasks must select at least one task"
    return tuple(names), weights


def sample_weighted_questions(n, seed, tok, max_len, chunk, weight_map, reach):
    """Draw `n` conversations according to explicit `weight_map` across selected RLVR tasks."""
    full_w = {name: float(weight_map.get(name, 0.0)) for name, _, _ in tasks.TASKS}
    cum = tasks.boosted(full_w)
    was_reach = tasks.REACH
    tasks.REACH = reach
    try:
        convs = [
            tasks.conversation(random.Random(f"{seed}-{i}"), max_len, chunk, tok, cum=cum)
            for i in range(n)
        ]
    finally:
        tasks.REACH = was_reach
    return as_tensor(convs, max_len, chunk, most_sheets(max_len))


@torch.no_grad()
def eval_greedy(model, val_batches, thr=0.5, cast=None):
    """Evaluate greedy (temp=0) exact-match accuracy & mean passes/turn on fixed held-out validation batches."""
    was = model.training
    model.eval()
    tot = Counter()
    per_task = {}
    for conv, sheets, load_at in val_batches:
        _, st = rollout_tf(
            model, conv, sheets, load_at, K=1, temp=0.0, stop_temp=0.0,
            thr=thr, alpha=0.0, gated=True, scale=False, seed=0, cast=cast,
        )
        tot["turns"] += st["turns"]
        tot["right"] += st["right"]
        tot["passes"] += st["passes"]
        for tn, vals in st["per_task"].items():
            pt = per_task.setdefault(tn, [0, 0, 0.0])
            pt[0] += vals[0]
            pt[1] += vals[1]
            pt[2] += vals[4]
    if was:
        model.train()
    em = tot["right"] / max(1, tot["turns"])
    avg_p = tot["passes"] / max(1, tot["turns"])
    detail = "  ".join(
        f"{tn} {v[0] / max(1, v[1]):.1%}({v[1]},{v[2] / max(1, v[1]):.1f}p)"
        for tn, v in sorted(per_task.items())
    )
    return em, avg_p, int(tot["turns"]), detail


def sft_anchor_loss(model, tok, stories, step, seed, max_len, tokens, p_story, chunk, reach, dev, cast):
    """One lightweight SFT anchor batch (tasks or stories) using `model.loss` to prevent base drift."""
    rng = random.Random(f"sft-{seed}-{step}")
    n_rows = max(2, tokens // max_len)
    is_story = (stories is not None) and (rng.random() < p_story)
    was_reach = tasks.REACH
    tasks.REACH = reach
    try:
        if is_story:
            convs = [story_conv(rng, stories, max_len, tok) for _ in range(n_rows)]
        else:
            convs = [tasks.conversation(rng, max_len, chunk, tok) for _ in range(n_rows)]
    finally:
        tasks.REACH = was_reach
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
            rest=is_story,
        )
    return loss, is_story


def main(argv=None):
    ap = argparse.ArgumentParser(description="Practical Parallel Teacher-Forced RLVR (GRPO) for SLM")
    ap.add_argument("--resume", required=True, help="checkpoint path (e.g. runs/slm-v20-38k/swa/model.pt)")
    ap.add_argument("--out", required=True, help="output directory for RLVR checkpoints and SWA")
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS),
                    help="comma-separated verifiable tasks (supports name=weight) or 'all'")
    ap.add_argument("--steps", type=int, default=150, help="GRPO optimizer steps")
    ap.add_argument("--K", type=int, default=8, help="rollouts per conversation (GRPO group size)")
    ap.add_argument("--convs", type=int, default=8, help="conversations per step (batch = convs * K)")
    ap.add_argument("--micro", type=int, default=4, help="conversations per replay micro-batch (divides --convs)")
    ap.add_argument("--len", type=int, default=512, help="conversation length (multiple of chunk)")
    ap.add_argument("--reach", type=int, default=36, help="max chain reach when generating RLVR tasks")
    ap.add_argument("--epochs", type=int, default=1, help="PPO/GRPO epochs per rollout batch (1 = on-policy, 2 = clipped reuse)")
    ap.add_argument("--temp", type=float, default=0.75, help="sampling temperature for words/pointers")
    ap.add_argument("--stop-temp", type=float, default=None, help="sampling temperature for stop gate (default: --temp)")
    ap.add_argument("--says-temp", type=float, default=None, help="sampling temperature for says/point? gates (default: --temp; use ~2.5 to un-saturate SFT gates)")
    ap.add_argument("--top-k", type=int, default=0, help="top-k truncation for word & pointer softmax (0 = exact full softmax)")
    ap.add_argument("--rollout-cap", type=int, default=48, help="max passes during RLVR rollout/replay (0 = full model.c.cap; avoids 100-pass runaway tail)")
    ap.add_argument("--freeze-base", action="store_true",
                    help="freeze emb/vocab/prelude/lex_ent/overlay-write during RLVR (trains loop+pointer+gates+mem-read+coda only; locks OOW/sheet/open-text)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                    help="compile hot loop/beyond/pointer graphs via model.compile_conv(workers=1, rows=True) on CUDA")
    ap.add_argument("--thr", type=float, default=0.5, help="halt probability threshold")
    ap.add_argument("--alpha", type=float, default=0.0, help="reward penalty per extra pass on right turns (0 = pure verifiable accuracy)")
    ap.add_argument("--most", type=float, default=0.35, help="max pass penalty (right turns always score >= 1 - most)")
    ap.add_argument("--gated", action=argparse.BooleanOptionalAction, default=True,
                    help="wrong turns score 0 regardless of passes (prevents reward hacking by early halting)")
    ap.add_argument("--scale", action=argparse.BooleanOptionalAction, default=False,
                    help="divide advantages by group std (off = Dr. GRPO A = R - mean(R), avoids amplifying tiny tie-breakers)")
    ap.add_argument("--soft", type=float, default=0.0,
                    help="optional token-accuracy partial credit on wrong turns (0 = pure binary verifiable EM)")
    ap.add_argument("--clip-eps", type=float, default=0.2, help="PPO/GRPO ratio clip epsilon")
    ap.add_argument("--kl", type=float, default=0.05, help="Schulman k3 KL penalty weight against frozen initial checkpoint")
    ap.add_argument("--kl-clip", type=float, default=2.0, help="C1-linearize positive Schulman k3 KL tail above this log-ratio (0 = unclamped up to 10)")
    ap.add_argument("--answer", type=float, default=0.05, help="coda answer CE weight on exact-match rollouts (0 = off)")
    ap.add_argument("--answer-pos-only", action="store_true", help="only apply --answer CE on positive-advantage right rollouts")
    ap.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate")
    ap.add_argument("--warmup", type=int, default=10, help="linear LR warmup steps")
    ap.add_argument("--fall", type=int, default=None, help="linear LR decay steps at end (default: 30% of --steps)")
    ap.add_argument("--floor", type=float, default=0.1, help="final LR factor")
    ap.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="gradient norm clip")
    ap.add_argument("--sft-every", type=int, default=0, help="run an SFT anchor batch every N steps (0 = off)")
    ap.add_argument("--sft-weight", type=float, default=0.5, help="loss weight of SFT anchor batch")
    ap.add_argument("--sft-tokens", type=int, default=8192, help="tokens per SFT anchor batch")
    ap.add_argument("--sft-len", type=int, default=512, help="sequence length per SFT anchor batch")
    ap.add_argument("--sft-p-story", type=float, default=0.45, help="story probability for SFT anchor batches")
    ap.add_argument("--stories", default="", help="optional story corpus JSON/txt for SFT anchor batches")
    ap.add_argument("--eval-every", type=int, default=50, help="held-out greedy validation interval (steps)")
    ap.add_argument("--eval-convs", type=int, default=24, help="held-out validation conversations")
    ap.add_argument("--log-every", type=int, default=10, help="logging interval (steps)")
    ap.add_argument("--swa-from", type=int, default=None, help="start SWA averaging at this step (default: 60% of --steps)")
    ap.add_argument("--swa-every", type=int, default=None, help="SWA snapshot cadence (default: ~10 snapshots)")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True, help="bfloat16 autocast on CUDA")
    ap.add_argument("--gpu-gb", type=float, default=10.0, help="CUDA memory cap in GB (R010)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and a.gpu_gb > 0:
        total_gb = torch.cuda.get_device_properties(0).total_memory / (2 ** 30)
        frac = min(0.95, a.gpu_gb / total_gb)
        torch.cuda.set_per_process_memory_fraction(frac)

    torch.manual_seed(a.seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, weight_map = parse_tasks(a.tasks)
    stop_temp = a.temp if a.stop_temp is None else a.stop_temp
    says_temp = a.temp if a.says_temp is None else a.says_temp
    cap = None if a.rollout_cap <= 0 else int(a.rollout_cap)
    fall = max(1, int(0.3 * a.steps)) if a.fall is None else a.fall
    swa_from = max(1, int(0.6 * a.steps)) if a.swa_from is None else a.swa_from
    swa_every = max(1, (a.steps - swa_from) // 8) if a.swa_every is None else a.swa_every

    model = load(a.resume, device=dev)
    assert a.len % model.c.chunk == 0, f"--len {a.len} must be a multiple of chunk {model.c.chunk}"
    assert a.K >= 2, "--K must be >= 2 for group-relative advantages"
    tok = model.tok
    ref_model = None
    if a.kl > 0.0:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    freeze_msg = ""
    if a.freeze_base:
        n_tr, n_fr = freeze_base_params(model)
        freeze_msg = f" | freeze_base ({n_tr:,} trainable / {n_fr:,} frozen)"

    if a.compile and dev == "cuda":
        model.compile_conv(workers=1, rows=True, coda=False)

    stories = Corpus(a.stories) if (a.sft_every > 0 and a.stories) else None
    cast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.bf16 and dev == "cuda"))

    print(
        f"RLVR (GRPO): resume={a.resume} ({model.n_params():,} base) -> {out} on {dev}{freeze_msg}\n"
        f"  tasks={','.join(names)} | K={a.K} convs={a.convs} (micro={a.micro}) len={a.len} reach={a.reach} cap={cap or model.c.top} epochs={a.epochs} compile={a.compile and dev == 'cuda'}\n"
        f"  temp={a.temp} stop_temp={stop_temp} says_temp={says_temp} top_k={a.top_k} alpha={a.alpha} most={a.most} gated={a.gated} scale={a.scale}\n"
        f"  clip={a.clip_eps} kl={a.kl} (kl_clip={a.kl_clip}) answer={a.answer} lr={a.lr:.1e} steps={a.steps} swa_from={swa_from}/{swa_every}"
        + (f" | sft_every={a.sft_every} w={a.sft_weight}" if a.sft_every > 0 else ""),
        flush=True,
    )

    # Fixed held-out validation set (disjoint seed "rlval")
    val_batches = []
    val_chunk = min(8, a.eval_convs)
    for i in range(0, a.eval_convs, val_chunk):
        n_c = min(val_chunk, a.eval_convs - i)
        val_batches.append(sample_weighted_questions(n_c, f"rlval-{a.seed}-{i}", tok, a.len, model.c.chunk, weight_map, a.reach))

    em0, p0, n0, det0 = eval_greedy(model, val_batches, thr=a.thr, cast=cast)
    print(f"  eval step      0 (base): greedy EM {em0:.2%} ({n0} turns), {p0:.2f} passes/turn | {det0}", flush=True)
    best_em = em0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    swa_sum, swa_n = None, 0
    win = Counter()
    win_tasks = {}
    t_start = time.time()

    for step in range(1, a.steps + 1):
        ramp = min(1.0, step / max(1, a.warmup)) if a.warmup > 0 else 1.0
        lr = a.lr * min(ramp, T.wsd(step, a.steps, fall, a.floor))
        for g in opt.param_groups:
            g["lr"] = lr

        conv, sheets, load_at = sample_weighted_questions(
            a.convs, f"rltrain-{a.seed}-{step}", tok, a.len, model.c.chunk, weight_map, a.reach
        )

        # 1. Parallel teacher-forced rollout (no_grad)
        model.eval()
        tr, st = rollout_tf(
            model, conv, sheets, load_at, K=a.K, temp=a.temp, stop_temp=stop_temp, says_temp=says_temp,
            top_k=a.top_k, thr=a.thr, alpha=a.alpha, most=a.most,
            gated=a.gated, scale=a.scale, soft=a.soft,
            seed=1_000_003 * a.seed + step, cast=cast, cap=cap,
        )

        has_signal = (st["moved"] > 0) or (a.answer > 0.0 and tr.n_good > 0)
        # 2. Frozen reference log-probs (1-shot full batch under no_grad — no micro-batching needed!)
        t_ref0 = time.time()
        if ref_model is not None and has_signal:
            with torch.no_grad(), cast():
                rp, _, _, _ = replay(
                    ref_model, tr, temp=a.temp, stop_temp=stop_temp, says_temp=says_temp,
                    thr=a.thr, top_k=a.top_k, cap=cap,
                )
            tr.ref_per = rp
        ref_s = time.time() - t_ref0

        # 3. Differentiable replay + GRPO updates (with micro-batching in group multiples)
        t_rep0 = time.time()
        model.train()
        pg_sum = kl_sum = ans_sum = clip_sum = gnorm_sum = 0.0
        missed_sum = 0
        sft_val = 0.0
        n_upd = 0
        if has_signal:
            B_tot = tr.idx.shape[0]
            step_rows = max(a.K, a.micro * a.K)
            n_micro = (B_tot + step_rows - 1) // step_rows
            for ep in range(a.epochs):
                opt.zero_grad(set_to_none=True)
                ep0_parts = [] if (ep == 0 and a.epochs > 1) else None
                for s0 in range(0, B_tot, step_rows):
                    sub = tr.slice_rows(range(s0, min(B_tot, s0 + step_rows)))
                    with cast():
                        loss, info = grpo_loss(
                            model, sub, temp=a.temp, stop_temp=stop_temp, says_temp=says_temp, thr=a.thr, top_k=a.top_k,
                            clip_eps=a.clip_eps, kl_beta=a.kl / n_micro, kl_clip=a.kl_clip, answer_weight=a.answer / n_micro,
                            answer_pos_only=a.answer_pos_only, on_policy=(ep == 0), cap=cap,
                        )
                    if ep0_parts is not None:
                        ep0_parts.append(info["per"].double())
                    if loss.requires_grad:
                        loss.backward()
                    pg_sum += info["pg"]
                    kl_sum += info["kl"] / n_micro
                    ans_sum += info["ans"] / n_micro
                    clip_sum += info["clip_frac"] / n_micro
                    missed_sum += info["missed"]
                if ep0_parts is not None:
                    tr.old_per = torch.cat(ep0_parts, dim=0)
                if ep == 0 and a.sft_every > 0 and step % a.sft_every == 0:
                    s_loss, _ = sft_anchor_loss(
                        model, tok, stories, step, a.seed, a.sft_len, a.sft_tokens,
                        a.sft_p_story, model.c.chunk, a.reach, dev, cast,
                    )
                    (a.sft_weight * s_loss).backward()
                    sft_val = float(s_loss.detach().item())
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
                opt.step()
                gnorm_sum += gnorm
                n_upd += 1
        elif a.sft_every > 0 and step % a.sft_every == 0:
            opt.zero_grad(set_to_none=True)
            s_loss, _ = sft_anchor_loss(
                model, tok, stories, step, a.seed, a.sft_len, a.sft_tokens,
                a.sft_p_story, model.c.chunk, a.reach, dev, cast,
            )
            (a.sft_weight * s_loss).backward()
            sft_val = float(s_loss.detach().item())
            gnorm_sum += float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
            opt.step()
            n_upd += 1
        rep_s = time.time() - t_rep0

        # SWA snapshot collection
        if step >= swa_from and ((step - swa_from) % swa_every == 0 or step == a.steps):
            with torch.no_grad():
                if swa_sum is None:
                    swa_sum = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
                else:
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            swa_sum[k].add_(v.detach().cpu().float())
                swa_n += 1

        # Accumulate logging window
        win["steps"] += 1
        win["turns"] += st["turns"]
        win["moved"] += st["moved"]
        win["right"] += st["right"]
        win["rollouts"] += st["rollouts"]
        win["passes"] += st["passes"]
        win["roll_s"] += st["seconds"]
        win["ref_s"] += ref_s
        win["rep_s"] += rep_s
        win["pg"] += pg_sum / max(1, n_upd)
        win["kl"] += kl_sum / max(1, n_upd)
        win["ans"] += ans_sum / max(1, n_upd)
        win["clip"] += clip_sum / max(1, n_upd)
        win["gnorm"] += gnorm_sum / max(1, n_upd)
        win["missed"] += missed_sum
        if sft_val > 0.0:
            win["sft_sum"] += sft_val
            win["sft_n"] += 1
        for k, v in st["pick_counts"].items():
            win[f"d/{k[0]}/{k[1]}"] += v
        for tn, vals in st["per_task"].items():
            pt = win_tasks.setdefault(tn, [0, 0, 0, 0, 0.0])
            for i in range(5):
                pt[i] += vals[i]

        if step % a.log_every == 0 or step == a.steps:
            ns = max(1, win["steps"])
            em = win["right"] / max(1, win["rollouts"])
            mv = win["moved"] / max(1, win["turns"])
            ap_ = win["passes"] / max(1, win["rollouts"])
            diff_str = " ".join(
                f"{k}:{win[f'd/{k}/differ'] / max(1, win[f'd/{k}/drawn']):.0%}"
                for k in ("stop", "says", "point?", "word", "first")
                if win[f"d/{k}/drawn"] > 0
            )
            peak = f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if dev == "cuda" else ""
            sft_str = f" sft {win['sft_sum'] / win['sft_n']:.3f}" if win["sft_n"] else ""
            print(
                f"step {step:4d}/{a.steps}  EM {em:.1%}  moved {mv:.1%}  passes {ap_:.2f}  "
                f"pg {win['pg']/ns:+.4f}  kl {win['kl']/ns:.4f}  ans {win['ans']/ns:.3f}{sft_str}  "
                f"gnorm {win['gnorm']/ns:.2f}  lr {lr:.1e}  "
                f"t={win['roll_s']/ns:.2f}+{win['ref_s']/ns:.2f}+{win['rep_s']/ns:.2f}s{peak}  "
                f"miss={win['missed']}  diff[{diff_str}]",
                flush=True,
            )
            pt_str = "  ".join(
                f"{tn}:{v[0]/max(1,v[1]):.0%}(mv{v[2]/max(1,v[3]):.0%},{v[4]/max(1,v[1]):.1f}p)"
                for tn, v in sorted(win_tasks.items())
            )
            if pt_str:
                print(f"    tasks: {pt_str}", flush=True)
            win.clear()
            win_tasks.clear()

        if step % a.eval_every == 0 or step == a.steps:
            em_v, pv, nv, det_v = eval_greedy(model, val_batches, thr=a.thr, cast=cast)
            print(f"  eval step {step:6d}: greedy EM {em_v:.2%} ({em_v - em0:+.2%} vs base, {nv} turns), {pv:.2f} passes/turn | {det_v}", flush=True)
            T.save(model, out, step=step, tune=True)
            if em_v > best_em:
                best_em = em_v
                (out / "best").mkdir(parents=True, exist_ok=True)
                T.save(model, out / "best", step=step, tune=True)
                print(f"  saved new best greedy EM {em_v:.2%} -> {out / 'best' / 'model.pt'}", flush=True)
            if swa_n:
                T.save_swa(model, swa_sum, swa_n, out / "swa", step=step, tune=True)
                print(f"  saved SWA average of {swa_n} snapshots -> {out / 'swa' / 'model.pt'}", flush=True)
            if dev == "cuda":
                torch.cuda.empty_cache()

    # Final greedy evaluation of SWA checkpoint if saved
    if swa_n:
        swa_model = load(str(out / "swa" / "model.pt"), device=dev)
        em_s, ps, ns, det_s = eval_greedy(swa_model, val_batches, thr=a.thr, cast=cast)
        print(f"  eval SWA ({swa_n} snaps): greedy EM {em_s:.2%} ({em_s - em0:+.2%} vs base, {ns} turns), {ps:.2f} passes/turn | {det_s}", flush=True)
    print(f"Done in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
