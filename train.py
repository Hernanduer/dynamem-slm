"""Train the model on freshly generated conversations.

    python train.py --out runs/v23                                   # a new model, the whole recipe
    python train.py --out runs/v23 --stop-at 12000                   # ... its first 12,000 steps
    python train.py --out runs/v23 --resume runs/v23/model.pt --start-step 12000     # ... carried on
    python train.py --out runs/x --resume runs/v23/model.pt --steps 2000 --lr 3e-4 --warmup 100   # a fine-tune

With no options a run is the recipe of 17 November: the word list and the stories of this
folder, 36,000 steps, the task mix of `slm.tasks` with its standing boosts, adapted after
every evaluation. What a model is made of (how it thinks, points and reads words) is not an
option: a new model gets all of it, and a checkpoint from before gets the parts it lacks,
starting at nothing.
"""
import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate import ALL_LOOPS, ONE_LOOP, grouped, teacher_forced, text_loss
from slm.data import as_tensor, chunks_used, fixed_convs, fixed_stories, loader, pointed
from slm.model import SLM, Config, grow, load, save
from slm.stories import Corpus
import slm.tasks as tasks
from slm.tasks import BOOST, KINDS, OVERLAY_ONLY, SLOTS, STEPS, TASKS, unpack
from slm.tok import PAD, Vocab


def remix(score, before=None, lo=0.3, hi=5.0):
    """How to shift the task mix after an evaluation. -> (each task's error rate, each task's
    weight multiplier): its error over the mean error of the standard mix, within [lo, hi].

    Tasks the model has are shown a third as often and the ones it gets wrong up to five times
    as often, which is where the examples do something. While everything is still wrong the
    multipliers are all near one. `before`: the error rates from the last evaluation; the new
    ones are averaged with them, because a small task has only a hundred held-out turns."""
    right, n = torch.zeros(len(TASKS), dtype=torch.float64), torch.zeros(len(TASKS), dtype=torch.float64)
    names = [t[0] for t in TASKS]
    for (kind, col), count in score.items():
        if KINDS[kind].split("/")[0] in names:  # "recall/far" counts under "recall"
            (n if col else right)[names.index(KINDS[kind].split("/")[0])] += count
    errors = 1 - right / n.clamp(min=1)
    if before is not None:
        errors = (errors + before) / 2
    weight = torch.tensor([float(t[2]) for t in TASKS], dtype=torch.float64)
    mean = (errors * weight).sum() / weight.sum()
    return errors, ((errors + 0.01) / (mean + 0.01)).clamp(lo, hi)


HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/v0")
    ap.add_argument("--steps", type=int, default=36000)
    ap.add_argument("--batch-tokens", type=int, default=24576, help="tokens per batch")
    ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096],
                    help="conversation lengths in tokens, one drawn per batch; multiples of the chunk size")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ctx-weight", type=float, default=0.1, help="loss weight on tokens the model only reads")
    ap.add_argument("--far-weight", type=float, default=4.0, help="loss weight on answers only the overlay can supply")
    ap.add_argument("--p-seq", type=float, default=0.5,
                    help="share of sequences in which every token runs every loop, by the end of training (it starts at 1)")
    ap.add_argument("--p-think", type=float, default=0.25,
                    help="in the other sequences, share of thinking positions that run every loop anyway")
    ap.add_argument("--halt-regret", type=float, default=4.0,
                    help="the stop gate's loss counts a stop that costs by 1 + this * the weighted nats it costs, and a position by its loss weight (0 = every explored position alike)")
    ap.add_argument("--p-chain", type=float, default=0.0,
                    help="share of the positions with a chain of thought that run every pass whatever the gate says, on top of the above")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", help="checkpoint to continue from (weights, and its vocabulary if it has one)")
    ap.add_argument("--start-step", type=int, default=0,
                    help="with --resume: the checkpoint's step, to carry on that run (its learning-rate schedule and curriculum) rather than start a new one")
    ap.add_argument("--stop-at", type=int, default=0, help="stop after this step, with the schedule still laid out for --steps")
    ap.add_argument("--expand", type=int, help="size of the overlay's expanded key space (0 = off). Default: 4096 for a new model, a checkpoint's own")
    ap.add_argument("--words", default=str(HERE / "slm" / "words.txt"),
                    help="word list for a new model, one word per line (default: slm/words.txt); '' = the model reads bytes only")
    ap.add_argument("--head", type=int, default=32, help="new model: width of an attention head (a multiple of 8 keeps 16-bit attention fast)")
    ap.add_argument("--kv-heads", type=int, default=0,
                    help="new model: heads of keys and values shared by the 6 query heads (2 or 3; 0 = one each). 2 saves 129,024 base weights")
    ap.add_argument("--mlp", type=int, default=504, help="new model: width of the MLPs")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                    help="train in 16-bit floats on a GPU (weights stay 32-bit), the memory's products and top-k included")
    ap.add_argument("--explore", nargs="*", default=["story=0"], metavar="TASK=SHARE",
                    help="share of the forced passes (--p-seq, --p-think) a task's tokens keep: 1 = all, 0 = they always obey the stop "
                         "gate, in training as in use. Default story=0: story text stops after 1.08 passes a token, and forcing every "
                         "pass on it bought 1%% for most of a story batch's time. Give the option with no value to force every task alike")
    ap.add_argument("--grow", metavar="WORDS", help="with --resume: add the words of this list that the model does not have to its vocabulary "
                    "(the table is memory, not base weights; old words keep their tokens)")
    ap.add_argument("--boost", nargs="*", default=[], metavar="TASK=WEIGHT",
                    help="train on more of some tasks than the standard mix, e.g. chain=24, on top of the standing boosts "
                         "(slm.tasks.BOOST; name one of those to change it); evaluation keeps the standard mix")
    ap.add_argument("--adapt", action=argparse.BooleanOptionalAction, default=True,
                    help="after each evaluation, move the task mix towards the tasks the model still gets wrong")
    ap.add_argument("--adapt-by", choices=("chains", "answers"), default="chains",
                    help="with --adapt: what counts as getting a turn wrong. `chains` (the default from 16 November, night): a wrong answer, or a "
                         "chain of thought the data has for the turn that the model does not say whole. `answers`: the answer alone, as before: "
                         "a task whose answers can be had without its chain then looks learned and gets a third of its share")
    ap.add_argument("--adapt-max", type=float, default=5.0,
                    help="with --adapt: the most a task's weight is multiplied by. A skill that needs two things learned at once does not start at a few turns in a hundred")
    ap.add_argument("--stories", default=str(HERE / "data" / "tinystories" / "TinyStoriesV2-GPT4-train.txt"),
                    help="text corpus of stories to train on next to the tasks (default: data/tinystories/TinyStoriesV2-GPT4-train.txt); '' = the tasks alone")
    ap.add_argument("--stories-eval", help="held-out stories (default: the corpus path with 'train' replaced by 'valid')")
    ap.add_argument("--p-story", type=float, default=0.5, help="share of batches that hold stories")
    ap.add_argument("--lean", action="store_true", help="does nothing now: the loss never keeps its logits (older run scripts pass it)")
    ap.add_argument("--compile", nargs="?", const="pass", default="pass", choices=("pass", "whole", "off"),
                    help="what torch.compile compiles on a GPU. `pass` (the default): one loop pass's blocks, about 50 s of compiling (15 s once "
                         "cached) for about a seventh more tokens a second. `whole`: the whole conversation pass, about ten minutes for a quarter more")
    ap.add_argument("--no-compile", dest="compile", action="store_const", const="off", help="compile nothing (on a CPU nothing is compiled anyway)")
    ap.add_argument("--gpu-gb", type=float, default=11.0,
                    help="most GPU memory the run may hold; past the card's own memory training slows more than tenfold")
    ap.add_argument("--no-feed", action="store_true", help="the loop does not read back the thoughts its passes say")
    ap.add_argument("--slot-weight", type=float, default=8.0, help="loss weight of a thought token in a slot after the first")
    ap.add_argument("--point", type=int, default=32,
                    help="width of the key a pass points with at a step that stands in the prompt; 0 = passes do not point")
    ap.add_argument("--point-weight", type=float, default=8.0, help="loss weight of the place a pass points at, and of the gate that says it points")
    ap.add_argument("--write-cost", type=float, default=0.0,
                    help="loss per unit of mean write gate; makes the model store only what later turns need")
    a = ap.parse_args()

    assert not a.start_step or a.resume, "--start-step continues a checkpoint: give --resume"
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
    tok = old.tok if old else Vocab(Path(a.words).read_text().split()) if a.words else Vocab()
    point = 0 if a.no_feed else a.point
    # How the data lays out a chain of thought. A pointer's keys hold what follows a place, and it has a place for "nowhere".
    think = dict(max_loops=STEPS + 1, slots=SLOTS, feed=not a.no_feed, point=point, ahead=bool(point), nowhere=bool(point))
    cfg = (replace(old.c, expand=old.c.expand if a.expand is None else a.expand, **think) if old else
           Config(expand=4096 if a.expand is None else a.expand, words=len(tok), in_proj=bool(len(tok)), head=a.head, kv_heads=a.kv_heads, mlp=a.mlp, **think))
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
        model.load_state_dict({k: state[k] if k in state and state[k].shape == v.shape else v for k, v in fresh.items()})
    model.mem.half = a.bf16
    if a.compile != "off" and dev == "cuda":
        model.compile_conv(whole=a.compile == "whole")
    assert model.n_params() <= 1_100_000, model.n_params()  # the target is about a million, not a hard cap
    print(f"{model.n_params():,} base weights, {len(tok):,} word tokens, on {dev}")

    decay = [p for name, p in model.named_parameters() if p.ndim >= 2 and name != "vocab"]
    rest = [p for name, p in model.named_parameters() if p.ndim < 2 or name == "vocab"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev == "cuda")
    held_out = as_tensor(fixed_convs(262144 // max(a.lens), max(a.lens), cfg.chunk, tok=tok), max(a.lens), cfg.chunk)
    unseen = None  # the same kind of questions asked with the words no training turn draws: rules learned, or words?
    if len(tok):
        tasks.SPLIT = "held"
        unseen = as_tensor(fixed_convs(65536 // max(a.lens), max(a.lens), cfg.chunk, "unseen", tok), max(a.lens), cfg.chunk)
        tasks.SPLIT = "train"  # before any loader starts: the training stream never draws them
    overlay_only = torch.tensor(OVERLAY_ONLY, device=dev)
    assert not a.stories or Path(a.stories).exists(), f"no stories at {a.stories}: give --stories PATH, or --stories '' to train on the tasks alone"
    stories = Corpus(a.stories) if a.stories else None
    if stories:
        held_stories, story_chars = fixed_stories(Corpus(a.stories_eval or a.stories.replace("train", "valid")), 256, 512, cfg.chunk, tok)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last = a.stop_at or a.steps
    kept = Path(a.resume).with_name("optim.pt") if a.start_step else None  # the optimizer's running averages, if that run saved them
    restored = bool(kept and kept.exists() and torch.load(kept, map_location="cpu")["step"] == a.start_step)
    if restored:
        opt.load_state_dict(torch.load(kept, map_location=dev)["opt"])

    t0, seen, lap = time.time(), 0, (time.time(), 0)
    boost = {**BOOST, **{name: int(weight) for name, weight in (item.split("=") for item in a.boost)}}
    keep = torch.ones(len(KINDS), device=dev)  # per task: the share of its forced passes it keeps
    for name, share in (item.split("=") for item in a.explore):
        keep[KINDS.index(name)] = float(share)
    unforced = [KINDS.index("story")] if keep[KINDS.index("story")] == 0 else []  # whole batches are of this kind: see `rest` below
    batches = loader(a.seed + a.start_step, a.batch_tokens, a.lens, cfg.chunk, tok, a.workers, stories, a.p_story, boost)
    mix, errors = batches.dataset.mix.clone(), None  # the mix the run was given, and each task's error rate so far
    if a.adapt and old:  # a trained model's mix is set before the first step, not at the first evaluation
        model.eval()
        errors, times = remix(teacher_forced(model, held_out, chains=a.adapt_by == "chains")[0], hi=a.adapt_max)
        model.train()
        batches.dataset.mix.copy_(mix * times)
    for step, (conv, sheets, load_at) in enumerate(batches, a.start_step + 1):
        used, rows = chunks_used(sheets, cfg.chunk), pointed(conv)  # read while the batch is on the CPU; the copies below are queued, not waited for
        rest = bool(unforced) and bool(((conv[:, 2] == unforced[0]) | (conv[:, 3] == 0)).all())  # a batch of stories, none forced (turn 0: <bos>, padding)
        conv, sheets, load_at, rows = (t.to(dev, non_blocking=True) for t in (conv, sheets, load_at, rows))
        thoughts, points = (t.long() for t in unpack(conv))
        idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
        hard = torch.where(torch.isin(tid, overlay_only), a.far_weight, 1.0)
        weight = (mask * hard + a.ctx_weight * (1 - mask)) * (idx != PAD)
        think = F.pad(mask[:, 1:], (0, 1)) > 0  # positions whose next token the model must produce
        calm = torch.rand(tid.shape, device=dev) >= keep[tid.long()] if a.explore else None  # these obey the gate whatever is drawn
        if rest:  # and so does the <bos> that starts each row of such a batch: one forced token would keep every pass running
            calm = torch.ones_like(calm)
        # A run carried on without its optimizer state eases back in over 50 steps.
        ramp = 1.0 if restored else (step - a.start_step) / (50 if a.start_step else a.warmup)
        lr = a.lr * min(ramp, 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, step / a.steps))))
        for group in opt.param_groups:
            group["lr"] = lr
        # Curriculum, for a fresh model: every token loops for the first 40% of training, so the
        # loop learns to be useful; then sequences that obey the halt gate are phased in until 70%.
        fresh = not a.resume or a.start_step  # a run carried on keeps its curriculum; a new run on old weights has none
        p_seq = 1 - (1 - a.p_seq) * min(1.0, max(0.0, (step / a.steps - 0.4) / 0.3)) if fresh else a.p_seq
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev == "cuda"):
            loss, stats = model.loss(idx, weight, think, sheets.long(), load_at.long(), p_seq, a.p_think,
                                     write_cost=a.write_cost, thoughts=thoughts, p_chain=a.p_chain, slot_weight=a.slot_weight, sheets_used=used,
                                     points=points if cfg.point else None, point_rows=rows, point_weight=a.point_weight, calm=calm,
                                     regret=a.halt_regret, rest=rest)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += idx.numel()

        if step % 100 == 0:
            if dev == "cuda":
                torch.cuda.empty_cache()  # batches differ in shape; unused blocks would otherwise pile up
            now = time.time()  # the statistics are tensors: reading them here is the print's wait, not every step's
            print(f"step {step:6d}  loss {stats['tok']:.4f}  halt {stats['halt']:.3f}  says {stats['says']:.4f}  write {stats['write']:.2f}  lr {lr:.1e}  p_seq {p_seq:.2f}  "
                  f"{seen / (now - t0) / 1e3:.0f}k tok/s, {(seen - lap[1]) / (now - lap[0]) / 1e3:.0f}k over the last 100"
                  + (f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else ""), flush=True)
            lap = (now, seen)
        if step % a.eval_every == 0 or step == last:
            model.eval()
            score, loops = teacher_forced(model, held_out)
            blind = grouped(teacher_forced(model, held_out, overlay=False)[0])
            one, full = (grouped(teacher_forced(model, held_out, thr=t)[0]) for t in (ONE_LOOP, ALL_LOOPS))
            strict = teacher_forced(model, held_out, chains=True)[0] if a.adapt and a.adapt_by == "chains" else score  # what the mix goes by
            new = grouped(teacher_forced(model, unseen)[0]) if unseen else None
            if stories:
                nats, n = text_loss(model, held_stories)
                print(f"  eval stories: {nats / n:.3f} nats/token, {nats / story_chars / math.log(2):.3f} bits/character", flush=True)
            model.train()
            print("  eval turns correct: " + "  ".join(f"{k} {v:.1%}" for k, v in grouped(score).items())
                  + f"  | loops/token {loops:.2f}  | far, no overlay {blind['memory/far']:.1%}\n"
                  + f"       logic/all with one loop {one['logic']:.1%}/{one['all']:.1%}, with every loop {full['logic']:.1%}/{full['all']:.1%}"
                  + (f", with held-out words {new['logic']:.1%}/{new['all']:.1%}" if new else ""), flush=True)
            if a.adapt:
                errors, times = remix(strict, errors, hi=a.adapt_max)
                batches.dataset.mix.copy_(mix * times)  # the workers read it from shared memory
                print("  mix: " + "  ".join(f"{TASKS[i][0]} x{times[i]:.1f}" for i in times.argsort(descending=True)[:8].tolist())
                      + f"  | {int((times < 0.5).sum())} tasks under x0.5", flush=True)
            save(model, out, step=step)
            torch.save({"step": step, "opt": opt.state_dict()}, out / "optim.pt")  # lets --start-step carry on exactly
            if dev == "cuda":
                torch.cuda.empty_cache()  # evaluation's batch shapes would otherwise stay reserved
                torch.cuda.reset_peak_memory_stats()  # the peak printed with each step is training's
            lap = (time.time(), seen)
        if step >= last:
            break


if __name__ == "__main__":
    main()
