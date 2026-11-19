"""One training step on the card, the code before against runs/diag/code-o1 (18 November, evening): the loss and every
gradient of the same batches from the same weights. runs/diag/o1_checks.py holds the rewrites against the code before
in 64 bits on small models; this is the model as training runs it.

    cd runs/diag/code-lg6 && PYTHONPATH=. python -B ../o1_gpu.py dump FILE     the code before
    cd runs/diag/code-o1  && PYTHONPATH=. python -B ../o1_gpu.py FILE

Batches of 8,192 tokens of the training stream (seed 5), each step taken as train.py takes it:
    first stage    the base model, untrained (seed 0), every token running every pass: two batches of tasks, one of stories
    second stage   a trained model with the read inside a chunk (runs/colab/exp-mxs-lg6-g0), chains of up to 24 steps,
                   half the rows obeying the gate: two batches of tasks that have chains past the eighth pass
Each twice: in 32 bits with nothing compiled, where the two codes should agree to rounding; and in 16-bit autocast with
the compiled pass, as training runs. 16-bit numbers are compared with the code before's 32-bit ones: the rewrites should be
no further from those than the code before's own 16-bit step is. GPU under 6 GB.

With O1_DOUBLE=1 (both commands): the second stage's batches in 64 bits and nothing else, under 8 GB. That is the exact
comparison. In 32 bits a trained model's step can move by more than rounding in either code, because a token whose stop
gate stands at its threshold runs a pass more or less: on 18 November one of the two batches gave a loss of 0.694895
before and 0.694809 now in 32 bits, and 0.694808866147 in both in 64. So the 32-bit bound here is loose (5e-4 of the
loss, 1% of the gradients' length), and the 64-bit one tight."""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import slm.data as D
import slm.model as M
import slm.tasks as tasks
from slm.data import Batches, afar, chunks_used, pointed
from slm.model import SLM, Config, load
from slm.stories import Corpus
from slm.tasks import KINDS, OVERLAY_ONLY, SLOTS, STEPS, TRAIN, unpack
from slm.tok import PAD, Vocab
from train import BASE

R = Path("/home/lucas/agents/slm")
NEW = hasattr(M, "compact_sets")
DEV = "cuda"
DOUBLE = bool(os.environ.get("O1_DOUBLE"))  # the "32-bit" steps in 64 bits instead, and no 16-bit ones: is a difference rounding, or not?


def stream(tok, n_task, n_story, reach=None, far=False):
    ds = Batches(5, 8192, [1024, 2048], 128, tok, Corpus(str(R / "data/mix/mix1-train.txt")), 0.5, TRAIN)
    if reach:
        ds.reach.fill_(reach)
    out, story = [], KINDS.index("story")
    for conv, sheets, load_at in ds:
        is_story = bool((conv[:, 2] == story).any())
        want = n_story if is_story else n_task
        have = sum(o[3] == is_story for o in out)
        if have >= want or (far and not is_story and afar(conv, STEPS + 1) is None) or (not is_story and not (load_at >= 0).any()):
            continue
        out.append((conv, sheets, load_at, is_story))
        if len(out) == n_task + n_story:
            break
    tasks.REACH = STEPS
    return out


def step(model, batch, p_seq, bf16):
    cfg = model.c
    conv, sheets, load_at, _ = batch
    used, rows = chunks_used(sheets, cfg.chunk), pointed(conv)
    far = afar(conv, cfg.max_loops) if cfg.cap > cfg.max_loops else None
    story = KINDS.index("story")
    rest = bool(((conv[:, 2] == story) | (conv[:, 3] == 0)).all())
    kw = {"loads": D.loads(load_at)} if NEW else {}
    conv, sheets, load_at, rows = (t.to(DEV) for t in (conv, sheets, load_at, rows))
    far = None if far is None else far.to(DEV)
    thoughts, points = (t.long() for t in unpack(conv))
    idx, mask, tid = conv[:, 0].long(), conv[:, 1].float(), conv[:, 2]
    hard = torch.where(torch.isin(tid, torch.tensor(OVERLAY_ONLY, device=DEV)), 4.0, 1.0)
    weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
    weight = weight.double() if DOUBLE else weight
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    keep = torch.ones(len(KINDS), device=DEV)
    keep[story] = 0.0
    torch.manual_seed(1)
    calm = torch.rand(tid.shape, device=DEV) >= keep[tid.long()]
    if rest:
        calm = torch.ones_like(calm)
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        loss, _ = model.loss(idx, weight, think, sheets.long(), load_at.long(), p_seq, 0.25, write_cost=0.0, thoughts=thoughts, p_chain=0.0,
                             slot_weight=8.0, sheets_used=used, points=points, point_rows=rows, point_weight=8.0, calm=calm, regret=4.0,
                             rest=rest, far=far, **kw, **({"block": 2048} if DOUBLE else {}))  # in 64 bits: smaller blocks of logits
    loss.backward()
    grads = torch.cat([p.grad.float().flatten() if p.grad is not None else p.new_zeros(p.numel()).float() for p in model.parameters()])
    return loss.item(), grads.cpu(), 0 if far is None else len(far)


def models():
    tok = Vocab((R / "runs/diag/code-next2/slm/words.txt").read_text().split())
    think = dict(max_loops=STEPS + 1, cap=100, slots=SLOTS, feed=True, point=32, ahead=True, nowhere=True)
    torch.manual_seed(0)
    first = SLM(Config(**BASE, small_emb=True, expand=4096, words=len(tok), in_proj=True, head=32, kv_heads=2, mlp=408, **think)).to(DEV)
    first.tok = tok
    second = load(str(R / "runs/colab/exp-mxs-lg6-g0/model.pt"), DEV)
    assert second.c.near
    return (("first stage", first, 1.0, stream(tok, 2, 1)), ("second stage", second, 0.5, stream(second.tok, 2, 0, reach=24, far=True)))


def run():
    torch.cuda.set_per_process_memory_fraction(min(1.0, (8 if DOUBLE else 6) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    out = {}
    for name, model, p_seq, batches in models()[DOUBLE:]:  # in 64 bits the second stage only
        if DOUBLE:
            model.double()
        for bf16 in (False,) if DOUBLE else (False, True):
            model.mem.half, model.mem.fast_crowd, model.mem.fast_near = bf16, True, True
            if bf16:
                model.compile_conv()
            for i, b in enumerate(batches):
                out[name, bf16, i] = (*step(model, b, p_seq, bf16), "stories" if b[3] else "tasks", tuple(b[0].shape[::2]))
                print(f"  {name}, {'16-bit, compiled' if bf16 else '32-bit'}, batch {i} ({out[name, bf16, i][3]}, rows x tokens {out[name, bf16, i][4]}, "
                      f"{out[name, bf16, i][2]} tokens past the eighth pass): loss {out[name, bf16, i][0]:.6f}", flush=True)
    return out


def main():
    if sys.argv[1] == "dump":
        assert not NEW, "dump from the code before"
        torch.save(run(), sys.argv[2])
        return
    assert NEW, "compare from code-o1"
    old, new = torch.load(sys.argv[1]), run()
    rel = lambda a, b: float((a - b).norm() / b.norm())
    bad = []
    for name, bf16, i in sorted(k for k in new if not k[1]):
        (l0, g0, far0, kind, shape), (l1, g1, far1, _, _) = old[name, False, i], new[name, False, i]
        if DOUBLE:
            ok = abs(l1 - l0) <= 1e-9 * abs(l0) and rel(g1, g0) <= 1e-6
            bad += [] if ok else [(name, i)]
            print(f"{'ok ' if ok else 'BAD'} {name}, batch {i} ({kind}, {shape}, {far1} tokens past the eighth pass), 64 bits: loss {l0:.12f} before, {l1:.12f} now; "
                  f"gradients (kept in 32 bits) differ by {rel(g1, g0):.1e} of their length")
            continue
        (lh0, gh0, *_), (lh1, gh1, *_) = old[name, True, i], new[name, True, i]
        exact = abs(l1 - l0) <= 5e-4 * abs(l0) and rel(g1, g0) <= 1e-2 and far0 == far1
        close = abs(lh1 - l0) <= max(2 * abs(lh0 - l0), 2e-3 * abs(l0)) and rel(gh1, g0) <= max(1.5 * rel(gh0, g0), 0.02)
        bad += [] if exact and close else [(name, i, exact, close)]
        print(f"{'ok ' if exact and close else 'BAD'} {name}, batch {i} ({kind}, {shape}, {far1} tokens past the eighth pass)\n"
              f"      32 bits: loss {l0:.6f} before, {l1:.6f} now; gradients differ by {rel(g1, g0):.1e} of their length\n"
              f"      16 bits, compiled, against the 32-bit step before: loss {lh0:.6f} before, {lh1:.6f} now; "
              f"gradients off by {rel(gh0, g0):.1e} before, {rel(gh1, g0):.1e} now")
    print("ALL OK" if not bad else f"FAILED: {bad}")


if __name__ == "__main__":
    main()
