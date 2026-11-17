"""Score a checkpoint.

    python evaluate.py runs/v0/model.pt

teacher-forced  the model sees the expert's trace; a turn counts when every token it must produce
                is its top prediction. Fast, and equal to closed-loop success for a turn in isolation.
closed-loop     the model drives the real harness: its own tool calls run, its own text is fed back.
                A turn counts when the answer and the resulting files both match the expert's.
"one loop" and "every loop" override the halt gate; "no overlay" disables the memory overlay.
"/far" rows are recalls whose fact has left the attention window, so only the overlay can carry it.
"lookup" rows need a memory set: "lookup" loads it, "/again" finds it loaded, "/miss" finds no such fact.
"""
import argparse
from collections import Counter

import torch

from slm.data import as_tensor, fixed_convs
from slm.harness import MemFS, Stream, run
from slm.model import load
import slm.tasks as tasks
from slm.tasks import KINDS, TASKS, pack_sheets, task_name, unpack

ONE_LOOP, ALL_LOOPS = 0.0, 1.0  # halt thresholds that always / never fire
NAMES = [t[0] for t in TASKS]
GROUPS = {"logic": NAMES[:NAMES.index("passage")], "english": NAMES[NAMES.index("passage"):NAMES.index("write")],
          "tools": NAMES[NAMES.index("write"):NAMES.index("remember")],
          "memory": ["remember", "recall", "recall_write"], "memory/far": ["recall/far", "recall_write/far"],
          "lookup": ["lookup", "lookup/again", "lookup/miss"]}


@torch.no_grad()
def teacher_forced(model, data, overlay=True, thr=0.5, sweeps=1, chains=False):
    """-> ({task id: [correct turns, turns]}, loop passes per token). sweeps: see SLM.write_set.

    chains: a turn is correct only if the model also says every chain of thought the data has
    for it, whole: each item in its pass, with its own gates, as at inference. An answer can be
    right without its chain. Following the links of a `chain_and` question without checking
    them is right three times in four: `v22` answered 91% of those questions and said 46% of
    their chains, and the half it could not say (a second thing written before the first) it
    said 0.6% of the time after 10,000 steps, because by its answers the task looked learned.
    For a task that thinks, this is the score that tells whether it is. What counts as a chain
    not said: `chain_misses`."""
    dev = next(model.parameters()).device
    conv, sheets, load_at = data
    score, passes, tokens, batch = Counter(), 0, 0, max(1, 32768 // conv.shape[-1])
    for s in range(0, len(conv), batch):
        part = conv[s:s + batch].to(dev).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        sets = model.write_sets(sheets[s:s + batch].to(dev).long(), sweeps)
        said = [] if chains and model.c.feed else None
        aimed = [] if chains and model.c.feed and model.c.point else None
        logits, info = model(idx, overlay=overlay, thr=thr, sets=sets, load_at=load_at[s:s + batch].to(dev).long(), said=said, aimed=aimed)
        passes, tokens = passes + info["passes"].item(), tokens + info["tokens"].item()
        wrong = (logits[:, :-1].argmax(-1) != idx[:, 1:]) & (mask[:, 1:] > 0)
        if said:  # (pass, row, position, slot or end), at the position that says it
            gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in unpack(part))
            wrong |= chain_misses(gold, spot, torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1] if aimed else None)
        key = (torch.arange(len(idx), device=dev)[:, None] * 32768 + turn)[:, 1:]  # one id per (row, turn)
        bad = (torch.bincount(key[wrong], minlength=len(idx) * 32768) > 0).tolist()
        start = (turn[:, 1:] != turn[:, :-1]) & (turn[:, 1:] > 0)
        for k, t in zip(key[start].tolist(), tid[:, 1:][start].tolist()):
            score[t, 0] += not bad[k]
            score[t, 1] += 1
    return score, passes / tokens


def chain_misses(gold, spot, said, aimed=None):
    """Where a model's chain of thought is not the data's. gold (pass, row, position, slot) and
    spot (pass, row, position, 2): what each pass should say and where it should point, -1 for
    nothing; said and aimed: what the model did, in the same shapes. -> (row, position), true for

        an item the data has that the model did not say as it is (every slot, and nothing in
        the slots the item leaves empty),
        a place the data points at that the model did not (both ends),
        a thought said after the chain's end: the chain has run on.

    Until 16 November only the first counted (a review's finding): a chain whose words were right
    and whose places were not, or that ran on, passed. A thought where the data has no chain at
    all is not counted: it costs a pass, and where it misleads, the answer."""
    item = gold[..., 0] >= 0
    miss = (item & ~(said == gold).all(-1)).any(0) | ((said[..., 0] >= 0) & ~item & item[0]).any(0)
    if aimed is not None:
        miss |= ((spot[..., 0] >= 0) & ~(aimed == spot).all(-1)).any(0)
    return miss


@torch.no_grad()
def text_loss(model, data, thr=0.5):
    """Total loss in nats over the tokens the model must produce (for stories, where whole-turn
    exact match means nothing), and how many tokens that was."""
    dev = next(model.parameters()).device
    conv, sheets, load_at = data
    total, count, batch = 0.0, 0, max(1, 32768 // conv.shape[-1])
    for s in range(0, len(conv), batch):
        idx, mask = conv[s:s + batch, :2].to(dev).long().unbind(1)
        logits, _ = model(idx, thr=thr)
        nats = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), idx[:, 1:].flatten(), reduction="none")
        total, count = total + (nats * (mask[:, 1:] > 0).flatten()).sum().item(), count + (mask[:, 1:] > 0).sum().item()
    return total, count


@torch.no_grad()
def closed_loop(model, convs, overlay=True, thr=0.5, carry=False):
    """-> ({task id: [correct turns, turns]}, loop passes per token)

    carry: the files are the model's own from the first turn on. Without it every turn starts
    from the expert's files, so that one slip does not sink the turns after it: a score of
    turns. With it a wrong write stays, and every later turn that reads or lists that file is
    wrong too: a score of conversations as they would go."""
    dev = next(model.parameters()).device
    sets = [{} for _ in convs]  # every entry of every conversation's library, ingested up front
    entries = [(i, head) for i, c in enumerate(convs) for head in c.sheets]
    for s in range(0, len(entries), 256):
        part = entries[s:s + 256]
        sheets = pack_sheets([convs[i].sheets[head] for i, head in part], model.c.chunk, model.tok)
        for (i, head), dM in zip(part, model.write_sets(torch.from_numpy(sheets).to(dev).long()[None])[0]):
            sets[i][head] = dM
    streams, state = [Stream(MemFS(), s, model.tok) for s in sets], model.init_state(len(convs), dev)
    at, scored, score = [0] * len(convs), [0] * len(convs), Counter()

    def on_idle(i, s):
        turns = convs[i].turns
        if scored[i] < at[i]:  # a turn just ended
            t = turns[at[i] - 1]
            score[t.tid, 0] += model.tok.dec(s.answer) == t.answer and s.fs.files == t.fs_after and not s.truncated
            score[t.tid, 1] += 1
            scored[i] = at[i]
        if at[i] < len(turns):
            t = turns[at[i]]
            if not carry or at[i] == 0:
                s.fs.files = dict(t.fs_before)  # the expert's files, so one slip does not sink later turns
            s.user(t.prompt)
            at[i] += 1

    run(model, streams, state, on_idle, overlay, thr)
    return score, (state["passes"] / state["tokens"]).item()


def by_name(score):
    out = Counter()
    for (tid, j), v in score.items():
        out[task_name(tid), j] += v
    return out


def grouped(score):
    """-> {group: fraction of turns correct}, plus "all"."""
    s, out = by_name(score), {}
    for g, names in {**GROUPS, "all": sorted({k[0] for k in s} - {"story"})}.items():
        total = sum(s[n, 1] for n in names)
        out[g] = sum(s[n, 0] for n in names) / total if total else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=256, help="conversations")
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--thr", type=float, default=0.5, help="halt threshold; higher thinks longer")
    ap.add_argument("--seed", default="test")
    ap.add_argument("--split", default="train", choices=("train", "short", "long", "held"),
                    help="the words the questions are asked with (slm.tasks.SPLIT): as in training, every task's short list, "
                         "the long lists, or the words held out of training")
    a = ap.parse_args()
    tasks.SPLIT = a.split
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(a.ckpt, dev)
    convs = fixed_convs(a.n, a.len, model.c.chunk, a.seed, model.tok)
    data = as_tensor(convs, a.len, model.c.chunk)
    cols = {"teacher-forced": teacher_forced(model, data, True, a.thr),
            "tf, one loop": teacher_forced(model, data, True, ONE_LOOP),
            "tf, every loop": teacher_forced(model, data, True, ALL_LOOPS),
            "tf, no overlay": teacher_forced(model, data, False, a.thr),
            "closed-loop": closed_loop(model, convs, True, a.thr),
            "cl, files kept": closed_loop(model, convs, True, a.thr, carry=True),
            "cl, no overlay": closed_loop(model, convs, False, a.thr)}
    named = {c: by_name(s) for c, (s, _) in cols.items()}
    rows = KINDS
    print(f"{'task':18s}" + "".join(f"{c:>16s}" for c in cols) + f"{'turns':>8s}")
    for name in rows:
        n = named["teacher-forced"][name, 1]
        if n:
            print(f"{name:18s}" + "".join(f"{named[c][name, 0] / max(1, named[c][name, 1]):16.1%}" for c in cols) + f"{n:8d}")
    print()
    for g in (*GROUPS, "all"):
        print(f"{g:18s}" + "".join(f"{grouped(s)[g]:16.1%}" for s, _ in cols.values()))
    print(f"{'loops per token':18s}" + "".join(f"{p:16.2f}" for _, p in cols.values()) + f"   (max {model.c.max_loops})")


if __name__ == "__main__":
    main()
