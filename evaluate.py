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
import math
import re

import torch

from slm.data import as_tensor, chunks_used, fixed_convs, fixed_convs_mix, loads as data_loads
from slm.harness import MemFS, Stream, run
from slm.memory import compact_sets
from slm.model import load
import slm.tasks as tasks
from slm.tasks import KINDS, TASKS, TRAIN, V2_NAMES, boosted, pack_sheets, task_name, unpack
from slm.tok import APPEND, END, EOT, OPS, PAD, RES, THINK, WRITE

ONE_LOOP, ALL_LOOPS = 0.0, 1.0  # halt thresholds that always / never fire
NAMES = [t[0] for t in TASKS]
_TOOL_ACK_NAMES = frozenset({"write", "append", "copy", "xform", "sum", "cond", "concat", "evalto", "recall_write"})
_TOOL_ACK_TIDS = frozenset(i for i, k in enumerate(KINDS) if k.split("/")[0] in _TOOL_ACK_NAMES)
GROUPS = {"logic": NAMES[:NAMES.index("passage")], "english": NAMES[NAMES.index("passage"):NAMES.index("write")],
          "tools": NAMES[NAMES.index("write"):NAMES.index("remember")],
          "memory": ["remember", "recall", "recall_write"], "memory/far": ["recall/far", "recall_write/far"],
          "lookup": ["lookup", "lookup/again", "lookup/miss"]}
V2_GROUPS = {
    "tier4": ["div", "word_math", "mem_math", "rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick"],
    "cot_v2": list(V2_NAMES),
}


@torch.no_grad()
def teacher_forced(model, data, overlay=True, thr=0.5, sweeps=1, chains=False, after_think=False):
    """-> ({task id: [correct turns, turns]}, loop passes per token). sweeps: see SLM.write_set.

    chains: a turn is correct only if the model also says every chain of thought the data has
    for it, whole: each item in its pass, with its own gates, as at inference. An answer can be
    right without its chain. Following the links of a `chain_and` question without checking
    them is right three times in four: `v22` answered 91% of those questions and said 46% of
    their chains, and the half it could not say (a second thing written before the first) it
    said 0.6% of the time after 10,000 steps, because by its answers the task looked learned.
    For a task that thinks, this is the score that tells whether it is. What counts as a chain
    not said: `chain_misses`.
    after_think: for turns containing `<think>...<end>`, ignore token misses inside `<think>...<end>`
    and grade only the final answer tokens after `<end>` (and any non-think turns normally)."""
    return teacher_forced_many(model, data, [dict(overlay=overlay, thr=thr, chains=chains, after_think=after_think)], sweeps)[0]


def _think_span_mask(idx, turn):
    """Boolean (B, T-1) mask: True at positions predicting tokens inside `<think>...<end>` (inclusive)."""
    out = torch.zeros((idx.shape[0], idx.shape[1] - 1), dtype=torch.bool, device=idx.device)
    if not (idx == THINK).any():
        return out
    idx_cpu = idx.cpu().tolist()
    turn_cpu = turn.cpu().tolist()
    tm = [[False] * (idx.shape[1] - 1) for _ in range(len(idx_cpu))]
    for bi, (row, trow) in enumerate(zip(idx_cpu, turn_cpu)):
        in_th = False
        prev_tr = -1
        for j in range(1, len(row)):
            if trow[j] != prev_tr:
                in_th = False
                prev_tr = trow[j]
            tok_j = row[j]
            if tok_j == THINK:
                in_th = True
                tm[bi][j - 1] = True
            elif in_th:
                tm[bi][j - 1] = True
                if tok_j == END:
                    in_th = False
    return torch.tensor(tm, dtype=torch.bool, device=idx.device)


def _ack_tail_mask(idx, turn, tid):
    """Boolean (B, T-1) mask: True at positions predicting the stochastic closing ack phrase
    after `<write|append>...<end><res>...<end>` on file-writing tool tasks (`_TOOL_ACK_NAMES`).
    Every deterministic tool call token (`<read>`, `<write>`, `<append>`, args, contents, latent chains)
    remains strictly graded; non-writing `sum` turns (last op is `<read>`) are left untouched."""
    out = torch.zeros((idx.shape[0], idx.shape[1] - 1), dtype=torch.bool, device=idx.device)
    if not _TOOL_ACK_TIDS:
        return out
    idx_cpu = idx.cpu().tolist()
    turn_cpu = turn.cpu().tolist()
    tid_cpu = tid.cpu().tolist()
    am = [[False] * (idx.shape[1] - 1) for _ in range(len(idx_cpu))]
    any_hit = False
    for bi, (row, trow, idrow) in enumerate(zip(idx_cpu, turn_cpu, tid_cpu)):
        T = len(row)
        j = 1
        while j < T:
            tr = trow[j]
            if tr <= 0 or idrow[j] not in _TOOL_ACK_TIDS:
                j += 1
                continue
            # Scan contiguous span of this turn
            t_start = j
            while j < T and trow[j] == tr:
                j += 1
            t_end = j
            # Find the last tool op inside [t_start, t_end); only mask if it is WRITE or APPEND
            last_op = -1
            last_op_pos = -1
            for p in range(t_start, t_end):
                tok_p = row[p]
                if tok_p in OPS:
                    last_op = tok_p
                    last_op_pos = p
            if last_op not in (WRITE, APPEND):
                continue
            # Find the RES ... END response following that final WRITE/APPEND
            res_end = -1
            p = last_op_pos + 1
            while p < t_end and row[p] != RES:
                p += 1
            if p < t_end and row[p] == RES:
                p += 1
                while p < t_end and row[p] != END:
                    p += 1
                if p < t_end and row[p] == END:
                    res_end = p
            if res_end >= 0:
                # Positions predicting tokens strictly after res_end up through EOT are the stochastic ack
                for p in range(res_end + 1, t_end):
                    am[bi][p - 1] = True
                    any_hit = True
                    if row[p] == EOT:
                        break
    return torch.tensor(am, dtype=torch.bool, device=idx.device) if any_hit else out


@torch.no_grad()
def teacher_forced_many(model, data, columns, sweeps=1, mask_acks=True):
    """`teacher_forced` for several settings at once, columns: [{overlay, thr, chains, after_think}, ...] -> [(score, passes per token), ...]
    in their order. A batch's memory sets are written once for all the columns that read them (a column without the overlay
    reads none), and the columns that differ in `chains` / `after_think` alone are scored from one pass: collecting what a pass says does not
    change it. The same numbers as `teacher_forced` column by column (19 November, build/es1: a review's S3 and T11)."""
    dev = next(model.parameters()).device
    conv, sheets, load_at = data
    columns = [dict(dict(overlay=True, thr=0.5, chains=False, after_think=False), **col) for col in columns]
    runs = list(dict.fromkeys((col["overlay"], col["thr"]) for col in columns))  # the passes to make, each scores its columns
    score = [Counter() for _ in columns]
    passes = [torch.zeros((), dtype=torch.long, device=dev) for _ in columns]
    tokens = [torch.zeros((), dtype=torch.long, device=dev) for _ in columns]
    need_think_mask = any(col["after_think"] for col in columns)
    need_overlay = any(overlay for overlay, _ in runs)
    batch = max(1, 32768 // conv.shape[-1])
    for s in range(0, len(conv), batch):
        part_cpu = conv[s:s + batch]
        idx_cpu, _, tid_cpu, turn_cpu = part_cpu[:, :4].unbind(1)
        th_mask = _think_span_mask(idx_cpu, turn_cpu).to(dev, non_blocking=True) if need_think_mask else None
        ack_mask = _ack_tail_mask(idx_cpu, turn_cpu, tid_cpu).to(dev, non_blocking=True) if mask_acks else None
        key_cpu = (torch.arange(len(idx_cpu), dtype=torch.long)[:, None] * 32768 + turn_cpu.long())[:, 1:]
        start_cpu = (turn_cpu[:, 1:] != turn_cpu[:, :-1]) & (turn_cpu[:, 1:] > 0)
        turns = list(zip(key_cpu[start_cpu].tolist(), tid_cpu[:, 1:][start_cpu].tolist()))
        part = part_cpu.to(dev, non_blocking=True).long()
        idx, mask, tid, turn = part[:, :4].unbind(1)
        key = (torch.arange(len(idx), device=dev)[:, None] * 32768 + turn)[:, 1:]  # one id per (row, turn)
        la_cpu = load_at[s:s + batch]
        la_dev = la_cpu.to(dev, non_blocking=True).long()
        if need_overlay:
            sh_cpu = sheets[s:s + batch]
            ld = data_loads(la_cpu)
            if len(ld):
                used = chunks_used(sh_cpu, model.c.chunk)
                sets = compact_sets(model, sh_cpu.to(dev, non_blocking=True).long(), la_dev, None, used, ld, sweeps=sweeps)
            else:
                sets = None
        else:
            sets = None
        for overlay, thr in runs:
            mine = [k for k, col in enumerate(columns) if (col["overlay"], col["thr"]) == (overlay, thr)]
            chains = any(columns[k]["chains"] for k in mine)
            said = [] if chains and model.c.feed else None
            aimed = [] if chains and model.c.feed and model.c.point else None
            at, blocks, info = spoken(model, idx, mask, overlay=overlay, thr=thr, sets=sets if overlay else None, load_at=la_dev,
                                      said=said, aimed=aimed)
            got = torch.cat([b.argmax(-1) for b in blocks]) if len(at) else at.new_zeros(0)
            wrong = torch.zeros_like(mask[:, 1:], dtype=torch.bool).index_put((at[:, 0], at[:, 1]), got != idx[at[:, 0], at[:, 1] + 1])
            missed = None
            if said:  # (pass, row, position, slot or end), at the position that says it
                gold, spot = (t[..., 1:].permute(1, 0, 3, 2) for t in unpack(part))
                did = [torch.stack(said)[:, :, :-1], torch.stack(aimed)[:, :, :-1] if aimed else None]
                n = max(len(gold), len(did[0]))  # a model with a cap above its max_loops says as many passes of thoughts as its tokens ran, the data as many as its longest chain has
                even = lambda t: None if t is None else torch.cat((t, t.new_full((n - len(t), *t.shape[1:]), -1)))
                missed = wrong | chain_misses(even(gold), even(spot), *map(even, did))
            for k in mine:
                passes[k] = passes[k] + info["passes"]
                tokens[k] = tokens[k] + info["tokens"]
                w = missed if columns[k]["chains"] and missed is not None else wrong
                if ack_mask is not None:
                    w = w & ~ack_mask
                if columns[k]["after_think"] and th_mask is not None:
                    w = w & ~th_mask
                bad = (torch.bincount(key[w], minlength=len(idx) * 32768) > 0).tolist()
                for key_, t in turns:
                    score[k][t, 0] += not bad[key_]
                    score[k][t, 1] += 1
    return [(score[k], passes[k].item() / tokens[k].item()) for k in range(len(columns))]


def chain_misses(gold, spot, said, aimed=None):
    """Where a model's chain of thought is not the data's. gold (pass, row, position, slot) and
    spot (pass, row, position, 2): what each pass should say and where it should point, -1 for
    nothing; said and aimed: what the model did, in the same shapes. -> (row, position), true for

        an item the data has that the model did not say as it is (every slot, and nothing in
        the slots the item leaves empty),
        a place the data points at that the model did not (both ends),
        a thought said after the chain's end: the chain has run on.

    The last step of a chain may be left unsaid (18 November, on the user's word). A sum's last
    pass says the top column's digit and the answer follows a pass later; the trained gate
    stops a pass earlier, at the pass that can already answer, and the answer is right (`add`
    and `mul`: every answer, with every step but the last said as the data has it). Counted as
    chains not said, `add`, `sub`, `mul` and `sum` were at 0% by this score in every run, and
    the adapting mix, which goes by it, held four tasks the model has at five times their
    weight: about a quarter of all turns, while `bigger` did not form. With the last step
    free, from scratch: `bigger` 52% -> 98%, the sums at 82-100% on about half the turns, the
    total level (`exp-long2-ref-g0` against `exp-long1-ref-g0`). What IS said has to be the
    data's chain still, step for step; a last step said wrong is a miss; and a chain may not
    run on.

    Until 16 November only the first counted (a review's finding): a chain whose words were right
    and whose places were not, or that ran on, passed. A thought where the data has no chain at
    all is not counted: it costs a pass, and where it misleads, the answer."""
    item = gold[..., 0] >= 0
    last = item & ~torch.cat((item[1:], torch.zeros_like(item[:1])))  # the last pass of each chain
    free = last & (said[..., 0] < 0)                                   # ... where the model said nothing
    miss = (item & ~free & ~(said == gold).all(-1)).any(0) | ((said[..., 0] >= 0) & ~item & item[0]).any(0)
    if aimed is not None:
        miss |= ((spot[..., 0] >= 0) & ~free & ~(aimed == spot).all(-1)).any(0)
    return miss


def spoken(model, idx, mask, block=8192, **kw):
    """What a model says where it must produce a token, without the logits of the positions it only reads.
    -> (the positions (K, 2) whose NEXT token is to be produced, the logits there (K, V) a block at a time as a generator,
    what `forward` reports). Whole logits are (B, T, V) in 32 bits, 1.1 GB for a batch of 32,768 tokens and 8,464 words, and
    as much again for whatever is taken of them, on a CPU that scores beside other work; the positions to produce are
    a sixth of a batch of tasks. (18 November: a review, docs/reviews/2026-11-18-model-performance-opus.md, C6.)"""
    T, C = idx.shape[1], model.c.chunk
    rem = T % C
    if rem and kw.get("thoughts") is None and kw.get("points") is None:
        idx_in = torch.nn.functional.pad(idx, (0, C - rem), value=PAD)
        states, info = model(idx_in, head=False, **kw)
        states = states[:, :T]
    else:
        states, info = model(idx, head=False, **kw)
    at = (mask[:, 1:] > 0).nonzero()
    ob = info.get("out_bias")
    blocks = (torch.nn.functional.linear(states[b, t], info["table"], ob) for b, t in zip(at[:, 0].split(block), at[:, 1].split(block)))
    return at, blocks, info


@torch.no_grad()
def text_loss(model, data, thr=0.5):
    """Total loss in nats over the tokens the model must produce (for stories, where whole-turn
    exact match means nothing), and how many tokens that was."""
    dev = next(model.parameters()).device
    conv, sheets, load_at = data
    total, count, batch = 0.0, 0, max(1, 32768 // max(conv.shape[-1], model.c.chunk))
    for s in range(0, len(conv), batch):
        idx, mask = conv[s:s + batch, :2].to(dev).long().unbind(1)
        at, blocks, _ = spoken(model, idx, mask, thr=thr)
        want = idx[at[:, 0], at[:, 1] + 1].split(8192)
        total, count = total + sum(torch.nn.functional.cross_entropy(b, w, reduction="sum").item() for b, w in zip(blocks, want)), count + len(at)
    return total, count


_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_NEG_RE = re.compile(r"\b(?:not|no|neither|nor|never)\b", re.I)


def _word_math_ok(pred, gold):
    """Verify closed-loop `word_math` answer against pre-`<think>` equation gold (`84 + 2 = 86` or
    `13 - 7 = 6, 6 + 3 = 9`). Accepts exact legacy equation OR concise `<think>` final answer
    (`86`, `86.`, `86 bulbs.`, `Dennis has 86 bulbs.`, `There are 86 bulbs.`) containing strictly
    the single matching final number and no negation."""
    p, g = pred.strip(), gold.strip()
    if not p:
        return False
    if p == g or re.sub(r"\s+", "", p) == re.sub(r"\s+", "", g):
        return True
    if "=" in p or "=" not in g or _NEG_RE.search(p):
        return False
    target = g.rsplit("=", 1)[-1].strip()
    if not re.fullmatch(r"-?\d+", target) or len(p.split()) > 12:
        return False
    nums = _NUM_RE.findall(p)
    return len(nums) == 1 and nums[0] == target


def _mem_math_ok(pred, gold):
    """Verify closed-loop `mem_math` answer against pre-`<think>` gold (`a + b = c`, `a < b, yes`,
    or `a > b, word`). Accepts exact legacy string OR concise `<think>` final answer (`c`, `c.`,
    `yes`, `no`, `word`, `word.`)."""
    p, g = pred.strip(), gold.strip()
    if not p:
        return False
    if p == g or re.sub(r"\s+", "", p) == re.sub(r"\s+", "", g):
        return True
    p_core = p.rstrip(".").strip()
    if "=" in g:
        target = g.rsplit("=", 1)[-1].strip()
        return p_core == target
    if ", " in g:
        target = g.rsplit(", ", 1)[-1].strip()
        return p_core.lower() == target.lower()
    return False


@torch.no_grad()
def closed_loop(model, convs, overlay=True, thr=0.5, carry=False, sets=None, each=None):
    """-> ({task id: [correct turns, turns]}, loop passes per token)

    carry: the files are the model's own from the first turn on. Without it every turn starts
    from the expert's files, so that one slip does not sink the turns after it: a score of
    turns. With it a wrong write stays, and the turns after it are wrong until that file is
    written again: a score of conversations as they would go. What changes between two turns
    without the model (a file the user has saved, changed or cleaned away: the generator does
    that) changes in the kept files too. Until 18 November it did not, and a model that never
    slipped could score 59.6% at most in this column (the turns before the first such change
    of their conversation; `sum` 7%, `solve` 4%): the 57% of the 70,000-step run was that.

    sets: the memory sets of these conversations (`memory_sets`), where the caller has them. each: a dict this fills with each
    conversation's own: "score" (a Counter each), "kept" (every turn before the last left the expert's files: run with
    `carry`, such a conversation goes exactly as it goes without, since its files are then the expert's at every turn) and
    "count" (its loop passes and tokens, (n, 2))."""
    dev = next(model.parameters()).device
    sets = memory_sets(model, convs, overlay) if sets is None else sets
    streams, state = [Stream(MemFS(), s, model.tok) for s in sets], model.init_state(len(convs), dev)
    at, scored, score = [0] * len(convs), [0] * len(convs), Counter()
    if each is not None:
        each.update(score=[Counter() for _ in convs], kept=[True] * len(convs))
        state["each"] = torch.zeros(len(convs), 2, dtype=torch.long, device=dev)

    def on_idle(i, s):
        turns = convs[i].turns
        if scored[i] < at[i]:  # a turn just ended
            t = turns[at[i] - 1]
            pred_s = model.tok.dec(s.answer)
            t_name = task_name(t.tid)
            base_t = t_name.split("/")[0]
            if t.meta:
                ans_ok = not s.proto_bad and tasks.verify_v2(t_name, pred_s, t.answer, t.meta)
            elif base_t == "remember":
                ans_ok = (not s.proto_bad) and bool(pred_s.strip()) and not s.calls
            elif base_t in _TOOL_ACK_NAMES and t.fs_after != t.fs_before:
                # Resulting filesystem equality (`s.fs.files == t.fs_after`) verifies the exact file write/append;
                # accept any clean diversified ack text (`L.gen_ack`).
                ans_ok = (not s.proto_bad) and bool(pred_s.strip())
            elif base_t == "word_math":
                ans_ok = (not s.proto_bad) and _word_math_ok(pred_s, t.answer)
            elif base_t == "mem_math":
                ans_ok = (not s.proto_bad) and _mem_math_ok(pred_s, t.answer)
            else:
                ans_ok = (pred_s == t.answer)
            right = ans_ok and s.fs.files == t.fs_after and not s.truncated
            score[t.tid, 0] += right
            score[t.tid, 1] += 1
            if each is not None:
                each["score"][i][t.tid, 0] += right
                each["score"][i][t.tid, 1] += 1
                if at[i] < len(turns) and s.fs.files != t.fs_after:  # a turn before the last left other files than the expert's
                    each["kept"][i] = False
            scored[i] = at[i]
        if at[i] < len(turns):
            t = turns[at[i]]
            if not carry or at[i] == 0:
                s.fs.files = dict(t.fs_before)  # the expert's files, so one slip does not sink later turns
            else:  # the files kept: only what the user did to them since the last turn
                last = turns[at[i] - 1].fs_after
                for name in last.keys() - t.fs_before.keys():
                    s.fs.files.pop(name, None)
                s.fs.files.update({name: text for name, text in t.fs_before.items() if last.get(name) != text})
            s.user(t.prompt)
            at[i] += 1

    run(model, streams, state, on_idle, overlay, thr)
    if each is not None:
        each["count"] = state["each"].cpu()
    return score, (state["passes"] / state["tokens"]).item()


@torch.no_grad()
def memory_sets(model, convs, overlay=True):
    """Every entry of every conversation's library as a memory set, ingested up front (`closed_loop`): a dict a conversation.
    Without the overlay a loaded set is added times zero (`harness.run`), so none is written: a zero stands in for each,
    and the harness still finds the entry (19 November, build/es1: a review's S2)."""
    dev = next(model.parameters()).device
    sets = [{} for _ in convs]
    entries = [(i, head) for i, c in enumerate(convs) for head in c.sheets]
    if not overlay:
        for i, head in entries:
            sets[i][head] = torch.zeros((), device=dev)
        return sets
    for s in range(0, len(entries), 256):
        part = entries[s:s + 256]
        sheets = pack_sheets([convs[i].sheets[head] for i, head in part], model.c.chunk, model.tok)
        for (i, head), dM in zip(part, model.write_sets(torch.from_numpy(sheets).to(dev).long()[None])[0]):
            sets[i][head] = dM
    return sets


def files_kept(model, convs, thr, sets, cl):
    """The column `closed_loop(carry=True)` gives, from `closed_loop`'s own (cl: its `each`): a conversation whose files were
    the expert's after every turn before the last goes the same way with them kept, so only the others are run again (about
    one in four, 19 November). -> (score, passes per token), as `closed_loop` returns them. (build/es1: a review's S3.)"""
    again = [i for i, kept in enumerate(cl["kept"]) if not kept]
    redo = {}
    if again:
        closed_loop(model, [convs[i] for i in again], True, thr, carry=True, sets=[sets[i] for i in again], each=redo)
    score, count, j = Counter(), cl["count"].clone(), {i: k for k, i in enumerate(again)}
    for i in range(len(convs)):
        mine = redo["score"][j[i]] if i in j else cl["score"][i]
        score.update(mine)
        if i in j:
            count[i] = redo["count"][j[i]]
    passes, tokens = count.sum(0)
    dev = next(model.parameters()).device
    return score, (passes.to(dev) / tokens.to(dev)).item()


def by_name(score):
    out = Counter()
    for (tid, j), v in score.items():
        out[task_name(tid), j] += v
    return out


def grouped(score, extra=False):
    """-> {group: fraction of turns correct}, plus "all"."""
    s, out = by_name(score), {}
    groups = {**GROUPS, **(V2_GROUPS if extra else {})}
    for g, names in {**groups, "all": sorted({k[0] for k in s} - {"story"})}.items():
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
    ap.add_argument("--mix", default="eval", choices=("eval", "train", "v2"),
                    help="task mix to score: legacy `eval` (default), full `train`, or `v2` (tier4 + cot_v2)")
    ap.add_argument("--reach", type=int, default=0,
                    help="if > 0, set slm.tasks.REACH (e.g. 36 for Stage-2 tasks_v2 & long chains)")
    ap.add_argument("--split", default="train", choices=("train", "short", "long", "held"),
                    help="the words the questions are asked with (slm.tasks.SPLIT): as in training, every task's short list, "
                         "the long lists, or `held`: the one word in eight that training left out until 19 November and the pairs of numbers "
                         "it still leaves out (slm.tasks.aside)")
    ap.add_argument("--gpu-gb", type=float, default=11.0,
                    help="CUDA memory cap in GB (default 11.0 for shared local 16 GB card; 0 = uncapped)")
    dt_grp = ap.add_mutually_exclusive_group()
    dt_grp.add_argument("--bf16", action="store_true",
                        help="run model weights in native bf16 on CUDA (default when CUDA supports bf16; overlay dM/lex_dM stays fp32)")
    dt_grp.add_argument("--fp32", action="store_true",
                        help="run model weights in fp32 on CUDA instead of the default native bf16")
    a = ap.parse_args()
    tasks.SPLIT = a.split
    if a.reach > 0:
        tasks.REACH = a.reach
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and a.gpu_gb > 0:  # the card is shared: fail at --gpu-gb rather than fill it
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    model = load(a.ckpt, dev)
    has_native_bf16 = (dev == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False))
    if a.bf16:
        if not has_native_bf16:
            raise SystemExit("--bf16 requires a CUDA GPU with native bf16 support")
        use_bf16 = True
    elif a.fp32:
        use_bf16 = False
    else:
        use_bf16 = has_native_bf16
    if use_bf16:
        model.bfloat16()
        model.mem.half = False  # keep overlay dM/lex_dM fp32 (avoids slow bf16 atomic CAS scatter_add)
    print(f"[eval] dev={dev} weights={'bf16' if use_bf16 else 'fp32'} dM={'bf16' if (use_bf16 and model.mem.half) else 'fp32'}", flush=True)
    if a.mix == "eval":
        convs = fixed_convs(a.n, a.len, model.c.chunk, a.seed, model.tok)
    elif a.mix == "train":
        convs = fixed_convs_mix(a.n, a.len, model.c.chunk, boosted(TRAIN), a.seed, model.tok)
    else:
        v2_w = {name: (TRAIN.get(name, 0) if (w == 0 and name not in ("chat_mem", "think")) else (10 if name == "remember" else 0))
                for name, _, w in TASKS}
        convs = fixed_convs_mix(a.n, a.len, model.c.chunk, boosted(v2_w), a.seed, model.tok)
    data = as_tensor(convs, a.len, model.c.chunk)
    tf = teacher_forced_many(model, data, [dict(thr=a.thr), dict(thr=ONE_LOOP), dict(thr=ALL_LOOPS), dict(overlay=False, thr=a.thr)])
    sets, cl = memory_sets(model, convs), {}
    cols = {"teacher-forced": tf[0], "tf, one loop": tf[1], "tf, every loop": tf[2], "tf, no overlay": tf[3],
            "closed-loop": closed_loop(model, convs, True, a.thr, sets=sets, each=cl)}
    cols["cl, files kept"] = files_kept(model, convs, a.thr, sets, cl)
    cols["cl, no overlay"] = closed_loop(model, convs, False, a.thr)
    named = {c: by_name(s) for c, (s, _) in cols.items()}
    rows = KINDS
    print(f"{'task':18s}" + "".join(f"{c:>16s}" for c in cols) + f"{'turns':>8s}")
    for name in rows:
        n = named["teacher-forced"][name, 1]
        if n:
            print(f"{name:18s}" + "".join(f"{named[c][name, 0] / max(1, named[c][name, 1]):16.1%}" for c in cols) + f"{n:8d}")
    print()
    show_groups = (*GROUPS, *(V2_GROUPS if a.mix != "eval" else ()), "all")
    for g in show_groups:
        vals = [grouped(s, extra=a.mix != "eval")[g] for s, _ in cols.values()]
        if any(not math.isnan(v) for v in vals):
            print(f"{g:18s}" + "".join(f"{'n/a':>16s}" if math.isnan(v) else f"{v:16.1%}" for v in vals))
    print(f"{'loops per token':18s}" + "".join(f"{p:16.2f}" for _, p in cols.values()) + f"   (max {model.c.top})")


if __name__ == "__main__":
    main()
