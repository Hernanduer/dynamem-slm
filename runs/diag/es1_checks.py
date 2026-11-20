"""Checks of runs/diag/code-es1 (19 November, night): the exact speed rewrites of docs/reviews/2026-11-19-speed-gemini-neon.md,
built from it in a copy of the tree. On the CPU, small models, 64 bits, against the tree's code (build/es1/base = HEAD).

    cd build/es1/base       && PYTHONPATH=. python -B ../es1_checks.py dump FILE      the code before
    cd runs/diag/code-es1   && PYTHONPATH=. python -B ../../../build/es1/es1_checks.py FILE
    (or: python -B build/es1/es1_checks.py both OLD_FOLDER NEW_FOLDER, which runs the two and compares)

TRAINING (`SLM.loss`, as train.py calls it, then backward, gradient clipping and AdamW with train.py's settings, three steps).
Models with every switch the tree trains with: the split word table (id_dim) and swap rows from slm/swap.py standing in it,
normed queries and keys, two blocks before the loop, no trained M, the read inside a chunk off and on (by matching keys, as
training reads it), the write crowding as one sum a key, memory sets loaded (found by the batch's `loads`, as training gives
them), two slots, the pointer with "nowhere", a cap above max_loops (so `beyond` runs). Batches:
  - random ones (four conversations of 64 tokens, chunk 16, max_loops 3, cap 12; chains of 5 passes, places pointed at;
    sets: two in a row in different chunks, two in one chunk, one, none; padding);
  - the real stream at small batch size (`slm.data.Batches`, chunk 128, max_loops 8, cap 100, the 4,096 word list, the mixed
    text): first-stage task batches with chains kept whole to 24 (--flex), second-stage task batches (chains to 24), and story
    batches (`rest`: nothing forced, all calm).
Explore patterns: every row forced (p_seq 1), half the rows (p_seq 0.5, the rest by p_think), none forced with rest (a story
batch); calm cost and regret on. Compared: the loss, every statistic it returns, every parameter's gradient (None and zero told
apart), and every weight after three steps. E0 items exactly; E1 items to 1e-12 relative (the worst is reported).

SCORING (no gradients): `forward` with the gates deciding (thresholds 0.5, 0, 1, one a token), dense sets, the read inside a
chunk, tokens past max_loops, thoughts and places collected, `head=False`; with `deep` (as hops.score asks); and a row whose
padding keeps running (its gate open: the early stop of scoring, mistake 3 of the review). Compared at the real positions:
the outputs, the overlay, the passes counted, the thoughts and places.

What is new in the copy (counted where it exists): the passes run for the running tokens alone, etc.
"""
import os
import subprocess
import sys

R = "/home/lucas/agents/slm"
if __name__ == "__main__" and sys.argv[1] == "both":  # the code before, then the copy, each in a process of its own
    _old, _new = (os.path.abspath(p) for p in sys.argv[2:4])
    _dump, _me = os.path.join(R, "build/es1/logs/es1_checks_before.pt"), os.path.abspath(__file__)
    _env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", _me, "dump", _dump], cwd=_old, env=_env, check=True)
    sys.exit(subprocess.run([sys.executable, "-B", _me, _dump], cwd=_new, env=_env).returncode)

import torch

import slm.data as D
import slm.model as M
import slm.tasks as T
from slm.model import SLM, Config
from slm.tok import PAD, USER, VOCAB, Vocab

torch.set_num_threads(2)
COUNT = {}
NEW_PATHS = ("_rows_pass", "_rows_mem", "nearby_rows_scatter", "loaded_pairs", "_fed_rows", "_split_pass")  # what the copy adds, counted where it exists


def counted(owner, name):
    f = getattr(owner, name)
    if isinstance(f, staticmethod):
        f = f.__func__
    def run(*a, **k):
        COUNT[name] = COUNT.get(name, 0) + 1
        return f(*a, **k)
    setattr(owner, name, run)


if "ES1_ALONE" in os.environ and hasattr(M.SLM, "alone"):  # e.g. ES1_ALONE=1: every pass after the first that can be run for its tokens alone is
    M.SLM.alone = float(os.environ["ES1_ALONE"])          # (the copy's default share is 1/32 of the batch)
for _flag, _owner, _attr in (("ES1_ONE_BACK", "Overlay", "one_back"), ("ES1_SPLIT", "SLM", "split")):  # switches of the copy, on for a run of the checks: ES1_ONE_BACK=1
    if os.environ.get(_flag) and hasattr(getattr(M, _owner), _attr):
        setattr(getattr(M, _owner), _attr, True)
        print(f"{_owner}.{_attr} on", flush=True)
if os.environ.get("ES1_FOLD") and hasattr(M, "HEAD"):  # the copy's head with the rows' coefficients folded into the softmax
    M.HEAD["fold"] = True
    print("HEAD fold on", flush=True)
for _n in NEW_PATHS:
    for _owner in (M.SLM, M.Loaded, M):
        if hasattr(_owner, _n):
            counted(_owner, _n)
            break

# ----- models -----------------------------------------------------------------------------------------------------------
SMALL = dict(d=48, n_head=4, head=12, kv_heads=2, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, cap=12, expand=256, active=8, words=50,
             in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, n_pre=2, no_m=True, small_emb=True, after_spot=True,
             qk_norm=True, dw=24, id_dim=8)
REAL = dict(SMALL, chunk=128, max_loops=8, cap=100, words=4096, expand=512, active=16)
WORDS = Vocab(open(f"{R}/runs/diag/code-next2/slm/words.txt").read().split())


def model(kw, near, seed=0):
    """A small model in which the stop gate, the overlay, the thoughts and the pointer all matter."""
    torch.manual_seed(seed)
    m = SLM(Config(**kw)).double()
    if os.environ.get("ES1_COMPILE_ROWS") and hasattr(m, "_rows_step"):  # the copy's compiled step for tokens run by themselves, traced on the CPU
        m.quick_rows = torch.compile(m._rows_step, dynamic=True, backend=os.environ["ES1_COMPILE_ROWS"])
    if os.environ.get("ES1_COMPILE_PRE") and hasattr(m, "_prelude"):  # the copy's compiled prelude, traced on the CPU
        m.quick_pre = torch.compile(m._prelude, fullgraph=True, backend=os.environ["ES1_COMPILE_PRE"])
    m.tok = WORDS if kw["words"] == len(WORDS) else Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(kw["words"])])
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.fill_(0.3)
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.fed.normal_(std=0.5)
        m.aimed.normal_(std=0.5)
        m.after.weight.normal_(std=0.3)
        m.none.normal_(std=0.3)
        m.mem.gate.bias.fill_(1.0)  # most tokens write
        m.mem.eta.fill_(0.3)
    m.mem.fast_crowd, m.mem.fast_near = True, True  # as train.py sets them
    m.c.near = near
    return m


def opener(m, bias=2.0):
    """Weights under which tokens mostly stop after one or two passes (a trained model's gate): the passes after the first
    run for few tokens (bias 0.3: of a story batch at 2,048 tokens 1,137 run the second pass, 34 the eighth; 0.8: 83, then
    10, then none)."""
    with torch.no_grad():
        m.halt.bias.fill_(bias)
        m.halt.weight.normal_(std=0.2, generator=torch.Generator().manual_seed(5))
    return m


# ----- batches ----------------------------------------------------------------------------------------------------------
def random_batch(kind):
    """Four conversations of 64 tokens (four chunks of 16), as o1_checks.py makes them, packed into what train.py reads.
    kind: 'some' sets, 'none' (sheets all padding), 'story' (no thoughts, places or sheets)."""
    g = torch.Generator().manual_seed(7)
    rnd = lambda *shape: torch.rand(*shape, generator=g)
    ints = lambda hi, *shape: torch.randint(0, hi, shape, generator=g)
    Rr = SMALL["max_loops"] - 1
    idx = ints(256 + 50, 4, 64)
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = 1 + ints(255, 4, 2, 32), torch.tensor([[5, 40], [20, -1], [-1, -1], [33, 38]])
    sheets[sheets >= 210] += VOCAB - 210  # words in the sheets too
    sheets[0, 1, 16:], sheets[1, 1], sheets[2], sheets[3, 0, 20:] = PAD, PAD, PAD, PAD
    if kind != "some":
        sheets, load_at = torch.full_like(sheets, PAD), torch.full_like(load_at, -1)
    mask = (rnd(4, 64) < 0.4).long() * (idx != PAD)
    tid = ints(5, 4, 64)
    turn = torch.ones(4, 64, dtype=torch.long)
    turn[idx == PAD] = 0
    thoughts = torch.where(rnd(4, Rr + 3, 2, 64) < 0.15, ints(256, 4, Rr + 3, 2, 64), -1)
    thoughts[thoughts >= 210] += VOCAB - 210
    thoughts[..., 1, :] = torch.where(thoughts[..., 0, :] >= 0, thoughts[..., 1, :], -1)
    pts = torch.full((4, Rr + 3, 2, 64), -1)
    for b, r, p in (rnd(4, Rr, 64) < 0.15).nonzero().tolist():
        if p >= 2 and idx[b, p] != PAD:
            lo = max((p - 1) // 16 - 1, 0) * 16
            first = int(torch.randint(lo, p, (1,), generator=g))
            pts[b, r, :, p] = torch.tensor([first, int(torch.randint(first, p, (1,), generator=g))])
    pts[:, :Rr][(rnd(4, Rr, 64) < 0.03)[:, :, None, :].expand(-1, -1, 2, -1) & (pts[:, :Rr] == -1) & (thoughts[:, :Rr, :1] >= 0)] = -2
    if kind == "story":
        thoughts, pts = torch.full_like(thoughts[:, :Rr], -1), torch.full_like(pts[:, :Rr], -1)
        tid = torch.full_like(tid, T.KINDS.index("story"))
        sheets, load_at = torch.full((4, 1, 16), PAD), torch.full((4, 1), -1)
    conv = torch.cat((torch.stack((idx, mask, tid, turn), 1), thoughts.flatten(1, 2), pts.flatten(1, 2)), 1).short()
    return conv, sheets.short(), load_at.int()


def real_batches():
    """The real stream at a small batch: 2,048 tokens a batch of 512 or 1,024, chunk 128. Two first-stage task batches
    (chains whole to 24 passes), two second-stage ones (chains to 24), two story batches."""
    from slm.stories import Corpus
    T.REACH, T.FIT = T.STEPS, None
    ds = D.Batches(3, 2048, [512, 1024], 128, WORDS, Corpus(f"{R}/data/mix/mix1-train.txt"), 0.5, {**T.TRAIN})
    ds.fit.fill_(24)
    it, out, want = iter(ds), {}, {"s1 task": 2, "s2 task": 2, "story": 2}
    story = T.KINDS.index("story")
    try:
        for i in range(200):
            if i == 60:
                ds.reach.fill_(24)
                ds.fit.fill_(0)
            conv, sheets, load_at = next(it)
            kind = "story" if bool(((conv[:, 2] == story) | (conv[:, 3] == 0)).all()) else "s1 task" if i < 60 else "s2 task"
            if len([k for k in out if k.startswith(kind)]) < want[kind]:
                out[f"{kind} {len([k for k in out if k.startswith(kind)])}"] = (conv, sheets, load_at)
            if len(out) == sum(want.values()):
                break
    finally:
        T.REACH, T.FIT = T.STEPS, None
    return out


# ----- training ---------------------------------------------------------------------------------------------------------
def prepare(m, batch, swap, seed):
    """What train.py makes of a batch before the loss (its lines, at --swap 64 --swap-a 1,1 scaled to 6 rows, --explore
    story=0, --far-weight 4, --ctx-weight 0.1)."""
    from slm.swap import draw
    conv, sheets, load_at = batch
    C = m.c.chunk
    used, rows, held = D.chunks_used(sheets, C), D.pointed(conv), D.loads(load_at)
    far = D.afar(conv, m.c.max_loops) if m.c.cap > m.c.max_loops else None
    story = T.KINDS.index("story")
    rest = bool(((conv[:, 2] == story) | (conv[:, 3] == 0)).all())
    thoughts, points = (t.long() for t in T.unpack(conv))
    idx, mask, tid = conv[:, 0].long(), conv[:, 1].double(), conv[:, 2]
    plan = None
    if swap:
        sheets = sheets.long()
        g = torch.Generator().manual_seed(1_000_003 * 0 + seed)
        plan = draw(idx, mask > 0, thoughts, sheets, load_at, m.c.words, 6, 1.0, 1.0, g, m.c.dw - m.c.id_dim, True, m.c.id_dim)
        idx, thoughts, sheets = (plan.remap(t) for t in (idx, thoughts, sheets))
    hard = torch.where(torch.isin(tid, torch.tensor(T.OVERLAY_ONLY)), 4.0, 1.0).double()
    weight = (mask * hard + 0.1 * (1 - mask)) * (idx != PAD)
    if swap:
        weight = weight * ~plan.blind
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    keep = torch.ones(len(T.KINDS), dtype=torch.double)
    keep[story] = 0.0
    torch.manual_seed(100 + seed)
    calm = torch.rand(tid.shape, dtype=torch.double) >= keep[tid.long()]
    if rest:
        calm = torch.ones_like(calm)
    more = {}
    if hasattr(D, "fed"):  # the copy's train.py: the rows read back, from the CPU; no `calm` where no token can be calm
        more["fed_rows"] = D.fed(conv)
        if not rest and not bool((keep[conv[:, 2].long()] < 1).any()):
            calm = None
    return dict(idx=idx, weight=weight, think=think, sheets=sheets.long(), load_at=load_at.long(), thoughts=thoughts, points=points, used=used,
                rows=rows, held=held, far=far, rest=rest, calm=calm, plan=plan, more=more)


def train_case(kw, near, batch, p_seq, swap, write_cost, opened=False, steps=3):
    from slm.swap import standing
    m = model(kw, near)
    if opened:
        opener(m, opened if not isinstance(opened, bool) else 2.0)
    m.train()
    decay = [p for name, p in m.named_parameters() if p.ndim >= 2 and name != "vocab"]
    rest = [p for name, p in m.named_parameters() if p.ndim < 2 or name == "vocab"]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=2e-3, betas=(0.9, 0.95))
    first = None
    for step in range(steps):
        b = prepare(m, batch, swap, step)
        torch.manual_seed(1 + step)
        ctx = standing(m, b["plan"].rows(m.vocab, m.id_scale)) if swap else torch.enable_grad()
        with ctx:
            loss, stats = m.loss(b["idx"], b["weight"], b["think"], b["sheets"], b["load_at"], p_seq, 0.25, write_cost=write_cost, thoughts=b["thoughts"],
                                 slot_weight=8.0, sheets_used=b["used"], points=b["points"], point_rows=b["rows"], point_weight=8.0, calm=b["calm"],
                                 regret=4.0, rest=b["rest"], far=b["far"], loads=b["held"], calm_cost=0.02, block=1024, **b["more"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            first = (float(loss), {k: float(v) for k, v in stats.items()},
                     {k: (None if p.grad is None else p.grad.clone()) for k, p in m.named_parameters()})
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return first + ({k: p.detach().clone() for k, p in m.named_parameters()},)


TRAIN_RANDOM = [(near, kind, p_seq, swap) for near in (False, True) for kind, p_seq in (("some", 1.0), ("some", 0.5), ("none", 0.5), ("story", 0.5))
                for swap in (False, True)]


def train_cases(real):
    out = {}
    for near, kind, p_seq, swap in TRAIN_RANDOM:
        before = dict(COUNT)
        out["random", near, kind, p_seq, swap] = train_case(SMALL, near, random_batch(kind), p_seq, swap, 0.3, opened=0.3 if kind == "story" else False)
        print(f"  train random near={near} {kind} p_seq={p_seq} swap={swap}: {({k: v - before.get(k, 0) for k, v in COUNT.items() if v - before.get(k, 0)})}", flush=True)
    for name, batch in real.items():
        for near in ((False, True) if not name.startswith("s1") else (False,)):
            for p_seq in ((1.0, 0.5) if "task" in name else (0.5,)):
                before = dict(COUNT)
                out["real", name, near, p_seq] = train_case(REAL, near, batch, p_seq, True, 0.0, opened={"story 0": 0.3, "story 1": 0.8}.get(name, 2.0), steps=2)
                print(f"  train real {name} near={near} p_seq={p_seq}: {({k: v - before.get(k, 0) for k, v in COUNT.items() if v - before.get(k, 0)})}", flush=True)
    return out


# ----- scoring ----------------------------------------------------------------------------------------------------------
def score_case(kw, near, batch, thr, deep, seed=0):
    m = model(kw, near).eval()
    conv, sheets, load_at = batch
    idx = conv[:, 0].long()
    with torch.no_grad():
        torch.manual_seed(seed)
        m.halt.bias.fill_(-1.0 if kw["cap"] > kw["max_loops"] else 0.3)  # some tokens go on past max_loops
        m.says.bias[-1] = -2.0
        sets = m.write_sets(sheets.long())
        if thr == "each":
            thr = torch.linspace(-1.0, 1.0, len(idx)).sigmoid()[:, None].expand(-1, idx.shape[1]).double()
        if deep:
            h, stop, ran, table, *_ = m(idx, thr=thr, deep=True, rest=deep == "rest", sets=sets, load_at=load_at.long())
            return {"h": h[-1], "ran": ran.sum(0), "real": idx != PAD}
        said, aimed = [], []
        states, info = m(idx, thr=thr, sets=sets, load_at=load_at.long(), said=said, aimed=aimed, head=False)
        logits = torch.nn.functional.linear(states, info["table"])
        return {"out": logits, "dM": info["dM"], "passes": int(info["passes"]), "said": torch.stack(said), "aimed": torch.stack(aimed), "real": idx != PAD}


def pad_case():
    """Mistake 3: a row that ends in padding, in a model whose gate stops every real token after its first pass and keeps the
    padding running (an untrained gate does what it likes on padding: its loss never sees it). The early stop of scoring
    looked at every token, padding too, so the passes went on."""
    m = model(SMALL, True).eval()
    conv, sheets, load_at = random_batch("some")
    idx = conv[:, 0].long()
    u = torch.randn(m.c.dw, generator=torch.Generator().manual_seed(9), dtype=torch.double)
    with torch.no_grad():
        m.emb.weight[PAD] = 60 * u / u.norm()  # the padding's state is mostly this one direction, which the gate reads:
        sets = m.write_sets(sheets.long())
        m.halt.weight.zero_()
        h0 = m(idx, deep=True, sets=sets, load_at=load_at.long())[0][0]  # the states after the first pass (the gate decides after it)
        pad, real = idx == PAD, idx != PAD
        P = h0[pad].mean(0)
        P = P / P.norm()
        top, low = float((h0[real] @ P).max()), float((h0[pad] @ P).min())
        assert top < low, "the padding's states are not apart from the real tokens'"
        k = 8 / (low - top)
        m.halt.weight[0] = -k * P
        m.halt.bias.fill_(k * (top + low) / 2)  # every real token stops after its first pass, and the padding goes on
        h, stop, ran, *_ = m(idx, deep=True, sets=sets, load_at=load_at.long())
        said, aimed = [], []
        states, info = m(idx, sets=sets, load_at=load_at.long(), said=said, aimed=aimed, head=False)
    return {"out": torch.nn.functional.linear(states, info["table"]), "dM": info["dM"], "passes": int(info["passes"]), "said": torch.stack(said),
            "aimed": torch.stack(aimed), "real": idx != PAD, "pad running after pass 0": int((ran[1] & (idx == PAD)).sum()),
            "real running after pass 0": int((ran[1] & (idx != PAD)).sum())}


def talk(B=8, T=80, seed=0):
    """Eight streams of 80 tokens (five chunks of 16: the windows slide twice), turns of the user among them, two of them
    ending in padding (o6_checks.py's)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.where(torch.rand(B, T, generator=g) < 0.3, VOCAB + torch.randint(0, 50, (B, T), generator=g), torch.randint(0, 256, (B, T), generator=g))
    idx[torch.rand(B, T, generator=g) < 0.12] = USER
    idx[:, 0] = USER
    idx[2, 50:], idx[5, 70:] = PAD, PAD
    return idx


def step_case(near, cap, thr, overlay, subset):
    """A token a call (`SLM.step`), every stream fed its tokens: the outputs, the overlay, the passes, the thoughts and
    places collected, every block's window at the end. subset: the copy's head for some streams (a different random half at
    each token); the tree gives every stream's, and the subset's rows are compared."""
    kw = dict(SMALL, cap=cap)
    m = model(kw, near).eval()
    with torch.no_grad():
        m.halt.bias.fill_(-1.0 if cap > kw["max_loops"] else 0.3)
        m.says.bias[-1] = -2.0 if cap > kw["max_loops"] else 1.0
    idx = talk()
    B, T = idx.shape
    th = torch.linspace(-1.0, 1.0, B).sigmoid().double() if thr == "each" else thr
    said, aimed, outs, rows = [], [], [], []
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        st = m.init_state(B, "cpu")
        if subset and hasattr(M.SLM, "alone"):
            st["each"] = torch.zeros(B, 2, dtype=torch.long)
        for t in range(T):
            pick = (torch.rand(B, generator=g) < 0.5).nonzero()[:, 0]
            if not len(pick):
                pick = torch.tensor([0])
            rows.append(pick)
            new_head = subset and hasattr(M.SLM, "alone")
            out = m.step(idx[:, t], st, overlay=overlay, thr=th, said=said, aimed=aimed, head=pick if new_head else True)
            outs.append(out if new_head else out[pick])
    each = st.get("each")
    return {"out": torch.cat(outs), "dM": st["dM"], "passes": int(st["passes"]), "tokens": int(st["tokens"]), "said": torch.stack(said), "aimed": torch.stack(aimed),
            "kv": [w.clone() for w in st["kv"]], "each": None if each is None else each.sum(0).tolist()}


STEP = [(near, cap, thr, overlay, subset) for near, cap, thr, overlay in ((True, 0, 0.5, True), (False, 0, 0.5, True), (True, 12, 0.5, True), (True, 12, "each", True),
                                                                        (True, 0, "each", True), (True, 12, 0.5, False), (False, 12, 0.5, False))
        for subset in (False, True)]


SCORE_RANDOM = [(near, thr, deep) for near, thr, deep in [(near, thr, deep) for near in (False, True) for thr in (0.5, 0.0, 1.0, "each") for deep in (False, True, "rest")]]


def score_cases(real):
    out = {}
    for near, thr, deep in SCORE_RANDOM:
        out["random", near, thr, deep] = score_case(SMALL, near, random_batch("some"), thr, deep)
    for name, batch in real.items():
        if "task" in name:
            out["real", name] = score_case(REAL, True, batch, 0.5, False)
    out["pad"] = pad_case()
    for key in STEP:
        out[("step",) + key] = step_case(*key)
    print("  scoring done", flush=True)
    return out


# ----- comparison -------------------------------------------------------------------------------------------------------
def rel(a, b):
    if a.shape != b.shape:
        return float("inf")
    if a.dtype == torch.bool or not a.is_floating_point():
        return 0.0 if torch.equal(a, b) else float("inf")
    return float((a - b).abs().max() / max(1.0, float(b.abs().max()))) if a.numel() else 0.0


def compare_train(old, new):
    worst, bad = {"loss": 0.0, "stats": 0.0, "grads": 0.0, "weights": 0.0}, []
    for key, (l0, s0, g0, w0) in old.items():
        l1, s1, g1, w1 = new[key]
        dl = abs(l1 - l0) / max(1.0, abs(l0))
        ds = max(abs(s1[k] - s0[k]) / max(1.0, abs(s0[k])) for k in s0) if s1.keys() == s0.keys() else float("inf")
        nones = {k for k, v in g0.items() if v is None} ^ {k for k, v in g1.items() if v is None}
        dg = max((rel(g1[k], g0[k]) for k in g0 if g0[k] is not None and g1.get(k) is not None), default=0.0)
        dw = max(rel(w1[k], w0[k]) for k in w0)
        zero = sum(1 for v in g0.values() if v is not None and not v.abs().sum())
        for name, v in (("loss", dl), ("stats", ds), ("grads", dg), ("weights", dw)):
            worst[name] = max(worst[name], v)
        ok = dl <= 1e-12 and ds <= 1e-12 and dg <= 1e-12 and dw <= 1e-12 and not nones
        bad += [] if ok else [key]
        print(f"{'ok ' if ok else 'BAD'} train {key}: loss {l1:.10f} (rel {dl:.1e}), stats {ds:.1e}, gradients {dg:.1e} "
              f"({sum(v is not None for v in g1.values())} of {len(g1)}, {zero} all zero{', None differs: ' + str(sorted(nones)) if nones else ''}), "
              f"weights after the steps {dw:.1e}", flush=True)
    return worst, bad


def compare_score(old, new):
    worst, bad = 0.0, []
    for key, a in old.items():
        b = new[key]
        if key[0] == "step":
            d = max(rel(b["out"], a["out"]), rel(b["dM"], a["dM"]), max(rel(x, y) for x, y in zip(b["kv"], a["kv"])))
            same = a["passes"] == b["passes"] and torch.equal(a["said"], b["said"]) and torch.equal(a["aimed"], b["aimed"])
            counts = b["each"] is None or b["each"] == [b["passes"], b["tokens"]]
            worst = max(worst, d)
            ok = d <= 1e-12 and same and counts
            bad += [] if ok else [key]
            print(f"{'ok ' if ok else 'BAD'} score {key}: outputs, overlay and windows {d:.1e}; passes {b['passes']} ({'equal' if a['passes'] == b['passes'] else 'DIFFER'}), "
                  f"thoughts {int((b['said'][..., 0] >= 0).sum())} and places {int((b['aimed'][..., 0] >= 0).sum())} {'equal' if same else 'DIFFER'}"
                  + ("" if b["each"] is None else f"; each stream's passes and tokens add up: {counts}"), flush=True)
            continue
        real = a["real"]
        if "h" in a:
            d = rel(b["h"][real], a["h"][real])
            same = torch.equal(a["ran"][real], b["ran"][real])
            desc = f"final states at the real positions {d:.1e}, passes a token {'equal' if same else 'DIFFER'}"
        else:
            d = max(rel(b["out"][real], a["out"][real]), rel(b["dM"], a["dM"]))
            def even(x, y):  # a pass that ran for padding alone may leave one more entry, -1 at every real position: pad the other alike
                n = max(len(x), len(y))
                return [torch.cat((t, t.new_full((n - len(t), *t.shape[1:]), -1))) for t in (x, y)]
            (s0, s1), (p0, p1) = even(a["said"], b["said"]), even(a["aimed"], b["aimed"])
            m1, m2 = real[None, :, :, None].expand_as(s0), real[None, :, :, None].expand_as(p0)
            same = a["passes"] == b["passes"] and torch.equal(s0[m1], s1[m1]) and torch.equal(p0[m2], p1[m2])
            if a["said"].shape != b["said"].shape:
                desc_len = f"; thoughts collected for {len(a['said'])} passes before, {len(b['said'])} now"
            else:
                desc_len = ""
            desc = (f"outputs at the real positions and overlay {d:.1e}; passes {b['passes']} ({'equal' if a['passes'] == b['passes'] else 'DIFFER: ' + str(a['passes'])}), "
                    f"thoughts and places at the real positions {'equal' if same else 'DIFFER'}; "
                    f"at the padding: outputs {rel(b['out'][~real], a['out'][~real]):.1e}{desc_len}")
            if key == "pad":
                desc += f"; padding running after pass 0: {a['pad running after pass 0']} (real {a['real running after pass 0']})"
        worst = max(worst, d)
        ok = d <= 1e-12 and same
        bad += [] if ok else [key]
        print(f"{'ok ' if ok else 'BAD'} score {key}: {desc}", flush=True)
    return worst, bad


def main():
    real = real_batches()
    print(f"real batches: {', '.join(f'{k} {tuple(v[0].shape)}' for k, v in real.items())}", flush=True)
    if sys.argv[1] == "dump":
        torch.save({"train": train_cases(real), "score": score_cases(real)}, sys.argv[2])
        return print(f"written to {sys.argv[2]}")
    old = torch.load(sys.argv[1], weights_only=False)
    new = {"train": train_cases(real), "score": score_cases(real)}
    wt, bt = compare_train(old["train"], new["train"])
    ws, bs = compare_score(old["score"], new["score"])
    print("the new paths, calls:", COUNT)
    print(f"worst: training loss {wt['loss']:.1e}, statistics {wt['stats']:.1e}, gradients {wt['grads']:.1e}, weights after AdamW {wt['weights']:.1e}; "
          f"scoring {ws:.1e}")
    print(f"ALL OK, {len(old['train'])} training cases and {len(old['score'])} scoring cases" if not bt + bs else f"FAILED: {bt + bs}")
    sys.exit(1 if bt + bs else 0)


if __name__ == "__main__":
    main()
