import math
import random
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from slm.harness import DirFS, MemFS, SetDir, Stream, execute, ingest
from slm.model import SLM, Config, Overlay, load, save
from slm.tasks import POINT, SLOTS, STEPS, World, both, chain, conversation, pack, t_color, t_deref, t_deref_alike, t_passage, t_where, t_who, task_name
from slm.tok import APPEND, BOS, CAP, EOT, LS, PAD, READ, SEP, VOCAB, WRITE, Vocab, enc


def small(**kw):
    return Config(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, **kw)


def lively(cfg):
    """A small model in which the halt gate, the overlay and its slow weights all matter."""
    m = SLM(cfg).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        m.mem.M.normal_(std=0.1)
        m.mem.o.weight.mul_(20)
        m.passes.normal_(std=0.03)
    return m


def thoughtful(cfg):
    """A lively model that says thoughts on some passes and reads them back."""
    m = lively(cfg)
    with torch.no_grad():
        m.says.weight.normal_(std=0.5)
        m.says.bias.fill_(-0.3)
        m.fed.normal_(std=0.5)
        if cfg.point:
            m.aimed.normal_(std=0.5)
    return m


def places(B, R, T, C, share=0.15):
    """Random places for passes to point at, as the data packs them: (B, R, 2, T), the first and
    last position, for the token at each position, inside the window of the position before it."""
    out = torch.full((B, R, 2, T), -1)
    for b, r, p in (torch.rand(B, R, T) < share).nonzero().tolist():
        if p >= 2:
            lo = max((p - 1) // C - 1, 0) * C
            first = random.Random(b * 1000 + r * 100 + p).randint(lo, p - 1)
            out[b, r, :, p] = torch.tensor([first, random.Random(p).randint(first, p - 1)])
    return out


WORDS = Vocab(Path(__file__).parent.parent.joinpath("slm/words.txt").read_text().split())


def test_model_stays_close_to_a_million_base_weights():
    """The target is about a million base weights, not a hard cap. The vocabulary table is memory:
    it is saved apart from the base weights and not counted."""
    assert SLM(Config()).n_params() <= 1_000_000
    for kw, most in (({}, 1_000_000), ({"in_proj": True}, 1_000_000), ({"in_proj": True, "head": 32}, 1_050_000)):  # the last is what train.py builds
        m = SLM(Config(expand=4096, words=len(WORDS), **kw))
        assert m.n_params() <= most and m.n_params() + m.vocab.numel() == sum(p.numel() for p in m.parameters())


def test_save_and_load_keep_the_vocabulary_apart(tmp_path):
    m = SLM(small(words=3))
    m.tok = Vocab(["sun", "is", "yellow"])
    save(m, tmp_path)
    assert "vocab" not in torch.load(tmp_path / "model.pt")["model"]
    back = load(tmp_path / "model.pt")
    assert back.tok.words == m.tok.words and torch.equal(back.vocab, m.vocab)
    idx = torch.tensor([back.tok.enc("sun is yellow") + [PAD] * 13])
    assert torch.equal(back(idx)[0], m.eval()(idx)[0])


@pytest.mark.parametrize("expand, words, in_proj, head", [(0, 0, False, 0), (256, 0, False, 0), (256, 50, False, 0), (256, 50, True, 0),
                                                         (256, 50, True, 16)])
def test_chunked_and_token_by_token_agree(expand, words, in_proj, head):
    """Training (whole conversations at once) and inference (a token per call) must compute the same
    thing, including which tokens stop looping early and what gets written to the overlay."""
    torch.manual_seed(0)
    m = lively(small(expand=expand, active=8, words=words, in_proj=in_proj, head=head))
    idx = torch.randint(0, 256 + words, (3, 64))
    idx[idx >= 256] += VOCAB - 256  # word ids start after the base vocabulary
    with torch.no_grad():
        chunked, st_c = m(idx)
        blind, _ = m(idx, overlay=False)
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)

    assert torch.allclose(chunked, stepped, atol=1e-9)
    assert torch.allclose(st_c["dM"], st["dM"], atol=1e-9)
    assert st_c["passes"] == st["passes"]
    loops = st["passes"].item() / idx.numel()
    assert 1.2 < loops < 2.8, loops                      # some tokens stopped early, some did not
    assert not torch.allclose(chunked[:, 16:], blind[:, 16:], atol=1e-3)  # the overlay changes outputs


@pytest.mark.parametrize("slots, point, seed", [(1, 0, 4), (3, 0, 4), (2, 16, 2)])  # draws in which part of the tokens go on looping and part of the gates open
def test_thoughts_read_back_agree_between_training_and_inference(slots, point, seed):
    """With `feed`, a pass's own thoughts (the slots its gate opens, the token each scores highest)
    are added to what the next pass starts from. Whole conversations at once and a token per call
    must say the same thoughts and give the same outputs; given thoughts take the place of its own.
    With `point` the same holds for the place a pass points at: the same two positions, inside
    the window, the last not before the first."""
    torch.manual_seed(seed)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=slots, feed=True, point=point))
    if point:
        with torch.no_grad():
            m.says.bias[-1] = 1.0  # most passes that say a thought point as well
    idx = torch.randint(0, 256, (3, 64))
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        chunked, st_c = m(idx, said=said, aimed=aimed)
        m.fed.mul_(-1)
        other = m(idx)[0]
        m.fed.mul_(-1)
        none = torch.full((3, m.c.max_loops - 1, slots, 64), -1)
        quiet = m(idx, thoughts=none)[0]
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(idx.shape[1])], 1)
    assert torch.allclose(chunked, stepped, atol=1e-9) and st_c["passes"] == st["passes"]
    if point:
        aimed = torch.stack(aimed)                              # (passes - 1, B, T, 2)
        pointed = torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(64)], 2)
        assert torch.equal(aimed, pointed)
        on, t = aimed[..., 0] >= 0, torch.arange(64)
        assert on.sum() > 5 and (~on).sum() > 5
        assert (aimed[..., 0] <= aimed[..., 1])[on].all() and (aimed[..., 1] <= t)[on].all()
        assert (aimed[..., 0] >= (t // 16 - 1).clamp(min=0) * 16)[on].all()
        with torch.no_grad():
            m.aimed.mul_(-1)
            assert not torch.allclose(chunked, m(idx)[0], atol=1e-3)  # the place read back matters
            m.aimed.mul_(-1)
    said = torch.stack(said)                                    # (passes - 1, B, T, slots)
    heard = torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(64)], 2)
    assert torch.equal(said, heard)
    has = said >= 0
    assert has[..., 0].sum() > 5 and (~has[..., 0]).sum() > 5   # some passes say a thought, some do not
    assert not (has[..., 1:] & ~has[..., :-1]).any()            # a slot is filled only after the ones before it
    assert slots == 1 or has[..., 1].any()
    assert not torch.allclose(chunked, other, atol=1e-3) and not torch.allclose(chunked, quiet, atol=1e-3)  # what is read back matters


def test_an_older_checkpoint_says_the_same_until_it_is_trained_to_think_aloud():
    """Weights from before the loop said several tokens a pass and read them back, loaded into a
    model that does: nothing is read back yet (it starts at zero), so every output is the same."""
    torch.manual_seed(0)
    old = lively(small(expand=256, active=8, words=50, in_proj=True))
    new = SLM(small(expand=256, active=8, words=50, in_proj=True, slots=3, feed=True)).double().eval()
    new.load_state_dict({k: old.state_dict().get(k, v) for k, v in new.state_dict().items()})
    idx = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        new.says.bias.fill_(3.0)  # even if every slot of every pass were taken for a thought
        assert torch.equal(old(idx)[0], new(idx)[0])
    assert new.n_params() - old.n_params() == 3 * (48 + 1) + 3 * 48
    aims = SLM(small(expand=256, active=8, words=50, in_proj=True, slots=3, feed=True, point=16)).double().eval()
    state = aims.state_dict()
    aims.load_state_dict({k: v if k.startswith("says") else new.state_dict().get(k, v) for k, v in state.items()})
    with torch.no_grad():
        aims.says.bias.fill_(3.0)  # and if every pass pointed somewhere
        assert torch.equal(old(idx)[0], aims(idx)[0])
    assert aims.n_params() - new.n_params() == (48 + 1) + 2 * 16 * 48 + 16 * 48 + 2 * 48


def plain_loss(m, idx, weight, think, p_seq, thoughts, slot_weight, sheets=None, load_at=None, points=None, point_weight=1.0):
    """`SLM.loss` written out the obvious way: every pass's logits kept, autograd doing the rest."""
    explore = (torch.rand(len(idx), 1) < p_seq) | (think & (torch.rand(idx.shape) < 0.25))
    at = torch.nn.functional.pad(thoughts[..., 1:], (0, 1), value=-1)
    aim = None if points is None else torch.nn.functional.pad(points[..., 1:], (0, 1), value=-1)
    spent = []
    sets = None if sheets is None else m.write_sets(sheets, spent=spent)
    h, stop, ran, table, *keys = m(idx, explore=explore, deep=True, sets=sets, load_at=load_at, spent=spent, thoughts=at, points=aim)
    whole = h
    y, w, R = idx[:, 1:], weight[:, 1:], len(h)
    lsm = torch.log_softmax(h[:, :, :-1] @ table.T, -1)                      # (R, B, T - 1, V)
    ce = -lsm.gather(-1, y.expand(R, -1, -1)[..., None])[..., 0]
    step = at[..., :-1].permute(1, 0, 3, 2)                                  # (R - 1, B, T - 1, slots)
    said = torch.cat((-lsm[:-1].gather(-1, torch.where(step[..., :1] >= 0, step[..., :1], y[..., None]))[..., 0], ce[-1:]))
    for k in range(1, m.c.slots):
        more = torch.log_softmax(m.slot(h[:-1, :, :-1], k) @ table.T, -1).gather(-1, step[..., k:k + 1].clamp(min=0))[..., 0]
        said = said - slot_weight * torch.cat((more * (step[..., k] >= 0), torch.zeros_like(ce[-1:])))
    ran, real = ran[:, :, :-1], y != PAD
    used = (ran & (w > 0)) | (explore[:, :-1] & real)
    tok = ((said * used * ran).sum(0) / ran.sum(0) * w).sum() / w.sum()
    if points is not None:  # a pass that points: both ends of the stretch, among the positions of its window
        for b, r, t in (aim[:, :, 0] >= 0).nonzero().tolist():
            lo = max(t // m.c.chunk - 1, 0) * m.c.chunk
            score = torch.log_softmax(m.aim(whole[r, b, t]).view(2, -1) @ keys[0][b, lo:t + 1].T / math.sqrt(m.c.point), -1)
            miss = -score[0, aim[b, r, 0, t] - lo] - score[1, aim[b, r, 1, t] - lo]
            tok = tok + point_weight * miss * ran[r, b, t] / ran[:, b, t].sum() * w[b, t] / w.sum()
    target = ((ce * used)[:-1] - (ce * used)[-1] <= 0.1).double()
    gate = (explore[:, :-1] & real).double().expand(R - 1, -1, -1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    halt = (bce(stop[:-1, :, :-1], target, reduction="none") * gate).sum() / gate.sum().clamp(min=1)
    out = tok + 0.5 * halt
    if m.c.feed:
        want = (step >= 0).double()
        if points is not None:
            want = torch.cat((want, (aim[:, :, 0, :-1] >= 0).transpose(0, 1)[..., None].double()), -1)
        each = bce(m.says(h[:-1, :, :-1]), want, reduction="none")
        late = each[..., 1:] * want[..., :1]
        each = torch.cat((each[..., :1], slot_weight * late[..., :m.c.slots - 1], point_weight * late[..., m.c.slots - 1:]), -1)
        out = out + 0.5 * (each.sum(-1) * used[:-1]).sum() / used[:-1].sum().clamp(min=1)
    if sheets is not None:
        out = out + 0.3 * sum(spent) / ((idx != PAD).sum() + (sheets != PAD).sum())
    return out


@pytest.mark.parametrize("slots, p_seq, point", [(1, 1.0, 0), (1, 0.5, 0), (2, 0.5, 0), (3, 0.0, 0), (2, 0.5, 16), (1, 1.0, 8)])
def test_the_loss_is_the_plain_computation(slots, p_seq, point):
    """The training loss scores every pass in one head that forms its own gradient block by block
    and keeps no logits, and the key expansion's top-k has a backward of its own. In 64 bits the
    loss and every gradient must be those of the same loss written out plainly."""
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=slots, feed=True, point=point))
    with torch.no_grad():
        m.fed.normal_(std=0.5)
    points = places(3, m.c.max_loops - 1, 64, 16) if point else None
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = torch.randint(1, 256, (3, 2, 32)), torch.tensor([[5, 40], [20, -1], [-1, -1]])
    sheets[0, 1, 16:], sheets[1, 1], sheets[2] = PAD, PAD, PAD
    weight, think = torch.rand(3, 64, dtype=torch.double) * (idx != PAD), torch.rand(3, 64) < 0.3
    thoughts = torch.where(torch.rand(3, m.c.max_loops - 1, slots, 64) < 0.15, torch.randint(0, 256, (3, m.c.max_loops - 1, slots, 64)), -1)
    got = []
    for loss in (lambda: m.loss(idx, weight, think, sheets, load_at, p_seq, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50,
                                points=points, point_weight=5.0)[0],
                 lambda: plain_loss(m, idx, weight, think, p_seq, thoughts, 3.0, sheets, load_at, points, 5.0)):
        m.zero_grad()
        torch.manual_seed(1)  # the same positions explore both times
        out = loss()
        out.backward()
        got.append((out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    assert got[0][0] == pytest.approx(got[1][0], abs=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[1][1].items():
        assert torch.allclose(got[0][1][name], grad, atol=1e-11 * max(1.0, grad.abs().max().item())), name
    assert sum(g.abs().sum() for g in got[0][1].values()) > 0


def test_the_top_units_of_a_key_have_the_gradient_of_the_plain_product():
    """The key expansion keeps the strongest units of q R^T. Its backward reads only the rows of R
    it chose; the gradient must be the plain product's."""
    torch.manual_seed(0)
    mem = Overlay(small(expand=256, active=8)).double()
    q = torch.randn(3, 5, 32, dtype=torch.double, requires_grad=True)
    idx, val = mem.code(q)
    weight = torch.randn_like(val)
    (val * weight).sum().backward()
    top, at = (q @ mem.R.T).topk(9, dim=-1)
    plain = torch.autograd.grad((torch.nn.functional.normalize(top[..., :-1] - top[..., -1:], dim=-1) * weight).sum(), q)[0]
    assert torch.equal(idx, at[..., :-1]) and torch.allclose(q.grad, plain, atol=1e-13)


def test_loading_a_set_matches_between_training_and_inference():
    """Training adds a loaded memory set from a given token on; the harness adds it to the live
    overlay just before feeding that token. Both must give the same model outputs."""
    torch.manual_seed(1)
    m = lively(small(expand=256, active=8))
    idx = torch.randint(0, 256, (3, 64))
    load_at = torch.tensor([[5, 9], [20, -1], [37, 5]])  # two in one chunk; one never loaded; two chunks
    with torch.no_grad():
        sheets = torch.randint(0, 256, (3, 2, 48))  # three chunks each, written one after another
        sheets[0, 1, 20:], sheets[1, 1] = PAD, PAD  # one is shorter, one is an empty slot
        sets = m.write_sets(sheets)
        assert torch.equal(sets[2, 0], m.write_set(sheets[2, :1])[0]) and torch.equal(sets[2, 0], m(sheets[2, :1])[1]["dM"][0])
        assert torch.equal(sets[0, 1], m.write_set(sheets[0, 1:, :32])[0]) and not sets[1, 1].any()
        chunked, info = m(idx, sets=sets, load_at=load_at)
        plain, _ = m(idx)
    st = m.init_state(3, "cpu")
    stepped = []
    for t in range(idx.shape[1]):
        for b, s in (load_at == t).nonzero().tolist():
            st["dM"][b] += sets[b, s]
        stepped.append(m.step(idx[:, t], st))

    assert torch.allclose(chunked, torch.stack(stepped, 1), atol=1e-9)
    assert torch.allclose(info["dM"], st["dM"], atol=1e-9)
    assert torch.allclose(chunked[1, :20], plain[1, :20], atol=1e-9)        # nothing changes before a load
    assert not torch.allclose(chunked[1, 20:32], plain[1, 20:32], atol=1e-3)  # and it does from the load on


def test_overlay_stores_and_overwrites():
    torch.manual_seed(0)
    c = small()
    mem = Overlay(c)
    k = torch.linalg.qr(torch.randn(c.dk, c.dk))[0][None, :8]  # 8 orthonormal keys
    g = torch.ones(1, 8, 1)
    v1, v2 = torch.randn(1, 8, c.dv), torch.randn(1, 8, c.dv)
    with torch.no_grad():
        dM = mem.consolidate(torch.zeros(1, c.dk, c.dv), k, k, v1, g)
        assert torch.allclose(k @ dM, v1, atol=1e-5)
        dM = mem.consolidate(dM, k, k, v2, g)  # same keys, new values: the old binding is replaced
        assert torch.allclose(k @ dM, v2, atol=1e-5)
        dup = k[:, :1].expand(1, 4, -1)        # four writes to one key settle on their mean
        dM = mem.consolidate(torch.zeros(1, c.dk, c.dv), dup, dup, v1[:, :4], g[:, :4])
        assert torch.allclose(dup[:, :1] @ dM, v1[:, :4].mean(1, keepdim=True), atol=1e-5)


def test_sparse_recall_matches_dense():
    """Expanded key codes are read as a weighted row lookup; values and gradients must equal the
    plain matrix product on the same codes written out in full."""
    torch.manual_seed(0)
    mem = Overlay(small(expand=256, active=8))
    q = torch.nn.functional.normalize(torch.randn(2, 3, 5, mem.q.out_features), dim=-1).requires_grad_()
    dM = torch.randn(2, 3, 256, mem.v.out_features, requires_grad=True)
    z = mem.code(q)
    assert z[0].shape == (2, 3, 5, 8) and torch.allclose(z[1].norm(dim=-1), torch.ones(2, 3, 5))
    weight = torch.randn(2, 3, 5, dM.shape[-1])
    sparse = torch.autograd.grad((mem.recall(z, dM) * weight).sum(), (q, dM), retain_graph=True)
    full = torch.autograd.grad(((mem.dense(z) @ dM) * weight).sum(), (q, dM))
    assert torch.allclose(mem.recall(z, dM), mem.dense(z) @ dM, atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(sparse, full))


@pytest.mark.parametrize("vocab", [Vocab(), WORDS], ids=["bytes", "words"])
def test_stream_replays_expert_traces(vocab):
    """The inference-side parser, fed the expert's own tokens, reproduces every recorded tool result."""
    for seed in range(30):
        conv = conversation(random.Random(seed), 1024, 128, vocab)
        s = Stream(MemFS(), dict.fromkeys(conv.sheets), vocab)
        assert s.next_token(PAD) == BOS
        for t in conv.turns:
            s.fs.files = dict(t.fs_before)
            s.user(t.prompt)
            assert [s.next_token(tok) for tok in t.toks] == t.toks
            assert s.idle and not s.truncated
            assert vocab.dec(s.answer) == t.answer and s.fs.files == t.fs_after


def test_tools_stay_inside_the_sandbox(tmp_path):
    fs = DirFS(tmp_path / "box")
    (tmp_path / "secret.txt").write_text("s")
    (tmp_path / "box" / "link.txt").symlink_to(tmp_path / "secret.txt")
    for bad in ("../secret.txt", "/etc/passwd", "a/b", ".hidden", ""):
        assert execute(fs, READ, enc(bad)) == (False, "bad name")
        assert execute(fs, WRITE, enc(bad) + [SEP] + enc("x")) == (False, "bad name")
    assert execute(fs, READ, enc("link.txt")) == (False, "no file")
    assert execute(fs, WRITE, enc("link.txt") + [SEP] + enc("x")) == (False, "no file")
    assert (tmp_path / "secret.txt").read_text() == "s"

    assert execute(fs, WRITE, enc("a.txt") + [SEP] + enc("hi")) == (True, "ok")
    assert execute(fs, APPEND, enc("a.txt") + [SEP] + enc("yo")) == (True, "ok")
    assert execute(fs, READ, enc("a.txt")) == (True, "hi\nyo")
    assert execute(fs, LS, []) == (True, "a.txt")
    assert execute(fs, READ, enc("nope.txt")) == (False, "no file")
    assert execute(fs, WRITE, enc("a.txt")) == (False, "bad args")


def test_word_tokens_round_trip():
    v = Vocab("the cat sat a i s t said notes to".split())
    the, cat, sat, a, i, s, t, said, notes, to = range(VOCAB, VOCAB + 10)
    assert v.enc("The cat sat.") == [CAP, the, cat, sat, ord(".")]
    assert v.enc('I said, "the cat\'s" to the dog') == [CAP, i, said, ord(","), 32, ord('"'), the, cat, ord("'"), s,
                                                         ord('"'), 32, to, the, 32, *b"dog"]
    assert v.enc("notes2.txt") == [notes, *b"2.txt"] and v.enc("a.txt")[0] == a
    assert v.enc("x2cat THE") == list(b"x2cat THE")          # glued to a digit; all capitals
    assert Vocab().enc("the cat") == list(b"the cat")
    r = random.Random(0)
    alphabet = ["the", "cat", "The", "Cat", "I", "s", "t", "dog", "A", "CAT", " ", " ", " ", "\n", '"', "'", ".", ",", "(", ")", "2", "-", "é", "x"]
    for _ in range(3000):
        text = "".join(r.choice(alphabet) for _ in range(r.randint(0, 12)))
        assert v.dec(v.enc(text)) == text
    assert v.dec([BOS] + v.enc("the cat") + [EOT] + v.enc("the")) == "<bos>the cat<eot>the"


def test_sets_are_stored_small_and_sheets_can_be_long(tmp_path):
    torch.manual_seed(0)
    m = lively(small(expand=256, active=8)).float()
    short, long = ingest(m, "sun color is yellow"), ingest(m, "sun color is yellow\n" * 9, sweeps=2)  # 20 and 181 tokens
    assert short.shape == long.shape == (256, 16) and not torch.allclose(short, long)
    sets = SetDir(tmp_path)
    sets["sun"] = short
    back = sets["sun"]
    assert (back - short).abs().max() <= short.abs().max() / 14 + 1e-6      # within half a step of 4 bits
    assert (tmp_path / "sun.pt").stat().st_size < short.numel() * 4 / 4     # well under a quarter of float32
    assert "sun" in sets and sets.names() == ["sun"]


def test_token_table_is_kept_only_while_its_weights_stand_still():
    m = SLM(small(words=5)).eval()
    with torch.no_grad():
        first = m.table()
        assert m.table() is first
        m.vocab.mul_(2)                                   # an edit in place is noticed
        second = m.table()
        assert not torch.equal(first, second) and torch.equal(second[VOCAB:], m.word(m.vocab))
        assert m.double().table().dtype == torch.float64  # so is a change of type
    assert m.table().requires_grad                        # with gradients on it is always rebuilt
    m.train()
    with torch.no_grad():
        assert m.table() is not m.table()                 # and never kept while training


def test_thoughts_follow_the_links_and_sit_on_the_answer():
    """A chain question's thoughts are what follows from the stated atom, one rule at a time, as
    far as the loop has passes for; they are packed onto the first token of the answer. An atom
    that takes several tokens is thought of in full, SLOTS tokens to a pass, a token in each slot,
    and the question still fits the window. Some chains are longer than the three links a four-pass loop
    could follow."""
    chains, several, deep, spelled, longest = 0, 0, 0, 0, 0
    for seed in range(40):
        conv = conversation(random.Random(seed), 1024, 128, WORDS)
        packed, n = pack(conv, 1024), 1
        thoughts, points = packed[4:4 + STEPS * SLOTS].reshape(STEPS, SLOTS, -1), packed[4 + STEPS * SLOTS:].reshape(STEPS, POINT, -1)
        for t in conv.turns:
            first = n + t.mask.index(1)
            for at, chain in t.trace.items():  # each chain sits on its token of the answer, a pass for each item
                assert 0 < len(chain) <= STEPS and all(0 < len(item) <= SLOTS for item in chain)
                mine = thoughts[:, :, first + at]
                assert all(tuple(mine[r, :len(item)]) == item for r, item in enumerate(chain))
                assert (mine >= 0).sum() == sum(map(len, chain))
                assert (points[:, 0, first + at] >= 0).sum() == len(t.spots.get(at, ()))
                for r, (i, j) in enumerate(t.spots.get(at, ())):  # a pass that points names its step's first and last token, in the window
                    assert tuple(points[r, :, first + at]) == (n + i, n + j) and tuple(t.toks[i:i + SLOTS][:j - i + 1]) == chain[r]
                    assert ((first + at - 1) // 128 - 1) * 128 <= n + i <= n + j < first
                    longest = max(longest, j - i + 1)
                assert packed[0, first + at] == WORDS.enc(t.answer)[at] and WORDS.dec(t.toks[t.mask.index(1):-1]) == t.answer
            if task_name(t.tid) in ("chain", "chain_multi"):
                *rules, stated, asked = t.prompt.rstrip("?").split(". ")
                nxt, at, trace = dict(rule[3:].split(" then ") for rule in rules), stated.split(" is ")[0], list(t.trace.get(0, ()))
                multi, spots = task_name(t.tid) == "chain_multi", list(t.spots.get(0, ()))
                assert bool(spots) == (multi and bool(trace))  # chains through names of several tokens point; a pass a step
                while trace:
                    was, at = at, nxt[at]
                    name = WORDS.enc(at)
                    if multi:  # the step's first tokens, and where it stands in the rule that leads to it
                        i, j = spots.pop(0)
                        assert trace.pop(0) == tuple(name[:SLOTS]) and t.toks[i:j + 1] == name
                        assert WORDS.dec(t.toks[1:j + 1]).endswith(f"if {was} then {at}")
                        spelled += len(name) > 1
                    while name and not multi:  # every token of the atom, in order, SLOTS to a pass
                        assert trace.pop(0) == tuple(name[:SLOTS])
                        name = name[SLOTS:]
                deep += len(t.trace.get(0, ())) > 3
                goal = asked[3:-5]
                assert (at == goal) == (t.answer == "yes") and (at == goal or at not in nxt)  # stopped only where it must
                assert len(t.toks) <= 128
                chains += 1
                several += any(len(WORDS.enc(x)) > 1 for x in nxt)
            if task_name(t.tid) == "deref_multi":
                *stmts, asked = t.prompt.rstrip("?").split(". ")
                ref, at, trace, spots = dict(st.split("=") for st in stmts), asked, list(t.trace.get(0, ())), list(t.spots.get(0, ()))
                assert len(spots) == len(trace)
                while trace:
                    was, at = at, ref[at]
                    i, j = spots.pop(0)
                    assert trace.pop(0) == tuple(WORDS.enc(at)[:SLOTS]) and t.toks[i:j + 1] == WORDS.enc(at)
                    assert WORDS.dec(t.toks[1:j + 1]).endswith(f"{was}={at}")
                assert ref[at] == t.answer and len(t.toks) <= 128
                several += 1
            n += len(t.toks)
        assert (thoughts >= 0).sum() == sum(len(item) for t in conv.turns for chain in t.trace.values() for item in chain)
    assert chains > 50 and several > 30 and deep > 8 and spelled > 15 and longest > 4


def test_chain_questions_cannot_be_answered_from_their_two_ends():
    """Saying yes whenever the stated atom leads somewhere and the asked atom follows from
    something must be little better than a coin: most "no" questions look like that too."""
    r, right, n, hard = random.Random(0), 0, 0, 0
    w = World(r, 0, WORDS)
    for multi in (False, True):
        for _ in range(400):
            prompt, answer, kind, _, _ = chain(w, multi)
            *rules, stated, asked = prompt.rstrip("?").split(". ")
            nxt = dict(rule[3:].split(" then ") for rule in rules)
            looks = stated[:-8] in nxt and asked[3:-5] in nxt.values()
            assert kind.endswith(", hard") == (answer == "no" and looks)
            right, n, hard = right + ((answer == "yes") == looks), n + 1, hard + kind.endswith(", hard")
    assert right / n < 0.62 and hard / n > 0.35


def test_rules_with_two_things_are_answered_by_what_follows_and_not_by_the_links_alone():
    """`both`: the answer is whether the asked atom follows from everything the prompt says is
    true, worked out here from the prompt's text alone; the path is that working in order (each
    step follows from the stated atom, what the path has so far and what is said); and neither
    the two ends nor the links without their second things tell the answer."""
    r, n, ends, links, kinds, deep = random.Random(0), 1500, 0, 0, Counter(), 0
    w = World(r, 0, WORDS)
    for _ in range(n):
        prompt, answer, kind, path, met = both(w)
        *stmts, stated, asked = prompt.rstrip("?").split(". ")
        a, b = stated[:-8], asked[3:-5]
        rules = [(set(st[3:].split(" then ")[0].split(" and ")), st.split(" then ")[1]) for st in stmts if st.startswith("if ")]
        said = {st[:-8] for st in stmts if st.endswith(" is true")}
        assert len(rules) + len(said) == len(stmts) and len(WORDS.enc(prompt)) <= 120

        def closure(true, whole=True):
            while True:
                more = {y for need, y in rules if (need <= true if whole else need & true)} - true
                if not more:
                    return true
                true = true | more
        assert (b in closure(said | {a})) == (answer == "yes")
        have = said | {a}
        for step in path:  # each step is the one thing that now follows, or a second thing the next step needs
            assert step not in have and any(need <= have and y == step for need, y in rules)
            have.add(step)
        assert len(path) <= STEPS and (not path or answer == "no" or path[-1] == b)
        if answer == "no":  # where the path stops, nothing more follows from where it stands
            assert not any((path[-1] if path else a) in need and need <= closure(have) and y not in have for need, y in rules)
        assert met["worked"] == sum(step in {y for need, y in rules if len(need) == 1 and need <= said} for step in path)
        nxt = {x for need, _ in rules for x in need}
        looks, linked = a in nxt and b in {y for _, y in rules}, b in closure({a}, False)
        blocked = kind == "no, a rule lacks its second thing"
        assert blocked == (answer == "no" and linked)  # the links lead from the stated atom to the asked one, and it does not follow
        ends, links = ends + ((answer == "yes") == looks), links + ((answer == "yes") == linked)
        kinds[kind.split(",")[0] + (" blocked" if blocked else "")] += 1
        deep += len(path) >= 4
    assert ends / n < 0.62 and 0.68 < links / n < 0.8, (ends / n, links / n)
    assert kinds["no blocked"] / n > 0.2 and 0.4 < kinds["yes"] / n < 0.5 and deep > 100, (kinds, deep)


def test_passages_use_listed_words_and_hold_their_answers():
    """Plain-English questions are made of words on the list (nothing is spelled out), the answer
    to a who / what / where question stands in the passage, and yes and no are as common."""
    r, yes, no = random.Random(0), 0, 0
    w = World(r, 0, WORDS)
    for _ in range(600):
        w.trace = {}
        prompt, policy = t_passage(w)
        answer = policy(None)
        if answer in ("yes", "no"):  # its thoughts are words of the passage: what it says about the thing asked
            assert 1 <= len(w.trace[0]) <= STEPS and all(WORDS.dec(list(item)).strip() in prompt[:prompt.rindex(". ") + 1].lower() for item in w.trace[0])
        assert all(word.lower() in WORDS for word in re.findall("[A-Za-z]+", prompt)) and len(WORDS.enc(prompt)) <= 64
        passage = prompt[:prompt.rindex(". ") + 1]
        yes, no = yes + (answer == "yes"), no + (answer == "no")
        assert answer in ("yes", "no") or answer in passage
        if " gave the " in prompt and "have the" in prompt.lower():  # asked of a thing that changed hands
            giver, thing, taker = re.search(r"(\w+) gave the (\w+) to (\w+)\.", prompt).groups()
            asked = re.search(r"oes (\w+) have the (\w+)\?", prompt).groups()
            if asked[1] == thing and asked[0] in (giver, taker):
                assert answer == ("yes" if asked[0] == taker else "no")
    assert 80 < yes < 160 and 80 < no < 160 and abs(yes - no) < 50  # two questions in five are yes / no


def test_every_digit_of_a_variable_answer_is_found_through_the_chain():
    """Each token of the number has the chain of variables as its thoughts, and `deref_alike` asks
    only for a two-digit number that another number in the prompt starts like."""
    w = World(random.Random(0), 0, WORDS)
    for task in (t_deref, t_deref_alike) * 150:
        w.trace, w.spots = {}, {}
        prompt, policy = task(w)
        answer = policy(None)
        *stmts, asked = prompt.rstrip("?").split(". ")
        ref = dict(st.split("=") for st in stmts)
        at, path = asked, []
        while not ref[at].isdigit():
            at = ref[at]
            name = WORDS.enc(at)
            path += [tuple(name[:SLOTS])] if w.spots else [tuple(name[i:i + SLOTS]) for i in range(0, len(name), SLOTS)]
        assert ref[at] == answer
        assert w.trace == ({i: tuple(path) for i in range(len(WORDS.enc(answer)))} if path else {})
        assert not w.spots or w.spots.keys() == w.trace.keys()
        if task is t_deref_alike:
            assert len(answer) == 2 and any(v != answer and v[0] == answer[0] for v in ref.values() if v.isdigit())


def test_questions_that_have_to_be_told_apart_are_tasks_of_their_own():
    """`who`, `color` and `where` ask what has to be told apart from others of its kind by the thing
    asked about (several people have or like something; a colour that stands before its thing,
    with another colour about; two places that start with the same word), and `passage` leaves
    those questions to them. A name and a colour are thought of after the thing."""
    w = World(random.Random(0), 0, WORDS)

    def ask(task):
        w.trace = {}
        prompt, policy = task(w)
        answer, said = policy(None), prompt[:prompt.rindex(". ") + 1]
        q, thoughts = prompt[len(said) + 1:].lower(), [WORDS.dec(list(item)).strip() for item in w.trace.get(0, ())]
        x = q.split()[-1].rstrip("?")
        assert (answer in said or answer in ("yes", "no")) and len(WORDS.enc(prompt)) <= 64
        if q.startswith("who"):
            assert thoughts[0] == x and thoughts[-1] == answer.lower()
            return "who", len(re.findall(" likes " if "likes" in q else " has an? ", said)) > 1
        if q.startswith("what color"):
            assert thoughts == [x]
            return "color", bool(re.search(rf" has an? \w+ {x}\.", said)) and len(re.findall(r" has an? \w+ \w+\.|The \w+ is \w+\.", said)) > 1
        if q.startswith("where"):
            return "where", len(re.findall(rf"The \w+ is {answer.split()[0]} ", said)) > 1
        return "", False

    for _ in range(300):
        assert ask(t_who) == ("who", True) and ask(t_color) == ("color", True) and ask(t_where) == ("where", True)
        assert not ask(t_passage)[1]

def test_a_pass_is_scored_against_its_thought():
    torch.manual_seed(0)
    m = SLM(small())
    idx, ones = torch.randint(0, 256, (2, 32)), torch.ones(2, 32)
    none = torch.full((2, 2, 1, 32), -1)
    plain = m.loss(idx, ones, ones.bool(), p_seq=1.0)[0]
    assert torch.allclose(plain, m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=none)[0])  # no thoughts, no change
    with torch.no_grad():
        h, _, _, table = m(idx, explore=ones.bool(), deep=True)
    said = torch.log_softmax(h[0, 0, 4] @ table.T, -1)  # the first pass, predicting the token at position 5
    one = none.clone()
    one[0, 0, 0, 5] = 7  # that pass should say token 7 there instead
    moved = m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=one)[0]
    assert torch.allclose(moved - plain, (said[idx[0, 5]] - said[7]) / 3 / 62, atol=1e-6)  # 3 passes, 62 scored tokens


def test_a_pass_can_say_several_tokens():
    """A thought of several tokens is one pass: the first is read where the token is, each other
    one from its own slot, and each adds its loss."""
    torch.manual_seed(0)
    m = SLM(small(slots=3))
    idx, ones = torch.randint(0, 256, (2, 32)), torch.ones(2, 32)
    one = torch.full((2, 2, 3, 32), -1)
    one[0, 0, 0, 5] = 7
    first = m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=one)[0]
    one[0, 0, 2, 5] = 9  # and token 9 in the third slot
    with torch.no_grad():
        h, _, _, table = m(idx, explore=ones.bool(), deep=True)
    third = torch.log_softmax(m.slot(h[0, 0, 4], 2) @ table.T, -1)
    assert torch.allclose(m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=one)[0] - first, -third[9] / 3 / 62, atol=1e-6)
    assert not torch.allclose(m.slot(h[0, 0, 4], 2), h[0, 0, 4]) and torch.allclose(m.slot(h[0, 0, 4], 2).norm(), h[0, 0, 4].norm())
