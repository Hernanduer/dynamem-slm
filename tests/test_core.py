import math
import random
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from slm.harness import DirFS, MemFS, SetDir, Stream, execute, ingest, run
from slm.model import SLM, Config, Overlay, grow, load, save
from slm.tasks import POINT, SLOTS, STEPS, World, bigger, both, chain, conversation, pack, t_add, t_arith, t_color, t_deref, t_deref_alike, t_mul, t_passage, t_sort, t_str, t_sub, t_where, t_who, task_name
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


def test_a_model_takes_more_words_and_keeps_the_ones_it_has(tmp_path):
    torch.manual_seed(0)
    m = SLM(small(words=3)).eval()
    m.tok = Vocab(["sun", "is", "yellow"])
    more = grow(m, ["moon", "is", "pale", "moon"])
    assert more.tok.words == ["sun", "is", "yellow", "moon", "pale"] and more.c.words == 5
    assert more.n_params() == m.n_params()  # the table is memory, not base weights
    assert torch.equal(more.vocab[:3], m.vocab) and not more.training
    assert not torch.equal(more.vocab[3], more.vocab[4])  # the new ones start near the old ones' mean, and apart
    assert (more.vocab[3:] - m.vocab.mean(0)).norm(dim=1).max() < m.vocab.std(0).norm()
    text = "sun is yellow"
    assert more.tok.enc(text) == m.tok.enc(text)  # text without the new words encodes as it did
    idx = torch.tensor([m.tok.enc(text) + [PAD] * 13])
    assert torch.allclose(more(idx)[0][..., :VOCAB + 3], m(idx)[0], atol=1e-5)  # and the old tokens score as they did
    assert len(more.tok.enc("moon is pale")) == 3 and len(m.tok.enc("moon is pale")) > 3
    save(more, tmp_path)
    assert load(tmp_path / "model.pt").tok.words == more.tok.words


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


def test_a_place_can_be_pointed_at_by_what_follows_it():
    """`ahead`: a place's key also holds what stands one and two places after it. It starts at
    nothing; once it holds something the scores of a pass change, but never with a token that
    comes after the pass (a place just before it has less after it); and whole conversations
    and a token per call point at the same places."""
    from dataclasses import replace
    torch.manual_seed(4)
    plain = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16))
    m = SLM(replace(plain.c, ahead=True)).double().eval()
    assert m.n_params() - plain.n_params() == 2 * 16 * 48
    m.load_state_dict({**m.state_dict(), **plain.state_dict()})
    idx = torch.randint(0, 256, (3, 64))
    b, t = torch.tensor([0, 1, 2]), torch.tensor([40, 17, 5])  # a row each: what is changed after one pass must not come before another
    with torch.no_grad():
        def scores(model, tokens):
            x, _ = model._open(tokens)
            place = torch.nn.functional.rms_norm(x, x.shape[-1:])
            return model.aims(place[b, t], model.spots(place), b, t)[0]
        was = scores(plain, idx)
        assert torch.allclose(scores(m, idx), was, atol=1e-12) and torch.allclose(m(idx)[0], plain(idx)[0], atol=1e-12)
        m.after.weight.normal_(std=0.3)
        now = scores(m, idx)
        seen = torch.isfinite(was)
        assert not torch.allclose(now[seen], was[seen], atol=1e-3)
        other = idx.clone()
        for row, at in zip(b.tolist(), t.tolist()):
            other[row, at + 1:] = (idx[row, at + 1:] + 7) % 256  # what comes after a pass is nothing it can point by
        after = scores(m, other)
        assert torch.equal(torch.isfinite(after), seen) and torch.allclose(after[seen], now[seen], atol=1e-12)
        said, aimed = [], []
        chunked = m(idx, said=said, aimed=aimed)[0]
    st, own = m.init_state(3, "cpu"), []
    stepped = []
    for k in range(idx.shape[1]):
        got = []
        stepped.append(m.step(idx[:, k], st, aimed=got))
        own.append(got)
    assert torch.allclose(chunked, torch.stack(stepped, 1), atol=1e-9)
    for r in range(len(aimed)):
        assert torch.equal(aimed[r], torch.cat([own[k][r] for k in range(idx.shape[1])], 1))


def test_a_chain_with_two_thing_rules_points_at_its_next_step():
    """`laid`: a chain of `both` starts with a pass that says the thing the question gives; each
    pass points at the word its next step says, in the statement that step is read off; the
    last pass, and the pass before `nothing p`, point nowhere, and the rows of a conversation
    say so. The whole chain still fits the loop."""
    from slm.tasks import NOWHERE, STEPS, both, laid, t_chain_and
    r, seen = random.Random(5), Counter()
    w = World(r, 0, WORDS)
    for _ in range(300):
        prompt, answer, kind, path, met = both(w)
        if not path:
            assert laid(w, prompt, path, met) == ([], None, [])
            continue
        steps, spots, what = laid(w, prompt, path, met)
        toks = WORDS.enc(prompt)
        assert steps == [met["start"]] + path and f"{steps[0]} is true. is " in prompt and len(steps) <= STEPS
        assert spots is not None and len(spots) == len(steps) == len(what) and spots[-1] == NOWHERE
        for pl, step, does in zip(spots, steps[1:], what[1:]):
            if pl == NOWHERE:
                assert str(step).startswith("nothing ")
            else:
                assert WORDS.dec(toks[pl[0]:pl[1] + 1]).strip() == str(step).split()[0]
                body = prompt[:prompt.rindex(". ", 0, prompt.rindex(". is "))]
                assert len(WORDS.enc(body)) > pl[1]  # it stands in the statements, not in the question
            seen[does.split(",")[0].split(":")[0]] += 1
    assert min(seen["a plain rule"], seen["the second thing of the next rule"], seen["what the second thing follows from"], seen["nothing gives the second thing"]) > 20, seen
    w = World(random.Random(6), 0, WORDS)
    while True:
        w.trace, w.spots = {}, {}
        t_chain_and(w)
        if w.spots and any(pl == NOWHERE for pl in w.spots[0][:-1]) and len(w.trace[0]) > 2:
            break
    assert len(w.spots[0]) == len(w.trace[0])


def test_a_question_about_the_word_before_points_at_its_answer():
    """`answered`: "what gives p?" and "what goes with x?" think one pass, which says the asked
    thing and points at the answer where it stands in the statements, or nowhere for "nothing"."""
    from slm.tasks import NOWHERE, answered, before, t_gives, t_with
    w, seen = World(random.Random(11), 0, WORDS), Counter()
    for i in range(300):
        form = ("gives", "with")[i % 2]
        prompt, answer, kind = before(w, form)
        got = answered(w, prompt, answer, form)
        if got is None:
            continue
        (said_,), (pl,) = got
        assert prompt.endswith(f" {said_}?")
        if answer == "nothing":
            assert pl == NOWHERE and ("no rule" in kind or "in no rule" in kind)
        else:
            toks = WORDS.enc(prompt)
            assert WORDS.dec(toks[pl[0]:pl[1] + 1]).strip() == answer
            near = WORDS.dec(toks[max(pl[0] - 1, 0):pl[1] + 3])  # the answer in its rule, beside the asked thing
            assert (f"{answer} then {said_}" in near) if form == "gives" else (f"{answer} and {said_}" in near or f"and {answer} then" in near), near
        seen[kind] += 1
    assert len(seen) == 5 and min(seen.values()) > 10, seen
    for task in (t_gives, t_with):
        w.trace, w.spots = {}, {}
        task(w)
        assert len(w.trace[0]) == len(w.spots[0]) == 1


def test_the_pointer_has_a_place_for_nowhere():
    """`Config.nowhere`: 32 weights, which start at nothing (the model's outputs are those of a
    model without it while every place scores above 0). A pass that should point at nothing is
    scored on choosing it, and trained on such passes alone the model stops pointing there."""
    from torch import nn
    torch.manual_seed(0)
    base = dict(vocab=300, d=32, n_head=2, n_pre=1, n_loop=1, max_loops=3, chunk=16, dk=16, dv=8, slots=2, feed=True, point=8, ahead=True)
    plain, model = SLM(Config(**base)), SLM(Config(nowhere=True, **base))
    assert model.n_params() == plain.n_params() + 8 and float(model.none.detach().abs().sum()) == 0
    nn.init.normal_(plain.aim.weight, std=0.5), nn.init.normal_(plain.spot.weight, std=0.5)
    nn.init.constant_(plain.says.bias, 4.0)  # every pass has a thought and points
    model.load_state_dict(plain.state_dict(), strict=False)
    idx = torch.randint(1, 300, (2, 32))
    thoughts, points = torch.full((2, 2, 2, 32), -1), torch.full((2, 2, 2, 32), -1)
    thoughts[:, 0, 0, 20], points[:, 0, :, 20] = 5, 7
    thoughts[:, 1, 0, 20], points[:, 1, :, 20] = 6, -2  # this pass says a step and should point at nothing
    w = torch.ones(2, 32)
    args = dict(thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0)
    a, b = plain.loss(idx, w, w > 0, **args)[0], model.loss(idx, w, w > 0, **args)[0]
    assert float(b.detach()) > float(a.detach())  # the pass that points at nothing is scored now, and not by a model without the place
    opt = torch.optim.Adam(model.parameters(), lr=3e-2)
    for _ in range(60):
        loss = model.loss(idx, w, w > 0, **args)[0]
        opt.zero_grad(), loss.backward(), opt.step()
    assert float(model.none.detach().abs().sum()) > 0
    model.eval()
    with torch.no_grad():
        h, _, _, _, keys = model(idx, thr=1.0, deep=True, thoughts=F_pad_thoughts(thoughts), points=F_pad_points(points))
        rows, at = torch.arange(2), torch.full((2,), 19)
        for r, should in ((0, True), (1, False)):  # the pass that points, and the one that should not
            score, _ = model.aims(h[r][rows, at], keys, rows, at)
            assert bool((score[:, 0].max(-1).values > model.nulls(h[r][rows, at])[:, 0]).all()) == should
            assert bool((model.says(h[r][rows, at])[:, -1] > 0).all())  # the gate says "points" for both: where, or nowhere, is the pointer's to say
    plain.train()  # a model without the place: its gate is taught that the second pass does not point
    opt = torch.optim.Adam(plain.parameters(), lr=3e-2)
    for _ in range(60):
        loss = plain.loss(idx, w, w > 0, **args)[0]
        opt.zero_grad(), loss.backward(), opt.step()
    plain.eval()
    with torch.no_grad():
        h = plain(idx, thr=1.0, deep=True, thoughts=F_pad_thoughts(thoughts), points=F_pad_points(points))[0]
        assert bool((plain.says(h[1][rows, at])[:, -1] < 0).all())


def F_pad_thoughts(t):
    """As `SLM.loss` hands the thoughts to `forward`: each at the position that says it."""
    return torch.nn.functional.pad(t[..., 1:], (0, 1), value=-1)


F_pad_points = F_pad_thoughts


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


def plain_loss(m, idx, weight, think, p_seq, thoughts, slot_weight, sheets=None, load_at=None, points=None, point_weight=1.0, regret=0.0):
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
    steps = torch.cat((step[..., 0] >= 0, torch.zeros_like(ran[:1]))) & ran  # a pass that says a step of a chain counts in full,
    token = (ran & ~steps).double()                                         # and the passes that say the token share its one weight
    share = torch.where(steps, 1.0, token / token.sum(0).clamp(min=1))
    tok = ((said * used * share).sum(0) * w).sum() / w.sum()
    if points is not None:  # a pass that points: both ends of the stretch, among the positions of its window
        for b, r, t in (aim[:, :, 0] >= 0).nonzero().tolist():
            lo = max(t // m.c.chunk - 1, 0) * m.c.chunk
            score = torch.log_softmax(m.aim(whole[r, b, t]).view(2, -1) @ keys[0][b, lo:t + 1].T / math.sqrt(m.c.point), -1)
            miss = -score[0, aim[b, r, 0, t] - lo] - score[1, aim[b, r, 1, t] - lo]
            tok = tok + point_weight * miss * share[r, b, t] * w[b, t] / w.sum()
    gain = ((ce * used)[:-1] - (ce * used)[-1]).detach()  # the nats the later passes buy: a number the gate is taught, not a path for gradients
    target = (gain <= 0.1).double()
    gate = (explore[:, :-1] & real).double().expand(R - 1, -1, -1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    each = bce(stop[:-1, :, :-1], target, reduction="none")
    if regret:  # a stop that costs counts by what it costs, a position by its weight
        each, gate = each * (1 + regret * w * (gain - 0.1).clamp(0, 4)), gate * w
    halt = (each * gate).sum() / gate.sum().clamp(min=1e-6 if regret else 1)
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


@pytest.mark.parametrize("slots, p_seq, point, regret", [(1, 1.0, 0, 0), (1, 0.5, 0, 0), (2, 0.5, 0, 0), (3, 0.0, 0, 0), (2, 0.5, 16, 0), (1, 1.0, 8, 0),
                                                        (2, 0.5, 16, 4.0), (1, 1.0, 0, 2.0)])
def test_the_loss_is_the_plain_computation(slots, p_seq, point, regret):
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
                                points=points, point_weight=5.0, regret=regret)[0],
                 lambda: plain_loss(m, idx, weight, think, p_seq, thoughts, 3.0, sheets, load_at, points, 5.0, regret)):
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
    for seed in range(60):  # enough conversations for a handful of deep chains now that one more task shares the mix
        conv = conversation(random.Random(seed), 1024, 128, WORDS)
        packed, n = pack(conv, 1024), 1
        thoughts, points = packed[4:4 + STEPS * SLOTS].reshape(STEPS, SLOTS, -1), packed[4 + STEPS * SLOTS:].reshape(STEPS, POINT, -1)
        for t in conv.turns:
            first = n + t.start  # where the answer starts: after the prompt, or after the last tool result
            for at, chain in t.trace.items():  # each chain sits on its token of the answer, a pass for each item
                assert 0 < len(chain) <= STEPS and all(0 < len(item) <= SLOTS for item in chain)
                mine = thoughts[:, :, first + at]
                assert all(tuple(mine[r, :len(item)]) == item for r, item in enumerate(chain))
                assert (mine >= 0).sum() == sum(map(len, chain))
                assert (points[:, 0, first + at] >= 0).sum() == sum(i >= 0 for i, _ in t.spots.get(at, ()))  # a pass can point nowhere
                for r, (i, j) in enumerate(t.spots.get(at, ())):  # a pass that points names its step's first and last token, in the window
                    if i < 0:  # ... or points nowhere (`NOWHERE`): the end of a chain with two-thing rules, or before `nothing p`, a question answered "nothing", a file that is not listed
                        assert tuple(points[r, :, first + at]) == (-2, -2) and task_name(t.tid) in ("chain_and", "gives", "with", "exists")
                        continue
                    assert tuple(points[r, :, first + at]) == (n + i, n + j)
                    if task_name(t.tid) == "chain_and":  # each pass points at the first word of the step after its own (`pointed`)
                        assert i == j and t.toks[i] == chain[r + 1][0]
                    elif task_name(t.tid) in ("gives", "with"):  # the one pass says the asked thing and points at the answer (`answered`)
                        assert len(chain) == 1 and WORDS.dec(list(t.toks[i:j + 1])).strip() == t.answer.strip()
                    else:
                        assert tuple(t.toks[i:i + SLOTS][:j - i + 1]) == chain[r] or task_name(t.tid) in ("add", "sub")  # a column's pass says what it works out
                    assert ((first + at - 1) // 128 - 1) * 128 <= n + i <= n + j < first
                    longest = max(longest, j - i + 1)
                assert packed[0, first + at] == WORDS.enc(t.answer)[at] and WORDS.dec(t.toks[t.start:-1]) == t.answer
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


def test_grouped_keys_and_values_are_shared_by_groups_of_query_heads():
    """With `kv_heads` a token has fewer heads of keys and values than of queries: query head i
    reads head i // (h / g). A block built so must compute what a block with a head of keys and
    values for every query head computes when each group's heads are copies; whole conversations
    and token-by-token inference must still agree; and the weights saved are the projections
    left out."""
    from slm.model import Block, rope
    torch.manual_seed(0)
    cfg = small(kv_heads=2)
    C, h, g, hd = cfg.chunk, cfg.n_head, 2, cfg.hd
    few, full = Block(cfg).double(), Block(small()).double()
    wq, wk, wv = few.qkv.weight.detach().split((h * hd, g * hd, g * hd))
    spread = lambda w: w.view(g, hd, -1).repeat_interleave(h // g, 0).flatten(0, 1)
    with torch.no_grad():
        full.qkv.weight.copy_(torch.cat((wq, spread(wk), spread(wv))))
        for a, b in zip((full.proj, full.fc, full.out, full.n1, full.n2), (few.proj, few.fc, few.out, few.n1, few.n2)):
            a.load_state_dict(b.state_dict())
    x, cis = torch.randn(2, 3 * C, cfg.d, dtype=torch.double), rope(0, 3 * C, cfg.hd, "cpu")
    assert torch.allclose(few(x, cis, C), full(x, cis, C), atol=1e-12)
    assert few.keys(x, cis)[1].shape == (2, g, 3 * C, 2 * hd) and full.keys(x, cis)[1].shape == (2, h, 3 * C, 2 * hd)

    m = lively(small(expand=256, active=8, kv_heads=2))
    idx = torch.randint(0, 256, (3, 64))
    with torch.no_grad():
        chunked, st_c = m(idx)
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert torch.allclose(chunked, stepped, atol=1e-9) and torch.allclose(st_c["dM"], st["dM"], atol=1e-9) and st_c["passes"] == st["passes"]
    assert all(kv.shape[2] == g for kv in st["kv"])  # the window keeps g heads a token

    built = dict(expand=4096, words=len(WORDS), in_proj=True, head=32, max_loops=8, slots=2, feed=True, point=32, ahead=True, nowhere=True)  # what train.py builds
    assert SLM(Config(**built)).n_params() == 1_074_318 == 1_063_534 + 2 * 32 * 168 + 32  # the pointer's keys for what follows a place, and its "nowhere"
    assert SLM(Config(**built)).n_params() - SLM(Config(**built, kv_heads=2)).n_params() == 3 * 2 * (6 - 2) * 32 * 168 == 129_024


def test_exists_names_the_asked_file_and_then_looks_for_it_in_the_listing():
    """`exists` thinks after the listing has come back, a lookup a pass: the first pass says the
    asked name's first word and what follows it (a digit, or the dot) and points at them in the
    question; the second says them again and points at them in the listing where exactly that
    name is listed, and at nothing where it is not. The answer is "yes" exactly when the second
    pass has a place."""
    import slm.tasks as T
    from slm.tok import END, RES
    stem, seen = lambda name: name[:-4].rstrip("123"), Counter()
    for seed in range(320):  # enough conversations for every kind of exists turn, whatever else is in the mix
        conv = conversation(random.Random(seed), 1024, 128, WORDS)
        for t in conv.turns:
            if task_name(t.tid) != "exists":
                continue
            asked, res = t.prompt[len("is there a file "):-1], t.toks.index(RES)
            listing = WORDS.dec(t.toks[res + 1:t.toks.index(END, res)]).split()
            two, chain, spots = WORDS.enc(asked)[:2], t.trace.get(0, ()), t.spots.get(0, ())
            assert t.start == len(t.toks) - len(WORDS.enc(t.answer)) - 1 > res and t.answer == ("yes" if asked in listing else "no")
            assert len(chain) == len(spots) == 2 and set(t.trace) <= {0} and all(said == tuple(two) for said in chain)
            (i, j), found = spots
            assert t.toks[i:j + 1] == two and j == i + 1 and i == 1 + len(WORDS.enc("is there a file"))  # in the question
            assert (found == T.NOWHERE) == (asked not in listing)
            if asked in listing:  # in the listing: the whole name stands there
                i, j = found
                assert t.toks[i:j + 1] == two and j == i + 1 and res < i < t.start
                assert WORDS.dec(t.toks[i:i + len(WORDS.enc(asked))]).strip() == asked and WORDS.dec(t.toks[res + 1:i + len(WORDS.enc(asked))]).split()[-1] == asked
            seen[t.answer, min(sum(stem(name) == stem(asked) and name != asked for name in listing), 1)] += 1
    assert all(seen[key] >= 8 for key in (("yes", 0), ("yes", 1), ("no", 0), ("no", 1))), seen


def test_order_comparisons_are_answered_by_following_the_order_and_not_by_their_ends():
    """"is a > b?" is answered from the statements alone (worked out here from the prompt's text),
    its thoughts walk down from a, name by name, to b or to the smallest, and most "no"s cannot
    be told by their ends: a is bigger than someone and b is smaller than someone, as in a
    "yes". A "no" is always a pair the statements settle the other way round."""
    r, kinds, steps, fooled, told = random.Random(0), Counter(), Counter(), Counter(), Counter()
    for _ in range(600):
        prompt, answer, kind, path = bigger(World(r, tok=WORDS))
        *said, ask = prompt.split(". ")
        below = dict(s.split(" > ") for s in said)
        a, b = re.fullmatch(r"is (\w+) > (\w+)\?", ask).groups()
        walk, at = [], a
        while at in below and at != b:
            at = below[at]
            walk.append(at)
        assert path == walk and answer == ("yes" if at == b else "no") and len(below) == len(said) and 1 <= len(path) + (answer == "no") <= STEPS + 1
        up, at = [], b
        while at in below and at != a:
            at = below[at]
            up.append(at)
        assert answer == "yes" or at == a  # a "no" is b > a, never two names nothing relates
        kinds[kind.split(",")[0] + (", hard" if "hard" in kind else "")] += 1
        steps[len(path)] += 1
        told[len(path), answer] += 1
        fooled[answer, a in below and b in below.values()] += 1
    assert 0.4 < kinds["yes"] / 600 < 0.6 and kinds["no, hard"] > 4 * kinds["no"] > 0, kinds
    assert sum(n for k, n in steps.items() if k >= 4) > 60 and steps[STEPS] > 0  # long walks are asked
    assert all(0.35 < told[k, "yes"] / n < 0.65 for k, n in steps.items() if n >= 40), told  # and their length does not tell the answer
    looks_yes = fooled["yes", True] + fooled["no", True]
    assert fooled["no", True] / looks_yes > 0.4  # judging by the two ends is right little more than half the time


def test_a_turn_can_be_scored_by_its_chain_as_well_as_its_answer():
    """`teacher_forced(chains=True)`: the same turns, and a turn is right only if its answer is
    and every chain of thought the data has for it is said whole. A model that says a chain
    wrong loses the turn; a turn without a chain is scored as before."""
    from evaluate import teacher_forced
    from slm.data import as_tensor, fixed_convs
    from slm.tasks import KINDS, unpack
    torch.manual_seed(0)
    m = SLM(Config(d=48, n_head=4, mlp=96, chunk=64, dk=32, dv=16, max_loops=STEPS + 1, slots=2, feed=True, point=2, words=len(WORDS))).eval()
    m.tok = WORDS
    data = as_tensor(fixed_convs(6, 512, 64, "chains", WORDS), 512, 64)
    plain, strict = teacher_forced(m, data)[0], teacher_forced(m, data, chains=True)[0]
    assert {k: v for k, v in plain.items() if k[1]} == {k: v for k, v in strict.items() if k[1]} and sum(v for k, v in plain.items() if k[1]) > 60
    assert all(strict[t, 0] <= plain[t, 0] for t, col in plain if col)
    thinks = {int(t) for t in data[0][:, 2][(unpack(data[0].long())[0][:, 0, 0] >= 0)].unique().tolist()}  # tasks with a chain in these conversations
    assert len(thinks) > 5 and all(strict[t, 0] == plain[t, 0] for t, col in plain if col and t not in thinks and KINDS[t] != "story")
    assert sum(strict[t, 0] for t in thinks) == 0  # an untrained model says no chain whole


def test_a_closed_loop_can_keep_the_files_the_model_left(monkeypatch):
    """`closed_loop(carry=True)`: a stand-in for the model does everything the expert did, to the
    files it finds, and spoils one write. Scored turn by turn (each turn starting from the
    expert's files) that is one wrong turn; with the files kept, every turn after it is wrong
    until something writes that file again."""
    import evaluate
    from slm.data import fixed_convs
    m = SLM(small(words=len(WORDS), in_proj=True)).eval()
    m.tok = WORDS
    convs = fixed_convs(4, 1024, 16, "carry", WORDS)
    writes = [(i, k) for i, c in enumerate(convs) for k, t in enumerate(c.turns[:-3]) if t.fs_after != t.fs_before]
    spoil = writes[0]

    def stand_in(model, streams, state, on_idle, overlay, thr):
        state["passes"], state["tokens"] = torch.ones(()), torch.ones(())
        for i, s in enumerate(streams):
            for k, t in enumerate(convs[i].turns):
                on_idle(i, s)  # scores the turn before and hands over this one
                files = {name: text for name, text in s.fs.files.items() if name in t.fs_after or name not in t.fs_before}
                files.update({name: text for name, text in t.fs_after.items() if t.fs_before.get(name) != text})
                if (i, k) == spoil:
                    name = next(name for name, text in t.fs_after.items() if t.fs_before.get(name) != text)
                    files[name] += " oops"
                s.fs.files, s.answer, s.turn_done = files, WORDS.enc(t.answer), True
            on_idle(i, s)

    monkeypatch.setattr(evaluate, "run", stand_in)
    turns = sum(len(c.turns) for c in convs)
    right = lambda score: sum(v for (_, col), v in score.items() if col == 0)
    by_turn, kept = evaluate.closed_loop(m, convs)[0], evaluate.closed_loop(m, convs, carry=True)[0]
    assert right(by_turn) == turns - 1 and right(kept) < turns - 1


def test_a_chain_is_missed_by_a_wrong_item_a_wrong_place_or_a_thought_too_many():
    """`evaluate.chain_misses`, on thoughts written out by hand: two positions with a chain of two
    passes that say (7, 8) then (9, -), the first pointing at tokens 3 to 4; a third position
    with no chain."""
    from evaluate import chain_misses
    none = lambda *shape: torch.full(shape, -1)
    gold, spot = none(3, 1, 3, 2), none(3, 1, 3, 2)  # (pass, row, position, slot or end)
    gold[0, 0, :2], gold[1, 0, :2, 0], spot[0, 0, :2] = torch.tensor([7, 8]), 9, torch.tensor([3, 4])
    said, aimed = gold.clone(), spot.clone()
    assert not chain_misses(gold, spot, said, aimed).any() and not chain_misses(gold, spot, said).any()
    case = lambda: (said.clone(), aimed.clone())
    s, a = case()
    s[0, 0, 0, 1] = 5  # the second token of an item
    assert chain_misses(gold, spot, s, a).tolist() == [[True, False, False]]
    s, a = case()
    s[1, 0, 1, 1] = 5  # something in a slot the item leaves empty
    assert chain_misses(gold, spot, s, a).tolist() == [[False, True, False]]
    s, a = case()
    a[0, 0, 0, 1] = 5  # the place's last token
    assert chain_misses(gold, spot, s, a).tolist() == [[True, False, False]] and not chain_misses(gold, spot, s).any()
    s, a = case()
    s[2, 0, 1, 0] = 5  # the chain runs on for a pass
    assert chain_misses(gold, spot, s, a).tolist() == [[False, True, False]]
    s, a = case()
    s[0, 0, 2, 0] = 5  # a thought where the data has no chain: not this score's business
    assert not chain_misses(gold, spot, s, a).any()


def test_questions_take_their_words_from_long_lists_and_one_word_in_eight_is_held_out():
    """With a word vocabulary, half the time: implication atoms from any word no rule is written
    with, passages' people and things from the names and things of the story corpus. A held-out
    word (one in eight) is never drawn in training; with SPLIT = "held" nothing else is, so
    such questions tell a learned rule from learned words. In bytes the short lists stay."""
    import slm.tasks as T
    r, wide, used = random.Random(0), 0, set()
    for i in range(600):
        w = World(r, tok=WORDS)
        prompt = (chain(w, i % 3 == 0)[0], both(w)[0])[i % 2]
        names = {x for x in re.findall(r"[a-z]+", prompt) if x in WORDS} - T.STOP
        assert not any(T.held(x) for x in names - set(T.WORDS)) and names
        wide, used = wide + bool(names - set(T.WORDS)), used | names
    assert 0.4 < wide / 600 < 0.6 and len(used) > 1500, (wide, len(used))
    assert sum(T.held(x) for x in WORDS.words) > 300 and all(x in WORDS for ws in T.MANY.values() for x in ws)
    for _ in range(50):
        prompt = chain(World(r))[0]  # in bytes
        assert set(re.findall(r"[a-z]+", prompt)) <= set(T.WORDS) | T.STOP
    known = set(T.PEOPLE + T.THINGS + T.ANIMALS + T.NAMES) | set(T.WORDS)
    grammar = set("has have had an is the gave to likes like does who what color where in on under by near".split()) | set(T.COLORS + T.FOODS) | {x for s in T.SPOTS for x in s.split()}
    seen = Counter()
    for split in ("train", "held"):
        T.SPLIT = split
        try:
            for i in range(300):
                w = World(r, tok=WORDS)
                made = (t_who, t_where, t_color, t_passage)[i % 4](w)
                if made is None:
                    continue
                text = made[0].lower() + " " + chain(w)[0] + " " + bigger(w)[0] + " " + T.deref(w)[0]
                drawn = {x for x in re.findall(r"[a-z]+", text) if len(x) > 1} - grammar - T.STOP - known
                assert drawn <= set(WORDS.words) and all(T.held(x) == (split == "held") for x in drawn), sorted(x for x in drawn if T.held(x) != (split == "held"))[:5]
                seen[split] += bool(drawn)
        finally:
            T.SPLIT = "train"
    assert seen["train"] > 200 and seen["held"] > 250, seen


def test_sums_are_thought_out_a_column_a_pass():
    """A sum or a difference has a chain for every digit of its answer. Worked out here from the
    places the passes point at alone: a pass points at the digits of one column, the first
    number's and the second's (at the sign between them for a number that has no digit
    there), the columns come from the right, and what the NEXT pass says is that
    column's digit and carry, given the carry said before it (the first pass says the carry a
    sum starts with). The chain of the first digit goes through every column, says the
    carried-out 1 in a pass of its own, and steps back down over columns that come to nothing;
    the digit of a chain's last pass is the token it sits on."""
    r, seen = random.Random(0), Counter()
    for _ in range(600):
        w = World(r, tok=WORDS)
        op, task = r.choice((("+", t_add), ("-", t_sub)))
        prompt, policy = task(w)
        a, b = map(int, re.search(rf"(\d+) \{op} (\d+)", prompt).groups())
        answer, toks = policy(None), WORDS.enc(prompt)
        digit = lambda i: int(WORDS.dec([toks[i]]))
        (sa, sb), base = (str(a), str(b)), prompt.index(f"{a} {op} {b}")
        pos = lambda ch: len(WORDS.enc(prompt[:ch]))  # the token a character of the prompt is
        assert WORDS.dec([toks[pos(base + len(sa) + 1)]]) == op
        assert answer == str(a + b if op == "+" else a - b) and set(w.trace) == set(w.spots) == set(range(answer.startswith("-"), len(answer)))
        for at, chain in w.trace.items():
            carry, column, cols, spots = 0, [], max(len(str(a)), len(str(b))), w.spots[at]
            assert len(chain) == len(spots) >= 2 and [WORDS.dec([t]) for t in chain[0]] == ["0"]  # nothing read yet: the carry it starts with
            for k in range(1, len(chain)):
                d, c = (int(WORDS.dec([t])) for t in chain[k])
                i, j = spots[k - 1]  # what this pass has read: the place the pass before it pointed at
                if k <= cols:  # column k - 1 from the right: the digits at that place, with the carry of the pass before
                    col = k - 1
                    has_a, has_b = len(sa) > col, len(sb) > col
                    assert i == (pos(base + len(sa) - 1 - col) if has_a else pos(base + len(sa) + 1))            # a's digit, or the sign
                    assert j == (pos(base + len(sa) + 3 + len(sb) - 1 - col) if has_b else pos(base + len(sa) + 1))  # b's digit, or the sign
                    up, low = digit(i) if has_a else 0, digit(j) if has_b else 0
                    seen["one number is shorter"] += not (has_a and has_b)
                    if op == "-" and a < b:
                        up, low = low, up
                    total = up + low + carry if op == "+" else up - low - carry
                    assert (d, c) == (total % 10, int(not 0 <= total <= 9))
                    assert k < cols or spots[k] == spots[k - 1]  # after the last column there is nothing further to point at
                    carry, column = c, column + [(i, j, d)]
                elif op == "+" and k == cols + 1 and carry:  # the sum carried out of its last column
                    assert (d, c) == (1, 0) and spots[k] == spots[k - 1]
                    carry, column = 0, column + [(i, j, 1)]
                else:  # stepping back down: a column that came to nothing is behind, this one's digit is said again, its place pointed at
                    assert column[-1][2] == 0 and c == 0 and (*spots[k], d) == column[2 * len(column) - 1 - k]
            assert str(d) == answer[at]
            seen["carried out" if op == "+" and len(chain) > cols + 1 else "stepped down" if len(chain) > cols + 1 else "a later digit" if at > answer.startswith("-") else "first digit"] += 1
        seen["negative"] += answer.startswith("-")
    assert all(seen[k] > 20 for k in ("carried out", "stepped down", "a later digit", "first digit", "negative", "one number is shorter")), seen


def test_a_test_can_ask_with_one_part_of_the_word_list():
    """SPAN: for a model whose vocabulary has grown, questions with the words it had and with the
    ones it has taken since are asked apart."""
    import slm.tasks as T
    r = random.Random(0)
    try:
        T.SPLIT = "long"
        for span, lo, hi in (((0, 2000), 0, 2000), ((2000, None), 2000, len(WORDS))):
            T.SPAN = span
            for _ in range(40):
                names = {x for x in re.findall(r"[a-z]+", chain(World(r, tok=WORDS))[0]) if len(x) > 1} - T.STOP
                assert names and all(lo <= WORDS.words.index(x) < hi for x in names)
    finally:
        T.SPLIT, T.SPAN = "train", (0, None)


def test_sums_and_sorting_are_tasks_of_their_own():
    r = random.Random(0)
    for _ in range(200):
        w = World(r, tok=WORDS)
        for task, op in ((t_add, "+"), (t_sub, "-"), (t_mul, "*")):
            prompt, policy = task(w)
            a, b = map(int, re.search(rf"(\d+) \{op} (\d+)", prompt).groups())
            assert policy(None) == str({"+": a + b, "-": a - b, "*": a * b}[op])
        prompt, policy = t_sort(w)
        assert prompt.startswith("sort ") and policy(None).split() == sorted(prompt.split()[1:])
        assert not re.search(r"\d [-+*] \d", t_arith(w)[0]) and not t_str(w)[0].startswith("sort ")
    names = [name for name, _, _ in __import__("slm.tasks", fromlist=["TASKS"]).TASKS]
    assert {"order", "bigger", "arith", "add", "sub", "mul", "str", "sort"} <= set(names) and names.index("sort") < names.index("passage")


def test_scoring_stops_once_every_token_has_stopped():
    """Outside training the whole-conversation pass ends as soon as no token is still looping:
    the passes left would compute nothing that is kept. It must give what running every pass
    gives (`deep` does) and what a token per call gives, count the same passes, and still
    report a thought, said or not, for every pass."""
    torch.manual_seed(2)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16))
    idx, think, calls, ran = torch.randint(0, 256, (3, 64)), m.think, [], {}
    m.think = lambda *a: calls.append(1) or think(*a)
    for thr in (0.0, 0.5):  # at 0 every gate fires after the first pass
        said, aimed, heard = [], [], []
        del calls[:]
        with torch.no_grad():
            short, info = m(idx, thr=thr, said=said, aimed=aimed)
            ran[thr] = len(calls)
            h, _, _, table, _ = m(idx, thr=thr, deep=True)
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st, thr=thr, said=heard) for t in range(64)], 1)
        assert torch.allclose(short, torch.nn.functional.linear(h[-1], table), atol=1e-12) and torch.allclose(short, stepped, atol=1e-9)
        assert info["passes"] == st["passes"] and len(said) == len(aimed) == m.c.max_loops - 1
        assert torch.equal(torch.stack(said), torch.stack(heard).unflatten(0, (64, -1))[:, :, :, 0].permute(1, 2, 0, 3))
    assert ran == {0.0: 1, 0.5: m.c.max_loops} and info["passes"] > info["tokens"] and (torch.stack(said) >= 0).any()


def test_logits_are_asked_for_only_when_a_stream_takes_the_models_token():
    """While every stream is being fed queued tokens (a prompt, a tool's result) the harness asks
    the model for no logits (`SLM.step` with `head=False`). Conversations must run exactly as
    they do when it asks every time."""
    torch.manual_seed(0)
    m = lively(small(expand=256, active=8))
    prompts = [["ab", "what is in f"], ["a longer first question", "c"]]

    def go(always):
        asked, step = [], m.step
        m.step = lambda *a, head=True, **kw: asked.append(head) or step(*a, head=head or always, **kw)
        streams, state = [Stream(MemFS(), max_gen=6) for _ in prompts], m.init_state(len(prompts), "cpu")
        at, answers = [0] * len(prompts), [[] for _ in prompts]

        def on_idle(i, s):
            if len(answers[i]) < at[i]:  # a turn just ended
                answers[i].append((list(s.answer), list(s.calls), s.truncated))
            if at[i] < len(prompts[i]):
                s.user(prompts[i][at[i]])
                at[i] += 1

        run(m, streams, state, on_idle)
        del m.step
        return answers, asked, state

    (answers, asked, state), (same, _, full) = go(False), go(True)
    assert answers == same and all(len(a) == 2 for a in answers) and any(text for a in answers for text, _, _ in a)
    assert state["pos"] == full["pos"] and torch.equal(state["dM"], full["dM"]) and state["passes"] == full["passes"]
    assert asked.count(False) > 20 and asked.count(True) >= 12  # skipped through the prompts, asked for every token a stream wrote
    assert m.step(torch.zeros(2, dtype=torch.long), state, head=False) is None


def test_attention_without_a_mask_tensor_is_the_masked_attention():
    """A block attends within a chunk causally and to the whole chunk before, and a sequence's
    first chunk to itself alone. `Block.forward` builds no mask (the first chunk runs on its
    own, the others under a causal mask aligned to the lower right); it must give what one
    attention over (chunk before | own chunk) under the mask written out gives, and compiled
    code, which gets the mask as a table, the same."""
    from slm.model import Block, rope
    torch.manual_seed(0)
    cfg, B, n = small(), 3, 4
    C, blk = cfg.chunk, Block(cfg).double()
    x, cis = torch.randn(B, n * C, cfg.d, dtype=torch.double), rope(0, n * C, cfg.hd, "cpu")
    q, kv = blk.keys(x, cis)
    kv = kv.unflatten(2, (n, C))
    prev = torch.nn.functional.pad(kv, (0, 0, 0, 0, 1, 0))[:, :, :-1]  # each chunk's predecessor; zeros before chunk 0
    k, v = torch.cat((prev, kv), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)
    i, j = torch.arange(C)[:, None], torch.arange(2 * C)
    mask = ((j < C) | (j - C <= i)).repeat(n, 1, 1, 1)
    mask[0, :, :, :C] = False  # the first chunk has no predecessor
    att = torch.nn.functional.scaled_dot_product_attention(q.unflatten(2, (n, C)).transpose(1, 2).flatten(0, 1), k, v, attn_mask=mask.repeat(B, 1, 1, 1))
    plain = blk.finish(x, att.unflatten(0, (B, n)).transpose(1, 2).flatten(2, 3))
    assert torch.allclose(blk(x, cis, C), plain, atol=1e-12)
    assert torch.allclose(blk(x[:, :C], cis[:C], C), plain[:, :C], atol=1e-12)  # one chunk: nothing before it
    from torch.nn.attention.bias import causal_lower_right
    table = torch.arange(2 * C) - C <= torch.arange(C)[:, None]  # what compiled code is given
    assert torch.equal(table, (j < C) | (j - C <= i)) and torch.equal(table, causal_lower_right(C, 2 * C)._materialize())


def test_a_batch_in_which_nothing_is_forced_ends_when_every_token_has_stopped():
    """Training runs every pass over every token, stopped or not. Told that no real position of
    a batch is forced (`rest`: a batch of stories), the conversation pass ends once every token
    has stopped. The loss and every gradient must be those of running all the passes: with
    tokens that stop at different passes, and with padding that never stops (it is forced, as
    whole sequences are drawn, and counts for nothing)."""
    from dataclasses import replace
    torch.manual_seed(0)
    m = thoughtful(replace(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16), max_loops=7))
    with torch.no_grad():  # a gate that reads how many passes a token has run: tokens stop after one pass, two or three
        m.halt.bias.fill_(-8.0)
        m.passes[1:] += 2 * m.halt.weight / m.halt.weight.norm()
    idx = torch.randint(1, 256, (3, 64))
    idx[2, 40:] = PAD
    weight, nowhere = torch.rand(3, 64, dtype=torch.double) * (idx != PAD), torch.zeros(3, 64, dtype=torch.bool)
    thoughts = torch.full((3, m.c.max_loops - 1, 2, 64), -1)
    think, calls, got = m.think, [], []
    m.think = lambda *a: calls.append(1) or think(*a)
    for rest in (False, True):
        m.zero_grad()
        torch.manual_seed(1)
        del calls[:]
        out, stats = m.loss(idx, weight, nowhere, None, None, 1.0, thoughts=thoughts, calm=idx != PAD, rest=rest)  # every sequence is drawn: only the padding explores
        out.backward()
        got.append((out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}, len(calls)))
    assert got[0][0] == pytest.approx(got[1][0], abs=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[0][1].items():
        assert torch.allclose(got[1][1][name], grad, atol=1e-11 * max(1.0, grad.abs().max().item())), name
    assert got[0][2] == m.c.max_loops and 1 < got[1][2] < 4, got[1][2]  # the passes after the last token stopped are not run


def test_calm_positions_are_never_forced_through_every_pass():
    """Positions marked `calm` obey the stop gate in training whatever `p_seq` draws (story text,
    where more passes buy next to nothing): with every position calm the loss is the loss of a
    step in which nothing explores, the gate's own loss is zero for want of positions to learn
    from, and with no position calm nothing changes."""
    torch.manual_seed(0)
    m = lively(small(expand=64, active=8))
    idx = torch.randint(8, 200, (4, 48))
    ones, none = torch.ones(4, 48, dtype=torch.double), torch.zeros(4, 48, dtype=torch.bool)

    def loss(**kw):
        torch.manual_seed(1)
        return m.loss(idx, ones, ones.bool(), **kw)
    forced, quiet = loss(p_seq=1.0), loss(p_seq=0.0, p_think=0.0)
    assert not torch.allclose(forced[0], quiet[0])
    calmed = loss(p_seq=1.0, calm=~none)
    assert torch.allclose(calmed[0], quiet[0]) and calmed[1]["halt"] == 0
    assert torch.allclose(loss(p_seq=1.0, calm=none)[0], forced[0])
    half = none.clone()
    half[:2] = True  # two of the four rows calm: between the two
    assert not torch.allclose(loss(p_seq=1.0, calm=half)[0], forced[0]) and not torch.allclose(loss(p_seq=1.0, calm=half)[0], quiet[0])


def test_rules_with_two_things_are_answered_by_what_follows_and_not_by_the_links_alone():
    """`both`: the answer is whether the asked atom follows from everything the prompt says is
    true, and the path is the walk worked out here from the prompt's text alone: what follows
    from where it stands, with a rule's second thing named first and the walk ending at that
    name where the prompt does not say it is true. Neither the two ends of the question nor its
    links without their second things tell the answer."""
    r, n, ends, links, kinds, deep, worked = random.Random(0), 1500, 0, 0, Counter(), 0, 0
    w = World(r, 0, WORDS)
    for _ in range(n):
        prompt, answer, kind, path, met = both(w)
        *stmts, stated, asked = prompt.rstrip("?").split(". ")
        a, b = stated[:-8], asked[3:-5]
        rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in stmts if st.startswith("if ")]
        said = {st[:-8] for st in stmts if st.endswith(" is true")}
        assert len(rules) + len(said) == len(stmts) and len(WORDS.enc(prompt)) <= 120

        def closure(true, whole=True):
            while True:
                more = {y for need, y in rules if (set(need) <= true if whole else set(need) & true)} - true
                if not more:
                    return true
                true = true | more
        assert (b in closure(said | {a})) == (answer == "yes")
        walk, at, steps = [], a, 0
        while at != b:
            mine = [(need, y) for need, y in rules if at in need]
            if not mine:
                break
            (need, y), = mine
            other = [x for x in need if x != at]
            walk += other
            if other and other[0] not in said:  # not said outright: is there a rule that gives it, and is what it asks for said?
                source = [need[0] for need, got in rules if got == other[0]]
                walk += [f"{source[0] if source else 'nothing'} {other[0]}"]  # what it follows from, and itself beside it: one pass
                if not source or source[0] not in said:
                    break
                worked += 1
            walk.append(y)
            at = y
        assert path == walk and len(path) <= STEPS and len(path) == len(met["steps"])
        assert (at == b) == (answer == "yes") and met["blocked"] == (bool(path) and answer == "no" and path[-1].split()[0] not in said and path[-1] != at)
        assert all(len(WORDS.enc(step)) <= 2 for step in path)  # every step is one pass
        nxt = {x for need, _ in rules for x in need}
        looks, linked = a in nxt and b in {y for _, y in rules}, b in closure({a}, False)
        blocked = kind == "no, a rule lacks its second thing"
        assert blocked == (answer == "no" and linked) and (not blocked or met["blocked"])
        ends, links = ends + ((answer == "yes") == looks), links + ((answer == "yes") == linked)
        kinds[kind.split(",")[0] + (" blocked" if blocked else "")] += 1
        deep += len(path) >= 4
    assert ends / n < 0.62 and 0.68 < links / n < 0.8, (ends / n, links / n)
    assert kinds["no blocked"] / n > 0.2 and 0.4 < kinds["yes"] / n < 0.5 and deep > 200, (kinds, deep)
    assert worked > 150, worked  # second things that follow from something said are common


def test_the_word_before_is_asked_for_alone():
    """`before`: what gives a thing, and what goes with it, read off the statements here. Half
    the answers of "with" stand before the thing asked about, as every answer of "gives" does."""
    from slm.tasks import before
    r, kinds = random.Random(0), Counter()
    w = World(r, 0, WORDS)
    for i in range(1200):
        prompt, answer, kind = before(w, ("gives", "with")[i % 2])
        body, question = prompt.rsplit(". ", 1)
        rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in body.split(". ") if st.startswith("if ")]
        x = question.rstrip("?").split()[-1]
        assert len(WORDS.enc(prompt)) <= 120 and len(WORDS.enc(answer)) == 1 and f" {x}" in f" {body.replace('.', ' ')} "
        if question.startswith("what gives "):
            want = [need for need, y in rules if y == x]
            assert len(want) <= 1 and all(len(need) == 1 for need in want) and answer == (want[0][0] if want else "nothing")
            assert answer == "nothing" or body.index(f"if {answer} then {x}") >= 0
        else:
            want = [need for need, _ in rules if len(need) == 2 and x in need]
            assert len(want) <= 1 and answer == ([y for y in want[0] if y != x][0] if want else "nothing")
            assert answer == "nothing" or (f"{answer} and {x}" in body) == (kind == "the other thing stands before it")
        kinds[question.split()[1], kind] += 1
    assert 120 < kinds["gives", "no rule ends in it"] < 240 and 120 < kinds["goes", "it is in no rule with two things"] < 240, kinds
    assert abs(kinds["goes", "the other thing stands before it"] - kinds["goes", "the other thing stands after it"]) < 60, kinds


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
    said = torch.log_softmax(h[:, 0, 4] @ table.T, -1)  # the three passes, predicting the token at position 5
    one = none.clone()
    one[0, 0, 0, 5] = 7  # the first pass should say token 7 there instead
    moved = m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=one)[0]
    # A pass that says a step of a chain counts by its token's whole weight, and the passes that say the token itself share
    # one weight between them; without a chain the three passes shared it. 62 scored tokens.
    y = idx[0, 5]
    assert torch.allclose(moved - plain, (-said[0, 7] - (said[1, y] + said[2, y]) / 2 + said[:, y].sum() / 3) / 62, atol=1e-6)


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
    assert torch.allclose(m.loss(idx, ones, ones.bool(), p_seq=1.0, thoughts=one)[0] - first, -third[9] / 62, atol=1e-6)  # the pass counts in full
    assert not torch.allclose(m.slot(h[0, 0, 4], 2), h[0, 0, 4]) and torch.allclose(m.slot(h[0, 0, 4], 2).norm(), h[0, 0, 4].norm())
