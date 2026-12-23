import math
import os
import random
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from slm.harness import DirFS, MemFS, SetDir, Stream, execute, ingest, run
from slm.model import SLM, Config, Overlay, grow, load, rope, save
from slm.tasks import NOWHERE, POINT, QUIET, SLOTS, STEPS, World, bigger, both, chain, conversation, first, pack, t_add, t_arith, t_color, t_deref, t_deref_alike, t_div, t_mul, t_passage, t_sort, t_str, t_sub, t_where, t_who, task_name
from slm.tok import APPEND, BOS, CAP, EOT, LS, PAD, READ, SEP, VOCAB, WRITE, Vocab, enc


def small(**kw):
    return Config(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, **kw)


def lively(cfg):
    """A small model in which the halt gate, the overlay and its slow weights all matter."""
    m = SLM(cfg).double().eval()
    with torch.no_grad():
        m.halt.weight.normal_(std=0.5)
        m.halt.bias.zero_()
        if m.mem.slow:  # a model without the trained matrix has the overlay alone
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
    from train import BASE, TABLE
    for kw, most in (({}, 1_000_000), ({"in_proj": True}, 1_000_000), ({"in_proj": True, "head": 32}, 1_050_000),
                     ({"in_proj": True, "head": 32, "kv_heads": 2, "mlp": 384, "small_emb": True, **BASE, **TABLE}, 1_500_000)):  # the last is what train.py builds (the design: 1,400,104)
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
        if not path:  # no rule goes on from the thing the question gives: the one pass says it and points nowhere
            steps, spots, what = laid(w, prompt, path, met)
            assert steps == [met["start"]] and spots == [NOWHERE] and len(what) == 1 and answer == "no"
            seen["no rule goes on"] += 1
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
    tsm = lsm
    if m.c.coda:  # what a pass says as the token goes through the blocks after the loop, the tokens before it where each one's gate first said stop
        xs, fin = keys.pop()
        cis = rope(0, idx.shape[1], m.c.hd, idx.device)
        keyed = fin.clone()
        for b in range(len(idx)):
            for t in range(idx.shape[1]):
                for r in range(len(h)):
                    if ran[r, b, t] and stop[r, b, t] > 0:
                        keyed[b, t] = xs[r, b, t]
                        break
        tsm = torch.log_softmax(m.coda_passes(xs, keyed, cis)[:, :, :-1] @ table.T, -1)
    ce = -tsm.gather(-1, y.expand(R, -1, -1)[..., None])[..., 0]
    step = at[..., :-1].permute(1, 0, 3, 2)                                  # (R - 1, B, T - 1, slots)
    said = torch.cat((torch.where(step[..., 0] >= 0, -lsm[:-1].gather(-1, step[..., :1].clamp(min=0))[..., 0], -tsm[:-1].gather(-1, y.expand(R - 1, -1, -1)[..., None])[..., 0]), ce[-1:]))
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


WORKED = ("add", "sub", "mul", "div", "sum", "solve", "evalto", "if", "arith", "numq", "var_if", "str")  # tasks with passes that point at digits (or characters) and say what they make of them


def test_thoughts_follow_the_links_and_sit_on_the_answer():
    """A chain question's thoughts are what follows from the stated atom, one rule at a time, as
    far as the loop has passes for; they are packed onto the first token of the answer. An atom
    that takes several tokens is thought of in full, SLOTS tokens to a pass, a token in each slot,
    and the question still fits the window. Some chains are longer than the three links a four-pass loop
    could follow."""
    chains, several, deep, spelled, longest, body = 0, 0, 0, 0, 0, 0
    walk = Counter()  # of `order` and `bigger`: the passes that point at what the next one says, and how their walks end; of `deref`: the chains after one digit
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
                    if (i, j) == QUIET:  # a pass that says its step and does not point: of a reading question after its first; the variables `var_if` follows; the yes / no after a comparison's columns
                        assert tuple(points[r, :, first + at]) == (-1, -1)
                        assert task_name(t.tid) in ("var_if", "if") or (r > 0 and task_name(t.tid) in ("passage", "who", "color", "where", "bool_var"))  # (`not false`, between `not rock` and `true`)
                        continue
                    if i < 0:  # ... or points nowhere (`NOWHERE`): the end of a chain with two-thing rules, or before `nothing p`, a question answered "nothing", a file that is not listed, a thing the passage does not say
                        assert tuple(points[r, :, first + at]) == (-2, -2) and task_name(t.tid) in ("chain_and", "chain_not", "gives", "with", "exists", "cond", "passage", "who", "color", "where", "bool_var", "either", "every", "order", "bigger", "bool", "solve", "evalto")
                        if task_name(t.tid) in ("bool", "solve", "evalto"):  # (`reckoned`) no operator is left: the last pass, and what it says is the expression's value, the token the chain stands on
                            assert r == len(chain) - 1 and chain[r] == (packed[0, first + at],) and WORDS.dec(list(chain[r])).strip() in ("true", "false")
                            walk["value"] += 1
                        if task_name(t.tid) in ("order", "bigger"):  # (`walked`, `descended`) the walk's end: the last pass, and the name it says is the answer, or b was never met
                            assert r == len(chain) - 1 and (WORDS.dec(list(chain[r])).strip() == t.answer if task_name(t.tid) == "order" else t.answer == "no")
                            walk["nowhere"] += 1
                        continue
                    assert tuple(points[r, :, first + at]) == (n + i, n + j)
                    if task_name(t.tid) in ("chain_and", "chain_not"):  # each pass points at the first word of the step after its own (`pointed`)
                        assert i == j and t.toks[i] == chain[r + 1][0]
                    elif task_name(t.tid) in ("order", "bigger") and r + 1 < len(chain):  # (`walked`, `descended`) each pass points at what the next one says: the name after `cur >`; on
                        assert i == j and (t.toks[i],) == chain[r + 1]                      # the way up the `>` two before cur, then the name two before the `>`
                        assert chain[r][0] in ((t.toks[i - 4], t.toks[i + 2]) if task_name(t.tid) == "order" else (t.toks[i - 4],))
                        walk["next"] += 1
                    elif task_name(t.tid) == "bigger":  # the last pass: it has met b and points at b in the question; or the loop has no pass left, and the pass after it answers
                        asked = WORDS.dec(list(t.toks[1:i + 1])).count(". ") == t.plain.count(". ")  # the place is in the question: after every statement
                        assert i == j and ((asked and (t.toks[i],) == chain[r] and t.answer == "yes") or (not asked and len(chain) == STEPS and t.toks[i - 4] == chain[r][0]))
                        walk["met" if asked else "cut"] += 1
                    elif task_name(t.tid) in ("gives", "with"):  # the one pass says the asked thing and points at the answer (`answered`)
                        assert len(chain) == 1 and WORDS.dec(list(t.toks[i:j + 1])).strip() == t.answer.strip()
                    elif task_name(t.tid) == "bool_var":  # (`valued`) a pass that says a value points at the next name's stretch of the expression: its and / or, its not, the name;
                        truth = WORDS.enc("true") + WORDS.enc("false")  # a pass that says what the value hangs on (`rock`, `not rock`), at the name's value in its statement
                        if chain[r][-1] in truth:
                            assert re.fullmatch(r"((and|or) )?(not )?[a-z]+", WORDS.dec(list(t.toks[i:j + 1])).strip()) and (chain[r + 1][-1] in truth or t.toks[j] == chain[r + 1][-1])
                        else:
                            assert i == j and t.toks[i] in truth and t.toks[i - 2] == chain[r][-1]
                    elif task_name(t.tid) == "every":  # (`t_every`) each pass points at the kind its next step says, in the sentence that leads to it
                        assert i == j and t.toks[i] == chain[r + 1][-1] and re.search(r"(every|no) \w+ is an? \w+$|^\w+ is an? \w+$|\. \w+ is an? \w+$", WORDS.dec(list(t.toks[1:j + 1])).lower())
                    elif task_name(t.tid) == "either":  # (`t_either`) a pass that says a name points at it where a sentence rules it out; the pass that says `not` and the name, at the next name of the list
                        before = WORDS.dec(list(t.toks[1:j + 1])).lower()
                        if r == 0:  # the first pass says the thing asked about and points at the first name of its list
                            m = re.search(rf"the (\S+) is with (?:either )?{WORDS.dec(list(chain[1])).strip()}$", before)
                            assert m and m.group(1).startswith(WORDS.dec(list(chain[0])).strip())
                        elif len(chain[r]) == 1:
                            assert before.endswith(f"is not with {WORDS.dec(list(chain[r])).strip()}")
                        else:
                            assert chain[r][1:] == chain[r - 1] and re.search(rf"is with [^.]*\b{WORDS.dec(list(chain[r + 1])).strip()}$", before)
                    elif task_name(t.tid) in ("bool", "solve", "evalto") and chain[0] == tuple(WORDS.enc("true")):  # (`reckoned`) a pass says a value and points at a stretch of the expression: an operator,
                        stretch = WORDS.dec(list(t.toks[i:j + 1])).strip()  # `not`s and brackets that open, a literal; from the `not` of a group the walk is in; or at that `not` alone, at the end
                        assert re.fullmatch(r"((and|or) )?(not |\()*(true|false)|not \(.*(and|or) (not |\()*(true|false)|not", stretch), stretch
                        assert chain[r][-1] in WORDS.enc("true") + WORDS.enc("false") and (len(chain[r]) == 2) == (r > 0 and (i, j) == t.spots[at][r - 1])  # a pass that says a `not` stays on its stretch
                        walk[task_name(t.tid) + " stretch"] += 1
                    else:
                        assert tuple(t.toks[i:i + SLOTS][:j - i + 1]) == chain[r] or task_name(t.tid) in WORKED  # a column's pass says what it works out
                    assert ((first + at - 1) // 128 - 1) * 128 <= n + i <= n + j < first
                    longest = max(longest, j - i + 1)
                if at >= 0:
                    assert packed[0, first + at] == (WORDS.enc(t.answer) + [EOT])[at]  # (`t_deref`) the <eot> after a number of one digit has the chain of the digit before it
                    assert at < len(WORDS.enc(t.answer)) or (task_name(t.tid) in ("deref", "deref_multi") and at == 1 and chain == t.trace[0] and t.spots.get(1) == t.spots.get(0))
                    walk["after one digit"] += at == len(WORDS.enc(t.answer))
                else:  # a chain on a token of a call the turn makes, before its answer: the word `cond` writes, the digits of a sum that is written to a file
                    assert task_name(t.tid) in ("cond", "sum", "solve", "evalto") and packed[0, first + at] == t.toks[t.start + at] and t.start + at > 0
                    body += 1
                assert WORDS.dec(t.toks[t.start:-1]) == t.answer
            if task_name(t.tid) in ("chain", "chain_multi"):
                *rules, stated, asked = t.plain.rstrip("?").split(". ")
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
                *stmts, asked = t.plain.rstrip("?").split(". ")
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
    assert chains > 50 and several > 30 and deep > 8 and spelled > 15 and longest > 4 and body > 5
    assert walk["next"] > 80 and walk["nowhere"] > 20 and walk["met"] > 5 and walk["after one digit"] > 3, walk
    assert walk["value"] > 30 and walk["bool stretch"] > 50 and walk["solve stretch"] > 10 and walk["evalto stretch"] > 10, walk  # the chains of expressions of true and false


def test_an_expression_of_true_and_false_is_worked_a_literal_a_pass():
    """`reckoned` (19 November): an expression of true and false has a chain of thought, in `bool` and in the boolean
    halves of `solve` and `evalto`. Without one `bool` was 80-89% and fell with every operator (100, 98, 67, 72 and
    65% for none to four and more); with it 97% (exp-mxh-dd-g0). The chain keeps one running value, as `bool_var`'s
    does. The first pass says `true` and points at the first stretch: an operator, `not`s and brackets that open, a
    literal. A pass that reads a stretch back says the value again where the operator settles it (and points past a
    group, which is not read), or the literal; with a `not` that counts it says `not true` and stays on the stretch,
    and the pass after that turns it round. The `not` of a group is read back as the first token of the stretch
    that ends the group, or alone where the group runs to the end. So what a pass says follows from what the pass
    before it said and the words of the stretch that pass pointed at, and from nothing else: checked here on drawn
    expressions, the last thought against Python's own value. In training an expression whose chain the loop has
    no passes for is drawn again; a test keeps the question, without a chain."""
    import slm.tasks as T
    laid = lambda s: [(say, aim if aim == NOWHERE else aim[0][1]) for say, aim in zip(*T.reckoned(s))]
    assert laid("true or (false and true)") == [("true", "true"), ("true", "or (false"), ("true", NOWHERE)]  # settled: the group is not read
    assert laid("not (false and false) or not (false and true)") == [("true", "not (false"), ("false", "not (false and false"), ("not false", "not (false and false"),
                                                                      ("true", "or not (false"), ("true", NOWHERE)]
    assert laid("not ((true and false) or true)") == [("true", "not ((true"), ("true", "not ((true and false"), ("false", "not ((true and false) or true"), ("true", "not"),
                                                       ("not true", "not"), ("false", NOWHERE)]  # the `not` of a group that goes on to the end
    r, flip, follows, lens, skipped = random.Random(0), {"true": "false", "false": "true"}, {}, Counter(), 0
    for n in range(600):
        s, v, _ = T.bexpr(r, 1 + n % 3)
        says, aims = T.reckoned(s)
        assert says[0] == "true" and aims[0][0][0] == 0 and aims[-1] == NOWHERE and NOWHERE not in aims[:-1]
        assert says[-1] == str(v).lower() == str(eval(s.replace("true", "True").replace("false", "False"))).lower()  # Python's own value
        for k in range(1, len(says)):  # a pass, from the thought before it and the stretch that pass pointed at
            was, (at, text), (end, last) = says[k - 1], *aims[k - 1]
            assert s[at:at + len(text)] == text and at + len(text) == end + len(last)
            ops = re.findall(r"\b(?:and|or)\b", text)
            if was.startswith("not "):  # a `not` is turned round; the pass before stayed on its stretch
                assert says[k] == flip[was[4:]] and aims[k - 1] == aims[k - 2]
            elif text == "not":  # the `not` of the whole expression, at its end
                assert says[k] == "not " + was
            elif ops and was == ("true" if ops[-1] == "or" else "false"):  # settled: the value again (with the `not` of a group that ends here)
                assert says[k] in (was, "not " + was)
                skipped += "(" in text[text.rindex(ops[-1]):]
            else:  # the literal, with a `not` that counts
                assert says[k] in (last, "not " + last)
            assert says[k].startswith("not ") == (aims[k] == aims[k - 1])  # a pass that says a `not` stays where it is
            assert follows.setdefault((was, text), says[k]) == says[k]  # nothing else decides what a pass says
        lens[len(says)] += 1
    assert len(follows) > 100 and skipped > 40 and max(lens) == 9 and 5 < sum(v for k, v in lens.items() if k > STEPS) < 60, (len(follows), skipped, lens)
    w, chains, long = World(random.Random(0), 0, WORDS), 0, 0
    for training in (False, True):  # the turns of `bool`: thoughts and places as `reckoned` lays them, in the question's own tokens
        w.training = training
        for _ in range(300):
            w.trace, w.spots = {}, {}
            prompt, policy = T.t_bool(w)
            (says, aims), toks = T.reckoned(w.q[1][0]), WORDS.enc(prompt)
            if len(says) > STEPS:  # a test keeps the question, without a chain; training has drawn again
                assert not training and not w.trace and not w.spots
                long += 1
                continue
            assert w.trace[0] == tuple(tuple(WORDS.enc(say)) for say in says) and policy(None) == says[-1] and len(w.spots[0]) == len(aims)
            for (i, j), aim in zip(w.spots[0], aims):
                assert ((i, j) == NOWHERE) == (aim == NOWHERE) and (aim == NOWHERE or WORDS.dec(toks[i:j + 1]).strip() == aim[0][1])
            chains += 1
    assert chains > 580 and long > 0, (chains, long)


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


def test_the_head_without_gradients_gives_the_same_losses(monkeypatch):
    """(slm/head.py; 20 November, a second review's part 2, item 5) `_Head` under no_grad works out the two losses alone
    (`_ce`), not the gradient it would form on the way: the same numbers to the bit as with it, with the projection and
    without, over blocks. So it does wherever h, the table and the projection want no gradient, the coefficients wanting one
    or not (their gradient is None either way): neither loss then has a gradient (a review's finding 7: `backward` failed)."""
    import slm.head
    from slm.head import _Head
    torch.manual_seed(0)
    V, d, dw, K = 50, 12, 8, 70
    table, proj, h = torch.randn(V, dw, dtype=torch.double), torch.randn(d, dw, dtype=torch.double), torch.randn(K, d, dtype=torch.double)
    y, tgt, coef = torch.randint(0, V, (K,)), torch.randint(0, V, (K,)), torch.rand(K, dtype=torch.double)
    ran, ce = [], slm.head._ce
    monkeypatch.setattr(slm.head, "_ce", lambda *a: ran.append(1) or ce(*a))
    for two in ((table, proj), (table @ proj.T, None)):
        full = _Head.apply(h.clone().requires_grad_(), *two, y, tgt, coef, 32)
        assert not ran and full[0].requires_grad  # (a gradient wanted: the full pass)
        with torch.no_grad():
            alone = _Head.apply(h, *two, y, tgt, coef, 32)
        assert len(ran) == 3 and all(torch.equal(a.detach(), b) for a, b in zip(full, alone))  # (70 rows in blocks of 32)
        frozen = _Head.apply(h, *two, y, tgt, coef.clone().requires_grad_(), 32)
        assert len(ran) == 6 and not any(a.requires_grad for a in frozen) and all(torch.equal(a, b) for a, b in zip(frozen, alone))
        ran.clear()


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

    built = dict(expand=4096, words=len(WORDS), in_proj=True, head=32, max_loops=8, slots=2, feed=True, point=32, ahead=True, nowhere=True)  # what train.py built on 17 November, with --kv-heads 0
    assert SLM(Config(**built)).n_params() == 1_074_318 == 1_063_534 + 2 * 32 * 168 + 32  # the pointer's keys for what follows a place, and its "nowhere"
    assert SLM(Config(**built)).n_params() - SLM(Config(**built, kv_heads=2)).n_params() == 3 * 2 * (6 - 2) * 32 * 168 == 129_024


def test_the_base_model_has_two_blocks_before_the_loop_and_four_savings():
    """What `train.py` builds from 18 November (the user: "yes"): a second block before the loop,
    MLPs 408 wide, and the four savings: the memory's query 168 wide and no trained matrix
    beside the overlay, byte and protocol vectors as wide as the words' and projected like
    them, and what follows a place worked out from its pointer key. The weights each takes
    or gives; and the model still runs the same over whole conversations and a token a call:
    outputs, passes, overlay, thoughts, places."""
    from train import BASE, reads_inside
    assert BASE == dict(n_pre=2, dk=160, no_m=True, after_spot=True, qk_norm=True, fed_once=True, mem_gate=True, d=192, relu2=True, loop_mlp=512, coda=1,
                        coda_mlp=384, coda_n_head=2, coda_kv_heads=1)  # normed attention from the night of 18 November: its own test is below
    before = dict(n_pre=2, dk=168, no_m=True, after_spot=True, qk_norm=True)  # E1, E2 and the design of 20 November: their own tests are at the end
    # The read inside a chunk (`Config.near`, no weights: its own test is below) is not in what a new model is built with: it
    # comes in when the second stage begins (the user, 18 November), where there are expanded keys and unless --no-near;
    # a model that has it keeps it.
    assert not reads_inside(True, 4096, False) and reads_inside(True, 4096, True) and not reads_inside(False, 4096, True) and not reads_inside(True, 0, True)
    assert reads_inside(False, 4096, False, has=True) and reads_inside(True, 4096, False, has=True)
    built = dict(expand=4096, words=len(WORDS), in_proj=True, head=32, max_loops=8, slots=2, feed=True, point=32, ahead=True, nowhere=True, kv_heads=2)
    n = lambda **kw: SLM(Config(**{**built, **kw})).n_params()
    assert n() == 945_294                                                           # the base until then: one block, MLPs 504 wide
    assert n() - n(dk=168, no_m=True) == 64 * 256 + (256 - 168) * 168 == 31_168     # the matrix, and 88 units of the query
    assert n() - n(small_emb=True) == VOCAB * (168 - 64) == 28_288                  # 104 units of each byte and protocol vector
    assert n() - n(after_spot=True) == 2 * 32 * (168 - 32) == 8_704                 # read from a key of 32, not a state of 168
    assert n(dk=168, no_m=True, small_emb=True, after_spot=True) == 877_134         # the savings alone (3.8 points worse from scratch)
    assert n(n_pre=2, mlp=408) == 1_071_966                                         # the second block alone (1.1 better)
    assert n(**{**before, "qk_norm": False}, small_emb=True, mlp=408) == 1_003_806  # both: what train.py built until the evening of 18 November
    assert n(**before, small_emb=True, mlp=408) == 1_003_806 + 4 * 2 * 32 + 2 * 32 + 1 == 1_004_127  # with normed attention: what train.py built until 19 November (then the split table: tests/test_split.py)
    with pytest.raises(AssertionError):
        SLM(small(small_emb=True))  # without a word list there is no projection for small byte vectors

    kw = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2)
    old = SLM(small(**kw))
    torch.manual_seed(4)  # a draw in which many passes say a thought and some point
    m = thoughtful(small(**kw, n_pre=2, no_m=True, small_emb=True, after_spot=True))
    assert not hasattr(m.mem, "M") and len(m.pre) == 2 and m.emb.weight.shape == (VOCAB, m.c.dw) and m.after.in_features == m.c.point
    assert old.mem.M.shape == (16, 32) and len(old.pre) == 1 and old.emb.weight.shape == (VOCAB, 48) and old.after.in_features == 48  # a checkpoint from before loads as it was
    assert m.table().shape == m.table(read=True).shape == (VOCAB + 50, 48)
    with torch.no_grad():
        m.says.bias[-1] = 1.0  # most passes that say a thought point as well
        m.after.weight.normal_(std=0.3)
        m.none.normal_(std=0.3)
    idx = torch.where(torch.rand(3, 64) < 0.3, VOCAB + torch.randint(0, 50, (3, 64)), torch.randint(0, 256, (3, 64)))  # bytes and words
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        chunked, st_c = m(idx, said=said, aimed=aimed)
        blind = m(idx, overlay=False)[0]
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(idx.shape[1])], 1)
    assert torch.allclose(chunked, stepped, atol=1e-9) and torch.allclose(st_c["dM"], st["dM"], atol=1e-9) and st_c["passes"] == st["passes"]
    assert not torch.allclose(chunked[:, 16:], blind[:, 16:], atol=1e-3)  # without M the overlay is the whole memory, and it changes outputs
    aimed, said = torch.stack(aimed), torch.stack(said)
    assert torch.equal(aimed, torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(64)], 2))
    assert torch.equal(said, torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(64)], 2))
    assert (aimed[..., 0] >= 0).sum() > 5 and (said[..., 0] >= 0).sum() > 5


def test_a_token_reads_what_its_own_chunk_has_written_so_far(tmp_path):
    """`Config.near`, which `train.py` turns on when a model's second stage begins (the user, 18
    November: "Yes keep it", and that evening from the second stage on, `train.reads_inside`):
    the memory is written when a chunk ends, and a token also reads what the tokens
    before it in its own chunk would write (`Overlay.inside`). No weights. Held here: what a
    token reads is what the overlay would return had its chunk ended just before it
    (`consolidate` over the writes before it alone), so nothing comes from itself or from a
    later token, and a key written earlier in the chunk returns its value; a whole
    conversation and a token a call give the same outputs, overlay, passes, thoughts and
    places, also with sets loaded inside a chunk and where tokens go past `max_loops` and are
    run alone (`beyond`); and a checkpoint saved before the option existed runs without it."""
    from torch.nn.functional import cosine_similarity, normalize
    kw = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
              n_pre=2, no_m=True, small_emb=True, after_spot=True)

    def built(seed=4, **more):
        torch.manual_seed(seed)
        m = thoughtful(small(**kw, **more))
        with torch.no_grad():
            m.says.bias[-1] = 1.0  # most passes that say a thought point as well
            m.after.weight.normal_(std=0.3)
            m.none.normal_(std=0.3)
            m.mem.gate.bias.fill_(1.0)  # most tokens write
        return m

    assert SLM(small(**kw, near=True)).n_params() == SLM(small(**kw)).n_params()
    with pytest.raises(AssertionError):
        SLM(small(near=True))  # written for expanded keys
    m, far = built(near=True), built()
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), far.state_dict().values()))
    torch.manual_seed(0)
    idx = torch.where(torch.rand(3, 64) < 0.3, VOCAB + torch.randint(0, 50, (3, 64)), torch.randint(0, 256, (3, 64)))  # bytes and words

    # the read itself, on keys and values written by hand
    mem = m.mem
    with torch.no_grad():
        q = normalize(torch.randn(2, 16, 32, dtype=torch.double), dim=-1)
        q[:, 9] = q[:, 3]  # token 9 has the key of write 3
        z = mem.code(q)
        v, g, dM = torch.randn(2, 16, 16, dtype=torch.double), torch.rand(2, 16, 1, dtype=torch.double), torch.randn(2, 256, 16, dtype=torch.double) * 0.1
        table, weigh, err = mem.inside(q, z, v, g, mem.recall(z, dM))
        got = mem.nearby(z, table, weigh, err)
        assert not got[:, 0].any()  # the first token of a chunk has nothing before it
        for t in (1, 5, 9, 15):  # by hand: the writes before t alone are consolidated, and t's code reads what they added
            new = mem.consolidate(dM, q[:, :t], mem.each(z, lambda x: x[:, :t]), v[:, :t], g[:, :t])
            assert torch.allclose(got[:, t], mem.recall(mem.each(z, lambda x: x[:, t:t + 1]), new - dM)[:, 0], atol=1e-9)
        assert cosine_similarity(got[:, 9], err[:, 3] * g[:, 3], dim=-1).min() > 0.9  # ... nearly write 3's value: other writes share a few units

    # a whole conversation = a token a call; and what a token computes does not move with a later token
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        whole, info = m(idx, said=said, aimed=aimed)
        plain = far(idx)[0]
        other = idx.clone()
        other[:, 40] = (other[:, 40] + 1) % 256
        moved = m(other)[0]
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(64)], 1)
    assert torch.allclose(whole, stepped, atol=1e-9) and torch.allclose(info["dM"], st["dM"], atol=1e-9) and info["passes"] == st["passes"]
    aimed, said = torch.stack(aimed), torch.stack(said)
    assert torch.equal(aimed, torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(64)], 2))
    assert torch.equal(said, torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(64)], 2))
    assert (aimed[..., 0] >= 0).sum() >= 3 and (said[..., 0] >= 0).sum() > 5
    assert torch.equal(whole[:, :40], moved[:, :40]) and not torch.allclose(whole[:, 40:], moved[:, 40:])
    whole_near = whole
    assert torch.allclose(whole[:, :1], plain[:, :1], atol=1e-9) and not torch.allclose(whole[:, 2:16], plain[:, 2:16], atol=1e-6)  # it is read inside the first chunk already

    # with sets loaded inside a chunk (a write's error is taken against the overlay with the sets that are in by then)
    load_at = torch.tensor([[5, 9], [20, -1], [37, 5]])
    with torch.no_grad():
        sheets = torch.randint(0, 256, (3, 2, 48))
        sheets[0, 1, 20:], sheets[1, 1] = PAD, PAD
        sets = m.write_sets(sheets)
        whole = m(idx, sets=sets, load_at=load_at)[0]
        st, stepped = m.init_state(3, "cpu"), []
        for t in range(64):
            for b, s in (load_at == t).nonzero().tolist():
                st["dM"][b] += sets[b, s]
            stepped.append(m.step(idx[:, t], st))
    assert torch.allclose(whole, torch.stack(stepped, 1), atol=1e-9)

    # the passes after the first `max_loops`, run for the tokens that take them alone
    few = built(near=True, cap=7)
    ran, inner = [], few.beyond
    few.beyond = lambda x, rows, *args, **kws: (ran.append(len(rows)), inner(x, rows, *args, **kws))[1]
    with torch.no_grad():
        few.halt.bias.fill_(0.4)  # some tokens go on, few enough for `forward` to run them apart
        whole, info = few(idx)
        st = few.init_state(3, "cpu")
        stepped = torch.stack([few.step(idx[:, t], st) for t in range(64)], 1)
    assert torch.allclose(whole, stepped, atol=1e-9) and info["passes"] == st["passes"] and ran and 2 <= ran[0] <= 64

    # a checkpoint from before the option: no `near` in what it saved, and it runs as it did
    far.tok = Vocab([chr(97 + i // 26) + chr(97 + i % 26) for i in range(50)])
    save(far, tmp_path)
    ck = torch.load(tmp_path / "model.pt")
    assert ck["cfg"].pop("near") is False
    torch.save(ck, tmp_path / "model.pt")
    back = load(tmp_path / "model.pt")  # in 32 bits, as a checkpoint is kept
    assert not back.c.near and torch.allclose(back(idx)[0].double(), plain, atol=1e-4) and not torch.allclose(whole_near, plain, atol=1e-2)


def test_the_read_inside_a_chunk_by_keys_is_the_same_number():
    """`Overlay.fast_near`, which training sets (the user, 18 November: "Take the improved findings
    yes"): what a token reads of its chunk's own writes, found by matching its keys with the list
    of the chunk's writes (`overlap`) and not read off a table of every write's code. In 64
    bits: `inside`, `nearby` and `nearby_rows` give the table's numbers and gradients on codes
    that share keys (the case that matters: without shared keys nothing is read); a whole model
    gives the same outputs, overlay and gradients, also where tokens go past `max_loops` and are
    run alone (`beyond`, `nearby_rows`); and the pairs made a few at a time (`_Pairs`, `BLOCK`)
    give the same numbers, with nothing kept for a pair until the backward pass, which is what
    the form was adopted with ("Work to reduce the memory usage")."""
    import slm.memory as code
    from torch.nn.functional import normalize
    kw = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
              n_pre=2, no_m=True, small_emb=True, after_spot=True, near=True)

    def built(**more):
        torch.manual_seed(4)
        m = thoughtful(small(**kw, **more))
        with torch.no_grad():
            m.mem.gate.bias.fill_(1.0)  # most tokens write
        return m

    m = built()
    mem = m.mem
    assert not mem.fast_near  # a model as it is loaded reads the table: only training sets it
    torch.manual_seed(1)
    q = normalize(torch.randn(3, 16, 32, dtype=torch.double), dim=-1)
    q[:, 9], q[:, 12] = q[:, 3], q[:, 3] + 0.05 * torch.randn(3, 32, dtype=torch.double)  # a key written again, and one close to it
    (idx, val), (ridx, rval) = mem.code(q), mem.code(normalize(q + 0.1 * torch.randn_like(q), dim=-1))
    val, rval = val.detach().requires_grad_(), rval.detach().requires_grad_()
    v, g, dM = torch.randn(3, 16, 16, dtype=torch.double, requires_grad=True), torch.rand(3, 16, 1, dtype=torch.double), torch.randn(3, 256, 16, dtype=torch.double) * 0.1
    g[:, -3:] = 0  # padding writes nothing
    g.requires_grad_()
    own, at = torch.tensor([0, 2, 2, 1, 0]), torch.tensor([5, 15, 0, 9, 12])
    block = code.BLOCK

    def read(fast):
        mem.fast_near = fast
        near = mem.inside(q, (idx, val), v, g, mem.recall((idx, val), dM))
        whole = mem.nearby((ridx, rval), *near)
        rows = mem.nearby_rows((ridx[own, at], rval[own, at]), *near, own, at)
        assert isinstance(near[0], tuple) == fast and torch.allclose(rows, whole[own, at], atol=1e-12)
        loss = (whole * torch.arange(whole.numel(), dtype=torch.double).view_as(whole).cos()).sum() + rows.pow(2).sum()
        return near[1], near[2], whole, rows, *torch.autograd.grad(loss, (val, rval, v, g))

    try:
        out = {fast: read(fast) for fast in (False, True)}
        assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(out[False], out[True]))
        assert out[True][2].abs().max() > 1e-3 and all(x.abs().max() > 1e-6 for x in out[True][4:])  # something is read, and every gradient is there

        tokens = torch.where(torch.rand(3, 64) < 0.3, VOCAB + torch.randint(0, 50, (3, 64)), torch.randint(0, 256, (3, 64)))
        for more in ({}, {"cap": 7}):
            m = built(**more)
            ran, beyond = [], m.beyond
            m.beyond = lambda x, rows, *args, **kws: (ran.append(len(rows)), beyond(x, rows, *args, **kws))[1]
            if more:
                with torch.no_grad():
                    m.halt.bias.fill_(0.4)  # some tokens go on past `max_loops`, few enough to be run apart
            outs = {}
            for fast in (False, True):
                m.mem.fast_near = fast
                m.zero_grad()
                got, st = m(tokens)
                (got.double().pow(2).mean() + st["dM"].pow(2).sum()).backward()
                outs[fast] = got.detach(), st["dM"].detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
            (a, da, ga), (b, db, gb) = outs[False], outs[True]
            assert torch.allclose(a, b, atol=1e-9) and torch.allclose(da, db, atol=1e-9) and ga.keys() == gb.keys()
            assert all(torch.allclose(ga[k], gb[k], atol=1e-9) for k in ga) and bool(ran) == bool(more)

        # the pairs 37 at a time, in many runs: the same numbers and gradients. And what a pass keeps for the backward
        # pass: for each of the tokens' keys a place and a count, and the runs; nothing for a pair
        code.BLOCK = 37
        assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(out[False], read(True)))
        got = mem.overlap(ridx.flatten(0, 1), rval.flatten(0, 1), torch.arange(3).repeat_interleave(16), mem.keyed((idx, val)))
        node = got.grad_fn.next_functions[0][0]  # under the view: `_Pairs`
        start, n, runs = node.kept[:3]
        assert type(node).__name__ == "_PairsBackward" and (start.dtype, n.dtype) == (torch.int32, torch.int16) and len(start) == len(n) == 3 * 16 * 8
        assert len(runs) > 3 and all(0 < size < 37 + 16 for *_, size in runs)
        assert sum(size for *_, size in runs) == int(n.sum()) > 3 * 16 * 8  # more pairs than the tokens have keys: keys are shared
        assert not any(torch.is_tensor(x) and len(x) > 3 * 16 * 8 for x in node.kept)
    finally:
        mem.fast_near, code.BLOCK = False, block


def test_crowding_as_one_sum_a_key_is_the_same_number():
    """`Overlay.fast_crowd`, which training sets: how crowded each write's key direction is,
    summed a key instead of read off a table of every token's code. The same crowding, the
    same overlay written and the same gradients, in 64 bits; and it is not the trivial case
    (some keys are shared by several writes of a chunk, so some crowding is above 1)."""
    torch.manual_seed(3)
    m = lively(small(expand=256, active=8, words=50, in_proj=True, no_m=True, small_emb=True))
    mem = m.mem
    with torch.no_grad():
        mem.gate.bias.fill_(1.0)  # most tokens write
    q = torch.nn.functional.normalize(torch.randn(6, 16, 32, dtype=torch.double), dim=-1)
    q[:, 8:] = q[:, :8] + 0.05 * torch.randn(6, 8, 32, dtype=torch.double)  # later tokens with nearly the keys of earlier ones
    idx, val = mem.code(torch.nn.functional.normalize(q, dim=-1))
    g = torch.rand(6, 16, 1, dtype=torch.double)
    plain = mem.crowding(idx, val, g)
    mem.fast_crowd = True
    try:
        fast = mem.crowding(idx, val, g)
        assert torch.allclose(plain, fast, atol=1e-12) and (plain > 1).sum() > 20 and (val >= 0).all()
        tokens = torch.where(torch.rand(3, 64) < 0.3, VOCAB + torch.randint(0, 50, (3, 64)), torch.randint(0, 256, (3, 64)))
        outs = {}
        for name, on in (("plain", False), ("fast", True)):
            mem.fast_crowd = on
            m.zero_grad()
            out, st = m(tokens)
            (out.double().pow(2).mean() + st["dM"].pow(2).sum()).backward()
            outs[name] = out.detach(), st["dM"].detach(), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
        (a, da, ga), (b, db, gb) = outs["plain"], outs["fast"]
        assert torch.allclose(a, b, atol=1e-10) and torch.allclose(da, db, atol=1e-10) and float(da.abs().sum()) > 0
        assert ga.keys() == gb.keys() and all(torch.allclose(ga[k], gb[k], atol=1e-9) for k in ga) and sum(float(v.abs().sum()) > 0 for v in ga.values()) > 10
    finally:
        mem.fast_crowd = False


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
            asked, res = t.plain[len("is there a file "):-1], t.toks.index(RES)
            listing = WORDS.dec(t.toks[res + 1:t.toks.index(END, res)]).split()
            two, chain, spots = WORDS.enc(asked)[:2], t.trace.get(0, ()), t.spots.get(0, ())
            assert t.start == len(t.toks) - len(WORDS.enc(t.answer)) - 1 > res and t.answer == ("yes" if asked in listing else "no")
            assert len(chain) == len(spots) == 2 and set(t.trace) <= {0} and all(said == tuple(two) for said in chain)
            (i, j), found = spots
            assert t.toks[i:j + 1] == two and j == i + 1 and i - 1 - len(WORDS.enc(t.prompt[:t.prompt.rindex(asked)].rstrip())) in (0, 1)  # in the question, however it is worded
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


def test_a_comparison_in_an_order_is_walked_down_by_the_pointer():
    """`descended`: "is a > b?" is thought through by a walk down from a on which every pass points, the walk
    `order` takes to the smallest. The first pass says a, the name the question takes for the bigger one
    whichever end it is asked from, and points at the name after `a >`; each later pass says the name it
    reads back and points at the name after that one's `>`, four tokens on; the pass that reads back b points
    at b in the question, and a pass that finds no name points nowhere: yes exactly where the last pass
    found a place.

        aims > quarreling. bri > aims. quarreling > patty. bri is bigger than aims, yes or no?            yes
            `bri` -> aims in `bri > aims` | `aims` -> aims in the question
        wes > eve. dan > wes. fay > lee. lee > jon. cal > ann. ann > sue. mia > cal. jon > mia. tell me if lee < mia.   no
            `mia` -> cal | `cal` -> ann | `ann` -> sue | `sue` -> nowhere

    Why (19 November). Said without pointing, and starting with the name BELOW a (two lookups in one pass), the
    chain was not learned beside `order`'s pointing walk over the same statements: `bigger` 57.5 / 44.6% in
    exp-mxh-dc-g0 where ten runs had 73-99 / 83-98%, its first step wrong in 97% of the chains. A path of STEPS
    names leaves the loop no pass for the last one: the chain is cut before it, and the pass that reads back
    the last name answers. A turn whose names are several tokens (a model that reads bytes) keeps the path,
    said, and has no places."""
    import slm.tasks as T
    from slm.tasks import descended, t_bigger
    for prompt, about, a, b, path, says, where in (
            ("aims > quarreling. bri > aims. quarreling > patty. bri is bigger than aims, yes or no?", ("bri", "aims", ">", "bigger"), "bri", "aims", ["aims"],
             ["bri", "aims"], ["bri > aims.", "bri is bigger than aims,"]),
            ("wes > eve. dan > wes. fay > lee. lee > jon. cal > ann. ann > sue. mia > cal. jon > mia. tell me if lee < mia.", ("lee", "mia", "<", "smaller"), "mia", "lee",
             ["cal", "ann", "sue"], ["mia", "cal", "ann", "sue"], ["mia > cal.", "cal > ann.", "ann > sue.", None])):
        w, body, toks = World(random.Random(0), 0, WORDS), prompt[:prompt.rindex(". ")], WORDS.enc(prompt)
        w.q = ("cmp", about, prompt[len(body) + 2:])  # as `ask` leaves it
        steps, spots = descended(w, prompt, body, a, b, path)
        assert steps == says and [None if pl == NOWHERE else WORDS.dec(toks[pl[0] - 4:pl[1] + 2]) for pl in spots] == where
    w, seen = World(random.Random(7), 0, WORDS), Counter()
    for _ in range(400):
        w.trace, w.spots = {}, {}
        prompt, policy = t_bigger(w)
        answer, toks = policy(None), WORDS.enc(prompt)
        *said, ask = first(w, prompt).split(". ")
        below = dict(s.split(" > ") for s in said)
        m = re.fullmatch(r"is (\w+) ([<>]) (\w+)\?", ask)
        a, b = (m.group(1), m.group(3))[::1 if m.group(2) == ">" else -1]  # asked from either end: `is b < a?` is the same question
        walk, at = [], a  # the walk, from the statements alone
        while at in below and at != b:
            at = below[at]
            walk.append(at)
        chain, spots = [WORDS.dec(list(item)) for item in w.trace[0]], w.spots[0]
        assert set(w.trace) == set(w.spots) == {0} and chain == ([a] + walk)[:STEPS] and len(spots) == len(chain) and answer == ("yes" if at == b else "no")
        for r, (i, j) in enumerate(spots[:len(walk)]):  # every name of the walk is pointed at where it stands after the name before it, by the pass that says that one
            assert i == j and WORDS.dec(toks[i - 4:i + 1]) == f"{chain[r]} > {walk[r]}"
        if len(walk) == STEPS:  # cut: every pass points into the statements, and none says the last name
            assert len(chain) == STEPS and chain[-1] == walk[-2]
            seen["cut"] += 1
        elif answer == "yes":  # b's place in the question, after every statement
            (i, j), asked = spots[-1], len(WORDS.enc(prompt[:len(prompt) - len(w.q[2])].rstrip()))
            assert asked <= i == j and WORDS.dec([toks[i]]) == b == chain[-1] and prompt.endswith(w.q[2])
        else:  # the smallest of a's order, and b is not below a
            assert spots[-1] == NOWHERE and chain[-1] not in below and b not in walk
        seen[answer] += 1
        seen["asked from the smaller end"] += w.q[1][2] == "<"
        seen["long"] += len(chain) >= 5
    assert seen["yes"] > 150 and seen["no"] > 150 and seen["asked from the smaller end"] > 150 and seen["cut"] > 8 and seen["long"] > 60, seen
    w = World(random.Random(2), 0)  # bytes: a name is several tokens
    for _ in range(40):
        w.trace, w.spots = {}, {}
        prompt, _ = t_bigger(w)
        *said, ask = first(w, prompt).split(". ")
        below, (a, _, b) = dict(s.split(" > ") for s in said), re.fullmatch(r"is (\w+) ([<>]) (\w+)\?", ask).groups()
        (a, b), walk = ((a, b) if " > " in ask else (b, a)), []
        while a in below and a != b:
            a = below[a]
            walk.append(a)
        assert not w.spots and w.trace == ({0: T.said(w, walk)} if len(T.said(w, walk)) <= STEPS else {})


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
    files it finds. With the files kept it has every turn right, as it has turn by turn: what
    the user does to the files between two turns (a file saved, changed, cleaned away) reaches
    the kept files too. (Until 18 November it did not, and nothing could score past the first
    such change of a conversation.) Then the stand-in spoils one write. Scored turn by turn
    (each turn starting from the expert's files) that is one wrong turn; with the files kept,
    every turn after it is wrong until something writes that file again."""
    import evaluate
    from slm.data import fixed_convs
    m = SLM(small(words=len(WORDS), in_proj=True)).eval()
    m.tok = WORDS
    convs = fixed_convs(4, 1024, 16, "carry", WORDS)
    assert any(a.fs_after != b.fs_before for c in convs for a, b in zip(c.turns, c.turns[1:])), "no file changes between two turns: the test would show nothing"

    def wrong_after(i, k):
        """The turns that are wrong when the write of turn k is spoiled: up to the turn that writes the file again."""
        turns = convs[i].turns
        name = next(name for name, text in turns[k].fs_after.items() if turns[k].fs_before.get(name) != text)
        for j in range(k + 1, len(turns)):
            if turns[j - 1].fs_after.get(name) != turns[j].fs_before.get(name) or turns[j].fs_before.get(name) != turns[j].fs_after.get(name):
                return j - k  # the user, or the turn itself, has written it again
        return len(turns) - k

    writes = [(i, k) for i, c in enumerate(convs) for k, t in enumerate(c.turns[:-3])
              if any(t.fs_before.get(name) != text for name, text in t.fs_after.items())]
    spoil = next(w for w in writes if 2 <= wrong_after(*w) < len(convs[w[0]].turns) - w[1])  # wrong for a while, and then right again

    def stand_in(spoil):
        def run(model, streams, state, on_idle, overlay, thr):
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
        return run

    turns = sum(len(c.turns) for c in convs)
    right = lambda score: sum(v for (_, col), v in score.items() if col == 0)
    monkeypatch.setattr(evaluate, "run", stand_in(None))
    assert right(evaluate.closed_loop(m, convs)[0]) == turns == right(evaluate.closed_loop(m, convs, carry=True)[0])
    monkeypatch.setattr(evaluate, "run", stand_in(spoil))
    by_turn, kept = evaluate.closed_loop(m, convs)[0], evaluate.closed_loop(m, convs, carry=True)[0]
    assert right(by_turn) == turns - 1 and right(kept) == turns - wrong_after(*spoil)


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
    # The last step of a chain may be left unsaid (18 November): the gate stops at the pass that can already answer.
    s, a = case()
    s[1, 0, 0] = -1  # nothing said at the last pass
    assert not chain_misses(gold, spot, s, a).any()
    s, a = case()
    s[1, 0, 0, 0] = 5  # ... but a last step said wrong is a miss
    assert chain_misses(gold, spot, s, a).tolist() == [[True, False, False]]
    s, a = case()
    s[0, 0, 0], a[0, 0, 0] = -1, -1  # ... and so is a step before the last left out, with its place
    assert chain_misses(gold, spot, s, a).tolist() == [[True, False, False]]
    s, a = case()
    s[:, 0, 1], a[:, 0, 1] = -1, -1  # ... and a chain not said at all: only its last step is free
    assert chain_misses(gold, spot, s, a).tolist() == [[False, True, False]]
    one, at = none(2, 1, 1, 2), none(2, 1, 1, 2)  # a chain of one step that points: left unsaid, it is its own last step
    one[0, 0, 0, 0], at[0, 0, 0] = 7, torch.tensor([3, 4])
    assert not chain_misses(one, at, none(2, 1, 1, 2), none(2, 1, 1, 2)).any()


def test_questions_take_their_words_from_long_lists_held_out_words_too():
    """With a word vocabulary, half the time: implication atoms from any word no rule is written
    with, passages' people and things from the names and things of the story corpus. From 19
    November (the user: "we should drop the hold outs on grammar and words entirely") training
    draws the held-out words (`held`, one in eight) as often as any other; SPLIT = "held" still
    draws nothing else, as the old probes ask. In bytes the short lists stay."""
    import slm.tasks as T
    r, wide, used = random.Random(0), 0, set()
    for i in range(600):
        w = World(r, tok=WORDS)
        prompt = (chain(w, i % 3 == 0)[0], both(w)[0])[i % 2]
        names = {x for x in re.findall(r"[a-z]+", prompt) if x in WORDS} - T.STOP
        assert names
        wide, used = wide + bool(names - set(T.WORDS)), used | names
    assert 0.4 < wide / 600 < 0.6 and len(used) > 1500, (wide, len(used))
    share = sum(map(T.held, used - set(T.WORDS))) / len(used - set(T.WORDS))
    assert 0.09 < share < 0.16, share  # the held-out words among the words drawn: about one in eight, as among the words of the list
    assert sum(T.held(x) for x in WORDS.words) > 300 and all(x in WORDS for ws in T.MANY.values() for x in ws)
    for _ in range(50):
        prompt = chain(World(r))[0]  # in bytes
        assert set(re.findall(r"[a-z]+", prompt)) <= set(T.WORDS) | T.STOP
    known = set(T.PEOPLE + T.THINGS + T.ANIMALS + T.NAMES) | set(T.WORDS)
    grammar = set("has have had an is the gave to likes like does who what color where in on under by near".split()) | set(T.COLORS + T.FOODS) | {x for s in T.SPOTS for x in s.split()}
    words = lambda forms: {x for form in forms for x in re.findall(r"[a-z]+", re.sub(r"\{\d*\}", " ", form))}
    wordings = words(form for forms in T.WORDED.values() for form in forms) | words(T.LEADS + T.ASKS)  # the ways a question is asked, and what may stand before it
    assert not any(T.held(x) for x in wordings - T.TAUGHT) and wordings | words(form for forms in T.UNSEEN.values() for form in forms) <= set(WORDS.words)
    grammar |= wordings
    seen, taken = Counter(), {"train": set(), "held": set()}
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
                assert drawn <= set(WORDS.words) and (split == "train" or all(map(T.held, drawn))), sorted(x for x in drawn if not T.held(x))[:5]
                taken[split] |= {x for x in drawn if T.held(x)}
                if split == "held":  # ... and no word training shows whatever `held` says: a word of a short list, or one a question is written with
                    shown = ({x for x in re.findall(r"[a-z]+", text) if len(x) > 1} - grammar - T.STOP) & T.TAUGHT
                    assert not shown, sorted(shown)[:5]
                seen[split] += bool(drawn)
        finally:
            T.SPLIT = "train"
    assert seen["train"] > 200 and seen["held"] > 250, seen
    assert len(taken["train"]) > 100 and len(taken["held"]) > 200, {k: len(v) for k, v in taken.items()}  # training draws held-out words: many different ones
    lists = set(T.WORDS + T.NAMES + T.PEOPLE + T.THINGS + T.ANIMALS)
    assert lists <= T.TAUGHT and sum(map(T.held, lists)) >= 14  # the short lists hold held-out words, and training draws them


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
        assert answer == str(a + b if op == "+" else a - b) and set(w.trace) == set(w.spots) == set(range(len(answer)))
        for at, chain in w.trace.items():
            carry, column, cols, spots = 0, [], max(len(str(a)), len(str(b))), w.spots[at]
            sign = answer.startswith("-") and at == 0  # the "-": a - b itself through every column, and what the last one borrows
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
                    if op == "-" and a < b and not sign:  # the digits of a difference below zero are those of b - a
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
            if sign:
                assert len(chain) == cols + 1 and c == 1  # it borrows out of the last column: a is the smaller
                seen["the sign"] += 1
                continue
            assert str(d) == answer[at]
            seen["carried out" if op == "+" and len(chain) > cols + 1 else "stepped down" if len(chain) > cols + 1 else "a later digit" if at > answer.startswith("-") else "first digit"] += 1
        seen["negative"] += answer.startswith("-")
        assert (0 in w.trace) and (not answer.startswith("-") or len(w.trace[0]) == cols + 1)
    assert all(seen[k] > 20 for k in ("carried out", "stepped down", "a later digit", "first digit", "negative", "one number is shorter")), seen
    assert seen["the sign"] == seen["negative"]


def test_a_product_is_worked_a_column_a_pass():
    """`23 * 4`: as a sum, from the right. A pass points at the next digit of the first number and
    at the one digit of the second; the pass after it says that column's digit and what it
    carries, 0 to 8; what the last column carries is said in a pass of its own."""
    r, seen = random.Random(0), Counter()
    for _ in range(300):
        w = World(r, tok=WORDS)
        prompt, policy = t_mul(w)
        a, b = map(int, re.search(r"(\d+) \* (\d+)", prompt).groups())
        answer, toks = policy(None), WORDS.enc(prompt)
        digit = lambda i: int(WORDS.dec([toks[i]]))
        assert answer == str(a * b) and 2 <= b <= 9 and set(w.trace) == set(w.spots) == set(range(len(answer)))
        for at, chain in w.trace.items():
            carry, cols, spots = 0, len(str(a)), w.spots[at]
            assert len(chain) == len(spots) >= 2 and [WORDS.dec([t]) for t in chain[0]] == ["0"]
            for k in range(1, len(chain)):
                d, c = (int(WORDS.dec([t])) for t in chain[k])
                i, j = spots[k - 1]
                if k <= cols:
                    assert digit(i) == a // 10 ** (k - 1) % 10 and digit(j) == b
                    total = digit(i) * b + carry
                    assert (d, c) == (total % 10, total // 10)
                    carry = c
                else:  # the product is a digit longer than the first number
                    assert k == cols + 1 and carry and (d, c) == (carry, 0) and spots[k] == spots[k - 1]
                    seen["carried out"] += 1
            assert str(d) == answer[at]
        seen["two digits"] += a > 9
    assert seen["carried out"] > 50 and seen["two digits"] > 200, seen


def test_division_and_widened_arithmetic_silent_loops():
    """Silent-loop `t_div` (1-digit and 2-digit divisors, <= 7 passes, <= SLOTS tokens/pass, zero `<think>`),
    plus widened 5-digit `t_add`/`t_sub` and 4-digit `t_mul` when loop reach allows (`FIT=36` / `REACH=36`)."""
    import slm.tasks as T
    from slm.tok import BYTES

    r, seen = random.Random(0), Counter()
    # 1. `t_div` across BYTES, WORDS, and Unigram-24k (if present)
    toks_to_test = [BYTES, WORDS]
    uni_p = Path(__file__).resolve().parent.parent / "runs/diag/words/unigram24k-mix18.json"
    if uni_p.exists():
        toks_to_test.append(Vocab.load_file(uni_p))
    for tok in toks_to_test:
        for _ in range(150):
            w = World(r, tok=tok)
            prompt, policy = t_div(w)
            m = re.search(r"(\d+)\s*/\s*(\d+)", prompt)
            assert m, prompt
            a, b = int(m.group(1)), int(m.group(2))
            answer = policy(None)
            assert a % b == 0 and answer == str(a // b) and 2 <= b <= 99
            assert set(w.trace) == set(w.spots) == set(range(len(answer)))
            ptoks = tok.enc(prompt)
            digit = lambda pos: int(tok.dec([ptoks[pos]]))
            sa, sb = str(a), str(b)
            lead = len(sa) - len(answer)
            for at, chn in w.trace.items():
                spots = w.spots[at]
                assert 2 <= len(chn) == len(spots) <= STEPS
                assert all(0 < len(step) <= SLOTS for step in chn)
                assert all(0 <= i <= j < len(ptoks) for i, j in spots)
                assert tok.dec(list(chn[0])) == "0"
                if b < 10:
                    seen["div_1d"] += 1
                    rem = 0
                    for k in range(1, len(chn)):
                        d_got, rem_got = (int(tok.dec([t])) for t in chn[k])
                        i, j = spots[k - 1]
                        assert digit(i) == int(sa[k - 1]) and digit(j) == b
                        t_val = 10 * rem + digit(i)
                        assert (d_got, rem_got) == divmod(t_val, b)
                        rem = rem_got
                    assert str(d_got) == answer[at]
                else:
                    seen["div_2d"] += 1
                    assert len(chn) == 2 * (lead + at) + 1
                    i0, j0 = spots[0]
                    assert digit(i0) == int(sa[0]) and digit(j0) == int(sb[0])
                    assert tok.dec(list(chn[1])) == f"{int(sa[0]):02d}"
                    rem = int(sa[0])
                    for step_i in range(1, lead + at + 1):
                        ip, jp = spots[2 * step_i - 1]
                        assert digit(ip) == int(sa[step_i]) and digit(jp) == int(sb[1])
                        d_exp, rem = divmod(10 * rem + digit(ip), b)
                        assert tok.dec(list(chn[2 * step_i])) == str(d_exp)
                        if 2 * step_i + 1 < len(chn):
                            iq, jq = spots[2 * step_i]
                            assert digit(iq) == int(sa[step_i]) and digit(jq) == int(sb[0])
                            assert tok.dec(list(chn[2 * step_i + 1])) == f"{rem:02d}"
                    assert tok.dec(list(chn[-1])) == answer[at]
    assert seen["div_1d"] > 100 and seen["div_2d"] > 150, seen

    # 2. Widened 5-digit `t_add`/`t_sub` and 4-digit `t_mul` when FIT=36 (Stage-1 --flex) / REACH=36 (Stage-2)
    old_fit, old_reach = T.FIT, T.REACH
    try:
        T.FIT = 36
        for _ in range(300):
            w = World(r, tok=WORDS)
            w.training, w.varied_body = True, 1.0
            op, fn = r.choice((("+", t_add), ("-", t_sub)))
            prompt, policy = fn(w)
            a, b = map(int, re.search(rf"(\d+)\s*\{op}\s*(\d+)", prompt).groups())
            ans = policy(None)
            assert ans == str(a + b if op == "+" else a - b)
            assert set(w.trace) == set(w.spots) == set(range(len(ans)))
            seen["addsub_5d"] += max(len(str(a)), len(str(b))) == 5
            seen["addsub_4d"] += max(len(str(a)), len(str(b))) == 4
            w2 = World(r, tok=WORDS)
            w2.training, w2.varied_body = True, 1.0
            pm, polm = t_mul(w2)
            am, bm = map(int, re.search(r"(\d+)\s*\*\s*(\d+)", pm).groups())
            ansm = polm(None)
            assert ansm == str(am * bm) and 2 <= bm <= 9
            assert set(w2.trace) == set(w2.spots) == set(range(len(ansm)))
            assert all(len(c) <= STEPS for c in w2.trace.values())
            seen["mul_4d"] += len(str(am)) == 4
            seen["mul_3d"] += len(str(am)) == 3
    finally:
        T.FIT, T.REACH = old_fit, old_reach
    assert seen["addsub_5d"] > 80 and seen["addsub_4d"] > 30 and seen["mul_4d"] > 60 and seen["mul_3d"] > 30, seen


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
        prompt = first(w, prompt)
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
    the model for no logits (`SLM.step` with `head=False`), and while some are, for theirs alone
    (`head` the streams, from 19 November). Conversations must run exactly as they do when it asks
    for every stream's every time."""
    torch.manual_seed(0)
    m = lively(small(expand=256, active=8))
    prompts = [["ab", "what is in f"], ["a longer first question", "c"]]

    def go(always):
        asked, step = [], m.step

        def asking(*a, head=True, **kw):
            some = isinstance(head, torch.Tensor)
            asked.append("some" if some else head)
            if always:  # every stream's logits, and of them the ones asked for
                out = step(*a, head=True, **kw)
                return out[head] if some else out
            return step(*a, head=head, **kw)
        m.step = asking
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
    assert asked.count(False) > 20 and asked.count(True) + asked.count("some") >= 12 and asked.count("some")  # skipped through the prompts, asked for every token a stream wrote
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the flash kernel: on the card")
def test_attention_on_the_card_in_16_bits_is_the_masked_attention():
    """(slm/layers.py; 20 November, a second review's part 2, item 3, and finding 8) On the card in 16 bits (bfloat16 and
    float16) a block's chunks after the first attend through the flash kernel, its causal mask aligned to the lower right
    (grouped keys and values as they are): the kernel is dispatched for them, uncompiled and compiled, forward and backward
    (two calls a block each way: the first chunk's and the rest's), and the output and the gradients of the input and of
    every weight are those of the mask written out, to 16-bit rounding. With the flash kernel turned off (`sdpa_kernel`)
    it is not called, and the numbers are the same."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import ProfilerActivity, profile
    from slm.model import Block, rope
    torch.manual_seed(0)
    cfg, B, n = small(head=16, kv_heads=2, qk_norm=True), 3, 4  # (the kernel takes heads of a multiple of 8 units)
    C, blk = cfg.chunk, Block(cfg).cuda()
    x, cis = torch.randn(B, n * C, cfg.d, device="cuda"), rope(0, n * C, cfg.hd, "cuda")
    ref = Block(cfg).double().cuda()
    ref.load_state_dict(blk.state_dict())
    xr = x.double().requires_grad_()
    want = ref(xr, cis, C)
    want.square().sum().backward()
    wants = {name: p.grad for name, p in ref.named_parameters()}

    def run(f, dt):
        blk.zero_grad()
        xx = x.clone().requires_grad_()
        with torch.autocast("cuda", dt):
            got = f(xx, cis, C)
        got.float().square().sum().backward()
        assert (got.double() - want).abs().max() <= 2e-2 * want.abs().max()
        assert (xx.grad.double() - xr.grad).abs().max() <= 3e-2 * xr.grad.abs().max()
        for name, p in blk.named_parameters():
            assert (p.grad.double() - wants[name]).abs().max() <= 3e-2 * wants[name].abs().max(), name

    def flash(f, dt):  # -> the flash kernel's calls, forward and backward, in a run (compiled: after its first)
        run(f, dt)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            run(f, dt)
        ops = Counter(e.name for e in prof.events())
        return ops["aten::_scaled_dot_product_flash_attention"], ops["aten::_scaled_dot_product_flash_attention_backward"]
    for dt in (torch.bfloat16, torch.float16):
        for f in (blk, torch.compile(blk, fullgraph=True)):
            assert flash(f, dt) == (2, 2), (dt, f is blk)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            assert flash(blk, dt) == (0, 0), dt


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
    import slm.tasks as T
    r, yes, no, unsaid, unstated = random.Random(0), 0, 0, 0, 0
    w = World(r, 0, WORDS)
    for _ in range(600):
        w.trace, w.spots = {}, {}
        prompt, policy = t_passage(w)
        answer, prompt = policy(None), T.first(w, prompt)
        if answer in ("yes", "no"):  # its thoughts are words of the passage: what it says about the thing asked
            assert 1 <= len(w.trace[0]) <= STEPS and all(WORDS.dec(list(item)).strip() in prompt[:prompt.rindex(". ") + 1].lower() for item in w.trace[0])
            # (from 19 November) ... each pointed at where it stands, the last in the question: found there for yes, nowhere for no
            assert len(w.spots[0]) == len(w.trace[0]) >= 3 and w.trace[0][-1] == w.trace[0][-2] and (w.spots[0][-1] == T.NOWHERE) == (answer == "no")
            assert all(spot not in (T.NOWHERE, T.QUIET) for spot in (w.spots[0][0], w.spots[0][-2]))
        assert all(word.lower() in WORDS for word in re.findall("[A-Za-z]+", prompt)) and len(WORDS.enc(prompt)) <= 64
        passage = prompt[:prompt.rindex(". ") + 1]
        yes, no = yes + (answer == "yes"), no + (answer == "no")
        if answer == "it does not say" and prompt[len(passage) + 1:].lower().startswith("does "):  # a liking the passage does not state: it says
            who, food = re.fullmatch(r"does (\w+) like (\w+)\?", prompt[len(passage) + 1:].lower()).groups()  # what they do like, and that somebody else likes this
            liked = dict(re.findall(r"(\w+) likes (\w+)\.", passage.lower()))
            assert liked[who] != food and food in liked.values()  # (from 19 November: the person, what they like, and that again, which the question does not name)
            assert [WORDS.dec(list(item)).strip() for item in w.trace[0]] == [who, liked[who], liked[who]] and len(w.spots[0]) == 3 and w.spots[0][-1] == T.NOWHERE
            unstated += 1
            continue
        if answer == "it does not say":  # ... or the passage has no sentence that says it of the thing asked about, and the first pass points at nothing
            q = prompt[len(passage) + 1:].lower()
            x, unsaid = q.rstrip("?").split()[-1], unsaid + 1
            says = (rf" has an? \w+ {x}\.| gave the {x} to " if q.startswith("who has") else rf" likes {x}\." if q.startswith("who likes") else
                    rf" has an? \w+ {x}\.|The {x} is (?!in |on |under |by )" if q.startswith("what color") else rf"The {x} is (in|on|under|by) ")
            assert not re.search(says, passage) and w.spots[0] == (T.NOWHERE,) and [WORDS.dec(list(item)).strip() for item in w.trace[0]] == [x]
            continue
        assert answer in ("yes", "no") or answer in passage
        if " gave the " in prompt and "have the" in prompt.lower():  # asked of a thing that changed hands
            giver, thing, taker = re.search(r"(\w+) gave the (\w+) to (\w+)\.", prompt).groups()
            asked = re.search(r"oes (\w+) have the (\w+)\?", prompt).groups()
            if asked[1] == thing and asked[0] in (giver, taker):
                assert answer == ("yes" if asked[0] == taker else "no")
    assert 80 < yes < 160 and 60 < no + unstated < 160 and abs(yes - no - unstated) < 50 and unstated > 5, (yes, no, unstated)  # two questions in five are yes / no
    assert 30 < unsaid < 140, unsaid  # and some of the who / what color / where questions ask what the passage does not say


def test_every_digit_of_a_variable_answer_is_found_through_the_chain():
    """Each token of the number has the chain of variables as its thoughts, and `deref_alike` asks
    only for a two-digit number that another number in the prompt starts like."""
    w = World(random.Random(0), 0, WORDS)
    for task in (t_deref, t_deref_alike) * 150:
        w.trace, w.spots = {}, {}
        prompt, policy = task(w)
        answer = policy(None)
        *stmts, asked = first(w, prompt).rstrip("?").split(". ")
        ref = dict(st.split("=") for st in stmts)
        at, path = asked, []
        while not ref[at].isdigit():
            at = ref[at]
            name = WORDS.enc(at)
            path += [tuple(name[:SLOTS])] if w.spots else [tuple(name[i:i + SLOTS]) for i in range(0, len(name), SLOTS)]
        assert ref[at] == answer
        assert len(WORDS.enc(answer)) in (1, 2) and w.trace == ({i: tuple(path) for i in range(2)} if path else {})  # the first digit, and the second or the <eot> in its place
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
        prompt = first(w, prompt)
        answer, said = policy(None), prompt[:prompt.rindex(". ") + 1]
        q, thoughts = prompt[len(said) + 1:].lower(), [WORDS.dec(list(item)).strip() for item in w.trace.get(0, ())]
        x, lost = q.split()[-1].rstrip("?"), answer == "it does not say" and not q.startswith("does ")  # the passage does not say it: the thing is the one thought
        assert (answer in said or answer in ("yes", "no") or lost or q.startswith("does ")) and len(WORDS.enc(prompt)) <= 64 and (not lost or thoughts == [x])
        if q.startswith("who"):
            assert thoughts[0] == x and (lost or thoughts[-1] == answer.lower())
            return "who", len(re.findall(" likes " if "likes" in q else " has an? ", said)) > 1
        if q.startswith("what color"):
            assert thoughts == [x]
            return "color", (lost or bool(re.search(rf" has an? \w+ {x}\.", said))) and len(re.findall(r" has an? \w+ \w+\.|The \w+ is \w+\.", said)) > 1
        if q.startswith("where"):
            assert thoughts == [x]
            return "where", len(re.findall(r"The \w+ is (in|on|under|by) ", said) if lost else re.findall(rf"The \w+ is {answer.split()[0]} ", said)) > 1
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



def test_a_rule_can_need_a_thing_not_to_be_true():
    """`chain_not`: half the rules with a second thing need it NOT to be true. The answer is what
    the statements give when they are worked out from scratch (what is said, what plain rules
    give from it, then the rules with two things), and the chain names every second thing on
    its way, says what gives it where it is not said outright, and ends where a rule cannot be
    taken: at a `not` thing that is true, as at an `and` thing that is not."""
    from slm.tasks import both, laid
    w, kinds, plain = World(random.Random(3), 0, WORDS), Counter(), 0
    for _ in range(500):
        prompt, answer, kind, path, met = both(w, nots=0.5)
        *stmts, start, asked = prompt.rstrip("?").split(". ")
        plain += " not " not in prompt  # a set whose one rule with a second thing came out without a `not` can stay so
        assert len(WORDS.enc(prompt)) <= 120
        true = {st.split()[0] for st in stmts + [start] if st.endswith(" is true")}
        rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in stmts if st.startswith("if ")]
        for two in (False, True):  # the second things follow from plain rules alone, so they are settled before a rule asks for one
            while True:
                more = {y for need, y in rules if (len(need) == 2) <= two and y not in true
                        and all((x[4:] not in true) if x.startswith("not ") else (x in true) for x in need)}
                if not more:
                    break
                true |= more
        assert answer == ("yes" if asked.split()[1] in true else "no"), prompt
        steps, spots, does = laid(w, prompt, path, met)
        assert len(steps) == len(does) and (not steps or len(spots) == len(steps)) and len(steps) <= 7
        for said_, what in zip(steps, does):  # a `not` thing that is named is one the rule is written with
            if what.endswith("the rule needs it not to be true"):
                assert f" not {said_} " in prompt
        ends = met["end"].split(":")[0], met["blocked"]
        assert ends in (("yes", False), ("no", False), ("no", True), ("no", "not")) and (answer == "yes") == (ends[0] == "yes")
        if met["blocked"] == "not":  # the chain ends at a thing that is true: said outright, or what gives it is
            last = str(path[-1]).split()
            assert last[-1] in true and (len(last) == 1 or last[0] in true) and spots[-1] == NOWHERE
        kinds[kind.split(",")[0] if kind.startswith("yes") else kind.replace(", hard", "")] += 1
    assert kinds["yes"] > 150 and kinds["no, a rule's second thing is true and must not be"] > 40 and kinds["no, a rule lacks its second thing"] > 40, kinds
    assert plain < 50 and abs(kinds["no, a rule's second thing is true and must not be"] - kinds["no, a rule lacks its second thing"]) < 30, (plain, kinds)  # the two ways a chain is stopped are as common


def test_a_chain_can_look_up_then_compare_then_choose():
    """`var_if`: a variable is followed to its number, a pass for each variable on the way; then
    that number is compared with the one in the question as a difference is worked (18 November):
    a pass says 0 and points at the two units digits, the variable's where it stands in its
    statement and the question's; each pass after it says the column's digit and what it borrows
    and points at the next column; the last borrow tells which is smaller. Where a word is
    asked for, whether the comparison holds is a step of its own before the word. A number that
    is not a token a digit, or a chain too long, keeps the layout of before: the number, then
    that step."""
    from slm.tasks import t_var_if
    w, seen = World(random.Random(4), 0, WORDS), Counter()
    for _ in range(400):
        w.trace, w.spots = {}, {}
        prompt, policy = t_var_if(w)
        answer = policy(None)
        *stmts, q = first(w, prompt).split(". ")
        ref = dict(st.split("=") for st in stmts)
        m = (re.fullmatch(r"if (\S+) ([<>]) (\S+) say (\S+) else say (\S+)", q) or re.fullmatch(r"is (\S+) ([<>]) (\S+)\?", q)
             or re.fullmatch(r"say (\S+) if (\S+) ([<>]) (\S+) else (\S+)", q))
        g = m.groups()
        a, op, b, x, y = (*g[1:4], g[0], g[4]) if q.startswith("say ") else g if q.startswith("if ") else (*g, "yes", "no")
        var = b if a.isdigit() else a
        at, path = var, []
        while not ref[at].isdigit():
            at = ref[at]
            path.append(at)
        value = lambda v: int(v) if v.isdigit() else int(ref[at])
        assert path and (a.isdigit()) != (b.isdigit()) and value(a) != value(b)
        holds = value(a) < value(b) if op == "<" else value(a) > value(b)
        assert answer == (x if holds else y)
        step = [] if q.startswith("is ") else ["yes" if holds else "no"]  # asked for a word: the comparison is a step
        said = [WORDS.dec(list(item)).replace(" ", "") for item in w.trace[0]]
        assert set(w.trace) == {0}
        if w.spots:  # the comparison worked: v - n through every column
            v, n = int(ref[at]), int(a if a.isdigit() else b)
            cols, borrow, toks = max(len(str(v)), len(str(n))), 0, WORDS.enc(prompt)
            digit = lambda i: int(WORDS.dec([toks[i]]))
            spots = w.spots[0]
            assert len(spots) == len(said) and said[:len(path) + 1] == path + ["0"] and said[len(path) + 1 + cols:] == step
            assert all(sp == QUIET for sp in spots[:len(path)]) and all(sp == QUIET for sp in spots[len(path) + 1 + cols:])
            for col in range(cols):
                i, j = spots[len(path) + col]  # the pass before the one that says this column points at its two digits
                dv, dn = v // 10 ** col % 10, n // 10 ** col % 10
                assert i < j and (digit(i) == dv if col < len(str(v)) else digit(i + 1) == int(str(v)[0]))
                assert digit(j) == dn if col < len(str(n)) else digit(j + 1) == int(str(n)[0])
                total = dv - dn - borrow
                borrow = int(total < 0)
                assert said[len(path) + 1 + col] == f"{total % 10}{borrow}"
            assert borrow == (v < n) and spots[len(path) + cols] == spots[len(path) + cols - 1]
            seen["worked"] += 1
        else:
            assert said == path + [ref[at]] + step
        assert len(w.trace[0]) <= STEPS
        assert x not in ref and y not in ref and len(WORDS.enc(prompt)) <= 120
        seen[answer if answer in ("yes", "no") else "word", len(path) > 1] += 1
    assert seen["yes", False] + seen["yes", True] > 30 and seen["no", False] + seen["no", True] > 30 and seen["word", True] > 60, seen
    assert seen["worked"] > 250, seen  # most chains fit the passes of the first stage


def test_a_plain_if_says_whether_the_comparison_holds_before_it_says_the_word():
    """`if a > b say x else say y`: which number is smaller is worked as a difference is (18
    November, `lesser`): a pass says 0 and points at the two units digits, each pass after it
    says the column's digit of a - b and what it borrows and points at the next column; then
    "yes" or "no" is a step of its own, then the word (17 November: asked of one pass, a model
    that could compare still took two and missed the word one time in ten)."""
    from slm.tasks import t_if
    w, seen, worked = World(random.Random(6), 0, WORDS), Counter(), 0
    for _ in range(300):
        w.trace, w.spots = {}, {}
        prompt, policy = t_if(w)
        a, op, b, x, y = re.fullmatch(r"if (\d+) ([<>]) (\d+) say (\S+) else say (\S+)", first(w, prompt)).groups()
        holds = int(a) < int(b) if op == "<" else int(a) > int(b)
        assert policy(None) == (x if holds else y) and x != y and set(w.trace) == {0}
        said = [WORDS.dec(list(item)).replace(" ", "") for item in w.trace[0]]
        if w.spots:
            (a, b), borrow, toks, spots = (int(a), int(b)), 0, WORDS.enc(prompt), w.spots[0]
            cols, digit = max(len(str(a)), len(str(b))), lambda i: int(WORDS.dec([toks[i]]))
            assert len(said) == len(spots) == cols + 2 and said[0] == "0" and said[-1] == ("yes" if holds else "no") and spots[-1] == QUIET
            for col in range(cols):
                i, j = spots[col]
                da, db = a // 10 ** col % 10, b // 10 ** col % 10
                assert i < j and (col >= len(str(a)) or digit(i) == da) and (col >= len(str(b)) or digit(j) == db)
                total = da - db - borrow
                borrow = int(total < 0)
                assert said[1 + col] == f"{total % 10}{borrow}"
            assert borrow == (a < b) and spots[cols] == spots[cols - 1]
            worked += 1
        else:  # numbers that are not a token a digit: the operator, then whether it holds
            assert said == [op, "yes" if holds else "no"]
        seen[holds, prompt.lower().split()[0] in ("if", "say")] += 1  # asked as it was until 17 November, or another way
    assert min(seen.values()) > 30 and len(seen) == 4, seen
    assert worked > 250


def test_a_comparison_of_two_numbers_is_worked_as_a_difference():
    """`is 6 < 634?` (`arith`, 18 November): as a plain `if` and `var_if`, by `lesser`. The answer is
    the pass after the last column."""
    from slm.tasks import lesser
    r, seen = random.Random(2), Counter()
    for _ in range(900):
        w = World(r, tok=WORDS)
        prompt, policy = t_arith(w)
        kind, about, _ = w.q
        if kind != "cmp":
            continue
        a, b, op = about[:3]
        assert policy(None) == ("yes" if (a < b if op == "<" else a > b) else "no") and set(w.trace) == {0}
        said = [WORDS.dec(list(item)).replace(" ", "") for item in w.trace[0]]
        if not w.spots:  # a shorter first number that opens the prompt has no token before it to rest on
            assert said == [op]
            seen["operator"] += 1
            continue
        cols, borrow, toks, spots = max(len(str(a)), len(str(b))), 0, WORDS.enc(prompt), w.spots[0]
        digit = lambda i: int(WORDS.dec([toks[i]]))
        assert said[0] == "0" and len(said) == len(spots) == cols + 1
        for col in range(cols):
            i, j = spots[col]
            da, db = a // 10 ** col % 10, b // 10 ** col % 10
            assert i < j and (col >= len(str(a)) or digit(i) == da) and (col >= len(str(b)) or digit(j) == db)
            total = da - db - borrow
            borrow = int(total < 0)
            assert said[1 + col] == f"{total % 10}{borrow}"
        assert borrow == (a < b)
        seen["worked"] += 1
    assert seen["worked"] > 150 and seen["worked"] > 4 * seen["operator"], seen
    assert lesser(12, 7, None, (5, 5)) is None and lesser(12, 7, (2, 3), (5, 5)) == (["0", "51", "00"], [(3, 5), (2, 4), (2, 4)])  # 2 - 7 borrows; then 1 - 0 - 1: not smaller


def test_a_count_is_kept_as_a_running_number():
    """`count 2 in 12232` (18 November): a pass says how many it has counted so far and points at
    the next two characters of the string; the pass after it has the count and the two
    characters. A string of odd length gives its first character a stretch of its own, which
    starts on the token before it. The last pass says the total, and the answer is that."""
    r, seen = random.Random(3), Counter()
    for _ in range(1500):
        w = World(r, tok=WORDS)
        prompt, policy = t_str(w)
        m = re.fullmatch(r"count (\d) in (\d+)", first(w, prompt))
        if not m:
            continue
        (c, text), answer = m.groups(), policy(None)
        assert answer == str(text.count(c))
        if not w.trace:
            seen["no chain"] += 1
            continue
        said, spots, toks = [WORDS.dec(list(item)).strip() for item in w.trace[0]], w.spots[0], WORDS.enc(prompt)
        assert set(w.trace) == {0} and said[0] == "0" and said[-1] == answer and len(said) == len(spots) == (len(text) + 1) // 2 + 1
        read = ""
        for k in range(1, len(said)):
            i, j = spots[k - 1]
            assert j == i + 1
            read += WORDS.dec([toks[j]]).strip() if len(text) % 2 and k == 1 else WORDS.dec(list(toks[i:j + 1])).replace(" ", "")
            assert said[k] == str(read.count(c))
        assert read == text and spots[-1] == spots[-2]
        seen["odd" if len(text) % 2 else "even"] += 1
    assert seen["odd"] > 50 and seen["even"] > 50 and seen["no chain"] < 20, seen


def test_training_conversations_can_be_about_a_few_things_and_ask_for_a_fact_at_once():
    """What only the training stream draws (`slm.data` passes `NARROW` and `NEAR`; scoring passes
    nothing, and its conversations are what they were): a conversation about one to four tasks,
    and a fact asked for in the turn after it was told, or later in the same chunk."""
    from slm.tasks import INVIEW, NARROW, NEAR
    assert 0 < NARROW < 0.5 and 0 < NEAR <= 1 and 0 < INVIEW < NEAR
    kinds = lambda conv: {task_name(t.tid).split("/")[0] for t in conv.turns}
    plain = [conversation(random.Random(i), 512, 128, WORDS) for i in range(40)]
    few = [conversation(random.Random(i), 512, 128, WORDS, narrow=1.0) for i in range(40)]
    assert sum(len(kinds(c)) for c in few) < 0.5 * sum(len(kinds(c)) for c in plain)
    assert sum(len(kinds(c)) <= 4 for c in few) > 20 and min(len(c.turns) for c in few) > 2  # the few fall back on every task when they need what none of them makes
    def at_once(convs):
        n = 0
        for conv in convs:
            for told, asked in zip(conv.turns, conv.turns[1:]):
                if task_name(told.tid) == "remember" and task_name(asked.tid).startswith("recall") and "recall_write" not in task_name(asked.tid):
                    key = re.search(r"(\w+ \w+) is \S+$|remember (?:that )?(\w+ \w+)", first_fact(told))
                    n += bool(key) and any(k and k in asked.prompt for k in key.groups())
        return n
    first_fact = lambda t: t.plain
    assert at_once([conversation(random.Random(i), 512, 128, WORDS, near=1.0) for i in range(40)]) > 3 * max(1, at_once(plain))


def test_training_draws_by_weights_and_has_no_boosts():
    """`slm.tasks.TRAIN` (Tasks v2, 2026-12-14): prunes saturated legacy toy tasks to a slim
    maintenance floor (>= 1), keeps memory/overlay strong, elevates hard reasoning/math/think,
    and adds the 5 procedural CoT generators in `slm/tasks_v2.py`. Legacy `TASKS` EvW stays fixed."""
    from slm.tasks import CUM, TASKS, TRAIN, V2_NAMES, boosted
    weight = {name: w for name, _, w in TASKS}
    assert set(TRAIN) == set(weight) and all(1 <= v <= 16 for v in TRAIN.values())
    assert TRAIN["recall"] == 14 and TRAIN["remember"] == 10 and TRAIN["chain_multi"] == 4 and TRAIN["bool"] == 1
    assert (weight["word_math"], weight["mem_math"], TRAIN["word_math"], TRAIN["mem_math"]) == (0, 0, 6, 6)
    assert all(weight[k] == 0 and TRAIN[k] > 0 for k in ("rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick", "chat_mem", "think", "div", *V2_NAMES))
    assert CUM[-1] == sum(weight.values()) == 196 and boosted(TRAIN)[-1] == sum(TRAIN.values()) == 196


def test_what_can_be_read_off_the_surface_does_not_answer_the_questions():
    """The shortcuts the review of 17 November measured (docs/reviews/2026-11-17-data-generators-opus.md),
    each a way to answer most of a task's questions without the steps it is there to teach, are
    near chance: the number nearest the asked variable, or the first one; the pair stated the
    other way round; the last rule of a chain alone; a word that is not in the passage."""
    from slm.tasks import both, deref, var_if
    w = World(random.Random(11), 0, WORDS)
    last = first = 0
    for _ in range(600):  # a variable's number is not the one stated last before it, nor the first (82% and 65% in the order they were made)
        prompt, val, _, _, q = deref(w)
        stmts = [st.split("=") for st in prompt.rsplit(". ", 1)[0].split(". ")]
        nums = [v for _, v in stmts if v.isdigit()]
        before = [v for _, v in stmts[:[k for k, _ in stmts].index(q) + 1] if v.isdigit()]
        last, first = last + (before[-1:] == [val]), first + (nums[0] == val)
    assert last / 600 < 0.6 and first / 600 < 0.6, (last, first)
    near = first = 0
    for _ in range(600):  # nor does the number nearest the one in the question, or the first, settle the comparison (87% each)
        prompt, answer, _, steps = var_if(w)
        body, q = prompt.rsplit(". ", 1)
        nums = [int(v) for st in body.split(". ") for v in [st.split("=")[1]] if v.isdigit()]
        a, op, b = re.search(r"(\w+) ([<>]) (\w+)", q).groups()
        n, left = int(a if a.isdigit() else b), not a.isdigit()
        holds = lambda v: (v < n) == ((op == "<") == left)
        near, first = near + (holds(min(nums, key=lambda x: abs(x - n))) == holds(int(steps[-1]))), first + (holds(nums[0]) == holds(int(steps[-1])))
        assert len(nums) > 1 and int(steps[-1]) in nums
    assert 0.38 < near / 600 < 0.65 and 0.38 < first / 600 < 0.62, (near, first)
    back, fore, no = 0, 0, 0
    for _ in range(800):  # "is a > b?": `b > a` stands in the statements of a "no" as often as `a > b` in those of a "yes" (61% against 23%)
        prompt, answer, _, _ = bigger(w)
        *said, ask = prompt.split(". ")
        a, b = ask[3:-1].split(" > ")
        no, back, fore = no + (answer == "no"), back + (answer == "no" and f"{b} > {a}" in said), fore + (answer == "yes" and f"{a} > {b}" in said)
    assert abs(back / no - fore / (800 - no)) < 0.1 and back / no < 0.3, (back, fore, no)
    for nots in (0.0, 0.5):  # a chain that a rule stops is stopped at any rule of its way, not mostly at the last (which checking alone answered 92%)
        late, long = 0, 0
        for _ in range(1200):
            prompt, answer, kind, path, met = both(w, nots=nots)
            if not kind.startswith("no, a rule"):  # the questions asked along the way to the asked thing, with a rule on it that cannot be taken
                continue
            *stmts, given, asked = prompt.rstrip("?").split(". ")
            rules = [([x[4:] if x.startswith("not ") else x for x in st[3:].split(" then ")[0].split(" and ")], st.split(" then ")[1]) for st in stmts if st.startswith("if ")]
            dist, front = {given.split()[0]: 0}, [given.split()[0]]
            while front:  # how many rules lead from the given thing to the asked one
                x = front.pop(0)
                for need, y in rules:
                    if x in need and y not in dist:
                        dist[y] = dist[x] + 1
                        front.append(y)
            taken = sum(step.startswith(("a plain rule", "a rule whose second thing")) for step in met["steps"])
            if dist[asked.split()[1]] > 1:
                long, late = long + 1, late + (taken + 1 == dist[asked.split()[1]])
        assert long > 150 and late / long < 0.47, (nots, late, long)
    for task in (t_who, t_color, t_where):  # "it does not say" is mostly asked of a thing that IS in the passage, in another kind of sentence (8-36% before)
        lost = there = 0
        for _ in range(500):
            w.trace, w.spots = {}, {}
            prompt, policy = task(w)
            if policy(None) == "it does not say":  # (the thing asked about, as `ask` keeps it: some wordings do not end with it)
                body = prompt[:prompt.rindex(". ") + 1]
                lost, there = lost + 1, there + bool(re.search(rf"\b{w.q[1][0]}\b", body))
        assert 75 < lost < 175 and there / lost > 0.55, (lost, there)
    start = yes = 0
    for _ in range(800):  # and a chain's "yes" does not start at the head of its run more often than a "no" (it told yes at 67-70%)
        prompt, answer, _, _, a = chain(w)
        ends = {st.split(" then ")[1] for st in prompt.split(". ") if st.startswith("if ")}
        start, yes = start + ((a not in ends) == (answer == "yes")), yes + (answer == "yes")
    assert 0.4 < start / 800 < 0.6, (start, yes)


def test_questions_about_numbers_alone_have_a_held_out_share_too():
    """`aside`: one pair of numbers in eight (to add, subtract, multiply or compare), one number in
    eight asked for even or odd, and one expression of true and false in eight are never asked
    in training; the held-out split asks only those. These tasks have few questions, and a test
    drawn like the training asks what training asked. One of those expressions is the word `false`
    alone: from 19 November training asks it as well (`shown`; the user: "Of course we should have
    false not be held out"), and the test sets are drawn as before."""
    import zlib
    import slm.tasks as T
    kept = lambda *xs: zlib.crc32(" ".join(map(str, sorted(xs))).encode()) % 8 == 0  # a pair counts in either order
    w, seen = World(random.Random(0), 0, WORDS), Counter()
    for split in ("train", "held"):
        T.SPLIT = split
        try:
            for _ in range(300):
                assert kept(*T.operands(w.r)) == (split == "held")
                assert kept(*map(int, re.findall(r"\d+", t_mul(w)[0]))) == (split == "held")
                p = first(w, T.t_bool(w)[0])
                assert kept(p[5:] if p.startswith("eval ") else p[8:-1] if p.startswith("what is ") else p[:-4]) == (split == "held")
                even = re.fullmatch(r"is (\d+) (?:even|odd)\?", first(w, t_arith(w)[0]))
                assert not even or kept(even.group(1)) == (split == "held")
                seen[split] += bool(even)
                prompt = t_add(w)[0]
                assert kept(*map(int, re.findall(r"\d+", prompt))) == (split == "held")
                # the same questions asked by other tasks: in a file, behind a variable, in an `if`
                text = T.expr(w.r, 2)[0]
                assert kept(*map(int, re.findall(r"\d+", text)) if text[0].isdigit() else (text,)) == (split == "held")
                assert kept(*map(int, re.findall(r"\d+", T.t_if(w)[0]))) == (split == "held")
                prompt, _, _, steps = T.var_if(w)  # the variable's number, and the one number in the question
                assert kept(int(steps[-1]), int(re.search(r"\d+", prompt.rsplit(". ", 1)[1]).group())) == (split == "held")
                w.fs.files.clear()
                f, n = re.fullmatch(r"is the number in (\S+) [<>] (\d+)\?", first(w, T.t_numq(w)[0])).groups()
                assert kept(int(w.fs.files[f]), int(n)) == (split == "held")
                w.fs.files.clear()
                a, b = re.findall(r"\S+\.txt", T.t_sum(w)[0])[:2]
                assert kept(int(w.fs.files[a]), int(w.fs.files[b])) == (split == "held")
        finally:
            T.SPLIT = "train"
    assert min(seen.values()) > 50, seen
    w = World(random.Random(1), 0, WORDS)
    w.training, alone = True, Counter()  # a world of the training stream (`conversation` sets it)
    for _ in range(3000):
        w.trace, w.spots = {}, {}
        s = T.t_bool(w) and w.q[1][0]
        alone[s] += s in ("true", "false")
        assert not kept(s) or s == "false", s  # what else `aside` holds out stays out
    texts = [T.expr(w.r, 2, True)[0] for _ in range(3000)]  # `solve` and `evalto` in training
    assert alone["false"] > 200 and alone["true"] > 200 and texts.count("false") > 50 and texts.count("true") > 50, (alone, texts.count("false"))


def test_whether_a_file_name_stood_before_does_not_tell_whether_the_file_is_there():
    """`exists`: half the files that are there are ones the user has just made, whose names have
    not stood in the conversation, and most missing ones are names it has shown (cleaned up
    since, or asked for in vain). When a file that was there was always one a turn had made,
    "the name stood before" answered 89.5% of the questions."""
    from slm.tasks import TASKS, build_turn
    names, cells = [t[0] for t in TASKS], Counter()
    for seed in range(12):
        w, stood, pos = World(random.Random(seed), 0, WORDS), set(), 1
        for i in range(120):
            t = build_turn(w, names.index(("write", "exists", "read", "append", "exists", "copy", "ls", "exists")[i % 8]), pos, 128)
            if t is None:
                continue
            if names[t.tid] == "exists":  # the name asked about, as `ask` keeps it (the question has many wordings)
                cells[w.q[1][0] in stood, t.answer] += 1
            stood |= {x.strip('?,."') for x in re.split(r"[\s<>]+", t.prompt + " " + WORDS.dec(t.toks)) if x.strip('?,."').endswith(".txt")}
            pos += len(t.toks)
    n = sum(cells.values())
    assert n > 300 and min(cells[True, "yes"], cells[True, "no"], cells[False, "yes"], cells[False, "no"]) > n / 20, cells  # every case is asked
    assert (cells[True, "yes"] + cells[False, "no"]) / n < 0.66, cells


@pytest.mark.parametrize("expand,gate", [(0, 0.0), (0, -0.2), (256, -0.2), (256, -0.3)])
def test_the_passes_past_max_loops_are_the_same_run_for_a_few_tokens_or_for_all(expand, gate):
    """`Config.cap`: past the first `max_loops` passes a pass is run for the tokens that take it alone
    (`SLM.beyond`). Held against a model with the same weights that runs every pass over the
    whole conversation (max_loops = 12, its pass vectors 4-11 copies of the 4th): the scores,
    the passes spent (in all and by token), the thoughts and places read back, the token-by-token pass, and the
    training loss of chains of thought of 11 steps with its gradients. `gate` moves the stop
    gate: of 192 tokens a few dozen go on past the fourth pass (they are run alone), or most
    (passes over everything, until few are left). Every pass says a thought here (the gate
    that says so is held open): a token goes on past `max_loops` only where one is said
    (`SLM.onward`), which the model that runs 12 passes over everything does not ask."""
    torch.manual_seed(0)
    base = dict(d=48, n_head=4, kv_heads=2, mlp=96, chunk=16, dk=32, dv=16, slots=2, feed=True, point=16, ahead=True, nowhere=True,
                expand=expand, active=8 if expand else 32, words=50 if expand else 0, in_proj=bool(expand))
    D, top, B, T = 4, 12, 3, 64
    few = SLM(Config(max_loops=D, cap=top, **base)).eval()
    for p in few.parameters():  # a model that does something everywhere: thoughts read back, places pointed at, a gate that differs by token
        if p.ndim >= 1:
            torch.nn.init.normal_(p, std=0.3 if p.ndim == 1 else 0.6 / p.shape[-1] ** 0.5)
    few.halt.bias.data += gate
    few.says.bias.data[0] += 50
    state = few.state_dict()
    state["passes"] = torch.cat((state["passes"], state["passes"][-1:].expand(top - D, -1)))
    every = SLM(Config(max_loops=top, **base)).eval()
    every.load_state_dict(state)
    idx = torch.randint(0, 250, (B, T))
    sheets = torch.randint(0, 250, (B, 2, 16)) if expand else None
    load_at = torch.tensor([[18, 40], [49, -1], [-1, -1]]) if expand else None  # sets loaded in a chunk where a long chain stands after them
    with torch.no_grad():
        got = []
        for m in (few, every):
            said, aimed, count = [], [], torch.zeros_like(idx)
            logits, info = m(idx, sets=m.write_sets(sheets) if expand else None, load_at=load_at, said=said, aimed=aimed, count=count)
            got.append((logits, info["passes"], said, aimed, count))
        (la, pa, sa, aa, ca), (lb, pb, sb, ab, cb) = got
        assert (la - lb).abs().max() < 1e-4 and pa == pb
        assert all((x == y).all() for x, y in zip(sa, sb)) and all((x == y).all() for x, y in zip(aa, ab)) and len(sa) > D
        assert (ca == cb).all() and ca.sum() == pa and ca.max() > D  # the passes of each token (`count`), those past max_loops too
        if not expand:
            st = few.init_state(B, "cpu")
            stepped = torch.stack([few.step(idx[:, t], st) for t in range(T)], 1)
            assert (stepped - la).abs().max() < 1e-4 and st["passes"] == pa
            assert st["kv"][-1].shape[1] == D + 1 and max(st["deep"]) > D + 1  # the later passes are kept for the tokens that ran them, not for all
            quiet = SLM(few.c).eval()  # the same model with a gate that says no pass holds a thought: no token goes past max_loops
            quiet.load_state_dict({**few.state_dict(), "says.bias": few.says.bias - 100})
            said, st = [], quiet.init_state(B, "cpu")
            logits, info = quiet(idx, said=said)
            stepped = torch.stack([quiet.step(idx[:, t], st) for t in range(T)], 1)
            assert len(said) == D and info["passes"] <= B * T * D and not st["deep"] and (stepped - logits).abs().max() < 1e-4
    # Training. The tokens without a chain stop after one pass in both (a gate that says stop): in training a token without a
    # longer chain ends at max_loops whatever its gate says, as it always has, and the 12-pass model would let it run on. That
    # model is opened too (a cap of 13), so that its last pass has a stop target as the last pass of a long chain has.
    state["halt.bias"] = state["halt.bias"] + 50
    every = SLM(Config(max_loops=top, cap=top + 1, **base))
    every.load_state_dict(state)
    few.halt.bias.data += 50
    torch.manual_seed(1)
    thoughts, points, weight = torch.full((B, top - 1, 2, T), -1), torch.full((B, top - 1, 2, T), -1), torch.zeros(B, T)
    for row, pos in ((0, 20), (0, 23), (1, 50), (2, 40)):  # two of them in one window
        thoughts[row, :, 0, pos], thoughts[row, ::2, 1, pos], weight[row, pos - 1] = torch.randint(0, 250, (top - 1,)), torch.randint(0, 250, (6,)), 1 + pos / 50
        for r in range(top - 1):
            first = int(torch.randint(max(0, (pos // 16 - 1) * 16), pos - 1, (1,)))
            points[row, r, :, pos] = torch.tensor([first, first + 1]) if r % 3 else -2 if r % 2 else -1
    out = []
    for m in (few.train(), every.train()):
        loss, stats = m.loss(idx, weight, torch.zeros(B, T, dtype=torch.bool), sheets, load_at, p_seq=0.0, p_think=0.0, p_chain=1.0,
                             thoughts=thoughts, points=points, slot_weight=8.0, point_weight=8.0, regret=4.0)
        loss.backward()
        out.append((loss.item(), stats, torch.cat([p.grad.flatten() for name, p in m.named_parameters() if p.grad is not None and name != "passes"])))
    (xa, sa, ga), (xb, sb, gb) = out
    assert abs(xa - xb) < 1e-4 * abs(xb) and all(abs(sa[k] - sb[k]) < 1e-4 * (1 + abs(sb[k])) for k in sa), (xa, xb, sa, sb)
    assert (ga - gb).abs().max() < 1e-4 * gb.abs().max()


def test_a_larger_reach_gives_longer_chains_and_the_same_data_without_it():
    """`slm.tasks.REACH`: the second stage of training. With it the chain questions draw larger
    problems, a batch is packed with as many pass rows as its longest chain has, and `afar`
    names the tokens that go on past the passes every token runs. Without it nothing changes:
    no chain has more than STEPS steps and the packed rows are what they were."""
    import slm.tasks as T
    from slm.data import afar, as_tensor
    from slm.tasks import TASKS, build_turn, pack, unpack
    make = lambda: [conversation(random.Random(f"reach-{i}"), 1024, 128, WORDS) for i in range(12)]
    short = make()
    assert max(len(c) for conv in short for t in conv.turns for c in t.trace.values()) <= STEPS
    assert pack(short[0], 1024).shape[0] == 4 + STEPS * (SLOTS + POINT) and afar(as_tensor(short, 1024, 128)[0], STEPS + 1) is None
    T.REACH = 24
    try:
        long = make()
        names, w, most = [t[0] for t in TASKS], World(random.Random(0), 0, WORDS), {}
        for name in ("chain", "chain_and", "chain_not", "bigger", "deref", "var_if"):
            turns = [build_turn(w, names.index(name), 1, 128) for _ in range(300)]
            most[name] = max(len(c) for t in turns for c in t.trace.values())
            assert all(len(t.toks) <= 128 for t in turns), name  # still inside the attention window
    finally:
        T.REACH = STEPS
    assert all(v > STEPS + 3 for v in most.values()) and max(most.values()) <= 24, most
    steps = max(len(c) for conv in long for t in conv.turns for c in t.trace.values())
    conv = as_tensor(long, 1024, 128)[0]
    thoughts, points = unpack(conv)
    assert steps > STEPS and thoughts.shape[1] == points.shape[1] == steps and conv.shape[1] == 4 + steps * (SLOTS + POINT)
    rows = afar(conv, STEPS + 1)
    chains = sum(len(c) > STEPS for conv in long for t in conv.turns for c in t.trace.values())
    assert len(rows) == chains and (thoughts[rows[:, 0], STEPS, 0, rows[:, 1] + 1] >= 0).all()
    assert [pack(c, 1024).tobytes() for c in make()] == [pack(c, 1024).tobytes() for c in short]  # and back


def test_a_first_stage_keeps_its_longer_chains_whole_and_draws_the_same_problems():
    """`slm.tasks.FIT` (19 November; the user: "The first stage should not have a hard 8 cap then, the cap should be
    flexible and is really only there to prevent run away looping in the initial learning"). A chain of thought is kept
    whole up to FIT passes where it was cut, drawn again, given an older layout or left out at REACH; how large a problem
    is drawn stays REACH's. None, the default, is REACH: the data is what it was. With a FIT of 24 and the first stage's
    REACH some chains of training's turns are longer than STEPS and none is longer than FIT; a `bigger` question is the
    same question with the pass its walk was cut by; the passes point as they do in shorter chains; the workers of
    `slm.data.Batches` read FIT from memory the trainer shares, as they read the reach."""
    import slm.tasks as T
    from slm.data import Batches, afar, as_tensor
    from slm.tasks import TASKS, build_turn, deepest, unpack
    make = lambda: [conversation(random.Random(f"fit-{i}"), 1024, 128, WORDS, narrow=T.NARROW, near=T.NEAR) for i in range(16)]
    names = [t[0] for t in TASKS]

    def bigger_turns():
        out = []
        for s in range(300):
            w = World(random.Random(f"fit-bigger-{s}"), 0, WORDS)
            w.training = True
            out.append(build_turn(w, names.index("bigger"), 1, 128))
        return out
    short, cut = make(), bigger_turns()
    try:
        T.FIT = STEPS
        assert [pack(c, 1024).tobytes() for c in make()] == [pack(c, 1024).tobytes() for c in short]  # FIT at REACH is the default
        T.FIT = 24
        long, whole = make(), bigger_turns()
    finally:
        T.FIT = None
    assert max(deepest(c) for c in short) == STEPS and STEPS < max(deepest(c) for c in long) <= 24
    met = 0
    for o, t in zip(cut, whole):  # the same questions: only the chain differs, by the pass the default cut
        assert (o.prompt, o.answer, o.toks) == (t.prompt, t.answer, t.toks)
        a, b, sa, sb = o.trace.get(0, ()), t.trace.get(0, ()), o.spots.get(0, ()), t.spots.get(0, ())
        assert (a, sa) == (b, sb) or (len(a) == STEPS and len(b) == STEPS + 1 and b[:STEPS] == a and sb[:STEPS] == sa)
        if len(b) > STEPS:  # the last pass reads back the last name of the walk and points at b in the question, or nowhere
            met += 1
            i = sb[-1][0]
            assert (sb[-1] == NOWHERE and t.answer == "no") or (t.answer == "yes" and (t.toks[i],) == b[-1] and i > len(WORDS.enc(t.plain.rsplit(". ", 1)[0])))
    assert met > 3
    longer = 0
    for conv in long:
        for t in conv.turns:
            for at, chain in t.trace.items():
                if len(chain) <= STEPS:
                    continue
                longer += 1
                for r, (i, j) in enumerate(t.spots.get(at, ())):
                    if (i, j) in (QUIET, NOWHERE):
                        continue
                    name = task_name(t.tid)
                    if name in ("chain_and", "chain_not"):  # each pass points at the first word of the step after its own
                        assert i == j and t.toks[i] == chain[r + 1][0]
                    elif name in ("bigger", "either", "every", "bool_var", "bool", "solve", "evalto", "var_if"):
                        assert 0 <= i <= j < t.start + max(at, 0)
                    else:
                        assert tuple(t.toks[i:i + SLOTS][:j - i + 1]) == chain[r]  # the pass points at what it says
    conv = as_tensor(long, 1024, 128)[0]
    assert longer > 5 and len(afar(conv, STEPS + 1)) == longer and unpack(conv)[0].shape[1] == max(deepest(c) for c in long)
    data = Batches(0, 4096, [1024], 128, WORDS, boost=dict(T.TRAIN))
    assert int(data.fit) == 0  # 0: FIT is None, as REACH
    data.fit.fill_(24)
    try:
        it = iter(data)
        deep = [next(it)[0].shape[1] for _ in range(6)]
        assert T.FIT == 24 and T.REACH == STEPS and max(deep) > 4 + STEPS * (SLOTS + POINT)
    finally:
        T.FIT, T.REACH = None, STEPS


def test_a_training_step_runs_on_a_first_stage_chain_past_the_eighth_pass():
    """A batch of the first stage with FIT 24 (`slm.tasks.FIT`) holds chains longer than STEPS: they are run through
    the later passes alone (`SLM.beyond`, `slm.data.afar`), as in the second stage, and a training step on them gives
    a finite loss and gradients."""
    import slm.tasks as T
    import torch.nn.functional as F
    from slm.data import afar, as_tensor, loads, pointed
    from slm.tasks import deepest, unpack
    convs = []
    T.FIT = 24
    try:
        for s in range(400):
            c = conversation(random.Random(f"fit-step-{s}"), 512, 128, WORDS, narrow=T.NARROW, near=T.NEAR)
            if deepest(c) > STEPS + 1:
                convs.append(c)
            if len(convs) == 2:
                break
    finally:
        T.FIT = None
    conv, sheets, load_at = as_tensor(convs, 512, 128)
    far = afar(conv, STEPS + 1)
    assert far is not None and len(far) >= 2
    torch.manual_seed(0)
    m = SLM(Config(d=48, n_head=4, kv_heads=2, mlp=96, chunk=128, dk=32, dv=16, max_loops=STEPS + 1, cap=32, slots=SLOTS, feed=True, point=16,
                   ahead=True, nowhere=True, expand=256, active=8, words=len(WORDS), in_proj=True)).train()
    thoughts, points = (t.long() for t in unpack(conv))
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
    loss, stats = m.loss(idx, weight, F.pad(mask[:, 1:], (0, 1)) > 0, sheets.long(), load_at.long(), 0.5, 0.25, thoughts=thoughts, slot_weight=8.0,
                         points=points, point_rows=pointed(conv), point_weight=8.0, regret=4.0, far=far, loads=loads(load_at))
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads) and sum(float(g.abs().sum()) for g in grads) > 0



def test_a_question_is_asked_in_many_ways_and_none_is_kept_out_of_training():
    """`slm.tasks.ask` (17 November; the user: "increase variety like you found from the Tiny repo"):
    every question has four wordings or more, drawn as often as each other, and is styled as people
    write: some words before it, no question mark, a capital. Until 19 November two more wordings of
    fourteen questions were never drawn (UNSEEN, for `runs/diag/unseen.py`); from then on they are
    the last ways of their kinds, drawn like the rest (the user: "we should drop the hold outs on
    grammar and words entirely"), and UNSEEN is empty; the 38 ways of code-gn2 stand before them
    (the user: "Adopt those as you suggest"). What stands before the question stays as it is, a
    prompt that points stays inside ROOM, and `first` gives the question back in its first wording."""
    import slm.tasks as T
    assert all(len(forms) >= 4 and len(set(forms)) == len(forms) for forms in T.WORDED.values())
    assert T.UNSEEN == {} and T.WORDED["has"][0] == "who has the {}?" and T.WORDED["has"][8:] == (  # the tree's eight, code-gn2's three, UNSEEN's two
        "which person has the {}?", "who is the owner of the {}?", "tell me the owner of the {}.", "who holds the {}?", "the {} belongs to who?")
    w, forms, lead, bare, big, n = World(random.Random(0), 0, WORDS), Counter(), 0, 0, 0, 6000
    cores = {form.format("ball"): form for form in T.WORDED["has"]}
    for _ in range(n):
        q = T.ask(w, "has", "ball")
        assert w.q == ("has", ("ball",), q) and first(w, q) == "who has the ball?" and first(w, q, "the {} belongs to who?") == "the ball belongs to who?"
        low = q[0].lower() + q[1:]
        led = next((x for x in T.LEADS + T.ASKS if low.startswith(x)), "")
        core = low[len(led):]
        whole = core if core in cores else core + "?"
        assert whole in cores
        assert not led or q.endswith("?") or led in T.LEADS or core != whole  # "tell me, " stands before a question only
        forms[whole], lead, bare, big = forms[whole] + 1, lead + bool(led), bare + (core != whole), big + q[0].isupper()
    assert len(forms) == len(cores) and min(forms.values()) > 0.7 * n / len(cores), forms
    assert 0.12 < lead / n < 0.18 and 0.05 < bare / n < 0.12 and 0.17 < big / n < 0.23, (lead, bare, big)
    assert T.ask(w, None, "sort b a").lower().endswith("sort b a") and first(w, "x. " + w.q[2]) == "x. sort b a"
    varied = pointing = turns = 0
    for seed in range(60):
        for t in conversation(random.Random(seed), 1024, 128, WORDS).turns:
            same = len(os.path.commonprefix([t.prompt, t.plain]))
            assert ". " not in t.plain[same:] or task_name(t.tid).split("/")[0] in ("remember", "if", "var_if")  # only the question differs
            if t.spots:
                pointing += 1
                assert len(WORDS.enc(t.prompt)) <= max(T.ROOM, len(WORDS.enc(t.plain)))
            varied, turns = varied + (t.prompt != t.plain), turns + 1
    assert 0.6 < varied / turns < 0.95 and pointing > 200, (varied, turns, pointing)
    T.VARIED = False
    try:
        assert all(t.prompt == t.plain for seed in range(10) for t in conversation(random.Random(seed), 1024, 128, WORDS).turns)
    finally:
        T.VARIED = True


def test_complex_logic_is_asked_as_named_truth_values_and_as_rules_in_sentences():
    """Three kinds of question (18 November; the user: "We also need complex logic added to tests, boolean and text
    based"), each checked here against a working-out of its own from the words of the prompt.

    `bool_var`: an expression of names whose truth values are stated. The chain of thought keeps a running value: a
    pass that points at the first name's stretch of the expression; then for each name either one pass that says the
    value again (the operator settles it), or what the value now hangs on (`rock`, `not rock`), pointing at the
    name's value, and the new value, with a pass between them after a `not` (`not false`). The last is the answer. A model that read the last name alone would be right
    less than three times in four.
    `every`: what somebody is, from `Every x is a y` and `No x is a y`: yes, no, or "it does not say" where nothing
    leads from the person's kind to the asked one. The asked kind standing after a `No` does not tell a "no". Its
    chain points at each kind in the sentence that leads to it and ends in `nothing` where the run ends first.
    `either`: who a thing is with when all but one of the people it could be with are ruled out; with a second thing
    in the passage, the name no sentence rules out is not the answer by itself. Whether a name is ruled out is what
    the pointer finds (the sentence, or nowhere); the first pass says the thing asked about and points at its list."""
    import slm.tasks as T
    r, tf = random.Random(0), ("false", "true")
    said = lambda w: [WORDS.dec(list(step)).strip() for step in w.trace.get(0, ())]
    sizes, settled, n2 = Counter(), 0, 0
    for _ in range(600):
        w = World(r, 0, WORDS)
        prompt, answer, shape, n = T.valued(w)
        q, body = w.q[1][0], prompt[:len(prompt) - len(w.q[2])]
        val = {m.group(1): m.group(2) == "true" for m in re.finditer(r"(\S+) is (true|false)\.", body)}
        names = [x for x in re.findall(r"[a-z]+", q) if x not in ("and", "or", "not")]
        assert len(names) == len(set(names)) == n <= (STEPS - 1) // 2 and n <= len(val) <= n + 2 and len(WORDS.enc(prompt)) <= T.ROOM
        assert eval(re.sub(r"[a-z]+", lambda m: m.group() if m.group() in ("and", "or", "not") else str(val[m.group()]), q)) == (answer == "true")
        steps, run, k = said(w), True, 1  # the chain: the running value, worked from the left as the brackets have it
        assert steps[0] == "true" and steps[-1] == answer and len(w.spots[0]) == len(steps) <= min(1 + 3 * n, STEPS) and w.spots[0][-1] == NOWHERE
        toks, pointed = WORDS.enc(prompt), [WORDS.dec(WORDS.enc(prompt)[i:j + 1]).strip() if i >= 0 else None for i, j in w.spots[0]]
        for x in names:
            op, neg = re.search(rf"(?:(and|or) )?(not )?(?<![a-z]){x}(?![a-z])", q).groups()
            lit = val[x] != bool(neg)
            assert pointed[k - 1] == f"{op + ' ' if op else ''}{neg or ''}{x}"  # the pass before points at the name's stretch of the expression
            if op and run == (op == "or"):  # the operator settles it whatever the name is: one pass, the value again
                assert steps[k] == tf[run]
                k += 1
            else:  # what the value hangs on, pointing at the name's value; after a `not`, a pass that says `not` and the value read back and does not point; then the value
                run, want = lit, [(neg or "") + x] + [f"not {tf[val[x]]}"] * bool(neg) + [tf[lit]]
                assert steps[k:k + len(want)] == want and pointed[k] == tf[val[x]] and WORDS.dec(toks[:w.spots[0][k][0]]).endswith(f"{x} is")
                assert not neg or w.spots[0][k + 1] == QUIET
                k += len(want)
        assert k == len(steps) and tf[run] == answer
        sizes[n] += 1
        if n > 1:
            settled, n2 = settled + (lit == (op == "or")), n2 + 1
    assert min(sizes.values()) > 60 and 0.25 < settled / n2 < 0.42  # read off the last name alone: all of those and half the rest
    answers, after_no, deep = Counter(), Counter(), 0
    for _ in range(600):
        w = World(r, 0, WORDS)
        prompt, answer, kind, path, _ = T.classes(w)
        who, asked = w.q[1][0], w.q[1][1].split()[1]
        every, no = dict(re.findall(r"Every (\S+) is an? (\S+)\.", prompt)), dict(re.findall(r"No (\S+) is an? (\S+)\.", prompt))
        at = re.search(rf"{who} is an? (\S+)\.", prompt).group(1)
        seen = [at]
        while at in every:
            at = every[at]
            seen.append(at)
        assert answer == ("yes" if asked in seen else "no" if no.get(at) == asked else "it does not say") and kind.split(",")[0] in ("yes", "no", "unsaid")
        assert path == (seen + [f"no {no.get(at)}"] * (at in no))[:len(path)] and 0 < len(path) < STEPS - (answer == "it does not say") and len(WORDS.enc(prompt)) <= T.ROOM
        assert path[-1] in (asked, f"no {asked}") or len(path) == len(seen) + (at in no)  # it stops at the asked kind, or at the end of the run
        assert not {m.group(2) for m in re.finditer(r"(\S+) is an? (\S+)\.", prompt[:len(prompt) - len(w.q[2])]) if m.group(1) not in every and m.group(1) not in no} & set(no.values())  # nobody is what a `No` ends in
        assert asked in every or asked in no or asked in every.values() or asked in no.values()
        answers[answer] += 1
        after_no[answer, asked in no.values()] += 1
        deep += len(path) > 2
    assert min(answers.values()) > 100 and after_no["it does not say", True] > 20 and not after_no["yes", True] and deep > 100
    for _ in range(300):  # its chain: the person, pointing at the person's kind; each kind, pointing at the next; `nothing` where the run ends short of the asked kind
        w = World(r, 0, WORDS)
        prompt, policy = T.t_every(w)
        steps, spots, toks, (who, asked) = said(w), w.spots[0], WORDS.enc(prompt), w.q[1]
        answer, body = policy(None), prompt[:len(prompt) - len(w.q[2])]
        assert steps[0] == who.lower() and len(steps) == len(spots) <= STEPS and spots[-1] == NOWHERE
        assert answer == {"nothing": "it does not say", "no": "no"}.get(steps[-1].split()[0], "yes") and (answer == "it does not say" or steps[-1].split()[-1] == asked.split()[1])
        for k, (i, j) in enumerate(spots[:-1]):
            if steps[k + 1] == "nothing":
                assert (i, j) == NOWHERE and k + 2 == len(steps)  # nothing goes on from the last kind, or a `No` led to it
                assert not re.search(rf"(Every|No) {steps[k].split()[-1]} is ", body) or steps[k].startswith("no ")
                continue
            lead = f"{who} is" if k == 0 else f"{'No' if steps[k + 1].startswith('no ') else 'Every'} {steps[k]} is"
            assert re.search(rf"{lead} an? {steps[k + 1].split()[-1]}$", WORDS.dec(toks[:j + 1])) and i == j
    passes, things, by_not, either = Counter(), 0, 0, Counter()
    for _ in range(600):
        w = World(r, 0, WORDS)
        prompt, answer, cands, k, _ = T.one_of(w)
        thing = w.q[1][0]
        out = set(re.findall(rf"The {thing} is not with (\S+)\.", prompt))
        names = re.search(rf"The {thing} is with ([^.]+)\.", prompt).group(1)
        assert names.removeprefix("either ").replace(" or ", ", ").split(", ") == [T.cap(x) for x in cands] and (len(cands) == 2 or not names.startswith("either "))
        either[names.startswith("either ")] += len(cands) == 2  # of two names: with the word, and without
        assert [x for x in cands if T.cap(x) not in out] == [cands[k]] and answer == T.cap(cands[k]) and len(WORDS.enc(prompt)) <= T.ROOM
        passes[k + 1] += 1
        things += len(set(re.findall(r"The (\S+) is with", prompt))) > 1
        by_not += [x for x in cands if T.cap(x) not in set(re.findall(r"is not with (\S+)\.", prompt))] == [cands[k]]
    assert set(passes) == {1, 2, 3} and 300 < things < 420 and by_not < 450  # (the fourth of four names takes eight passes: the second stage's)
    assert min(either.values()) > 60 and set(either) == {True, False}  # "is with either Tom or Ann" about half the time
    for _ in range(300):  # its chain: the thing, pointing at the first name of its list; a name, pointing at the sentence that rules it out; `not` and the name, pointing at the next of the list; the answer points nowhere
        w = World(r, 0, WORDS)
        prompt, policy = T.t_either(w)
        steps, spots, toks, thing = [WORDS.dec(list(step)).strip() for step in w.trace[1]], w.spots[1], WORDS.enc(prompt), w.q[1][0]  # the chain leads up to the name, after <cap>
        assert list(w.trace) == [1] and WORDS.enc(policy(None))[0] == CAP and steps[-1] == policy(None).lower() and spots[-1] == NOWHERE and len(steps) == len(spots) and len(steps) % 2 == 0 and len(steps) <= STEPS
        assert thing.startswith(steps[0]) and re.search(rf"The {thing} is with (either )?{T.cap(steps[1])}$", WORDS.dec(toks[:spots[0][1] + 1]))
        for k in range(1, len(steps) - 1, 2):
            assert steps[k + 1] == f"not {steps[k]}" and WORDS.dec(toks[:spots[k][1] + 1]).endswith(f"The {thing} is not with {T.cap(steps[k])}")
            assert re.search(rf"The {thing} is with [^.]*\b{T.cap(steps[k + 2])}$", WORDS.dec(toks[:spots[k + 1][1] + 1]))
    logic = [t[0] for t in T.TASKS[:[t[0] for t in T.TASKS].index("passage")]]  # scored with the logic tasks (`evaluate.GROUPS`)
    for name, gen, answers in (("bool_var", T.t_bool_var, ("true", "false")), ("every", T.t_every, ("yes", "no", "it does not say")), ("either", T.t_either, None)):
        w = World(r, 0, WORDS)
        prompt, policy = gen(w)  # as a turn: the chain sits on the answer's first token
        assert name in logic and list(w.trace) == [name == "either"] and (answers is None or policy(None) in answers)


def test_attention_scores_normed_queries_and_keys(tmp_path):
    """`Config.qk_norm`, which a new model has from the night of 18 November (the user, on a
    review's finding measured from scratch: "adopt the improvements as they come in"): every
    head's query and key are brought to unit size and scaled by a gain a unit before attention
    scores them, and the pointer's queries and keys as well, with one scale of their own. A
    score is then a matter of direction and of the gains, not of how large a state has grown.
    Held here: the weights it takes; a projection ten times as large changes no output; a
    whole conversation and a token a call agree (outputs, overlay, passes, thoughts, places);
    "nowhere" starts as a direction, since a normed key cannot start at nothing; and a
    checkpoint from before runs as it was."""
    from train import BASE
    assert BASE["qk_norm"]
    kw = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
              n_pre=2, no_m=True, small_emb=True, after_spot=True)
    plain = SLM(small(**kw))
    torch.manual_seed(7)  # a draw in which many passes say a thought and point
    m = thoughtful(small(**kw, qk_norm=True))
    blocks = len(m.pre) + len(m.loop)
    assert m.n_params() - plain.n_params() == blocks * 2 * m.c.hd + 2 * m.c.point + 1  # a gain a unit of a query and of a key in each block; the pointer's gains and its scale
    assert float(plain.none.detach().abs().sum()) == 0 < float(m.none.detach().abs().sum()) and not hasattr(plain.pre[0], "gq")
    with torch.no_grad():
        m.says.bias[-1] = 1.0  # most passes that say a thought point as well
        m.after.weight.normal_(std=0.3)
        m.none.normal_(std=0.3)
    idx = torch.where(torch.rand(3, 64) < 0.3, VOCAB + torch.randint(0, 50, (3, 64)), torch.randint(0, 256, (3, 64)))
    said, heard, aimed, pointed = [], [], [], []
    with torch.no_grad():
        chunked, st_c = m(idx, said=said, aimed=aimed)
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st, said=heard, aimed=pointed) for t in range(idx.shape[1])], 1)
    assert torch.allclose(chunked, stepped, atol=1e-9) and torch.allclose(st_c["dM"], st["dM"], atol=1e-9) and st_c["passes"] == st["passes"]
    aimed, said = torch.stack(aimed), torch.stack(said)
    assert torch.equal(aimed, torch.cat([torch.stack(pointed[t * len(aimed):(t + 1) * len(aimed)]) for t in range(64)], 2))
    assert torch.equal(said, torch.cat([torch.stack(heard[t * len(said):(t + 1) * len(said)]) for t in range(64)], 2))
    assert (aimed[..., 0] >= 0).sum() > 5 and (said[..., 0] >= 0).sum() > 5
    with torch.no_grad():  # queries and keys ten times as large: the same scores, in the blocks and for the pointer
        for blk in (*m.pre, *m.loop):
            blk.qkv.weight[:(blk.h + blk.g) * blk.hd] *= 10
        m.aim.weight *= 10
        m.spot.weight *= 10  # (what follows a place is worked out from this key, so it grows with it)
        again, places = [], []
        larger = m(idx, said=again, aimed=places)[0]
    assert torch.allclose(chunked, larger, atol=1e-3) and torch.equal(torch.stack(places), aimed) and torch.equal(torch.stack(again), said)
    with torch.no_grad():  # ... which without it is another model
        for blk in (*plain.pre, *plain.loop):
            blk.qkv.weight.mul_(20)  # scores large enough to matter
        before = plain(idx)[0]
        for blk in (*plain.pre, *plain.loop):
            blk.qkv.weight[:(blk.h + blk.g) * blk.hd] *= 10
        assert not torch.allclose(before, plain(idx)[0], atol=1e-3)
    save(plain, tmp_path)
    ck = torch.load(tmp_path / "model.pt")
    del ck["cfg"]["qk_norm"]  # as a checkpoint made before the option
    torch.save(ck, tmp_path / "model.pt")
    old = load(tmp_path / "model.pt")
    assert not old.c.qk_norm and old.n_params() == plain.n_params()
    with torch.no_grad():
        assert torch.equal(old(idx)[0], plain.eval()(idx)[0])


def test_a_training_batch_carries_only_the_sets_it_loads():
    """The exact rewrites of training adopted on 18 November (a review's findings; the user:
    "adopt the improvements as they come in"). Where a batch loads its fact sheets is read from
    the batch on the CPU (`slm.data.loads`) and only those sets are written and read
    (`slm.model.compact_sets`): the loss and every gradient are the ones found from the whole
    batch of sheets, which `test_the_loss_is_the_plain_computation` holds against the loss
    written out plainly. Chains past `max_loops` and the read inside a chunk take the
    rewritten paths too."""
    from slm.data import loads
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
                         n_pre=2, no_m=True, small_emb=True, after_spot=True, qk_norm=True, cap=12, near=True))
    m.mem.fast_crowd = m.mem.fast_near = True  # as train.py sets them
    R = m.c.max_loops - 1
    idx = torch.randint(0, 256 + 50, (4, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = torch.randint(1, 256, (4, 2, 32)), torch.tensor([[5, 40], [20, -1], [-1, -1], [33, 38]])  # two in different chunks, one, none, two in one chunk
    sheets[0, 1, 16:], sheets[1, 1], sheets[2], sheets[3, 0, 20:] = PAD, PAD, PAD, PAD
    assert loads(load_at).tolist() == [[0, 0, 5], [0, 1, 40], [1, 0, 20], [3, 0, 33], [3, 1, 38]]
    weight, think = torch.rand(4, 64, dtype=torch.double) * (idx != PAD), torch.rand(4, 64) < 0.3
    thoughts = torch.where(torch.rand(4, R + 3, 2, 64) < 0.15, torch.randint(0, 256, (4, R + 3, 2, 64)), -1)  # chains that go on past the passes every token runs
    thoughts[..., 1, :] = torch.where(thoughts[..., 0, :] >= 0, thoughts[..., 1, :], -1)
    points = torch.full((4, R + 3, 2, 64), -1)
    points[:, :R] = places(4, R, 64, 16)
    got = []
    for kw in ({}, {"loads": loads(load_at)}, {"loads": loads(torch.full_like(load_at, -1)), "none": True}):
        at = torch.full_like(load_at, -1) if kw.pop("none", False) else load_at
        m.train()
        m.zero_grad()
        torch.manual_seed(1)  # the same positions explore each time
        out = m.loss(idx, weight, think, sheets, at, 0.5, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50, points=points, point_weight=5.0, **kw)[0]
        out.backward()
        got.append((out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    assert got[0][0] == pytest.approx(got[1][0], abs=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[0][1].items():
        assert torch.allclose(grad, got[1][1][name], atol=1e-12), name
    assert abs(got[2][0] - got[0][0]) > 1e-6  # and the sets matter: a batch that loads none has another loss


def test_scoring_runs_only_what_it_needs():
    """The exact rewrites of scoring adopted on 18 November (two reviews' findings). A token a
    call, a later pass is run for the streams still thinking alone, and the chunk's writes so
    far are kept up token by token; a whole conversation scored for a few positions asks for no
    logits elsewhere (`forward(head=False)`, `evaluate.spoken`). The numbers are the ones a
    whole conversation gives."""
    from evaluate import spoken
    torch.manual_seed(4)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
                         n_pre=2, no_m=True, small_emb=True, after_spot=True, qk_norm=True, cap=12, near=True))
    idx = torch.where(torch.rand(5, 64) < 0.3, VOCAB + torch.randint(0, 50, (5, 64)), torch.randint(0, 256, (5, 64)))
    rows, run = [], m.loop[0].step
    m.loop[0].step = lambda x, *a, **k: (rows.append(len(x)), run(x, *a, **k))[1]
    with torch.no_grad():
        whole, info = m(idx)
        st = m.init_state(5, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert torch.allclose(whole, stepped, atol=1e-9) and torch.allclose(info["dM"], st["dM"], atol=1e-9) and info["passes"] == st["passes"]
    assert min(rows) < 5 == max(rows) and sum(n < 5 for n in rows) > 50  # many later passes ran for some of the five streams only
    mask = (torch.rand(5, 64) < 0.2).double()
    with torch.no_grad():
        at, blocks, told = spoken(m, idx, mask, block=7)
        some = torch.cat(list(blocks))
    assert len(at) == int((mask[:, 1:] > 0).sum()) > 20 and told["passes"] == info["passes"]
    assert torch.allclose(some, whole[at[:, 0], at[:, 1]], atol=1e-9)  # the logits for the token after each asked position


def test_a_list_with_endings_gives_a_regular_form_as_its_word_and_the_ending():
    """(slm/tok.py, 21 November, D173; the user: "build the middle path along with a 16k table") A word list may end with
    endings ("-s", "-ed", "-ing", "-er", "-est", "-ly"): a run of letters that is no listed word but a listed word with an
    ending by the plain rules of spelling (`inflect`) is the word's token and the ending's, and decodes to itself; a form
    the list holds whole stays one token; anything else is bytes, as before. A list without endings is as it was."""
    from slm.tok import CAP, ENDINGS, inflect
    rules = {("stop", "-ed"): "stopped", ("make", "-ing"): "making", ("see", "-ing"): "seeing", ("die", "-ing"): "dying",
             ("be", "-ing"): "being", ("cry", "-ed"): "cried", ("cry", "-s"): "cries", ("play", "-ed"): "played", ("box", "-s"): "boxes",
             ("big", "-er"): "bigger", ("nice", "-est"): "nicest", ("happy", "-ly"): "happily", ("gentle", "-ly"): "gently",
             ("visit", "-ed"): "visited", ("rain", "-ing"): "raining", ("show", "-ed"): "showed", ("hope", "-ed"): "hoped"}
    assert {k: inflect(*k) for k in rules} == rules
    v = Vocab("the dog walk happy big cat run be stop cats".split() + list(ENDINGS))
    e = {x: v.ids[x.encode()] for x in ENDINGS}
    dog, walk, cats = v.ids[b"dog"], v.ids[b"walk"], v.ids[b"cats"]
    assert v.enc("dogs") == [dog, e["-s"]] and v.enc("Walked") == [CAP, walk, e["-ed"]] and v.enc("cats") == [cats]  # listed whole: one
    for text in ["The dogs walked happily.", "Dogs ran; the cat stopped running, bigger than big.", "being looked at",
                 "dogss walkeds", "a.dogs x2walked", "Happier cats, Bigger dogs!\nwalking"]:
        assert v.dec(v.enc(text)) == text, text
    assert v.plain == "the dog walk happy big cat run be stop cats".split() and len(v) == 16 and set(v.ending.values()) == set(ENDINGS)
    assert not v.bare("dogs") and v.bare("dogz") and v.dec([e["-ing"]]) == "ing"  # an ending after no word: its letters
    grown = Vocab(v.words + ["frog"])  # words after the endings (slm.model.grow): the same ids, and the new word takes endings
    assert grown.enc("frogs") == [VOCAB + 16, e["-s"]] and grown.enc("dogs") == v.enc("dogs")
    old = Vocab("the dog".split())
    assert old.plain is old.words and old.bare("dogs") and old.enc("the dogs") == [VOCAB, 32, *b"dogs"] and not old.ending


def test_dialogues_and_instructions_are_given_as_the_turns_they_are(monkeypatch):
    """Open text beside stories (the mixed corpus), from the night of 18 November: a dialogue is
    a turn for every two of its lines, either speaker answered, and an instruction is the
    user's turn with its reply as the answer, where every text used to be wrapped as a story
    asked for. A text's number says which it is (`slm.stories.PARTS`, by the file's number of
    texts); a corpus that is not listed is stories, as before. From scratch this is what moved
    the questions asked in wordings never trained (73.0 / 66.6% -> 87.2 / 77.7%).
    From 19 November the lines of a dialogue come without the speaker's name, without what is
    done and not said and without quotes around the whole line; where an instruction's reply
    starts is told by `reply`; and a page of a book, a lesson and a text of unrelated lines
    are asked for as that, not as a story."""
    import slm.stories as S
    from slm.tok import ASST, USER
    talk = "Mom: That box looks heavy.\nChild: I can do it!\nMom: Let me help.\nChild: Okay.\nMom: Good."
    ask = "Tell what drink goes with a food.\nChicken with cheese\nA cold glass of milk.\nOr some juice."
    long_ask = "Explain why the sky is blue.\n" + "The sky is blue because the air scatters the blue part of the light more than the red part of it."
    story = "Once upon a time there was a dog.\nThe dog had a ball."

    class Texts(list):
        pass
    corpus = Texts([story, story, talk, talk, ask, long_ask])
    monkeypatch.setattr(S, "PARTS", {6: ((2, "story"), (4, "talk"), (6, "ask"))})
    assert [S.given(corpus, i) for i in range(6)] == ["story", "story", "talk", "talk", "ask", "ask"]
    assert [S.given(Texts(corpus + [story]), i) for i in range(7)] == ["story"] * 7  # a corpus that is not listed
    r = random.Random(0)
    lines = talk.split("\n")
    seen = {tuple(S.pairs(r, talk, "talk", WORDS)) for _ in range(40)}
    lines = [S.said(line) for line in lines]  # (from 19 November) what is said, without who says it
    assert lines == ["That box looks heavy.", "I can do it!", "Let me help.", "Okay.", "Good."]
    assert seen == {((lines[0], lines[1]), (lines[2], lines[3])), ((lines[1], lines[2]), (lines[3], lines[4]))}  # from the first line or the second
    assert S.said('Child: *giggles* "I am strong!" (lifts the box)') == "I am strong!" and S.said("They walk to the door.") == "" and S.said("Mom: *nods*") == ""
    assert S.pairs(r, "Mom: Hi.\n(a door opens)\nChild: Hi!\nMom: Look.", "talk", WORDS) in ([], [("Hi!", "Look.")])  # a pair is two lines said one after the other
    # an instruction's second line is its reply's when it is a line of a list or ends in a colon, or takes up the instruction's words
    assert S.reply(["Name two fruits.", "1. apple", "2. pear"]) == 1 and S.reply(["How can I rest?", "Here are some ways:", "Sleep.", "Sit."]) == 1
    assert S.reply(["Explain what makes plants grow.", "Plants grow with water and light.", "They need both.", "And time."]) == 1
    assert S.reply(["Make it short.", "The big brown dog ran home.", "The dog ran home."]) == 2
    # what is no story is not asked for as one
    monkeypatch.setattr(S, "PARTS", {4: ((1, "story"), (2, "page"), (3, "lesson"), (4, "lines"))})
    four = Texts([story] * 4)
    assert [S.given(four, i) for i in range(4)] == ["story", "page", "lesson", "lines"]
    for how, word in (("story", "story"), ("page", "page"), ("lesson", ("teach", "lesson", "explain")), ("lines", "lines")):
        asked = {S.pairs(r, story, how, WORDS)[0][0] for _ in range(60)}
        assert len(asked) >= 3 and all(any(x in a for x in ([word] if isinstance(word, str) else word)) for a in asked), asked
    monkeypatch.setattr(S, "PARTS", {6: ((2, "story"), (4, "talk"), (6, "ask"))})
    assert S.pairs(r, ask, "ask", WORDS) == [("Tell what drink goes with a food.\nChicken with cheese", "A cold glass of milk.\nOr some juice.")]
    assert S.pairs(r, long_ask, "ask", WORDS) == [tuple(long_ask.split("\n"))]  # no short line of what it is to be done to
    (prompt, text), = S.pairs(r, story, "story", WORDS)
    assert text == story and "story" in prompt and S.pairs(r, story, "talk", WORDS)[0][1] == story  # two lines are no dialogue
    conv = S.story_conv(random.Random(3), corpus, 256, WORDS)
    kinds = set()
    for t in conv.turns[:-1]:  # the last may be cut off where the room ends
        head = [USER] + WORDS.enc(t.prompt) + [ASST]
        assert t.toks == head + WORDS.enc(t.answer) + [EOT] and t.mask == [0] * len(head) + [1] * (len(t.toks) - len(head)) and t.tid == S.STORY
        kinds.add("talk" if t.prompt in lines else "ask" if t.prompt.startswith(("Tell what", "Explain why")) else "story")
    assert kinds == {"talk", "ask", "story"} and sum(len(t.toks) for t in conv.turns) <= 256




def test_open_text_is_drawn_by_each_source_s_share_of_the_tokens_and_marked_turns_are_split_where_marked(tmp_path):
    """(slm/stories.py, 21 November, D167) mix1's sources are drawn by their shares of the tokens (`SHARES`: a part by share
    over tokens a text, `DRAW`, then a text evenly within it); a corpus with no shares is drawn evenly, as before. A text that
    marks its turns (mix2: `<|reply|>` after what the user says, `<|user|>` before the user's next turn) is split where it
    marks them, an instruction with an input of several lines and FairytaleQA's questions over a passage alike, and a
    held-out file of one source gives every text as the source's `how`."""
    import bisect
    import slm.stories as S

    class Sized:
        def __len__(self):
            return 700181
    r, got, n = random.Random(0), Counter(), 40000
    ends = [end for end, _ in S.PARTS[700181]]
    for _ in range(n):
        got[bisect.bisect(ends, S.pick(r, Sized()))] += 1
    weight = [share / tokens for share, tokens in S.SHARES[700181]]
    assert all(abs(got[k] / n - weight[k] / sum(weight)) < 0.01 for k in range(7)), got
    assert all(99 <= sum(share for share, _ in shares) <= 100 and len(shares) == len(S.PARTS[n]) and S.PARTS[n][-1][0] == n for n, shares in S.SHARES.items())  # (weights: mix4's sum to 99, D175)
    assert [how for _, how in S.PARTS[652632]][-2:] == ["lines", "qa"]  # mix2: FairytaleQA last
    assert S.marked("Tell me a thing.\nA thing.") is None
    ask = "Tell what drink goes with a food.\nChicken with cheese\nand rice\n<|reply|>\nA cold glass of milk.\nOr some juice."
    assert S.pairs(r, ask, "ask", WORDS) == [("Tell what drink goes with a food.\nChicken with cheese\nand rice", "A cold glass of milk.\nOr some juice.")]
    qa = "Once a fox lived in a wood.\nIt was hungry.\nWho lived in the wood?\n<|reply|>\nA fox.\n<|user|>\nWas it full?\n<|reply|>\nNo, it was hungry."
    turns = [("Once a fox lived in a wood.\nIt was hungry.\nWho lived in the wood?", "A fox."), ("Was it full?", "No, it was hungry.")]
    assert S.pairs(r, qa, "qa", WORDS) == turns and S.marked(qa + "\n<|user|>\nAnd then?") == turns  # (a question with no answer: left out)
    f = tmp_path / "held.txt"
    f.write_text(f"{qa}\n<|endoftext|>\n{qa}\n<|endoftext|>\n")
    held = S.Corpus(str(f), "qa")
    assert S.given(held, 0) == "qa" and held[0] == qa and S.Corpus(str(f)).how is None
    conv = S.story_conv(random.Random(1), held, 512, WORDS)
    assert [(t.prompt, t.answer) for t in conv.turns[:2]] == turns


def test_the_stop_gate_learns_on_story_tokens_from_the_passes_it_let_them_run():
    """`SLM.loss(calm_cost=)`, which `train.py` gives 0.02 (the user, 18 November: "No forcing
    ... a slight malus on passes for every pass, but if they still get the right answer they
    get most of the credit minus a multiple of passes in excess"). The positions that never
    explore (story text) run only the passes their gate lets them, and the gate used to learn
    nothing there. Held here: with the cost the gate's loss on a batch of such positions is the
    rule written out token by token (going on after a pass was right if it bought more than
    `delta` and the cost for each further pass the token ran) as a mean over every pass after
    which the gate decided, it reaches the gate's weights and no other weight (as a mean over
    the passes after which a token went on, with its gradient into the layers, the model came
    out two points worse: docs/RESULTS.md, "The stop gate taught on story tokens"), no pass
    is run that the gate did not choose, and without the cost, or without such positions,
    nothing changes."""
    from slm.model import rope
    import torch.nn.functional as F
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, kv_heads=2,
                         n_pre=2, no_m=True, small_emb=True, after_spot=True, qk_norm=True))
    B, T, delta, cost, regret = 4, 64, 0.1, 0.02, 4.0
    idx = torch.randint(0, 256 + 50, (B, T))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    weight = torch.rand(B, T, dtype=torch.double) * (idx != PAD)
    calm = torch.ones(B, T, dtype=torch.bool)

    def loss(calm, cost, rest):
        m.train()
        m.zero_grad()
        torch.manual_seed(1)
        out, stats = m.loss(idx, weight, weight > 0, None, None, 0.5, calm=calm, calm_cost=cost, rest=rest, regret=regret, block=50)
        out.backward()
        return out.item(), float(stats["halt"]), {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    before, after = loss(calm, 0.0, True), loss(calm, cost, True)
    given, aim = torch.full((B, m.c.max_loops - 1, m.c.slots, T), -1), torch.full((B, m.c.max_loops - 1, 2, T), -1)
    with torch.no_grad():  # the passes each token runs by its own gate, as the loss ran them
        h, stop, ran, table, *_ = m(idx, explore=torch.zeros(B, T, dtype=torch.bool), deep=True, spent=[], thoughts=given, cis=rope(0, T, m.c.hd, "cpu"), points=aim, rest=True)
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))
    num = den = 0.0
    went = right = 0
    for b, t in ((y != PAD) & (w > 0)).nonzero().tolist():
        k = int(ran[:, b, t].sum())
        ce = [float(F.cross_entropy(F.linear(h[r, b, t], table)[None], y[b, t][None])) for r in range(k)]
        for r in range(k - 1):
            net = ce[r] - ce[k - 1] - cost * (k - 1 - r)  # what going on bought, less the passes' cost
            each = float(F.binary_cross_entropy_with_logits(stop[r, b, t], torch.tensor(float(net <= delta), dtype=stop.dtype)))
            num = num + each * (1 + regret * float(w[b, t]) * min(max(net - delta, 0.0), 4.0)) * float(w[b, t])
            went, right = went + 1, right + (net > delta)
        den += float(w[b, t]) * min(k, len(stop) if m.c.top > m.c.max_loops else len(stop) - 1)  # every pass after which the gate decided
    assert before[1] == 0 and after[1] == pytest.approx(num / den, abs=1e-10) and after[0] - before[0] == pytest.approx(0.5 * num / den, abs=1e-10)
    assert went > 50 and 0 < right < went and float((after[2]["halt.weight"] - before[2]["halt.weight"]).abs().sum()) > 0
    assert all(torch.equal(after[2][k], before[2][k]) for k in after[2] if not k.startswith("halt."))  # no gradient into the layers
    assert int(ran.sum()) < ran.numel() and not ran[1:][~ran[:-1]].any()  # some tokens stopped early, and none ran a pass after stopping
    none = torch.zeros_like(calm)
    a, b = loss(none, cost, False), loss(none, 0.0, False)  # no position that obeys the gate: the cost changes nothing
    assert a[0] == b[0] and all(torch.equal(a[2][k], b[2][k]) for k in a[2])
    import train
    assert train.__doc__ and "--calm-cost" in Path(train.__file__).read_text()


def prompted(B, T, words=50, seed=0):
    """Conversations with the parts `fed_next` tells apart: a prompt, the model's answer with a tool call and the call's
    result in it, the answer's end and a new prompt; padding at the end of the last row."""
    from slm.tok import ASST, END, RES, USER
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 256 + words, (B, T), generator=g)
    idx[idx >= 256] += VOCAB - 256
    idx[:, 0] = BOS
    for b in range(B):
        idx[b, 2 + b] = ASST  # a prompt of a few tokens, then the model's own
        idx[b, T // 2:T // 2 + 6] = torch.tensor([END, RES, 70, 71, 72, END])  # a call's <end>, its result, the result's <end>
        idx[b, T - 12:T - 9] = torch.tensor([EOT, USER, ASST])
    idx[-1, T - 6:] = PAD
    return idx


def test_a_position_whose_next_token_is_given_is_told_from_the_tokens_alone():
    """E1 (`Config.fed_once`): a position runs one pass where the next token is given (the prompt, a tool's result), not
    the model's own. `fed_next` reads it from the tokens alone and agrees with the data's loss mask over test conversations
    (tool calls and their results among them); `given_now` gives the same a token a call, as `step` reads it."""
    from slm.data import as_tensor, fixed_convs
    from slm.model import fed_next, given_now
    from slm.tok import RES
    conv = as_tensor(fixed_convs(12, 1024, 128, "test", WORDS), 1024, 128)[0].long()
    idx, mask = conv[:, 0], conv[:, 1]
    fed, real = fed_next(idx), idx != PAD
    assert (idx == RES).any() and (fed & real).any() and (~fed & real).any()
    assert torch.equal(fed[:, :-1][real[:, :-1]], (mask[:, 1:] == 0)[real[:, :-1]])
    for idx in (idx, prompted(3, 64)):
        st = {}
        assert torch.equal(torch.stack([given_now(idx[:, t], st) for t in range(idx.shape[1])], 1), fed_next(idx))


@pytest.mark.parametrize("cap, near, gate", [(0, False, 0.0), (0, True, 0.0), (8, False, 0.0), (0, False, 50.0)])
def test_fed_once_and_the_read_gate_agree_between_training_and_inference(cap, near, gate):
    """E1 and E2 (`Config.fed_once`, `Config.mem_gate`), a new model's from 20 November. Whole conversations and a token a
    call give the same outputs and passes; a given position runs one pass (`count`), others more; with the gate's weights
    drawn (`gate` 0: some tokens read at a later pass, some not) the reads matter, and a gate held open (`gate` 50) reads
    as a model without it, whose weights are the same (the gate is made last)."""
    from dataclasses import replace

    from slm.model import fed_next
    torch.manual_seed(0)
    cfg = small(expand=256, active=8, words=50, in_proj=True, slots=1, feed=True, near=near, cap=cap, fed_once=True, mem_gate=True)
    m = thoughtful(cfg)
    with torch.no_grad():
        m.reads.weight.normal_(std=0.5)
        m.reads.bias.fill_(gate)
    idx = prompted(3, 64)
    count = torch.zeros_like(idx)
    with torch.no_grad():
        chunked, info = m(idx, count=count)
    st = m.init_state(3, "cpu")
    stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert torch.allclose(chunked, stepped, atol=1e-9) and info["passes"] == st["passes"] == count.sum()
    fed, real = fed_next(idx), idx != PAD
    assert (count[fed & real] == 1).all() and count[~fed & real].max() > 1 and (cap == 0 or count.max() > cfg.max_loops)
    plain = thoughtful(replace(cfg, mem_gate=False))
    plain.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("reads.")})
    with torch.no_grad():
        assert torch.allclose(plain(idx)[0], chunked, atol=1e-12) == (gate > 0)


@pytest.mark.parametrize("p_seq", [1.0, 0.5])
def test_the_thin_rows_and_the_rows_alone_give_the_pass_over_everything(p_seq):
    """With `Config.fed_once` a training batch of tasks runs its later passes for the tokens the model produces: alone
    (`alone_fed`), or with the blocks over everything and the key code (`thin_fed`), and the MLPs (`thin_mlp`), of the
    running tokens alone. In 64 bits each gives the loss, the statistics (the gate's "reads" among them) and the gradients
    of the pass over everything; the read's cost is `read_cost` times the mean read probability."""
    from slm.model import fed_next
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, fed_once=True, mem_gate=True))
    with torch.no_grad():
        m.reads.weight.normal_(std=0.5)
        m.reads.bias.zero_()
    idx = prompted(4, 64)
    own = ~fed_next(idx) & (idx != PAD)
    sheets, load_at = torch.randint(1, 256, (4, 2, 32)), torch.tensor([[5, 40], [20, -1], [-1, -1], [12, -1]])
    weight, think = torch.rand(4, 64, dtype=torch.double) * own, own & (torch.rand(4, 64) < 0.5)
    thoughts = torch.where((torch.rand(4, m.c.max_loops - 1, 2, 64) < 0.15) & own[:, None, None], torch.randint(0, 256, (4, m.c.max_loops - 1, 2, 64)), -1)
    thin = []
    m._thin_query = lambda *a: thin.append(1) or SLM._thin_query(m, *a)
    got = {}
    for name, alone, slim, mlp, cost in (("dense", 0.0, False, False, 1e-3), ("thin", 0.0, True, False, 1e-3), ("thin mlp", 0.0, True, True, 1e-3),
                                         ("alone", 1.0, False, False, 1e-3), ("free", 0.0, False, False, 0.0)):
        m.alone_fed, m.thin_fed, m.thin_mlp = alone, slim, mlp
        m.zero_grad()
        torch.manual_seed(1)  # the same positions explore every time
        loss, stats = m.loss(idx, weight, think, sheets, load_at, p_seq, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, read_cost=cost)
        loss.backward()
        got[name] = (loss.item(), {k: float(v) for k, v in stats.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
        assert bool(thin) == slim
        thin.clear()
    (x, s, g) = got["dense"]
    assert 0.1 < s["reads"] < 0.9 and g["reads.weight"].abs().sum() > 0
    for name in ("thin", "thin mlp", "alone"):
        assert got[name][0] == pytest.approx(x, abs=1e-12) and got[name][2].keys() == g.keys(), name
        assert all(got[name][1][k] == pytest.approx(v, abs=1e-12) for k, v in s.items()), name
        assert all(torch.allclose(got[name][2][k], v, atol=1e-11 * max(1.0, v.abs().max().item())) for k, v in g.items()), name
    assert 0 < x - got["free"][0] < 1e-3  # the cost: 1e-3 times a mean probability


@pytest.mark.parametrize("coda, slots, p_seq, point, regret", [(1, 2, 0.5, 16, 4.0), (1, 1, 1.0, 0, 0), (2, 2, 0.5, 16, 0)])
def test_the_loss_with_a_coda_is_the_plain_computation(coda, slots, p_seq, point, regret):
    """With blocks after the loop (`Config.coda`) a pass that says the token is scored through them, its own state among the
    final states of the tokens before it, each where its own gate first said stop, and the halt's targets compare those; a
    pass that says a step of a chain is the loop's own. As written plainly."""
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=slots, feed=True, point=point, coda=coda))
    with torch.no_grad():
        m.fed.normal_(std=0.5)
        # a gate that says stop at some passes of some tokens, so that what the coda shows moves (a third say stop at pass 0; the
        # keys of about 28% of the tokens move)
        m.halt.weight.normal_(std=1.0), m.halt.bias.fill_(5.0)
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
        torch.manual_seed(1)
        out = loss()
        out.backward()
        got.append((out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    assert got[0][0] == pytest.approx(got[1][0], abs=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[1][1].items():
        assert torch.allclose(got[0][1][name], grad, atol=1e-11 * max(1.0, grad.abs().max().item())), name
    assert any(name.startswith("coda.") and g.abs().sum() > 0 for name, g in got[0][1].items())


def test_a_gated_coda_shows_in_training_what_inference_shows():
    """(The gated coda) In a row where every token explores, training ran the tokens before a token past the pass at which
    their gates said stop; inference would not have. With every gate saying stop at pass 0, what training scores at pass 0
    through the coda is what inference says, to rounding; with the final states as keys (form C before `coda_gated`) it was not."""
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, coda=1))
    with torch.no_grad():
        m.halt.weight.zero_(), m.halt.bias.fill_(5.0)  # every gate says stop at every pass
    idx = torch.randint(0, 256 + 50, (2, 64))
    idx[idx >= 256] += VOCAB - 256
    cis = rope(0, 64, m.c.hd, idx.device)
    with torch.no_grad():
        h, stop, ran, table, *keys = m(idx, explore=torch.ones(2, 64, dtype=torch.bool), deep=True)
        xs, fin = keys.pop()
        assert ran.all()  # every token explored: every pass ran
        held = m._coda_held(xs, fin, stop, ran)
        assert torch.equal(held, xs[0])
        states, _ = m(idx, head=False, thr=0.5)  # inference: every token stops after pass 0
        assert torch.allclose(m.coda_passes(xs[:1], held, cis)[0], states, atol=1e-10)
        assert (m.coda_passes(xs[:1], fin, cis)[0] - states).abs().max() > 1e-4  # training's final states: another context


def test_a_gated_coda_at_mixed_stops_says_in_training_what_step_says():
    """(The gated coda) One row in which every token explores, its tokens' gates saying stop first at pass 5, 2, 1, 0 or never
    (a later token no later than one before it, so that the loop's own states are the same in training and at inference):
    what training scores through the coda at each token's own stop pass is what `step` says at that token with the gate
    deciding. The token's query and its own key are its state at that pass; the tokens before it are shown at their own
    gates' stops. With the final states of training as keys (form C before `coda_gated`) it is not."""
    torch.manual_seed(0)
    D, T = 8, 80
    m = thoughtful(Config(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=D, expand=256, active=8, words=50, in_proj=True,
                          slots=2, feed=True, point=16, coda=1))
    stops = torch.tensor([D] * 16 + [5] * 16 + [2] * 16 + [1] * 16 + [0] * 16)  # D: never
    sched = torch.where(torch.arange(D)[None] >= stops[:, None], 10.0, -10.0).double()  # (T, D): the gate's logit at each pass

    class Forced(torch.nn.Module):  # the gate, made to say `sched`: a pass a call over the row, or (`at`) a pass a call for one token
        at, r = None, 0

        def forward(self, h):
            r, self.r = self.r, self.r + 1
            return (sched[:, r].view(1, T, 1) if self.at is None else sched[self.at, r].expand(*h.shape[:-1], 1)).to(h.dtype)

    m.halt = Forced()
    idx = torch.randint(0, 256 + 50, (1, T))
    idx[idx >= 256] += VOCAB - 256
    cis = rope(0, T, m.c.hd, idx.device)
    with torch.no_grad():
        h, stop, ran, table, *keys = m(idx, explore=torch.ones(1, T, dtype=torch.bool), deep=True)
        xs, fin = keys.pop()
        assert ran.all() and m.halt.r == D  # every token ran every pass, the gate asked once a pass
        s, b, t = stops.clamp(max=D - 1), torch.zeros(T, dtype=torch.long), torch.arange(T)

        def trained(final):  # as `_loss` scores the passes: pass 0 over the row, a later pass by rows (`_coda_rows`)
            kvs = m._coda_finals(final, cis)
            said = m.norm(m._coda_mixed(xs[0], kvs, cis))[0]
            on = s > 0
            said = said.index_put((t[on],), m.norm(m._coda_rows(xs[s[on], 0, t[on]], kvs, cis, b[on], t[on])))
            return said @ table.T

        st, stepped = m.init_state(1, "cpu"), []
        for k in range(T):
            m.halt.at, m.halt.r = k, 0
            stepped.append(m.step(idx[:, k], st, thr=0.5)[0])
        stepped = torch.stack(stepped)
        assert int(st["passes"]) == int((s + 1).sum())  # each token stopped where its gate said
        assert (trained(m._coda_held(xs, fin, stop, ran)) - stepped).abs().max() < 1e-10
        assert (trained(fin) - stepped).abs().max() > 1e-4


@pytest.mark.parametrize("coda, cap, near", [(1, 0, False), (1, 12, True), (2, 12, False)])
def test_a_coda_reads_the_finished_states_and_training_equals_inference(coda, cap, near):
    """Blocks after the loop: of the prelude's sizes the same weights as blocks before it; a token a call reads the final states of the tokens
    before it, as the whole conversation does; and what a pass would say through them is the same whichever way it is run."""
    from train import BASE, TABLE
    big = dict(expand=4096, words=len(WORDS), in_proj=True, head=32, kv_heads=2, mlp=408, small_emb=True, **TABLE, max_loops=8, cap=100, slots=2, feed=True,
               point=32, ahead=True, nowhere=True)
    same = dict(coda_mlp=0, coda_n_head=0, coda_kv_heads=0)  # (the design's coda has sizes of its own)
    assert SLM(Config(**dict(BASE, n_pre=2 - coda, coda=coda, **same), **big)).n_params() == SLM(Config(**dict(BASE, coda=0), **big)).n_params()
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, cap=cap, coda=coda,
                         n_pre=2 - coda, near=near))
    with torch.no_grad():
        m.halt.bias.fill_(-1.0 if cap else 0.0)
        m.says.bias[-1] = -2.0
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    with torch.no_grad():
        whole, info = m(idx)
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
        assert torch.allclose(whole, stepped, atol=1e-9) and torch.allclose(info["dM"], st["dM"], atol=1e-9) and info["passes"] == st["passes"]
        if cap:  # some tokens went on past max_loops (`beyond`), and said thoughts there
            said = []
            m(idx, said=said)
            assert len(said) > m.c.max_loops - 1 and (torch.stack(said[m.c.max_loops - 1:])[..., 0] >= 0).any()
        h, stop, ran, table, *keys = m(idx, deep=True)
        xs, fin = keys[-1]
        cis = rope(0, 64, m.c.hd, "cpu")
        kvs = m._coda_finals(fin, cis)
        assert torch.allclose(m._coda_mixed(fin, kvs, cis), m._coda(fin, cis), atol=1e-12)
        b, t = torch.tensor([0, 0, 1, 2, 2]), torch.tensor([0, 17, 33, 40, 63])
        for r, x in enumerate(xs):
            assert torch.allclose(m._coda_rows(x[b, t], kvs, cis, b, t), m._coda_mixed(x, kvs, cis)[b, t], atol=1e-12)
        rr, bb, tt = (torch.rand(len(xs), 3, 64) < 0.3).nonzero(as_tuple=True)  # rows of every pass at once, a position in several of them
        want = torch.stack([m._coda_mixed(x, kvs, cis) for x in xs])[rr, bb, tt]
        assert torch.allclose(m._coda_rows(xs[rr, bb, tt], kvs, cis, bb, tt), want, atol=1e-12)
        # a token's coda reads the finished state of the token before it, not its first pass's
        bent = fin.clone()
        bent[0, 20] += 1.0
        assert not torch.allclose(m._coda(bent, cis)[0, 21], m._coda(fin, cis)[0, 21])


@pytest.mark.parametrize("cap", [0, 12])
def test_a_coda_on_fed_once_reads_a_fed_token_at_its_first_pass(cap):
    """The coda on top of E1 (`fed_once`): a position whose next token is given runs pass 0 alone, so what the coda reads of it
    is its state after pass 0, in the whole conversation and a token a call alike; the two agree; and the loss, whose later
    passes go through the coda for the rows that ran them (the tokens the model produces), runs and reaches the coda."""
    from slm.model import fed_next
    from slm.tok import ASST, USER
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, ahead=True, nowhere=True, cap=cap, coda=1,
                         n_pre=1, fed_once=True))
    with torch.no_grad():
        m.halt.bias.fill_(-1.0 if cap else 0.0)
        m.says.bias[-1] = -2.0
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    for at in (0, 20, 40):
        idx[:, at], idx[:, at + 8], idx[:, at + 15] = USER, ASST, EOT  # a turn: the prompt is fed, the answer up to <eot> is the model's
    once = fed_next(idx)
    assert 0 < once.float().mean() < 1
    with torch.no_grad():
        whole, info = m(idx)
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(64)], 1)
        assert torch.allclose(whole, stepped, atol=1e-9) and info["passes"] == st["passes"]
        h, stop, ran, table, *keys = m(idx, deep=True)
        xs, fin = keys[-1]
        assert torch.equal(fin[once], xs[0][once]) and not ran[1:][:, once].any()
    m.train()
    weight, think = torch.ones(3, 64, dtype=torch.double), ~once
    thoughts = torch.where(torch.rand(3, m.c.max_loops - 1 + (3 if cap else 0), 2, 64) < 0.1, torch.randint(0, 256, (3, m.c.max_loops - 1 + (3 if cap else 0), 2, 64)), -1)
    loss, stats = m.loss(idx, weight, think, p_seq=0.5, thoughts=thoughts, slot_weight=3.0, regret=4.0)
    loss.backward()
    assert torch.isfinite(loss) and m.coda[0].fc.weight.grad.abs().sum() > 0


def test_the_squared_relu_in_the_blocks_mlps():
    """(`relu2`; the user, 20 November 2026) With the option a block's MLP is out(relu(fc(n2(x))) ** 2), in `mlp` and in
    `finish`; whole conversations and a token a call agree, in the plain forward and with tokens run by themselves; a model
    without the option keeps GELU."""
    import torch.nn.functional as F
    from slm.model import Block
    torch.manual_seed(0)
    b, g = Block(small(relu2=True)), Block(small())
    assert g.act is F.gelu and b.act is not F.gelu
    x = torch.randn(2, 5, 48)
    assert torch.equal(b.mlp(x), x + b.out(F.relu(b.fc(b.n2(x))).square()))
    assert torch.equal(g.mlp(x), x + g.out(F.gelu(g.fc(g.n2(x)))))
    for kw in (dict(), dict(fed_once=True, mem_gate=True)):
        torch.manual_seed(0)
        m = lively(small(expand=256, active=8, relu2=True, **kw))
        m.thin_mlp = bool(kw)  # (train.py --thin-mlp)
        assert all(blk.act is not F.gelu for blk in list(m.pre) + list(m.loop))
        idx = torch.randint(0, 256, (3, 64))
        with torch.no_grad():
            chunked, st_c = m(idx)
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
        assert torch.allclose(chunked, stepped, atol=1e-9) and torch.allclose(st_c["dM"], st["dM"], atol=1e-9) and st_c["passes"] == st["passes"]


def test_the_design_of_20_november_each_group_of_blocks_with_its_own_size():
    """(`loop_mlp`, `coda_mlp`, `coda_n_head`, `coda_kv_heads`; the user's design, 20 November 2026) Two blocks before the loop,
    the loop's blocks with a wider MLP, an added block after the loop with fewer heads and its own MLP, the squared ReLU: the
    shapes are those asked for, whole conversations and a token a call agree (plain, and with tokens run by themselves), and a
    model without the fields is built as before."""
    kw = dict(expand=256, active=8, n_pre=2, kv_heads=2, loop_mlp=128, coda=1, coda_mlp=64, coda_n_head=2, coda_kv_heads=1, relu2=True)
    m = SLM(small(**kw))
    assert [(b.h, b.g, b.hd, b.fc.out_features) for b in m.pre] == [(4, 2, 12, 96)] * 2
    assert [(b.h, b.g, b.hd, b.fc.out_features) for b in m.loop] == [(4, 2, 12, 128)] * 2
    assert [(b.h, b.g, b.hd, b.fc.out_features) for b in m.coda] == [(2, 1, 12, 64)]
    assert tuple(m.coda[0].qkv.weight.shape) == (4 * 12, 48) and tuple(m.coda[0].proj.weight.shape) == (48, 2 * 12)
    old = SLM(small(expand=256, active=8, n_pre=2, kv_heads=2, coda=1))
    assert [(b.h, b.g, b.fc.out_features) for b in list(old.pre) + list(old.loop) + list(old.coda)] == [(4, 2, 96)] * 5
    for extra in (dict(), dict(fed_once=True, mem_gate=True)):
        torch.manual_seed(0)
        m = lively(small(**kw, **extra))
        m.thin_mlp = bool(extra)  # (train.py --thin-mlp)
        idx = torch.randint(0, 256, (3, 64))
        with torch.no_grad():
            chunked, st_c = m(idx)
        st = m.init_state(3, "cpu")
        stepped = torch.stack([m.step(idx[:, t], st) for t in range(idx.shape[1])], 1)
        assert torch.allclose(chunked, stepped, atol=1e-9) and torch.allclose(st_c["dM"], st["dM"], atol=1e-9) and st_c["passes"] == st["passes"]


def test_the_design_of_20_november_its_loss_is_the_plain_computation():
    """The loss of a model of the design's shape (a gated coda of its own size behind two blocks and the loop) is the one
    written plainly, with gradients in every group of blocks."""
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, n_pre=2, kv_heads=2, loop_mlp=128, coda=1,
                         coda_mlp=64, coda_n_head=2, coda_kv_heads=1, relu2=True))
    with torch.no_grad():
        m.fed.normal_(std=0.5)
        m.halt.weight.normal_(std=1.0), m.halt.bias.fill_(5.0)
    points = places(3, m.c.max_loops - 1, 64, 16)
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    sheets, load_at = torch.randint(1, 256, (3, 2, 32)), torch.tensor([[5, 40], [20, -1], [-1, -1]])
    sheets[0, 1, 16:], sheets[1, 1], sheets[2] = PAD, PAD, PAD
    weight, think = torch.rand(3, 64, dtype=torch.double) * (idx != PAD), torch.rand(3, 64) < 0.3
    thoughts = torch.where(torch.rand(3, m.c.max_loops - 1, 2, 64) < 0.15, torch.randint(0, 256, (3, m.c.max_loops - 1, 2, 64)), -1)
    got = []
    for loss in (lambda: m.loss(idx, weight, think, sheets, load_at, 0.5, thoughts=thoughts, slot_weight=3.0, write_cost=0.3, block=50,
                                points=points, point_weight=5.0, regret=4.0)[0],
                 lambda: plain_loss(m, idx, weight, think, 0.5, thoughts, 3.0, sheets, load_at, points, 5.0, 4.0)):
        m.zero_grad()
        torch.manual_seed(1)
        out = loss()
        out.backward()
        got.append((out.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    assert got[0][0] == pytest.approx(got[1][0], abs=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[1][1].items():
        assert torch.allclose(got[0][1][name], grad, atol=1e-11 * max(1.0, grad.abs().max().item())), name
    for group in ("pre.", "loop.", "coda."):
        assert any(name.startswith(group) and g.abs().sum() > 0 for name, g in got[0][1].items()), group


def test_muons_matrices_and_the_flat_then_falling_rate():
    """(train.py's `MUON`, `wsd`) Muon gets the blocks' four matrices, the memory's three and the pointer's three, and none of
    the tables, pass vectors or gates; the rate's factor is 1 until the last share of the steps, then a line down to 0.1."""
    import train
    m = SLM(small(expand=256, active=8, words=50, in_proj=True, small_emb=True, dw=16, id_dim=8, slots=2, feed=True, point=16, ahead=True, nowhere=True,
                  after_spot=True, no_m=True, n_pre=2, coda=1, fed_once=True, mem_gate=True))
    names = [name for name, p in m.named_parameters() if train.MUON.fullmatch(name)]
    blocks = [f"{g}.{i}.{w}.weight" for g, n in (("pre", 2), ("loop", 2), ("coda", 1)) for i in range(n) for w in ("qkv", "proj", "fc", "out")]
    assert sorted(names) == sorted(blocks + ["mem.q.weight", "mem.v.weight", "mem.o.weight", "spot.weight", "aim.weight", "after.weight"])
    assert all(dict(m.named_parameters())[name].ndim == 2 for name in names)
    for name in ("vocab", "word.weight", "word_in.weight", "emb.weight", "passes", "fed", "aimed", "halt.weight", "says.weight", "reads.weight", "mem.gate.weight"):
        assert name in dict(m.named_parameters()) and not train.MUON.fullmatch(name), name
    assert [train.wsd(s, 2000, 400, 0.1) for s in (0, 1599, 1600, 1800, 2000)] == pytest.approx([1.0, 1.0, 1.0, 0.55, 0.1])
    assert [train.wsd(s, 36000, 0) for s in (0, 12000, 35999)] == [1.0, 1.0, 1.0]


def test_the_coda_s_held_states_name_the_pass_each_token_is_held_at():
    """(slm/model.py `_coda_held`, where=True; a review of 20 November's changes, finding 8) The pass of the first R whose state each
    token is held at: the first its gate fired at, else its last; -1 for a token of `late` that did not fire in the first R (held at
    a later pass or at its final state). The held states are where=False's, and where a pass is named, that pass's state."""
    from slm.model import stop_cut
    torch.manual_seed(0)
    m = SLM(small(coda=1)).double()
    R, B, T, S, K, d = 4, 2, 32, 3, 4, 48
    nran = torch.randint(1, R + 1, (B, T))
    lb, lt = torch.tensor([0, 0, 1, 1]), torch.tensor([3, 9, 4, 30])
    nran[lb, lt] = R  # the tokens that go on past the first R passes ran all of them
    ran = torch.arange(R)[:, None, None] < nran
    xs, stop = torch.randn(R, B, T, d, dtype=torch.double), 2 * torch.randn(R, B, T, dtype=torch.double)
    stop[:, lb[:3], lt[:3]] = -5.0  # three of them do not fire in the first R, one of those three ...
    stop[1, lb[2], lt[2]] = 5.0  # ... fires at pass 1 after all
    lnum = torch.tensor([1, 3, 2, 3])
    lran, lx, lstop = torch.arange(S)[:, None] < lnum, torch.randn(S, K, d, dtype=torch.double), 2 * torch.randn(S, K, dtype=torch.double)
    fin = xs.gather(0, (nran - 1)[None, ..., None].expand(1, B, T, d))[0].index_put((lb, lt), lx[lnum - 1, torch.arange(K)])
    late = (lb, lt, lstop, lran, lx)
    held, at = m._coda_held(xs, fin, stop, ran, late=late, where=True)
    assert torch.equal(held, m._coda_held(xs, fin, stop, ran, late=late))
    cut, far = stop_cut(0.5, "cpu"), set(zip(lb.tolist(), lt.tolist()))
    for b in range(B):
        for t in range(T):
            fired = [r for r in range(nran[b, t]) if stop[r, b, t] > cut]
            want = fired[0] if fired else -1 if (b, t) in far else nran[b, t].item() - 1
            assert at[b, t] == want, (b, t)
            if want >= 0:
                assert torch.equal(held[b, t], xs[want, b, t]), (b, t)
    assert at[lb[2], lt[2]] == 1 and (at == -1).sum() == 2 and ((at >= 0) & (at < nran - 1)).any() and ((at == nran - 1) & (nran > 1)).any()


@pytest.mark.parametrize("coda, far, bare", [(1, False, False), (2, True, False), (1, True, True)])
def test_said_through_the_coda_is_each_rows_pass_said_by_itself(coda, far, bare):
    """(slm/objectives.py `said`; a review of 20 November's changes, findings 5 and 8) A row of a pass that says the token says through
    the coda what the token would say had it stopped with its state there, the tokens before it held where their gates stop (the
    mixed attention over the held states' keys|values: `_coda_mixed`, `_coda_finals`), for the passes after the first R too; a row
    of a chain's step gives that for the halt's targets, with no gradient (none in a `bare` batch); a later slot's row is the loop's
    own; the gradients are the plain computation's. The coda runs once over the held states, each block once, its keys|values
    taken from that run; where every row says a chain's step, nothing runs with a gradient."""
    from slm.objectives import said
    torch.manual_seed(0)
    m = lively(small(coda=coda, coda_n_head=2, coda_kv_heads=1, slots=2))
    R, B, T, S, K, d = 3, 2, 64, 2, 3, 48
    cis, N = rope(0, T, m.c.hd, "cpu"), R * B * T
    nran = torch.randint(1, R + 1, (B, T))
    lb, lt = torch.tensor([0, 1, 1]), torch.tensor([7, 20, 50])
    if far:
        nran[lb, lt] = R
    ran = torch.arange(R)[:, None, None] < nran
    xs = torch.randn(R, B, T, d, dtype=torch.double, requires_grad=True)
    stop = 2 * torch.randn(R, B, T, dtype=torch.double)
    step = torch.where(torch.rand(R, B, T, 2) < 0.3, torch.randint(0, 50, (R, B, T, 2)), -1)
    used = ran & (torch.rand(R, B, T) < 0.8)
    found = torch.cat([used.flatten()] + ([] if bare else [((step[..., 1] >= 0) & used).flatten()])).nonzero()[:, 0]
    rows, slot, F = found % N, found // N, len(found)
    fin = xs.gather(0, (nran - 1)[None, ..., None].expand(1, B, T, d))[0]
    late = lstep = lx = None
    if far:
        lran = torch.arange(S)[:, None] < torch.tensor([1, 2, 2])
        lx, lstop = torch.randn(S, K, d, dtype=torch.double, requires_grad=True), 2 * torch.randn(S, K, dtype=torch.double)
        lstep = torch.where(torch.rand(S, K, 2) < 0.4, torch.randint(0, 50, (S, K, 2)), -1)
        late = (lb, lt, None, lstop, lran, lx)
        fin = fin.index_put((lb, lt), lx[lran.sum(0) - 1, torch.arange(K)])
    hs = torch.randn(F + 2 * S * K * far, d, dtype=torch.double, requires_grad=True)
    runs = Counter()
    for i, blk in enumerate(m.coda):  # each block's runs over every token and its keys|values made alone
        for f in ("forward", "kv"):
            blk.__dict__[f] = lambda *a, _o=getattr(blk, f), _k=(i, f), **kw: (runs.update([_k]), _o(*a, **kw))[1]
    out, fix, got = said(m, (xs, fin), hs, rows, slot, step, stop, ran, cis, bare, late, lstep)
    for blk in m.coda:
        del blk.forward, blk.kv
    assert runs == Counter({(i, "forward"): 1 for i in range(coda)})
    # the plain computation: every pass of every token through the coda, the held states' keys|values made apart
    held, at = m._coda_held(xs, fin, stop, ran, late=None if late is None else (lb, lt, lstop, lran, lx), where=True)
    kvs = m._coda_finals(held, cis)
    say = lambda u: m.norm(m._coda_mixed(u, kvs, cis))  # noqa: E731
    r, b, t = rows // (B * T), rows % (B * T) // T, rows % T
    per = torch.stack([say(x) for x in xs])[r, b, t]
    lper = torch.stack([say(fin.index_put((lb, lt), lx[s]))[lb, lt] for s in range(S)]) if far else None  # (S, K, d)

    def check(step, out, fix, got):  # what said gave for the passes' steps `step` against the plain computation's, values and gradients
        tok = step[r, b, t, 0] < 0
        want, chain = [torch.where(((slot == 0) & tok)[:, None], per, hs[:F])], (slot == 0) & ~tok
        wfix, wgot = [chain.nonzero()[:, 0]], [per[chain]]
        if far:
            ltok = lstep[..., 0] < 0
            want.append(torch.where((lran & ltok)[..., None], lper, hs[F:F + S * K].view(S, K, d)).flatten(0, 1))
            lchain = (lran & ~ltok).flatten()
            wfix.append(F + lchain.nonzero()[:, 0])
            wgot.append(lper.flatten(0, 1)[lchain])
        want = torch.cat(want + [hs[F + S * K * far:]])
        assert out.shape == hs.shape and torch.allclose(out, want, atol=1e-12)
        assert not torch.equal(out, hs) and torch.equal(out[:F][slot > 0], hs[:F][slot > 0])
        if bare:
            assert fix is None and got is None
        else:
            assert len(fix) and torch.equal(fix, torch.cat(wfix)) and torch.allclose(got, torch.cat(wgot), atol=1e-12) and not got.requires_grad
        w = torch.randn_like(want)
        params = [xs, hs] + [lx] * far + list(m.coda.parameters()) + list(m.norm.parameters())
        zero = lambda gs: [torch.zeros_like(p) if g is None else g for p, g in zip(params, gs)]  # noqa: E731
        g1 = zero(torch.autograd.grad((out * w).sum(), params, allow_unused=True, retain_graph=True))
        g2 = zero(torch.autograd.grad((want * w).sum(), params, allow_unused=True, retain_graph=True))
        assert all(torch.allclose(a, c, atol=1e-11) for a, c in zip(g1, g2)) and g1[0].abs().sum() > 0 and all(g.abs().sum() > 0 for g in g1[3:])
    check(step, out, fix, got)
    # every pass a token is held at says a chain's step, every other the token: the keys|values with a gradient (the rows that say the
    # token read them), what the coda says over the held states without one (only the halt's targets read it)
    steps = torch.cat((torch.where(torch.arange(R)[:, None, None] == at, 5, -1)[..., None], step[..., 1:]), -1)
    check(steps, *said(m, (xs, fin), hs, rows, slot, steps, stop, ran, cis, bare, late, lstep))
    if not bare:  # every row a chain's step: the run over the held states without a gradient, and nothing with one
        modes = []
        for name in ("_coda_kv", "_coda_finals"):
            m.__dict__[name] = lambda x, c, _o=getattr(m, name): (modes.append(torch.is_grad_enabled()), _o(x, c))[1]
        steps = torch.cat((step[..., :1].clamp(min=0), step[..., 1:]), -1)
        out, fix, got = said(m, (xs, fin), hs, rows, slot, steps, stop, ran, cis, bare, late, None if lstep is None else lstep.clamp(min=0))
        del m._coda_kv, m._coda_finals
        assert modes == [False] and out is hs and len(fix) and not got.requires_grad


def test_the_coda_rows_compiled_take_one_graph_for_any_number_of_rows_groups_and_queries():
    """(slm/model.py `_coda_rows`, quick; a review of 20 November's changes, findings 2 and 8) Compiled, the rows of the coda pad a
    size of one with copies and mark each size that varies open: one graph serves many rows in groups of several, one group, one
    row, a row a group, though the first call had as many groups as the batch has rows (a graph a grad mode); the numbers and the
    gradients are those of the rows run as written."""
    torch.manual_seed(0)
    m = SLM(small(coda=1, coda_n_head=2, coda_kv_heads=1)).double()
    B, T = 3, 64
    cis = rope(0, T, m.c.hd, "cpu")
    kvs = m._coda_finals(torch.randn(B, T, 48, dtype=torch.double), cis)
    graphs = []

    def count(gm, example):
        graphs.append(torch.is_grad_enabled())
        return gm.forward
    torch._dynamo.reset()
    m.quick_coda_rows = torch.compile(m._coda_rows_run, backend=count, fullgraph=True)
    calls = [([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2], [1, 2, 3, 4, 20, 21, 40, 41, 42, 43, 44]),  # three groups (B of them), of up to five
             ([1, 1, 1], [17, 18, 19]), ([2], [33]), ([0, 1, 2], [5, 30, 60]), ([0, 0, 1, 1, 2, 2, 0, 1], [1, 2, 3, 4, 5, 6, 40, 50])]
    for grad in (True, False):
        for b, t in calls:
            b, t = torch.tensor(b), torch.tensor(t)
            u = torch.randn(len(b), 48, dtype=torch.double, requires_grad=grad)  # (as `objectives.said` gives them)
            with torch.set_grad_enabled(grad):
                got, want = m._coda_rows(u, kvs, cis, b, t, quick=True), m._coda_rows(u, kvs, cis, b, t)
            assert torch.allclose(got, want, atol=1e-12)
            if grad:
                w = torch.randn_like(got)
                assert torch.allclose(*(torch.autograd.grad((x * w).sum(), u)[0] for x in (got, want)), atol=1e-12)
    torch._dynamo.reset()
    assert graphs == [True, False]


def test_the_coda_rows_go_a_chunk_at_a_time_whatever_their_pass_in_tiles():
    """(slm/model.py `_coda_rows`; 20 November, a third review's item C) The rows of the coda are grouped by their chunk alone,
    whatever their pass (every pass of a token reads the same window, and each row its own key alone), a chunk with more rows
    than `coda_tile` in groups of that many: what each row says, and the gradients, are `_coda_mixed`'s over its pass's states
    (a coda of two blocks), and compiled, one graph a grad mode serves them all."""
    torch.manual_seed(0)
    m = SLM(small(coda=2, coda_n_head=2, coda_kv_heads=1)).double()
    R, B, T, C = 3, 2, 64, m.c.chunk
    cis = rope(0, T, m.c.hd, "cpu")
    kvs = m._coda_finals(torch.randn(B, T, 48, dtype=torch.double), cis)
    xs = torch.randn(R, B, T, 48, dtype=torch.double, requires_grad=True)
    rr, bb, tt = (torch.rand(R, B, T) < 0.3).nonzero(as_tuple=True)
    mix = torch.randperm(len(rr))  # the rows in no order, a position in several of them
    rr, bb, tt = rr[mix], bb[mix], tt[mix]
    want = torch.stack([m._coda_mixed(x, kvs, cis) for x in xs])[rr, bb, tt]
    per = Counter((bb * (T // C) + tt // C).tolist()).values()  # the rows of each chunk, of every pass
    shapes, run = [], m._coda_rows_run
    m._coda_rows_run = lambda *a: (shapes.append(tuple(a[-1].shape)), run(*a))[1]  # (G, M): the groups and their most rows
    for tile in (64, 4):
        m.coda_tile = tile
        got = m._coda_rows(xs[rr, bb, tt], kvs, cis, bb, tt)
        assert shapes[-1] == (sum(-(-k // tile) for k in per), min(tile, max(per))) and torch.allclose(got, want, atol=1e-12)
        w, params = torch.randn_like(got), [xs] + list(m.coda.parameters())
        g1, g2 = (torch.autograd.grad((x * w).sum(), params, retain_graph=True) for x in (got, want))
        assert all(torch.allclose(a, c, atol=1e-11) for a, c in zip(g1, g2)) and g1[0].abs().sum() > 0
    del m._coda_rows_run
    assert len(per) == B * T // C and max(per) > 4 and shapes[0][0] == len(per)  # (a group a chunk, all passes in it)
    graphs = []

    def count(gm, example):
        graphs.append(torch.is_grad_enabled())
        return gm.forward
    torch._dynamo.reset()
    m.quick_coda_rows = torch.compile(m._coda_rows_run, backend=count, fullgraph=True)
    for grad in (True, False):
        for k in (len(rr), 7, 1):
            with torch.set_grad_enabled(grad):
                got = m._coda_rows(xs[rr[:k], bb[:k], tt[:k]], kvs, cis, bb[:k], tt[:k], quick=True)
            assert torch.allclose(got, want[:k], atol=1e-12)
    torch._dynamo.reset()
    assert graphs == [True, False]


def test_a_test_copys_checkpoint_loads_where_it_holds_the_adopted_coda(tmp_path):
    """A checkpoint of the design's test copy (runs/diag/code-nd1) saved `coda_gated` and the other forms of E3's tests
    (`coda_last`, `coda_tied`, `place_pass0`) with its Config. It loads, and computes as saved, where they hold this code's one
    form (a gated coda: `coda_gated` == bool(coda), the others off); otherwise it is refused."""
    torch.manual_seed(0)
    m = SLM(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, coda=1, relu2=True, loop_mlp=128, coda_mlp=64,
                  coda_n_head=2, coda_kv_heads=1))
    m.tok = Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(50)])
    save(m, tmp_path)
    idx = torch.randint(0, 256, (2, 64))
    with torch.no_grad():
        want = load(str(tmp_path / "model.pt"))(idx)[0]
    ck = torch.load(tmp_path / "model.pt", weights_only=False)
    for extra, ok in ((dict(coda_gated=True, coda_last=False, coda_tied=False, place_pass0=False), True), (dict(coda_gated=False), False),
                      (dict(coda_gated=True, coda_tied=True), False), (dict(coda_gated=True, place_pass0=True), False),
                      (dict(coda_gated=True, coda_last=True), False)):
        torch.save(dict(ck, cfg={**ck["cfg"], **extra}), tmp_path / "model.pt")
        if ok:
            with torch.no_grad():
                assert torch.equal(load(str(tmp_path / "model.pt"))(idx)[0], want)
        else:
            with pytest.raises(AssertionError):
                load(str(tmp_path / "model.pt"))
    plain = SLM(small(expand=256, active=8))  # a test copy's model without a coda: `coda_gated` off
    (tmp_path / "plain").mkdir()
    save(plain, tmp_path / "plain")
    ck = torch.load(tmp_path / "plain" / "model.pt", weights_only=False)
    with torch.no_grad():
        want = load(str(tmp_path / "plain" / "model.pt"))(idx)[0]
    for gated, ok in ((False, True), (True, False)):
        torch.save(dict(ck, cfg={**ck["cfg"], "coda_gated": gated, "coda_last": False, "coda_tied": False, "place_pass0": False}), tmp_path / "plain" / "model.pt")
        if ok:
            with torch.no_grad():
                assert torch.equal(load(str(tmp_path / "plain" / "model.pt"))(idx)[0], want)
        else:
            with pytest.raises(AssertionError):
                load(str(tmp_path / "plain" / "model.pt"))


def test_a_coda_s_finals_its_calm_batches_and_its_chain_rows_take_less_work_for_the_same_numbers():
    """(20 November, a review's part 2, items 1, 2, 4) The coda's keys|values of the final states are each block's `Block.keys`
    of its input, the blocks run in turn; in a batch of stories in which every token stops after its first pass `forward` gives
    the passes' states as a view of the final states, and the loss and every gradient are those of the passes' states as a
    stack (the mixed attention over the finals), to rounding; and a loss with chains (whose chain rows of the coda now run
    without a gradient) is still the plain computation (`test_the_loss_with_a_coda_is_the_plain_computation`)."""
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, n_pre=2, kv_heads=2, coda=2,
                         coda_mlp=64, coda_n_head=2, coda_kv_heads=1, relu2=True, no_m=True, fed_once=True))
    x, cis = torch.randn(2, 64, 48, dtype=torch.double), rope(0, 64, m.c.hd, "cpu")
    want, y = [], x
    for blk in m.coda:
        want.append(blk.keys(y, cis)[1])
        y = blk(y, cis, m.c.chunk)
    assert all(torch.allclose(g, w, atol=1e-12) for g, w in zip(m._coda_finals(x, cis), want, strict=True))
    with torch.no_grad():
        m.halt.bias.fill_(30.0)  # every token stops after its first pass
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    weight, think = torch.rand(3, 64, dtype=torch.double) * (idx != PAD), torch.zeros(3, 64, dtype=torch.bool)
    calm = torch.ones(3, 64, dtype=torch.bool)
    forward, got, views = m.forward, [], []

    def stacked(*a, **kw):  # the passes' states as a stack, as before
        out = forward(*a, **kw)
        views.append(out[-1][0].stride(0) == 0)
        return out[:-1] + [(out[-1][0].contiguous(), out[-1][1])]
    for f in (forward, stacked):
        m.forward = f
        m.zero_grad()
        torch.manual_seed(1)
        loss, _ = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, regret=4.0, rest=True, calm=calm, calm_cost=0.02, fed_rows=torch.zeros(0, 3, dtype=torch.long),
                         point_rows=torch.zeros(0, 3, dtype=torch.long))
        loss.backward()
        got.append((loss.item(), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    m.forward = forward
    assert views == [True]
    assert got[0][0] == pytest.approx(got[1][0], rel=1e-12) and got[0][1].keys() == got[1][1].keys()
    for name, grad in got[1][1].items():
        assert torch.allclose(got[0][1][name], grad, atol=1e-12 * max(1.0, grad.abs().max().item())), name


@pytest.mark.parametrize("coda, bias", [(2, 30.0), (2, 2.0), (0, 2.5)])
def test_a_batch_of_stories_that_stops_early_gives_the_passes_that_ran_for_the_same_loss(coda, bias):
    """(`forward`'s `rest`; 20 November, a third review's item B) With a cap above max_loops, a batch of stories in which every
    token has stopped before the last of the max_loops passes gives the R passes that ran, not max_loops of them padded with
    copies (one pass: views, the coda's states of a stride of 0); the loss, its statistics and every gradient are those of the
    passes padded as before, nothing run in them, to rounding. Without a cap the passes stand padded, as before."""
    from slm.tok import ASST
    torch.manual_seed(0)
    kw = dict(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, nowhere=True, n_pre=2, kv_heads=2, relu2=True, no_m=True,
              fed_once=True, **(dict(coda=coda, coda_mlp=64, coda_n_head=2, coda_kv_heads=1) if coda else {}))
    m = thoughtful(small(cap=8, **kw))
    with torch.no_grad():
        m.halt.bias.fill_(bias)
    B, T, D = 3, 64, m.c.max_loops
    idx = torch.randint(0, 256 + 50, (B, T))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:], idx[:, 0] = PAD, ASST  # (the model's own text, as a story's: none of it fed, `fed_once`)
    weight, think = torch.rand(B, T, dtype=torch.double) * (idx != PAD), torch.zeros(B, T, dtype=torch.bool)
    calm, none = torch.ones(B, T, dtype=torch.bool), torch.full((B, D - 1, 2, T), -1)  # (a story's thoughts and places: none)
    forward, got, seen = m.forward, [], []

    def padded(*a, **kw):  # the passes as before: max_loops of them, those after the R that ran copies of the last with nothing run
        h, stop, ran, *more = out = forward(*a, **kw)
        R = len(h)
        seen.append((R, (len(more[-1][0]), more[-1][0].stride(0) if isinstance(more[-1][0], torch.Tensor) else None) if coda else None))
        grow = lambda t: (t + (t[-1],) * (D - R)) if isinstance(t, tuple) else torch.cat((t, t[-1:].expand(D - R, *t.shape[1:])))  # noqa: E731
        out = [grow(h), grow(stop), torch.cat((ran, torch.zeros_like(ran[:1]).expand(D - R, -1, -1)))] + more
        if coda:
            xs, fin = more[-1]
            out[-1] = (fin.expand(D, *fin.shape) if (isinstance(xs, torch.Tensor) and xs.stride(0) == 0) else grow(xs), fin)
        return out
    for f in (forward, padded):
        m.forward = f
        m.zero_grad()
        torch.manual_seed(1)
        loss, stats = m.loss(idx, weight, think, p_seq=0.0, p_think=0.0, regret=4.0, rest=True, calm=calm, calm_cost=0.02, thoughts=none, points=none,
                             fed_rows=torch.zeros(0, 3, dtype=torch.long), point_rows=torch.zeros(0, 3, dtype=torch.long))
        loss.backward()
        got.append((loss.item(), {k: float(v) for k, v in stats.items()}, {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}))
    m.forward = forward
    (R, xs), = seen
    assert R < D and (R == 1) == (bias > 10) and xs == (None if not coda else (1, 0) if R == 1 else (R, xs[1]))
    assert got[0][0] == pytest.approx(got[1][0], rel=1e-12) and got[0][1] == pytest.approx(got[1][1], rel=1e-12, abs=1e-15) and got[0][1]["says"] > 0
    assert got[0][2].keys() == got[1][2].keys()
    for name, grad in got[1][2].items():
        assert torch.allclose(got[0][2][name], grad, atol=1e-12 * max(1.0, grad.abs().max().item())), name
    if bias < 10:
        return
    plain = thoughtful(small(**kw))  # no cap: the passes padded to max_loops
    with torch.no_grad():
        plain.halt.bias.fill_(bias)
        h, stop, ran, *_ = plain(idx, explore=torch.zeros(B, T, dtype=torch.bool), deep=True, spent=[], thoughts=none, cis=rope(0, T, plain.c.hd, "cpu"),
                                 points=none, rest=True, fed=[torch.zeros(0, 2, dtype=torch.long)])
    assert len(h) == len(stop) == len(ran) == D and not ran[-1].any()


@pytest.mark.parametrize("cap", [0, 8])
def test_says_is_asked_at_the_rows_the_loss_looks_at_for_the_numbers_of_every_row_asked(cap):
    """(slm/objectives.py `objective`'s `says`; 20 November, a third review's item B) The `says` gate is asked at the rows the loss
    looks at (`used`, the first slot's rows of `found`, their states gathered with the others'), not at every row of every pass
    with the rows not looked at counted 0: the term and its gradient are those of every row asked, with a cap above max_loops
    (every pass asked) and without one (the last pass not)."""
    import torch.nn.functional as F
    from slm.objectives import targets
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, slots=2, feed=True, point=16, nowhere=True, cap=cap, coda=1, coda_n_head=2,
                         coda_kv_heads=1))
    B, T, D = 3, 64, m.c.max_loops
    points = places(B, D - 1, T, 16)
    idx = torch.randint(0, 256 + 50, (B, T))
    idx[idx >= 256] += VOCAB - 256
    idx[2, 40:] = PAD
    weight, think = torch.rand(B, T, dtype=torch.double) * (idx != PAD), torch.rand(B, T) < 0.3
    thoughts = torch.where(torch.rand(B, D - 1, 2, T) < 0.15, torch.randint(0, 256, (B, D - 1, 2, T)), -1)
    asked = []
    hook = m.says.register_forward_hook(lambda mod, a, out: asked.append(a[0].shape[:-1].numel()))

    def run(says_weight):
        asked.clear()
        m.zero_grad()
        torch.manual_seed(1)
        loss, stats = m.loss(idx, weight, think, p_seq=0.5, thoughts=thoughts, points=points, slot_weight=3.0, point_weight=5.0, says_weight=says_weight, block=50)
        loss.backward()
        return float(stats["says"]), {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}, asked[-1]  # (the objective's call)
    (says, g1, rows), (_, g0, _) = run(1.0), run(0.0)
    hook.remove()
    torch.manual_seed(1)  # the plain computation: the same draws, every row of the passes asked, those the loss does not look at counted 0
    explore, at, given, aim, far = targets(m.c, idx, think, thoughts, points, 0.5, 0.25, 0.0, None, None, None)
    h, stop, ran, *_ = m(idx, explore=explore, deep=True, spent=[], thoughts=given, cis=rope(0, T, m.c.hd, "cpu"), points=aim)
    R = len(h)
    n = R if m.c.top > D else R - 1
    y, w = F.pad(idx[:, 1:], (0, 1), value=PAD), F.pad(weight[:, 1:], (0, 1))
    used = ((ran & (w > 0)) | (explore & (y != PAD)))[:n]
    want = torch.cat(((F.pad(given, (0, 0, 0, 0, 0, 1), value=-1)[:, :n] >= 0).permute(1, 0, 3, 2),
                      (F.pad(aim, (0, 0, 0, 0, 0, 1), value=-1)[:, :n, 0] != -1).transpose(0, 1)[..., None]), -1).double()
    each = F.binary_cross_entropy_with_logits(m.says(h[:n]), want, reduction="none")
    late = each[..., 1:] * want[..., :1]
    each = torch.cat((each[..., :1], 3.0 * late[..., :1], 5.0 * late[..., 1:]), -1).sum(-1)
    plain = (each * used).sum() / used.sum()
    grads = torch.autograd.grad(plain, [p for name, p in m.named_parameters() if name in g1], allow_unused=True)
    assert rows == int(((ran & (w > 0)) | (explore & (y != PAD))).sum()) < R * B * T  # the rows the loss looks at
    assert R == D and says == pytest.approx(plain.item(), rel=1e-12) and plain.item() > 0
    for (name, a), b in zip(((name, g1[name] - g0[name]) for name, p in m.named_parameters() if name in g1), grads):
        assert torch.allclose(a, torch.zeros_like(a) if b is None else b, atol=1e-11 * max(1.0, g1[name].abs().max().item())), name


def test_newton_schulz_of_a_matrix_padded_with_zeros_is_its_own_padded():
    """(train.py --muon-fused; 20 November, a second review's part 2, item 4) `Muon.step` runs every matrix's Newton-Schulz in one
    batch, each padded with zero rows and columns to the largest: a padded matrix gives its own result, its padding exactly zero."""
    import train
    torch.manual_seed(0)
    g = torch.randn(24, 40)
    padded = torch.zeros(1, 32, 56)
    padded[0, :24, :40] = g
    ns = ((3.4445, -4.7750, 2.0315), 5, 1e-7)
    alone, both = train.orthogonal([g[None]], *ns)[0][0], train.orthogonal([padded], *ns)[0][0]
    assert torch.equal(both[24:], torch.zeros_like(both[24:])) and torch.equal(both[:, 40:], torch.zeros_like(both[:, 40:]))
    assert (both[:24, :40].float() - alone.float()).abs().max() <= 1e-2 * alone.float().abs().max()


def test_the_fused_muon_step_runs_newton_schulz_once_for_every_matrix():
    """(train.py --muon-fused; 20 November, a second review's part 2, item 4, and finding 8) `Muon.step` hands Newton-Schulz
    (`orthogonal`) one batch a step: every matrix with a gradient, a tall one transposed, padded with zeros to the largest
    rows and columns; the weights are torch.optim.Muon's to rounding, a matrix with no gradient left as it was."""
    import train
    torch.manual_seed(0)
    shapes = [(32, 48), (64, 32), (16, 16), (48, 96), (40, 24)]  # (as Newton-Schulz takes them: 32x48, 32x64, 16x16, 48x96, 24x40)
    ws = [torch.randn(s) * 0.05 for s in shapes]
    pt, pf = [torch.nn.Parameter(w.clone()) for w in ws], [torch.nn.Parameter(w.clone()) for w in ws]
    kw = dict(lr=2e-3, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    ot, of = torch.optim.Muon(pt, **kw), train.Muon(pf, **kw)
    calls, orth = [], of.orth
    of.orth = lambda stacks, *a: calls.append([s.shape for s in stacks]) or orth(stacks, *a)
    moved = 0.0
    for step in range(6):
        held = pf[1].detach().clone()
        for i, (a, b) in enumerate(zip(pt, pf)):
            g = None if i == 1 and step % 3 == 2 else torch.randn(a.shape)  # (one matrix with no gradient every third step)
            a.grad, b.grad = g, None if g is None else g.clone()
        ot.step()
        of.step()
        assert calls == [[torch.Size((4 if s % 3 == 2 else 5, 48, 96))] for s in range(step + 1)]
        assert step % 3 != 2 or torch.equal(pf[1].detach(), held)
        moved = max(moved, max((a - w).abs().max().item() for a, w in zip(pt, ws)))
    assert max((a - b).abs().max().item() for a, b in zip(pt, pf)) <= 1e-2 * moved


def test_the_fused_muon_step_is_torchs():
    """(train.py --muon-fused; 20 November) `train.Muon` against torch.optim.Muon over 25 steps, with train.py's settings, on
    matrices of several shapes (two of one shape, wide and tall ones), one of which has no gradient on every third step: the same
    weights to rounding (Newton-Schulz in bfloat16, a batch's products against single ones), a matrix with no gradient left
    exactly as it was, and the state saved by either loads in the other."""
    import train
    torch.manual_seed(0)
    shapes = [(32, 48), (32, 48), (64, 32), (16, 16), (48, 96)]
    ws = [torch.randn(s) * 0.05 for s in shapes]
    pt, pf = [torch.nn.Parameter(w.clone()) for w in ws], [torch.nn.Parameter(w.clone()) for w in ws]
    kw = dict(lr=2e-3, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    ot, of = torch.optim.Muon(pt, **kw), train.Muon(pf, **kw)
    moved = 0.0
    for step in range(25):
        for a, b in zip(pt, pf):
            a.grad = None
            b.grad = None
        for i, (a, b) in enumerate(zip(pt, pf)):
            if i == 2 and step % 3 == 2:
                continue  # no gradient: left as it is
            g = torch.randn(a.shape)
            a.grad, b.grad = g.clone(), g.clone()
        held = pf[2].detach().clone()
        ot.step()
        of.step()
        if step % 3 == 2:
            assert torch.equal(pf[2].detach(), held)
        moved = max(moved, max((a - w).abs().max().item() for a, w in zip(pt, ws)))
    worst = max((a - b).abs().max().item() for a, b in zip(pt, pf))
    assert worst <= 1e-2 * moved, (worst, moved)
    for a, b in zip(pt, pf):
        assert torch.equal(ot.state[a]["momentum_buffer"], of.state[b]["momentum_buffer"])
    again = train.Muon([torch.nn.Parameter(w.clone()) for w in ws], **kw)
    again.load_state_dict(ot.state_dict())
    back = torch.optim.Muon([torch.nn.Parameter(w.clone()) for w in ws], **kw)
    back.load_state_dict(of.state_dict())
    for o in (again, back):
        assert all(torch.equal(o.state[p]["momentum_buffer"], ot.state[q]["momentum_buffer"]) for p, q in zip(o.param_groups[0]["params"], pt))


def _same_state(a, b):
    """Two states of `SLM.step` (dicts, lists, tuples of tensors and numbers) equal to the bit."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_state(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def test_a_step_without_logits_leaves_the_state_a_step_with_them_leaves():
    """(slm/model.py `SLM.step`; 20 November, a second review's part 2, item 6) With a coda, a step that wants no logits
    (head=False: a prompt fed) files the last coda block's keys|values alone, without its queries, attention and MLP: the
    window and everything else in the state are those of a step that wants them, to the bit, with one coda block and two,
    over tokens that run passes past `max_loops`; the logits of the steps after are the same."""
    for coda in (1, 2):
        torch.manual_seed(0)
        m = SLM(Config(d=48, n_head=4, kv_heads=2, mlp=96, chunk=16, dk=32, dv=16, slots=2, feed=True, point=16, ahead=True, nowhere=True,
                       expand=256, active=8, words=50, in_proj=True, coda=coda, max_loops=4, cap=12)).double().eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim >= 1:
                    torch.nn.init.normal_(p, std=0.3 if p.ndim == 1 else 0.6 / p.shape[-1] ** 0.5)
            m.halt.bias.sub_(0.2)  # (some tokens go on past max_loops: `st["deep"]`)
            m.says.bias[0] += 50
        idx = torch.randint(0, 250, (5, 48), generator=torch.Generator().manual_seed(1))
        quiet, loud = m.init_state(5, "cpu"), m.init_state(5, "cpu")
        deep, logits = False, 0
        for t in range(idx.shape[1]):
            fed = t < 40 and t % 4 != 3  # (a prompt, with a token now and then that wants logits)
            got, want = m.step(idx[:, t], quiet, head=not fed), m.step(idx[:, t], loud)
            assert (got is None) if fed else torch.equal(got, want)
            logits += not fed
            deep = deep or bool(loud.get("deep"))
            assert _same_state(quiet, loud), (coda, t)
        assert deep and logits > 15 and len(quiet["kv"]) == len(m.pre) + len(m.loop) + coda


def test_where_the_next_token_is_given_is_worked_out_with_no_copy_to_the_card(monkeypatch):
    """(slm/model.py `fed_next`, `given_now`; 20 November, a second review's finding 6) The tokens that open or close a turn's
    part or a result are found by comparisons, not `torch.isin` of a tensor made of them a call (a copy to the card each):
    the same as `torch.isin`, over whole sequences (`fed_next`) and a token a call (`given_now`)."""
    import slm.model as sm
    torch.manual_seed(0)
    marks = torch.tensor(sorted({*sm._TURN, *sm._RESULT, PAD}))
    idx = torch.where(torch.rand(6, 300) < 0.3, marks[torch.randint(0, len(marks), (6, 300))], torch.randint(0, 256, (6, 300)))
    with monkeypatch.context() as mp:
        mp.setattr(sm, "_isin", lambda tok, these: torch.isin(tok, torch.tensor(these)))
        want = sm.fed_next(idx)
    st = {}

    def no_tensors(*a, **kw):
        raise AssertionError("a tensor made from numbers")
    monkeypatch.setattr(torch, "tensor", no_tensors)
    got = sm.fed_next(idx)
    now = torch.stack([sm.given_now(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert torch.equal(got, want) and torch.equal(now, want) and want.any() and not want.all()


def test_the_pointers_matrices_get_no_gradient_where_nothing_is_pointed_at():
    """(Muon's spot, aim, after; 20 November, a review's part 1, item 1) After the backward of a batch without places (a batch of
    stories) and of one with them, no weight Muon trains has a gradient that is zero and not None: the pointer's three get none
    where nothing was pointed at (AdamW's weights of the pointer the zero, as before), real ones where something was."""
    import train
    from slm.tok import ASST, USER
    torch.manual_seed(0)
    m = thoughtful(small(expand=256, active=8, words=50, in_proj=True, small_emb=True, dw=16, id_dim=8, slots=2, feed=True, point=16, ahead=True,
                         nowhere=True, after_spot=True, no_m=True, n_pre=2, coda=1, fed_once=True, mem_gate=True))
    muon = [(name, p) for name, p in m.named_parameters() if train.MUON.fullmatch(name)]
    pointer = {"spot.weight", "aim.weight", "after.weight"}
    idx = torch.randint(0, 256 + 50, (3, 64))
    idx[idx >= 256] += VOCAB - 256
    idx[:, 0], idx[:, 9] = USER, ASST
    weight = torch.rand(3, 64, dtype=torch.double) * (idx != PAD)
    none = torch.zeros(0, 3, dtype=torch.long)
    story = dict(think=torch.zeros(3, 64, dtype=torch.bool), p_seq=0.0, rest=True, calm=torch.ones(3, 64, dtype=torch.bool), fed_rows=none, point_rows=none)
    task = dict(think=torch.rand(3, 64) < 0.5, p_seq=0.5, thoughts=torch.where(torch.rand(3, m.c.max_loops - 1, 2, 64) < 0.15, torch.randint(0, 256, (3, m.c.max_loops - 1, 2, 64)), -1),
                points=places(3, m.c.max_loops - 1, 64, 16))
    for kind, batch in (("story", story), ("task", task)):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        loss, _ = m.loss(idx, weight, regret=4.0, calm_cost=0.02, read_cost=1e-3, **batch)
        loss.backward()
        for name, p in muon:
            assert p.grad is None or p.grad.any(), (kind, name)
            assert (p.grad is None) == (kind == "story" and name in pointer), (kind, name)
        adamw = [getattr(m, n) for n in ("none", "aim_gain", "spot_gain", "aim_scale") if hasattr(m, n)]
        assert adamw and all(p.grad is not None and bool(p.grad.any()) == (kind == "task") for p in adamw), kind


@pytest.mark.parametrize("no_m, coda, one_back", [(True, 1, True), (False, 0, False)])
def test_the_thin_passes_read_for_their_running_tokens_what_the_pass_over_everything_reads(no_m, coda, one_back, monkeypatch):
    """(slm/model.py `_thin_go`, `_thin_read`, `_thin_query`, `_read_gate_parts(h=...)`, slm/memory.py `Overlay.nearby_at`; 20
    November, a second review's part 2, item 2, and finding 8; the third review's item A) With `thin_fed` a training batch of
    tasks reads the memory at its later passes for the running tokens alone (more than 64 of them: not `alone_fed`'s rows):
    their overlays, the sets loaded in their chunk (`Loaded.pairs`, read in `_thin_read`), their chunk's own writes
    (`nearby_at`), the read gate from the norm `_thin_query` made; their norm and stop logit alone after it.
    In 64 bits, with M and without (the overlays read with one backward, `one_back`, and not), the chunk's writes by key, as a table and not read, the sets loaded (`Loaded`), dense
    (`forward`'s sets) and none: the loss, the statistics and every gradient (the dense sets' among them) are those of the
    pass over every token."""
    from slm.tok import ASST, USER
    calls, inside = Counter(), [0]

    def spy(cls, name):
        f = getattr(cls, name)

        def counted(self, *a, **kw):
            calls[name] += 1 if name == "_thin_go" else inside[0]  # (the others: their calls inside `_thin_go`)
            if name == "_read_gate_parts":
                calls["gate with h"] += inside[0] and (a[2] if len(a) > 2 else kw.get("h")) is not None
            if name == "_thin_read":
                calls["loaded pairs"] += a[13] is not None  # (pk: the rows that read a loaded set)
            inside[0] += name == "_thin_go"
            try:
                return f(self, *a, **kw)
            finally:
                inside[0] -= name == "_thin_go"
        monkeypatch.setattr(cls, name, counted)
    for cls, name in ((SLM, "_thin_go"), (SLM, "_thin_read"), (Overlay, "nearby_at"), (SLM, "_read_gate_parts")):
        spy(cls, name)
    B, T = 4, 64
    idx = torch.randint(10, 50, (B, T), generator=torch.Generator().manual_seed(0))
    idx[:, 0], idx[:, 1] = USER, ASST  # (every token after the prompt is the model's own: about 250 run on)
    weight, think = torch.rand(B, T, dtype=torch.double), torch.ones(B, T, dtype=torch.bool)
    sheets, load_at = torch.randint(10, 50, (B, 2, 16)), torch.tensor([[3, 18], [3, 40], [20, -1], [-1, -1]])
    for near in ("fast", "table", None):
        torch.manual_seed(0)
        m = SLM(Config(d=32, n_head=4, mlp=64, n_pre=1, max_loops=4, chunk=16, dk=24, dv=16, expand=64, active=8, fed_once=True, no_m=no_m,
                       near=near is not None, mem_gate=True, coda=coda)).double()
        m.mem.fast_near, m.mem.one_back, m.alone_fed = near == "fast", one_back, 0.0
        with torch.no_grad():
            m.halt.weight.normal_(0, 0.5), m.halt.bias.fill_(-0.5)
            m.reads.weight.normal_(0, 0.5), m.reads.bias.fill_(0.2)
            if m.mem.slow:
                m.mem.M.normal_(std=0.1)
        for sets in ("loaded", "dense", None):
            dense = torch.randn(B, 2, 64, 16, dtype=torch.double)
            got = []
            for thin in (True, False):
                m.thin_fed, d = thin, dense.clone().requires_grad_()
                m.zero_grad()
                calls.clear()
                torch.manual_seed(1)
                if sets == "dense":
                    out = m(idx, explore=torch.rand(B, T) < 0.5, deep=True, sets=d, load_at=load_at)
                    loss, stats = out[0].square().mean() + out[1].square().mean(), {}
                else:
                    loss, stats = m.loss(idx, weight, think, *((sheets, load_at) if sets else (None, None)), 0.5, p_think=0.25, read_cost=1e-3)
                loss.backward()
                grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
                got.append((loss.item(), {k: float(v) for k, v in stats.items()}, {**grads, **({"sets": d.grad} if sets == "dense" else {})}))
                case = (near, sets, thin)
                assert (calls["_thin_go"] > 0) == thin and calls["gate with h"] == calls["_read_gate_parts"] == calls["_thin_read"] == calls["_thin_go"], (case, calls)
                assert calls["nearby_at"] == (calls["_thin_go"] if near else 0), (case, calls)
                assert (calls["loaded pairs"] > 0) == (thin and sets == "loaded"), (case, calls)
            (x, s, g), (x1, s1, g1) = got[1], got[0]
            assert x1 == pytest.approx(x, abs=1e-12) and s1.keys() == s.keys() and g1.keys() == g.keys(), (near, sets)
            assert all(s1[k] == pytest.approx(v, abs=1e-12) for k, v in s.items()), (near, sets)
            assert all(torch.allclose(g1[k], v, atol=1e-11 * max(1.0, v.abs().max().item())) for k, v in g.items()), (near, sets)


def test_the_thin_passes_compiled_give_the_pass_over_everything(monkeypatch):
    """(slm/model.py `_thin_go`, `quick_thin_step`, `quick_thin_read`, `_two_up`; 20 November, the third review's item A, and a
    review of that round's patches, part 2) Compiled as training compiles them (open sizes; traced here, each graph counted), a
    pass after the first with `thin_fed` is one graph without a read inside a chunk (`_thin_step`: the blocks, the query, the
    read, the norm and the stop of the running tokens) and two with one (`thin_pass`, then `_thin_read` after `nearby_at`),
    with no break, one graph each for the batches of any number of running tokens (with sets read and without), one sheet
    loaded and one token reading it among them (`_two_up`: no size of 1); the loss, the statistics and every gradient are those
    of the pass over every token."""
    from slm.tok import ASST, USER
    B, T = 4, 64
    idx = torch.randint(10, 50, (B, T), generator=torch.Generator().manual_seed(0))
    idx[:, 0], idx[:, 1] = USER, ASST
    weight, think = torch.rand(B, T, dtype=torch.double), torch.ones(B, T, dtype=torch.bool)
    sheets, load_at = torch.randint(10, 50, (B, 2, 16)), torch.tensor([[3, 18], [3, 40], [20, -1], [-1, -1]])
    one = torch.tensor([[15, -1], [-1, -1], [-1, -1], [-1, -1]])  # one sheet, read by the token at its chunk's last place alone: one pair
    lone = torch.tensor([[3, -1], [-1, -1], [-1, -1], [-1, -1]])  # one sheet, read by the tokens of its chunk after place 3
    padded, two_up = [], SLM._two_up
    monkeypatch.setattr(SLM, "_two_up", staticmethod(lambda compact, pk, pl: padded.append((len(compact), len(pk))) or two_up(compact, pk, pl)))
    for near in (False, True):
        torch.manual_seed(0)
        m = SLM(Config(d=32, n_head=4, mlp=64, n_pre=1, max_loops=4, chunk=16, dk=24, dv=16, expand=64, active=8, fed_once=True,
                       near=near, mem_gate=True)).double()
        m.mem.fast_near, m.alone_fed, m.thin_mlp = True, 0.0, True
        with torch.no_grad():
            m.halt.weight.normal_(0, 0.5), m.halt.bias.fill_(-0.5)
            m.reads.weight.normal_(0, 0.5), m.reads.bias.fill_(0.2)
        graphs = Counter()

        def count(name):
            def backend(gm, example):
                graphs[name] += 1
                return gm.forward
            return backend
        torch._dynamo.reset()
        quick = {name: torch.compile(getattr(m, f), backend=count(name), dynamic=True, fullgraph=True)
                 for name, f in (("quick_thin", "thin_pass"), ("quick_thin_read", "_thin_read"), ("quick_thin_step", "_thin_step"))}
        padded.clear()
        for seed, sets in ((1, load_at), (2, load_at), (3, None), (4, one), (5, lone)):  # (the second batch: other tokens running)
            got = []
            for slim in (True, False):
                m.thin_fed = slim
                for name, f in quick.items():
                    setattr(m, name, f)
                m.zero_grad()
                torch.manual_seed(seed)
                loss, stats = m.loss(idx, weight, think, *((sheets, sets) if sets is not None else (None, None)), 0.5, p_think=0.25, read_cost=1e-3)
                loss.backward()
                got.append((loss.item(), {k: float(v) for k, v in stats.items()}, {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}))
            (x, s, g), (x1, s1, g1) = got[1], got[0]
            assert x1 == pytest.approx(x, abs=1e-12) and s1.keys() == s.keys() and g1.keys() == g.keys(), (near, seed)
            assert all(s1[k] == pytest.approx(v, abs=1e-12) for k, v in s.items()), (near, seed)
            assert all(torch.allclose(g1[k], v, atol=1e-11 * max(1.0, v.abs().max().item())) for k, v in g.items()), (near, seed)
        torch._dynamo.reset()
        assert graphs == (Counter(quick_thin=1, quick_thin_read=2) if near else Counter(quick_thin_step=2)), (near, graphs)  # (the read: a graph with sets read, one without)
        assert (1, 1) in padded and any(L == 1 and P > 1 for L, P in padded), (near, padded)  # (one sheet and one pair; one sheet and many)


def test_a_second_stage_carries_the_optimizer_where_it_fits():
    """(train.py --carry-optim, the default; 20 November, a review's part 1, item 2) The state of AdamW and Muon as train.py
    builds them, saved after two steps, fits the second stage's optimizers and loads equal to what was saved (this run's
    settings kept); a state of AdamW alone, of other groups or of other shapes does not fit, and says why."""
    import train
    torch.manual_seed(0)

    def build(model, wd=0.05):
        hidden = [p for name, p in model.named_parameters() if train.MUON.fullmatch(name)]
        decay = [p for name, p in model.named_parameters() if p.ndim >= 2 and name != "vocab" and not train.MUON.fullmatch(name)]
        rest = [p for name, p in model.named_parameters() if p.ndim < 2 or name == "vocab"]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}], lr=2e-3, betas=(0.9, 0.95))
        return train.Both(opt, train.Muon(hidden, lr=2e-3, weight_decay=wd, adjust_lr_fn="match_rms_adamw"))
    kw = dict(words=50, in_proj=True, small_emb=True, dw=16, id_dim=8, slots=2, feed=True, point=16, after_spot=True, no_m=True, n_pre=2, coda=1)
    first = SLM(small(**kw))
    opt = build(first)
    for _ in range(2):
        for p in first.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
    saved = opt.state_dict()
    again = build(SLM(small(**kw)), wd=0.1)
    assert train.fits(again, saved) is None
    train.carry(again, saved)
    old = [p for g in opt.param_groups for p in g["params"]]
    new = [p for g in again.param_groups for p in g["params"]]
    states = lambda o, ps: [o.opts[0].state[p] if p in o.opts[0].state else o.opts[1].state[p] for p in ps]
    for a, b in zip(states(opt, old), states(again, new), strict=True):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert [g["weight_decay"] for g in again.param_groups] == [0.1, 0.0, 0.1]  # this run's settings
    assert "AdamW's state alone" in train.fits(build(SLM(small(**kw))), saved[0])
    assert "groups of" in train.fits(build(SLM(small(**dict(kw, coda=0)))), saved)
    assert "of shape" in train.fits(build(SLM(small(**dict(kw, kv_heads=2)))), saved)


def test_the_first_write_into_zeros_and_the_plan_laid_out_alike():
    """(20 November, a second review's part 1, item 1) `Overlay.write_first`, a chunk's write into an overlay of zeros, which
    it does not read, gives what `write` and `write_gathered` give there, to the bit, with the same gradients; `plan` lays
    every chunk's slice out alike, contiguous with the same strides whatever the number of chunks (training's compiled
    write, `quick_write`, then has one graph for them), and without M (`slow`) takes nothing from it (None)."""
    import torch.nn.functional as F
    torch.manual_seed(5)
    m = lively(small(expand=256, active=8, words=50, in_proj=True, no_m=True, small_emb=True))
    mem = m.mem
    B, n, C = 3, 4, 16
    q = F.normalize(torch.randn(B, n, C, 32, dtype=torch.double), dim=-1)
    z = mem.code(q)
    v = torch.randn(B, n, C, 16, dtype=torch.double, requires_grad=True)
    g = torch.rand(B, n, C, 1, dtype=torch.double, requires_grad=True)
    plans, fewer = mem.plan(q, z, v, g), mem.plan(q[:, :2], mem.each(z, lambda t: t[:, :2]), v[:, :2], g[:, :2])
    assert len(plans) == n and all(p[2] is None for p in plans)
    for k in (0, 1, 3, 4):  # rows, the codes' weights, the values, the step sizes: each a tensor of its own (not a view, at no offset)
        assert all(p[k].is_contiguous() and p[k].stride() == plans[0][k].stride() == fewer[0][k].stride() for p in plans)
        assert all(p[k]._base is None and p[k].storage_offset() == 0 for p in plans + fewer)
    assert all(torch.equal(p[k], t[:, s]) for s, p in enumerate(plans) for k, t in ((1, z[1]), (3, v)))
    zero = torch.zeros(B, 256, 16, dtype=torch.double)
    outs = []
    for write in (mem.write, mem.write_gathered, mem.write_first):
        got = write(zero, *plans[0])
        outs.append((got, torch.autograd.grad(got.pow(2).sum(), (v, g), retain_graph=True)))
    for got, grads in outs[1:]:
        assert torch.equal(got, outs[0][0]) and all(torch.equal(a, b) for a, b in zip(grads, outs[0][1]))
    assert float(outs[0][0].detach().abs().sum()) > 0 and float(outs[0][1][1].abs().sum()) > 0
    assert outs[2][0]._base is None  # `write_first` gives no view, as the compiled write's next call takes its own result


def test_the_plan_copied_out_at_once_is_the_plan_cloned_a_chunk_at_a_time():
    """(20 November: a third review of the speed, item E) `Overlay.plan` copies its chunks out with `_Lay` (two copies a tensor
    whatever the number of chunks) in place of a `clone` a chunk: the same tensors (values, dtypes, shapes, strides, each of its
    own at no offset), with M (`slow`) and without, a batch of one and more, one chunk and more; through the chunk writes the
    gradients into q, the codes' weights, v and g are those of the clones to the bit, and laid out alike, with the last chunk
    written and not (training's: a review of that round's patches, part 4)."""
    import torch.nn.functional as F
    cloned = lambda t: [x.clone(memory_format=torch.contiguous_format) for x in t.unbind(1)]
    for no_m in (False, True):
        torch.manual_seed(7)
        mem = lively(small(expand=256, active=8, words=50, in_proj=True, no_m=no_m, small_emb=True)).mem
        for B, n in ((3, 4), (1, 3), (2, 1)):
            q = F.normalize(torch.randn(B, n, 16, 32, dtype=torch.double), dim=-1).requires_grad_()
            idx, val = mem.code(q)
            v = torch.randn(B, n, 16, 16, dtype=torch.double, requires_grad=True)
            g = torch.rand(B, n, 16, 1, dtype=torch.double, requires_grad=True)
            got = mem.plan(q, (idx, val), v, g)
            # as `plan` made them until then: the same sums, each chunk's slices cloned
            crowd = mem.crowding(idx.flatten(0, 1), val.flatten(0, 1), g.flatten(0, 1))
            scale = (2 * torch.sigmoid(mem.eta) * g.flatten(0, 1) / crowd).unflatten(0, (B, n))
            rows = idx + torch.arange(B).view(B, 1, 1, 1) * len(mem.R)
            want = list(zip(*map(cloned, (rows, val)), cloned(q @ mem.M.T) if mem.slow else (None,) * n, *map(cloned, (v, scale))))
            assert len(got) == len(want) == n
            for p, w in zip(got, want):
                for a, b in zip(p, w):
                    assert (a is None) == (b is None)
                    if a is not None:
                        assert torch.equal(a, b) and a.dtype == b.dtype and a.stride() == b.stride() and a._base is None and a.storage_offset() == 0
            for upto in {n, n - 1} - {0}:  # (training writes no last chunk, `SLM.forward`: its slices get no gradient, zeros as unbind's)
                outs = []
                for plan in (got, want):
                    dM = torch.zeros(B, 256, 16, dtype=torch.double)
                    for s in range(upto):
                        dM = (mem.write_first if s == 0 else mem.write_gathered)(dM, *plan[s])
                    outs.append((dM, torch.autograd.grad(dM.pow(2).sum(), (q, val, v, g), retain_graph=True)))
                assert torch.equal(outs[0][0], outs[1][0]) and float(outs[0][0].detach().abs().sum()) > 0
                for a, b in zip(outs[0][1], outs[1][1]):
                    assert torch.equal(a, b) and a.stride() == b.stride(), (no_m, B, n, upto)
                assert float(outs[0][1][0].abs().sum()) > 0 and float(outs[0][1][2].abs().sum()) > 0
                assert upto == n or not outs[0][1][2][:, n - 1].any(), (no_m, B, n)  # (the last chunk's values: no gradient)


def test_the_read_and_write_gates_take_their_sigmoid_in_32_bits():
    """(20 November, a second review's part 1, item 3) Under 16-bit autocast the read gate's probability (`_read_gate_parts`,
    E2) and the write gate (`Overlay.record`) are taken in 32 bits, as `halt` and `says` take theirs: in bfloat16 a logit of
    6.5 is a probability of exactly 1, with no gradient, and the read cost would stop pushing on it."""
    m = SLM(small(expand=256, active=8, no_m=True, mem_gate=True))
    with torch.no_grad():
        for lin in (m.reads, m.mem.gate):
            lin.weight.zero_()
            lin.bias.fill_(6.5)
    m.mem.half = True  # (train.py in bf16: the memory's work under autocast)
    y = torch.randn(2, 16, 48)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert m.reads(y).dtype == torch.bfloat16  # (what the gates' logits are under autocast)
        gate, counts = m._read_gate_parts(y)
        _, wg = m.mem.record(y, torch.ones(2, 16, dtype=torch.bool))
    plain = counts.detach()
    assert counts.dtype == wg.dtype == torch.float32 and (wg < 1).all() and 0.99 < float(plain[0] / plain[2]) < 1
    assert float(torch.autograd.grad(counts[0], m.reads.bias)[0]) > 0 and float(torch.autograd.grad(wg.sum(), m.mem.gate.bias)[0]) > 0


def test_a_far_token_is_held_where_its_gate_stops_it_in_a_later_pass():
    """(20 November, a second review's part 1, a note) `_coda_held` with the passes after the first R (`late`, `beyond`'s): a
    token with a longer chain that did not stop in the first R passes is held at the first later pass at which its gate said
    stop (`onward`'s stop: `step` ends it there, and the coda reads that state), not at its final state. One whose gate says
    stop only at its last pass (its final state), one that stopped in the first R, and every other token are held as before."""
    torch.manual_seed(0)
    m = SLM(small())
    R, T, d, S = 3, 6, 4, 4
    xs, fin = torch.randn(R, 1, T, d), torch.randn(1, T, d)
    stop, ran = torch.full((R, 1, T), -5.0), torch.ones(R, 1, T, dtype=torch.bool)
    stop[1, 0, 0] = 5.0  # token 0 (not far) stops at pass 1
    stop[2, 0, 4] = 5.0  # far token 4 stopped in the first R passes
    b, t = torch.zeros(3, dtype=torch.long), torch.tensor([2, 3, 4])  # the far tokens
    lstop, lran, lx = torch.full((S, 3), -5.0), torch.ones(S, 3, dtype=torch.bool), torch.randn(S, 3, d)
    lran[3] = False      # each ran three later passes
    lstop[1, 0] = 5.0    # far token 2: stop at its second later pass, before its last
    lstop[2, 1] = 5.0    # far token 3: at its last alone
    lstop[3, 1] = 5.0    # (a pass it did not run)
    lstop[0, 2] = 5.0    # far token 4: it had stopped before
    old = m._coda_held(xs, fin, stop, ran)
    new = m._coda_held(xs, fin, stop, ran, late=(b, t, lstop, lran, lx))
    assert torch.equal(old[0, 0], xs[1, 0, 0]) and torch.equal(old[0, 2], fin[0, 2]) and torch.equal(old[0, 4], xs[2, 0, 4])
    expect = old.clone()
    expect[0, 2] = lx[1, 0]
    assert torch.equal(new, expect)


def test_a_fine_tune_carried_on_stays_a_fine_tune(tmp_path):
    """(train.py, 20 November, a second review's part 1, item 4) A run carried on with --start-step from a fine-tune's
    checkpoint is a fine-tune still (`fine_tune`: model.pt's "tune", which train.py saves): its rate falls over the same
    share, p_seq has no curriculum and the second stage is not begun again. A first stage's checkpoint, or one saved before
    the flag, carries on as a first stage, as before; a run from a checkpoint without --start-step is a fine-tune."""
    import train
    m, p = SLM(small()), str(tmp_path / "model.pt")
    save(m, tmp_path, step=3, tune=True)
    assert train.fine_tune(p, 0) and train.fine_tune(p, 3)
    save(m, tmp_path, step=3, tune=False)
    assert train.fine_tune(p, 0) and not train.fine_tune(p, 3)
    save(m, tmp_path, step=3)
    assert not train.fine_tune(p, 3) and not train.fine_tune(None, 0)
    assert train.stages(p, 3, 26, 14) == (False, False, 4)  # (a first stage carried on: the schedule's fall, 2/13 of the steps)
    save(m, tmp_path, step=3, tune=True)
    assert train.stages(p, 3, 10, 5) == (True, True, 2)  # (a fine-tune carried on: its last 20%, the second stage from its start)


def test_the_schedule_of_d164():
    """(train.py, 21 November: D164, D165) The second stage after step 14,000 of 26,000 (--reach-from's 7/13); p_seq's
    curriculum laid over the first stage: 1 to step 5,600, in a line to 0.5 at 9,800 (until then over all the steps, so a first
    stage stopped at 12,000 of 36,000 never left 1); the rate flat to step 22,000, then in a line to 0.05 of it at 26,000."""
    import train
    assert round(7 / 13 * 26000) == 14000 and train.stages(None, 0, 26000, 14000) == (False, False, 4000)
    assert train.stages(None, 14000, 26000, 14000)[1] is False and train.stages(None, 14001, 26000, 14000)[1] is True
    assert [train.wsd(s, 26000, 4000) for s in (1, 22000, 22001, 24000, 26000)] == pytest.approx([1, 1, 1 - 0.95 / 4000, 0.525, 0.05])
    assert [train.curriculum(s, 14000, 0.5) for s in (1, 5600, 7700, 9800, 14000, 20000)] == pytest.approx([1, 1, 0.75, 0.5, 0.5, 0.5])
    assert train.curriculum(12000, 36000 // 2, 0.5) == pytest.approx(5 / 9)  # (the old one-run layout, its stage of 18,000: ramping)


def test_batches_are_drawn_by_their_steps(monkeypatch):
    """(slm/data.py `Batches`, 21 November, D165: "the random scattering of the data is upset by the resume") A batch is drawn
    by the seed and its step: a stream that starts after step S gives the batches a stream from the start gives from S + 1,
    whatever the number of workers (worker w of W makes steps start + 1 + w, + W, ...), and says its step; the second stage's
    reach begins with the batch after its step; with `every`, a batch waits for the mix of the evaluation before its step."""
    from types import SimpleNamespace
    import slm.data as D
    import slm.tasks as T
    from slm.data import Batches
    monkeypatch.setattr(T, "REACH", T.REACH)  # (a stream in this process sets the two as it draws)
    monkeypatch.setattr(T, "FIT", T.FIT)
    first_reach, first_fit = T.REACH, T.FIT
    same = lambda x, y: len(x) == len(y) and all(torch.equal(u, v) for u, v in zip(x, y))
    first = iter(Batches(5, 1024, [512], 128, WORDS))
    whole = [next(first) for _ in range(6)]  # the steps 1-6
    assert not same(whole[0], whole[1])
    later = iter(Batches(5, 1024, [512], 128, WORDS, start=3))
    assert same(next(later), whole[3]) and same(next(later), whole[4])
    told = iter(Batches(5, 1024, [512], 128, WORDS, scan=lambda *b: {}, start=2))
    assert [next(told)[3]["step"] for _ in range(3)] == [3, 4, 5]
    monkeypatch.setattr(D, "get_worker_info", lambda: SimpleNamespace(id=1, num_workers=2))
    odd = iter(Batches(5, 1024, [512], 128, WORDS))  # the second of two workers: the steps 2, 4, 6
    assert all(same(next(odd), whole[k]) for k in (1, 3, 5))
    monkeypatch.setattr(D, "get_worker_info", lambda: None)
    staged = Batches(5, 1024, [512], 128, WORDS)
    staged.stage2 = (2, 24)
    reach, s = [], iter(staged)
    for _ in range(3):
        next(s)
        reach.append(T.REACH)
    assert reach == [int(staged.reach)] * 2 + [24]
    T.REACH, T.FIT = first_reach, first_fit  # (as train.py has them before a loader starts: a Batches made now reads them)
    waits = Batches(5, 1024, [512], 128, WORDS, start=2)
    waits.every = 2
    s = iter(waits)
    next(s), next(s)  # the steps 3 and 4: the mix of step 2's evaluation, which the run starts with
    with pytest.raises(AssertionError, match="step 5 needs the mix of step 4"):
        next(s)  # (in a worker it waits for the trainer to set it; with no worker there is nobody to)
    waits.mix_at.fill_(4)
    s = iter(waits)
    assert same(next(s), whole[2]) and same(next(s), whole[3])  # (the steps 3 and 4 again; step 5 may now be drawn too)
    next(s)


def test_mix_fits_checks_shape_base_weights_and_adapt_by():
    """(train.py `mix_fits`, 21 November) Resuming with --start-step carries saved mix and errors only when the task list,
    base weights (--boost) and --adapt-by match; older optim.pt files without `base_mix` / `adapt_by` still pass."""
    import train
    base = torch.ones(4, dtype=torch.float64)
    saved = {"mix": base * 2, "base_mix": base.clone(), "adapt_by": "chains"}
    assert train.mix_fits(saved, base, "chains") is None
    assert train.mix_fits({"mix": base * 2}, base, "answers") is None  # older optim.pt without the two keys
    assert "4 tasks" in train.mix_fits(saved, torch.ones(5, dtype=torch.float64), "chains")
    assert "--boost" in train.mix_fits(saved, torch.tensor([2., 1., 1., 1.], dtype=torch.float64), "chains")
    assert "--adapt-by changed" in train.mix_fits(saved, base, "answers")


def test_a_run_scores_each_source_s_held_out_text(tmp_path, monkeypatch, capsys):
    """(train.py --held, 21 November, D167 / D168) A run on a corpus with a `-held.json` beside it scores each source's
    held-out file at every evaluation, each laid out as its `how` says (`slm.stories.Corpus(path, how)`). Until this test the
    held-out code reached main without the Corpus that takes a `how`, and a run with a held-out list stopped at its start."""
    import json
    import slm.tasks as T
    import train
    monkeypatch.setattr(T, "REACH", T.REACH)
    monkeypatch.setattr(T, "FIT", T.FIT)
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=WORDS, real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train, "fixed_stories", lambda corpus, n, *a, real=train.fixed_stories: real(corpus, min(n, 2), *a))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    story, talk = "Once upon a time there was a dog.\nThe dog had a ball.", "Mom: Hi.\nChild: Hello!\nMom: Look.\nChild: A bird!"
    (tmp_path / "mix-train.txt").write_text("".join(f"{t}\n<|endoftext|>\n" for t in [story, talk] * 20))
    (tmp_path / "mix-valid.txt").write_text("".join(f"{story}\n<|endoftext|>\n" for _ in range(8)))
    (tmp_path / "talk.txt").write_text("".join(f"{talk}\n<|endoftext|>\n" for _ in range(8)))
    (tmp_path / "mix-held.json").write_text(json.dumps({"talk": {"file": "talk.txt", "how": "talk"}}))
    train.main(["--out", str(tmp_path / "r"), "--steps", "2", "--eval-every", "2", "--batch-tokens", "512", "--lens", "256",
                "--workers", "1", "--stories", str(tmp_path / "mix-train.txt"), "--p-story", "1", "--words", "", "--no-compile",
                "--seed", "0", "--held-rows", "2"])
    out = capsys.readouterr().out
    assert "held-out text of 1 sources, 2 rows each" in out and "eval held-out bits/character: talk " in out


def test_resume_edge_cases(tmp_path, monkeypatch, capsys):
    """(train.py, 21 November) Tightened --start-step resume: (1) start_step >= last exits cleanly without running an extra
    step; (2) resuming at start_step == second_at skips building dead Stage-1 held_out; (3) switching --adapt-by on resume
    recomputes the mix and errors under the new criterion; (4) an exception mid-loop still releases worker `mix_at`."""
    import slm.data as D
    import slm.tasks as T
    import train
    monkeypatch.setattr(T, "REACH", T.REACH)
    monkeypatch.setattr(T, "FIT", T.FIT)
    monkeypatch.setattr(T, "SPLIT", T.SPLIT)
    calls = []
    real_convs = D.fixed_convs
    def tiny_convs(n, max_len, chunk, seed="eval", tok=WORDS):
        calls.append((seed, T.REACH, T.SPLIT))
        return real_convs(min(n, 2), max_len, chunk, seed, tok)
    monkeypatch.setattr(train, "fixed_convs", tiny_convs)
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    base_args = ["--steps", "4", "--second-at", "2", "--fall", "1", "--eval-every", "2", "--batch-tokens", "512",
                 "--lens", "256", "--workers", "1", "--stories", "", "--words", "", "--no-compile", "--seed", "0"]
    run1 = tmp_path / "r1"
    train.main(["--out", str(run1), "--stop-at", "2", *base_args])
    opt1 = torch.load(run1 / "optim.pt", map_location="cpu", weights_only=False)
    assert opt1["step"] == 2 and opt1["adapt_by"] == "chains" and "base_mix" in opt1

    # (1) start_step >= last: returns immediately without touching checkpoints or building eval sets
    calls.clear()
    train.main(["--out", str(run1), "--resume", str(run1 / "model.pt"), "--start-step", "2", "--stop-at", "2", *base_args])
    assert not calls and "nothing to do" in capsys.readouterr().out
    assert torch.load(run1 / "optim.pt", map_location="cpu", weights_only=False)["step"] == 2
    nexts = []  # ... and a run chained after it (--then) still goes, from its own --resume
    monkeypatch.setattr(train, "then", lambda a, carried: nexts.append((a.then, carried)))
    train.main(["--out", str(run1), "--resume", str(run1 / "model.pt"), "--start-step", "2", "--stop-at", "2", "--then", "NEXT", *base_args])
    assert nexts == [("NEXT", None)] and not calls

    # (2) start_step == second_at: skips Stage-1 held_out (builds only Stage-2 held_long, REACH=24), carries exact mix
    calls.clear()
    run2 = tmp_path / "r2"
    train.main(["--out", str(run2), "--resume", str(run1 / "model.pt"), "--start-step", "2", "--stop-at", "3", *base_args])
    assert calls == [("eval", 24, "train")]  # no Stage-1 REACH=7 held_out built
    assert "the batches, mix and random draws" in capsys.readouterr().out

    # (3) switching --adapt-by chains -> answers on resume recomputes mix under answers instead of restoring chains mix
    run3 = tmp_path / "r3"
    seen_chains = []
    real_tf = train.teacher_forced
    def spy_tf(*a, **kw):
        seen_chains.append(kw.get("chains"))
        return real_tf(*a, **kw)
    monkeypatch.setattr(train, "teacher_forced", spy_tf)
    train.main(["--out", str(run3), "--resume", str(run1 / "model.pt"), "--start-step", "2", "--stop-at", "3",
                "--adapt-by", "answers", *base_args])
    out3 = capsys.readouterr().out
    assert seen_chains == [False] and "task mix recomputed: --adapt-by changed (chains -> answers)" in out3
    assert torch.load(run3 / "optim.pt", map_location="cpu", weights_only=False)["adapt_by"] == "answers"
    monkeypatch.setattr(train, "teacher_forced", real_tf)

    # (4) exception inside the loop still releases data.mix_at via finally so workers never hang
    held_data = []
    real_loader = train.loader
    def spy_loader(*a, **kw):
        ld = real_loader(*a, **kw)
        held_data.append(ld.dataset)
        return ld
    monkeypatch.setattr(train, "loader", spy_loader)
    monkeypatch.setattr(train.SLM, "loss", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        train.main(["--out", str(tmp_path / "r4"), "--stop-at", "1", *base_args])
    assert len(held_data) == 1 and int(held_data[0].mix_at) == 2**62


def test_a_model_in_16_bits_without_autocast_runs():
    """(20 November, evening: a review of the changes, finding 1) A model cast to bfloat16 or float16 (`.to(dtype)`, no
    autocast) runs `forward` and `step`, with expanded keys and without, where the write crowding is taken as written
    (`fast_crowd` off, as scoring has it) and with the dense keys' `consolidate`: the write gate is in 32 bits (`record`),
    and those took it in a product with 16-bit numbers. It ran before the gate was widened; from then until this, it failed."""
    for dt in (torch.bfloat16, torch.float16):
        for expand in (64, 0):
            torch.manual_seed(0)
            m = SLM(small(expand=expand, active=4, no_m=True)).to(dt).eval()
            m.mem.half = True
            idx = torch.randint(10, 50, (2, 32))
            with torch.no_grad():
                y, _ = m(idx)
                st = m.init_state(2, "cpu")
                for t in range(20):  # past a chunk's end (16): its writes consolidated into the overlay
                    got = m.step(idx[:, t], st)
            assert y.dtype == dt and torch.isfinite(y.float()).all(), (dt, expand)
            assert st["dM"].dtype == dt and torch.isfinite(st["dM"].float()).all() and float(st["dM"].float().abs().sum()) > 0, (dt, expand)


def test_a_run_carried_on_past_the_first_stage_is_in_the_second(tmp_path):
    """(train.py, 20 November, evening: a review of the changes, finding 4) A single run (not a fine-tune) carried on with
    --start-step from a step past the first stage's end (`second_at`) is in the second stage from its first step, as the run
    that did not stop is (its long chains, no first-stage --flex, the stage not begun again), with that run's fall of the
    rate; at or before it, it begins the second stage when that run does. A fine-tune is in it from its start, and its fall
    is its last 20% (21 November: the fall in steps, the schedule's by default 2/13 of them)."""
    import train
    m, p = SLM(small()), str(tmp_path / "model.pt")
    save(m, tmp_path, step=60, tune=False)
    assert train.stages(p, 60, 100, 50, 10) == (False, True, 10)  # (step 61 on: the second stage, falling from step 90)
    assert train.stages(p, 50, 100, 50, 10) == (False, False, 10)  # (the stage begins at step 51, as in the run that did not stop)
    assert train.stages(p, 40, 100, 50)[:2] == (False, False) and train.stages(p, 0, 100, 50) == (True, True, 20)
    save(m, tmp_path, step=60, tune=True)
    assert train.stages(p, 60, 100, 50) == train.stages(p, 30, 100, 50) == (True, True, 20)
    assert train.stages(None, 0, 100, 50) == (False, False, round(100 * 2 / 13))


def test_carry_places_the_state_by_this_runs_settings():
    """(train.py `carry`, 20 November, evening: a review of the changes, finding 4) The saved groups take this run's settings
    before the state is loaded, so that torch places each state by them: a fused AdamW given the state of an unfused one (its
    `step` a float64, as a run in 64 bits keeps it) gets its `step` as fused AdamW keeps it (float32 on the weight's device)
    and steps; the settings stay this run's and the running averages are the saved ones."""
    import train
    torch.manual_seed(0)
    w = [torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.randn(3))]
    def build(fused, wd):
        return train.Both(torch.optim.AdamW([{"params": w[:1], "weight_decay": wd}, {"params": w[1:], "weight_decay": 0.0}], lr=1e-3, fused=fused))
    first = build(False, 0.05)
    for _ in range(2):
        for p in w:
            p.grad = torch.randn_like(p)
        first.step()
    saved = first.state_dict()
    for s in saved[0]["state"].values():
        s["step"] = s["step"].double()
    again = build(True, 0.1)
    assert train.fits(again, saved) is None
    train.carry(again, saved)
    assert [g["weight_decay"] for g in again.param_groups] == [0.1, 0.0] and all(g["fused"] for g in again.param_groups)
    for p, i in zip(w, (0, 1)):
        st = again.opts[0].state[p]
        assert st["step"].dtype == torch.float32 and st["step"].device == p.device and float(st["step"]) == 2.0
        assert torch.equal(st["exp_avg"], saved[0]["state"][i]["exp_avg"])
    again.step()
    assert all(float(again.opts[0].state[p]["step"]) == 3.0 for p in w)


def _joined(st):
    """A state of `SLM.step` with the chunk's pending writes joined by position, as `Pending.end` joins them (a token's
    entry or a run's of `SLM.prefill`: the same writes)."""
    st = dict(st)
    if st.get("buf"):
        kq, kz, v, g = zip(*st["buf"])
        cat = lambda parts: torch.cat(parts, 1)
        st["buf"] = (cat(kq), tuple(map(cat, zip(*kz))) if isinstance(kz[0], tuple) else cat(kz), cat(v), cat(g))
    return st


def _near_state(a, b, tol):
    """`_same_state` with numbers to `tol` of the largest of each tensor (integers and everything else to the bit)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_near_state(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_near_state(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        if not (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape):
            return False
        if not a.is_floating_point() or not a.numel():
            return torch.equal(a, b)
        return bool((a - b).abs().max() <= tol * max(1.0, a.abs().max().item()))
    return a == b


def _prefill_model(coda, near, cap, no_m, fed_once=True):
    torch.manual_seed(0)
    m = SLM(Config(d=48, n_head=4, kv_heads=2, mlp=96, chunk=16, dk=32, dv=16, slots=2, feed=True, point=16, ahead=True, nowhere=True,
                   expand=256, active=8, words=50, in_proj=True, coda=coda, max_loops=4, cap=cap, n_pre=2, fed_once=fed_once,
                   mem_gate=True, near=near, no_m=no_m)).double().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim >= 1:
                torch.nn.init.normal_(p, std=0.3 if p.ndim == 1 else 0.6 / p.shape[-1] ** 0.5)
        m.halt.bias.sub_(0.5)  # (some tokens go on past max_loops: a thought said, `onward`)
        m.says.bias[0] += 50
        m.mem.o.weight.mul_(20)  # (the memory's reads matter)
    return m


def _fed_conv(B, T):
    """Conversations whose given runs are fed in one call: <bos> and a prompt of 23 tokens (across the end of the first
    chunk of 16), the model's answer with a call and its result, a prompt that ends at a chunk's end, a prompt of one token."""
    from slm.tok import ASST, END, RES, USER
    idx = torch.randint(0, 256 + 50, (B, T), generator=torch.Generator().manual_seed(1))
    idx[idx >= 256] += VOCAB - 256
    idx[:, :2] = torch.tensor([BOS, USER])
    idx[:, 25] = ASST
    idx[:, 30:36] = torch.tensor([END, RES, 70, 71, 72, END])  # a call's <end> (the model's), its result (given), the result's <end>
    idx[:, 40:43], idx[:, 48] = torch.tensor([EOT, USER, 65]), ASST
    idx[:, 50:53] = torch.tensor([EOT, USER, ASST])
    return idx


@pytest.mark.parametrize("coda, near, cap, no_m", [(1, True, 12, True), (2, True, 12, False), (0, False, 0, True)])
def test_a_run_of_given_tokens_fed_in_one_call_leaves_the_state_of_a_token_a_call(coda, near, cap, no_m):
    """(slm/model.py `SLM.prefill`; 20 November, a review's item F: docs/reviews/2026-11-20-design-perf-3.md) With `fed_once`
    a token whose next token is given (a prompt, a tool's result) runs pass 0 alone, so a run of them is fed in one call. In
    64 bits the state it leaves (the window's keys|values of every pass, the places, the memory's pending writes and the
    reads of them inside the chunk, the overlay after a chunk's end, the passes and tokens counted, the turn and result
    tokens kept) and the logits of the tokens after are those of `step` a token a call (head=False, as the harness feeds
    them) to 1e-13 of the largest, and a run of one token's to the bit: runs inside a chunk, across a chunk's end, of one
    token, after the model's own tokens, of a tool's result, whole and in pieces. It takes the tokens before the first after
    which some stream's next token is not given, and none without `fed_once`."""
    from slm.model import fed_next
    m, idx = _prefill_model(coda, near, cap, no_m), _fed_conv(3, 64)
    given = fed_next(idx).all(0).tolist()
    for piece in (64, 3, 1):
        one, run = m.init_state(3, "cpu"), m.init_state(3, "cpu")
        t, runs, deep = 0, [], False
        while t < 64:
            if not given[t]:
                want, got = m.step(idx[:, t], one), m.step(idx[:, t], run)
                deep = deep or bool(one["deep"])
                assert torch.equal(got, want) if piece == 1 else torch.allclose(got, want, rtol=0, atol=1e-13 * want.abs().max().item())
                t += 1
                continue
            e = given.index(False, t)
            for s in range(t, e, piece):
                assert m.prefill(idx[:, s:min(e, s + piece)], run) == min(e, s + piece) - s
            for u in range(t, e):
                m.step(idx[:, u], one, head=False)
            assert _same_state(_joined(one), _joined(run)) if piece == 1 else _near_state(_joined(one), _joined(run), 1e-13), (piece, t, e)
            runs.append((t, e))
            t = e
        assert deep == bool(cap)  # (with a cap, tokens of the model's ran passes past `max_loops`: `st["deep"]`)
    assert runs == [(0, 25), (30, 35), (40, 48), (50, 52)]  # (the call's <end> is given its next; the first run crosses a chunk's end, the third ends at one)
    st = m.init_state(3, "cpu")
    assert m.prefill(idx[:, :40], st) == 25 and st["pos"] == 25  # (<asst> at 25: the model's next token is not given)
    plain = _prefill_model(coda, near, cap, no_m, fed_once=False)
    st, fresh = plain.init_state(3, "cpu"), plain.init_state(3, "cpu")
    assert plain.prefill(idx[:, :25], st) == 0 and _same_state(st, fresh)


def test_the_harness_feeds_queued_tokens_in_one_call_and_the_conversations_go_the_same():
    """(slm/harness.py `run`, `SLM.prefill`) While every stream has tokens queued (a prompt, a tool's result) the harness feeds
    them, all but each stream's last, in one call: the conversations go as they go a token a step (the same answers, calls,
    thoughts and window of tokens), the state is the same to rounding, and the runs fed so are the prompts' common part."""
    m = _prefill_model(1, True, 12, True)
    prompts = [["ab", "what is in f now"], ["a longer first question", "c"], ["where is the file named x", "ls"]]

    def go(batched):
        took = []
        if batched:
            m.prefill = lambda toks, st, overlay=True: took.append(SLM.prefill(m, toks, st, overlay)) or took[-1]
        else:
            m.prefill = lambda *a, **kw: 0
        streams, state = [Stream(MemFS({"f": "it is red"}), max_gen=6) for _ in prompts], m.init_state(len(prompts), "cpu")
        at, answers, thoughts = [0] * len(prompts), [[] for _ in prompts], [[] for _ in prompts]

        def on_idle(i, s):
            if len(answers[i]) < at[i]:
                answers[i].append((list(s.answer), list(s.calls), s.truncated))
            if at[i] < len(prompts[i]):
                s.user(prompts[i][at[i]])
                at[i] += 1
        run(m, streams, state, on_idle, thoughts=thoughts)
        del m.prefill
        return answers, thoughts, state, took

    (a, t, st, took), (a0, t0, st0, _) = go(True), go(False)
    assert a == a0 and t == t0 and any(t) and list(st.pop("recent")) == list(st0.pop("recent"))
    assert _near_state(_joined(st0), _joined(st), 1e-13)
    assert took[0] == len("ab") + 1  # (<user> and the shortest first prompt: its <asst> wants the model's token)


def test_the_harness_feeds_queued_tokens_in_one_call_beside_streams_that_have_ended():
    """(slm/harness.py `run`; 20 November, docs/reviews/2026-11-20-perf3-patches-review.md, part 1) Conversations that end at
    different turns, one with no turn at all: an idle stream is fed padding while the others' queued tokens go in one call
    (until then a run was taken over the idle streams too, and none was fed once one conversation had ended), and a set that
    `on_idle` queues as it starts a turn is live from the turn's first token, as a token a step has it. The conversations go
    the same, the state to rounding; a run of no tokens takes none."""
    m = _prefill_model(1, True, 12, True)
    prompts = [[], ["ab"], ["a longer first question", "c"], ["where is the file named x", "ls", "what is in f now"]]
    shape = m.init_state(1, "cpu")["dM"].shape[1:]
    sets = 0.1 * torch.randn(len(prompts), *shape, dtype=torch.double, generator=torch.Generator().manual_seed(1))

    def go(batched):
        took = []
        if batched:  # (how many it took, and how many streams were fed padding)
            m.prefill = lambda toks, st, overlay=True: took.append((SLM.prefill(m, toks, st, overlay), int((toks == PAD).all(1).sum()))) or took[-1][0]
        else:
            m.prefill = lambda *a, **kw: 0
        streams, state = [Stream(MemFS({"f": "it is red"}), max_gen=6) for _ in prompts], m.init_state(len(prompts), "cpu")
        at, answers, thoughts = [0] * len(prompts), [[] for _ in prompts], [[] for _ in prompts]

        def on_idle(i, s):
            if len(answers[i]) < at[i]:
                answers[i].append((list(s.answer), list(s.calls), s.truncated))
            if at[i] < len(prompts[i]):
                s.user(prompts[i][at[i]])
                s.pending.append(sets[i])  # (a set for the turn, as a caller may queue one)
                at[i] += 1
        run(m, streams, state, on_idle, thoughts=thoughts)
        del m.prefill
        return answers, thoughts, state, took

    (a, t, st, took), (a0, t0, st0, _) = go(True), go(False)
    assert a == a0 and t == t0 and [len(x) for x in a] == [0, 1, 2, 3] and list(st.pop("recent")) == list(st0.pop("recent"))
    assert _near_state(_joined(st0), _joined(st), 1e-13)
    assert took[0] == (len("ab") + 1, 1)  # (the stream with no conversation is fed padding; the others' prompts in one call, with their sets)
    st, fresh = m.init_state(2, "cpu"), m.init_state(2, "cpu")
    assert m.prefill(torch.zeros(2, 0, dtype=torch.long), st) == 0 and _same_state(st, fresh)


def test_a_run_read_as_it_comes_takes_its_phases_from_the_grown_table(monkeypatch):
    """(slm/layers.py `rope`; 20 November, docs/reviews/2026-11-20-perf3-patches-review.md, part 1) A run of tokens of a
    conversation read as it comes (`SLM.prefill`) takes its rotary phases from the table a token a call grows, from position
    0 too: the numbers made for its positions alone, as they were made until then, and no table left behind by the run's
    length; a whole sequence from position 0 (training) keeps its own table by length."""
    import slm.layers as layers
    monkeypatch.setattr(layers, "_GROWN", {})
    monkeypatch.setattr(layers, "_ROPE", {})
    hd = 16

    def alone(start, n):
        freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        ang = torch.arange(start, start + n, dtype=torch.float64)[:, None] * freq
        return torch.stack((ang.cos(), ang.sin()), -1).float()[:, None, None]
    for start, n in ((0, 1), (0, 37), (5, 1), (5, 64), (1000, 30), (1023, 1), (1024, 1), (3000, 200), (0, 5000)):
        got = layers.rope(start, n, hd, "cpu", grown=True)
        assert got.shape == (n, 1, 1, hd // 2, 2) and torch.equal(got, alone(start, n))
        assert not start or torch.equal(layers.rope(start, n, hd, "cpu"), got)
    assert not layers._ROPE and len(layers._GROWN[(hd, "cpu")]) == 8192  # (1024, made again twice as long as runs outgrew it)
    assert torch.equal(layers.rope(0, 64, hd, "cpu"), alone(0, 64)) and list(layers._ROPE) == [(64, hd, "cpu")]


def _drawn(convs):
    """A digest of conversations: every turn's task, prompt, answer, tokens, mask, chains, places, loads; the sheets."""
    import hashlib
    import json
    h = hashlib.sha256()
    for c in convs:
        for t in c.turns:
            h.update(json.dumps([task_name(t.tid), t.prompt, t.answer, t.toks, t.mask, sorted((k, [list(x) for x in v]) for k, v in t.trace.items()),
                                 sorted((k, [list(x) for x in v]) for k, v in t.spots.items()), t.loads, t.start, t.plain]).encode())
        h.update(json.dumps([sorted(c.sheets.items()), sorted(c.loads.items())]).encode())
    return h.hexdigest()[:16]


def test_the_tasks_of_d176_leave_every_other_draw_as_it_was():
    """(D176, 21 November) `word_math` and `mem_math` stand at the end of TASKS with evaluation weight 0: the evaluation sets
    (seeds "eval", "test", the held split's "unseen") are the same conversations token for token as before them, and so is
    a training stream drawn by the old training weights; the digests were taken from the code before the two were added.
    Training draws them by TRAIN. The kinds after the tasks moved up by two, and what is found by name is what it was; the
    mix that adapts (train.py `remix`) leaves a task the evaluation never asks at its weight."""
    import slm.tasks as T
    import train
    from slm.data import fixed_convs
    from slm.tok import BYTES, ENDINGS
    want = {"bytes": ("5e4f50caf2bd167c", "78b64c53b9cece07", "8c0b70ed6356123c", "91225c2803b055df"),
            "words": ("bc3eee6e5f147445", "94af7789c7518cef", "caeb59bf57fdd27e", "43246988e341b1a3"),
            "endings": ("286f95d3782aebba", "94af7789c7518cef", "e9f920e9085c3a3e", "30bbe500c96483a6")}
    old = {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}  # TRAIN before D176
    for name, tok in (("bytes", BYTES), ("words", WORDS), ("endings", Vocab(WORDS.words + list(ENDINGS)))):
        got = [_drawn(fixed_convs(8, 1024, 128, seed, tok)) for seed in ("eval", "test")]
        T.SPLIT = "held"
        try:
            got.append(_drawn(fixed_convs(8, 1024, 128, "unseen", tok)))
        finally:
            T.SPLIT = "train"
        got.append(_drawn([conversation(random.Random(f"stream-{i}"), 1024, 128, tok, T.boosted(old), narrow=T.NARROW, near=T.NEAR) for i in range(8)]))
        assert tuple(got) == want[name], (name, got)
    names = [t[0] for t in T.TASKS]
    assert names[-15:] == [
        "word_math", "mem_math", "rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick", "chat_mem", "think", "div",
        "igsm", "clrs_algo", "pddl_plan", "causal_graph", "logic_puzzle",
    ]
    assert [t[2] for t in T.TASKS[-15:]] == [0] * 15 and T.CUM[-1] == 196
    assert T.KINDS[len(names):] == ["recall/far", "recall_write/far", "lookup/again", "lookup/miss", "story"]
    assert [T.KINDS[i] for i in T.OVERLAY_ONLY] == ["recall/far", "recall_write/far", "lookup", "lookup/again", "mem_math"]
    assert T.TRAIN["word_math"] == 6 and T.TRAIN["mem_math"] == 6 and T.TRAIN["div"] == 3 and T.boosted(T.TRAIN)[-1] == 196
    score = Counter({(i, col): (10 if col else 1 if name == "sub" else 9) for i, (name, _, w) in enumerate(T.TASKS) if w for col in (0, 1)})
    errors, times = train.remix(score)  # every task the evaluation asks right 9 times in 10, `sub` once
    assert all(times[names.index(k)] == 1.0 for k in names[-15:]) and times[names.index("sub")] == 5.0 > 1 > times[names.index("add")]


def _kept(*xs):
    """Whether training never asks this pair of numbers (`slm.tasks.aside`): the held-out split's, in either order."""
    import zlib
    return zlib.crc32(" ".join(map(str, sorted(xs))).encode()) % 8 == 0


def _only(**weights):
    """Cumulative weights that draw these tasks alone (or beside the others' training weights, with `rest`)."""
    import slm.tasks as T
    rest = weights.pop("rest", None)
    return T.boosted({**({name: 0 for name, _, _ in T.TASKS} if rest is None else rest), **weights})


def _column_chain(t, chain, spots, x, op, y, e, dec):
    """Checks the chain of a digit of `x op y = z`, written at character e of the answer (a token a character), as
    `test_sums_are_thought_out_a_column_a_pass` does: worked from the places its passes point at. -> (the digit of its last
    pass, the places of x's digits its passes pointed at, by column)."""
    sx, sy, base = str(x), str(y), t.start
    sign = base + e + len(sx) + 1
    cols = len(sx) if op == "*" else max(len(sx), len(sy))
    assert dec(chain[0]) == "0" and len(chain) == len(spots) >= 2
    carry, column, xs = 0, [], {}
    for k in range(1, len(chain)):
        d, c = map(int, dec(chain[k]))
        i, j = spots[k - 1]
        if k <= cols:
            col = k - 1
            assert i == (base + e + len(sx) - 1 - col if col < len(sx) else sign)
            assert j == (base + e + len(sx) + 3 + len(sy) - 1 - (0 if op == "*" else col) if op == "*" or col < len(sy) else sign)
            up, low = x // 10 ** col % 10, y if op == "*" else y // 10 ** col % 10
            assert dec([t.toks[i]]) == (str(up) if col < len(sx) else op) and dec([t.toks[j]]) == (str(low) if op == "*" or col < len(sy) else op)
            total = up * low + carry if op == "*" else up + low + carry if op == "+" else up - low - carry
            assert (d, c) == (total % 10, total // 10 if op == "*" else int(not 0 <= total <= 9))
            carry, column = c, column + [(i, j, d)]
            if col < len(sx):
                xs[col] = i
        elif k == cols + 1 and carry and op in "+*":  # what the last column carries, in a pass of its own
            assert (d, c) == (carry, 0) and spots[k] == spots[k - 1]
            carry = 0
        else:  # a difference stepping back down over the columns that came to nothing
            assert op == "-" and column[-1][2] == 0 and c == 0 and (*spots[k], d) == column[2 * len(column) - 1 - k]
    return d, xs


def test_word_problems_write_each_step_and_work_it_a_column_a_pass():
    """(D176; the user: "word problems should definitely be multi step, not one step") `t_word_math`: one to three steps,
    most of them two or more, told in sentences; the answer writes each step, `x op y = z`, the first on the story's
    numbers in the order told (a product: the number in each group, then the groups), each later one on the result before
    it, and nothing comes out below zero. Every digit of every result has the chain of `columns`, pointing at the digits
    of the step written just before it in the answer: so a second step's chain points at the first step's result. Chains
    are kept whole (`fits`), the pairs worked are the split's (`aside`), and the words are the held split's with SPLIT
    "held"; with each of the word lists, an ending list's too."""
    import slm.tasks as T
    from slm.tok import BYTES, ENDINGS, inflect
    seen = Counter()
    for split, tok in (("train", WORDS), ("train", Vocab(WORDS.words + list(ENDINGS))), ("train", BYTES), ("held", WORDS)):
        T.SPLIT = split
        try:
            for i in range(8):
                for t in conversation(random.Random(f"wm-{split}-{len(tok)}-{i}"), 1024, 128, tok, _only(word_math=1)).turns:
                    assert task_name(t.tid) == "word_math"
                    dec = lambda ids: tok.dec(list(ids))
                    steps = [(int(x), op, int(y), int(z)) for x, op, y, z in (re.fullmatch(r"(\d+) ([-+*]) (\d+) = (\d+)", s).groups() for s in t.answer.split(", "))]
                    *story, question = t.plain.split(". ")
                    nums = [int(x) for x in re.findall(r"\d+", " ".join(story))]
                    mul = steps[0][1] == "*"
                    assert "scarf" not in T.COUNTED and "reindeer" not in T.COUNTED
                    assert 1 <= len(steps) <= 3 and len(nums) == len(steps) + 1 and 2 <= min(nums) and max(nums) <= 99 and len(story) == len(steps) + (not mul)
                    assert (steps[0][0], steps[0][2]) == ((nums[1], nums[0]) if mul else (nums[0], nums[1])) and (not mul or (2 <= nums[0] <= 9 and nums[1] <= 50))
                    for k, (x, op, y, z) in enumerate(steps):
                        assert 0 <= z < 1000 and z == (x + y if op == "+" else x - y if op == "-" else x * y) and _kept(x, y) == (split == "held")
                        if k:
                            assert x == steps[k - 1][3] and y == nums[k + 1] and op in "+-"
                        if op != "*":
                            assert (" more" in story[k + (not mul)]) == (op == "+"), story
                    m = re.fullmatch(r"how many (\S+) (?:does (\S+) have now\?|are (.+) now\?)", question)
                    xs, who = m[1], m[2]
                    assert xs in story[0] and (who is None or who in story[0])
                    if split == "held":  # the words a question takes from the lists are the held split's
                        stem = next(x for x in T.COUNTED if inflect(x, "-s") == xs)
                        assert T.held(stem) and stem not in T.TAUGHT and (who is None or T.held(who.lower()) and who.lower() not in T.TAUGHT), (stem, who)
                    # the chains: every digit of every result, a column a pass, on the step written just before it
                    e, digits = 0, {}
                    for k, (x, op, y, z) in enumerate(steps):
                        r0 = e + len(f"{x} {op} {y} = ")
                        for q in range(len(str(z))):
                            digits[r0 + q] = (k, e)
                        e = r0 + len(str(z)) + 2
                    assert set(t.trace) == set(t.spots) == set(digits) and t.answer == ", ".join(f"{x} {op} {y} = {z}" for x, op, y, z in steps)
                    for at, chain in t.trace.items():
                        k, e = digits[at]
                        x, op, y, z = steps[k]
                        assert T.fits(len(chain)) and all(t.start <= i <= j < t.start + at for i, j in t.spots[at])
                        d, xs_at = _column_chain(t, chain, t.spots[at], x, op, y, e, dec)
                        assert str(d) == t.answer[at]
                        if k:  # a later step reads what the step before came to: its digits, where they are written in this step
                            was = str(steps[k - 1][3])
                            assert xs_at and all(dec([t.toks[i]]) == was[len(was) - 1 - c] for c, i in xs_at.items())
                            assert all(i >= t.start + e for i in xs_at.values()) and e > 0  # (after the step before, its result)
                            seen["a later step"] += 1
                            seen["a later step, every digit"] += len(xs_at) == len(was)
                    seen[f"{len(steps)} steps"] += 1
                    seen["*" if mul else "start"] += 1
                    seen["owned" if who else "placed"] += 1
        finally:
            T.SPLIT = "train"
    assert seen["1 steps"] > 20 and seen["2 steps"] + seen["3 steps"] > 3.5 * seen["1 steps"] and seen["3 steps"] > seen["1 steps"], seen  # four in five of two steps or three
    assert seen["*"] > 80 and seen["start"] > seen["*"] and seen["placed"] > 80 and seen["a later step"] > 1000, seen


def test_a_number_from_memory_is_written_first_and_worked_with_the_question_s():
    """(D176 + exp-mix5-s2k / N324) `t_mem_math`: a question about a number only memory has, a fact told before the
    attention window or an entry not loaded yet (the turn loads it, and no turn before it did), compared with a number in
    the question (and an `if` answered), or added to it. The answer writes the recalled expression first (`a + b = c`,
    `a < b, yes`, `a > b, red`) so memory is recalled left-to-right on pass 0, then the result uses `worked` (for sums)
    or `lesser` (+ yes/no for `if`) pointing at `a` and `b` in the answer. Chains are kept whole, pairs are the split's."""
    import slm.tasks as T
    from slm.tok import BYTES, ENDINGS, LOAD
    seen = Counter()
    for split, tok in (("train", WORDS), ("train", Vocab(WORDS.words + list(ENDINGS))), ("train", BYTES), ("held", WORDS)):
        T.SPLIT = split
        try:
            for i in range(12):
                conv = conversation(random.Random(f"mm-{split}-{len(tok)}-{i}"), 2048, 128, tok, _only(mem_math=60, rest=T.TRAIN))
                at, ends, loaded = 1, [], set()  # where each turn starts; the turns before; the entries loaded so far
                for t in conv.turns:
                    dec = lambda ids: tok.dec(list(ids))
                    if task_name(t.tid) == "mem_math":
                        m = re.search(r"(?:(\S+) (\S+) ([<>+]) (\d+)|(\d+) ([<>+]) (\S+) (\S+))", t.plain)
                        left = bool(m[1])
                        head, attr, op, n = (m[1], m[2], m[3], int(m[4])) if left else (m[7], m[8], m[6], int(m[5]))
                        attr = attr.rstrip("?.")  # (`is 30 < tom age?`)
                        key = f"{head} {attr}"
                        if LOAD in t.toks:  # an entry no turn has loaded before: its number is in the sheet the turn loads
                            assert head not in loaded and [e for e, _ in t.loads] == [head]
                            v = int(dict(line[len(head) + 1:].rsplit(" is ", 1) for line in conv.sheets[head].split("\n"))[attr])
                            seen["loaded"] += 1
                        else:  # a fact told before: every turn that names it ends before the window of the token that says the answer
                            told = [(s, u) for s, u in ends if task_name(u.tid).split("/")[0] in ("remember", "recall", "recall_write")
                                    and re.search(rf"(?<!\S){re.escape(key)}(?![^\s?.,])", u.plain)]
                            q = at + t.start - 1
                            assert told and all(s + len(u.toks) - 1 < (q // 128 - 1) * 128 for s, u in told), key
                            v = int(re.fullmatch(r"remember (.+) is (\S+)", [u for _, u in told if task_name(u.tid) == "remember"][-1].plain)[2])
                            seen["far"] += 1
                        a, b = (v, n) if left else (n, v)
                        sa, sb = str(a), str(b)
                        L = max(len(sa), len(sb))
                        assert v < 1000 and n < 1000 and _kept(v, n) == (split == "held")
                        form = "sum" if op == "+" else "holds" if t.answer.endswith((", yes", ", no")) else "if"
                        chains = sorted(t.trace.items())
                        assert chains and all(T.fits(len(c)) for _, c in chains)
                        if form == "sum":
                            res = str(a + b)
                            assert t.answer == f"{a} + {b} = {res}"
                            r0 = len(f"{a} + {b} = ")
                            assert [k for k, _ in chains] == list(range(r0, r0 + len(res)))
                            for pos_k, ch in chains:
                                assert all(t.start <= i <= j < t.start + pos_k for i, j in t.spots[pos_k])
                                d, _ = _column_chain(t, ch, t.spots[pos_k], a, "+", b, 0, dec)
                                assert str(d) == t.answer[pos_k]
                        else:
                            holds = a < b if op == "<" else a > b
                            prefix = f"{a} {op} {b}, "
                            assert v != n and t.answer.startswith(prefix)
                            tail = t.answer[len(prefix):]
                            ans_ids, tail_ids = tok.enc(t.answer), tok.enc(tail)
                            n_pre = len(tok.enc(prefix))
                            res_at = next(j for j in (n_pre, n_pre - 1) if j >= 0 and ans_ids[j:j + len(tail_ids)] == tail_ids)
                            assert [k for k, _ in chains] == [res_at]
                            assert t.toks[t.start + res_at : t.start + res_at + len(tail_ids)] == tail_ids
                            assert t.toks[t.start + res_at] != T.EOT
                            chain, spots = t.trace[res_at], t.spots[res_at]
                            assert len(chain) == len(spots) == L + 1 + (form == "if")
                            assert tail == ("yes" if holds else "no") if form == "holds" else chain[-1] == tuple(tok.enc("yes" if holds else "no")[:SLOTS])
                            assert dec(chain[0]) == "0"
                            carry = 0
                            for j in range(L):
                                i1, i2 = spots[j]
                                assert i1 == (t.start + len(sa) - 1 - j if j < len(sa) else t.start - 1)
                                assert i2 == (t.start + len(sa) + 3 + len(sb) - 1 - j if j < len(sb) else t.start + len(sa) + 2)
                                assert 0 < i1 < i2 < t.start + res_at
                                if j < len(sa):
                                    assert dec([t.toks[i1]]) == sa[len(sa) - 1 - j]
                                if j < len(sb):
                                    assert dec([t.toks[i2]]) == sb[len(sb) - 1 - j]
                                diff = a // 10 ** j % 10 - (b // 10 ** j % 10 + carry)
                                carry = int(diff < 0)
                                assert dec(chain[j + 1]) == f"{diff % 10}{carry}"
                            assert carry == int(a < b)
                            if form == "if":
                                assert spots[-1] == QUIET
                        seen[form] += 1
                    loaded |= {e for e, _ in t.loads}
                    ends.append((at, t))
                    at += len(t.toks)
        finally:
            T.SPLIT = "train"
    assert seen["far"] > 30 and seen["loaded"] > 60 and seen["sum"] >= 35 and seen["if"] >= 35 and seen["holds"] >= 18, seen


def test_lex_ent_overlay_zero_init_parity_and_swap():
    """v14 `Config.lex_ent`: pre-loop signed-CountSketch lexical entity overlay.
    Checks exact base weight delta, bit-exact 0.0 warm-start, fp64 parity across forward() / step() / prefill(),
    overlay=False ablation, grow(), and --swap high token IDs."""
    from dataclasses import replace
    from slm.tok import ASST, USER

    torch.manual_seed(14)
    base = small(expand=256, active=8, words=40, in_proj=True, head=16, fed_once=True, near=True)
    m0 = lively(base)
    m = SLM(replace(base, lex_ent=64)).double().eval()
    expected_delta = base.d + 3 * base.d * base.dv + 2 * (base.d + 1) + 2
    assert m.n_params() - m0.n_params() == expected_delta
    m.load_state_dict({**m.state_dict(), **m0.state_dict()})

    # Mix words (>= VOCAB), digits (48..57), protocol tokens, and punctuation across 4 chunks of C=16 (T=64)
    idx = torch.randint(VOCAB, VOCAB + 40, (2, 64))
    idx[:, 0] = BOS
    idx[:, 1] = USER
    idx[:, 5] = ord(".")
    idx[:, 9] = ord("3")
    idx[:, 20] = idx[:, 4]      # repeated entity in chunk 1
    idx[:, 35] = idx[:, 4]      # repeated entity in chunk 2
    idx[:, 52] = ASST
    idx[:, 55] = idx[:, 9]      # repeated digit in chunk 3
    idx[:, 60] = EOT

    with torch.no_grad():
        # 1. Bit-exact 0.0 warm-start at init (o_ent == 0)
        y0, _ = m0(idx)
        y_init, _ = m(idx)
        assert torch.equal(y0, y_init)

        # 2. Activate o_ent -> strict OOW lag (0..c-2): chunks 0 & 1 stay bit-exact unchanged, chunks 2+ change!
        m.lex_ent.o_ent.weight.normal_(std=0.2)
        y_on, st_c = m(idx, overlay=True)
        y_off, _ = m(idx, overlay=False)
        y0_off, _ = m0(idx, overlay=False)
        assert torch.allclose(y_off, y0_off, atol=1e-12)
        assert torch.allclose(y_on[:, :32], y_init[:, :32], atol=1e-12)
        assert not torch.allclose(y_on[:, 32:], y_init[:, 32:], atol=1e-3)
        # Fast-path training skip on n <= 2 (L <= 2*chunk): returns exact x_pre and lex_dM=None
        x_dummy = torch.randn(2, 32, base.d, dtype=torch.float64)
        x_skip, dm_skip = m.lex_ent(idx[:, :32], x_dummy, 16, keep_last=False)
        assert dm_skip is None and torch.equal(x_skip, x_dummy)

        # 3. Exact fp64 parity: forward() vs token-by-token step() at both n=2 (T=32) and n=4 (T=64)
        for T_chk in (32, 64):
            y_chk, st_chk = m(idx[:, :T_chk], overlay=True)
            st = m.init_state(2, "cpu")
            stepped = torch.stack([m.step(idx[:, t], st) for t in range(T_chk)], 1)
            assert torch.allclose(y_chk, stepped, atol=1e-9)
            assert torch.allclose(st_chk["dM"], st["dM"], atol=1e-9)
            assert torch.allclose(st_chk["lex_dM"], st["lex_dM"], atol=1e-9)

        # 4. Exact fp64 parity: mixed prefill() + step() across chunk boundaries
        st_p = m.init_state(2, "cpu")
        taken = m.prefill(idx, st_p)
        assert taken == 52  # up to ASST at pos 52
        tail = torch.stack([m.step(idx[:, t], st_p) for t in range(taken, idx.shape[1])], 1)
        assert torch.allclose(y_on[:, taken:], tail, atol=1e-9)
        assert torch.allclose(st_c["lex_dM"], st_p["lex_dM"], atol=1e-9)

        # 5. Swap-training high temp IDs (> VOCAB + words) & CountSketch unit norm
        li, lv = m.lex_ent._hash(torch.tensor([VOCAB + 40 + 37, ord("7")]), torch.float64)
        assert torch.allclose((lv * lv).sum(-1), torch.ones(2, dtype=torch.float64), atol=1e-12)
        assert (li >= 0).all() and (li < 64).all()
        assert (li[0].sort().values.diff() > 0).all()  # 8 strictly distinct blocks

        # 6. grow() compatibility (zero vocab-size buffers in LexEntOverlay)
        m_w = SLM(small(words=3, lex_ent=64)).eval()
        m_w.tok = Vocab(["sun", "is", "yellow"])
        m_g = grow(m_w, ["moon", "pale"])
        assert m_g.n_params() == m_w.n_params() and m_g.c.lex_ent == 64

        # 7. v15 Stage-1 _lex_active=False bypass returns bit-exact base output with lex_dM=None
        m._lex_active = False
        y_byp, st_byp = m(idx, overlay=True)
        assert torch.allclose(y_byp, y_init, atol=1e-12) and st_byp.get("lex_dM") is None
        m._lex_active = True


def test_colab_runtime_preset_and_overrides(tmp_path, capsys, monkeypatch):
    """D218 `--colab`: bundles Colab-specific runtime defaults without changing local defaults,
    keeps swap=0 when no word table is active, and lets explicit CLI flags override."""
    import argparse
    import slm.tasks as T
    import train

    # 1. Local default vs --colab preset resolution (D300: all runtimes match at 40,960 x 1, swap=107)
    ns_local = argparse.Namespace(colab=False, batch_tokens=None, grad_accum=None, lr=None, workers=None, compile_workers=None, gpu_gb=None)
    assert train.resolve_runtime(ns_local) == 107
    assert (ns_local.batch_tokens, ns_local.grad_accum, ns_local.lr, ns_local.workers, ns_local.compile_workers, ns_local.gpu_gb) == (40960, 1, 2e-3, 2, 1, 12.0)
    assert train.word_table(default_swap=107)[3] == 107

    ns_colab = argparse.Namespace(colab=True, batch_tokens=None, grad_accum=None, lr=None, workers=None, compile_workers=None, gpu_gb=None)
    d_swap = train.resolve_runtime(ns_colab)
    assert d_swap == 107
    assert (ns_colab.batch_tokens, ns_colab.grad_accum, ns_colab.lr, ns_colab.workers, ns_colab.compile_workers, ns_colab.gpu_gb) == (40960, 1, 2e-3, 8, 8, 48.0)
    assert train.word_table(default_swap=d_swap)[3] == 107
    assert train.word_table(words=False, default_swap=d_swap)[3] == 0
    assert train.word_table(swap=32, default_swap=d_swap)[3] == 32

    # 2. Explicit CLI overrides win over --colab
    ns_ov = argparse.Namespace(colab=True, batch_tokens=512, grad_accum=3, lr=1e-3, workers=2, compile_workers=3, gpu_gb=12.0)
    assert train.resolve_runtime(ns_ov) == 107
    assert (ns_ov.batch_tokens, ns_ov.grad_accum, ns_ov.lr, ns_ov.workers, ns_ov.compile_workers, ns_ov.gpu_gb) == (512, 3, 1e-3, 2, 3, 12.0)

    # 3. End-to-end tiny CPU run with --colab + overrides + --words '' (swap stays 0) + --task-zloss-s1 (S1 -> S2)
    monkeypatch.setattr(T, "REACH", T.REACH)
    monkeypatch.setattr(T, "FIT", T.FIT)
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    out = tmp_path / "colab_smoke"
    train.main([
        "--out", str(out), "--colab", "--steps", "2", "--second-at", "1", "--eval-every", "10", "--batch-tokens", "512",
        "--lens", "256", "--workers", "1", "--words", "", "--stories", "", "--no-compile",
        "--task-zloss", "1e-4", "--task-zloss-s1", "5e-5",
    ])
    out_txt = capsys.readouterr().out
    assert "colab preset (D218): batch_tokens=512 lr=0.002 swap=0 workers=1 compile_workers=8 gpu_gb=48" in out_txt
    assert "task_zloss=0.0001 task_zloss_s1=5e-05" in out_txt
    assert (out / "model.pt").exists()


def test_grad_accum_exact_resume_and_stage2_alignment(tmp_path, monkeypatch):
    """`--grad-accum A`: accumulates A micro-batches per optimizer step, scales Batches start/stage2/eval_every/mix_at
    by A, and resumes bit-exact across `--start-step` on CPU."""
    import slm.tasks as T
    import train

    monkeypatch.setattr(T, "REACH", T.REACH)
    monkeypatch.setattr(T, "FIT", T.FIT)
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # bit-exact CPU matmul reduction order across multi-thread pytest
    try:
        base_args = [
            "--steps", "4", "--second-at", "2", "--eval-every", "2", "--batch-tokens", "256",
            "--grad-accum", "2", "--lens", "256", "--workers", "1", "--words", "", "--stories", "",
            "--d", "64", "--n-head", "2", "--head", "32", "--mlp", "128", "--chunk", "128",
            "--no-compile", "--seed", "17",
        ]
        out_full = tmp_path / "ga_full"
        train.main(["--out", str(out_full)] + base_args)
        ck_opt = torch.load(out_full / "optim.pt", map_location="cpu")
        assert ck_opt["step"] == 4 and ck_opt["grad_accum"] == 2

        out_split = tmp_path / "ga_split"
        train.main(["--out", str(out_split), "--stop-at", "2"] + base_args)
        train.main(["--out", str(out_split), "--resume", str(out_split / "model.pt"), "--start-step", "2"] + base_args)

        w_full = torch.load(out_full / "model.pt", map_location="cpu")["model"]
        w_split = torch.load(out_split / "model.pt", map_location="cpu")["model"]
        for k in w_full:
            assert torch.equal(w_full[k], w_split[k]), f"grad_accum resume mismatch in {k}"
    finally:
        torch.set_num_threads(old_threads)


def test_alone_cap_scales_with_chunk_and_preserves_forced_rows():
    """Chunk-normalized `_alone_cap` bounds `_rows_blocks` KV windows at chunk=512 (`<= 192` at 24k)
    while leaving chunk=128 and forced `share >= 1.0` paths unchanged."""
    assert SLM._alone_cap(0.0, 24576, 512) == 0
    assert SLM._alone_cap(1.0, 24576, 512) == 24576
    assert SLM._alone_cap(1 / 32, 24576, 128) == 768
    assert SLM._alone_cap(1 / 32, 24576, 512) == 192
    assert SLM._alone_cap(1 / 32, 16384, 512) == 128
    assert SLM._alone_cap(1 / 32, 4096, 512) == 64
    assert SLM._SHEET_UNCKPT_TOKENS == 8192
