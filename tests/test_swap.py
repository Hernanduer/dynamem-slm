"""Swap training (`slm.swap`, train.py --swap; from 19 November the recipe with the split table): in every training batch up
to K words that the batch shows before it asks for them stand in the table under fresh ids and fresh rows, their own rows
kept as decoys. Checked on batches of the training stream itself (`slm.data.Batches`, both stages)."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import slm.tasks as tasks
from slm.data import Batches
from slm.model import SLM, Config, load, save
from slm.swap import draw, standing
from slm.tasks import SLOTS, STEPS, unpack
from slm.tok import PAD, VOCAB, Vocab

WORDS = Vocab(Path(__file__).parent.parent.joinpath("slm/words.txt").read_text().split())
W, K = len(WORDS), 64


@pytest.fixture(scope="module")
def batches():
    """Four batches of the first stage (chains kept whole up to 24 passes, as train.py's --flex) and two of the second."""
    tasks.REACH, tasks.FIT = STEPS, None  # as train.py leaves them before its loader starts
    ds = Batches(0, 2048, [512, 1024], 128, WORDS)
    ds.fit.fill_(24)
    it, out = iter(ds), []
    try:
        for i in range(6):
            if i == 4:
                ds.reach.fill_(24)
            out.append(next(it))
    finally:
        tasks.REACH, tasks.FIT = STEPS, None
    assert any(b[1].ne(PAD).any() for b in out), "some batch loads a fact sheet"
    return out


def swapped(batch, seed=0, k=K, lo=0.5, hi=0.95, asked_first=True, tag=0):
    conv, sheets, load_at = batch
    idx, thoughts = conv[:, 0].long(), unpack(conv)[0].long()
    plan = draw(idx, conv[:, 1] > 0, thoughts, sheets.long(), load_at, W, k, lo, hi, torch.Generator().manual_seed(seed), 48 if tag else 64,
                asked_first, tag)
    return plan, (idx, thoughts, sheets.long()), tuple(plan.remap(t) for t in (idx, thoughts, sheets.long()))


def by_hand(batch):
    """The rule in plain Python -> (eligible, asked anywhere): a word of the tokens is eligible if in every row where it
    stands (tokens, thoughts, the sheets the row loads) it is shown (a token of mask 0, or a loaded sheet from its load)
    before the first place it is asked for (a token of mask 1 at t, or a thought filed at t: both are said from t - 1)."""
    conv, sheets, load_at = (np.asarray(t) for t in batch)
    thoughts = np.asarray(unpack(torch.from_numpy(conv))[0])
    ok, in_tokens, anywhere = {}, set(), set()
    for b in range(len(conv)):
        shown, asked = {}, {}
        for t, (tid, m) in enumerate(zip(conv[b, 0], conv[b, 1])):
            if tid >= VOCAB:
                in_tokens.add(int(tid))
                (asked if m else shown).setdefault(int(tid), t)
        for p, s, t in zip(*np.nonzero(thoughts[b] >= VOCAB)):
            tid = int(thoughts[b, p, s, t])
            asked[tid] = min(asked.get(tid, 1 << 30), int(t))
        for s, at in enumerate(load_at[b]):
            if at >= 0:
                for tid in sheets[b, s][sheets[b, s] >= VOCAB]:
                    shown[int(tid)] = min(shown.get(int(tid), 1 << 30), int(at))
        for tid in set(shown) | set(asked):
            ok[tid] = ok.get(tid, True) and (tid not in asked or shown.get(tid, 1 << 30) < asked[tid])
        anywhere |= set(asked)
    return {tid for tid in in_tokens if ok[tid]}, anywhere


def test_the_words_swapped_are_the_rule_and_asked_ones_come_first(batches):
    """`draw`'s eligible words are exactly the rule's; min(K, eligible) of them are swapped; with `asked_first` (train.py's
    default) no word eligible and also asked for is left out while one only shown, or a decoy, is picked, and the draws
    (a, u, the eligible words) are those without it; the same seed draws the same swap, another seed another."""
    differ = 0
    for batch in batches:
        on, off = swapped(batch)[0], swapped(batch, asked_first=False)[0]
        eligible, asked = by_hand(batch)
        assert {VOCAB + int(w) for w in on.eligible.nonzero()[:, 0]} == eligible
        picked = {VOCAB + int(w) for w in on.words[on.real]}
        assert picked <= eligible and len(picked) == min(K, len(eligible)) and int(off.real.sum()) == len(picked)
        both = eligible & asked
        assert both <= picked if (picked - both) or not on.real.all() else len(both) >= K
        assert all(torch.equal(getattr(on, f), getattr(off, f)) for f in ("a", "u", "eligible"))
        differ += set(on.words.tolist()) != set(off.words.tolist())
        again, other = swapped(batch)[0], swapped(batch, seed=1)[0]
        assert all(torch.equal(getattr(on, f), getattr(again, f)) for f in ("words", "real", "a", "u", "lut", "eligible", "blind"))
        assert not torch.equal(on.u, other.u) and 0.5 <= float(on.a.min()) and float(on.a.max()) <= 0.95
    assert differ > 0


def test_a_swapped_batch_reads_as_the_original(batches):
    """With fresh id VOCAB + W + k named by the word it was made from, the remapped tokens, sheets and thoughts read as the
    original; every id of a swapped word is fresh and no other; a decoy's word and its fresh id stand nowhere."""
    for batch in batches:
        plan, old, new = swapped(batch)
        named = Vocab(WORDS.words)
        named.words = WORDS.words + [WORDS.words[w] for w in plan.words.tolist()]  # what `dec` reads a word token's spelling from
        for o, n in zip(old[0], new[0]):
            assert named.dec(n.tolist()) == WORDS.dec(o.tolist())
        back = torch.arange(-1, VOCAB + W + K)  # id + 1 -> the id it stood for
        back[VOCAB + W + 1:] = VOCAB + plan.words
        for o, n in zip(old, new):
            assert torch.equal(back[n + 1], o)
            assert torch.equal(n >= VOCAB + W, torch.isin(o, VOCAB + plan.words[plan.real]) & (o >= 0))
        assert not torch.isin(VOCAB + plan.words[~plan.real], torch.cat([t.flatten() for t in old])).any()
        assert not torch.isin(VOCAB + W + torch.arange(K)[~plan.real], torch.cat([t.flatten() for t in new])).any()


def test_no_fresh_word_is_asked_for_before_it_is_shown(batches):
    """In every row each fresh id is first shown (a token the model only reads, or a sheet loaded before) before the first
    place it is a target (a token of mask 1, or a thought); with train.py's weights (0.1 on what the model only reads,
    nothing on `Plan.blind`) no weighed token of it comes first: `blind` is exactly its first token in each row where no
    sheet loaded before holds it."""
    checked = blinded = 0
    for batch in batches:
        plan, _, (idx, thoughts, sheets) = swapped(batch)
        mask, load_at = batch[0][:, 1], batch[2]
        weight = (mask + 0.1 * (1 - mask)) * (idx != PAD) * ~plan.blind
        hand = torch.zeros_like(plan.blind)
        for f in (VOCAB + W + torch.arange(K)[plan.real]).tolist():
            for b in range(len(idx)):
                at = (idx[b] == f).nonzero()[:, 0]
                if not len(at) and not (thoughts[b] == f).any():
                    continue
                tokens = at[mask[b, at] == 0].tolist()
                loads = [int(load_at[b, s]) for s in range(sheets.shape[1]) if load_at[b, s] >= 0 and (sheets[b, s] == f).any()]
                said = (thoughts[b] == f).nonzero()[:, -1].tolist()
                asked = at[mask[b, at] == 1].tolist() + said
                if asked:
                    assert min(tokens + loads) < min(asked)
                    checked += 1
                if tokens and not any(x < tokens[0] for x in loads):
                    hand[b, tokens[0]] = True
                weighed = at[weight[b, at] > 0].tolist() + said
                if weighed:
                    assert min(tokens + loads) < min(weighed)
        assert torch.equal(hand, plan.blind) and not (plan.blind & (mask > 0)).any()
        blinded += int(plan.blind.sum())
    assert checked > 20 and blinded > 20, (checked, blinded)


def test_on_a_split_table_a_fresh_word_keeps_its_idea_under_a_new_tag(batches):
    """The tags are drawn after everything else, so the picks are those of the draw without them; at a = 1 a fresh row's
    idea is its word's own to the bit, and its tag a fresh unit vector times the model's tag length."""
    m = model(split=True)
    for batch in batches[:3]:
        plain, tagged = swapped(batch)[0], swapped(batch, tag=32)[0]
        assert all(torch.equal(getattr(plain, f), getattr(tagged, f)) for f in ("words", "real", "a", "lut", "eligible", "blind"))
        one = swapped(batch, lo=1.0, hi=1.0, tag=32)[0]
        rows, own = one.rows(m.vocab, m.id_scale).detach(), m.vectors().detach()[VOCAB + one.words]
        assert torch.equal(rows[:, :48], own[:, :48]) and torch.equal(rows[:, 48:], m.id_scale * one.tag)
        assert ((rows[:, 48:] - own[:, 48:]).norm(dim=1) > 0.1).all() and torch.allclose(one.tag.norm(dim=1), torch.ones(K))


def model(split):
    torch.manual_seed(0)
    m = SLM(Config(d=48, n_head=4, kv_heads=2, mlp=96, chunk=128, dk=32, dv=16, max_loops=STEPS + 1, cap=32, slots=SLOTS, feed=True, point=16,
                   ahead=True, nowhere=True, expand=256, active=8, words=W, in_proj=True, small_emb=True, **(dict(dw=80, id_dim=32) if split else {})))
    m.tok = WORDS
    return m.train()


def loss_of(m, batch, new, rows, blind):
    conv, _, load_at = batch
    idx, thoughts, sheets = new
    mask = conv[:, 1].float()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD) * ~blind
    torch.manual_seed(1)
    with standing(m, rows):
        assert m.vectors().shape[0] == m.table().shape[0] == m.table(read=True).shape[0] == VOCAB + W + len(rows)
        return m.loss(idx, weight, F.pad(mask[:, 1:], (0, 1)) > 0, sheets, load_at.long(), 1.0, 0.25, thoughts=thoughts, slot_weight=8.0,
                      points=unpack(conv)[1].long(), point_weight=8.0, regret=4.0)[0]


@pytest.mark.parametrize("split", (False, True))
def test_fresh_rows_train_their_words_and_are_never_kept(batches, tmp_path, split):
    """A fresh row is |v| (a v^ + sqrt(1 - a^2) u^) of its word's own row v (on a split table, of its idea, followed by its
    tag), and passes its gradient to v, for every one of the K rows (decoys too: they stand in the softmax); other words'
    gradients are as without it. After the loss, and after an error inside it, the model's table is its own again, and
    `save` writes the model as one never swapped."""
    conv, sheets, load_at = min((b for b in batches if b[1].ne(PAD).any()), key=lambda b: b[0].shape[-1])
    batch = conv[:1], sheets[:1], load_at[:1]
    k = int(swapped(batch)[0].eligible.sum()) + 4  # every eligible word, and four decoys
    plan, _, new = swapped(batch, k=k, tag=32 * split)
    assert int(plan.real.sum()) > 0 and int((~plan.real).sum()) > 0
    m = model(split)
    scale = m.id_scale if split else None
    rows, v = plan.rows(m.vocab, scale).detach(), m.vocab.detach()[plan.words]
    assert rows.shape == (k, m.c.dw)
    assert torch.allclose(F.cosine_similarity(rows[:, :v.shape[1]], v, -1), plan.a, atol=1e-5) and torch.allclose(rows[:, :v.shape[1]].norm(dim=-1), v.norm(dim=-1), atol=1e-5)
    grads, losses = [], []
    for table in (m.vocab, m.vocab.detach()):
        m.zero_grad(set_to_none=True)
        loss = loss_of(m, batch, new, plan.rows(table, scale), plan.blind)
        loss.backward()
        grads.append(m.vocab.grad.clone())
        losses.append(loss.item())
    assert losses[0] == losses[1] and np.isfinite(losses[0])
    picked = torch.zeros(W, dtype=torch.bool)
    picked[plan.words] = True
    assert ((grads[0] - grads[1]).norm(dim=-1)[picked] > 0).all() and torch.allclose(grads[0][~picked], grads[1][~picked], rtol=0, atol=1e-9)
    with pytest.raises(RuntimeError):
        with standing(m, rows):
            raise RuntimeError
    assert "vectors" not in m.__dict__ and m.vectors().shape == (VOCAB + W, m.c.dw)
    m.eval()
    assert m.table().shape[0] == m.table(read=True).shape[0] == VOCAB + W
    save(m, tmp_path)
    vocab, ck = torch.load(tmp_path / "vocab.pt"), torch.load(tmp_path / "model.pt")
    assert vocab["vectors"].shape == (W, m.c.dw - m.c.id_dim) and set(ck["model"]) == {k for k in m.state_dict() if k != "vocab"}
    assert torch.equal(load(tmp_path / "model.pt").vectors(), m.vectors())


def test_the_workers_scan_reads_what_training_read_and_draws_nothing(batches):
    """(20 November: a third review of the speed, item E) What a training step reads from its batch on the CPU is read in the
    loader's workers (`slm.data.Scan`), from the batch as drawn: the same fields as train.py's own reads (written out below as
    it had them), for task batches of both stages and for batches of stories; a stream with the scan draws the same batches
    as one without, in the same order. And `draw` given no thoughts where none is a token, and no sheets where none is loaded
    (a batch of stories), makes the plan it makes from them: every field to the bit."""
    from slm.data import Scan, afar, chunks_used, fed, loads, pointed
    from slm.tasks import KINDS
    story = "Once upon a time there was a dog.\nThe dog had a ball.\nIt ran and ran in the park all day long, and then it slept."
    corpus = [story, story.upper(), story[::-1]]
    keep = torch.ones(len(KINDS))
    keep[KINDS.index("story")] = 0.0  # train.py --explore story=0: batches of stories are `rest`
    tasks.REACH, tasks.FIT = STEPS, None
    try:
        plain = Batches(3, 2048, [256, 512], 128, WORDS, corpus, 0.5)
        settings = [dict(chunk=128, passes=3, swap=True, unforced=KINDS.index("story"), calmable=keep < 1),
                    dict(chunk=128, passes=None, swap=False, unforced=None, calmable=torch.ones(len(KINDS), dtype=torch.bool))]
        streams = [iter(plain)] + [iter(Batches(3, 2048, [256, 512], 128, WORDS, corpus, 0.5, scan=Scan(**s))) for s in settings]
        mixed = []
        for _ in range(8):
            a, *withs = (next(it) for it in streams)
            assert all(len(w) == 4 and all(torch.equal(x, y) for x, y in zip(a, w[:3])) for w in withs)  # the same draws
            mixed.append((a, [w[3] for w in withs]))
    finally:
        tasks.REACH, tasks.FIT = STEPS, None
    kinds = [bool(((conv[:, 2] == KINDS.index("story")) | (conv[:, 3] == 0)).all()) for (conv, _, _), _ in mixed]
    assert any(kinds) and not all(kinds), "stories and tasks both"
    for batch, gots in [(b, [Scan(**s)(*b) for s in settings]) for b in batches] + mixed:
        conv, sheets, load_at = batch
        for s, got in zip(settings, gots):
            unforced, calmable = [s["unforced"]] if s["unforced"] is not None else [], s["calmable"]  # train.py's reads until then:
            used, rows, held = chunks_used(sheets, s["chunk"]), pointed(conv), loads(load_at)
            story = s["swap"] and bool(((conv[:, 2] == KINDS.index("story")) | (conv[:, 3] == 0)).all())
            far = afar(conv, s["passes"]) if s["passes"] is not None else None
            rest = bool(unforced) and bool(((conv[:, 2] == unforced[0]) | (conv[:, 3] == 0)).all())
            quiet = bool(calmable[conv[:, 2].long()].any())
            feeding = fed(conv)
            assert got["used"] == used and got["story"] == story and got["rest"] == rest and got["quiet"] == quiet
            assert all(torch.equal(got[k], t) for k, t in (("rows", rows), ("held", held), ("feeding", feeding)))
            assert (got["far"] is None) == (far is None) and (far is None or torch.equal(got["far"], far))
            assert got["thinks"] == bool((unpack(conv)[0] >= 0).any())
    stories = [b for b, gots in mixed if gots[0]["rest"]]
    assert stories and all(not gots[0]["thinks"] and len(gots[0]["held"]) == 0 for b, gots in mixed if gots[0]["rest"])
    for batch in stories + [b for b in batches if bool((unpack(b[0])[0] >= 0).any())][:1]:
        conv, sheets, load_at = batch
        idx, thoughts = conv[:, 0].long(), unpack(conv)[0].long()
        bare = torch.full_like(thoughts, -1), torch.full_like(load_at, -1)  # (on a task batch: none of its thoughts, none of its loads)
        for th, at in ((thoughts, load_at),) if (thoughts < 0).all() else ((bare[0], bare[1]),):
            for asked_first in (True, False):
                full = draw(idx, conv[:, 1] > 0, th, sheets.long(), at, W, K, 0.5, 0.95, torch.Generator().manual_seed(1), 64, asked_first, 16)
                none = draw(idx, conv[:, 1] > 0, None, None, None, W, K, 0.5, 0.95, torch.Generator().manual_seed(1), 64, asked_first, 16)
                for f in ("words", "real", "a", "u", "lut", "eligible", "blind", "tag"):
                    assert torch.equal(getattr(full, f), getattr(none, f)), f
                assert full.whole == none.whole


def test_a_lists_endings_are_never_swapped(batches):
    """(21 November, D173) A list with endings ("-s", slm.tok.ENDINGS) gives `draw` their columns as `fixed`: an ending is
    no word to stand in for, so it is never eligible; the other words are drawn as without it (the same generator draws)."""
    for batch in batches[:3]:
        plan, _, _ = swapped(batch)
        took = plan.words[plan.real]
        assert len(took) >= 4
        fixed = torch.zeros(W, dtype=torch.bool)
        fixed[took[:3]] = True
        conv, sheets, load_at = batch
        idx, thoughts = conv[:, 0].long(), unpack(conv)[0].long()
        again = draw(idx, conv[:, 1] > 0, thoughts, sheets.long(), load_at, W, K, 0.5, 0.95, torch.Generator().manual_seed(0), 64, True, 0,
                     fixed=fixed)
        assert torch.equal(again.eligible, plan.eligible & ~fixed)
        assert not set(again.words[again.real].tolist()) & set(took[:3].tolist())
        assert set(took[3:].tolist()) <= set(again.words[again.real].tolist())
