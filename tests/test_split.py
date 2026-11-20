"""The split table (`Config.id_dim`, from 19 November the table of a new model: train.py's `TABLE`): a word's row is its
idea (`vocab`, learned, saved in vocab.pt) followed by its name tag (`word_ids`, made from its spelling by `hash_id`, a
buffer, never saved) times the tag's length (`id_scale`, a buffer: fixed, saved with the weights, not a base weight)."""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slm.model import SLM, Config, grow, hash_id, load, save, unit_tags
from slm.tok import PAD, VOCAB, Vocab

WORDS = Vocab(Path(__file__).parent.parent.joinpath("slm/words.txt").read_text().split())
SPLIT = dict(dw=80, id_dim=32)


def small(**kw):
    return Config(d=48, n_head=4, mlp=96, chunk=16, dk=32, dv=16, max_loops=3, **kw)


def split_model(words=("sun", "is", "yellow", "cat", "dog"), seed=0, **kw):
    torch.manual_seed(seed)
    m = SLM(small(words=len(words), small_emb=True, in_proj=True, **SPLIT, **kw))
    m.tok = Vocab(list(words))
    return m


def test_a_new_model_has_the_split_table_and_swap_training():
    """What train.py builds with no options: rows 80 wide, the last 32 a name tag of length `Config.id_scale`, and swap
    training of 64 rows a batch: 1,013,855 base weights, 9,728 more than the table of before (16 more numbers a row for
    the 272 byte and protocol rows and through `word` and `word_in`; from 20 November 1,014,024 with E2's read gate, d + 1
    weights; then the user's design, 1,400,104); the tags and their length are buffers. --id-dim 0
    is the tree before (64 wide, no swap); a checkpoint keeps its own table and refuses another."""
    from slm.tasks import SLOTS, STEPS
    from train import BASE, SWAP, TABLE, word_table
    assert TABLE == SPLIT and SWAP == 64 and Config.dw == 64 and Config.id_dim == 0  # Config's own: the checkpoints of before
    assert Config.id_scale == 1.0  # the tag's length of a new model (exp-mxh-sf)
    s = Config.id_scale
    assert word_table() == (80, 32, s, 64) and word_table(swap=0) == (80, 32, s, 0) and word_table(id_scale=0.25) == (80, 32, 0.25, 64)
    assert word_table(id_dim=0) == (64, 0, s, 0) == word_table(id_dim=0, dw=64, swap=0) == word_table(words=False)
    assert word_table(id_dim=0, swap=8) == (64, 0, s, 8)
    with pytest.raises(AssertionError):
        word_table(id_dim=0, id_scale=0.5)  # no tag, no tag length
    had = SimpleNamespace(c=replace_c(dw=80, id_dim=32, id_scale=0.0773))
    assert word_table(old=had) == (80, 32, 0.0773, 64) and word_table(80, 32, 0.0773, 0, old=had) == (80, 32, 0.0773, 0)
    before = SimpleNamespace(c=Config())
    assert word_table(old=before) == (64, 0, s, 0)
    for bad in (dict(dw=64), dict(id_dim=0), dict(id_scale=1.0)):
        with pytest.raises(AssertionError):
            word_table(old=had, **bad)
    with pytest.raises(AssertionError):
        word_table(old=before, id_scale=1.0)
    built = dict(n_pre=2, dk=168, no_m=True, after_spot=True, qk_norm=True, fed_once=True, small_emb=True, expand=4096, words=len(WORDS), in_proj=True, head=32, kv_heads=2, mlp=408, max_loops=STEPS + 1, cap=100,
                 slots=SLOTS, feed=True, point=32, ahead=True, nowhere=True)
    new, old = SLM(Config(**built, **SPLIT)), SLM(Config(**built))
    assert old.n_params() == 1_004_127 and new.n_params() == 1_013_855 == 1_004_127 + VOCAB * 16 + 2 * 16 * 168
    assert SLM(Config(**{**built, "mem_gate": True}, **SPLIT)).n_params() == 1_014_024 == 1_013_855 + 168 + 1  # what train.py built from 20 November
    assert SLM(Config(**{**built, **BASE, "mlp": 384}, **SPLIT)).n_params() == 1_400_104  # the user's design (D143): what train.py builds
    assert tuple(new.vocab.shape) == (len(WORDS), 48) and tuple(new.word_ids.shape) == (len(WORDS), 32) and float(new.id_scale) == s
    assert "id_scale" not in dict(new.named_parameters()) and {"word_ids", "id_scale"} <= dict(new.named_buffers()).keys()
    assert new.n_params() + new.vocab.numel() == sum(p.numel() for p in new.parameters())


def replace_c(**kw):
    from dataclasses import replace
    return replace(Config(words=5, small_emb=True), **kw)


def test_a_name_tag_is_made_from_the_spelling_alone():
    """A tag is a unit vector made from blake2b of the spelling: the same numbers on every machine and in every version
    (pinned here), different for different words; past 32 numbers further digests are read; `unit_tags` makes a tag from
    integers as `hash_id` makes one from a hash's (swap training's fresh tags)."""
    cat = hash_id("cat", 32)
    assert cat[:3] == pytest.approx([-0.22696014986, -0.251636124304, -0.157488196196], abs=1e-11)
    assert hash_id("exceptional", 32)[0] == float.fromhex("0x1.f9ac979335ea9p-3")
    words = ["cat", "exceptional", "sandra", "zzqzz", "a"]
    tags = [hash_id(w, 32) for w in words]
    assert all(abs(sum(x * x for x in t) - 1) < 1e-12 for t in tags) and len({tuple(t) for t in tags}) == len(words)
    first = torch.tensor(hash_id("cat", 40)[:32], dtype=torch.float64)
    assert torch.allclose(first / first.norm(), torch.tensor(cat, dtype=torch.float64), rtol=0, atol=1e-12)
    import hashlib
    data = hashlib.blake2b(b"slm-id-v1:cat", digest_size=64).digest()
    assert torch.equal(unit_tags(torch.tensor([int.from_bytes(data[2 * i:2 * i + 2], "big") for i in range(32)])), torch.tensor(cat))
    m = split_model()
    assert torch.equal(m.word_ids[3], torch.tensor(cat)) and torch.equal(m.vectors()[VOCAB + 3, 48:], m.id_scale * torch.tensor(cat))


def test_save_and_load_keep_the_tags_out_and_their_length_in(tmp_path):
    """vocab.pt holds the words and their ideas (48 wide); model.pt the tags' length, in the state dict alone (so that the
    code of the tests code-sp / code-sf loads it as well), and no tags; the model loaded is the one saved, to the bit (the
    tags made again from the words)."""
    m = split_model(id_scale=0.5)
    with torch.no_grad():
        m.vocab.mul_(1.5)
    save(m, tmp_path)
    vocab, ck = torch.load(tmp_path / "vocab.pt"), torch.load(tmp_path / "model.pt")
    assert set(vocab) == {"words", "vectors"} and vocab["vectors"].shape == (5, 48) and "word_ids" not in ck["model"]
    assert float(ck["model"]["id_scale"]) == 0.5 and "id_scale" not in ck["cfg"] and ck["cfg"]["id_dim"] == 32 and ck["cfg"]["dw"] == 80
    back = load(tmp_path / "model.pt")
    idx = torch.tensor([back.tok.enc("sun is yellow cat dog") + [PAD] * 11])
    assert torch.equal(back.vectors(), m.vectors()) and torch.equal(back.table(), m.eval().table()) and float(back.id_scale) == 0.5 == back.c.id_scale
    assert torch.equal(back(idx)[0], m(idx)[0])


def test_checkpoints_of_before_load_as_they_were(tmp_path):
    """A checkpoint from before 19 November has neither `id_dim` nor `id_scale` in its cfg: it loads as the table it is. One
    of the tests code-sp / code-sf has no `id_scale` in its cfg and holds the tag's length as a weight in its state dict
    (exp-mxh-st-g0: 0.0773 learned): it loads with its own, into the buffer, and its cfg is told. A cfg is saved without
    the tag's length, so that the code of before loads a table without tags too."""
    torch.manual_seed(0)
    m = SLM(small(words=3, small_emb=True, in_proj=True))
    m.tok = Vocab(["sun", "is", "yellow"])
    save(m, tmp_path)
    ck = torch.load(tmp_path / "model.pt")
    assert "id_scale" not in ck["cfg"] and ck["cfg"]["id_dim"] == 0
    del ck["cfg"]["id_dim"]
    torch.save(ck, tmp_path / "model.pt")
    back = load(tmp_path / "model.pt")
    idx = torch.tensor([back.tok.enc("sun is yellow") + [PAD] * 13])
    assert back.c.id_dim == 0 and "id_scale" not in back.state_dict() and back.vocab.shape == (3, 64)
    assert torch.equal(back(idx)[0], m.eval()(idx)[0])

    s = split_model()
    test = tmp_path / "sp"
    test.mkdir()
    save(s, test)
    ck = torch.load(test / "model.pt")
    ck["model"]["id_scale"] = torch.nn.Parameter(torch.tensor(0.0773)).detach()  # as code-sp saved its learned weight
    torch.save(ck, test / "model.pt")
    back = load(test / "model.pt")
    assert float(back.id_scale) == float(torch.tensor(0.0773)) == back.c.id_scale and "id_scale" not in dict(back.named_parameters())
    with torch.no_grad():
        s.id_scale.fill_(0.0773)
    idx = torch.tensor([back.tok.enc("sun is yellow cat dog") + [PAD] * 11])
    assert torch.equal(back.vectors(), s.vectors()) and torch.equal(back(idx)[0], s.eval()(idx)[0])


def test_grow_gives_a_new_word_the_tag_of_its_spelling(tmp_path):
    """`grow` on a split table: the words it had keep their ideas and tags, a new word's idea starts as `grow` starts a
    vector and its tag is the hash of its spelling; the tag's length is kept; saved and loaded, the grown model is the same."""
    m = split_model(id_scale=0.5).eval()
    more = grow(m, ["moon", "is", "pale", "moon"])
    assert more.tok.words == ["sun", "is", "yellow", "cat", "dog", "moon", "pale"] and more.c.words == 7 and more.n_params() == m.n_params()
    assert torch.equal(more.vocab[:5], m.vocab) and more.vocab.shape == (7, 48) and float(more.id_scale) == 0.5
    assert torch.equal(more.word_ids[:5], m.word_ids) and torch.equal(more.word_ids[5:], torch.tensor([hash_id("moon", 32), hash_id("pale", 32)]))
    save(more, tmp_path)
    back = load(tmp_path / "model.pt")
    idx = torch.tensor([more.tok.enc("sun is pale moon") + [PAD] * 12])
    assert back.tok.words == more.tok.words and torch.equal(back.vectors(), more.vectors()) and torch.equal(back(idx)[0], more(idx)[0])


def test_the_tags_and_their_length_do_not_train():
    """A loss through the table moves the ideas; the tags and their length have no gradient and stay through a step."""
    m = split_model().train()
    idx = torch.tensor([[1, 2] + [VOCAB + i % 5 for i in range(30)]])
    logits, _ = m(idx)
    torch.nn.functional.cross_entropy(logits[0, :-1], idx[0, 1:]).backward()
    assert float(m.vocab.grad.abs().sum()) > 0 and m.word_ids.grad is None and m.id_scale.grad is None
    before = m.word_ids.clone(), m.id_scale.clone()
    torch.optim.AdamW(m.parameters(), lr=1e-2).step()
    assert torch.equal(m.word_ids, before[0]) and torch.equal(m.id_scale, before[1])


def test_one_idea_two_words_differ_in_the_tag_alone():
    """Two words given one idea have rows that agree in the idea to the bit and differ in the tag, and the tables the
    model scores and reads with tell them apart. The projected table, kept outside training, is made again when the
    tag's length changes."""
    m = split_model().eval()
    with torch.no_grad():
        m.vocab[4] = m.vocab[3]
        a, b = m.vectors()[VOCAB + 3], m.vectors()[VOCAB + 4]
    assert torch.equal(a[:48], b[:48]) and (a[48:] - b[48:]).norm() > 0.1 and math.isclose(float(a[48:].norm()), float(m.id_scale), rel_tol=1e-6)
    for read in (False, True):
        t = m.table(read)
        assert (t[VOCAB + 3] - t[VOCAB + 4]).norm() > 0.01
    with torch.no_grad():
        first = m.table().clone()
        m.id_scale.mul_(2)
        second = m.table()
    assert not torch.equal(first, second) and torch.equal(second[:VOCAB], first[:VOCAB])
