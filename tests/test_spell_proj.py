"""CPU unit tests for D320 SpellEncoder folded byte / positional-character projection."""
from pathlib import Path
import tempfile

import pytest
import torch

import train as tr
from slm.model import SLM, Config, SpellEncoder, grow, load, save
from slm.swap import draw, standing
from slm.tok import VOCAB, Vocab


def _mini_vocab():
    # Includes anagrams ("cat", "tac", "act"), double-letter contrast ("strawberry", "strawbery"),
    # and a >20-byte word to verify prefix+suffix truncation.
    words = [
        "cat", "tac", "act", "strawberry", "strawbery", "in", "into",
        "supercalifragilisticexpialidocious", "apple", "pear", "red", "blue",
        "north", "south", "east", "west",
    ]
    return Vocab(words)


def _mini_unigram_vocab():
    # Band 0 (gap): 2 pieces, Band 1 (cont): includes b"in" and b"cat", Band 2 (word-start): includes b"in" and b"cat"
    pieces = [b"  ", b"->", b"in", b"cat", b"tac", b"in", b"cat", b"strawberry", b"strawbery", b"supercalifragilisticexpialidocious"]
    scores = [-2.0] * len(pieces)
    lex_min_id = VOCAB + 2
    word_min_id = VOCAB + 5
    return Vocab.unigram(pieces, scores, lex_min_id=lex_min_id, word_min_id=word_min_id, use_cpp=False)


def _mini_cfg(tok, spell_dim=0, spell_out=False, untied_vocab=True, id_dim=16):
    return Config(
        d=64, n_head=4, head=16, kv_heads=2, mlp=128, n_pre=1, n_loop=1, coda=1,
        coda_n_head=2, coda_kv_heads=1, coda_mlp=128, max_loops=3, chunk=16,
        dk=32, dv=16, expand=64, active=8, small_emb=True,
        words=len(tok), dw=64, in_proj=True, untied_vocab=untied_vocab,
        id_dim=id_dim, id_scale=1.0, qk_norm=True, relu2=True,
        fed_once=True, mem_gate=True, feed=True, point=16, ahead=True,
        nowhere=True, after_spot=True,
        spell_dim=spell_dim, spell_out=spell_out,
    )


def test_exact_a7_param_counts_and_optimizer_routing():
    from slm.layers import MoEMLP
    tok_path = Path(__file__).resolve().parents[1] / "runs/diag/words/unigram24k-mix18.json"
    if not tok_path.exists():
        pytest.skip("unigram24k-mix18.json not present")
    tok = Vocab.load_file(tok_path, use_cpp=False)
    cfg_path = str(Path(__file__).resolve().parents[1] / "configs/train.json")

    a0 = tr.parse_args(["--config", cfg_path, "--spell-dim", "0", "--no-spell-out", "--spell-slots", "1"])
    c0 = tr.build_config(a0, tok)
    m0 = SLM(c0)

    a1 = tr.parse_args(["--config", cfg_path, "--spell-dim", "128", "--no-spell-out", "--spell-slots", "1"])
    c1 = tr.build_config(a1, tok)
    m1 = SLM(c1)

    a2 = tr.parse_args(["--config", cfg_path, "--spell-slots", "1"])
    c2 = tr.build_config(a2, tok)
    m2 = SLM(c2)

    a4 = tr.parse_args(["--config", cfg_path])
    c4 = tr.build_config(a4, tok)
    m4 = SLM(c4)

    assert c4.n_head == 8 and c4.head == 128 and c4.kv_heads == 4
    assert c4.coda_n_head == 8 and c4.coda_kv_heads == 4
    assert c4.spell_dim == 128 and c4.spell_out is True and c4.spell_slots == 4
    assert c4.sg_pre_norm is True and c4.moe_center_logits is True
    assert m1.n_params() - m0.n_params() == 94_561
    assert m2.n_params() - m0.n_params() == 252_258
    assert m4.n_params() - m2.n_params() == 393_600
    assert m0.n_params() == 57_908_220
    assert m1.n_params() == 58_002_781
    assert m2.n_params() == 58_160_478
    assert m4.n_params() == 58_554_078
    inact = sum((getattr(mod, "total_experts", mod.n_experts) - mod.top_k) * 2 * mod.d * mod.expert_dim
                for mod in m4.modules() if isinstance(mod, MoEMLP))
    assert m4.n_params() - inact == 30_242_526

    # All spell.* parameters must go to AdamW (never Muon)
    _, opt_names, _, _ = tr.build_optimizer(m4, a4, "cpu")
    muon_names = set(opt_names[1][0])
    adam_names = set(opt_names[0][0]) | set(opt_names[0][1])
    spell_names = {n for n, _ in m4.named_parameters() if n.startswith("spell.")}
    assert spell_names and not (spell_names & muon_names)
    assert spell_names <= adam_names


def test_spell_encoder_order_count_and_band_sensitivity():
    tok = _mini_unigram_vocab()
    torch.manual_seed(0)
    m = SLM(_mini_cfg(tok, spell_dim=32, spell_out=True))
    m.tok = tok
    feat = m._spell_features()
    assert feat.shape == (len(tok), 32 + SpellEncoder.CHAR_DIM + SpellEncoder.LEN_DIM + SpellEncoder.WS_DIM)
    assert torch.isfinite(feat).all()

    # Band 1 "in" (idx 2) vs Band 2 "in" (idx 5) must differ via ws_emb
    assert not torch.allclose(feat[2], feat[5], atol=1e-4)
    # Anagrams "cat" (idx 3) vs "tac" (idx 4) must differ via positional binding + Conv1d
    assert not torch.allclose(feat[3], feat[4], atol=1e-4)
    # Letter count "strawberry" (idx 7) vs "strawbery" (idx 8) must differ
    assert not torch.allclose(feat[7], feat[8], atol=1e-4)
    # >20-byte word (idx 9) handled cleanly with non-zero mask of length MAX_LEN
    assert int(m.word_lens[9].item()) == SpellEncoder.MAX_LEN
    assert int(m.word_mask[9].sum().item()) == SpellEncoder.MAX_LEN
    # Padding byte row stays exact zero
    assert torch.equal(m.spell.byte_emb.weight[256], torch.zeros(SpellEncoder.CHAR_DIM))


@pytest.mark.parametrize("spell_out", [False, True])
@pytest.mark.parametrize("untied_vocab", [True, False])
def test_gradient_flow_with_and_without_swap(spell_out, untied_vocab):
    tok = _mini_vocab()
    torch.manual_seed(7)
    m = SLM(_mini_cfg(tok, spell_dim=32, spell_out=spell_out, untied_vocab=untied_vocab))
    m.tok = tok
    m.train()

    # Build a small batch containing word tokens >= VOCAB
    idx = torch.tensor([
        [VOCAB + 0, VOCAB + 1, VOCAB + 2, VOCAB + 3, VOCAB + 4, VOCAB + 5, VOCAB + 6, VOCAB + 7,
         VOCAB + 0, VOCAB + 1, VOCAB + 2, VOCAB + 3, VOCAB + 4, VOCAB + 5, VOCAB + 6, VOCAB + 7],
        [VOCAB + 8, VOCAB + 9, VOCAB + 10, VOCAB + 11, VOCAB + 12, VOCAB + 13, VOCAB + 14, VOCAB + 15,
         VOCAB + 8, VOCAB + 9, VOCAB + 10, VOCAB + 11, VOCAB + 12, VOCAB + 13, VOCAB + 14, VOCAB + 15],
    ], dtype=torch.long)
    mask = torch.zeros_like(idx, dtype=torch.float32)
    mask[:, 8:] = 1.0
    think = torch.zeros_like(idx, dtype=torch.bool)
    think[:, 7:-1] = True

    # 1) Plain loss backward
    m.zero_grad()
    loss, _ = m.loss(idx, mask, think)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        if name.startswith("spell."):
            assert p.grad is not None and p.grad.abs().sum().item() > 0, f"missing/zero grad on {name}"

    # 2) Swap training (standing) backward
    gen = torch.Generator().manual_seed(123)
    plan = draw(idx, mask > 0, None, None, None, len(tok), 4, 1.0, 1.0, gen, m.c.dw - m.c.id_dim, True, m.c.id_dim)
    idx_r = plan.remap(idx)
    m.zero_grad()
    _sp_out = m.spell_delta(read=False, rows=plan.words)
    _sp_in = m.spell_delta(read=True, rows=plan.words)
    _v_in = m.vocab_in if untied_vocab else m.vocab
    with standing(m, plan.rows(m.vocab, m.id_scale, extra=_sp_out), plan.rows(_v_in, m.id_scale, extra=_sp_in)):
        # Verify swapped input rows match unswapped ideas to the bit (same idea, fresh tag)
        vecs_in = m.vectors(read=True)
        for k in range(len(plan.words)):
            w_idx = int(plan.words[k].item())
            assert torch.allclose(vecs_in[VOCAB + len(tok) + k, :-m.c.id_dim], vecs_in[VOCAB + w_idx, :-m.c.id_dim], atol=1e-6)
        vecs_out = m.vectors(read=False)
        for k in range(len(plan.words)):
            w_idx = int(plan.words[k].item())
            assert torch.allclose(vecs_out[VOCAB + len(tok) + k, :-m.c.id_dim], vecs_out[VOCAB + w_idx, :-m.c.id_dim], atol=1e-6)
        loss_s, _ = m.loss(idx_r, mask, think)
    assert torch.isfinite(loss_s)
    loss_s.backward()
    for name, p in m.named_parameters():
        if name.startswith("spell."):
            assert p.grad is not None and p.grad.abs().sum().item() > 0, f"missing/zero swap grad on {name}"


@pytest.mark.parametrize("spell_out", [False, True])
def test_table_cache_save_load_grow_and_forward_step_parity(spell_out):
    tok = _mini_vocab()
    torch.manual_seed(11)
    m = SLM(_mini_cfg(tok, spell_dim=32, spell_out=spell_out))
    m.tok = tok
    m.eval()

    # Count SpellEncoder.features calls: repeated eval table() calls must hit cache (0 recomputes)
    calls = [0]
    orig_feat = m.spell.features
    def counted(*args, **kwargs):
        calls[0] += 1
        return orig_feat(*args, **kwargs)
    m.spell.features = counted

    with torch.no_grad():
        t1 = m.table(read=True)
        t2 = m.table(read=True)
        assert t1 is t2
        assert calls[0] == 1
        o1 = m.table(read=False)
        o2 = m.table(read=False)
        assert o1 is o2
        assert calls[0] == (2 if spell_out else 1)

        # In-place mutation of a spell weight invalidates cache immediately
        m.spell.scale_in.add_(0.05)
        t3 = m.table(read=True)
        assert not torch.equal(t1, t3)
        assert calls[0] == (3 if spell_out else 2)

    m.spell.features = orig_feat

    # forward vs prefill+step parity
    idx = torch.tensor([[VOCAB + 0, VOCAB + 1, VOCAB + 2, VOCAB + 3] * 4], dtype=torch.long)
    with torch.no_grad():
        logits_f, _ = m(idx, overlay=True)
        st = m.init_state(1, idx.device)
        m.prefill(idx[:, :-1], st)
        logits_s = m.step(idx[:, -1], st)
        assert torch.allclose(logits_f[0, -1], logits_s[0], atol=1e-4, rtol=1e-4)

    # save / load round-trip preserves exact logits & rebuilds non-persistent byte buffers from vocab.pt
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        ck = torch.load(Path(td) / "model.pt", map_location="cpu")
        assert "word_bytes" not in ck["model"]
        assert "spell.byte_emb.weight" in ck["model"]
        m_loaded = load(str(Path(td) / "model.pt"), device="cpu")
        with torch.no_grad():
            logits_l, _ = m_loaded(idx, overlay=True)
        assert torch.allclose(logits_f, logits_l, atol=1e-6)

    # grow() adds new words and populates their byte buffers cleanly
    m_grown = grow(m, ["banana", "anaban"], like=8, noise=0.1)
    assert m_grown.word_bytes.shape == (len(tok) + 2, SpellEncoder.MAX_LEN)
    f_grown = m_grown._spell_features()
    assert not torch.allclose(f_grown[-2], f_grown[-1], atol=1e-4)
