"""Unit tests for untied input/output vocabulary tables (`Config.untied_vocab=True`)."""
import torch

from slm.model import Config, SLM, load, save
from slm.swap import draw, standing
from slm.tok import ASST, BOS, USER, VOCAB, Vocab


def _cfg(**kw):
    base = dict(
        d=32, n_head=4, kv_heads=2, mlp=64,
        n_pre=1, n_loop=1, coda=1, chunk=8, max_loops=3, cap=6,
        dk=16, dv=16, expand=32, active=4, near=False, mem_pre_loop=True,
        words=16, dw=32, id_dim=8, in_proj=True, small_emb=True,
        untied_vocab=True, feed=True, slots=2, point=8, ahead=True, nowhere=True,
        fed_once=True, qk_norm=True,
    )
    base.update(kw)
    return Config(**base)


def test_untied_vocab_zero_base_params_and_independent_grads():
    torch.manual_seed(0)
    m_tied = SLM(_cfg(untied_vocab=False))
    m_untied = SLM(_cfg(untied_vocab=True))
    assert m_tied.n_params() == m_untied.n_params(), "untied_vocab must add 0 base weights"
    assert hasattr(m_untied, "vocab_in") and m_untied.vocab_in.shape == m_untied.vocab.shape

    m_untied.tok = Vocab([f"w{chr(97 + i)}" for i in range(16)])
    idx = torch.randint(VOCAB, VOCAB + 16, (2, 16))
    w = torch.ones_like(idx, dtype=torch.float32)
    think = torch.zeros_like(idx, dtype=torch.bool)
    loss, _ = m_untied.loss(idx, w, think, p_seq=0.0, p_think=0.0, rest=True)
    loss.backward()
    assert m_untied.vocab.grad is not None and m_untied.vocab.grad.abs().sum() > 0
    assert m_untied.vocab_in.grad is not None and m_untied.vocab_in.grad.abs().sum() > 0
    assert not torch.allclose(m_untied.vocab.grad, m_untied.vocab_in.grad)


def test_untied_vocab_swap_training_and_save_load_roundtrip(tmp_path):
    torch.manual_seed(1)
    m = SLM(_cfg(untied_vocab=True))
    m.tok = Vocab([f"word{chr(97 + i)}" for i in range(16)])

    idx = torch.tensor([
        [BOS, USER, VOCAB + 0, VOCAB + 1, ASST, VOCAB + 0, VOCAB + 2, VOCAB + 1],
        [BOS, USER, VOCAB + 3, VOCAB + 4, ASST, VOCAB + 3, VOCAB + 5, VOCAB + 4],
    ], dtype=torch.long)
    said = torch.zeros_like(idx, dtype=torch.bool)
    said[:, 5:] = True
    gen = torch.Generator().manual_seed(42)
    plan = draw(idx, said, None, None, None, 16, 4, 1.0, 1.0, gen, 32 - 8, asked_first=True, tag=8)
    idx_sw = plan.remap(idx)
    w = torch.ones_like(idx, dtype=torch.float32) * ~plan.blind
    think = torch.zeros_like(idx, dtype=torch.bool)

    with standing(m, plan.rows(m.vocab, m.id_scale), plan.rows(m.vocab_in, m.id_scale)):
        loss, _ = m.loss(idx_sw, w, think, p_seq=0.0, p_think=0.0, rest=True)
    loss.backward()
    assert m.vocab.grad is not None and m.vocab_in.grad is not None
    assert m.vocab.grad[plan.words[plan.real]].abs().sum() > 0
    assert m.vocab_in.grad[plan.words[plan.real]].abs().sum() > 0

    # Save/load + fp64 forward vs step/prefill parity
    m.eval()
    save(m, str(tmp_path))
    m2 = load(str(tmp_path / "model.pt"))
    assert m2.c.untied_vocab is True
    assert torch.equal(m.vocab, m2.vocab)
    assert torch.equal(m.vocab_in, m2.vocab_in)
    assert torch.equal(m.table(read=False), m2.table(read=False))
    assert torch.equal(m.table(read=True), m2.table(read=True))
    assert not torch.allclose(m2.table(read=True), m2.table(read=False))

    m64 = m2.double()
    with torch.no_grad():
        fwd_l, fwd_i = m64.forward(idx, overlay=True, thr=0.5)
        st = m64.init_state(2, torch.device("cpu"))
        took = m64.prefill(idx[:, :4], st, overlay=True)
        assert took == 4
        step_l = torch.stack([m64.step(idx[:, t], st, overlay=True, thr=0.5) for t in range(4, 8)], 1)
        assert torch.allclose(step_l, fwd_l[:, 4:], atol=1e-10)
        assert int(st["passes"]) == int(fwd_i["passes"])


def test_untied_vocab_save_swa_roundtrip(tmp_path):
    from train import save_swa
    torch.manual_seed(2)
    m = SLM(_cfg(untied_vocab=True))
    m.tok = Vocab([f"w{chr(97 + i)}" for i in range(16)])
    swa_sum = {k: v.detach().float().cpu() * 2.0 for k, v in m.state_dict().items() if v.is_floating_point()}
    save_swa(m, swa_sum, 2, tmp_path / "swa")
    m2 = load(str(tmp_path / "swa" / "model.pt"))
    assert m2.c.untied_vocab is True
    assert torch.allclose(m.vocab, m2.vocab, atol=1e-6)
    assert torch.allclose(m.vocab_in, m2.vocab_in, atol=1e-6)
