"""Tests for U1-H (observable pass-0 entropy exploration + random easy calibration + calm-only PonderNet)."""
import pytest
import torch

from slm.model import Config, SLM, load
from slm.objectives import _ponder
from slm.tok import ASST, EOT, USER, Vocab
from tests.test_u2 import _mini


def test_ponder_pushes_open_when_later_pass_wins_and_closed_when_pass0_wins():
    # Pass 0 ce=2.0, Pass 1 ce=1.0, beta=0.1 -> cost=[2.0, 1.1] -> pass 1 wins by 0.9 nats!
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=torch.float64, requires_grad=True)  # (P=2, N=2)
    cost = torch.tensor([[2.0, 0.5], [1.1, 0.6]], dtype=torch.float64)  # tok 0: pass 1 wins; tok 1: pass 0 wins
    ran = torch.ones(2, 2, dtype=torch.bool)
    w = torch.ones(2, dtype=torch.float64)
    loss = _ponder(logits, cost, ran, w)
    assert loss > 0
    loss.backward()
    # Decreasing stop logit at pass 0 opens the gate -> grad > 0 pushes logit down (open) on tok 0!
    assert logits.grad[0, 0] > 0
    # Increasing stop logit at pass 0 closes the gate -> grad < 0 pushes logit up (closed) on tok 1!
    assert logits.grad[0, 1] < 0


def test_u1h_story_batch_no_target_peek_and_task_batch_untouched():
    m = _mini(max_loops=4, cap=8, ponder_calm=0.05, explore_ent=0.2, explore_rand=0.1, pass0_full=1)
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0], idx[:, 4], idx[:, 28] = USER, ASST, EOT
    # Make positions vary so entropies differ cleanly
    idx[:, 5:28] = torch.randint(ord("a"), ord("z"), (B, 23))
    w = torch.zeros(B, T, dtype=torch.float64)
    w[:, 5:29] = 1.0
    think = torch.nn.functional.pad(w[:, 1:], (0, 1)) > 0
    calm = torch.ones(B, T, dtype=torch.bool)

    # Force halt closed so ONLY explore_ent + explore_rand run passes 1..2
    with torch.no_grad():
        m.halt.bias.fill_(5.0)
    torch.manual_seed(0)
    m.zero_grad()
    loss, st = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.05)
    assert torch.isfinite(loss)
    assert "u1_ent" in st and "u1_rand" in st and "u1_open" in st
    assert int(st["u1_ent"]) > 0
    loss.backward()
    assert m.halt.weight.grad is not None and m.halt.weight.grad.abs().max() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

    # Task batch (rest=False, calm=None) must match an identical model with U1-H flags off to 0.0!
    m0 = _mini(max_loops=4, cap=8)
    m0.load_state_dict(m.state_dict())
    torch.manual_seed(5)
    l_u1, s_u1 = m.loss(idx, w, think, p_seq=1.0, p_think=1.0)
    torch.manual_seed(5)
    l_0, s_0 = m0.loss(idx, w, think, p_seq=1.0, p_think=1.0)
    assert "u1_ent" not in s_u1
    assert abs(l_u1.item() - l_0.item()) == 0.0


def test_u1h_cli_roundtrip(tmp_path, monkeypatch):
    import train
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    out = tmp_path / "u1h"
    train.main(["--out", str(out), "--steps", "2", "--second-at", "1", "--eval-every", "2",
                "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
                "--no-compile", "--seed", "0",
                "--ponder-calm", "0.05", "--explore-ent", "0.1", "--explore-rand", "0.05", "--pass0-full", "stories"])
    m = load(str(out / "model.pt"), "cpu")
    assert m.c.ponder_calm == pytest.approx(0.05)
    assert m.c.explore_ent == pytest.approx(0.1)
    assert m.c.explore_rand == pytest.approx(0.05)
    assert m.c.pass0_full == 1


def test_u1h_hard_passes_default_and_override(monkeypatch):
    import slm.model as M
    assert SLM.HARD_PASSES == 1
    m = _mini(max_loops=4, cap=8, ponder_calm=0.05, explore_ent=0.2, explore_rand=0.1, pass0_full=1)
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0], idx[:, 4], idx[:, 28] = USER, ASST, EOT
    idx[:, 5:28] = torch.randint(ord("a"), ord("z"), (B, 23))
    w = torch.zeros(B, T, dtype=torch.float64)
    w[:, 5:29] = 1.0
    think = torch.nn.functional.pad(w[:, 1:], (0, 1)) > 0
    calm = torch.ones(B, T, dtype=torch.bool)
    with torch.no_grad():
        m.halt.bias.fill_(5.0)

    # Default HARD_PASSES=1 runs passes 0..1 (pass 2 stays empty); override=2 runs passes 0..2
    ran_counts = {}
    orig_read = M.Passes.read
    for hp in (1, 2):
        m.HARD_PASSES = hp
        torch.manual_seed(0)
        m.zero_grad()
        seen = {}
        def spy_read(*args, _orig=orig_read, _seen=seen, **kw):
            run = _orig(*args, **kw)
            _seen["active_passes"] = sum(int(run.ran[r].any().item()) for r in range(len(run.ran)))
            return run
        monkeypatch.setattr(M.Passes, "read", staticmethod(spy_read))
        loss, st = m.loss(idx, w, think, p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.05)
        monkeypatch.setattr(M.Passes, "read", orig_read)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        ran_counts[hp] = seen["active_passes"]
    assert ran_counts[1] == 2  # pass 0 + 1 forced pass
    assert ran_counts[2] == 3  # pass 0 + 2 forced passes
