"""Tests for U4b (--anchor) and U2 (--step-drop, --whole-drop, --self-feed, --silent-on, --silent-explore) on main."""
import copy
import random

import pytest
import torch

from slm.data import as_tensor, fixed_convs
from slm.model import Config, SLM, load, rope, save
from slm.tok import ASST, EOT, PAD, USER, VOCAB, Vocab


def _mini(**kw):
    base = dict(d=48, n_head=4, kv_heads=2, head=12, mlp=96, n_pre=2, n_loop=2, max_loops=6, cap=14, chunk=16,
                dk=32, dv=16, expand=256, active=8, words=40, dw=24, id_dim=8, small_emb=True, in_proj=True,
                slots=2, feed=True, point=16, ahead=True, nowhere=True, no_m=True, after_spot=True, qk_norm=True,
                fed_once=True, mem_gate=True, relu2=True, loop_mlp=128, coda=1, coda_mlp=96, coda_n_head=2, coda_kv_heads=1,
                near=True)
    base.update(kw)
    torch.manual_seed(0)
    m = SLM(Config(**base)).double()
    m.tok = Vocab([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)])
    with torch.no_grad():
        m.fed.normal_(0, 0.2)
        m.aimed.normal_(0, 0.2)
        m.says.bias.fill_(0.5)
        m.halt.bias.fill_(-0.5)
    return m


def _task_batch(tok, max_len=64, chunk=16, n=2):
    convs = fixed_convs(n, max_len, chunk, seed="u2test", tok=tok)
    conv, sheets, load_at = as_tensor(convs, max_len, chunk)
    return conv.long(), sheets.long(), load_at.long()


def test_anchor_zero_init_matches_off_and_nonzero_matches_step_and_prefill():
    m0 = _mini(anchor=False)
    m1 = _mini(anchor=True)
    assert m1.n_params() == m0.n_params() + m0.c.d
    # Copy all shared weights; anchor starts at 0 -> exact match
    sd = m0.state_dict()
    m1.load_state_dict({**sd, "anchor": torch.zeros_like(m1.anchor)})

    idx = torch.randint(0, 256 + 40, (2, 32))
    idx[idx >= 256] += VOCAB - 256
    idx[:, 0] = USER
    idx[:, 5] = ASST
    idx[:, 12] = EOT
    idx[:, 13] = USER
    idx[:, 20] = ASST
    idx[:, 28] = EOT

    with torch.no_grad():
        out0, _ = m0(idx, thr=0.5)
        out1, _ = m1(idx, thr=0.5)
        assert (out0 - out1).abs().max() < 1e-12
        ws0 = m0.write_set(idx)
        ws1 = m1.write_set(idx)
        assert (ws0 - ws1).abs().max() < 1e-12

        # Non-zero anchor: forward == step == prefill+step in fp64
        m1.anchor.normal_(0, 0.3)
        fwd, info = m1(idx, thr=0.5)
        # step one token at a time
        st = m1.init_state(2, "cpu")
        stepped = torch.stack([m1.step(idx[:, t], st, thr=0.5) for t in range(idx.shape[1])], 1)
        assert (fwd - stepped).abs().max() < 1e-10
        assert int(st["passes"]) == int(info["passes"])

        # prefill + step
        st2 = m1.init_state(2, "cpu")
        got = []
        t = 0
        while t < idx.shape[1]:
            k = m1.prefill(idx[:, t:], st2)
            if k:
                got.extend([None] * k)
                t += k
            if t < idx.shape[1]:
                got.append(m1.step(idx[:, t], st2, thr=0.5))
                t += 1
        for pos, g in enumerate(got):
            if g is not None:
                assert (fwd[:, pos] - g).abs().max() < 1e-10
        assert int(st2["passes"]) == int(info["passes"])

    # Gradient reaches anchor in training loss
    m1.train()
    mask = torch.zeros_like(idx, dtype=torch.float64)
    mask[:, 6:13] = 1.0
    mask[:, 21:29] = 1.0
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    m1.zero_grad()
    loss, _ = m1.loss(idx, mask, think, p_seq=1.0, p_think=1.0)
    loss.backward()
    assert m1.anchor.grad is not None and m1.anchor.grad.abs().max() > 1e-6


def test_step_drop_and_whole_drop_mask_loss_and_keep_chain_length():
    m = _mini(max_loops=4, cap=12)
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0] = USER
    idx[:, 6] = ASST
    idx[:, 10] = EOT
    mask = torch.zeros(B, T, dtype=torch.float64)
    mask[:, 7:11] = 1.0
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    # 3-step chain (< max_loops=4) on row 0 pos 8 (eligible for drop), and 5-step chain (>= max_loops=4) on row 1 pos 8 (protected!)
    thoughts = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    points = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    for r in range(3):
        thoughts[0, r, 0, 8] = ord("0") + r
        points[0, r, 0, 8] = 2
        points[0, r, 1, 8] = 3
    for r in range(5):
        thoughts[1, r, 0, 8] = ord("a") + r
        points[1, r, 0, 8] = 2
        points[1, r, 1, 8] = 3

    torch.manual_seed(7)
    loss_base, st_base = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0)
    torch.manual_seed(7)
    loss_sd, st_sd = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, step_drop=0.999)
    torch.manual_seed(7)
    loss_wd, st_wd = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0, whole_drop=0.999)
    for l in (loss_base, loss_sd, loss_wd):
        assert torch.isfinite(l)
    # Short 3-step chain is dropped -> token loss drops; 5-step chain (>= max_loops) remains intact
    assert st_wd["tok"] < st_base["tok"]
    assert st_sd["tok"] < st_base["tok"]
    loss_wd.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

    # Verify a batch containing ONLY a >=max_loops chain is completely unaffected by step_drop/whole_drop
    t_long = thoughts.clone(); t_long[0] = -1
    p_long = points.clone(); p_long[0] = -1
    torch.manual_seed(13)
    l_long0, _ = m.loss(idx, mask, think, thoughts=t_long, points=p_long, p_seq=1.0, p_think=1.0)
    torch.manual_seed(13)
    l_long1, _ = m.loss(idx, mask, think, thoughts=t_long, points=p_long, p_seq=1.0, p_think=1.0, step_drop=0.999, whole_drop=0.999)
    assert abs(l_long0.item() - l_long1.item()) == 0.0


def test_self_feed_passes_gradients_to_thought_and_pointer():
    m = _mini(max_loops=4, cap=10, near=False)
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0] = USER
    idx[:, 6] = ASST
    idx[:, 12] = EOT
    mask = torch.zeros(B, T, dtype=torch.float64)
    mask[:, 7:13] = 1.0
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    thoughts = torch.full((B, 3, 2, T), -1, dtype=torch.long)
    points = torch.full((B, 3, 2, T), -1, dtype=torch.long)
    for r in range(3):
        thoughts[:, r, 0, 8] = ord("1") + r
        points[:, r, 0, 8] = 2
        points[:, r, 1, 8] = 3

    # Zero slot/point/says/halt weights so ONLY the final answer's token loss drives aim/spot through straight-through self-feeding
    m.zero_grad()
    loss, _ = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0,
                     slot_weight=0.0, point_weight=0.0, says_weight=0.0, halt_weight=0.0, self_feed=1.0)
    loss.backward()
    assert m.aim.weight.grad is not None and m.aim.weight.grad.abs().max() > 1e-8
    assert m.fed.grad is not None and m.fed.grad.abs().max() > 1e-8


def test_pushed_silent_tokens_match_step_through_gated_coda():
    """U2(c) (`silent_on` + `silent_explore`) with `coda`: training's gated coda matches `step()` to <1e-10 in fp64."""
    torch.manual_seed(0)
    D, N, T = 6, 4, 48
    m = _mini(max_loops=D, cap=D + N, chunk=16, silent_on=N, fed_once=False, near=False)
    with torch.no_grad():
        m.says.bias.fill_(-30.0)  # no thought said: silent passes only
    stops = torch.tensor([D + N] * 12 + [D + 2] * 12 + [D] * 12 + [2] * 12)
    sched = torch.where(torch.arange(D + N)[None] >= stops[:, None], 10.0, -10.0).double()

    class Forced(torch.nn.Module):
        at, r = None, 0

        def forward(self, h):
            r, self.r = self.r, self.r + 1
            return (sched[:, r].view(*h.shape[:-1], 1) if self.at is None else sched[self.at, r].expand(*h.shape[:-1], 1)).to(h.dtype)

    orig_halt = m.halt
    m.halt = Forced()
    idx = torch.randint(0, 256 + 40, (1, T))
    idx[idx >= 256] += VOCAB - 256
    cis = rope(0, T, m.c.hd, idx.device)
    none = torch.full((1, D - 1, 2, T), -1)
    with torch.no_grad():
        h, stop, ran, table, keys, late, (xs, fin) = m(
            idx, explore=torch.ones(1, T, dtype=torch.bool), deep=True, thoughts=none, points=none,
            far=torch.zeros((0, 2), dtype=torch.long), pushed=torch.ones(1, T, dtype=torch.bool), cis=cis,
        )
        lb, lt, _, lstop, lran, lx = late
        assert ran.all() and lran.all() and torch.equal(lt, torch.arange(T)) and m.halt.r == D + N
        s, b, t = stops.clamp(max=D + N - 1), torch.zeros(T, dtype=torch.long), torch.arange(T)

        held = m._coda_held(xs, fin, stop, ran, late=(lb, lt, lstop, lran, lx))
        kvs = m._coda_finals(held, cis)
        early = s < D
        said = torch.empty(T, m.c.d, dtype=xs.dtype)
        said[early] = m.norm(m._coda_rows(xs[s[early], 0, t[early]], kvs, cis, b[early], t[early]))
        said[~early] = m.norm(m._coda_rows(lx[s[~early] - D, t[~early]], kvs, cis, lb[~early], lt[~early]))
        trained_logits = said @ table.T

        st, stepped = m.init_state(1, "cpu"), []
        for k in range(T):
            m.halt.at, m.halt.r = k, 0
            stepped.append(m.step(idx[:, k], st, thr=0.5)[0])
        stepped = torch.stack(stepped).reshape(T, -1)
        assert int(st["passes"]) == int((s + 1).sum())
        assert (trained_logits - stepped).abs().max() < 1e-10

        # Also check forward(thr=0.5) inference matches step() on silent passes past D with real halt gate
        m.halt = orig_halt
        m.halt.bias.fill_(-5.0)  # drive tokens past D silently (says.bias = -30 -> no thoughts)
        fwd_out, info = m(idx, thr=0.5)
        st2 = m.init_state(1, "cpu")
        stepped2 = torch.stack([m.step(idx[:, k], st2, thr=0.5)[0] for k in range(T)]).reshape(T, -1)
        assert int(info["passes"]) > D * T  # actually ran silent passes past D!
        assert int(info["passes"]) == int(st2["passes"])
        assert (fwd_out[0] - stepped2).abs().max() < 1e-10


def test_train_cli_u2_u4b_roundtrip(tmp_path, monkeypatch):
    import slm.tasks as T
    import train
    monkeypatch.setattr(T, "REACH", T.REACH)
    monkeypatch.setattr(T, "FIT", T.FIT)
    monkeypatch.setattr(train, "fixed_convs", lambda n, max_len, chunk, seed="eval", tok=Vocab(), real=train.fixed_convs: real(2, max_len, chunk, seed, tok))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    out = tmp_path / "u2"
    train.main(["--out", str(out), "--steps", "2", "--second-at", "1", "--eval-every", "2",
                "--batch-tokens", "512", "--lens", "256", "--workers", "1", "--stories", "", "--words", "",
                "--no-compile", "--seed", "0",
                "--anchor", "--step-drop", "0.25", "--whole-drop", "0.15", "--self-feed", "0.5",
                "--silent-on", "4", "--silent-explore", "0.1"])
    m = load(str(out / "model.pt"), "cpu")
    assert m.c.anchor is True
    assert m.c.step_drop == pytest.approx(0.25)
    assert m.c.whole_drop == pytest.approx(0.15)
    assert m.c.self_feed == pytest.approx(0.5)
    assert m.c.silent_on == 4
    assert m.c.silent_explore == pytest.approx(0.1)


def test_all_u2_u4b_combined_task_and_story_batches():
    """All U4b + U2 features active together on both task (with >max_loops chain + pointing) and story (rest=True) batches."""
    m = _mini(max_loops=4, cap=12, anchor=True, step_drop=0.25, whole_drop=0.15, self_feed=0.5, silent_on=4, silent_explore=0.5)
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0] = USER
    idx[:, 6] = ASST
    idx[:, 14] = EOT
    mask = torch.zeros(B, T, dtype=torch.float64)
    mask[:, 7:15] = 1.0
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    # 5-step chain (> max_loops=4) with points on row 0, 2-step chain on row 1
    thoughts = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    points = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    for r in range(5):
        thoughts[0, r, 0, 8] = ord("0") + r
        points[0, r, 0, 8] = 2
        points[0, r, 1, 8] = 3
    for r in range(2):
        thoughts[1, r, 0, 9] = ord("x")
        points[1, r, 0, 9] = 1
        points[1, r, 1, 9] = 2

    torch.manual_seed(3)
    m.zero_grad()
    loss, st = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0,
                      step_drop=0.25, whole_drop=0.15, self_feed=0.5)
    assert torch.isfinite(loss)
    assert "silent" in st and "silent_pushed" in st and "silent_run" in st
    loss.backward()
    assert m.anchor.grad is not None and torch.isfinite(m.anchor.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

    # Story batch (rest=True, calm=all True, no thoughts) with silent_on active
    m.zero_grad()
    calm = torch.ones(B, T, dtype=torch.bool)
    w = torch.ones(B, T, dtype=torch.float64)
    loss_s, _ = m.loss(idx, w, torch.zeros_like(think), p_seq=0.0, p_think=0.0, calm=calm, rest=True, calm_cost=0.05)
    assert torch.isfinite(loss_s)
    loss_s.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_flags_off_invariants():
    """With all U4b/U2 flags off, no anchor param exists, no silent stats are emitted, and step_drop/whole_drop/self_feed=0 match default."""
    m = _mini(max_loops=4, cap=10)
    assert not hasattr(m, "anchor")
    B, T = 2, 32
    idx = torch.full((B, T), ord("a"), dtype=torch.long)
    idx[:, 0], idx[:, 6], idx[:, 12] = USER, ASST, EOT
    mask = torch.zeros(B, T, dtype=torch.float64)
    mask[:, 7:13] = 1.0
    think = torch.nn.functional.pad(mask[:, 1:], (0, 1)) > 0
    thoughts = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    points = torch.full((B, 5, 2, T), -1, dtype=torch.long)
    for r in range(5):
        thoughts[0, r, 0, 8] = ord("0") + r
        points[0, r, 0, 8], points[0, r, 1, 8] = 2, 3

    torch.manual_seed(11)
    m.zero_grad()
    l1, s1 = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0)
    l1.backward()
    g1 = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    assert "silent" not in s1

    torch.manual_seed(11)
    m.zero_grad()
    l2, s2 = m.loss(idx, mask, think, thoughts=thoughts, points=points, p_seq=1.0, p_think=1.0,
                    step_drop=0.0, whole_drop=0.0, self_feed=0.0)
    l2.backward()
    assert (l1 - l2).abs().item() == 0.0
    for k, p in m.named_parameters():
        if p.grad is not None:
            assert (g1[k] - p.grad).abs().max().item() == 0.0
