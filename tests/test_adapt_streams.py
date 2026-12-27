"""Unit tests for dynamic stream balancing (`--adapt-streams`) and compiled fresh-init dense-pass ckpt."""
import random
import pytest
import torch

from slm import tasks
from slm.data import Batches, fixed_sheets
from slm.model import SLM, Config
from slm.tok import BYTES
from train import remix_sheet, remix_streams


def test_remix_streams_bounds_and_directions():
    base = (0.42, 0.12, 0.46)  # s12a Stage-2 baseline

    # 1) Calibration point (err == err_ref): stays right on baseline
    ema, sp = remix_streams(0.20, 0.20, base, err_ref=0.20)
    assert abs(sp.sum().item() - 1.0) < 1e-9
    assert torch.allclose(sp, torch.tensor(base, dtype=torch.float64), atol=1e-6)

    # 2) Sheet struggling, task well-learned: sheet rises, task drops to 0.85x floor, story absorbs surplus
    _, sp_sh = remix_streams(0.06, 0.45, base, err_ref=0.20)
    assert abs(sp_sh.sum().item() - 1.0) < 1e-9
    assert sp_sh[1] > base[1] + 0.05  # sheet boosted
    assert sp_sh[2] < base[2] - 0.05  # task eased (floor 0.85 * 0.46 = 0.391)
    assert sp_sh[2] >= 0.85 * base[2] - 1e-9

    # 3) Both converged (low error): surplus flows to story up to ceiling, task/sheet stay above floors
    _, sp_low = remix_streams(0.02, 0.02, base, err_ref=0.20)
    assert abs(sp_low.sum().item() - 1.0) < 1e-9
    assert 0.50 <= sp_low[0] <= 0.60 + 1e-9
    assert sp_low[1] >= 0.066 - 1e-9
    assert sp_low[2] >= 0.391 - 1e-9

    # 4) Both struggling (high error): story never starved below floor
    _, sp_hi = remix_streams(0.65, 0.70, base, err_ref=0.20)
    assert abs(sp_hi.sum().item() - 1.0) < 1e-9
    assert sp_hi[0] >= 0.3696 - 1e-9  # >= 0.88 * 0.42
    assert sp_hi[1] > base[1]

    # 5) EMA smoothing dampens step changes
    ema2, sp_ema = remix_streams(0.50, 0.50, base, before_err=torch.tensor([0.10, 0.10], dtype=torch.float64), err_ref=0.20)
    assert torch.allclose(ema2, torch.tensor([0.30, 0.30], dtype=torch.float64), atol=1e-9)
    assert sp_ema[0] < base[0]

    # 6) Edge cases: zero sheet stream / zero story stream
    _, sp_nosh = remix_streams(0.05, 0.0, (0.50, 0.0, 0.50))
    assert sp_nosh[1] == 0.0 and abs(sp_nosh.sum().item() - 1.0) < 1e-9 and sp_nosh[0] > 0.50
    _, sp_nost = remix_streams(0.10, 0.40, (0.0, 0.20, 0.80))
    assert sp_nost[0] == 0.0 and abs(sp_nost.sum().item() - 1.0) < 1e-9 and sp_nost[1] > 0.20


def test_remix_streams_anneal_floor_and_override():
    # E336 s2c replay: base=(0.46, 0.12, 0.42), late-anneal low task error (12.2%) must NOT collapse task to 30.8%
    s2c = (0.46, 0.12, 0.42)
    _, sp_late = remix_streams(0.122, 0.185, s2c, err_ref=0.20, anneal=True)
    assert abs(sp_late.sum().item() - 1.0) < 1e-9
    assert sp_late[2] >= 0.38 - 1e-9   # >= 0.91 * 0.42 = 0.3822
    assert sp_late[1] >= 0.084 - 1e-9  # >= 0.70 * 0.12
    assert sp_late[0] <= 0.54 + 1e-9   # story capped <= 54%

    # Extreme low errors during anneal still hold tight floors and story ceiling
    _, sp_ext = remix_streams(0.01, 0.01, s2c, err_ref=0.20, anneal=True)
    assert abs(sp_ext.sum().item() - 1.0) < 1e-9
    assert sp_ext[2] >= 0.38 - 1e-9
    assert sp_ext[1] >= 0.084 - 1e-9
    assert sp_ext[0] <= 0.54 + 1e-9

    # Small base task share (p_tk0 < 0.38) does not force tk_lo to 0.38 and sums to 1.0
    _, sp_sm = remix_streams(0.02, 0.02, (0.60, 0.10, 0.30), err_ref=0.20, anneal=True)
    assert abs(sp_sm.sum().item() - 1.0) < 1e-9
    assert 0.25 <= sp_sm[2] < 0.35
    assert sp_sm[0] >= 0.60 - 1e-9

    # Explicit task_floor override applies under both anneal=False and anneal=True
    for an in (False, True):
        _, sp_ov = remix_streams(0.02, 0.02, s2c, err_ref=0.20, task_floor=0.40, anneal=an)
        assert abs(sp_ov.sum().item() - 1.0) < 1e-9
        assert sp_ov[2] >= 0.40 - 1e-9


def test_remix_sheet_per_mode_multipliers():
    base_w = torch.tensor(tasks.sheet_mode_weights(has_wiki=True, has_oov=True), dtype=torch.float64)
    scores = {
        "kv": (95, 100),
        "dm_compute": (40, 100),
        "hop2": (60, 100),
        "wiki_grounded": (80, 100),
        "miss_stop": (90, 100),
        "oov_def": (70, 100),
        "prose": (85, 100),
        "wiki": (75, 100),
    }
    errs, mult, raw_mean = remix_sheet(scores, base_w)
    assert 0.15 < raw_mean < 0.35
    # Hardest mode (dm_compute, 60% err) gets highest multiplier; easiest (kv, 5% err) gets lowest
    i_dm = tasks.SHEET_MODES.index("dm_compute")
    i_kv = tasks.SHEET_MODES.index("kv")
    assert mult[i_dm] > 1.5
    assert mult[i_kv] <= 0.5
    assert mult.min().item() >= 0.4 - 1e-9 and mult.max().item() <= 3.0 + 1e-9


def test_sheet_conv_weights_and_fixed_sheets():
    # Without wiki_sheets, only non-wiki/non-oov modes are active
    fs = fixed_sheets(2, 512, 64, tok=BYTES, wiki_sheets=None, seed="test-sh")
    assert set(fs.keys()) == {"kv", "dm_compute", "hop2", "miss_stop", "prose"}
    for mode, (conv, sh, lat) in fs.items():
        assert conv.shape[0] == 2 and conv.shape[-1] == 512
        assert sh.shape[0] == 2 and lat.shape[0] == 2

    # Custom sheet_weights concentrated on `kv` matches force_mode="kv" cleanly
    w_kv = [1.0] + [0.0] * (len(tasks.SHEET_MODES) - 1)
    c = tasks.sheet_conv(random.Random(7), 512, 64, tok=BYTES, wiki_sheets=None, sheet_weights=w_kv)
    assert len(c.turns) > 0 and len(c.loads) > 0


def test_batches_adapt_streams_respects_stream_p():
    # When adapt_streams=False, behavior is unchanged; when True, shared stream_p steers draws
    ds = Batches(seed=42, tokens=512, lens=[512], chunk=64, tok=BYTES, stories=None, p_story=0.0, p_sheet=0.20, adapt_streams=True)
    # Push 100% of budget into sheet stream via shared memory
    ds.stream_p.copy_(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
    it = iter(ds)
    for _ in range(3):
        conv, sheets, load_at = next(it)
        assert (load_at >= 0).any(), "expected sheet batch when stream_p[sheet]=1.0"
    # Push 100% into task stream
    ds.stream_p.copy_(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    # Verify stream_p updated in place
    assert ds.stream_p.tolist() == [0.0, 0.0, 1.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dense_pass_pre_loop_ckpt_compiled_moe_cuda():
    """Verify compiled `_dense_pass_pre_loop_ckpt` with `moe_loop=True` and `doc_id` runs fwd+bwd cleanly on CUDA."""
    dev = torch.device("cuda")
    torch.manual_seed(11)
    cfg = Config(
        d=64, n_head=4, head=16, kv_heads=2, mlp=128, n_pre=1, n_loop=3, coda=1,
        coda_n_head=4, coda_kv_heads=2, coda_mlp=128, max_loops=4, chunk=16,
        dk=32, dv=16, expand=64, active=8, qk_norm=True, relu2=True,
        fed_once=True, mem_gate=True, feed=True, point=16, ahead=True,
        nowhere=True, after_spot=True, loop_mid_kv=True, step_gate=16,
        step_gate_dx=True, lanes=4, lane_k=2, pass_attn=16, loopback=True,
        moe_experts=4, moe_top_k=2, moe_dim=64, moe_shared=64, moe_loop=True,
        loop_split_gates=16, sg_pre_norm=True, moe_center_logits=True,
    )
    m = SLM(cfg).to(dev).train()
    m.compile_conv(prelude=False, rows=False, doc_mask=True)
    idx = torch.randint(4, 120, (2, 64), device=dev)
    mask = torch.ones((2, 64), device=dev)
    think = torch.zeros((2, 64), dtype=torch.bool, device=dev)
    doc_id = torch.zeros((2, 64), dtype=torch.int16, device=dev)
    doc_id[:, 32:] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Force all tokens active across passes 1..3 so `_dense_pass_pre_loop_ckpt` definitely executes
        loss, _ = m.loss(idx, mask, think, doc_id=doc_id, p_seq=0.0)
    loss.backward()
    assert torch.isfinite(loss).item()
    n_grad = sum(1 for p in m.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert n_grad > 20
