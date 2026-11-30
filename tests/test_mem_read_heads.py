"""Parity, gradient, and weight-count tests for `Config.mem_read_heads` (parallel decoupled dM read heads)."""
import pytest
import torch

from slm.memory import Loaded
from slm.model import Config, SLM
from slm.tok import BOS, PAD, USER, ASST, EOT, LOAD, END, RES


def _make_cfg(**kw):
    base = dict(
        d=48, n_head=3, head=16, mlp=96, n_pre=1, n_loop=2, max_loops=3, cap=6,
        chunk=16, dk=32, dv=32, expand=128, active=8, no_m=True, near=True,
        qk_norm=True, fed_once=True, mem_gate=True, relu2=True, coda=1,
        anchor=True, lanes=4, lane_k=2, pass_attn=16, feed=True, point=16, ahead=True,
        nowhere=True, point_mid=True, point_ctx=True, aim_mlp=16, point_pos=True,
        point_span=True, point_span_mono=True, halt_best=True, halt_delta=True,
        step_gate=8, step_gate_dx=True, attn_gate=True, v_res=True, loop_mid_kv=True,
        pre_canon=True, retro_bind=16, retro_heads=1, mem_read_heads=2,
    )
    base.update(kw)
    return Config(**base)


@pytest.mark.parametrize("expand,slow,read_h", [(128, False, 2), (128, True, 2), (0, False, 2), (128, False, 3)])
def test_mem_read_heads_forward_step_prefill_parity(expand, slow, read_h):
    """fp64 parity across forward == step == prefill, thin_fed, alone, sets, and near."""
    torch.manual_seed(19)
    cfg = _make_cfg(expand=expand, near=bool(expand), no_m=not slow, mem_read_heads=read_h)
    m = SLM(cfg).double().eval()
    with torch.no_grad():
        m.mem.o_extra.weight.normal_(0, 0.2)
        m.mem.gate.bias.fill_(0.5)
        m.mem.retro_g.bias.fill_(0.2)
    B, C = 2, cfg.chunk
    T = 3 * C
    idx = torch.randint(40, 120, (B, T))
    idx[:, 0] = BOS
    idx[:, 8] = USER
    idx[:, 15] = ASST
    idx[:, 22] = EOT
    idx[:, 28] = USER
    idx[:, 35] = ASST

    # Loaded memory set at t=17 (chunk 1)
    sh = torch.randint(40, 120, (B, C))
    dM_set = m.write_set(sh)
    sets = dM_set[:, None]
    load_at = torch.tensor([[17], [17]], dtype=torch.long)

    with torch.no_grad():
        # 1. Dense forward (reference)
        m.thin_fed = False
        m.alone = 0.0
        m.alone_fed = 0.0
        m.split = False
        lg_ref, _ = m(idx, overlay=True, sets=sets, load_at=load_at)

        # 2. thin_fed=True forward (exercises _thin_go, _thin_read, _thin_step_near_mhc)
        m.thin_fed = True
        lg_thin, _ = m(idx, overlay=True, sets=sets, load_at=load_at)
        assert (lg_ref - lg_thin).abs().max().item() < 1e-11

        # 3. alone=1.0 forward (exercises _rows_mem / _rows_step_full)
        m.thin_fed = False
        m.alone = 1.0
        m.alone_fed = 1.0
        lg_rows, _ = m(idx, overlay=True, sets=sets, load_at=load_at)
        assert (lg_ref - lg_rows).abs().max().item() < 1e-11

        # 4. Token-by-token step parity
        st = m.init_state(B, "cpu")
        outs = []
        for pos in range(T):
            if pos == 17:
                st["dM"] = st["dM"] + dM_set
            lg = m.step(idx[:, pos], st, overlay=True)
            outs.append(lg)
        lg_step = torch.stack(outs, 1)
        assert (lg_ref - lg_step).abs().max().item() < 1e-11

        # 5. Mixed prefill + step parity on fed-only prefix (pos 0..14 -> ASST at 15)
        st_p = m.init_state(B, "cpu")
        m.prefill(idx[:, :15], st_p, overlay=True)
        lg_15 = m.step(idx[:, 15], st_p, overlay=True)
        assert (lg_ref[:, 15] - lg_15).abs().max().item() < 1e-11


def test_mem_read_heads_training_grads_and_param_count():
    """Verify exact base-weight count and non-zero gradients on q_extra and o_extra in training mode."""
    torch.manual_seed(20)
    c1 = _make_cfg(d=192, n_head=6, head=32, mlp=768, loop_mlp=1024, coda_mlp=768, dk=160, dv=128, expand=4096, active=32, retro_bind=128, retro_heads=1, mem_read_heads=1)
    c2 = _make_cfg(d=192, n_head=6, head=32, mlp=768, loop_mlp=1024, coda_mlp=768, dk=160, dv=128, expand=4096, active=32, retro_bind=128, retro_heads=1, mem_read_heads=2)
    m1, m2 = SLM(c1), SLM(c2)
    diff = m2.n_params() - m1.n_params()
    assert diff == 192 * 160 + 128 * 192, f"expected +55,296 base weights, got +{diff}"

    # Training forward + backward with Loaded compact sets, fast_crowd, fast_near, one_back, thin_fed
    cfg = _make_cfg(mem_read_heads=2)
    m = SLM(cfg).train()
    m.mem.fast_crowd = True
    m.mem.fast_near = True
    m.mem.one_back = True
    m.thin_fed = True
    B, C = 2, cfg.chunk
    idx = torch.randint(40, 120, (B, 3 * C))
    idx[:, 0] = BOS
    idx[:, 6] = USER
    idx[:, 12] = ASST
    idx[:, 24] = EOT
    sh = torch.randint(40, 120, (B, C))
    compact = m.write_set(sh)
    loaded = Loaded(compact, torch.tensor([0, 1]), torch.tensor([10, 20]), C, [0, 1])
    out = m(idx, overlay=True, deep=True, sets=loaded)
    loss = out[0].float().square().mean()
    loss.backward()
    assert m.mem.q_extra.weight.grad is not None and m.mem.q_extra.weight.grad.abs().sum().item() > 0
    assert m.mem.o_extra.weight.grad is not None and m.mem.o_extra.weight.grad.abs().sum().item() > 0
