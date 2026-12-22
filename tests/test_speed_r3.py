"""CPU & optional CUDA parity and regression tests for N628 #1-#5 (`exp/a7-speed-r3`).

Covers:
1. N628 #4: `_varlen_two_slot_meta` + `_varlen_two_slot_gather_op` byte-exact vs `index_select` backward across 60 doc layouts (FP32/BF16, including 8k/16k/32k).
2. N628 #5: `SplitCondGates.batch_all_deltas` across 2KV (`ratio=4`), 4KV (`ratio=2`), 8KV (`ratio=1`), and `kv_dim == d` (FP64 `<1e-12`, BF16 byte-exact outputs & reverse-order `dmsg`).
3. N628 #2 (`fastpaths.py`): `describe_config` reports `thin_kv=frozen_shared` when `thin_ckpt=False, thin_compact_kv=True`.
4. End-to-end tiny-SLM CPU forward/backward loss + gradient parity (`ALL_15` vs `BASE`) across `thin_ckpt=True/False` and `2KV`/`8KV`.
"""
from __future__ import annotations

import copy
import pytest
import torch
import torch.nn.functional as F

import slm.fastpaths as FP
import slm.layers as L
from slm.layers import SplitCondGates, _varlen_two_slot_gather_op, _varlen_two_slot_meta
from slm.model import SLM, Config


def _byte_equal(a: torch.Tensor, b: torch.Tensor):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _varlen_meta_cpu(doc_id: torch.Tensor, C: int):
    B, T = doc_id.shape
    n = T // C
    dev = doc_id.device
    doc_i32 = doc_id.to(torch.int32).contiguous()
    doc_c = doc_i32.view(B, n, C)
    is_start = torch.ones((B, n, C), dtype=torch.bool, device=dev)
    if C > 1:
        is_start[:, :, 1:] = doc_c[:, :, 1:] != doc_c[:, :, :-1]
    starts = is_start.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    S = starts.shape[0]
    total_t = torch.tensor([B * T], dtype=starts.dtype, device=dev)
    ends = torch.cat((starts[1:], total_t), dim=0)
    doc_flat = doc_i32.reshape(-1)
    at_c0 = (starts % C) == 0
    not_row0 = ((starts // C) % n) > 0
    prev_pos = (starts - 1).clamp(min=0)
    same_prev = at_c0 & not_row0 & (doc_flat[starts] == doc_flat[prev_pos])
    prev_start = torch.cat((starts[:1], starts[:-1]), dim=0)
    k_lo = torch.where(same_prev, prev_start, starts)
    k_lens = ends - k_lo
    cu_k = F.pad(k_lens.cumsum(0, dtype=torch.int32), (1, 0))
    seg_id = torch.repeat_interleave(torch.arange(S, dtype=torch.int64, device=dev), k_lens)
    k_idx = k_lo[seg_id] + (torch.arange(seg_id.shape[0], dtype=torch.int64, device=dev) - cu_k[seg_id].to(torch.int64))
    own, repeated, other_safe = _varlen_two_slot_meta(starts, ends, same_prev, cu_k, B * T)
    return k_idx, own, repeated, other_safe


def test_n628_4_varlen_two_slot_gather_byte_exact():
    torch.manual_seed(3251)
    checked = 0
    for B, T, C in [(3, 8192, 512), (2, 16384, 1024), (1, 32768, 1024), (3, 64, 16), (2, 512, 512)]:
        t = torch.arange(T).expand(B, T)
        layouts = {
            "single": torch.zeros_like(t),
            "boundary": t // C,
            "one_tail": (t + 1) // C,
            "every": t,
            "packed": (torch.rand(B, T) < 0.017).cumsum(1),
            "mixed": (torch.rand(B, T) < 0.001).cumsum(1),
        }
        for name, docs in layouts.items():
            k_idx, own, repeated, other_safe = _varlen_meta_cpu(docs, C)
            assert int(other_safe.min().item()) >= 0
            assert int(other_safe.max().item()) < k_idx.shape[0]
            pos = torch.arange(B * T)
            _byte_equal(k_idx[own], pos)
            _byte_equal(k_idx[other_safe[repeated]], pos[repeated])
            for dtype in (torch.bfloat16, torch.float32):
                g, hd = (8, 16) if (B == 3 and T == 8192 and name == "mixed") else (2, 4)
                x1 = torch.randn(B * T, g, hd, dtype=dtype, requires_grad=True)
                x2 = x1.detach().clone().requires_grad_(True)
                y1 = x1.index_select(0, k_idx)
                y2 = _varlen_two_slot_gather_op(x2, k_idx, own, repeated, other_safe)
                _byte_equal(y1, y2)
                go = torch.randn_like(y1)
                (dx1,) = torch.autograd.grad(y1, x1, go)
                (dx2,) = torch.autograd.grad(y2, x2, go)
                _byte_equal(dx1, dx2)
                checked += 1
    assert checked == 60


@pytest.mark.parametrize("d,q_dim,kv_dim,rank,m", [
    (384, 1024, 256, 64, 3),   # 8Q/2KV (ratio=4, kv_dim != d)
    (384, 1024, 512, 64, 3),   # 8Q/4KV (ratio=2, kv_dim != d)
    (384, 1024, 1024, 64, 3),  # 8Q/8KV (ratio=1, kv_dim != d)
    (256, 256, 256, 32, 3),    # kv_dim == d, ratio=1
    (256, 512, 256, 32, 2),    # kv_dim == d, ratio=2, M=2
])
def test_n628_5_split_cond_gates_batch_parity(d, q_dim, kv_dim, rank, m):
    torch.manual_seed(3251)
    for dtype, K in ((torch.float64, 97), (torch.bfloat16, 257)):
        sgs_ref = [SplitCondGates(d, q_dim, kv_dim, rank).to(dtype=dtype) for _ in range(m)]
        with torch.no_grad():
            for sg in sgs_ref:
                if sg.up is not None:
                    sg.up.normal_(std=0.125)
                else:
                    sg.qkv_up.normal_(std=0.125)
                    sg.m_up.weight.normal_(std=0.125)
        sgs_bat = [copy.deepcopy(sg) for sg in sgs_ref]
        msg_ref = torch.randn(K, d, dtype=dtype, requires_grad=True)
        msg_bat = msg_ref.detach().clone().requires_grad_(True)

        ref_outs = [t for sg in sgs_ref for t in sg.all_deltas(msg_ref)]
        bat_outs = [t for pair in SplitCondGates.batch_all_deltas(sgs_bat, msg_bat) for t in pair]
        dout = [torch.randn_like(y) for y in ref_outs]

        ref_vars = [msg_ref] + [p for sg in sgs_ref for p in sg.parameters()]
        bat_vars = [msg_bat] + [p for sg in sgs_bat for p in sg.parameters()]
        d_ref = torch.autograd.grad(ref_outs, ref_vars, dout)
        d_bat = torch.autograd.grad(bat_outs, bat_vars, dout)

        if dtype == torch.float64:
            for a, b in zip(ref_outs, bat_outs):
                assert (a - b).abs().max().item() < 1e-12
            for a, b in zip(d_ref, d_bat):
                rel = torch.linalg.norm(a - b).item() / (torch.linalg.norm(a).item() + 1e-15)
                assert rel < 1e-12
        else:
            for a, b in zip(ref_outs, bat_outs):
                _byte_equal(a, b)
            _byte_equal(d_ref[0], d_bat[0])
            for a, b in zip(d_ref[1:], d_bat[1:]):
                rel = torch.linalg.norm(a.double() - b.double()).item() / (torch.linalg.norm(a.double()).item() + 1e-12)
                assert rel < 5e-4


def test_n628_2_fastpaths_describe_config_thin_compact_kv():
    c = Config(
        vocab=64, d=64, n_head=4, head=16, kv_heads=2, mlp=128,
        n_pre=1, n_loop=3, coda=1, chunk=16, max_loops=4, cap=6,
        expand=64, active=4, dv=32, mem_pre_loop=True, near=False,
    )
    m = SLM(c)
    m.mem.one_back = True
    m.thin_ckpt = False
    m.thin_compact_kv = True
    desc = FP.describe_config(m)
    assert "thin_kv=frozen_shared" in desc, desc
    m.thin_compact_kv = False
    assert "thin_kv=plain" in FP.describe_config(m)


@pytest.mark.parametrize("kv_heads,thin_ckpt,l0_only", [
    (2, True, True),
    (2, True, False),
    (2, False, False),
    (4, True, True),
])
def test_n628_tiny_slm_cpu_e2e_parity(kv_heads, thin_ckpt, l0_only):
    torch.manual_seed(1234)
    c = Config(
        vocab=64, d=64, n_head=4, head=16, kv_heads=kv_heads,
        coda_n_head=4, coda_kv_heads=kv_heads,
        mlp=128, loop_mlp=128, coda_mlp=128, n_pre=1, n_loop=3, coda=1,
        chunk=16, max_loops=4, cap=6, expand=64, active=4, dk=32, dv=32,
        mem_pre_loop=True, near=False, qk_norm=True, relu2=True,
        attn_gate=True, v_res=True, loop_split_gates=16,
        lanes=2, simple_hc=True, pass_attn=16, pass_attn_heads=2,
        step_gate=16, step_gate_dx=True, loop_mid_kv=True, fed_once=True,
    )
    m_base = SLM(c).train()
    # Non-zero SplitCondGates up-projections so N628 #5 exerts non-trivial forward & backward gradients!
    with torch.no_grad():
        for blk in m_base.loop:
            if blk.sg is not None:
                if blk.sg.up is not None:
                    blk.sg.up.normal_(std=0.05)
                if blk.sg.qkv_up is not None:
                    blk.sg.qkv_up.normal_(std=0.05)
                if blk.sg.m_up is not None:
                    blk.sg.m_up.weight.normal_(std=0.05)
    m_base.thin_mlp = True
    m_base.thin_ckpt = thin_ckpt
    m_base.thin_ckpt_loop0_only = l0_only
    m_base.thin_compact_kv = True
    m_base.n628_slot_map = False
    m_base.n628_shared_kv0 = False
    m_base.n628_batch_sg = False

    m_new = copy.deepcopy(m_base).train()
    m_new.n628_slot_map = True
    m_new.n628_shared_kv0 = True
    m_new.n628_batch_sg = True

    B, T = 2, 32
    idx = torch.randint(4, 60, (B, T))
    weight = torch.ones((B, T))
    think = torch.zeros((B, T), dtype=torch.bool)
    think[:, 10:18] = True
    sheets = torch.zeros((B, 0, 16), dtype=torch.long)
    load_at = torch.full((B, 0), -1, dtype=torch.long)

    torch.manual_seed(999)
    l_base, _ = m_base.loss(idx, weight, think, sheets, load_at, 0.5, 0.0)
    l_base.backward()

    torch.manual_seed(999)
    l_new, _ = m_new.loss(idx, weight, think, sheets, load_at, 0.5, 0.0)
    l_new.backward()

    assert abs(l_base.item() - l_new.item()) < 1e-6, (l_base.item(), l_new.item())
    for (n, pb), (_, pn) in zip(m_base.named_parameters(), m_new.named_parameters()):
        if pb.grad is None:
            assert pn.grad is None, f"grad presence mismatch on {n}"
            continue
        assert pn.grad is not None, f"missing grad on {n}"
        rel = torch.linalg.norm(pb.grad - pn.grad).item() / (torch.linalg.norm(pb.grad).item() + 1e-8)
        assert rel < 1e-5, f"grad mismatch on {n}: rel={rel:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("g", [2, 8])
def test_n628_1_3_cuda_kv_pack_factored_shared_bit_exact(g):
    """Verify N628 #1 (`slot_map`, `bijective_act=True`) and #3 (`kv0_pack_shared`) are bit-exact
    over 7 passes on CUDA BF16, including changing active rows and partial-grad cleanup."""
    import slm.kv_pack_kernel as KP
    dev = "cuda"
    torch.manual_seed(3251)
    B, T, hd = 4, 256, 128
    D = 7
    kv0_ref = torch.randn(B, T, 2 * g * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kv0_new = kv0_ref.detach().clone().requires_grad_(True)
    lifts = [torch.randn(2 * g * hd, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(D)]
    lifts_n = [x.detach().clone().requires_grad_(True) for x in lifts]
    irms = [(torch.rand(B, T, device=dev, dtype=torch.float32) + 0.5).requires_grad_(True) for _ in range(D)]
    irms_n = [x.detach().clone().requires_grad_(True) for x in irms]
    gk_ref = torch.randn(hd, device=dev, dtype=torch.float32, requires_grad=True)
    gk_new = gk_ref.detach().clone().requires_grad_(True)
    v0_ref = torch.randn(B, g, T, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0_new = v0_ref.detach().clone().requires_grad_(True)
    vlam_ref = torch.randn(g, device=dev, dtype=torch.float32, requires_grad=True)
    vlam_new = vlam_ref.detach().clone().requires_grad_(True)
    cis = L.rope(0, T, hd, dev)

    # Fixed active set for passes 0..3, then shrunk active set for passes 4..6
    mask0 = torch.rand(B, T, device=dev) < 0.25
    mask1 = mask0 & (torch.rand(B, T, device=dev) < 0.5)
    bt0 = mask0.nonzero(as_tuple=True)
    bt1 = mask1.nonzero(as_tuple=True)
    sm0 = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm0[bt0] = torch.arange(len(bt0[0]), dtype=torch.int32, device=dev)
    sm1 = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm1[bt1] = torch.arange(len(bt1[0]), dtype=torch.int32, device=dev)

    acts_ref, acts_new, gos = [], [], []
    outs_ref, outs_new = [], []
    kv0_sh = KP.kv0_pack_shared(kv0_new)
    assert kv0_sh is not None
    for p in range(D):
        b, t = bt0 if p < 4 else bt1
        sm = sm0 if p < 4 else sm1
        ar = torch.randn(len(b), 2 * g * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
        an = ar.detach().clone().requires_grad_(True)
        acts_ref.append(ar); acts_new.append(an)
        yr = KP.kv_rope_vres_pack_factored(kv0_ref, lifts[p], irms[p], ar, b, t, cis, B, T, g, hd, gk=gk_ref, v0=v0_ref, v_lam=vlam_ref)
        yn = KP.kv_rope_vres_pack_factored(kv0_new, lifts_n[p], irms_n[p], an, b, t, cis, B, T, g, hd, gk=gk_new, v0=v0_new, v_lam=vlam_new, slot_map=sm, kv0_shared=kv0_sh, bijective_act=True)
        _byte_equal(yr, yn)
        outs_ref.append(yr); outs_new.append(yn)
        gos.append(torch.randn_like(yr))

    loss_r = sum((y * go).sum() for y, go in zip(outs_ref, gos))
    loss_n = sum((y * go).sum() for y, go in zip(outs_new, gos))
    loss_r.backward()
    loss_n.backward()

    _byte_equal(kv0_ref.grad, kv0_new.grad)
    _byte_equal(gk_ref.grad, gk_new.grad)
    _byte_equal(v0_ref.grad, v0_new.grad)
    _byte_equal(vlam_ref.grad, vlam_new.grad)
    for p in range(D):
        _byte_equal(acts_ref[p].grad, acts_new[p].grad)
        _byte_equal(lifts[p].grad, lifts_n[p].grad)
        _byte_equal(irms[p].grad, irms_n[p].grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("g", [2, 8])
def test_n628_2_cuda_thin_sdpa_direct_slot_bit_exact(g):
    """Verify N628 #2 (`USE_DIRECT_SLOT_BWD=True` + `slot_map`) is bit-exact vs fallback
    across 7 passes on CUDA BF16, including changing active sets and empty tiles."""
    import slm.thin_sdpa_kernel as TS
    dev = "cuda"
    torch.manual_seed(3251)
    B, T, C, h, hd = 4, 256, 64, 8, 128
    D = 7
    kv_base_r = torch.randn(B, g, T, 2 * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kv_base_n = kv_base_r.detach().clone().requires_grad_(True)
    sh_r = TS.thin_sdpa_shared(kv_base_r)
    sh_n = TS.thin_sdpa_shared(kv_base_n)

    mask0 = torch.rand(B, T, device=dev) < 0.20
    mask0[0, :C] = False  # force a zero-work tile!
    mask1 = mask0 & (torch.rand(B, T, device=dev) < 0.5)
    bt0 = mask0.nonzero(as_tuple=True)
    bt1 = mask1.nonzero(as_tuple=True)
    idx0 = TS.prepare_thin_sdpa_index(bt0[0], bt0[1], B, T, C)
    idx1 = TS.prepare_thin_sdpa_index(bt1[0], bt1[1], B, T, C)
    sm0 = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm0[bt0] = torch.arange(len(bt0[0]), dtype=torch.int32, device=dev)
    sm1 = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    sm1[bt1] = torch.arange(len(bt1[0]), dtype=torch.int32, device=dev)

    qs_r, qs_n, ks_r, ks_n, outs_r, outs_n, gos = [], [], [], [], [], [], []
    prev_flag = TS.USE_DIRECT_SLOT_BWD
    try:
        for p in range(D):
            b, t = bt0 if p < 4 else bt1
            at, bounds = idx0 if p < 4 else idx1
            sm = sm0 if p < 4 else sm1
            qr = torch.randn(len(b), h, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            qn = qr.detach().clone().requires_grad_(True)
            kr = torch.randn(len(b), g, 2 * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kn = kr.detach().clone().requires_grad_(True)
            qs_r.append(qr); qs_n.append(qn); ks_r.append(kr); ks_n.append(kn)
            TS.USE_DIRECT_SLOT_BWD = False
            yr = TS.thin_sdpa_frozen_shared(qr, kv_base_r, kr, b, t, C, at, bounds, sh_r, slot_map=None)
            TS.USE_DIRECT_SLOT_BWD = True
            yn = TS.thin_sdpa_frozen_shared(qn, kv_base_n, kn, b, t, C, at, bounds, sh_n, slot_map=sm)
            _byte_equal(yr, yn)
            outs_r.append(yr); outs_n.append(yn)
            gos.append(torch.randn_like(yr))

        TS.USE_DIRECT_SLOT_BWD = False
        sum((y * go).sum() for y, go in zip(outs_r, gos)).backward()
        TS.USE_DIRECT_SLOT_BWD = True
        sum((y * go).sum() for y, go in zip(outs_n, gos)).backward()
    finally:
        TS.USE_DIRECT_SLOT_BWD = prev_flag

    _byte_equal(kv_base_r.grad, kv_base_n.grad)
    for p in range(D):
        _byte_equal(qs_r[p].grad, qs_n[p].grad)
        _byte_equal(ks_r[p].grad, ks_n[p].grad)

