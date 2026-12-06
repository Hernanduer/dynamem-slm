"""Bucketed split CUDA Graphs (`BeyondCGPool`) and direct sparse-dot Triton kernel (`slm::nearby_sdot_h2`)
for `SLM.beyond()` long-chain forced training passes (`r >= max_loops`).

1. `slm::nearby_sdot_h2`: bit-exact replacement for `nearby_rows_scatter_heads` at `H == 2`, `A in {16, 32}`,
   eliminating the dense `(K, H, expand)` fp32 zero + scatter + gather tensor in both forward and backward.
2. `BeyondCGPool`: splits each forced `beyond()` pass into two CUDA-graphed halves around the sparse
   `F.embedding_bag` read on `laid` (402 MB) and optional `compact` loaded sets so neither large table is
   ever copied into static graph buffers:
   - Precomputes `on_all`, `went_all`, and `back_all` (`F.embedding` + `span_pent_read_shared`) ONCE per
     segment instead of per pass, with zero mid-loop `keep_mask.sum().item()` D2H sync.
   - Buckets `K in {16, 32, 64, 128}` (`E = len(wi) <= {64, 128, 256, 512}`) with `+1` dummy sink row
     for distinct padded window-overlap indices.
   - Shares ONE `torch.cuda.graph_pool_handle()` and ONE `K_MAX=129` static buffer bank across all buckets,
     with activation-checkpointed replay in backward (holds only 1 pass in pool -> lowers task peak alloc
     VRAM by ~0.6–1.0 GB while keeping `oov_512max (4s)` reserved VRAM well below the 10.5 GB cap).
   - Pushes ONE batched entry per segment to `slm.memory._SHARED_BUCKETS` (`one_back`) and runs direct
     `aten._embedding_bag_per_sample_weights_backward` (zero redundant forward `embedding_bag` in backward).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-Triton fallback
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _sdot_h2_fwd(
        qi_ptr, qv_ptr, wi_ptr, wv_ptr, wg_ptr, out_ptr,
        C: tl.constexpr, A: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        k = tl.program_id(0)
        cb = tl.program_id(1)
        c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        a_offs = tl.arange(0, A)
        w_base = (k * C + c_offs[:, None]) * A + a_offs[None, :]
        wi = tl.load(wi_ptr + w_base)
        wv = tl.load(wv_ptr + w_base).to(tl.float32)
        wg = tl.load(wg_ptr + k * C + c_offs).to(tl.float32)
        qi0 = tl.load(qi_ptr + (k * 2) * A + a_offs)
        qv0 = tl.load(qv_ptr + (k * 2) * A + a_offs).to(tl.float32)
        m0 = wi[:, :, None] == qi0[None, None, :]
        tl.store(out_ptr + (k * 2) * C + c_offs, tl.sum(tl.sum(tl.where(m0, qv0[None, None, :], 0.0), axis=2) * wv, axis=1) * wg)
        qi1 = tl.load(qi_ptr + (k * 2 + 1) * A + a_offs)
        qv1 = tl.load(qv_ptr + (k * 2 + 1) * A + a_offs).to(tl.float32)
        m1 = wi[:, :, None] == qi1[None, None, :]
        tl.store(out_ptr + (k * 2 + 1) * C + c_offs, tl.sum(tl.sum(tl.where(m1, qv1[None, None, :], 0.0), axis=2) * wv, axis=1) * wg)

    @triton.jit
    def _sdot_h2_bwd(
        go_ptr, qi_ptr, qv_ptr, wi_ptr, wv_ptr, wg_ptr, dqv_ptr, dwv_ptr,
        C: tl.constexpr, A: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        kh = tl.program_id(0)
        k = kh // 2
        a_offs = tl.arange(0, A)
        qi = tl.load(qi_ptr + kh * A + a_offs)
        qv = tl.load(qv_ptr + kh * A + a_offs).to(tl.float32)
        dq = tl.zeros((A,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C)
            w_base = (k * C + c_offs[:, None]) * A + a_offs[None, :]
            wi = tl.load(wi_ptr + w_base)
            wv = tl.load(wv_ptr + w_base).to(tl.float32)
            g = tl.load(go_ptr + kh * C + c_offs).to(tl.float32) * tl.load(wg_ptr + k * C + c_offs).to(tl.float32)
            m = wi[:, :, None] == qi[None, None, :]
            dq += tl.sum(tl.sum(tl.where(m, (g[:, None] * wv)[:, :, None], 0.0), axis=1), axis=0)
            dw = g[:, None] * tl.sum(tl.where(m, qv[None, None, :], 0.0), axis=2)
            tl.atomic_add(dwv_ptr + w_base, dw)
        tl.store(dqv_ptr + kh * A + a_offs, dq)

    @torch.library.custom_op("slm::nearby_sdot_h2", mutates_args=())
    def _nearby_sdot_h2(
        qi: torch.Tensor, qv: torch.Tensor, wi: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
    ) -> torch.Tensor:
        K, H, A = qi.shape
        _, C, _ = wi.shape
        qi, qv, wi, wv, wg = qi.contiguous(), qv.contiguous(), wi.contiguous(), wv.contiguous(), wg.contiguous()
        out = torch.empty((K, H, C), dtype=torch.float32, device=qi.device)
        if K > 0:
            _sdot_h2_fwd[(K, C // 8)](qi, qv, wi, wv, wg, out, C=C, A=A, BLOCK_C=8, num_warps=4)
        return out

    @_nearby_sdot_h2.register_fake
    def _(qi, qv, wi, wv, wg):
        return torch.empty((qi.shape[0], qi.shape[1], wi.shape[1]), dtype=torch.float32, device=qi.device)

    @torch.library.custom_op("slm::nearby_sdot_h2_bwd", mutates_args=())
    def _nearby_sdot_h2_bwd(
        go: torch.Tensor, qi: torch.Tensor, qv: torch.Tensor, wi: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K, H, A = qi.shape
        _, C, _ = wi.shape
        go, qi, qv, wi, wv, wg = go.contiguous(), qi.contiguous(), qv.contiguous(), wi.contiguous(), wv.contiguous(), wg.contiguous()
        dqv = torch.empty((K, H, A), dtype=torch.float32, device=qi.device)
        dwv = torch.zeros((K, C, A), dtype=torch.float32, device=qi.device)
        if K > 0:
            _sdot_h2_bwd[(K * H,)](go, qi, qv, wi, wv, wg, dqv, dwv, C=C, A=A, BLOCK_C=8, num_warps=4)
        return dqv.to(qv.dtype), dwv.to(wv.dtype)

    @_nearby_sdot_h2_bwd.register_fake
    def _(go, qi, qv, wi, wv, wg):
        return torch.empty_like(qv), torch.empty_like(wv)

    def _sdot_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _sdot_bwd(ctx, go):
        dqv, dwv = _nearby_sdot_h2_bwd(go, *ctx.saved_tensors)
        return None, dqv, None, dwv, None

    _nearby_sdot_h2.register_autograd(_sdot_bwd, setup_context=_sdot_setup)


def can_nearby_sdot_h2(idx: torch.Tensor, widx: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and idx.is_cuda
        and idx.ndim == 3
        and idx.shape[1] == 2
        and idx.shape[2] == widx.shape[2]
        and idx.shape[2] in (16, 32)
        and widx.shape[1] % 8 == 0
        and idx.dtype == widx.dtype
        and idx.dtype in (torch.int32, torch.int64)
    )


def nearby_sdot_h2(idx: torch.Tensor, val: torch.Tensor, widx: torch.Tensor, wval: torch.Tensor, weigh: torch.Tensor) -> torch.Tensor:
    return _nearby_sdot_h2(idx, val, widx, wval, weigh)


BUCKETS = (16, 32, 64, 128)
BUCKET_E = {16: 64, 32: 128, 64: 256, 128: 512}
K_MAX = max(BUCKETS) + 1  # +1 dummy sink row at index K_b
E_MAX = max(BUCKET_E.values())


def _bag_dweights(grad: torch.Tensor, table: torch.Tensor, rows: torch.Tensor, offs: torch.Tensor, o2b: torch.Tensor) -> torch.Tensor:
    """Bit-exact `d_per_sample_weights` for 2D fixed-width `F.embedding_bag(..., mode='sum')` without recomputing forward."""
    return torch.ops.aten._embedding_bag_per_sample_weights_backward(
        grad.contiguous(), table, rows.reshape(-1), offs, o2b, 0, -1,
    ).view_as(rows)


def precompute_on_back(model, thoughts, points, start, last, top, b, t, place, place_cs, fd_all, x_dtype):
    """Batch-compute `on_all`, `went_all` `(S, K)` and `back_all` `(S, K, d)` once before forced `beyond()` passes."""
    c, dev, K = model.c, b.device, len(b)
    S = last - start + 1
    if thoughts is not None and start < thoughts.shape[1]:
        av = min(S, thoughts.shape[1] - start)
        g_sl = thoughts[b, start:start + av, :, t].transpose(0, 1).contiguous()
        all_given = g_sl if av == S else torch.cat((g_sl, g_sl.new_full((S - av, K, g_sl.shape[2]), -1)), 0)
    else:
        all_given = b.new_full((S, K, c.slots), -1)
    went_all = (all_given[:, :, 0] != -1).to(torch.int8).cumprod(0).bool()
    on_all = torch.cat((torch.ones((1, K), dtype=torch.bool, device=dev), went_all[:-1]), 0)
    S_feed = min(S, max(0, top - 1 - start))
    if fd_all is not None and S_feed > 0:
        gf = all_given[:S_feed]
        wf = went_all[:S_feed]
        hf = (gf >= 0) & wf[:, :, None]
        bf_back = sum(F.embedding(gf[:, :, k].clamp(min=0), fd_all[k]) * hf[:, :, k, None] for k in range(c.slots)).to(x_dtype)
        if c.point and points is not None:
            if start < points.shape[1]:
                avp = min(S_feed, points.shape[1] - start)
                a_sl = points[b, start:start + avp, :, t].transpose(0, 1).contiguous()
                all_aim = a_sl if avp == S_feed else torch.cat((a_sl, a_sl.new_full((S_feed - avp, K, a_sl.shape[2]), -1)), 0)
            else:
                all_aim = b.new_full((S_feed, K, 2), -1)
            af = all_aim.reshape(-1, 2).clamp(min=0)
            b_exp = b.unsqueeze(0).expand(S_feed, K).reshape(-1)
            t_exp = t.unsqueeze(0).expand(S_feed, K).reshape(-1) if c.point_ctx else None
            got_a = model._span_read(place, b_exp, af[:, 0], af[:, 1], place_cs, t=t_exp).view(S_feed, K, -1)
            bf_back = bf_back + (got_a * ((all_aim[:, :, 0] >= 0) & wf)[:, :, None]).to(x_dtype)
        back_all = bf_back if S_feed == S else torch.cat((bf_back, bf_back.new_zeros((S - S_feed, K, bf_back.shape[-1]))), 0)
    else:
        back_all = torch.zeros((S, K, c.d), dtype=x_dtype, device=dev)
    return on_all, went_all, back_all


class BeyondCGPool:
    """Shared-pool bucketed split CUDA Graphs for `SLM.beyond()` (`K in {16, 32, 64, 128}`)."""

    def __init__(self, model, compile_inner: bool = True, dynamic_compile: bool = True):
        self.m = model
        self.compile_inner = compile_inner
        self.dynamic_compile = dynamic_compile
        self.pool = torch.cuda.graph_pool_handle()
        self.buckets = {}
        self.shared_bufs = None
        self.buf_sig = None
        self.a_params = None
        self.b_params = None
        self.all_params = None
        self.param_ptrs = None
        self.d_params = None
        self.a_pidx = None
        self.b_pidx = None
        self._compiled_a = None
        self._compiled_b = None
        self.seg_counter = 0
        self.active_seg_id = -1

    @staticmethod
    def pick_bucket(K: int, E: int):
        for kb in BUCKETS:
            if K <= kb and E <= BUCKET_E[kb]:
                return kb
        return None

    def _check_params_valid(self):
        if self.all_params is not None:
            if tuple(p.data_ptr() for p in self.all_params) != self.param_ptrs:
                self.reset()

    def reset(self):
        self.buckets.clear()
        self.shared_bufs = None
        self.buf_sig = None
        self.all_params = self.a_params = self.b_params = self.param_ptrs = self.d_params = None
        self._compiled_a = self._compiled_b = None
        self.active_seg_id = -1

    def _part_a(self, xk, sk, phk, on, lift, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k, *rest):
        from .memory import nearby_rows_scatter_heads
        m = self.m
        n_loop = len(m.loop)
        wins = list(rest[:n_loop])
        midk = list(rest[n_loop:]) if len(rest) > n_loop else None
        hnk = m.norm(xk)
        xk_in = xk if xak is None else xk + xak
        xk_in = xk_in + torch.where(on[:, None], m._mhc_read_2d(hnk, sk), 0).to(xk.dtype)
        xk_in = xk_in + torch.where(on[:, None], m._ares_read_2d(hnk, phk, None), 0).to(xk.dtype)
        out_b = m._rows_blocks(xk_in, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk)
        y, new_midk = out_b if midk is not None else (out_b, [])
        h_m, _, z = m.mem.query_heads(y[None])
        z_idx, z_val = z[0][0], z[1][0]
        nb = nearby_rows_scatter_heads(m.mem, (z_idx, z_val), (weigh, err, widx, wval))
        return (y, h_m[0], z_idx, z_val, nb, hnk, xk_in, *new_midk)

    def _part_b(self, xk, sk, phk, on, back, got_mem, gd, y, h_m, nb, hnk, xk_in):
        m = self.m
        got = m.mem.out_heads(None, [got_mem, nb])
        gate, counts = m._read_gate_parts(y, on[:, None], h_m)
        got = got * gate
        cand = y + got
        dx = cand - xk
        cand = xk + m._step_gate(hnk, dx, gd) * dx
        new = torch.where(on[:, None], cand, xk).to(xk.dtype)
        hk = m.norm(new)
        sk_stop = m._halt(hk, new, xk)
        sk_out = m._mhc_write_2d(hk, new - xk_in, sk, use_bmm=False, on=on)
        phk_out = m._phist_push(phk, hk, on[:, None], delta=(new - xk_in) if m.c.loopback else None)
        xn = new + back
        return new, hk, sk_stop, counts, sk_out, phk_out, xn

    def _init_shared(self, sample):
        sig = (sample["xk"].device, sample["xk"].dtype, sample["err"].dtype, sample["got_dt"],
               sample["hm_dt"], sample["zidx_dt"], sample["zval_dt"], sample["wins"][0].dtype, sample["wval"].dtype)
        if self.shared_bufs is not None:
            if self.buf_sig == sig:
                return
            self.reset()
        dev = sample["xk"].device
        xdt = sample["xk"].dtype
        edt = sample["err"].dtype
        mdt = sample["got_dt"]
        d = sample["xk"].shape[-1]
        n_loop = len(sample["wins"])
        n_mid = len(sample["midk"])
        C2, g, hd2 = sample["wins"][0].shape[1:]
        C, dv = sample["err"].shape[1:]
        A = sample["widx"].shape[-1]
        H = self.m.mem.read_h
        S_l = sample["sk"].shape[1]
        P_h, P_d = sample["phk"].shape[1:]
        ck_tail = sample["ck"].shape[1:]
        sb = dict(
            xk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            sk=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            phk=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            midk=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            on=torch.zeros((K_MAX,), dtype=torch.bool, device=dev),
            back=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            got_mem=torch.zeros((K_MAX, H, dv), dtype=mdt, device=dev),
            gd=torch.zeros((K_MAX, 1), dtype=torch.bool, device=dev),
            lift=torch.zeros_like(sample["lift"]),
            ck=torch.zeros((K_MAX, *ck_tail), dtype=sample["ck"].dtype, device=dev),
            sees=torch.zeros((K_MAX, 1, 1, C2), dtype=torch.bool, device=dev),
            wi=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            wj=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            ww=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            weigh=torch.zeros((K_MAX, C), dtype=sample["weigh"].dtype, device=dev),
            err=torch.zeros((K_MAX, C, dv), dtype=edt, device=dev),
            widx=torch.zeros((K_MAX, C, A), dtype=sample["widx"].dtype, device=dev),
            wval=torch.zeros((K_MAX, C, A), dtype=sample["wval"].dtype, device=dev),
            xak=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            v0k_meta=(g, hd2 // 2, sample["v0k"].dtype),
            wins=[torch.zeros((K_MAX, C2, g, hd2), dtype=sample["wins"][0].dtype, device=dev) for _ in range(n_loop)],
            d_lift=torch.zeros_like(sample["lift"]),
            d_err=torch.zeros((K_MAX, C, dv), dtype=edt, device=dev),
            d_wval=torch.zeros((K_MAX, C, A), dtype=sample["wval"].dtype, device=dev),
            d_xak=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            d_wins=[torch.zeros((K_MAX, C2, g, hd2), dtype=sample["wins"][0].dtype, device=dev) for _ in range(n_loop)],
            y=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            h_m=torch.zeros((K_MAX, d), dtype=sample["hm_dt"], device=dev),
            z_idx=torch.zeros((K_MAX, H, A), dtype=sample["zidx_dt"], device=dev),
            z_val=torch.zeros((K_MAX, H, A), dtype=sample["zval_dt"], device=dev),
            nb=torch.zeros((K_MAX, H, dv), dtype=edt, device=dev),
            hnk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            xk_in=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            midk_out=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            new=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            hk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            sk_stop=torch.zeros((K_MAX,), dtype=torch.float32, device=dev),
            counts=torch.zeros((3,), dtype=torch.float32, device=dev),
            counts_sum=torch.zeros((3,), dtype=torch.float32, device=dev),
            sk_out=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            phk_out=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            xn=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_new=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_hk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_stop=torch.zeros((K_MAX,), dtype=torch.float32, device=dev),
            g_counts=torch.zeros((3,), dtype=torch.float32, device=dev),
            g_sk_out=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            g_phk_out=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            g_xn=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            d_got_mem=torch.zeros((K_MAX, H, dv), dtype=mdt, device=dev),
            d_z_val=torch.zeros((K_MAX, H, A), dtype=sample["zval_dt"], device=dev),
            g_y=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_hm=torch.zeros((K_MAX, d), dtype=sample["hm_dt"], device=dev),
            g_nb=torch.zeros((K_MAX, H, dv), dtype=edt, device=dev),
            g_hnk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_xk_in=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_midk_out=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            d_xk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            d_sk=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            d_phk=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            d_midk=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
        )
        sb["sees"][:, :, :, 0] = True
        self.shared_bufs = sb
        self.buf_sig = sig

    def get_bucket(self, kb: int, ac_enabled: bool, ac_dtype, sample):
        self._check_params_valid()
        key = (kb, ac_enabled, ac_dtype)
        bkt = self.buckets.get(key)
        if bkt is not None and (sample is None or self.buf_sig is not None):
            return bkt
        if sample is not None:
            self._init_shared(sample)
        sb = self.shared_bufs
        kp = kb + 1
        eb = BUCKET_E[kb]
        n_loop = len(sb["wins"])
        n_mid = len(sb["midk"])
        g_h, hd_h, vdt = sb["v0k_meta"]
        dev = sb["xk"].device

        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
            torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)

        leaf = lambda t: t.detach().requires_grad_(True)
        xk_l, sk_l, phk_l = leaf(sb["xk"][:kp]), leaf(sb["sk"][:kp]), leaf(sb["phk"][:kp])
        midk_l = [leaf(m_[:kp]) for m_ in sb["midk"]]
        on_s, gd_s = sb["on"][:kp], sb["gd"][:kp]
        back_l, got_l = leaf(sb["back"][:kp]), leaf(sb["got_mem"][:kp])
        lift_l = leaf(sb["lift"])
        ck_s, sees_s = sb["ck"][:kp], sb["sees"][:kp]
        wi_s, wj_s, ww_s = sb["wi"][:eb], sb["wj"][:eb], sb["ww"][:eb]
        weigh_s, err_l, widx_s, wval_l = sb["weigh"][:kp], leaf(sb["err"][:kp]), sb["widx"][:kp], leaf(sb["wval"][:kp])
        xak_l = leaf(sb["xak"][:kp])
        v0k_buf = torch.zeros((1, g_h, kp, hd_h), dtype=vdt, device=dev)
        dv0k_buf = torch.zeros_like(v0k_buf)
        v0k_l = leaf(v0k_buf)
        wins_l = [leaf(w_[:kp]) for w_ in sb["wins"]]

        wi_s.fill_(kb)
        wj_s.fill_(kb)
        ww_s.copy_(torch.arange(eb, device=dev))
        sees_s.zero_()
        sees_s[:, :, :, 0] = True
        on_s.zero_()
        on_s[0] = True

        y_l, hm_l, nb_l = leaf(sb["y"][:kp]), leaf(sb["h_m"][:kp]), leaf(sb["nb"][:kp])
        hnk_l, xkin_l = leaf(sb["hnk"][:kp]), leaf(sb["xk_in"][:kp])
        xk_bl, sk_bl, phk_bl = leaf(sb["xk"][:kp]), leaf(sb["sk"][:kp]), leaf(sb["phk"][:kp])

        ac = lambda: torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False)

        if self.all_params is None:
            cand_p = [p for p in self.m.parameters() if p.requires_grad]
            with ac():
                oa = self._part_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
                a_diff = [oa[0], oa[1], oa[3], oa[4], oa[5], oa[6], *oa[7:]]
                ga_all = torch.autograd.grad(a_diff, cand_p, [torch.ones_like(t) for t in a_diff], allow_unused=True)
                self.a_params = [p for p, g in zip(cand_p, ga_all) if g is not None]
                ob = self._part_b(xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, nb_l, hnk_l, xkin_l)
                gb_all = torch.autograd.grad(ob, cand_p, [torch.ones_like(t) for t in ob], allow_unused=True)
                self.b_params = [p for p, g in zip(cand_p, gb_all) if g is not None]
            seen_id = set()
            self.all_params = []
            for p in self.a_params + self.b_params:
                if id(p) not in seen_id:
                    seen_id.add(id(p))
                    self.all_params.append(p)
            p_idx = {id(p): i for i, p in enumerate(self.all_params)}
            self.param_ptrs = tuple(p.data_ptr() for p in self.all_params)
            self.d_params = [torch.zeros_like(p) for p in self.all_params]
            self.a_pidx = [p_idx[id(p)] for p in self.a_params]
            self.b_pidx = [p_idx[id(p)] for p in self.b_params]
            del oa, a_diff, ga_all, ob, gb_all

        if self.compile_inner:
            if self.dynamic_compile:
                if self._compiled_a is None:
                    self._compiled_a = torch.compile(self._part_a, fullgraph=True, dynamic=True)
                    self._compiled_b = torch.compile(self._part_b, fullgraph=True, dynamic=True)
                fn_a, fn_b = self._compiled_a, self._compiled_b
                for td in (xk_l, wi_s, wj_s, ww_s, weigh_s, err_l, widx_s, wval_l, xk_bl):
                    torch._dynamo.maybe_mark_dynamic(td, 0)
                for w_ in wins_l:
                    torch._dynamo.mark_static(w_, 1)
                torch._dynamo.mark_static(sees_s, 3)
            else:
                fn_a = torch.compile(self._part_a, fullgraph=True, dynamic=False)
                fn_b = torch.compile(self._part_b, fullgraph=True, dynamic=False)
        else:
            fn_a, fn_b = self._part_a, self._part_b

        a_targets = [xk_l, sk_l, phk_l, *midk_l, lift_l, err_l, wval_l, xak_l, v0k_l, *wins_l, *self.a_params]
        b_targets = [xk_bl, sk_bl, phk_bl, got_l, y_l, hm_l, nb_l, hnk_l, xkin_l, *self.b_params]
        a_gouts = [sb["g_y"][:kp], sb["g_hm"][:kp], sb["d_z_val"][:kp], sb["g_nb"][:kp], sb["g_hnk"][:kp], sb["g_xk_in"][:kp], *(g[:kp] for g in sb["g_midk_out"])]
        b_gouts = [sb["g_new"][:kp], sb["g_hk"][:kp], sb["g_stop"][:kp], sb["g_counts"], sb["g_sk_out"][:kp], sb["g_phk_out"][:kp], sb["g_xn"][:kp]]

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with ac():
                    oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
                    ga = torch.autograd.grad([oa[0], oa[1], oa[3], oa[4], oa[5], oa[6], *oa[7:]], a_targets, a_gouts, allow_unused=True)
                    ob = fn_b(xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, nb_l, hnk_l, xkin_l)
                    gb = torch.autograd.grad(ob, b_targets, b_gouts, allow_unused=True)
                del oa, ga, ob, gb
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture in exact backward replay order: `ga_fwd -> gb_fwd -> gb_bwd -> ga_bwd`.
        # Keeping `oa` alive across `gb_fwd`/`gb_bwd` guarantees zero pool aliasing without `retain_graph=True`
        # (preserving AOTAutograd donated-buffer optimization inside `ga_bwd` and `gb_bwd`).
        ga_fwd = torch.cuda.CUDAGraph()
        gb_fwd = torch.cuda.CUDAGraph()
        gb_bwd = torch.cuda.CUDAGraph()
        ga_bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga_fwd, pool=self.pool, stream=s):
            with ac():
                oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
            with torch.no_grad():
                sb["y"][:kp].copy_(oa[0]); sb["h_m"][:kp].copy_(oa[1])
                sb["z_idx"][:kp].copy_(oa[2]); sb["z_val"][:kp].copy_(oa[3])
                sb["nb"][:kp].copy_(oa[4]); sb["hnk"][:kp].copy_(oa[5]); sb["xk_in"][:kp].copy_(oa[6])
                for i in range(n_mid):
                    sb["midk_out"][i][:kp].copy_(oa[7 + i])
        with torch.cuda.graph(gb_fwd, pool=self.pool, stream=s):
            with ac():
                ob = fn_b(xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, nb_l, hnk_l, xkin_l)
            with torch.no_grad():
                sb["new"][:kp].copy_(ob[0]); sb["hk"][:kp].copy_(ob[1]); sb["sk_stop"][:kp].copy_(ob[2])
                sb["counts"].copy_(ob[3]); sb["counts_sum"].add_(ob[3])
                sb["sk_out"][:kp].copy_(ob[4]); sb["phk_out"][:kp].copy_(ob[5]); sb["xn"][:kp].copy_(ob[6])
        with torch.cuda.graph(gb_bwd, pool=self.pool, stream=s):
            gb = torch.autograd.grad(ob, b_targets, b_gouts, allow_unused=True)
            with torch.no_grad():
                def _cp(dst, g):
                    if g is not None: dst.copy_(g)
                    else: dst.zero_()
                _cp(sb["d_xk"][:kp], gb[0]); _cp(sb["d_sk"][:kp], gb[1]); _cp(sb["d_phk"][:kp], gb[2])
                _cp(sb["d_got_mem"][:kp], gb[3])
                _cp(sb["g_y"][:kp], gb[4]); _cp(sb["g_hm"][:kp], gb[5]); _cp(sb["g_nb"][:kp], gb[6])
                _cp(sb["g_hnk"][:kp], gb[7]); _cp(sb["g_xk_in"][:kp], gb[8])
                p = 9
                for pi in self.b_pidx:
                    if gb[p] is not None: self.d_params[pi].add_(gb[p])
                    p += 1
        del ob, gb
        with torch.cuda.graph(ga_bwd, pool=self.pool, stream=s):
            ga = torch.autograd.grad([oa[0], oa[1], oa[3], oa[4], oa[5], oa[6], *oa[7:]], a_targets, a_gouts, allow_unused=True)
            with torch.no_grad():
                p = 0
                if ga[p] is not None: sb["d_xk"][:kp].add_(ga[p])
                p += 1
                if ga[p] is not None: sb["d_sk"][:kp].add_(ga[p])
                p += 1
                if ga[p] is not None: sb["d_phk"][:kp].add_(ga[p])
                p += 1
                for i in range(n_mid):
                    if ga[p] is not None: sb["d_midk"][i][:kp].copy_(ga[p])
                    else: sb["d_midk"][i][:kp].zero_()
                    p += 1
                if ga[p] is not None: sb["d_lift"].add_(ga[p])
                p += 1
                if ga[p] is not None: sb["d_err"][:kp].add_(ga[p])
                p += 1
                if ga[p] is not None: sb["d_wval"][:kp].add_(ga[p])
                p += 1
                if ga[p] is not None: sb["d_xak"][:kp].add_(ga[p])
                p += 1
                if ga[p] is not None: dv0k_buf.add_(ga[p])
                p += 1
                for i in range(n_loop):
                    if ga[p] is not None: sb["d_wins"][i][:kp].add_(ga[p])
                    p += 1
                for pi in self.a_pidx:
                    if ga[p] is not None: self.d_params[pi].add_(ga[p])
                    p += 1
        # Release all autograd refs so other buckets reuse the exact same pool pages!
        del oa, ga

        bkt = dict(kb=kb, kp=kp, eb=eb, ga_fwd=ga_fwd, ga_bwd=ga_bwd, gb_fwd=gb_fwd, gb_bwd=gb_bwd,
                   v0k_buf=v0k_buf, dv0k_buf=dv0k_buf)
        self.buckets[key] = bkt
        return bkt

    def load_invariants(self, bkt, K, lift, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k, wins):
        sb = self.shared_bufs
        kp, kb, eb = bkt["kp"], bkt["kb"], bkt["eb"]
        E = len(wi)
        with torch.no_grad():
            sb["lift"].copy_(lift)
            sb["ck"][:K].copy_(ck); sb["ck"][K:kp].zero_()
            sb["sees"][:K].copy_(sees)
            if K < kp:
                sb["sees"][K:kp].zero_()
                sb["sees"][K:kp, :, :, 0] = True
            if E:
                sb["wi"][:E].copy_(wi); sb["wj"][:E].copy_(wj); sb["ww"][:E].copy_(ww)
            if E < eb:
                sb["wi"][E:eb].fill_(kb); sb["wj"][E:eb].fill_(kb)
                sb["ww"][E:eb].copy_(torch.arange(eb - E, device=wi.device))
            sb["weigh"][:K].copy_(weigh); sb["weigh"][K:kp].zero_()
            sb["err"][:K].copy_(err); sb["err"][K:kp].zero_()
            sb["widx"][:K].copy_(widx); sb["widx"][K:kp].zero_()
            sb["wval"][:K].copy_(wval); sb["wval"][K:kp].zero_()
            sb["xak"][:K].copy_(xak); sb["xak"][K:kp].zero_()
            bkt["v0k_buf"][:, :, :K].copy_(v0k); bkt["v0k_buf"][:, :, K:].zero_()
            for i, w in enumerate(wins):
                sb["wins"][i][:K].copy_(w); sb["wins"][i][K:kp].zero_()
            sb["gd"][:kp].zero_()
            sb["on"][K:kp].zero_()
            sb["back"][K:kp].zero_()
            sb["got_mem"][K:kp].zero_()
            sb["xk"][K:kp].zero_(); sb["sk"][K:kp].zero_(); sb["phk"][K:kp].zero_()
            for m_ in sb["midk"]:
                m_[K:kp].zero_()


class _BeyondCGFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pool_obj, bkt, K, S, on_all, ck, sees, wi, wj, ww, weigh, widx, own, laid_flat, keys, dv,
                pk, pl, bag_bid,
                xk, sk, phk, back_all, lift, err, wval, xak, v0k, compact_flat, bag_tok, *wins_mid_params):
        n_loop = len(pool_obj.m.loop)
        n_mid = n_loop - 1
        wins = wins_mid_params[:n_loop]
        midk = wins_mid_params[n_loop:n_loop + n_mid]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        dev = xk.device
        pool_obj.seg_counter += 1
        seg_id = pool_obj.seg_counter
        pool_obj.load_invariants(bkt, K, lift, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k, wins)
        pool_obj.active_seg_id = seg_id

        has_pk = pk is not None and len(pk) > 0 and compact_flat is not None
        idt = torch.int32 if (sb["z_idx"].dtype == torch.int32 and laid_flat.shape[0] < (1 << 30)) else torch.int64
        if has_pk and compact_flat.shape[0] >= (1 << 30):
            idt = torch.int64
        own_col = own.to(idt)[:, None, None] * keys
        pl_col = (pl.to(idt)[:, None, None] * keys) if has_pk else None
        A = widx.shape[-1]

        hs_out = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        stops_out = torch.empty((S, K), dtype=torch.float32, device=dev)
        xks_out = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)

        ckpt_xk = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        ckpt_sk = torch.empty((S, K, sk.shape[1], sk.shape[2]), dtype=sk.dtype, device=dev)
        ckpt_phk = torch.empty((S, K, phk.shape[1], phk.shape[2]), dtype=phk.dtype, device=dev)
        ckpt_midk = [torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev) for _ in range(n_mid)]
        ckpt_rows = torch.empty((S, K * H, A), dtype=idt, device=dev)
        ckpt_zv = torch.empty((S, K, H, A), dtype=sb["z_val"].dtype, device=dev)
        ckpt_got = torch.empty((S, K, H, dv), dtype=laid_flat.dtype, device=dev)

        with torch.no_grad():
            sb["counts_sum"].zero_()
            sb["xk"][:K].copy_(xk)
            sb["sk"][:K].copy_(sk)
            sb["phk"][:K].copy_(phk)
            for i in range(n_mid):
                sb["midk"][i][:K].copy_(midk[i])

            ga_fwd, gb_fwd = bkt["ga_fwd"], bkt["gb_fwd"]
            cdt = compact_flat.dtype if has_pk else laid_flat.dtype
            for s in range(S):
                ckpt_xk[s].copy_(sb["xk"][:K])
                ckpt_sk[s].copy_(sb["sk"][:K])
                ckpt_phk[s].copy_(sb["phk"][:K])
                for i in range(n_mid):
                    ckpt_midk[i][s].copy_(sb["midk"][i][:K])
                sb["on"][:K].copy_(on_all[s])
                sb["back"][:K].copy_(back_all[s])

                ga_fwd.replay()

                zi = sb["z_idx"][:K]
                zv = sb["z_val"][:K]
                ckpt_zv[s].copy_(zv)
                rows_s = (zi.to(idt) + own_col).flatten(0, 1)
                ckpt_rows[s].copy_(rows_s)
                gm = F.embedding_bag(rows_s, laid_flat, per_sample_weights=zv.flatten(0, 1).to(laid_flat.dtype), mode="sum").view(K, H, dv)
                if has_pk:
                    s_rows = (zi[pk].to(idt) + pl_col).flatten(0, 1)
                    ge = F.embedding_bag(s_rows, compact_flat, per_sample_weights=zv[pk].flatten(0, 1).to(cdt), mode="sum").view(len(pk), H, dv)
                    gm = gm.index_add(0, pk, ge.to(gm.dtype))
                ckpt_got[s].copy_(gm)
                sb["got_mem"][:K].copy_(gm)

                gb_fwd.replay()

                xks_out[s].copy_(sb["new"][:K])
                hs_out[s].copy_(sb["hk"][:K])
                stops_out[s].copy_(sb["sk_stop"][:K])
                sb["xk"][:K].copy_(sb["xn"][:K])
                sb["sk"][:K].copy_(sb["sk_out"][:K])
                sb["phk"][:K].copy_(sb["phk_out"][:K])
                for i in range(n_mid):
                    sb["midk"][i][:K].copy_(sb["midk_out"][i][:K])

            xk_final = sb["xk"][:K].clone()
            sk_final = sb["sk"][:K].clone()
            phk_final = sb["phk"][:K].clone()
            midk_final = tuple(sb["midk"][i][:K].clone() for i in range(n_mid))
            counts_sum = sb["counts_sum"].clone()

        ctx.pool_obj = pool_obj; ctx.bkt = bkt; ctx.K = K; ctx.S = S
        ctx.keys = keys; ctx.dv = dv; ctx.n_loop = n_loop; ctx.n_mid = n_mid
        ctx.seg_id = seg_id; ctx.bag_bid = bag_bid; ctx.has_pk = has_pk
        ctx.save_for_backward(
            on_all, back_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
            laid_flat, ck, sees, wi, wj, ww, weigh, widx,
            lift, err, wval, xak, v0k,
            *ckpt_midk, *wins,
            *([pk, pl_col, compact_flat] if has_pk else []),
        )
        return (xk_final, hs_out, stops_out, xks_out, counts_sum, sk_final, phk_final, *midk_final)

    @staticmethod
    def backward(ctx, g_xk_fin, g_hs, g_stops, g_xks, g_counts, g_sk_fin, g_phk_fin, *g_midk_fin):
        from . import memory as smem
        pool_obj, bkt, K, S = ctx.pool_obj, ctx.bkt, ctx.K, ctx.S
        n_loop, n_mid, dv = ctx.n_loop, ctx.n_mid, ctx.dv
        kp = bkt["kp"]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        saved = ctx.saved_tensors
        (on_all, back_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
         laid_flat, ck, sees, wi, wj, ww, weigh, widx,
         lift, err, wval, xak, v0k) = saved[:21]
        p = 21
        ckpt_midk = saved[p:p + n_mid]; p += n_mid
        wins = saved[p:p + n_loop]; p += n_loop
        if ctx.has_pk:
            pk, pl_col, compact_flat = saved[p:p + 3]
        else:
            pk = pl_col = compact_flat = None

        if pool_obj.active_seg_id != ctx.seg_id:
            pool_obj.load_invariants(bkt, K, lift, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k, wins)
            pool_obj.active_seg_id = ctx.seg_id

        dev = laid_flat.device
        idt = ckpt_rows.dtype
        A = ckpt_rows.shape[-1]
        offs_laid = torch.arange(0, K * H * A, A, device=dev, dtype=idt)
        o2b_laid = torch.arange(K * H, device=dev, dtype=idt).repeat_interleave(A)
        if ctx.has_pk:
            P = len(pk)
            cdt = compact_flat.dtype
            offs_pk = torch.arange(0, P * H * A, A, device=dev, dtype=idt)
            o2b_pk = torch.arange(P * H, device=dev, dtype=idt).repeat_interleave(A)
            set_rows_all = torch.empty((S, P * H, A), dtype=idt, device=dev)
            set_zv_all = torch.empty((S, P * H, A), dtype=cdt, device=dev)
            set_dg_all = torch.empty((S, P * H, dv), dtype=cdt, device=dev)

        with torch.no_grad():
            sb["d_lift"].zero_(); sb["d_err"][:kp].zero_(); sb["d_wval"][:kp].zero_()
            sb["d_xak"][:kp].zero_(); bkt["dv0k_buf"].zero_()
            for dw in sb["d_wins"]:
                dw[:kp].zero_()
            for dp in pool_obj.d_params:
                dp.zero_()
            sb["g_new"][K:kp].zero_(); sb["g_hk"][K:kp].zero_(); sb["g_stop"][K:kp].zero_()
            sb["g_sk_out"][K:kp].zero_(); sb["g_phk_out"][K:kp].zero_(); sb["g_xn"][K:kp].zero_()
            sb["d_z_val"][K:kp].zero_()
            for gm_ in sb["g_midk_out"]:
                gm_[K:kp].zero_()
            sb["g_counts"].copy_(g_counts) if g_counts is not None else sb["g_counts"].zero_()

            sb["d_xk"][:K].copy_(g_xk_fin) if g_xk_fin is not None else sb["d_xk"][:K].zero_()
            sb["d_sk"][:K].copy_(g_sk_fin) if g_sk_fin is not None else sb["d_sk"][:K].zero_()
            sb["d_phk"][:K].copy_(g_phk_fin) if g_phk_fin is not None else sb["d_phk"][:K].zero_()
            for i in range(n_mid):
                if g_midk_fin[i] is not None: sb["d_midk"][i][:K].copy_(g_midk_fin[i])
                else: sb["d_midk"][i][:K].zero_()

            g_back_all = torch.empty_like(back_all)
            d_got_all = torch.empty((S, K * H, dv), dtype=laid_flat.dtype, device=dev)
            ga_fwd, ga_bwd, gb_fwd, gb_bwd = bkt["ga_fwd"], bkt["ga_bwd"], bkt["gb_fwd"], bkt["gb_bwd"]
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if ctx.has_pk else None

            for s in range(S - 1, -1, -1):
                g_back_all[s].copy_(sb["d_xk"][:K])
                sb["g_xn"][:K].copy_(sb["d_xk"][:K])
                sb["g_sk_out"][:K].copy_(sb["d_sk"][:K])
                sb["g_phk_out"][:K].copy_(sb["d_phk"][:K])
                for i in range(n_mid):
                    sb["g_midk_out"][i][:K].copy_(sb["d_midk"][i][:K])
                sb["g_new"][:K].copy_(g_xks[s]) if g_xks is not None else sb["g_new"][:K].zero_()
                sb["g_hk"][:K].copy_(g_hs[s]) if g_hs is not None else sb["g_hk"][:K].zero_()
                sb["g_stop"][:K].copy_(g_stops[s]) if g_stops is not None else sb["g_stop"][:K].zero_()

                sb["xk"][:K].copy_(ckpt_xk[s])
                sb["sk"][:K].copy_(ckpt_sk[s])
                sb["phk"][:K].copy_(ckpt_phk[s])
                for i in range(n_mid):
                    sb["midk"][i][:K].copy_(ckpt_midk[i][s])
                sb["on"][:K].copy_(on_all[s])
                sb["back"][:K].copy_(back_all[s])
                sb["got_mem"][:K].copy_(ckpt_got[s])

                ga_fwd.replay()
                gb_fwd.replay()
                gb_bwd.replay()

                dg_s = sb["d_got_mem"][:K]
                dg_flat = dg_s.reshape(-1, dv)
                d_got_all[s].copy_(dg_flat)

                d_zv = _bag_dweights(dg_flat, laid_c, ckpt_rows[s], offs_laid, o2b_laid).view(K, H, A)
                if ctx.has_pk:
                    s_rows = (sb["z_idx"][:K][pk].to(idt) + pl_col).flatten(0, 1).contiguous()
                    dg_p = dg_s[pk].reshape(-1, dv).to(cdt)
                    d_zvp = _bag_dweights(dg_p, comp_c, s_rows, offs_pk, o2b_pk).view(P, H, A)
                    d_zv = d_zv.index_add(0, pk, d_zvp.to(d_zv.dtype))
                    set_rows_all[s].copy_(s_rows)
                    set_zv_all[s].copy_(ckpt_zv[s][pk].flatten(0, 1).to(cdt))
                    set_dg_all[s].copy_(dg_p)
                sb["d_z_val"][:K].copy_(d_zv.to(sb["d_z_val"].dtype))

                ga_bwd.replay()

            if ctx.bag_bid is not None:
                bucket = smem._SHARED_BUCKETS.get(int(ctx.bag_bid.item()))
                if bucket is not None:
                    bucket.append((
                        ckpt_rows.reshape(-1, A),
                        ckpt_zv.reshape(-1, A),
                        d_got_all.reshape(-1, dv),
                    ))

            d_compact = None
            if ctx.has_pk and compact_flat.requires_grad:
                with torch.enable_grad():
                    ctbl = compact_flat.detach().requires_grad_()
                    got_c = F.embedding_bag(set_rows_all.reshape(-1, A), ctbl, per_sample_weights=set_zv_all.reshape(-1, A), mode="sum")
                    d_compact = torch.autograd.grad(got_c, ctbl, set_dg_all.reshape(-1, dv))[0]

            g_xk0 = sb["d_xk"][:K].clone()
            g_sk0 = sb["d_sk"][:K].clone()
            g_phk0 = sb["d_phk"][:K].clone()
            g_midk0 = tuple(sb["d_midk"][i][:K].clone() for i in range(n_mid))
            g_lift = sb["d_lift"].clone()
            g_err = sb["d_err"][:K].clone()
            g_wval = sb["d_wval"][:K].clone()
            g_xak = sb["d_xak"][:K].clone()
            g_v0k = bkt["dv0k_buf"][:, :, :K].clone()
            g_wins = tuple(sb["d_wins"][i][:K].clone() for i in range(n_loop))
            g_params = tuple(dp.clone() for dp in pool_obj.d_params)
            g_bag_tok = laid_flat.new_zeros(()) if ctx.bag_bid is not None else None

        return (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None,
            g_xk0, g_sk0, g_phk0, g_back_all, g_lift, g_err, g_wval, g_xak, g_v0k, d_compact, g_bag_tok,
            *g_wins, *g_midk0, *g_params,
        )


def try_beyond_cg(model, x, rows, start, cis, seen, sets, feeds, place, thoughts, points, forced, near, shared,
                  count, xa, free, own_fed, lanes, v0, mid, place_cs, phist, ran, pick, said, aimed, cap):
    """Run forced `SLM.beyond()` via `BeyondCGPool` if all guards match; return `None` to fall back cleanly."""
    from .memory import Loaded
    c = model.c
    D = c.max_loops
    top = c.top if cap is None else min(c.top, max(D, int(cap)))
    last = thoughts.shape[1] if thoughts is not None else D - 1
    if (not forced or not x.is_cuda or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or pick is not None or said is not None or aimed is not None or free is not None
            or own_fed is not None or ran is not None or start < model.PASS_HIST - 1
            or model.mem.slow or model.mem.read_h <= 1 or not c.mem_gate or not c.step_gate
            or lanes is None or phist is None or xa is None or v0 is None or mid is None or near is None
            or shared is None or last < start or len(rows) == 0 or len(rows) > max(BUCKETS)
            or (sets is not None and not isinstance(sets, Loaded))):
        return None
    (B, T, _), (b, t), K, lift = x.shape, rows.unbind(1), len(rows), model.passes[D - 1]
    wins, sees, wi, wj, ww = model._windows(x, lift, cis, b, t, v0, mid, xa=xa)
    kb = BeyondCGPool.pick_bucket(K, len(wi))
    if kb is None:
        return None
    pool_obj = getattr(model, "_beyond_cg_pool", None)
    if pool_obj is None:
        pool_obj = BeyondCGPool(model, compile_inner=True, dynamic_compile=getattr(model, "_beyond_cg_dynamic", True))
        model._beyond_cg_pool = pool_obj
    v0k = v0[b, :, t].transpose(0, 1)[None].contiguous()
    midk = [mm[b, t] for mm in mid]
    xk, ck, xak = x[b, t], cis[t], xa[b, t]
    sk = model._lanes_pick(lanes, b, t, B, T)[0] if isinstance(lanes, tuple) else lanes[b, t]
    phk = model._phist_pick(phist, b, t, B, T)[0] if isinstance(phist, tuple) else phist[b, t]
    own, pairs, inner = model._rows_ready(b, t, seen.shape[1], sets, near)
    weigh, err, widx, wval = inner
    laid = seen.flatten(0, 1)
    keys_n, dv = laid.shape[-2:]
    laid_flat = laid.detach().reshape(-1, dv)
    has_pk = isinstance(sets, Loaded) and pairs is not None and len(pairs[0]) > 0
    compact_flat = sets.compact.reshape(-1, dv) if has_pk else None
    pk, pl = pairs if has_pk else (None, None)
    fd_all = (feeds or model.feeds()) if c.feed else None
    on_all, _, back_all = precompute_on_back(model, thoughts, points, start, last, top, b, t, place, place_cs, fd_all, xk.dtype)
    S = last - start + 1
    bag_tok, bag_bid = shared
    ac_enabled = torch.is_autocast_enabled("cuda")
    ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else xk.dtype
    key = (kb, ac_enabled, ac_dtype)
    pool_obj._check_params_valid()
    if key not in pool_obj.buckets:
        with torch.no_grad(), torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
            hm0, _, z0 = model.mem.query_heads(xk[:1][None])
        sample = dict(xk=xk, sk=sk, phk=phk, midk=midk, lift=lift, ck=ck, weigh=weigh, err=err,
                      widx=widx, wval=wval, v0k=v0k, wins=wins, got_dt=laid_flat.dtype,
                      hm_dt=hm0.dtype, zidx_dt=z0[0].dtype, zval_dt=z0[1].dtype)
        bkt = pool_obj.get_bucket(kb, ac_enabled, ac_dtype, sample)
    else:
        bkt = pool_obj.buckets[key]
    out = _BeyondCGFn.apply(
        pool_obj, bkt, K, S, on_all, ck, sees, wi, wj, ww, weigh, widx, own, laid_flat, keys_n, dv,
        pk, pl, bag_bid,
        xk, sk, phk, back_all, lift, err, wval, xak, v0k, compact_flat, bag_tok,
        *wins, *midk, *pool_obj.all_params,
    )
    xk_fin, hs_out, stops_out, xks_out, counts_sum = out[:5]
    if model._reads is not None:
        model._reads.append(counts_sum)
    more = on_all.sum()
    if count is not None:
        count.index_put_((b, t), on_all.sum(0).to(count.dtype), accumulate=True)
    late = (b, t, hs_out, stops_out, on_all) + ((xks_out,) if c.coda else ())
    return x.index_put((b, t), xk_fin.to(x.dtype)), more, late
