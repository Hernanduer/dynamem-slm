"""Fused Triton kernel for pointer scoring (`SLM.aims` with `ahead=True, point_rope=0`).

Computes `score[k, a, w] = dot(ask_n[k, a], key(k, w)) / sqrt(P)` directly from pre-summed
`(B, T, P)` `kn_full` plus 2-slot causal boundary keys `kn_self` (`pos == t`) and `kn_prev`
(`pos == t - 1`) without materializing `(K, 2C, P)` (~85 MB) or running sort/tolist syncs.
1 launch forward + 1 launch backward, registered via `torch.library.custom_op`.
"""
import math
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as tl_math

from .triton_util import cur_stream, dev_idx, run_ck, s_sig


@triton.jit
def _aim_scores_fwd_kernel(
    ask_ptr, kf_ptr, ks_ptr, kp_ptr, b_ptr, t_ptr, base_ptr, out_ptr,
    stride_ak, stride_aa, stride_kb, stride_kt, stride_ks, stride_kp,
    stride_ok, stride_oa,
    W: tl.constexpr, P: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_P: tl.constexpr,
    INV_SQRT_P: tl.constexpr,
):
    k = tl.program_id(0)
    wb = tl.program_id(1)
    w0 = wb * BLOCK_W
    w = w0 + tl.arange(0, BLOCK_W)
    mask_w = w < W

    bi = tl.load(b_ptr + k)
    ti = tl.load(t_ptr + k)
    bs = tl.load(base_ptr + k)

    if bs + w0 > ti:
        z = tl.zeros((BLOCK_W,), dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptr + k * stride_ok + w, z, mask=mask_w)
        tl.store(out_ptr + k * stride_ok + stride_oa + w, z, mask=mask_w)
        return

    p = tl.arange(0, BLOCK_P)
    mask_p = p < P
    q0 = tl.load(ask_ptr + k * stride_ak + p, mask=mask_p, other=0.0).to(tl.float32)
    q1 = tl.load(ask_ptr + k * stride_ak + stride_aa + p, mask=mask_p, other=0.0).to(tl.float32)

    pos = bs + w
    is_full = mask_w & (pos <= ti - 2)
    pos_c = tl.where(is_full, pos, 0)
    kf = tl.load(
        kf_ptr + bi * stride_kb + pos_c[:, None] * stride_kt + p[None, :],
        mask=is_full[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    is_prev = mask_w & (pos == ti - 1)
    if (bs + w0 <= ti - 1) & (ti - 1 < bs + w0 + BLOCK_W):
        kp = tl.load(kp_ptr + k * stride_kp + p, mask=mask_p, other=0.0).to(tl.float32)
        kf = tl.where(is_prev[:, None], kp[None, :], kf)

    is_self = mask_w & (pos == ti)
    if (bs + w0 <= ti) & (ti < bs + w0 + BLOCK_W):
        ks = tl.load(ks_ptr + k * stride_ks + p, mask=mask_p, other=0.0).to(tl.float32)
        kf = tl.where(is_self[:, None], ks[None, :], kf)

    s0 = tl.sum(kf * q0[None, :], axis=1) * INV_SQRT_P
    s1 = tl.sum(kf * q1[None, :], axis=1) * INV_SQRT_P
    tl.store(out_ptr + k * stride_ok + w, s0.to(out_ptr.dtype.element_ty), mask=mask_w)
    tl.store(out_ptr + k * stride_ok + stride_oa + w, s1.to(out_ptr.dtype.element_ty), mask=mask_w)


@triton.jit
def _aim_scores_bwd_kernel(
    gs_ptr, ask_ptr, kf_ptr, ks_ptr, kp_ptr, b_ptr, t_ptr, base_ptr,
    dask_ptr, dkf_ptr, dks_ptr, dkp_ptr,
    stride_gk, stride_ga, stride_ak, stride_aa,
    stride_kb, stride_kt, stride_ks, stride_kp,
    stride_dkb, stride_dkt,
    W: tl.constexpr, P: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_P: tl.constexpr,
    INV_SQRT_P: tl.constexpr,
):
    k = tl.program_id(0)
    p = tl.arange(0, BLOCK_P)
    mask_p = p < P

    bi = tl.load(b_ptr + k)
    ti = tl.load(t_ptr + k)
    bs = tl.load(base_ptr + k)

    q0 = tl.load(ask_ptr + k * stride_ak + p, mask=mask_p, other=0.0).to(tl.float32)
    q1 = tl.load(ask_ptr + k * stride_ak + stride_aa + p, mask=mask_p, other=0.0).to(tl.float32)
    dq0 = tl.zeros((BLOCK_P,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_P,), dtype=tl.float32)

    # Boundary: pos == ti (always in [bs, bs + W) when ti - bs < W)
    w_self = ti - bs
    if (w_self >= 0) & (w_self < W):
        g0_s = tl.load(gs_ptr + k * stride_gk + w_self).to(tl.float32) * INV_SQRT_P
        g1_s = tl.load(gs_ptr + k * stride_gk + stride_ga + w_self).to(tl.float32) * INV_SQRT_P
        ks = tl.load(ks_ptr + k * stride_ks + p, mask=mask_p, other=0.0).to(tl.float32)
        dq0 += g0_s * ks
        dq1 += g1_s * ks
        dks = g0_s * q0 + g1_s * q1
        tl.store(dks_ptr + k * stride_ks + p, dks.to(dks_ptr.dtype.element_ty), mask=mask_p)
    else:
        tl.store(dks_ptr + k * stride_ks + p, tl.zeros((BLOCK_P,), dtype=dks_ptr.dtype.element_ty), mask=mask_p)

    # Boundary: pos == ti - 1 (only when ti > bs)
    w_prev = ti - 1 - bs
    if (w_prev >= 0) & (w_prev < W):
        g0_p = tl.load(gs_ptr + k * stride_gk + w_prev).to(tl.float32) * INV_SQRT_P
        g1_p = tl.load(gs_ptr + k * stride_gk + stride_ga + w_prev).to(tl.float32) * INV_SQRT_P
        kp = tl.load(kp_ptr + k * stride_kp + p, mask=mask_p, other=0.0).to(tl.float32)
        dq0 += g0_p * kp
        dq1 += g1_p * kp
        dkp = g0_p * q0 + g1_p * q1
        tl.store(dkp_ptr + k * stride_kp + p, dkp.to(dkp_ptr.dtype.element_ty), mask=mask_p)
    else:
        tl.store(dkp_ptr + k * stride_kp + p, tl.zeros((BLOCK_P,), dtype=dkp_ptr.dtype.element_ty), mask=mask_p)

    # Interior: pos <= ti - 2
    n_full = ti - 1 - bs  # valid w in [0, min(W, n_full))
    w_lim = tl.minimum(n_full, W)
    w_offs = tl.arange(0, BLOCK_W)
    for w0 in range(0, W, BLOCK_W):
        if w0 < w_lim:
            w = w0 + w_offs
            m_w = w < w_lim
            pos_c = tl.where(m_w, bs + w, 0)
            g0 = tl.load(gs_ptr + k * stride_gk + w, mask=m_w, other=0.0).to(tl.float32) * INV_SQRT_P
            g1 = tl.load(gs_ptr + k * stride_gk + stride_ga + w, mask=m_w, other=0.0).to(tl.float32) * INV_SQRT_P
            kf = tl.load(
                kf_ptr + bi * stride_kb + pos_c[:, None] * stride_kt + p[None, :],
                mask=m_w[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dq0 += tl.sum(g0[:, None] * kf, axis=0)
            dq1 += tl.sum(g1[:, None] * kf, axis=0)
            dkf = g0[:, None] * q0[None, :] + g1[:, None] * q1[None, :]
            tl.atomic_add(
                dkf_ptr + bi * stride_dkb + pos_c[:, None] * stride_dkt + p[None, :],
                dkf,
                mask=m_w[:, None] & mask_p[None, :],
                sem="relaxed",
            )

    tl.store(dask_ptr + k * stride_ak + p, dq0.to(dask_ptr.dtype.element_ty), mask=mask_p)
    tl.store(dask_ptr + k * stride_ak + stride_aa + p, dq1.to(dask_ptr.dtype.element_ty), mask=mask_p)


def can_triton_aim(ask_n: torch.Tensor) -> bool:
    return (ask_n.is_cuda and ask_n.ndim == 3 and ask_n.shape[1] == 2 and ask_n.shape[2] <= 256
            and ask_n.dtype in (torch.bfloat16, torch.float16, torch.float32))


@torch.library.custom_op("slm::aim_scores_fwd", mutates_args=())
def _aim_scores_fwd_op(
    ask_n: torch.Tensor, kn_full: torch.Tensor, kn_self: torch.Tensor, kn_prev: torch.Tensor,
    b: torch.Tensor, t: torch.Tensor, base: torch.Tensor, W: int,
) -> torch.Tensor:
    K, _, P = ask_n.shape
    out = torch.empty((K, 2, W), dtype=ask_n.dtype, device=ask_n.device)
    if K == 0:
        return out
    ask_c = ask_n.contiguous()
    kf_c = kn_full if kn_full.stride(-1) == 1 else kn_full.contiguous()
    ks_c = kn_self.contiguous()
    kp_c = kn_prev.contiguous()
    b_c, t_c, bs_c = b.contiguous(), t.contiguous(), base.contiguous()
    block_w = 64 if W >= 64 else triton.next_power_of_2(max(W, 16))
    block_p = triton.next_power_of_2(max(P, 16))
    didx = dev_idx(ask_c.device)
    al = ((ask_c.data_ptr() | kf_c.data_ptr() | ks_c.data_ptr() | kp_c.data_ptr() | b_c.data_ptr() | t_c.data_ptr() | bs_c.data_ptr() | out.data_ptr()) & 15) == 0
    st = (ask_c.stride(0), ask_c.stride(1), kf_c.stride(0), kf_c.stride(1), ks_c.stride(0), kp_c.stride(0), out.stride(0), out.stride(1))
    run_ck(
        ("aim_f", didx, ask_c.dtype, kf_c.dtype, ks_c.dtype, kp_c.dtype, b_c.dtype, t_c.dtype, bs_c.dtype, out.dtype,
         al, s_sig(*st), W, P, block_w, block_p),
        _aim_scores_fwd_kernel, K, triton.cdiv(W, block_w), 1, cur_stream(didx),
        (ask_c, kf_c, ks_c, kp_c, b_c, t_c, bs_c, out, *st),
        dict(W=W, P=P, BLOCK_W=block_w, BLOCK_P=block_p, INV_SQRT_P=1.0 / math.sqrt(P), num_warps=4),
    )
    return out


@_aim_scores_fwd_op.register_fake
def _(ask_n, kn_full, kn_self, kn_prev, b, t, base, W):
    return ask_n.new_empty((ask_n.shape[0], 2, W))


@torch.library.custom_op("slm::aim_scores_bwd", mutates_args=())
def _aim_scores_bwd_op(
    grad_out: torch.Tensor, ask_n: torch.Tensor, kn_full: torch.Tensor, kn_self: torch.Tensor, kn_prev: torch.Tensor,
    b: torch.Tensor, t: torch.Tensor, base: torch.Tensor, W: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    K, _, P = ask_n.shape
    d_ask = torch.empty_like(ask_n)
    d_kf = torch.zeros(kn_full.shape, dtype=torch.float32, device=kn_full.device)
    d_ks = torch.empty_like(kn_self)
    d_kp = torch.empty_like(kn_prev)
    if K == 0:
        return d_ask, d_kf.to(kn_full.dtype), d_ks, d_kp
    gs_c = grad_out.contiguous()
    ask_c = ask_n.contiguous()
    kf_c = kn_full if kn_full.stride(-1) == 1 else kn_full.contiguous()
    ks_c = kn_self.contiguous()
    kp_c = kn_prev.contiguous()
    b_c, t_c, bs_c = b.contiguous(), t.contiguous(), base.contiguous()
    block_w = 16
    block_p = triton.next_power_of_2(max(P, 16))
    didx = dev_idx(ask_c.device)
    al = ((gs_c.data_ptr() | ask_c.data_ptr() | kf_c.data_ptr() | ks_c.data_ptr() | kp_c.data_ptr() | b_c.data_ptr() | t_c.data_ptr() | bs_c.data_ptr() | d_ask.data_ptr() | d_kf.data_ptr() | d_ks.data_ptr() | d_kp.data_ptr()) & 15) == 0
    st = (gs_c.stride(0), gs_c.stride(1), ask_c.stride(0), ask_c.stride(1),
          kf_c.stride(0), kf_c.stride(1), ks_c.stride(0), kp_c.stride(0), d_kf.stride(0), d_kf.stride(1))
    run_ck(
        ("aim_b", didx, gs_c.dtype, ask_c.dtype, kf_c.dtype, ks_c.dtype, kp_c.dtype, b_c.dtype, t_c.dtype, bs_c.dtype,
         al, s_sig(*st), W, P, block_w, block_p),
        _aim_scores_bwd_kernel, K, 1, 1, cur_stream(didx),
        (gs_c, ask_c, kf_c, ks_c, kp_c, b_c, t_c, bs_c, d_ask, d_kf, d_ks, d_kp, *st),
        dict(W=W, P=P, BLOCK_W=block_w, BLOCK_P=block_p, INV_SQRT_P=1.0 / math.sqrt(P), num_warps=4),
    )
    return d_ask, d_kf.to(kn_full.dtype), d_ks, d_kp


@_aim_scores_bwd_op.register_fake
def _(grad_out, ask_n, kn_full, kn_self, kn_prev, b, t, base, W):
    return torch.empty_like(ask_n), torch.empty_like(kn_full), torch.empty_like(kn_self), torch.empty_like(kn_prev)


def _aim_scores_setup(ctx, inputs, output):
    ask_n, kn_full, kn_self, kn_prev, b, t, base, W = inputs
    ctx.save_for_backward(ask_n, kn_full, kn_self, kn_prev, b, t, base)
    ctx.W = W


def _aim_scores_bwd(ctx, grad_out):
    ask_n, kn_full, kn_self, kn_prev, b, t, base = ctx.saved_tensors
    d_ask, d_kf, d_ks, d_kp = _aim_scores_bwd_op(grad_out, ask_n, kn_full, kn_self, kn_prev, b, t, base, ctx.W)
    return d_ask, d_kf, d_ks, d_kp, None, None, None, None


_aim_scores_fwd_op.register_autograd(_aim_scores_bwd, setup_context=_aim_scores_setup)


def aim_scores_fused(ask_n: torch.Tensor, kn_full: torch.Tensor, kn_self: torch.Tensor, kn_prev: torch.Tensor,
                     b: torch.Tensor, t: torch.Tensor, base: torch.Tensor, W: int) -> torch.Tensor:
    return _aim_scores_fwd_op(ask_n, kn_full, kn_self, kn_prev, b, t, base, int(W))


@triton.jit
def _aim_post_pick_kernel(
    score_ptr, t_ptr, base_ptr,
    pw_ptr, pbasis_ptr,
    vw_ptr, vis_ptr,
    sw_ptr, sbasis_ptr,
    out_first_ptr, out_last_ptr, out_max0_ptr,
    stride_sk, stride_sa, stride_pw, stride_vw, stride_vk, stride_vc, stride_sw,
    W: tl.constexpr, BLOCK_W: tl.constexpr, SPAN_LIM: tl.constexpr,
    HAS_POS: tl.constexpr, POS_CAP: tl.constexpr,
    HAS_VIS: tl.constexpr, VIS_CAP: tl.constexpr,
    HAS_SPAN: tl.constexpr,
):
    """Single-launch fused decode pointer post-head (`point_pos` + `point_vis` + `point_span` + argmax start/end).
    Replaces ~60 eager fp32 PyTorch kernels per pass with 1 Triton launch (~30 us vs ~1,600 us)."""
    k = tl.program_id(0)
    w = tl.arange(0, BLOCK_W)
    mask_w = w < W
    ti = tl.load(t_ptr + k)
    bs = tl.load(base_ptr + k)
    at = bs + w
    valid = mask_w & (at <= ti)

    s0 = tl.load(score_ptr + k * stride_sk + w, mask=mask_w, other=0.0).to(tl.float32)
    s1 = tl.load(score_ptr + k * stride_sk + stride_sa + w, mask=mask_w, other=0.0).to(tl.float32)

    if HAS_POS:
        dist = tl.minimum(tl.maximum(ti - at, 0), W - 1)
        pb0 = tl.zeros((BLOCK_W,), dtype=tl.float32)
        pb1 = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for bi in tl.static_range(8):
            w0 = tl.load(pw_ptr + k * stride_pw + bi).to(tl.float32)
            w1 = tl.load(pw_ptr + k * stride_pw + 8 + bi).to(tl.float32)
            bv = tl.load(pbasis_ptr + dist * 8 + bi, mask=mask_w, other=0.0).to(tl.float32)
            pb0 += w0 * bv
            pb1 += w1 * bv
        if POS_CAP > 0.0:
            vf = tl.where(valid, 1.0, 0.0)
            vc = tl.maximum(tl.sum(vf, axis=0), 1.0)
            pb0 = pb0 - tl.sum(pb0 * vf, axis=0) / vc
            pb0 = POS_CAP * tl_math.tanh(pb0 / POS_CAP)
            pb0 = pb0 - tl.sum(pb0 * vf, axis=0) / vc
            pb1 = pb1 - tl.sum(pb1 * vf, axis=0) / vc
            pb1 = POS_CAP * tl_math.tanh(pb1 / POS_CAP)
            pb1 = pb1 - tl.sum(pb1 * vf, axis=0) / vc
        s0 += pb0
        s1 += pb1

    if HAS_VIS:
        vp = tl.load(vis_ptr + k * stride_vk + w, mask=mask_w, other=0.0).to(tl.float32)
        vh = tl.load(vis_ptr + k * stride_vk + stride_vc + w, mask=mask_w, other=0.0).to(tl.float32)
        vw00 = tl.load(vw_ptr + k * stride_vw + 0).to(tl.float32)
        vw01 = tl.load(vw_ptr + k * stride_vw + 1).to(tl.float32)
        vw10 = tl.load(vw_ptr + k * stride_vw + 2).to(tl.float32)
        vw11 = tl.load(vw_ptr + k * stride_vw + 3).to(tl.float32)
        s0 += VIS_CAP * tl_math.tanh((vw00 * vp + vw01 * vh) / VIS_CAP)
        s1 += VIS_CAP * tl_math.tanh((vw10 * vp + vw11 * vh) / VIS_CAP)

    s0_m = tl.where(valid, s0, float("-inf"))
    s0_max, first_w = tl.max(s0_m, axis=0, return_indices=True)

    if HAS_SPAN:
        span_d = tl.minimum(tl.maximum(w - first_w, 0), W - 1)
        sb = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for bi in tl.static_range(8):
            swi = tl.load(sw_ptr + k * stride_sw + bi).to(tl.float32)
            bv = tl.load(sbasis_ptr + span_d * 8 + bi, mask=mask_w, other=0.0).to(tl.float32)
            sb += swi * bv
        end_valid = valid & (w >= first_w)
        if POS_CAP > 0.0:
            evf = tl.where(end_valid, 1.0, 0.0)
            evc = tl.maximum(tl.sum(evf, axis=0), 1.0)
            sb = sb - tl.sum(sb * evf, axis=0) / evc
            sb = POS_CAP * tl_math.tanh(sb / POS_CAP)
            sb = sb - tl.sum(sb * evf, axis=0) / evc
        s1 += tl.where(end_valid, sb, 0.0)

    s1_m = tl.where(valid & (w >= first_w) & (w < first_w + SPAN_LIM), s1, float("-inf"))
    last_w = tl.argmax(s1_m, axis=0)

    tl.store(out_first_ptr + k, first_w.to(tl.int64))
    tl.store(out_last_ptr + k, last_w.to(tl.int64))
    tl.store(out_max0_ptr + k, s0_max)


def can_triton_aim_post_pick(score: torch.Tensor) -> bool:
    return (score.is_cuda and score.ndim == 3 and score.shape[1] == 2 and score.shape[2] <= 2048
            and score.dtype in (torch.bfloat16, torch.float16, torch.float32))


def aim_post_pick_fused(
    score: torch.Tensor, t: torch.Tensor, base: torch.Tensor, span_lim: int,
    pw=None, pbasis=None, pos_cap: float = 0.0,
    vw=None, vis=None, vis_cap: float = 0.0,
    sw=None, sbasis=None,
):
    """Fused no_grad decode pointer post-head -> `(first_w (K,), last_w (K,), s0_max (K,))`."""
    K, _, W = score.shape
    dev = score.device
    out_first = torch.empty((K,), dtype=torch.long, device=dev)
    out_last = torch.empty((K,), dtype=torch.long, device=dev)
    out_max0 = torch.empty((K,), dtype=torch.float32, device=dev)
    if K == 0:
        return out_first, out_last, out_max0
    sc = score.contiguous()
    t_c, bs_c = t.contiguous(), base.contiguous()
    has_pos = pw is not None and pbasis is not None
    has_vis = vw is not None and vis is not None and vis_cap > 0.0
    has_span = sw is not None and sbasis is not None
    dummy = sc
    pw_c = pw.contiguous() if has_pos else dummy
    pb_c = pbasis.contiguous() if has_pos else dummy
    vw_c = vw.contiguous() if has_vis else dummy
    vis_c = vis.contiguous() if has_vis else dummy
    sw_c = sw.contiguous() if has_span else dummy
    sb_c = sbasis.contiguous() if has_span else dummy
    block_w = triton.next_power_of_2(max(W, 16))
    didx = dev_idx(dev)
    al = ((sc.data_ptr() | t_c.data_ptr() | bs_c.data_ptr() | pw_c.data_ptr() | pb_c.data_ptr() | vw_c.data_ptr() | vis_c.data_ptr() | sw_c.data_ptr() | sb_c.data_ptr() | out_first.data_ptr() | out_last.data_ptr() | out_max0.data_ptr()) & 15) == 0
    st = (sc.stride(0), sc.stride(1),
          pw_c.stride(0) if has_pos else 0,
          vw_c.stride(0) if has_vis else 0,
          vis_c.stride(0) if has_vis else 0,
          vis_c.stride(1) if has_vis else 0,
          sw_c.stride(0) if has_span else 0)
    run_ck(
        ("aim_p", didx, sc.dtype, t_c.dtype, bs_c.dtype, pw_c.dtype, pb_c.dtype, vw_c.dtype, vis_c.dtype, sw_c.dtype, sb_c.dtype,
         al, s_sig(*st), W, block_w, int(span_lim), has_pos, float(pos_cap), has_vis, float(vis_cap), has_span),
        _aim_post_pick_kernel, K, 1, 1, cur_stream(didx),
        (sc, t_c, bs_c, pw_c, pb_c, vw_c, vis_c, sw_c, sb_c, out_first, out_last, out_max0, *st),
        dict(W=W, BLOCK_W=block_w, SPAN_LIM=int(span_lim),
             HAS_POS=has_pos, POS_CAP=float(pos_cap),
             HAS_VIS=has_vis, VIS_CAP=float(vis_cap),
             HAS_SPAN=has_span, num_warps=8 if block_w >= 2048 else 4),
    )
    return out_first, out_last, out_max0
