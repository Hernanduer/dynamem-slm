"""Fused Triton inference kernels for `Block.step` / `Block.kv` (`no_grad`, `n == 1` token-a-call decode).

Eliminates ~25 eager tiny CUDA launches per block (125+/tok on 1p, 275+/tok on 4p) with ZERO `torch.compile`
warmup:
- `qkv_rope_v_step`: fuses `qk_norm` (exact fp32) + RoPE + ResFormer `v_res` + pack `(q, kv)` into 1 launch.
- `kv_rope_v_step`: same for keys|values alone (`Block.kv` at `n == 1`, e.g. `unfiled` in `SLM.step`).
- `canon_step`: fuses Canon-A width-4 causal conv + in-place ring shift into 1 launch.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_rope_v_step_kernel(
    qkv_ptr, cis_ptr, gq_ptr, gk_ptr, v0_ptr, vlam_ptr, q_out_ptr, kv_out_ptr,
    stride_qkv_b, stride_cis_b, stride_v0_b, stride_v0_g,
    H: tl.constexpr, G: tl.constexpr, HD: tl.constexpr, HALF_HD: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr,
):
    bi = tl.program_id(0)
    hi = tl.program_id(1)
    pair = tl.arange(0, HALF_HD)
    cis_b = cis_ptr + bi * stride_cis_b
    cos = tl.load(cis_b + pair * 2).to(tl.float32)
    sin = tl.load(cis_b + pair * 2 + 1).to(tl.float32)

    if hi < H:
        base = qkv_ptr + bi * stride_qkv_b + hi * HD
        x0 = tl.load(base + pair * 2).to(tl.float32)
        x1 = tl.load(base + pair * 2 + 1).to(tl.float32)
        if HAS_QK:
            ms = (tl.sum(x0 * x0 + x1 * x1, axis=0) / HD) + 1e-6
            inv = tl.rsqrt(ms)
            g0 = tl.load(gq_ptr + pair * 2).to(tl.float32)
            g1 = tl.load(gq_ptr + pair * 2 + 1).to(tl.float32)
            x0 = x0 * inv * g0
            x1 = x1 * inv * g1
        r0 = x0 * cos - x1 * sin
        r1 = x0 * sin + x1 * cos
        ob = q_out_ptr + (bi * H + hi) * HD
        tl.store(ob + pair * 2, r0.to(q_out_ptr.dtype.element_ty))
        tl.store(ob + pair * 2 + 1, r1.to(q_out_ptr.dtype.element_ty))
    else:
        gi = hi - H
        kbase = qkv_ptr + bi * stride_qkv_b + (H + gi) * HD
        k0 = tl.load(kbase + pair * 2).to(tl.float32)
        k1 = tl.load(kbase + pair * 2 + 1).to(tl.float32)
        if HAS_QK:
            ms = (tl.sum(k0 * k0 + k1 * k1, axis=0) / HD) + 1e-6
            inv = tl.rsqrt(ms)
            g0 = tl.load(gk_ptr + pair * 2).to(tl.float32)
            g1 = tl.load(gk_ptr + pair * 2 + 1).to(tl.float32)
            k0 = k0 * inv * g0
            k1 = k1 * inv * g1
        rk0 = k0 * cos - k1 * sin
        rk1 = k0 * sin + k1 * cos
        ob = kv_out_ptr + (bi * G + gi) * (2 * HD)
        tl.store(ob + pair * 2, rk0.to(kv_out_ptr.dtype.element_ty))
        tl.store(ob + pair * 2 + 1, rk1.to(kv_out_ptr.dtype.element_ty))

        offs = tl.arange(0, HD)
        vbase = qkv_ptr + bi * stride_qkv_b + (H + G + gi) * HD
        v = tl.load(vbase + offs)
        if HAS_VRES:
            lam = tl.load(vlam_ptr + gi).to(v.dtype)
            v0 = tl.load(v0_ptr + bi * stride_v0_b + gi * stride_v0_g + offs).to(v.dtype)
            v = v + lam * (v0 - v)
        tl.store(ob + HD + offs, v)


@triton.jit
def _kv_rope_v_step_kernel(
    kv_in_ptr, cis_ptr, gk_ptr, v0_ptr, vlam_ptr, kv_out_ptr,
    stride_kv_b, stride_cis_b, stride_v0_b, stride_v0_g,
    G: tl.constexpr, HD: tl.constexpr, HALF_HD: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr,
):
    bi = tl.program_id(0)
    gi = tl.program_id(1)
    pair = tl.arange(0, HALF_HD)
    cis_b = cis_ptr + bi * stride_cis_b
    cos = tl.load(cis_b + pair * 2).to(tl.float32)
    sin = tl.load(cis_b + pair * 2 + 1).to(tl.float32)

    kbase = kv_in_ptr + bi * stride_kv_b + gi * HD
    k0 = tl.load(kbase + pair * 2).to(tl.float32)
    k1 = tl.load(kbase + pair * 2 + 1).to(tl.float32)
    if HAS_QK:
        ms = (tl.sum(k0 * k0 + k1 * k1, axis=0) / HD) + 1e-6
        inv = tl.rsqrt(ms)
        g0 = tl.load(gk_ptr + pair * 2).to(tl.float32)
        g1 = tl.load(gk_ptr + pair * 2 + 1).to(tl.float32)
        k0 = k0 * inv * g0
        k1 = k1 * inv * g1
    rk0 = k0 * cos - k1 * sin
    rk1 = k0 * sin + k1 * cos
    ob = kv_out_ptr + (bi * G + gi) * (2 * HD)
    tl.store(ob + pair * 2, rk0.to(kv_out_ptr.dtype.element_ty))
    tl.store(ob + pair * 2 + 1, rk1.to(kv_out_ptr.dtype.element_ty))

    offs = tl.arange(0, HD)
    vbase = kv_in_ptr + bi * stride_kv_b + (G + gi) * HD
    v = tl.load(vbase + offs)
    if HAS_VRES:
        lam = tl.load(vlam_ptr + gi).to(v.dtype)
        v0 = tl.load(v0_ptr + bi * stride_v0_b + gi * stride_v0_g + offs).to(v.dtype)
        v = v + lam * (v0 - v)
    tl.store(ob + HD + offs, v)


@triton.jit
def _canon_step_kernel(
    x_ptr, buf_ptr, w_ptr, out_ptr,
    stride_xb, stride_bb, stride_bs, stride_wd,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bi = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    xv = tl.load(x_ptr + bi * stride_xb + di, mask=mask, other=0.0)
    b0 = tl.load(buf_ptr + bi * stride_bb + 0 * stride_bs + di, mask=mask, other=0.0).to(xv.dtype)
    b1 = tl.load(buf_ptr + bi * stride_bb + 1 * stride_bs + di, mask=mask, other=0.0).to(xv.dtype)
    b2 = tl.load(buf_ptr + bi * stride_bb + 2 * stride_bs + di, mask=mask, other=0.0).to(xv.dtype)
    w0 = tl.load(w_ptr + di * stride_wd + 0, mask=mask, other=0.0).to(xv.dtype)
    w1 = tl.load(w_ptr + di * stride_wd + 1, mask=mask, other=0.0).to(xv.dtype)
    w2 = tl.load(w_ptr + di * stride_wd + 2, mask=mask, other=0.0).to(xv.dtype)
    w3 = tl.load(w_ptr + di * stride_wd + 3, mask=mask, other=0.0).to(xv.dtype)
    dx = xv * w3 + b2 * w2 + b1 * w1 + b0 * w0
    tl.store(out_ptr + bi * stride_xb + di, xv + dx, mask=mask)
    tl.store(buf_ptr + bi * stride_bb + 0 * stride_bs + di, b1.to(buf_ptr.dtype.element_ty), mask=mask)
    tl.store(buf_ptr + bi * stride_bb + 1 * stride_bs + di, b2.to(buf_ptr.dtype.element_ty), mask=mask)
    tl.store(buf_ptr + bi * stride_bb + 2 * stride_bs + di, xv.to(buf_ptr.dtype.element_ty), mask=mask)


def can_triton_step(x: torch.Tensor, hd: int = 32) -> bool:
    return (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and hd >= 8 and (hd & (hd - 1)) == 0 and hd <= 128)


def qkv_rope_v_step(qkv: torch.Tensor, cis: torch.Tensor, gq, gk, v0, v_lam, h: int, g: int, hd: int):
    """Fused `qk_norm + RoPE + v_res` for `n == 1` step: qkv (B, 1, (h+2g)*hd) -> q (B, h, 1, hd), kv (B, g, 1, 2*hd)."""
    B = qkv.shape[0]
    qkv2 = qkv.reshape(B, (h + 2 * g) * hd).contiguous()
    if cis.numel() == hd:
        cis_f = cis.reshape(hd).contiguous()
        stride_cis_b = 0
    else:
        cis_f = cis.reshape(B, hd).contiguous()
        stride_cis_b = hd
    q_out = torch.empty((B, h, 1, hd), dtype=qkv.dtype, device=qkv.device)
    kv_out = torch.empty((B, g, 1, 2 * hd), dtype=qkv.dtype, device=qkv.device)
    has_qk = gq is not None
    has_vres = v0 is not None and v_lam is not None
    dummy = qkv2
    v0_t = (v0 if v0.stride(-1) == 1 else v0.contiguous()) if has_vres else dummy
    v0_sb, v0_sg = (v0_t.stride(0), v0_t.stride(1)) if has_vres else (0, 0)
    _qkv_rope_v_step_kernel[(B, h + g)](
        qkv2, cis_f, gq if has_qk else dummy, gk if has_qk else dummy,
        v0_t, v_lam if has_vres else dummy, q_out, kv_out,
        qkv2.stride(0), stride_cis_b, v0_sb, v0_sg,
        H=h, G=g, HD=hd, HALF_HD=hd // 2, HAS_QK=has_qk, HAS_VRES=has_vres,
        num_warps=1,
    )
    return q_out, kv_out


def kv_rope_v_step(kv_in: torch.Tensor, cis: torch.Tensor, gk, v0, v_lam, g: int, hd: int):
    """Fused `qk_norm + RoPE + v_res` for `Block.kv` at `n == 1`: kv_in (B, 1, 2g*hd) -> kv (B, g, 1, 2*hd)."""
    B = kv_in.shape[0]
    kv2 = kv_in.reshape(B, 2 * g * hd).contiguous()
    if cis.numel() == hd:
        cis_f = cis.reshape(hd).contiguous()
        stride_cis_b = 0
    else:
        cis_f = cis.reshape(B, hd).contiguous()
        stride_cis_b = hd
    kv_out = torch.empty((B, g, 1, 2 * hd), dtype=kv_in.dtype, device=kv_in.device)
    has_qk = gk is not None
    has_vres = v0 is not None and v_lam is not None
    dummy = kv2
    v0_t = (v0 if v0.stride(-1) == 1 else v0.contiguous()) if has_vres else dummy
    v0_sb, v0_sg = (v0_t.stride(0), v0_t.stride(1)) if has_vres else (0, 0)
    _kv_rope_v_step_kernel[(B, g)](
        kv2, cis_f, gk if has_qk else dummy,
        v0_t, v_lam if has_vres else dummy, kv_out,
        kv2.stride(0), stride_cis_b, v0_sb, v0_sg,
        G=g, HD=hd, HALF_HD=hd // 2, HAS_QK=has_qk, HAS_VRES=has_vres,
        num_warps=1,
    )
    return kv_out


def canon_step_inplace(x: torch.Tensor, buf: torch.Tensor, canon_w: torch.Tensor) -> torch.Tensor:
    """Fused Canon-A width-4 causal conv + in-place buffer shift for `n == 1`: x (B, 1, d), buf (B, 3, d) -> out (B, 1, d)."""
    B, _, D = x.shape
    xc = x.contiguous()
    out = torch.empty_like(xc)
    w = canon_w[:, 0, :].contiguous()
    block_d = triton.next_power_of_2(max(D, 16))
    _canon_step_kernel[(B,)](
        xc, buf, w, out,
        xc.stride(0), buf.stride(0), buf.stride(1), w.stride(0),
        D=D, BLOCK_D=block_d, num_warps=4,
    )
    return out


@triton.jit
def _halt_delta_step_kernel(
    h_ptr, xc_ptr, xp_ptr, wh_ptr, bh_ptr, wd_ptr, bd_ptr, wm_ptr, bm_ptr, out_ptr,
    stride_h, stride_xc, stride_xp,
    D: tl.constexpr, BLOCK_D: tl.constexpr, HAS_BH: tl.constexpr, HAS_BD: tl.constexpr, HAS_BM: tl.constexpr,
):
    row = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    hi = tl.load(h_ptr + row * stride_h + di, mask=mask, other=0.0).to(tl.float32)
    xc = tl.load(xc_ptr + row * stride_xc + di, mask=mask, other=0.0).to(tl.float32)
    xp = tl.load(xp_ptr + row * stride_xp + di, mask=mask, other=0.0).to(tl.float32)
    wh = tl.load(wh_ptr + di, mask=mask, other=0.0).to(tl.float32)
    wd = tl.load(wd_ptr + di, mask=mask, other=0.0).to(tl.float32)
    wm = tl.load(wm_ptr).to(tl.float32)

    dx = xc - xp
    x_inv = tl.rsqrt(tl.sum(xc * xc, axis=0) / D + 1e-6)
    rel = (dx * x_inv).to(h_ptr.dtype.element_ty).to(tl.float32)
    rms = (tl.sqrt(tl.sum(dx * dx, axis=0) / D + 1e-6) * x_inv).to(h_ptr.dtype.element_ty).to(tl.float32)
    s = tl.sum(hi * wh, axis=0) + tl.sum(rel * wd, axis=0) + rms * wm
    if HAS_BH:
        s += tl.load(bh_ptr).to(tl.float32)
    if HAS_BD:
        s += tl.load(bd_ptr).to(tl.float32)
    if HAS_BM:
        s += tl.load(bm_ptr).to(tl.float32)
    tl.store(out_ptr + row, s.to(out_ptr.dtype.element_ty))


@triton.jit
def _mhc_read_step_kernel(
    raw_ptr, s_ptr, mi_ptr, out_ptr,
    stride_raw, stride_sb, stride_ss, stride_mis,
    S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for l in tl.static_range(S):
        g = (2.0 * tl.sigmoid(tl.load(raw_ptr + row * stride_raw + l).to(tl.float32))).to(s_ptr.dtype.element_ty).to(tl.float32)
        sl = tl.load(s_ptr + row * stride_sb + l * stride_ss + di, mask=mask, other=0.0).to(tl.float32)
        mi = tl.load(mi_ptr + l * stride_mis + di, mask=mask, other=0.0).to(s_ptr.dtype.element_ty).to(tl.float32)
        acc += g * sl * mi
    tl.store(out_ptr + row * D + di, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ares_read_step_kernel(
    q_ptr, ph_ptr, ao_ptr, hm_ptr, out_ptr,
    stride_q, stride_pb, stride_ph,
    H: tl.constexpr, BLOCK_H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    R: tl.constexpr, BLOCK_R: tl.constexpr, INV_SQRT_R: tl.constexpr, HAS_HM: tl.constexpr,
):
    row = tl.program_id(0)
    hi = tl.arange(0, BLOCK_H)
    ri = tl.arange(0, BLOCK_R)
    di = tl.arange(0, BLOCK_D)
    mask_h = hi < H
    mask_r = ri < R
    mask_d = di < D

    q = tl.load(q_ptr + row * stride_q + ri, mask=mask_r, other=0.0).to(tl.float32)
    k = tl.load(
        ph_ptr + row * stride_pb + hi[:, None] * stride_ph + D + ri[None, :],
        mask=mask_h[:, None] & mask_r[None, :],
        other=0.0,
    ).to(tl.float32)
    lg = tl.sum(k * q[None, :], axis=1) * INV_SQRT_R
    if HAS_HM:
        hm = tl.load(hm_ptr + hi, mask=mask_h, other=0) != 0
        lg = tl.where(mask_h & hm, lg, -1e9)
    else:
        lg = tl.where(mask_h, lg, -1e9)
    mx = tl.max(lg, axis=0)
    ex = tl.where(mask_h, tl.exp(lg - mx), 0.0)
    att = (ex / tl.sum(ex, axis=0)).to(ph_ptr.dtype.element_ty).to(tl.float32)
    ctx = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for j in tl.static_range(H):
        aj = tl.sum(tl.where(hi == j, att, 0.0), axis=0)
        vj = tl.load(ph_ptr + row * stride_pb + j * stride_ph + di, mask=mask_d, other=0.0).to(tl.float32)
        ctx += aj * vj
    ao = tl.load(ao_ptr + di, mask=mask_d, other=0.0).to(ph_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + row * D + di, (ctx * ao).to(out_ptr.dtype.element_ty), mask=mask_d)


def halt_delta_step(h: torch.Tensor, x_cur: torch.Tensor, x_prev: torch.Tensor, halt_m, hd_m, hm_m) -> torch.Tensor:
    """Fused no_grad `_halt` with `halt_delta`: replaces 19 eager fp32 launches per pass with 1 Triton launch."""
    D = h.shape[-1]
    h2 = h.reshape(-1, D).contiguous()
    xc2 = x_cur.reshape(-1, D).contiguous()
    xp2 = x_prev.reshape(-1, D).contiguous()
    N = h2.shape[0]
    out = torch.empty((N,), dtype=h.dtype, device=h.device)
    if N > 0:
        block_d = triton.next_power_of_2(max(D, 16))
        has_bh = halt_m.bias is not None
        has_bd = hd_m.bias is not None
        has_bm = hm_m.bias is not None
        dummy = halt_m.weight
        _halt_delta_step_kernel[(N,)](
            h2, xc2, xp2, halt_m.weight, halt_m.bias if has_bh else dummy,
            hd_m.weight, hd_m.bias if has_bd else dummy,
            hm_m.weight, hm_m.bias if has_bm else dummy, out,
            h2.stride(0), xc2.stride(0), xp2.stride(0),
            D=D, BLOCK_D=block_d, HAS_BH=has_bh, HAS_BD=has_bd, HAS_BM=has_bm, num_warps=4,
        )
    return out.view(h.shape[:-1])


def mhc_read_step(raw_in: torch.Tensor, s: torch.Tensor, mhc_in: torch.Tensor) -> torch.Tensor:
    """Fused no_grad `_mhc_read_2d` post-linear: raw_in (N, S), s (N, S, D), mhc_in (S, D) -> (N, D)."""
    N, S, D = s.shape
    out = torch.empty((N, D), dtype=s.dtype, device=s.device)
    if N > 0:
        rc = raw_in.contiguous()
        sc = s if s.stride(-1) == 1 else s.contiguous()
        mic = mhc_in.contiguous()
        block_d = triton.next_power_of_2(max(D, 16))
        _mhc_read_step_kernel[(N,)](
            rc, sc, mic, out,
            rc.stride(0), sc.stride(0), sc.stride(1), mic.stride(0),
            S=S, D=D, BLOCK_D=block_d, num_warps=4,
        )
    return out


def ares_read_step(q: torch.Tensor, ph: torch.Tensor, ares_out: torch.Tensor, hm, D: int, R: int) -> torch.Tensor:
    """Fused no_grad `_ares_read_2d` post-linear: q (N, R), ph (N, H, D+R), ares_out (D,), hm (H,) or None -> (N, D)."""
    import math
    N, H, _ = ph.shape
    out = torch.empty((N, D), dtype=q.dtype, device=q.device)
    if N > 0:
        qc = q.contiguous()
        pc = ph if (ph.stride(-1) == 1) else ph.contiguous()
        has_hm = hm is not None
        hm_t = hm.contiguous() if has_hm else q.new_empty(1, dtype=torch.bool)
        block_h = triton.next_power_of_2(max(H, 2))
        block_d = triton.next_power_of_2(max(D, 16))
        block_r = triton.next_power_of_2(max(R, 16))
        _ares_read_step_kernel[(N,)](
            qc, pc, ares_out.contiguous(), hm_t, out,
            qc.stride(0), pc.stride(0), pc.stride(1),
            H=H, BLOCK_H=block_h, D=D, BLOCK_D=block_d, R=R, BLOCK_R=block_r,
            INV_SQRT_R=1.0 / math.sqrt(R), HAS_HM=has_hm, num_warps=4,
        )
    return out
