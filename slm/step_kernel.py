"""Fused Triton inference kernels for `Block.step` / `Block.kv` (`no_grad` decode & `L > 1` prefill).

Eliminates ~25 eager tiny CUDA launches per block (125+/tok on 1p, 275+/tok on 4p) with ZERO `torch.compile`
warmup:
- `qkv_rope_v_step`: fuses `qk_norm` (exact fp32) + RoPE + ResFormer `v_res` + pack `(q, kv)` into 1 launch (`n == 1`).
- `kv_rope_v_step`: same for keys|values alone (`Block.kv` at `n == 1`, e.g. `unfiled` in `SLM.step`).
- `qkv_rope_v_prefill` / `gate_flat_prefill`: zero-copy fused prefill QKV+RoPE+`v_res`+pack and output gate+flatten (`L > 1`).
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
    exp_w = (h + 2 * g) * hd
    if qkv.ndim == 3 and qkv.shape[1] == 1 and qkv.shape[2] == exp_w and qkv.stride(-1) == 1:
        qkv2 = qkv[:, 0]
    else:
        qkv2 = qkv.reshape(B, exp_w).contiguous()
    if cis.numel() == hd:
        cis_f = cis.reshape(hd).contiguous()
        stride_cis_b = 0
    else:
        cis_f = cis.reshape(B, hd).contiguous()
        stride_cis_b = hd
    q_out = torch.empty((B, h, 1, hd), dtype=qkv2.dtype, device=qkv2.device)
    kv_out = torch.empty((B, g, 1, 2 * hd), dtype=qkv2.dtype, device=qkv2.device)
    has_qk = gq is not None
    has_vres = v0 is not None and v_lam is not None
    dummy = qkv2
    gq_t = gq.contiguous() if has_qk else dummy
    gk_t = gk.contiguous() if has_qk else dummy
    if has_vres:
        v0_e = v0.expand(B, g, 1, hd) if v0.ndim == 4 else v0.reshape(B, g, 1, hd)
        v0_t = v0_e if v0_e.stride(-1) == 1 else v0_e.contiguous()
        vlam_t = v_lam.contiguous()
        v0_sb, v0_sg = v0_t.stride(0), v0_t.stride(1)
    else:
        v0_t = vlam_t = dummy
        v0_sb = v0_sg = 0
    _qkv_rope_v_step_kernel[(B, h + g)](
        qkv2, cis_f, gq_t, gk_t,
        v0_t, vlam_t, q_out, kv_out,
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


@triton.jit
def _qkv_rope_v_prefill_kernel(
    qkv_ptr, cis_ptr, gq_ptr, gk_ptr, v0_ptr, vlam_ptr, q_out_ptr, kv_out_ptr,
    stride_qkv_b, stride_qkv_l, stride_cis_b, stride_cis_l,
    stride_v0_b, stride_v0_g, stride_v0_l,
    L, H: tl.constexpr, G: tl.constexpr, HD: tl.constexpr, HALF_HD: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr,
):
    """Fused `qk_norm + RoPE + v_res + transpose + pack` for `n = L > 1` prefill:
    reads strided `qkv (B, L, (H+2G)*HD)` with zero copy and writes `q (B, H, L, HD)` & `kv (B, G, L, 2*HD)` directly."""
    bl = tl.program_id(0)
    hi = tl.program_id(1)
    bi = bl // L
    li = bl - bi * L
    pair = tl.arange(0, HALF_HD)
    cis_l = cis_ptr + bi * stride_cis_b + li * stride_cis_l
    cos = tl.load(cis_l + pair * 2).to(tl.float32)
    sin = tl.load(cis_l + pair * 2 + 1).to(tl.float32)
    row_base = qkv_ptr + bi * stride_qkv_b + li * stride_qkv_l

    if hi < H:
        base = row_base + hi * HD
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
        ob = q_out_ptr + ((bi * H + hi) * L + li) * HD
        tl.store(ob + pair * 2, r0.to(q_out_ptr.dtype.element_ty))
        tl.store(ob + pair * 2 + 1, r1.to(q_out_ptr.dtype.element_ty))
    else:
        gi = hi - H
        kbase = row_base + (H + gi) * HD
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
        ob = kv_out_ptr + ((bi * G + gi) * L + li) * (2 * HD)
        tl.store(ob + pair * 2, rk0.to(kv_out_ptr.dtype.element_ty))
        tl.store(ob + pair * 2 + 1, rk1.to(kv_out_ptr.dtype.element_ty))

        offs = tl.arange(0, HD)
        vbase = row_base + (H + G + gi) * HD
        v = tl.load(vbase + offs)
        if HAS_VRES:
            lam = tl.load(vlam_ptr + gi).to(v.dtype)
            v0 = tl.load(v0_ptr + bi * stride_v0_b + gi * stride_v0_g + li * stride_v0_l + offs).to(v.dtype)
            v = v + lam * (v0 - v)
        tl.store(ob + HD + offs, v)


def qkv_rope_v_prefill(qkv: torch.Tensor, cis: torch.Tensor, gq, gk, v0, v_lam, h: int, g: int, hd: int):
    """Fused `qk_norm + RoPE + v_res + transpose + pack` for `n = L > 1` prefill (zero copy on strided `qkv`)."""
    B, L, W = qkv.shape
    exp_w = (h + 2 * g) * hd
    if W != exp_w:
        raise ValueError(f"qkv_rope_v_prefill expected last dim {exp_w}, got {W}")
    qkv_t = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    if cis.numel() == L * hd:
        cis_f = cis.reshape(L, hd).contiguous()
        stride_cis_b, stride_cis_l = 0, cis_f.stride(0)
    elif cis.numel() == B * L * hd:
        cis_f = cis.reshape(B, L, hd).contiguous()
        stride_cis_b, stride_cis_l = cis_f.stride(0), cis_f.stride(1)
    else:
        raise ValueError(f"qkv_rope_v_prefill unexpected cis numel {cis.numel()} for B={B}, L={L}, hd={hd}")
    q_out = torch.empty((B, h, L, hd), dtype=qkv_t.dtype, device=qkv_t.device)
    kv_out = torch.empty((B, g, L, 2 * hd), dtype=qkv_t.dtype, device=qkv_t.device)
    has_qk = gq is not None
    has_vres = v0 is not None and v_lam is not None
    dummy = qkv_t
    gq_t = gq.contiguous() if has_qk else dummy
    gk_t = gk.contiguous() if has_qk else dummy
    if has_vres:
        v0_e = v0.expand(B, g, L, hd)
        v0_t = v0_e if v0_e.stride(-1) == 1 else v0_e.contiguous()
        vlam_t = v_lam.contiguous()
        v0_sb, v0_sg, v0_sl = v0_t.stride(0), v0_t.stride(1), v0_t.stride(2)
    else:
        v0_t = vlam_t = dummy
        v0_sb = v0_sg = v0_sl = 0
    if B * L > 0:
        _qkv_rope_v_prefill_kernel[(B * L, h + g)](
            qkv_t, cis_f, gq_t, gk_t,
            v0_t, vlam_t, q_out, kv_out,
            qkv_t.stride(0), qkv_t.stride(1), stride_cis_b, stride_cis_l,
            v0_sb, v0_sg, v0_sl,
            L, H=h, G=g, HD=hd, HALF_HD=hd // 2, HAS_QK=has_qk, HAS_VRES=has_vres,
            num_warps=1,
        )
    return q_out, kv_out


@triton.jit
def _gate_flat_prefill_kernel(
    att_ptr, g_ptr, gb_ptr, out_ptr,
    stride_ab, stride_ah, stride_al,
    stride_gb, stride_gl,
    L, H: tl.constexpr, HD: tl.constexpr, HAS_GATE: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Fused `sigmoid(g_raw + g_bias) * att` + `transpose(1, 2).flatten(2)` for `n = L > 1` prefill."""
    bl = tl.program_id(0)
    hi = tl.program_id(1)
    bi = bl // L
    li = bl - bi * L
    offs = tl.arange(0, HD)
    av = tl.load(att_ptr + bi * stride_ab + hi * stride_ah + li * stride_al + offs)
    if HAS_GATE:
        gv = tl.load(g_ptr + bi * stride_gb + li * stride_gl + hi).to(tl.float32)
        if HAS_BIAS:
            gv += tl.load(gb_ptr + hi).to(tl.float32)
        av = (av.to(tl.float32) * tl.sigmoid(gv)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + bl * (H * HD) + hi * HD + offs, av)


def gate_flat_prefill(att: torch.Tensor, g_raw: torch.Tensor | None, g_bias: torch.Tensor | None) -> torch.Tensor:
    """Fused SDPA output attention-gate + `(B, H, L, HD) -> (B, L, H*HD)` flatten (1 launch, zero transpose copy)."""
    B, H, L, HD = att.shape
    att_t = att if att.stride(-1) == 1 else att.contiguous()
    out = torch.empty((B, L, H * HD), dtype=att_t.dtype, device=att_t.device)
    has_g = g_raw is not None
    has_b = has_g and g_bias is not None
    if has_g:
        g_e = g_raw.expand(B, L, H)
        g_t = g_e if g_e.stride(-1) == 1 else g_e.contiguous()
    else:
        g_t = att_t
    gb_t = g_bias.reshape(H).contiguous() if has_b else att_t
    if B * L > 0:
        _gate_flat_prefill_kernel[(B * L, H)](
            att_t, g_t, gb_t, out,
            att_t.stride(0), att_t.stride(1), att_t.stride(2),
            g_t.stride(0) if has_g else 0, g_t.stride(1) if has_g else 0,
            L, H=H, HD=HD, HAS_GATE=has_g, HAS_BIAS=has_b,
            num_warps=1,
        )
    return out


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

    scale = tl.maximum(tl.maximum(tl.max(tl.abs(xc), axis=0), tl.max(tl.abs(xp), axis=0)), 1.0)
    inv_s = 1.0 / scale
    xc_s = xc * inv_s
    dx_s = xc_s - xp * inv_s
    eps_s = tl.maximum(1e-6 * inv_s * inv_s, 1e-12)
    x_inv_s = tl.rsqrt(tl.sum(xc_s * xc_s, axis=0) / D + eps_s)
    rel = (dx_s * x_inv_s).to(h_ptr.dtype.element_ty).to(tl.float32)
    rms = (tl.sqrt(tl.sum(dx_s * dx_s, axis=0) / D + eps_s) * x_inv_s).to(h_ptr.dtype.element_ty).to(tl.float32)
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


# ---------------------------------------------------------------------------
# Round-2 Fused Decode Kernels (SDPA+Gate, SimpleHC, Loopback MHAR, Post-Attn, Deep Scatter)
# ---------------------------------------------------------------------------

@triton.jit
def _decode_sdpa_gate_step_kernel(
    q_ptr, kv_ptr, n_ptr, row_ptr, graw_ptr, gbias_ptr, out_ptr,
    stride_qb, stride_qh,
    stride_kvb, stride_kvg, stride_kvn,
    stride_gb,
    N_SCALAR, W,
    H: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr, INV_SQRT_HD_LOG2: tl.constexpr,
    HAS_NPTR: tl.constexpr, HAS_ROWPTR: tl.constexpr, HAS_GATE: tl.constexpr, HAS_GBIAS: tl.constexpr,
):
    ki = tl.program_id(0).to(tl.int64)
    hi = tl.program_id(1).to(tl.int64)
    gi = hi // (H // G)
    row = (tl.load(row_ptr + ki) if HAS_ROWPTR else ki).to(tl.int64)
    n_lim = tl.load(n_ptr + ki) if HAS_NPTR else N_SCALAR
    n_lim = tl.minimum(n_lim, W - 1)

    di = tl.arange(0, HD).to(tl.int64)
    q = tl.load(q_ptr + ki * stride_qb + hi * stride_qh + di).to(tl.float32)

    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros((HD,), dtype=tl.float32)

    kv_base = kv_ptr + row * stride_kvb + gi * stride_kvg
    offs_n0 = tl.arange(0, BLOCK_N)
    for start_n in range(0, n_lim + 1, BLOCK_N):
        offs_n = start_n + offs_n0
        mask_n = offs_n <= n_lim
        offs_n64 = offs_n.to(tl.int64)
        ptrs_k = kv_base + offs_n64[:, None] * stride_kvn + di[None, :]
        k = tl.load(ptrs_k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1) * INV_SQRT_HD_LOG2
        qk = tl.where(mask_n, qk, -1e30)

        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(mask_n, tl.math.exp2(qk - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        ptrs_v = kv_base + offs_n64[:, None] * stride_kvn + HD + di[None, :]
        v = tl.load(ptrs_v, mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out_h = tl.where(l_i > 0.0, acc / l_i, 0.0)
    if HAS_GATE:
        gr = tl.load(graw_ptr + ki * stride_gb + hi).to(tl.float32)
        if HAS_GBIAS:
            gr = gr + tl.load(gbias_ptr + hi).to(tl.float32)
        out_h = out_h * tl.sigmoid(gr)
    tl.store(out_ptr + ki * (H * HD) + hi * HD + di, out_h.to(out_ptr.dtype.element_ty))


@triton.jit
def _decode_sdpa_gate_step_gqa2_kernel(
    q_ptr, kv_ptr, n_ptr, row_ptr, graw_ptr, gbias_ptr, out_ptr,
    stride_qb, stride_qh,
    stride_kvb, stride_kvg, stride_kvn,
    stride_gb,
    N_SCALAR, W,
    H: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    BLOCK_N: tl.constexpr, INV_SQRT_HD_LOG2: tl.constexpr,
    HAS_NPTR: tl.constexpr, HAS_ROWPTR: tl.constexpr, HAS_GATE: tl.constexpr, HAS_GBIAS: tl.constexpr,
):
    """Spill-free 2-head GQA decode SDPA (`H == 2 * G`): reads each KV group once for both query heads `(2g, 2g+1)`."""
    ki = tl.program_id(0).to(tl.int64)
    gi = tl.program_id(1).to(tl.int64)
    h0 = gi * 2
    h1 = h0 + 1
    row = (tl.load(row_ptr + ki) if HAS_ROWPTR else ki).to(tl.int64)
    n_lim = tl.load(n_ptr + ki) if HAS_NPTR else N_SCALAR
    n_lim = tl.minimum(n_lim, W - 1)

    di = tl.arange(0, HD).to(tl.int64)
    q0 = tl.load(q_ptr + ki * stride_qb + h0 * stride_qh + di).to(tl.float32)
    q1 = tl.load(q_ptr + ki * stride_qb + h1 * stride_qh + di).to(tl.float32)

    m0 = -1e30
    l0 = 0.0
    a0 = tl.zeros((HD,), dtype=tl.float32)
    m1 = -1e30
    l1 = 0.0
    a1 = tl.zeros((HD,), dtype=tl.float32)

    kv_base = kv_ptr + row * stride_kvb + gi * stride_kvg
    offs_n0 = tl.arange(0, BLOCK_N)
    for start_n in range(0, n_lim + 1, BLOCK_N):
        offs_n = start_n + offs_n0
        mask_n = offs_n <= n_lim
        offs_n64 = offs_n.to(tl.int64)
        k = tl.load(kv_base + offs_n64[:, None] * stride_kvn + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        qk0 = tl.where(mask_n, tl.sum(k * q0[None, :], axis=1) * INV_SQRT_HD_LOG2, -1e30)
        qk1 = tl.where(mask_n, tl.sum(k * q1[None, :], axis=1) * INV_SQRT_HD_LOG2, -1e30)

        m0_new = tl.maximum(m0, tl.max(qk0, axis=0))
        al0 = tl.math.exp2(m0 - m0_new)
        p0 = tl.where(mask_n, tl.math.exp2(qk0 - m0_new), 0.0)
        l0 = l0 * al0 + tl.sum(p0, axis=0)

        m1_new = tl.maximum(m1, tl.max(qk1, axis=0))
        al1 = tl.math.exp2(m1 - m1_new)
        p1 = tl.where(mask_n, tl.math.exp2(qk1 - m1_new), 0.0)
        l1 = l1 * al1 + tl.sum(p1, axis=0)

        v = tl.load(kv_base + offs_n64[:, None] * stride_kvn + HD + di[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        a0 = a0 * al0 + tl.sum(p0[:, None] * v, axis=0)
        a1 = a1 * al1 + tl.sum(p1[:, None] * v, axis=0)
        m0 = m0_new
        m1 = m1_new

    o0 = tl.where(l0 > 0.0, a0 / l0, 0.0)
    o1 = tl.where(l1 > 0.0, a1 / l1, 0.0)
    if HAS_GATE:
        gr0 = tl.load(graw_ptr + ki * stride_gb + h0).to(tl.float32)
        gr1 = tl.load(graw_ptr + ki * stride_gb + h1).to(tl.float32)
        if HAS_GBIAS:
            gr0 = gr0 + tl.load(gbias_ptr + h0).to(tl.float32)
            gr1 = gr1 + tl.load(gbias_ptr + h1).to(tl.float32)
        o0 = o0 * tl.sigmoid(gr0)
        o1 = o1 * tl.sigmoid(gr1)
    tl.store(out_ptr + ki * (H * HD) + h0 * HD + di, o0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + ki * (H * HD) + h1 * HD + di, o1.to(out_ptr.dtype.element_ty))


def decode_sdpa_gate_step(
    q: torch.Tensor, kv: torch.Tensor, n_bound, gate_raw=None, gate_bias=None,
    row_idx=None, W: int = 0,
) -> torch.Tensor:
    """Fused GQA single-token decode SDPA + optional sigmoid `agate` + head flatten -> `(K, 1, H*HD)`.
    Reads `kv (B_buf, G, S_kv, 2*HD)` directly via optional `row_idx (K,)` with zero KV copy or GQA expand."""
    import math
    K, H, _, HD = q.shape
    G = kv.shape[1]
    if W <= 0:
        W = kv.shape[2]
    out = torch.empty((K, 1, H * HD), dtype=q.dtype, device=q.device)
    if K == 0:
        return out
    qc = q.reshape(K, H, HD).contiguous()
    has_nptr = torch.is_tensor(n_bound)
    has_row = row_idx is not None
    has_gate = gate_raw is not None
    has_gbias = has_gate and (gate_bias is not None)
    dummy_i = qc
    n_t = n_bound.contiguous() if has_nptr else dummy_i
    n_sc = 0 if has_nptr else int(n_bound)
    r_t = row_idx.contiguous() if has_row else dummy_i
    gr_t = gate_raw.reshape(K, H).contiguous() if has_gate else qc
    gb_t = gate_bias.contiguous() if has_gbias else qc
    inv_sqrt_log2 = (1.0 / math.sqrt(HD)) * 1.4426950408889634
    if H == 2 * G and K >= 16:
        block_n, nw = (128, 4) if K <= 64 else (64, 2)
        _decode_sdpa_gate_step_gqa2_kernel[(K, G)](
            qc, kv, n_t, r_t, gr_t, gb_t, out,
            qc.stride(0), qc.stride(1),
            kv.stride(0), kv.stride(1), kv.stride(2),
            gr_t.stride(0) if has_gate else 0,
            n_sc, int(W), H=H, G=G, HD=HD, BLOCK_N=block_n,
            INV_SQRT_HD_LOG2=inv_sqrt_log2,
            HAS_NPTR=has_nptr, HAS_ROWPTR=has_row, HAS_GATE=has_gate, HAS_GBIAS=has_gbias,
            num_warps=nw, num_stages=2,
        )
    else:
        _decode_sdpa_gate_step_kernel[(K, H)](
            qc, kv, n_t, r_t, gr_t, gb_t, out,
            qc.stride(0), qc.stride(1),
            kv.stride(0), kv.stride(1), kv.stride(2),
            gr_t.stride(0) if has_gate else 0,
            n_sc, int(W), H=H, G=G, HD=HD, BLOCK_N=128,
            INV_SQRT_HD_LOG2=inv_sqrt_log2,
            HAS_NPTR=has_nptr, HAS_ROWPTR=has_row, HAS_GATE=has_gate, HAS_GBIAS=has_gbias,
            num_warps=4, num_stages=2,
        )
    return out


@triton.jit
def _simple_hc_write_step_kernel(
    raw_ptr, delta_ptr, s_ptr, mo_ptr, on_ptr, out_ptr,
    stride_rb, stride_db, stride_sb, stride_ss, stride_mos, stride_ob, stride_os,
    S: tl.constexpr, BLOCK_S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    LANE_K: tl.constexpr, FIRST: tl.constexpr, HAS_ON: tl.constexpr,
):
    row = tl.program_id(0)
    si = tl.arange(0, BLOCK_S)
    di = tl.arange(0, BLOCK_D)
    mask_s = si < S
    mask_d = di < D

    if HAS_ON:
        is_on = tl.load(on_ptr + row) != 0
    else:
        is_on = True

    if FIRST or (not HAS_ON) or is_on:
        rw = tl.load(raw_ptr + row * stride_rb + si, mask=mask_s, other=-1e30).to(tl.float32)
        gw = tl.sigmoid(rw)
        if LANE_K > 0 and LANE_K < S:
            a = rw[:, None]
            b = rw[None, :]
            tie = si[None, :] < si[:, None]
            higher = mask_s[None, :] & ((b > a) | ((b == a) & tie))
            rank = tl.sum(higher.to(tl.int32), axis=1)
            gw = tl.where(mask_s & (rank < LANE_K), gw, 0.0)
        else:
            gw = tl.where(mask_s, gw, 0.0)

        dv = tl.load(delta_ptr + row * stride_db + di, mask=mask_d, other=0.0).to(tl.float32)
        for l in tl.static_range(S):
            gl = tl.sum(tl.where(si == l, gw, 0.0), axis=0)
            mo = tl.load(mo_ptr + l * stride_mos + di, mask=mask_d, other=0.0).to(tl.float32)
            wr = dv * mo
            if FIRST:
                ov = gl * wr
            else:
                sv = tl.load(s_ptr + row * stride_sb + l * stride_ss + di, mask=mask_d, other=0.0).to(tl.float32)
                ov = (1.0 - gl) * sv + gl * wr
            tl.store(out_ptr + row * stride_ob + l * stride_os + di, ov.to(out_ptr.dtype.element_ty), mask=mask_d)
    else:
        for l in tl.static_range(S):
            sv_old = tl.load(s_ptr + row * stride_sb + l * stride_ss + di, mask=mask_d, other=0.0)
            tl.store(out_ptr + row * stride_ob + l * stride_os + di, sv_old, mask=mask_d)


def simple_hc_write_step(raw_w: torch.Tensor, delta: torch.Tensor, s, mhc_out: torch.Tensor, lane_k: int, on=None, first: bool = False) -> torch.Tensor:
    """Fused no_grad `simple_hc` lane write (`_mhc_first_2d` / `_mhc_write_2d`): replaces ~22 launches with 1."""
    N, S = raw_w.shape
    D = delta.shape[-1]
    out_dtype = delta.dtype if first else s.dtype
    out = torch.empty((N, S, D), dtype=out_dtype, device=delta.device)
    if N == 0:
        return out
    rc = raw_w.contiguous()
    dc = delta.contiguous()
    sc = dc if first else (s if s.stride(-1) == 1 else s.contiguous())
    moc = mhc_out.contiguous()
    has_on = (on is not None) and (not first)
    on_t = on.contiguous() if has_on else rc.new_empty(1, dtype=torch.bool)
    block_s = triton.next_power_of_2(max(S, 2))
    block_d = triton.next_power_of_2(max(D, 16))
    _simple_hc_write_step_kernel[(N,)](
        rc, dc, sc, moc, on_t, out,
        rc.stride(0), dc.stride(0),
        0 if first else sc.stride(0), 0 if first else sc.stride(1),
        moc.stride(0), out.stride(0), out.stride(1),
        S=S, BLOCK_S=block_s, D=D, BLOCK_D=block_d,
        LANE_K=lane_k, FIRST=first, HAS_ON=has_on, num_warps=4,
    )
    return out


@triton.jit
def _ares_mhar_read_step_kernel(
    q_ptr, ph_ptr, ao_ptr, bias_ptr, hm_ptr, out_ptr,
    stride_q, stride_pb, stride_ph, stride_bh,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
    D: tl.constexpr, NH: tl.constexpr, DH: tl.constexpr, BLOCK_DH: tl.constexpr,
    RH: tl.constexpr, BLOCK_RH: tl.constexpr,
    INV_SQRT_RH: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_HM: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    hi = tl.arange(0, BLOCK_H)
    ri = tl.arange(0, BLOCK_RH)
    di = tl.arange(0, BLOCK_DH)
    mask_h = hi < H
    mask_r = ri < RH
    mask_d = di < DH

    q = tl.load(q_ptr + row * stride_q + head * RH + ri, mask=mask_r, other=0.0).to(tl.float32)
    k = tl.load(
        ph_ptr + row * stride_pb + hi[:, None] * stride_ph + D + head * RH + ri[None, :],
        mask=mask_h[:, None] & mask_r[None, :],
        other=0.0,
    ).to(tl.float32)
    lg = tl.sum(k * q[None, :], axis=1) * INV_SQRT_RH
    if HAS_BIAS:
        b = tl.load(bias_ptr + hi * stride_bh + head, mask=mask_h, other=0.0).to(tl.float32)
        lg = lg + b
    if HAS_HM:
        hm = tl.load(hm_ptr + hi, mask=mask_h, other=0) != 0
        lg = tl.where(mask_h & hm, lg, -1e9)
    else:
        lg = tl.where(mask_h, lg, -1e9)
    mx = tl.max(lg, axis=0)
    ex = tl.where(mask_h, tl.exp(lg - mx), 0.0)
    att = (ex / tl.sum(ex, axis=0)).to(ph_ptr.dtype.element_ty).to(tl.float32)
    ctx = tl.zeros((BLOCK_DH,), dtype=tl.float32)
    for j in tl.static_range(H):
        aj = tl.sum(tl.where(hi == j, att, 0.0), axis=0)
        vj = tl.load(ph_ptr + row * stride_pb + j * stride_ph + head * DH + di, mask=mask_d, other=0.0).to(tl.float32)
        ctx += aj * vj
    ao = tl.load(ao_ptr + head * DH + di, mask=mask_d, other=0.0).to(ph_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + row * D + head * DH + di, (ctx * ao).to(out_ptr.dtype.element_ty), mask=mask_d)


def ares_mhar_read_step(q: torch.Tensor, ph: torch.Tensor, ares_out: torch.Tensor, bias, hm, D: int, R: int, nh: int) -> torch.Tensor:
    """Fused no_grad multi-head Loopback/MHAR `_ares_read_2d`: replaces ~25 launches per pass with 1."""
    import math
    N, H, _ = ph.shape
    out = torch.empty((N, D), dtype=q.dtype, device=q.device)
    if N == 0:
        return out
    dh, rh = D // nh, R // nh
    qc = q.contiguous()
    pc = ph if ph.stride(-1) == 1 else ph.contiguous()
    has_bias = bias is not None
    bias_t = bias.contiguous() if has_bias else qc
    has_hm = hm is not None
    hm_t = hm.contiguous() if has_hm else qc.new_empty(1, dtype=torch.bool)
    block_h = triton.next_power_of_2(max(H, 2))
    block_dh = triton.next_power_of_2(max(dh, 16))
    block_rh = triton.next_power_of_2(max(rh, 8))
    _ares_mhar_read_step_kernel[(N, nh)](
        qc, pc, ares_out.contiguous(), bias_t, hm_t, out,
        qc.stride(0), pc.stride(0), pc.stride(1), bias_t.stride(0) if has_bias else 0,
        H=H, BLOCK_H=block_h, D=D, NH=nh, DH=dh, BLOCK_DH=block_dh,
        RH=rh, BLOCK_RH=block_rh, INV_SQRT_RH=1.0 / math.sqrt(rh),
        HAS_BIAS=has_bias, HAS_HM=has_hm, num_warps=2,
    )
    return out


@triton.jit
def _add_rms_norm_step_kernel(
    x_ptr, dx_ptr, w_ptr, xout_ptr, xnout_ptr,
    stride_x, stride_dx, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    xv = tl.load(x_ptr + row * stride_x + di, mask=mask, other=0.0)
    dv = tl.load(dx_ptr + row * stride_dx + di, mask=mask, other=0.0)
    s = xv + dv
    tl.store(xout_ptr + row * D + di, s, mask=mask)
    sf = s.to(tl.float32)
    inv = tl.rsqrt(tl.sum(sf * sf, axis=0) / D + 1e-6)
    wv = tl.load(w_ptr + di, mask=mask, other=0.0).to(tl.float32)
    tl.store(xnout_ptr + row * D + di, (sf * inv * wv).to(xnout_ptr.dtype.element_ty), mask=mask)


def add_rms_norm_step(x: torch.Tensor, dx: torch.Tensor, w: torch.Tensor):
    """Fused `x_out = x + dx; xn = RMSNorm(x_out, w)` for single-token `Block.finish`."""
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    dx2 = dx.reshape(-1, D).contiguous()
    N = x2.shape[0]
    xout = torch.empty((N, D), dtype=x.dtype, device=x.device)
    xnout = torch.empty((N, D), dtype=x.dtype, device=x.device)
    if N > 0:
        block_d = triton.next_power_of_2(max(D, 16))
        _add_rms_norm_step_kernel[(N,)](
            x2, dx2, w.contiguous(), xout, xnout,
            x2.stride(0), dx2.stride(0), D=D, BLOCK_D=block_d, num_warps=4,
        )
    return xout.view_as(x), xnout.view_as(x)


@triton.jit
def _relu2_step_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.maximum(v, 0.0)
    tl.store(out_ptr + offs, (v * v).to(out_ptr.dtype.element_ty), mask=mask)


def relu2_step(x: torch.Tensor) -> torch.Tensor:
    """Single-launch `F.relu(x).square()` for decode MLP."""
    xc = x.contiguous()
    out = torch.empty_like(xc)
    n = xc.numel()
    if n > 0:
        block = 1024
        _relu2_step_kernel[((n + block - 1) // block,)](xc, out, n, BLOCK=block, num_warps=4)
    return out


@triton.jit
def _deep_overlay_scatter_kernel(
    win_ptr, rows_ptr, slots_ptr, mine_ptr, ncur_ptr, where_ptr, fend_ptr,
    stride_wb, stride_wg, stride_wn,
    stride_mi, stride_mg,
    G: tl.constexpr, TWO_HD: tl.constexpr, BLOCK_2HD: tl.constexpr,
    HAS_WHERE: tl.constexpr, HAS_SLOTS_T: tl.constexpr, SLOT_SCALAR,
    HAS_NCUR_T: tl.constexpr, NCUR_SCALAR,
    HAS_FEND: tl.constexpr, CUR_R,
):
    idx = tl.program_id(0).to(tl.int64)
    row = tl.load(rows_ptr + idx).to(tl.int64)
    dst_row = (tl.load(where_ptr + row) if HAS_WHERE else row).to(tl.int64)
    slot = tl.load(slots_ptr + idx).to(tl.int64) if HAS_SLOTS_T else (tl.zeros([], dtype=tl.int64) + SLOT_SCALAR)
    n_lim = tl.load(ncur_ptr + row).to(tl.int64) if HAS_NCUR_T else (tl.zeros([], dtype=tl.int64) + NCUR_SCALAR)
    f_ok = (tl.load(fend_ptr + idx) <= CUR_R) if HAS_FEND else True
    if (dst_row >= 0) and (slot < n_lim) and f_ok:
        offs = tl.arange(0, BLOCK_2HD).to(tl.int64)
        mask = offs < TWO_HD
        for g in tl.static_range(G):
            v = tl.load(mine_ptr + idx * stride_mi + g * stride_mg + offs, mask=mask, other=0.0)
            tl.store(win_ptr + dst_row * stride_wb + g * stride_wg + slot * stride_wn + offs, v.to(win_ptr.dtype.element_ty), mask=mask)


def deep_overlay_scatter(win: torch.Tensor, rows: torch.Tensor, slots, mine_b: torch.Tensor, n_cur, where=None, f_ends=None, cur_r: int = 0):
    """Zero-sync in-place overlay of one `st['deep'][r]` / `st['mid'][r]` / `st['mid_end']` entry onto `win (K, G, W, 2*HD)` on CUDA."""
    M = rows.shape[0]
    if M == 0:
        return
    G, TWO_HD = win.shape[1], win.shape[3]
    has_where = where is not None
    has_slots_t = torch.is_tensor(slots)
    has_ncur_t = torch.is_tensor(n_cur)
    has_fend = f_ends is not None
    dummy = rows
    mc = mine_b.contiguous()
    block_2hd = triton.next_power_of_2(max(TWO_HD, 16))
    _deep_overlay_scatter_kernel[(M,)](
        win, rows.contiguous(), slots.contiguous() if has_slots_t else dummy,
        mc, n_cur.contiguous() if has_ncur_t else dummy, where.contiguous() if has_where else dummy,
        f_ends.contiguous() if has_fend else dummy,
        win.stride(0), win.stride(1), win.stride(2),
        mc.stride(0), mc.stride(1),
        G=G, TWO_HD=TWO_HD, BLOCK_2HD=block_2hd, HAS_WHERE=has_where, HAS_SLOTS_T=has_slots_t,
        SLOT_SCALAR=0 if has_slots_t else int(slots),
        HAS_NCUR_T=has_ncur_t, NCUR_SCALAR=0 if has_ncur_t else int(n_cur),
        HAS_FEND=has_fend, CUR_R=int(cur_r),
        num_warps=1,
    )


@triton.jit
def _sub_rms_norm_step_kernel(
    xn_ptr, xo_ptr, dx_ptr, dxn_ptr,
    stride_xn, stride_xo, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    a = tl.load(xn_ptr + row * stride_xn + di, mask=mask, other=0.0)
    b = tl.load(xo_ptr + row * stride_xo + di, mask=mask, other=0.0)
    dx = a - b
    tl.store(dx_ptr + row * D + di, dx, mask=mask)
    dxf = dx.to(tl.float32)
    inv = tl.rsqrt(tl.sum(dxf * dxf, axis=0) / D + 1e-6)
    tl.store(dxn_ptr + row * D + di, (dxf * inv).to(dxn_ptr.dtype.element_ty), mask=mask)


def sub_rms_norm_step(x_new: torch.Tensor, x_old: torch.Tensor):
    """Fused `dx = x_new - x_old; dx_norm = rms_norm(dx)` for `_step_gate`."""
    D = x_new.shape[-1]
    a2 = x_new.reshape(-1, D).contiguous()
    b2 = x_old.reshape(-1, D).contiguous()
    N = a2.shape[0]
    dx = torch.empty((N, D), dtype=x_new.dtype, device=x_new.device)
    dxn = torch.empty((N, D), dtype=x_new.dtype, device=x_new.device)
    if N > 0:
        block_d = triton.next_power_of_2(max(D, 16))
        _sub_rms_norm_step_kernel[(N,)](a2, b2, dx, dxn, a2.stride(0), b2.stride(0), D=D, BLOCK_D=block_d, num_warps=4)
    return dx.view_as(x_new), dxn.view_as(x_new)


@triton.jit
def _gated_add_step_kernel(xo_ptr, dx_ptr, z_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    xo = tl.load(xo_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.load(dx_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = xo + tl.sigmoid(z) * dx
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def gated_add_step(x_old: torch.Tensor, dx: torch.Tensor, z_up: torch.Tensor) -> torch.Tensor:
    """Fused `x_old + sigmoid(z_up) * dx` for `_step_gate`."""
    xoc = x_old.contiguous()
    dxc = dx.contiguous()
    zc = z_up.contiguous()
    out = torch.empty_like(xoc)
    n = xoc.numel()
    if n > 0:
        block = 1024
        _gated_add_step_kernel[((n + block - 1) // block,)](xoc, dxc, zc, out, n, BLOCK=block, num_warps=4)
    return out


def repoint_read_step(
    place: torch.Tensor, place_cs, g0: torch.Tensor, g1: torch.Tensor, has: torch.Tensor,
    here, aimed: torch.Tensor, aimed_mid=None, aimed_ctx=None,
) -> torch.Tensor:
    """Single-launch fused `repoint()` readback for `T == 1` inference: replaces ~28 eager launches with 1."""
    B, W_p, D = place.shape
    out = torch.empty((B, 1, D), dtype=place.dtype, device=place.device)
    if B == 0:
        return out
    has_mid = (aimed_mid is not None) and (place_cs is not None)
    has_ctx = aimed_ctx is not None
    has_here_t = torch.is_tensor(here)
    cs_t = place_cs if has_mid else place
    dummy_i = g0
    here_t = here.contiguous() if has_here_t else dummy_i
    here_sc = 0 if has_here_t else int(here)
    return _repoint_read_step_ptrs(place, cs_t, g0, g1, has, here_t, here_sc, aimed, aimed_mid, aimed_ctx, out, W_p, D, has_mid, has_ctx, has_here_t)


@triton.jit
def _repoint_read_ptrs_kernel(
    place_ptr, cs_ptr, g0_ptr, g1_ptr, has_ptr, here_ptr,
    aimed_ptr, amid_ptr, actx_ptr, out_ptr,
    stride_pb, stride_pt, stride_csb, stride_cst,
    stride_a0, stride_ac0,
    W_PLACE, HERE_SCALAR,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_MID: tl.constexpr, HAS_CTX: tl.constexpr, HAS_HERE_T: tl.constexpr,
):
    bi = tl.program_id(0)
    di = tl.arange(0, BLOCK_D)
    mask = di < D
    ok = tl.load(has_ptr + bi) != 0
    if ok:
        p0 = tl.maximum(tl.load(g0_ptr + bi), 0)
        p1 = tl.maximum(tl.load(g1_ptr + bi), 0)
        p1c = tl.maximum(p0, p1)
        a0 = tl.load(aimed_ptr + 0 * stride_a0 + di, mask=mask, other=0.0).to(tl.float32)
        a1 = tl.load(aimed_ptr + 1 * stride_a0 + di, mask=mask, other=0.0).to(tl.float32)
        v0 = tl.load(place_ptr + bi * stride_pb + p0 * stride_pt + di, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(place_ptr + bi * stride_pb + p1 * stride_pt + di, mask=mask, other=0.0).to(tl.float32)
        acc = v0 * a0 + v1 * a1
        if HAS_MID:
            am = tl.load(amid_ptr + di, mask=mask, other=0.0).to(tl.float32)
            cs1 = tl.load(cs_ptr + bi * stride_csb + (p1c + 1) * stride_cst + di, mask=mask, other=0.0).to(tl.float32)
            cs0 = tl.load(cs_ptr + bi * stride_csb + p0 * stride_cst + di, mask=mask, other=0.0).to(tl.float32)
            mid = ((cs1 - cs0) / (p1c - p0 + 1).to(tl.float32)).to(place_ptr.dtype.element_ty).to(tl.float32)
            acc = acc + mid * am
        if HAS_CTX:
            ac0 = tl.load(actx_ptr + 0 * stride_ac0 + di, mask=mask, other=0.0).to(tl.float32)
            ac1 = tl.load(actx_ptr + 1 * stride_ac0 + di, mask=mask, other=0.0).to(tl.float32)
            hi_t = tl.load(here_ptr + bi) if HAS_HERE_T else HERE_SCALAR
            if p0 > 0:
                vl = tl.load(place_ptr + bi * stride_pb + (p0 - 1) * stride_pt + di, mask=mask, other=0.0).to(tl.float32)
                acc = acc + vl * ac0
            if p1c < hi_t:
                phi = tl.minimum(p1c + 1, W_PLACE - 1)
                vr = tl.load(place_ptr + bi * stride_pb + phi * stride_pt + di, mask=mask, other=0.0).to(tl.float32)
                acc = acc + vr * ac1
        tl.store(out_ptr + bi * D + di, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + bi * D + di, tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty), mask=mask)


def _repoint_read_step_ptrs(place, cs_t, g0, g1, has, here_t, here_sc, aimed, aimed_mid, aimed_ctx, out, W_p, D, has_mid, has_ctx, has_here_t):
    B = place.shape[0]
    block_d = triton.next_power_of_2(max(D, 16))
    pc = place if place.stride(-1) == 1 else place.contiguous()
    csc = cs_t if cs_t.stride(-1) == 1 else cs_t.contiguous()
    ac = aimed.contiguous()
    amc = aimed_mid.contiguous() if has_mid else ac
    acc = aimed_ctx.contiguous() if has_ctx else ac
    _repoint_read_ptrs_kernel[(B,)](
        pc, csc, g0.contiguous(), g1.contiguous(), has.contiguous(), here_t,
        ac, amc, acc, out,
        pc.stride(0), pc.stride(1), csc.stride(0), csc.stride(1),
        ac.stride(0), acc.stride(0),
        int(W_p), int(here_sc), D=D, BLOCK_D=block_d,
        HAS_MID=has_mid, HAS_CTX=has_ctx, HAS_HERE_T=has_here_t, num_warps=4,
    )
    return out


@triton.jit
def _vis_pack_step_kernel(
    vp_ptr, vc_ptr, few_ptr, out_ptr,
    stride_vb, stride_ob, stride_oc,
    W: tl.constexpr, BLOCK_W: tl.constexpr, HAS_FEW: tl.constexpr,
):
    ki = tl.program_id(0)
    row = tl.load(few_ptr + ki) if HAS_FEW else ki
    wi = tl.arange(0, BLOCK_W)
    mask = wi < W
    p = tl.load(vp_ptr + row * stride_vb + wi, mask=mask, other=0.0)
    c = tl.minimum(0.5 * tl.load(vc_ptr + row * stride_vb + wi, mask=mask, other=0.0), 1.0)
    tl.store(out_ptr + ki * stride_ob + 0 * stride_oc + wi, p, mask=mask)
    tl.store(out_ptr + ki * stride_ob + 1 * stride_oc + wi, c, mask=mask)


def vis_pack_step(vis_prev: torch.Tensor, vis_cnt: torch.Tensor, few=None) -> torch.Tensor:
    """Single-launch `stack((vis_prev[few], (0.5*vis_cnt[few]).clamp(max=1.0)), 1)` -> `(K, 2, W)`."""
    B, W = vis_prev.shape
    has_few = few is not None
    K = len(few) if has_few else B
    out = torch.empty((K, 2, W), dtype=vis_prev.dtype, device=vis_prev.device)
    if K == 0:
        return out
    block_w = triton.next_power_of_2(max(W, 16))
    _vis_pack_step_kernel[(K,)](
        vis_prev, vis_cnt, few.contiguous() if has_few else vis_prev, out,
        vis_prev.stride(0), out.stride(0), out.stride(1),
        W=W, BLOCK_W=block_w, HAS_FEW=has_few, num_warps=4,
    )
    return out


@triton.jit
def _vis_update_step_kernel(
    vp_ptr, vc_ptr, o0_ptr, few_ptr,
    stride_vb, stride_o0,
    W: tl.constexpr, BLOCK_W: tl.constexpr, HAS_FEW: tl.constexpr,
):
    ki = tl.program_id(0)
    row = tl.load(few_ptr + ki) if HAS_FEW else ki
    p0 = tl.load(o0_ptr + ki * stride_o0 + 0)
    p1 = tl.load(o0_ptr + ki * stride_o0 + 1)
    wi = tl.arange(0, BLOCK_W)
    mask = wi < W
    hit = (p0 >= 0) & (wi >= p0) & (wi <= tl.maximum(p0, p1))
    cur = hit.to(tl.float32)
    tl.store(vp_ptr + row * stride_vb + wi, cur, mask=mask)
    old_c = tl.load(vc_ptr + row * stride_vb + wi, mask=mask, other=0.0)
    tl.store(vc_ptr + row * stride_vb + wi, old_c + cur, mask=mask)


def vis_update_step(vis_prev: torch.Tensor, vis_cnt: torch.Tensor, o0: torch.Tensor, few=None):
    """Single-launch in-place update of `(vis_prev, vis_cnt)` from `o0 (K, 2)` with zero intermediate allocs."""
    B, W = vis_prev.shape
    has_few = few is not None
    K = o0.shape[0]
    if K == 0:
        return
    o0c = o0.contiguous()
    block_w = triton.next_power_of_2(max(W, 16))
    _vis_update_step_kernel[(K,)](
        vis_prev, vis_cnt, o0c, few.contiguous() if has_few else o0c,
        vis_prev.stride(0), o0c.stride(0),
        W=W, BLOCK_W=block_w, HAS_FEW=has_few, num_warps=4,
    )


# ---------------------------------------------------------------------------
# CUDA-Graph-safe In-Place Scatter Kernels (zero fancy indexing, uniform/ragged)
# ---------------------------------------------------------------------------

@triton.jit
def _kv_write_step_kernel(
    kv_ptr, new_ptr, n_ptr,
    stride_kvb, stride_kvg, stride_kvn,
    stride_nb, stride_ng,
    G: tl.constexpr, TWO_HD: tl.constexpr, BLOCK_2HD: tl.constexpr,
):
    bi = tl.program_id(0).to(tl.int64)
    gi = tl.program_id(1).to(tl.int64)
    slot = tl.load(n_ptr + bi).to(tl.int64)
    offs = tl.arange(0, BLOCK_2HD).to(tl.int64)
    mask = offs < TWO_HD
    v = tl.load(new_ptr + bi * stride_nb + gi * stride_ng + offs, mask=mask, other=0.0)
    tl.store(kv_ptr + bi * stride_kvb + gi * stride_kvg + slot * stride_kvn + offs, v.to(kv_ptr.dtype.element_ty), mask=mask)


def kv_write_step(kv_pass: torch.Tensor, new: torch.Tensor, n_t: torch.Tensor):
    """Graph-safe in-place KV write: `kv_pass (B, G, S, 2*HD)[b, :, n_t[b]] = new[b, :, 0]`."""
    B, G, _, TWO_HD = new.shape
    if B == 0:
        return
    new2 = new[:, :, 0]
    if new2.stride(-1) != 1:
        new2 = new2.contiguous()
    block = triton.next_power_of_2(max(TWO_HD, 16))
    _kv_write_step_kernel[(B, G)](
        kv_pass, new2, n_t,
        kv_pass.stride(0), kv_pass.stride(1), kv_pass.stride(2),
        new2.stride(0), new2.stride(1),
        G=G, TWO_HD=TWO_HD, BLOCK_2HD=block, num_warps=1,
    )


@triton.jit
def _vec_write_step_kernel(
    buf_ptr, val_ptr, n_ptr,
    stride_bb, stride_bn, stride_vb,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bi = tl.program_id(0).to(tl.int64)
    slot = tl.load(n_ptr + bi).to(tl.int64)
    di = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = di < D
    v = tl.load(val_ptr + bi * stride_vb + di, mask=mask, other=0)
    tl.store(buf_ptr + bi * stride_bb + slot * stride_bn + di, v.to(buf_ptr.dtype.element_ty), mask=mask)


def vec_write_step(buf: torch.Tensor, val: torch.Tensor, n_t: torch.Tensor):
    """Graph-safe in-place row-slot write: `buf (B, S, ...)[b, n_t[b]] = val[b]` (handles 2D or 3D `buf`)."""
    B = val.shape[0]
    if B == 0:
        return
    if buf.dtype == torch.bool:
        buf = buf.view(torch.uint8)
        val = val.to(torch.uint8)
    if buf.ndim == 2:
        # Scalar per (B, S) slot (e.g. lex_buf_rag[0] token IDs or retro_buf_rag[2] bools)
        b3 = buf.unsqueeze(-1)
        v2 = val.reshape(B, 1)
    else:
        b3 = buf
        v2 = val.reshape(B, -1)
    D = v2.shape[1]
    if v2.stride(-1) != 1:
        v2 = v2.contiguous()
    block_d = triton.next_power_of_2(max(D, 16))
    warps = 1 if block_d <= 64 else (2 if block_d <= 128 else 4)
    _vec_write_step_kernel[(B,)](
        b3, v2, n_t,
        b3.stride(0), b3.stride(1), v2.stride(0),
        D=D, BLOCK_D=block_d, num_warps=warps,
    )


@triton.jit
def _kv_fill_1pass_step_kernel(
    kv_ptr, src_ptr, n_ptr,
    stride_kvb, stride_kvp, stride_kvg, stride_kvn,
    stride_sb, stride_sp, stride_sg,
    P_START: tl.constexpr, N_FILL: tl.constexpr, D_LAST: tl.constexpr, COPY_D: tl.constexpr,
    TWO_HD: tl.constexpr, BLOCK_2HD: tl.constexpr,
):
    bi = tl.program_id(0).to(tl.int64)
    gi = tl.program_id(1).to(tl.int64)
    slot = tl.load(n_ptr + bi).to(tl.int64)
    offs = tl.arange(0, BLOCK_2HD).to(tl.int64)
    mask = offs < TWO_HD
    base_dst = kv_ptr + bi * stride_kvb + gi * stride_kvg + slot * stride_kvn + offs
    base_src = src_ptr + bi * stride_sb + gi * stride_sg + offs
    last_v = tl.zeros((BLOCK_2HD,), dtype=kv_ptr.dtype.element_ty)
    for pi in tl.static_range(N_FILL):
        v = tl.load(base_src + pi * stride_sp, mask=mask, other=0.0).to(kv_ptr.dtype.element_ty)
        tl.store(base_dst + (P_START + pi) * stride_kvp, v, mask=mask)
        if pi == N_FILL - 1:
            last_v = v
    if COPY_D:
        tl.store(base_dst + D_LAST * stride_kvp, last_v, mask=mask)


def kv_fill_1pass_step(kv_blk: torch.Tensor, kv_u: torch.Tensor, n_t: torch.Tensor, copy_d: bool = False, p_start: int = 1):
    """Graph-safe unfiled KV fill for `loop[0]`: writes `kv_u (B, n_fill, G, 1, 2*HD)` into `kv_blk[:, p_start:p_start+n_fill, :, n_t]`
    and optionally copies pass `p_start + n_fill - 1` (`D-1`) to pass `D` (`P > D`)."""
    B, n_fill, G, _, TWO_HD = kv_u.shape
    if B == 0 or n_fill == 0:
        return
    src = kv_u[:, :, :, 0]
    if src.stride(-1) != 1:
        src = src.contiguous()
    block = triton.next_power_of_2(max(TWO_HD, 16))
    _kv_fill_1pass_step_kernel[(B, G)](
        kv_blk, src, n_t,
        kv_blk.stride(0), kv_blk.stride(1), kv_blk.stride(2), kv_blk.stride(3),
        src.stride(0), src.stride(1), src.stride(2),
        P_START=int(p_start), N_FILL=n_fill, D_LAST=int(p_start) + n_fill, COPY_D=copy_d,
        TWO_HD=TWO_HD, BLOCK_2HD=block, num_warps=1,
    )


@triton.jit
def _kv_copy_pass0_step_kernel(
    kv_ptr, n_ptr,
    stride_kvb, stride_kvp, stride_kvg, stride_kvn,
    SRC_P: tl.constexpr, DST_START: tl.constexpr, P: tl.constexpr, TWO_HD: tl.constexpr, BLOCK_2HD: tl.constexpr,
):
    bi = tl.program_id(0).to(tl.int64)
    gi = tl.program_id(1).to(tl.int64)
    slot = tl.load(n_ptr + bi).to(tl.int64)
    offs = tl.arange(0, BLOCK_2HD).to(tl.int64)
    mask = offs < TWO_HD
    base = kv_ptr + bi * stride_kvb + gi * stride_kvg + slot * stride_kvn + offs
    v0 = tl.load(base + SRC_P * stride_kvp, mask=mask, other=0.0)
    for pi in tl.static_range(DST_START, P):
        tl.store(base + pi * stride_kvp, v0, mask=mask)


def kv_copy_pass0_step(kv_blk: torch.Tensor, n_t: torch.Tensor, src_p: int = 0, dst_start: int = 1):
    """Graph-safe KV pass copy: copies pass `src_p` into passes `dst_start..P-1` at slot `n_t`."""
    B, P, G, _, TWO_HD = kv_blk.shape
    if B == 0 or P <= dst_start:
        return
    block = triton.next_power_of_2(max(TWO_HD, 16))
    _kv_copy_pass0_step_kernel[(B, G)](
        kv_blk, n_t,
        kv_blk.stride(0), kv_blk.stride(1), kv_blk.stride(2), kv_blk.stride(3),
        SRC_P=int(src_p), DST_START=int(dst_start), P=P, TWO_HD=TWO_HD, BLOCK_2HD=block, num_warps=1,
    )


@triton.jit
def _apply_guards_step_kernel(
    logits_ptr, meta_ptr, rep_pen_ptr, rep_ids_ptr, ban_fixed_ptr, ban_dyn_ptr, saved_dyn_ptr,
    MAX_REP: tl.constexpr, MAX_BF: tl.constexpr, MAX_BD: tl.constexpr,
):
    """Graph-safe single-block in-place decoding guards for `B == 1` greedy decode:
    applies `rep_penalty` to `rep_ids[:n_rep]`, sets `ban_fixed[:n_bf]` to `-inf`, saves & sets `ban_dyn[:n_bd]` to `-inf`."""
    n_rep = tl.load(meta_ptr + 0)
    n_bf = tl.load(meta_ptr + 1)
    n_bd = tl.load(meta_ptr + 2)
    rep_pen = tl.load(rep_pen_ptr).to(tl.float32)

    ri = tl.arange(0, MAX_REP)
    m_r = ri < n_rep
    r_tid = tl.load(rep_ids_ptr + ri, mask=m_r, other=0)
    rv = tl.load(logits_ptr + r_tid, mask=m_r, other=0.0).to(tl.float32)
    rv_adj = tl.where(rv > 0.0, rv / rep_pen, rv * rep_pen)
    tl.store(logits_ptr + r_tid, rv_adj.to(logits_ptr.dtype.element_ty), mask=m_r)

    bfi = tl.arange(0, MAX_BF)
    m_bf = bfi < n_bf
    bf_tid = tl.load(ban_fixed_ptr + bfi, mask=m_bf, other=0)
    tl.store(logits_ptr + bf_tid, tl.full((MAX_BF,), float("-inf"), dtype=logits_ptr.dtype.element_ty), mask=m_bf)

    bdi = tl.arange(0, MAX_BD)
    m_bd = bdi < n_bd
    bd_tid = tl.load(ban_dyn_ptr + bdi, mask=m_bd, other=0)
    old_bd = tl.load(logits_ptr + bd_tid, mask=m_bd, other=0.0)
    tl.store(saved_dyn_ptr + bdi, old_bd, mask=m_bd)
    tl.store(logits_ptr + bd_tid, tl.full((MAX_BD,), float("-inf"), dtype=logits_ptr.dtype.element_ty), mask=m_bd)


def apply_guards_step(logits_1d: torch.Tensor, meta: torch.Tensor, rep_pen: torch.Tensor,
                      rep_ids: torch.Tensor, ban_fixed: torch.Tensor, ban_dyn: torch.Tensor,
                      saved_dyn: torch.Tensor):
    """Apply `rep_penalty` + fixed/dynamic `-inf` bans in-place on 1D `logits_1d (V,)` in 1 CUDA-Graph-safe launch."""
    _apply_guards_step_kernel[(1,)](
        logits_1d, meta, rep_pen, rep_ids, ban_fixed, ban_dyn, saved_dyn,
        MAX_REP=rep_ids.shape[0], MAX_BF=ban_fixed.shape[0], MAX_BD=ban_dyn.shape[0],
        num_warps=4,
    )


@triton.jit
def _sample_logp_step_kernel(
    logits_ptr, ban_ptr, out_ptr, stride_b, inv_temp, seed,
    V: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Barrier-free 1-pass per-lane online logsumexp + exact Gumbel-max categorical sample over `(B, V)` logits.
    Writes `[tok_id_float, exact_fp32_logp]` per row into `out_ptr (B, 2)` with zero full-vocab fp32 allocs."""
    row = tl.program_id(0)
    row_ptr = logits_ptr + row * stride_b
    offs = tl.arange(0, BLOCK_V)
    lm = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    lacc = tl.zeros([BLOCK_V], dtype=tl.float32)
    lbest_s = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    lbest_z = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    lbest_c = tl.zeros([BLOCK_V], dtype=tl.int32)
    row_off = row * V

    for v0 in range(0, V, BLOCK_V):
        cols = v0 + offs
        in_v = cols < V
        banned = tl.load(ban_ptr + cols, mask=in_v, other=1)
        valid = in_v & (banned == 0)
        raw = tl.load(row_ptr + cols, mask=valid, other=0.0).to(tl.float32)
        z = tl.where(valid, raw * inv_temp, -float("inf"))

        nm = tl.maximum(lm, z)
        lacc = tl.where(lm > -float("inf"), lacc * tl.exp(lm - nm), 0.0) + tl.where(valid, tl.exp(z - nm), 0.0)
        lm = nm

        u = tl.rand(seed, row_off + cols)
        u = tl.minimum(tl.maximum(u, 1e-7), 0.9999999)
        g = -tl.log(-tl.log(u))
        score = tl.where(valid, z + g, -float("inf"))
        better = valid & (score > lbest_s)
        lbest_s = tl.where(better, score, lbest_s)
        lbest_z = tl.where(better, z, lbest_z)
        lbest_c = tl.where(better, cols, lbest_c)

    m = tl.max(lm, axis=0)
    acc = tl.sum(tl.where(lm > -float("inf"), lacc * tl.exp(lm - m), 0.0), axis=0)
    lse = m + tl.log(acc)

    best_s = tl.max(lbest_s, axis=0)
    win_c = tl.max(tl.where(lbest_s == best_s, lbest_c, -1), axis=0)
    win_z = tl.max(tl.where(lbest_c == win_c, lbest_z, -float("inf")), axis=0)
    lp = win_z - lse
    tl.store(out_ptr + row * 2 + 0, win_c.to(tl.float32))
    tl.store(out_ptr + row * 2 + 1, lp)


def sample_logp_step(logits: torch.Tensor, ban_mask: torch.Tensor, temp: float, seed: int, out_pair: torch.Tensor = None):
    """Fused 1-pass Triton categorical sampler + exact fp32 log-prob for `(B, V)` bf16/fp16/fp32 logits (`top_k == 0`).
    Returns `(B, 2)` fp32 tensor `[tok_id_float, logp]` (exact for `V < 2^24`)."""
    assert logits.ndim == 2 and logits.is_cuda
    B, V = logits.shape
    if out_pair is None:
        out_pair = torch.empty((B, 2), dtype=torch.float32, device=logits.device)
    if B:
        block_v = 1024 if V >= 1024 else triton.next_power_of_2(max(V, 16))
        warps = 8 if block_v >= 1024 else 4
        _sample_logp_step_kernel[(B,)](
            logits, ban_mask, out_pair, logits.stride(0), float(1.0 / temp), int(seed) & 0x7FFFFFFF,
            V=V, BLOCK_V=block_v, num_warps=warps,
        )
    return out_pair
