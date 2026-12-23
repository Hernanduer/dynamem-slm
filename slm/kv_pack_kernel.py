"""Single-pass fused Triton KV projection post-op: sparse SplitCondGates add + QK RMSNorm + RoPE + v_res + contiguous (B, G, T, 2*HD) pack.

Replaces the multi-pass chain in `Block.attn_thin_tail` (and `Block.keys`/`Block.kv`):
  kv_lin.index_add_(0, b*T+t, sg_dkv)   # functionalized 48 MiB clone in torch.compile!
  kf = rms_norm(kv_raw[..., :g, :]) * gk
  k = rope(kf, cis).transpose(1, 2)     # 24 MiB write
  v = v_raw + v_lam * (v0 - v_raw)      # 24 MiB write
  kv_full = torch.cat((k, v), -1)       # 48 MiB full copy

With ONE streaming pass over `kv_lin (B, T, 2*G, HD)` -> contiguous `kv_full (B, G, T, 2*HD)`:
  - Zero 48 MiB `index_add` clone (reads `sg_dkv[slot]` only on the K active rows via `slot_map[bt] >= 0`).
  - Zero separate `k`, `v`, or `cat` materializations (~144 MiB writes eliminated per pass).
  - Exact deterministic backward (persistent CTA grid, partial sums for `dgk`/`dv_lam`, zero atomics).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .shared_bwd import BucketRegistry

USE_SHARED_DKV0 = True
_KV0_PACK_REG = BucketRegistry("slm.kv_pack_kernel.shared")
_KV0_PACK_BUCKETS = _KV0_PACK_REG.buckets


def _reset_kv0_slot(slot):
    slot[0] = None


class _SharedKV0(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv0_lin):
        bid, drop, bid_t = _KV0_PACK_REG.alloc([None])
        ctx.bid = bid
        ctx._drop = drop
        return kv0_lin.new_zeros(()), bid_t

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, __):
        slot = _KV0_PACK_REG.get(ctx.bid)
        if slot is None:
            return None
        dkv0 = slot[0]
        _reset_kv0_slot(slot)
        return dkv0


def kv0_pack_shared(kv0_lin: torch.Tensor):
    """Wrap frozen `kv0_lin (B, T, 2*g*hd)` for single-buffer per-backward `dkv0` accumulation -> `(token, bid)` or None."""
    if not (USE_SHARED_DKV0 and torch.is_grad_enabled() and kv0_lin.requires_grad):
        return None
    return _SharedKV0.apply(kv0_lin)


_CK_CACHE: dict[tuple, tuple] = {}
_NUM_SMS: dict[int, int] = {}


def _num_sms(dev) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NUM_SMS.get(idx)
    if n is None:
        n = _NUM_SMS[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    return n


def _run_ck(key: tuple, jit_fn, gx: int, gy: int, gz: int, stream: int, args: tuple, kwargs: dict):
    entry = _CK_CACHE.get(key)
    if entry is not None:
        entry[0](gx, gy, gz, stream, entry[1], entry[2], None, None, None, *args)
        return
    ck = jit_fn[(gx, gy, gz)](*args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        _CK_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)


def _s_sig(s: int) -> int:
    return 2 if s == 1 else (1 if (s & 15) == 0 else 0)


@triton.jit(do_not_specialize=["B", "T"])
def _kv_pack_fwd_kernel(
    KV_ptr, CIS_ptr, GK_ptr, V0_ptr, VLAM_ptr, SG_ptr, SLOT_ptr,
    OUT_ptr, RSTD_ptr,
    s_kv_bt, s_kv_g,
    s_cis_t,
    s_v0_b, s_v0_g, s_v0_t,
    s_sg_k, s_sg_g,
    s_out_b, s_out_g, s_out_t,
    B, T,
    G: tl.constexpr, HD: tl.constexpr, HD2: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr, HAS_SG: tl.constexpr, SAVE_RSTD: tl.constexpr,
):
    bt = tl.program_id(0)
    if bt >= B * T:
        return
    b = bt // T
    t = bt - b * T
    g_offs = tl.arange(0, G)
    h2_offs = tl.arange(0, HD2)
    even = h2_offs * 2
    odd = even + 1

    # Load k_raw (G, HD//2) even & odd and v_raw (G, HD)
    k_base = KV_ptr + bt * s_kv_bt + g_offs[:, None] * s_kv_g
    v_base = KV_ptr + bt * s_kv_bt + (G + g_offs[:, None]) * s_kv_g
    ke = tl.load(k_base + even[None, :]).to(tl.float32)
    ko = tl.load(k_base + odd[None, :]).to(tl.float32)
    ve = tl.load(v_base + even[None, :]).to(tl.float32)
    vo = tl.load(v_base + odd[None, :]).to(tl.float32)

    if HAS_SG:
        slot = tl.load(SLOT_ptr + bt)
        if slot >= 0:
            sg_k_base = SG_ptr + slot * s_sg_k + g_offs[:, None] * s_sg_g
            sg_v_base = SG_ptr + slot * s_sg_k + (G + g_offs[:, None]) * s_sg_g
            ke = ke + tl.load(sg_k_base + even[None, :]).to(tl.float32)
            ko = ko + tl.load(sg_k_base + odd[None, :]).to(tl.float32)
            ve = ve + tl.load(sg_v_base + even[None, :]).to(tl.float32)
            vo = vo + tl.load(sg_v_base + odd[None, :]).to(tl.float32)

    if HAS_QK:
        ss = tl.sum(ke * ke + ko * ko, axis=1)
        rstd = tl.rsqrt(ss * (1.0 / HD) + 1e-6)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + bt * G + g_offs, rstd)
        gke = tl.load(GK_ptr + even).to(tl.float32)
        gko = tl.load(GK_ptr + odd).to(tl.float32)
        ke = ke * rstd[:, None] * gke[None, :]
        ko = ko * rstd[:, None] * gko[None, :]

    cis_base = CIS_ptr + t * s_cis_t
    cos = tl.load(cis_base + even).to(tl.float32)
    sin = tl.load(cis_base + odd).to(tl.float32)
    kre = ke * cos[None, :] - ko * sin[None, :]
    kro = ke * sin[None, :] + ko * cos[None, :]

    if HAS_VRES:
        lam = tl.load(VLAM_ptr + g_offs).to(tl.float32)[:, None]
        v0_base = V0_ptr + b * s_v0_b + g_offs[:, None] * s_v0_g + t * s_v0_t
        v0e = tl.load(v0_base + even[None, :]).to(tl.float32)
        v0o = tl.load(v0_base + odd[None, :]).to(tl.float32)
        ve = ve + lam * (v0e - ve)
        vo = vo + lam * (v0o - vo)

    out_base = OUT_ptr + b * s_out_b + g_offs[:, None] * s_out_g + t * s_out_t
    out_ty = OUT_ptr.dtype.element_ty
    tl.store(out_base + even[None, :], kre.to(out_ty))
    tl.store(out_base + odd[None, :], kro.to(out_ty))
    tl.store(out_base + HD + even[None, :], ve.to(out_ty))
    tl.store(out_base + HD + odd[None, :], vo.to(out_ty))


@triton.jit(do_not_specialize=["B", "T", "NUM_CTAS"])
def _kv_pack_bwd_kernel(
    DOUT_ptr, KV_ptr, CIS_ptr, GK_ptr, V0_ptr, VLAM_ptr, SG_ptr, SLOT_ptr, RSTD_ptr,
    DKV_ptr, DGKP_ptr, DV0_ptr, DVLAMP_ptr, DSG_ptr,
    s_do_b, s_do_g, s_do_t,
    s_kv_bt, s_kv_g,
    s_cis_t,
    s_v0_b, s_v0_g, s_v0_t,
    s_sg_k, s_sg_g,
    s_dkv_bt, s_dkv_g,
    s_dv0_b, s_dv0_g, s_dv0_t,
    s_dsg_k, s_dsg_g,
    B, T, NUM_CTAS,
    G: tl.constexpr, HD: tl.constexpr, HD2: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr, HAS_SG: tl.constexpr,
    NEED_KV: tl.constexpr, NEED_GK: tl.constexpr, NEED_V0: tl.constexpr, NEED_VLAM: tl.constexpr, NEED_SG: tl.constexpr,
):
    pid = tl.program_id(0)
    g_offs = tl.arange(0, G)
    h2_offs = tl.arange(0, HD2)
    even = h2_offs * 2
    odd = even + 1
    N = B * T
    inv_hd = 1.0 / HD

    if HAS_QK:
        gke = tl.load(GK_ptr + even).to(tl.float32)
        gko = tl.load(GK_ptr + odd).to(tl.float32)
    if HAS_VRES:
        lam = tl.load(VLAM_ptr + g_offs).to(tl.float32)[:, None]

    dgke_acc = tl.zeros((HD2,), dtype=tl.float32)
    dgko_acc = tl.zeros((HD2,), dtype=tl.float32)
    dvlam_acc = tl.zeros((G,), dtype=tl.float32)

    for bt in range(pid, N, NUM_CTAS):
        b = bt // T
        t = bt - b * T
        do_base = DOUT_ptr + b * s_do_b + g_offs[:, None] * s_do_g + t * s_do_t
        dke_r = tl.load(do_base + even[None, :]).to(tl.float32)
        dko_r = tl.load(do_base + odd[None, :]).to(tl.float32)
        dve_f = tl.load(do_base + HD + even[None, :]).to(tl.float32)
        dvo_f = tl.load(do_base + HD + odd[None, :]).to(tl.float32)

        # Inverse RoPE on dk
        cis_base = CIS_ptr + t * s_cis_t
        cos = tl.load(cis_base + even).to(tl.float32)
        sin = tl.load(cis_base + odd).to(tl.float32)
        dke_n = dke_r * cos[None, :] + dko_r * sin[None, :]
        dko_n = -dke_r * sin[None, :] + dko_r * cos[None, :]

        slot = tl.load(SLOT_ptr + bt) if HAS_SG else -1

        if HAS_QK:
            k_base = KV_ptr + bt * s_kv_bt + g_offs[:, None] * s_kv_g
            ke = tl.load(k_base + even[None, :]).to(tl.float32)
            ko = tl.load(k_base + odd[None, :]).to(tl.float32)
            if HAS_SG and slot >= 0:
                sg_k_base = SG_ptr + slot * s_sg_k + g_offs[:, None] * s_sg_g
                ke = ke + tl.load(sg_k_base + even[None, :]).to(tl.float32)
                ko = ko + tl.load(sg_k_base + odd[None, :]).to(tl.float32)
            rstd = tl.load(RSTD_ptr + bt * G + g_offs)
            if NEED_GK:
                dgke_acc = dgke_acc + tl.sum(dke_n * ke * rstd[:, None], axis=0)
                dgko_acc = dgko_acc + tl.sum(dko_n * ko * rstd[:, None], axis=0)
            ye = dke_n * gke[None, :]
            yo = dko_n * gko[None, :]
            dot_yk = tl.sum(ye * ke + yo * ko, axis=1)
            coeff = (dot_yk * rstd * rstd * inv_hd)[:, None]
            dke_raw = rstd[:, None] * (ye - coeff * ke)
            dko_raw = rstd[:, None] * (yo - coeff * ko)
        else:
            dke_raw = dke_n
            dko_raw = dko_n

        if HAS_VRES:
            dve_raw = (1.0 - lam) * dve_f
            dvo_raw = (1.0 - lam) * dvo_f
            if NEED_V0:
                dv0_base = DV0_ptr + b * s_dv0_b + g_offs[:, None] * s_dv0_g + t * s_dv0_t
                dv0_ty = DV0_ptr.dtype.element_ty
                tl.store(dv0_base + even[None, :], (lam * dve_f).to(dv0_ty))
                tl.store(dv0_base + odd[None, :], (lam * dvo_f).to(dv0_ty))
            if NEED_VLAM:
                v_base = KV_ptr + bt * s_kv_bt + (G + g_offs[:, None]) * s_kv_g
                ve = tl.load(v_base + even[None, :]).to(tl.float32)
                vo = tl.load(v_base + odd[None, :]).to(tl.float32)
                if HAS_SG and slot >= 0:
                    sg_v_base = SG_ptr + slot * s_sg_k + (G + g_offs[:, None]) * s_sg_g
                    ve = ve + tl.load(sg_v_base + even[None, :]).to(tl.float32)
                    vo = vo + tl.load(sg_v_base + odd[None, :]).to(tl.float32)
                v0_base = V0_ptr + b * s_v0_b + g_offs[:, None] * s_v0_g + t * s_v0_t
                v0e = tl.load(v0_base + even[None, :]).to(tl.float32)
                v0o = tl.load(v0_base + odd[None, :]).to(tl.float32)
                dvlam_acc = dvlam_acc + tl.sum(dve_f * (v0e - ve) + dvo_f * (v0o - vo), axis=1)
        else:
            dve_raw = dve_f
            dvo_raw = dvo_f

        if NEED_KV:
            dk_base = DKV_ptr + bt * s_dkv_bt + g_offs[:, None] * s_dkv_g
            dv_base = DKV_ptr + bt * s_dkv_bt + (G + g_offs[:, None]) * s_dkv_g
            dkv_ty = DKV_ptr.dtype.element_ty
            tl.store(dk_base + even[None, :], dke_raw.to(dkv_ty))
            tl.store(dk_base + odd[None, :], dko_raw.to(dkv_ty))
            tl.store(dv_base + even[None, :], dve_raw.to(dkv_ty))
            tl.store(dv_base + odd[None, :], dvo_raw.to(dkv_ty))

        if HAS_SG and NEED_SG and slot >= 0:
            dsg_k_base = DSG_ptr + slot * s_dsg_k + g_offs[:, None] * s_dsg_g
            dsg_v_base = DSG_ptr + slot * s_dsg_k + (G + g_offs[:, None]) * s_dsg_g
            dsg_ty = DSG_ptr.dtype.element_ty
            tl.store(dsg_k_base + even[None, :], dke_raw.to(dsg_ty))
            tl.store(dsg_k_base + odd[None, :], dko_raw.to(dsg_ty))
            tl.store(dsg_v_base + even[None, :], dve_raw.to(dsg_ty))
            tl.store(dsg_v_base + odd[None, :], dvo_raw.to(dsg_ty))

    if HAS_QK and NEED_GK:
        tl.store(DGKP_ptr + pid * HD + even, dgke_acc)
        tl.store(DGKP_ptr + pid * HD + odd, dgko_acc)
    if HAS_VRES and NEED_VLAM:
        tl.store(DVLAMP_ptr + pid * G + g_offs, dvlam_acc)


@torch.library.custom_op("slm::kv_rope_vres_pack_fwd", mutates_args=())
def _kv_pack_fwd_op(
    kv_lin: torch.Tensor, cis: torch.Tensor, gk: torch.Tensor,
    v0: torch.Tensor, v_lam: torch.Tensor, sg_dkv: torch.Tensor, slot_map: torch.Tensor,
    G: int, HD: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = kv_lin.shape[0], kv_lin.shape[1]
    dev = kv_lin.device
    dt = kv_lin.dtype
    kv_v = kv_lin.reshape(B * T, 2 * G, HD)
    if kv_v.stride(-1) != 1:
        kv_v = kv_v.contiguous()
    cis_v = cis.reshape(T, HD)
    if not cis_v.is_contiguous():
        cis_v = cis_v.contiguous()
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0
    has_sg = sg_dkv.numel() > 0 and slot_map.numel() > 0

    gk_c = gk.contiguous() if has_qk else kv_v
    if has_vres:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vlam_c = v_lam.contiguous()
        sv0_b, sv0_g, sv0_t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
    else:
        v0_c = kv_v; vlam_c = kv_v
        sv0_b = sv0_g = sv0_t = 0
    if has_sg:
        sg_v = sg_dkv.reshape(-1, 2 * G, HD)
        if sg_v.stride(-1) != 1:
            sg_v = sg_v.contiguous()
        slot_c = slot_map.reshape(-1).contiguous()
        ssg_k, ssg_g = sg_v.stride(0), sg_v.stride(1)
    else:
        sg_v = kv_v; slot_c = kv_v
        ssg_k = ssg_g = 0

    out = torch.empty((B, G, T, 2 * HD), device=dev, dtype=dt)
    rstd = torch.empty((B * T, G), device=dev, dtype=torch.float32) if has_qk else torch.empty((1,), device=dev, dtype=torch.float32)
    N = B * T
    if N == 0:
        return out, rstd

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    nw = 4 if (G * (HD // 2)) >= 128 else 2
    al = ((kv_v.data_ptr() | cis_v.data_ptr() | out.data_ptr()) & 15) == 0
    ssig = (
        _s_sig(kv_v.stride(0)), _s_sig(kv_v.stride(1)), _s_sig(cis_v.stride(0)),
        _s_sig(sv0_b), _s_sig(sv0_g), _s_sig(sv0_t),
        _s_sig(ssg_k), _s_sig(ssg_g),
        _s_sig(out.stride(0)), _s_sig(out.stride(1)), _s_sig(out.stride(2)),
    )
    key = ("kvp_f", dev_idx, dt, cis_v.dtype, gk_c.dtype if has_qk else None,
           v0_c.dtype if has_vres else None, vlam_c.dtype if has_vres else None,
           sg_v.dtype if has_sg else None, slot_c.dtype if has_sg else None,
           al, ssig, G, HD, has_qk, has_vres, has_sg, nw)
    args = (
        kv_v, cis_v, gk_c, v0_c, vlam_c, sg_v, slot_c, out, rstd,
        kv_v.stride(0), kv_v.stride(1),
        cis_v.stride(0),
        sv0_b, sv0_g, sv0_t,
        ssg_k, ssg_g,
        out.stride(0), out.stride(1), out.stride(2),
        B, T,
    )
    _run_ck(
        key, _kv_pack_fwd_kernel, N, 1, 1, stream, args,
        dict(G=G, HD=HD, HD2=HD // 2, HAS_QK=has_qk, HAS_VRES=has_vres, HAS_SG=has_sg, SAVE_RSTD=has_qk, num_warps=nw),
    )
    return out, rstd


@_kv_pack_fwd_op.register_fake
def _(kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, G, HD):
    B, T = kv_lin.shape[0], kv_lin.shape[1]
    has_qk = gk.numel() > 0
    return (
        kv_lin.new_empty((B, G, T, 2 * HD)),
        torch.empty((B * T, G), device=kv_lin.device, dtype=torch.float32) if has_qk else torch.empty((1,), device=kv_lin.device, dtype=torch.float32),
    )


@torch.library.custom_op("slm::kv_rope_vres_pack_bwd", mutates_args=())
def _kv_pack_bwd_op(
    dout: torch.Tensor, kv_lin: torch.Tensor, cis: torch.Tensor, gk: torch.Tensor,
    v0: torch.Tensor, v_lam: torch.Tensor, sg_dkv: torch.Tensor, slot_map: torch.Tensor, rstd: torch.Tensor,
    G: int, HD: int,
    need_kv: bool, need_gk: bool, need_v0: bool, need_vlam: bool, need_sg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = kv_lin.shape[0], kv_lin.shape[1]
    dev = kv_lin.device
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0
    has_sg = sg_dkv.numel() > 0 and slot_map.numel() > 0

    do_c = dout if dout.stride(-1) == 1 else dout.contiguous()
    kv_v = kv_lin.reshape(B * T, 2 * G, HD)
    if kv_v.stride(-1) != 1:
        kv_v = kv_v.contiguous()
    cis_v = cis.reshape(T, HD)
    if not cis_v.is_contiguous():
        cis_v = cis_v.contiguous()
    gk_c = gk.contiguous() if has_qk else kv_v
    if has_vres:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vlam_c = v_lam.contiguous()
        sv0_b, sv0_g, sv0_t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
    else:
        v0_c = kv_v; vlam_c = kv_v
        sv0_b = sv0_g = sv0_t = 0
    if has_sg:
        sg_v = sg_dkv.reshape(-1, 2 * G, HD)
        if sg_v.stride(-1) != 1:
            sg_v = sg_v.contiguous()
        slot_c = slot_map.reshape(-1).contiguous()
        ssg_k, ssg_g = sg_v.stride(0), sg_v.stride(1)
    else:
        sg_v = kv_v; slot_c = kv_v
        ssg_k = ssg_g = 0

    N = B * T
    num_ctas = min(_num_sms(dev) * 4, max(1, (N + 15) // 16))

    dkv = torch.empty((B * T, 2 * G, HD), device=dev, dtype=kv_lin.dtype) if need_kv else kv_v.new_empty(1)
    dgkp = torch.empty((num_ctas, HD), device=dev, dtype=torch.float32) if (has_qk and need_gk) else torch.empty(1, device=dev, dtype=torch.float32)
    dv0 = torch.empty((B, G, T, HD), device=dev, dtype=v0.dtype) if (has_vres and need_v0) else kv_v.new_empty(1)
    dvlamp = torch.empty((num_ctas, G), device=dev, dtype=torch.float32) if (has_vres and need_vlam) else torch.empty(1, device=dev, dtype=torch.float32)
    dsg = torch.zeros((sg_dkv.shape[0], 2 * G, HD), device=dev, dtype=sg_dkv.dtype) if (has_sg and need_sg) else kv_v.new_empty(1)

    if N == 0:
        return (
            dkv.view(kv_lin.shape) if need_kv else dkv,
            torch.zeros_like(gk) if (has_qk and need_gk) else gk.new_empty(1),
            dv0,
            torch.zeros_like(v_lam) if (has_vres and need_vlam) else v_lam.new_empty(1),
            dsg.view(sg_dkv.shape) if (has_sg and need_sg) else dsg,
        )

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    nw = 4 if (G * (HD // 2)) >= 128 else 2
    s_dkv_bt, s_dkv_g = (dkv.stride(0), dkv.stride(1)) if need_kv else (0, 0)
    s_dv0_b, s_dv0_g, s_dv0_t = (dv0.stride(0), dv0.stride(1), dv0.stride(2)) if (has_vres and need_v0) else (0, 0, 0)
    s_dsg_k, s_dsg_g = (dsg.stride(0), dsg.stride(1)) if (has_sg and need_sg) else (0, 0)
    al = ((do_c.data_ptr() | kv_v.data_ptr() | cis_v.data_ptr()) & 15) == 0
    ssig = (
        _s_sig(do_c.stride(0)), _s_sig(do_c.stride(1)), _s_sig(do_c.stride(2)),
        _s_sig(kv_v.stride(0)), _s_sig(kv_v.stride(1)), _s_sig(cis_v.stride(0)),
        _s_sig(sv0_b), _s_sig(sv0_g), _s_sig(sv0_t),
        _s_sig(ssg_k), _s_sig(ssg_g),
        _s_sig(s_dkv_bt), _s_sig(s_dkv_g),
        _s_sig(s_dv0_b), _s_sig(s_dv0_g), _s_sig(s_dv0_t),
        _s_sig(s_dsg_k), _s_sig(s_dsg_g),
    )
    key = (
        "kvp_b", dev_idx, do_c.dtype, kv_v.dtype, cis_v.dtype,
        gk_c.dtype if has_qk else None, v0_c.dtype if has_vres else None,
        vlam_c.dtype if has_vres else None, sg_v.dtype if has_sg else None,
        slot_c.dtype if has_sg else None, al, ssig, G, HD,
        has_qk, has_vres, has_sg, need_kv, need_gk, need_v0, need_vlam, need_sg, nw,
    )
    args = (
        do_c, kv_v, cis_v, gk_c, v0_c, vlam_c, sg_v, slot_c, rstd,
        dkv, dgkp, dv0, dvlamp, dsg,
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        kv_v.stride(0), kv_v.stride(1),
        cis_v.stride(0),
        sv0_b, sv0_g, sv0_t,
        ssg_k, ssg_g,
        s_dkv_bt, s_dkv_g,
        s_dv0_b, s_dv0_g, s_dv0_t,
        s_dsg_k, s_dsg_g,
        B, T, num_ctas,
    )
    _run_ck(
        key, _kv_pack_bwd_kernel, num_ctas, 1, 1, stream, args,
        dict(
            G=G, HD=HD, HD2=HD // 2,
            HAS_QK=has_qk, HAS_VRES=has_vres, HAS_SG=has_sg,
            NEED_KV=need_kv, NEED_GK=(has_qk and need_gk),
            NEED_V0=(has_vres and need_v0), NEED_VLAM=(has_vres and need_vlam),
            NEED_SG=(has_sg and need_sg), num_warps=nw,
        ),
    )
    dgk = dgkp.sum(dim=0).to(gk.dtype) if (has_qk and need_gk) else gk.new_empty(1)
    dvlam = dvlamp.sum(dim=0).to(v_lam.dtype) if (has_vres and need_vlam) else v_lam.new_empty(1)
    return (
        dkv.view(kv_lin.shape) if need_kv else dkv,
        dgk,
        dv0,
        dvlam,
        dsg.view(sg_dkv.shape) if (has_sg and need_sg) else dsg,
    )


@_kv_pack_bwd_op.register_fake
def _(dout, kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, rstd, G, HD,
      need_kv, need_gk, need_v0, need_vlam, need_sg):
    B, T = kv_lin.shape[0], kv_lin.shape[1]
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0
    has_sg = sg_dkv.numel() > 0 and slot_map.numel() > 0
    return (
        torch.empty_like(kv_lin) if need_kv else kv_lin.new_empty(1),
        torch.empty_like(gk) if (has_qk and need_gk) else gk.new_empty(1),
        torch.empty((B, G, T, HD), device=v0.device, dtype=v0.dtype) if (has_vres and need_v0) else kv_lin.new_empty(1),
        torch.empty_like(v_lam) if (has_vres and need_vlam) else v_lam.new_empty(1),
        torch.empty_like(sg_dkv) if (has_sg and need_sg) else kv_lin.new_empty(1),
    )


def _kv_pack_setup(ctx, inputs, output):
    kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, G, HD = inputs
    _, rstd = output
    ctx.ghd = (G, HD)
    ctx.save_for_backward(kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, rstd)


def _kv_pack_autograd(ctx, grad_out, _grad_rstd):
    kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, rstd = ctx.saved_tensors
    G, HD = ctx.ghd
    nkv, ngk, nv0, nvlam, nsg = (
        ctx.needs_input_grad[0], ctx.needs_input_grad[2],
        ctx.needs_input_grad[3], ctx.needs_input_grad[4], ctx.needs_input_grad[5],
    )
    dkv, dgk, dv0, dvlam, dsg = _kv_pack_bwd_op(
        grad_out, kv_lin, cis, gk, v0, v_lam, sg_dkv, slot_map, rstd,
        G, HD, nkv, ngk, nv0, nvlam, nsg,
    )
    return (
        dkv if nkv else None,
        None,
        dgk if (ngk and gk.numel() > 0) else None,
        dv0 if (nv0 and v0.numel() > 0) else None,
        dvlam if (nvlam and v_lam.numel() > 0) else None,
        dsg if (nsg and sg_dkv.numel() > 0) else None,
        None, None, None,
    )


_kv_pack_fwd_op.register_autograd(_kv_pack_autograd, setup_context=_kv_pack_setup)


def can_triton_kv_pack(kv_lin: torch.Tensor, g: int, hd: int) -> bool:
    return (
        kv_lin.is_cuda
        and kv_lin.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and g in (1, 2, 4, 8)
        and hd in (16, 32, 64, 128)
    )


def kv_rope_vres_pack(
    kv_lin: torch.Tensor, cis: torch.Tensor, B, T, g: int, hd: int,
    gk: torch.Tensor | None = None,
    v0: torch.Tensor | None = None, v_lam: torch.Tensor | None = None,
    sg_dkv: torch.Tensor | None = None, b: torch.Tensor | None = None, t: torch.Tensor | None = None,
    slot_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass fused Triton KV pack `(B*T, 2*g*hd) -> (B, g, T, 2*hd)` with optional sparse `sg_dkv` add,
    QK RMSNorm (`gk`), RoPE (`cis`), and ResFormer value residual (`v0`, `v_lam`)."""
    dev = kv_lin.device
    empty = kv_lin.new_empty(0)
    empty_i = torch.empty(0, device=dev, dtype=torch.int32)
    gk_t = empty if gk is None else gk
    use_vres = v0 is not None and v_lam is not None
    v0_t = v0 if use_vres else empty
    vlam_t = v_lam if use_vres else empty
    kv_3d = kv_lin.view(B, T, 2 * g * hd)
    if sg_dkv is not None:
        if slot_map is None:
            assert b is not None and t is not None
            slot_map = torch.full((B * T,), -1, device=dev, dtype=torch.int32)
            slot_map[b * T + t] = torch.arange(sg_dkv.shape[0], device=dev, dtype=torch.int32)
        sg_t = sg_dkv
        sl_t = slot_map.reshape(-1)
        if sl_t.dtype != torch.int32:
            sl_t = sl_t.to(torch.int32)
    else:
        sg_t = empty
        sl_t = empty_i
    out, _ = _kv_pack_fwd_op(kv_3d, cis, gk_t, v0_t, vlam_t, sg_t, sl_t, int(g), int(hd))
    return out


# ==============================================================================
# Fused factored loop[0] KV pack: combines `(kv0_lin + kv_lift) * inv_rms` for
# stopped rows + active-row `kv_act` override + QK-RMSNorm + RoPE + v_res in ONE
# streaming Triton pass (zero 48 MiB `kv_lin` materialization or `index_put` clone).
# ==============================================================================

@triton.jit(do_not_specialize=["B", "T"])
def _kv_pack_factored_fwd_kernel(
    KV0_ptr, LIFT_ptr, IRMS_ptr, ACT_ptr, SLOT_ptr,
    CIS_ptr, GK_ptr, V0_ptr, VLAM_ptr,
    OUT_ptr, RSTD_ptr,
    s_kv0_bt, s_kv0_g,
    s_act_k, s_act_g,
    s_cis_t,
    s_v0_b, s_v0_g, s_v0_t,
    s_out_b, s_out_g, s_out_t,
    B, T,
    G: tl.constexpr, HD: tl.constexpr, HD2: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr, SAVE_RSTD: tl.constexpr,
):
    bt = tl.program_id(0)
    if bt >= B * T:
        return
    b = bt // T
    t = bt - b * T
    g_offs = tl.arange(0, G)
    h2_offs = tl.arange(0, HD2)
    even = h2_offs * 2
    odd = even + 1

    slot = tl.load(SLOT_ptr + bt)
    if slot >= 0:
        ak_base = ACT_ptr + slot * s_act_k + g_offs[:, None] * s_act_g
        av_base = ACT_ptr + slot * s_act_k + (G + g_offs[:, None]) * s_act_g
        ke = tl.load(ak_base + even[None, :]).to(tl.float32)
        ko = tl.load(ak_base + odd[None, :]).to(tl.float32)
        ve = tl.load(av_base + even[None, :]).to(tl.float32)
        vo = tl.load(av_base + odd[None, :]).to(tl.float32)
    else:
        k0_base = KV0_ptr + bt * s_kv0_bt + g_offs[:, None] * s_kv0_g
        v0_base_l = KV0_ptr + bt * s_kv0_bt + (G + g_offs[:, None]) * s_kv0_g
        lk_base = LIFT_ptr + g_offs[:, None] * HD
        lv_base = LIFT_ptr + (G + g_offs[:, None]) * HD
        ir = tl.load(IRMS_ptr + bt).to(tl.float32)
        ke = (tl.load(k0_base + even[None, :]).to(tl.float32) + tl.load(lk_base + even[None, :]).to(tl.float32)) * ir
        ko = (tl.load(k0_base + odd[None, :]).to(tl.float32) + tl.load(lk_base + odd[None, :]).to(tl.float32)) * ir
        ve = (tl.load(v0_base_l + even[None, :]).to(tl.float32) + tl.load(lv_base + even[None, :]).to(tl.float32)) * ir
        vo = (tl.load(v0_base_l + odd[None, :]).to(tl.float32) + tl.load(lv_base + odd[None, :]).to(tl.float32)) * ir

    if HAS_QK:
        ss = tl.sum(ke * ke + ko * ko, axis=1)
        rstd = tl.rsqrt(ss * (1.0 / HD) + 1e-6)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + bt * G + g_offs, rstd)
        gke = tl.load(GK_ptr + even).to(tl.float32)
        gko = tl.load(GK_ptr + odd).to(tl.float32)
        ke = ke * rstd[:, None] * gke[None, :]
        ko = ko * rstd[:, None] * gko[None, :]

    cis_base = CIS_ptr + t * s_cis_t
    cos = tl.load(cis_base + even).to(tl.float32)
    sin = tl.load(cis_base + odd).to(tl.float32)
    kre = ke * cos[None, :] - ko * sin[None, :]
    kro = ke * sin[None, :] + ko * cos[None, :]

    if HAS_VRES:
        lam = tl.load(VLAM_ptr + g_offs).to(tl.float32)[:, None]
        v0_base = V0_ptr + b * s_v0_b + g_offs[:, None] * s_v0_g + t * s_v0_t
        v0e = tl.load(v0_base + even[None, :]).to(tl.float32)
        v0o = tl.load(v0_base + odd[None, :]).to(tl.float32)
        ve = ve + lam * (v0e - ve)
        vo = vo + lam * (v0o - vo)

    out_base = OUT_ptr + b * s_out_b + g_offs[:, None] * s_out_g + t * s_out_t
    out_ty = OUT_ptr.dtype.element_ty
    tl.store(out_base + even[None, :], kre.to(out_ty))
    tl.store(out_base + odd[None, :], kro.to(out_ty))
    tl.store(out_base + HD + even[None, :], ve.to(out_ty))
    tl.store(out_base + HD + odd[None, :], vo.to(out_ty))


@triton.jit(do_not_specialize=["B", "T", "NUM_CTAS"])
def _kv_pack_factored_bwd_kernel(
    DOUT_ptr, KV0_ptr, LIFT_ptr, IRMS_ptr, ACT_ptr, SLOT_ptr,
    CIS_ptr, GK_ptr, V0_ptr, VLAM_ptr, RSTD_ptr,
    DKV0_ptr, DLIFTP_ptr, DIRMS_ptr, DACT_ptr, DGKP_ptr, DV0_ptr, DVLAMP_ptr,
    s_do_b, s_do_g, s_do_t,
    s_kv0_bt, s_kv0_g,
    s_act_k, s_act_g,
    s_cis_t,
    s_v0_b, s_v0_g, s_v0_t,
    s_dkv0_bt, s_dkv0_g,
    s_dact_k, s_dact_g,
    s_dv0_b, s_dv0_g, s_dv0_t,
    B, T, NUM_CTAS,
    G: tl.constexpr, HD: tl.constexpr, HD2: tl.constexpr,
    HAS_QK: tl.constexpr, HAS_VRES: tl.constexpr,
    NEED_KV0: tl.constexpr, NEED_LIFT: tl.constexpr, NEED_IRMS: tl.constexpr,
    NEED_ACT: tl.constexpr, NEED_GK: tl.constexpr, NEED_V0: tl.constexpr, NEED_VLAM: tl.constexpr,
    ACCUM_KV0: tl.constexpr = False,
):
    pid = tl.program_id(0)
    g_offs = tl.arange(0, G)
    h2_offs = tl.arange(0, HD2)
    even = h2_offs * 2
    odd = even + 1
    N = B * T
    inv_hd = 1.0 / HD

    lk_base = LIFT_ptr + g_offs[:, None] * HD
    lv_base = LIFT_ptr + (G + g_offs[:, None]) * HD
    kle = tl.load(lk_base + even[None, :]).to(tl.float32)
    klo = tl.load(lk_base + odd[None, :]).to(tl.float32)
    vle = tl.load(lv_base + even[None, :]).to(tl.float32)
    vlo = tl.load(lv_base + odd[None, :]).to(tl.float32)

    if HAS_QK:
        gke = tl.load(GK_ptr + even).to(tl.float32)
        gko = tl.load(GK_ptr + odd).to(tl.float32)
    if HAS_VRES:
        lam = tl.load(VLAM_ptr + g_offs).to(tl.float32)[:, None]

    dgke_acc = tl.zeros((HD2,), dtype=tl.float32)
    dgko_acc = tl.zeros((HD2,), dtype=tl.float32)
    dvlam_acc = tl.zeros((G,), dtype=tl.float32)
    dl_ke_acc = tl.zeros((G, HD2), dtype=tl.float32)
    dl_ko_acc = tl.zeros((G, HD2), dtype=tl.float32)
    dl_ve_acc = tl.zeros((G, HD2), dtype=tl.float32)
    dl_vo_acc = tl.zeros((G, HD2), dtype=tl.float32)
    dv0_ty = DV0_ptr.dtype.element_ty
    da_ty = DACT_ptr.dtype.element_ty
    dk0_ty = DKV0_ptr.dtype.element_ty
    dirms_ty = DIRMS_ptr.dtype.element_ty
    z_zero_kv0 = tl.zeros((G, HD2), dtype=dk0_ty)
    z_zero_irms = tl.zeros((), dtype=dirms_ty)

    for bt in range(pid, N, NUM_CTAS):
        b = bt // T
        t = bt - b * T
        do_base = DOUT_ptr + b * s_do_b + g_offs[:, None] * s_do_g + t * s_do_t
        dke_r = tl.load(do_base + even[None, :]).to(tl.float32)
        dko_r = tl.load(do_base + odd[None, :]).to(tl.float32)
        dve_f = tl.load(do_base + HD + even[None, :]).to(tl.float32)
        dvo_f = tl.load(do_base + HD + odd[None, :]).to(tl.float32)

        cis_base = CIS_ptr + t * s_cis_t
        cos = tl.load(cis_base + even).to(tl.float32)
        sin = tl.load(cis_base + odd).to(tl.float32)
        dke_n = dke_r * cos[None, :] + dko_r * sin[None, :]
        dko_n = -dke_r * sin[None, :] + dko_r * cos[None, :]

        slot = tl.load(SLOT_ptr + bt)
        if slot >= 0:
            if HAS_QK:
                ak_base = ACT_ptr + slot * s_act_k + g_offs[:, None] * s_act_g
                ke = tl.load(ak_base + even[None, :]).to(tl.float32)
                ko = tl.load(ak_base + odd[None, :]).to(tl.float32)
                rstd = tl.load(RSTD_ptr + bt * G + g_offs)
                if NEED_GK:
                    dgke_acc = dgke_acc + tl.sum(dke_n * ke * rstd[:, None], axis=0)
                    dgko_acc = dgko_acc + tl.sum(dko_n * ko * rstd[:, None], axis=0)
                ye = dke_n * gke[None, :]
                yo = dko_n * gko[None, :]
                dot_yk = tl.sum(ye * ke + yo * ko, axis=1)
                coeff = (dot_yk * rstd * rstd * inv_hd)[:, None]
                dke_raw = rstd[:, None] * (ye - coeff * ke)
                dko_raw = rstd[:, None] * (yo - coeff * ko)
            else:
                dke_raw = dke_n
                dko_raw = dko_n

            if HAS_VRES:
                dve_raw = (1.0 - lam) * dve_f
                dvo_raw = (1.0 - lam) * dvo_f
                if NEED_V0:
                    dv0_base = DV0_ptr + b * s_dv0_b + g_offs[:, None] * s_dv0_g + t * s_dv0_t
                    tl.store(dv0_base + even[None, :], (lam * dve_f).to(dv0_ty))
                    tl.store(dv0_base + odd[None, :], (lam * dvo_f).to(dv0_ty))
                if NEED_VLAM:
                    av_base = ACT_ptr + slot * s_act_k + (G + g_offs[:, None]) * s_act_g
                    ve = tl.load(av_base + even[None, :]).to(tl.float32)
                    vo = tl.load(av_base + odd[None, :]).to(tl.float32)
                    v0_base = V0_ptr + b * s_v0_b + g_offs[:, None] * s_v0_g + t * s_v0_t
                    v0e = tl.load(v0_base + even[None, :]).to(tl.float32)
                    v0o = tl.load(v0_base + odd[None, :]).to(tl.float32)
                    dvlam_acc = dvlam_acc + tl.sum(dve_f * (v0e - ve) + dvo_f * (v0o - vo), axis=1)
            else:
                dve_raw = dve_f
                dvo_raw = dvo_f

            if NEED_ACT:
                dak_base = DACT_ptr + slot * s_dact_k + g_offs[:, None] * s_dact_g
                dav_base = DACT_ptr + slot * s_dact_k + (G + g_offs[:, None]) * s_dact_g
                tl.store(dak_base + even[None, :], dke_raw.to(da_ty))
                tl.store(dak_base + odd[None, :], dko_raw.to(da_ty))
                tl.store(dav_base + even[None, :], dve_raw.to(da_ty))
                tl.store(dav_base + odd[None, :], dvo_raw.to(da_ty))
            if NEED_KV0 and (not ACCUM_KV0):
                dk0_base = DKV0_ptr + bt * s_dkv0_bt + g_offs[:, None] * s_dkv0_g
                dv0_base_o = DKV0_ptr + bt * s_dkv0_bt + (G + g_offs[:, None]) * s_dkv0_g
                tl.store(dk0_base + even[None, :], z_zero_kv0)
                tl.store(dk0_base + odd[None, :], z_zero_kv0)
                tl.store(dv0_base_o + even[None, :], z_zero_kv0)
                tl.store(dv0_base_o + odd[None, :], z_zero_kv0)
            if NEED_IRMS:
                tl.store(DIRMS_ptr + bt, z_zero_irms)
        else:
            ir = tl.load(IRMS_ptr + bt).to(tl.float32)
            k0_base = KV0_ptr + bt * s_kv0_bt + g_offs[:, None] * s_kv0_g
            v0_base_l = KV0_ptr + bt * s_kv0_bt + (G + g_offs[:, None]) * s_kv0_g
            ske = tl.load(k0_base + even[None, :]).to(tl.float32) + kle
            sko = tl.load(k0_base + odd[None, :]).to(tl.float32) + klo
            sve = tl.load(v0_base_l + even[None, :]).to(tl.float32) + vle
            svo = tl.load(v0_base_l + odd[None, :]).to(tl.float32) + vlo

            if HAS_QK:
                ke = ske * ir
                ko = sko * ir
                rstd = tl.load(RSTD_ptr + bt * G + g_offs)
                if NEED_GK:
                    dgke_acc = dgke_acc + tl.sum(dke_n * ke * rstd[:, None], axis=0)
                    dgko_acc = dgko_acc + tl.sum(dko_n * ko * rstd[:, None], axis=0)
                ye = dke_n * gke[None, :]
                yo = dko_n * gko[None, :]
                dot_yk = tl.sum(ye * ke + yo * ko, axis=1)
                coeff = (dot_yk * rstd * rstd * inv_hd)[:, None]
                dke_raw = rstd[:, None] * (ye - coeff * ke)
                dko_raw = rstd[:, None] * (yo - coeff * ko)
            else:
                dke_raw = dke_n
                dko_raw = dko_n

            if HAS_VRES:
                dve_raw = (1.0 - lam) * dve_f
                dvo_raw = (1.0 - lam) * dvo_f
                if NEED_V0:
                    dv0_base = DV0_ptr + b * s_dv0_b + g_offs[:, None] * s_dv0_g + t * s_dv0_t
                    tl.store(dv0_base + even[None, :], (lam * dve_f).to(dv0_ty))
                    tl.store(dv0_base + odd[None, :], (lam * dvo_f).to(dv0_ty))
                if NEED_VLAM:
                    ve = sve * ir
                    vo = svo * ir
                    v0_base = V0_ptr + b * s_v0_b + g_offs[:, None] * s_v0_g + t * s_v0_t
                    v0e = tl.load(v0_base + even[None, :]).to(tl.float32)
                    v0o = tl.load(v0_base + odd[None, :]).to(tl.float32)
                    dvlam_acc = dvlam_acc + tl.sum(dve_f * (v0e - ve) + dvo_f * (v0o - vo), axis=1)
            else:
                dve_raw = dve_f
                dvo_raw = dvo_f

            if NEED_KV0:
                dk0_base = DKV0_ptr + bt * s_dkv0_bt + g_offs[:, None] * s_dkv0_g
                dv0_base_o = DKV0_ptr + bt * s_dkv0_bt + (G + g_offs[:, None]) * s_dkv0_g
                ke_p = (dke_raw * ir).to(dk0_ty)
                ko_p = (dko_raw * ir).to(dk0_ty)
                ve_p = (dve_raw * ir).to(dk0_ty)
                vo_p = (dvo_raw * ir).to(dk0_ty)
                if ACCUM_KV0:
                    ke_p = (tl.load(dk0_base + even[None, :]).to(tl.float32) + ke_p.to(tl.float32)).to(dk0_ty)
                    ko_p = (tl.load(dk0_base + odd[None, :]).to(tl.float32) + ko_p.to(tl.float32)).to(dk0_ty)
                    ve_p = (tl.load(dv0_base_o + even[None, :]).to(tl.float32) + ve_p.to(tl.float32)).to(dk0_ty)
                    vo_p = (tl.load(dv0_base_o + odd[None, :]).to(tl.float32) + vo_p.to(tl.float32)).to(dk0_ty)
                tl.store(dk0_base + even[None, :], ke_p)
                tl.store(dk0_base + odd[None, :], ko_p)
                tl.store(dv0_base_o + even[None, :], ve_p)
                tl.store(dv0_base_o + odd[None, :], vo_p)
            if NEED_LIFT:
                dl_ke_acc = dl_ke_acc + dke_raw * ir
                dl_ko_acc = dl_ko_acc + dko_raw * ir
                dl_ve_acc = dl_ve_acc + dve_raw * ir
                dl_vo_acc = dl_vo_acc + dvo_raw * ir
            if NEED_IRMS:
                dirms_val = tl.sum(dke_raw * ske + dko_raw * sko + dve_raw * sve + dvo_raw * svo)
                tl.store(DIRMS_ptr + bt, dirms_val.to(dirms_ty))

    if HAS_QK and NEED_GK:
        tl.store(DGKP_ptr + pid * HD + even, dgke_acc)
        tl.store(DGKP_ptr + pid * HD + odd, dgko_acc)
    if HAS_VRES and NEED_VLAM:
        tl.store(DVLAMP_ptr + pid * G + g_offs, dvlam_acc)
    if NEED_LIFT:
        lp_k = DLIFTP_ptr + pid * (2 * G * HD) + g_offs[:, None] * HD
        lp_v = DLIFTP_ptr + pid * (2 * G * HD) + (G + g_offs[:, None]) * HD
        tl.store(lp_k + even[None, :], dl_ke_acc)
        tl.store(lp_k + odd[None, :], dl_ko_acc)
        tl.store(lp_v + even[None, :], dl_ve_acc)
        tl.store(lp_v + odd[None, :], dl_vo_acc)


@torch.library.custom_op("slm::kv_pack_factored_fwd", mutates_args=())
def _kv_pack_factored_fwd_op(
    kv0_lin: torch.Tensor, kv_lift: torch.Tensor, inv_rms: torch.Tensor,
    kv_act: torch.Tensor, slot_map: torch.Tensor,
    cis: torch.Tensor, gk: torch.Tensor, v0: torch.Tensor, v_lam: torch.Tensor,
    kv0_token: torch.Tensor, kv0_bid: torch.Tensor,
    G: int, HD: int, bijective_act: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = kv0_lin.shape[0], kv0_lin.shape[1]
    dev = kv0_lin.device
    dt = kv0_lin.dtype
    kv0_v = kv0_lin.reshape(B * T, 2 * G, HD)
    if kv0_v.stride(-1) != 1:
        kv0_v = kv0_v.contiguous()
    lift_c = kv_lift.reshape(2 * G * HD).contiguous()
    irms_c = inv_rms.reshape(B * T).contiguous()
    act_v = kv_act.reshape(-1, 2 * G, HD)
    if act_v.stride(-1) != 1:
        act_v = act_v.contiguous()
    slot_c = slot_map.reshape(B * T).contiguous()
    cis_v = cis.reshape(T, HD)
    if not cis_v.is_contiguous():
        cis_v = cis_v.contiguous()
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0

    gk_c = gk.contiguous() if has_qk else kv0_v
    if has_vres:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vlam_c = v_lam.contiguous()
        sv0_b, sv0_g, sv0_t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
    else:
        v0_c = kv0_v; vlam_c = kv0_v
        sv0_b = sv0_g = sv0_t = 0

    out = torch.empty((B, G, T, 2 * HD), device=dev, dtype=dt)
    rstd = torch.empty((B * T, G), device=dev, dtype=torch.float32) if has_qk else torch.empty((1,), device=dev, dtype=torch.float32)
    N = B * T
    if N == 0:
        return out, rstd

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    nw = 4 if (G * (HD // 2)) >= 128 else 2
    al = ((kv0_v.data_ptr() | lift_c.data_ptr() | act_v.data_ptr() | cis_v.data_ptr() | out.data_ptr()) & 15) == 0
    ssig = (
        _s_sig(kv0_v.stride(0)), _s_sig(kv0_v.stride(1)),
        _s_sig(act_v.stride(0)), _s_sig(act_v.stride(1)),
        _s_sig(cis_v.stride(0)),
        _s_sig(sv0_b), _s_sig(sv0_g), _s_sig(sv0_t),
        _s_sig(out.stride(0)), _s_sig(out.stride(1)), _s_sig(out.stride(2)),
    )
    key = ("kvpf_f", dev_idx, dt, lift_c.dtype, irms_c.dtype, act_v.dtype, slot_c.dtype,
           cis_v.dtype, gk_c.dtype if has_qk else None,
           v0_c.dtype if has_vres else None, vlam_c.dtype if has_vres else None,
           al, ssig, G, HD, has_qk, has_vres, nw)
    args = (
        kv0_v, lift_c, irms_c, act_v, slot_c,
        cis_v, gk_c, v0_c, vlam_c,
        out, rstd,
        kv0_v.stride(0), kv0_v.stride(1),
        act_v.stride(0), act_v.stride(1),
        cis_v.stride(0),
        sv0_b, sv0_g, sv0_t,
        out.stride(0), out.stride(1), out.stride(2),
        B, T,
    )
    _run_ck(
        key, _kv_pack_factored_fwd_kernel, N, 1, 1, stream, args,
        dict(G=G, HD=HD, HD2=HD // 2, HAS_QK=has_qk, HAS_VRES=has_vres, SAVE_RSTD=has_qk, num_warps=nw),
    )
    return out, rstd


@_kv_pack_factored_fwd_op.register_fake
def _(kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, kv0_token, kv0_bid, G, HD, bijective_act):
    B, T = kv0_lin.shape[0], kv0_lin.shape[1]
    has_qk = gk.numel() > 0
    return (
        kv0_lin.new_empty((B, G, T, 2 * HD)),
        torch.empty((B * T, G), device=kv0_lin.device, dtype=torch.float32) if has_qk else torch.empty((1,), device=kv0_lin.device, dtype=torch.float32),
    )


@torch.library.custom_op("slm::kv_pack_factored_bwd", mutates_args=())
def _kv_pack_factored_bwd_op(
    dout: torch.Tensor, kv0_lin: torch.Tensor, kv_lift: torch.Tensor, inv_rms: torch.Tensor,
    kv_act: torch.Tensor, slot_map: torch.Tensor,
    cis: torch.Tensor, gk: torch.Tensor, v0: torch.Tensor, v_lam: torch.Tensor, rstd: torch.Tensor,
    kv0_bid: torch.Tensor,
    G: int, HD: int, bijective_act: bool,
    need_kv0: bool, need_lift: bool, need_irms: bool, need_act: bool,
    need_gk: bool, need_v0: bool, need_vlam: bool, need_kv0_sh: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = kv0_lin.shape[0], kv0_lin.shape[1]
    dev = kv0_lin.device
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0

    do_c = dout if dout.stride(-1) == 1 else dout.contiguous()
    kv0_v = kv0_lin.reshape(B * T, 2 * G, HD)
    if kv0_v.stride(-1) != 1:
        kv0_v = kv0_v.contiguous()
    lift_c = kv_lift.reshape(2 * G * HD).contiguous()
    irms_c = inv_rms.reshape(B * T).contiguous()
    act_v = kv_act.reshape(-1, 2 * G, HD)
    if act_v.stride(-1) != 1:
        act_v = act_v.contiguous()
    slot_c = slot_map.reshape(B * T).contiguous()
    cis_v = cis.reshape(T, HD)
    if not cis_v.is_contiguous():
        cis_v = cis_v.contiguous()
    gk_c = gk.contiguous() if has_qk else kv0_v
    if has_vres:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vlam_c = v_lam.contiguous()
        sv0_b, sv0_g, sv0_t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
    else:
        v0_c = kv0_v; vlam_c = kv0_v
        sv0_b = sv0_g = sv0_t = 0

    N = B * T
    num_ctas = min(_num_sms(dev) * 4, max(1, (N + 15) // 16))
    dtok = kv0_lin.new_zeros(())

    if N == 0:
        return (
            torch.empty(kv0_lin.shape, device=dev, dtype=kv0_lin.dtype) if need_kv0 else kv0_v.new_empty(1),
            torch.zeros_like(kv_lift) if need_lift else kv_lift.new_empty(1),
            torch.empty(inv_rms.shape, device=dev, dtype=inv_rms.dtype) if need_irms else torch.empty(1, device=dev, dtype=inv_rms.dtype),
            torch.zeros_like(kv_act) if need_act else kv0_v.new_empty(1),
            torch.zeros_like(gk) if (has_qk and need_gk) else gk.new_empty(1),
            torch.empty((B, G, T, HD), device=dev, dtype=v0.dtype) if (has_vres and need_v0) else kv0_v.new_empty(1),
            torch.zeros_like(v_lam) if (has_vres and need_vlam) else v_lam.new_empty(1),
            dtok,
        )

    use_shared = bool(need_kv0_sh and kv0_bid.numel() > 0)
    eff_need_kv0 = bool(need_kv0 or use_shared)
    accum_kv0 = False
    if use_shared:
        bid_i = int(kv0_bid.item())
        slot = _KV0_PACK_REG.require(bid_i)
        _KV0_PACK_REG.arm_cleanup(bid_i, _reset_kv0_slot)
        if slot[0] is None:
            dkv0_buf = torch.empty(kv0_lin.shape, device=dev, dtype=kv0_lin.dtype)
            slot[0] = dkv0_buf
            accum_kv0 = False
        else:
            dkv0_buf = slot[0]
            accum_kv0 = True
        dkv0 = dkv0_buf.view(B * T, 2 * G, HD)
    else:
        dkv0 = torch.empty((B * T, 2 * G, HD), device=dev, dtype=kv0_lin.dtype) if need_kv0 else kv0_v.new_empty(1)

    dliftp = torch.empty((num_ctas, 2 * G * HD), device=dev, dtype=torch.float32) if need_lift else torch.empty(1, device=dev, dtype=torch.float32)
    dirms = torch.empty((B * T,), device=dev, dtype=inv_rms.dtype) if need_irms else torch.empty(1, device=dev, dtype=inv_rms.dtype)
    if need_act:
        dact = (
            torch.empty((kv_act.shape[0], 2 * G, HD), device=dev, dtype=kv_act.dtype)
            if bijective_act
            else torch.zeros((kv_act.shape[0], 2 * G, HD), device=dev, dtype=kv_act.dtype)
        )
    else:
        dact = kv0_v.new_empty(1)
    dgkp = torch.empty((num_ctas, HD), device=dev, dtype=torch.float32) if (has_qk and need_gk) else torch.empty(1, device=dev, dtype=torch.float32)
    dv0 = torch.empty((B, G, T, HD), device=dev, dtype=v0.dtype) if (has_vres and need_v0) else kv0_v.new_empty(1)
    dvlamp = torch.empty((num_ctas, G), device=dev, dtype=torch.float32) if (has_vres and need_vlam) else torch.empty(1, device=dev, dtype=torch.float32)

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    nw = 4 if (G * (HD // 2)) >= 128 else 2
    s_dkv0_bt, s_dkv0_g = (dkv0.stride(0), dkv0.stride(1)) if eff_need_kv0 else (0, 0)
    s_dact_k, s_dact_g = (dact.stride(0), dact.stride(1)) if need_act else (0, 0)
    s_dv0_b, s_dv0_g, s_dv0_t = (dv0.stride(0), dv0.stride(1), dv0.stride(2)) if (has_vres and need_v0) else (0, 0, 0)
    al = ((do_c.data_ptr() | kv0_v.data_ptr() | act_v.data_ptr() | cis_v.data_ptr() | (dkv0.data_ptr() if eff_need_kv0 else 0)) & 15) == 0
    ssig = (
        _s_sig(do_c.stride(0)), _s_sig(do_c.stride(1)), _s_sig(do_c.stride(2)),
        _s_sig(kv0_v.stride(0)), _s_sig(kv0_v.stride(1)),
        _s_sig(act_v.stride(0)), _s_sig(act_v.stride(1)),
        _s_sig(cis_v.stride(0)),
        _s_sig(sv0_b), _s_sig(sv0_g), _s_sig(sv0_t),
        _s_sig(s_dkv0_bt), _s_sig(s_dkv0_g),
        _s_sig(s_dact_k), _s_sig(s_dact_g),
        _s_sig(s_dv0_b), _s_sig(s_dv0_g), _s_sig(s_dv0_t),
    )
    key = (
        "kvpf_b", dev_idx, do_c.dtype, kv0_v.dtype, lift_c.dtype, irms_c.dtype, act_v.dtype, slot_c.dtype,
        cis_v.dtype, gk_c.dtype if has_qk else None, v0_c.dtype if has_vres else None,
        vlam_c.dtype if has_vres else None, al, ssig, G, HD,
        has_qk, has_vres, eff_need_kv0, need_lift, need_irms, need_act, need_gk, need_v0, need_vlam, accum_kv0, nw,
    )
    args = (
        do_c, kv0_v, lift_c, irms_c, act_v, slot_c,
        cis_v, gk_c, v0_c, vlam_c, rstd,
        dkv0, dliftp, dirms, dact, dgkp, dv0, dvlamp,
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        kv0_v.stride(0), kv0_v.stride(1),
        act_v.stride(0), act_v.stride(1),
        cis_v.stride(0),
        sv0_b, sv0_g, sv0_t,
        s_dkv0_bt, s_dkv0_g,
        s_dact_k, s_dact_g,
        s_dv0_b, s_dv0_g, s_dv0_t,
        B, T, num_ctas,
    )
    _run_ck(
        key, _kv_pack_factored_bwd_kernel, num_ctas, 1, 1, stream, args,
        dict(
            G=G, HD=HD, HD2=HD // 2,
            HAS_QK=has_qk, HAS_VRES=has_vres,
            NEED_KV0=eff_need_kv0, NEED_LIFT=need_lift, NEED_IRMS=need_irms, NEED_ACT=need_act,
            NEED_GK=(has_qk and need_gk), NEED_V0=(has_vres and need_v0), NEED_VLAM=(has_vres and need_vlam),
            ACCUM_KV0=accum_kv0, num_warps=nw,
        ),
    )
    dlift = dliftp.sum(dim=0).to(kv_lift.dtype).view(kv_lift.shape) if need_lift else kv_lift.new_empty(1)
    dgk = dgkp.sum(dim=0).to(gk.dtype) if (has_qk and need_gk) else gk.new_empty(1)
    dvlam = dvlamp.sum(dim=0).to(v_lam.dtype) if (has_vres and need_vlam) else v_lam.new_empty(1)
    return (
        dkv0.view(kv0_lin.shape) if (need_kv0 and not use_shared) else kv0_v.new_empty(1),
        dlift,
        dirms.view(inv_rms.shape) if need_irms else dirms,
        dact.view(kv_act.shape) if need_act else dact,
        dgk,
        dv0,
        dvlam,
        dtok,
    )


@_kv_pack_factored_bwd_op.register_fake
def _(dout, kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, rstd, kv0_bid,
      G, HD, bijective_act,
      need_kv0, need_lift, need_irms, need_act, need_gk, need_v0, need_vlam, need_kv0_sh):
    B, T = kv0_lin.shape[0], kv0_lin.shape[1]
    has_qk = gk.numel() > 0
    has_vres = v0.numel() > 0 and v_lam.numel() > 0
    return (
        torch.empty_like(kv0_lin) if (need_kv0 and not need_kv0_sh) else kv0_lin.new_empty(1),
        torch.empty_like(kv_lift) if need_lift else kv_lift.new_empty(1),
        torch.empty_like(inv_rms) if need_irms else inv_rms.new_empty(1),
        torch.empty_like(kv_act) if need_act else kv_act.new_empty(1),
        torch.empty_like(gk) if (has_qk and need_gk) else gk.new_empty(1),
        torch.empty((B, G, T, HD), device=v0.device, dtype=v0.dtype) if (has_vres and need_v0) else kv0_lin.new_empty(1),
        torch.empty_like(v_lam) if (has_vres and need_vlam) else v_lam.new_empty(1),
        kv0_lin.new_empty(()),
    )


def _kv_pack_factored_setup(ctx, inputs, output):
    kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, kv0_token, kv0_bid, G, HD, bijective_act = inputs
    _, rstd = output
    ctx.ghd = (G, HD, bijective_act)
    ctx.save_for_backward(kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, rstd, kv0_bid)


def _kv_pack_factored_autograd(ctx, grad_out, _grad_rstd):
    kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, rstd, kv0_bid = ctx.saved_tensors
    G, HD, bijective_act = ctx.ghd
    nkv0, nlift, nirms, nact, ngk, nv0, nvlam, ntok = (
        ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2],
        ctx.needs_input_grad[3], ctx.needs_input_grad[6], ctx.needs_input_grad[7],
        ctx.needs_input_grad[8], ctx.needs_input_grad[9],
    )
    dkv0, dlift, dirms, dact, dgk, dv0, dvlam, dtok = _kv_pack_factored_bwd_op(
        grad_out, kv0_lin, kv_lift, inv_rms, kv_act, slot_map, cis, gk, v0, v_lam, rstd, kv0_bid,
        G, HD, bijective_act, nkv0, nlift, nirms, nact, ngk, nv0, nvlam, ntok,
    )
    return (
        dkv0 if nkv0 else None,
        dlift if nlift else None,
        dirms if nirms else None,
        dact if nact else None,
        None, None,
        dgk if (ngk and gk.numel() > 0) else None,
        dv0 if (nv0 and v0.numel() > 0) else None,
        dvlam if (nvlam and v_lam.numel() > 0) else None,
        dtok if ntok else None,
        None, None, None, None,
    )


_kv_pack_factored_fwd_op.register_autograd(_kv_pack_factored_autograd, setup_context=_kv_pack_factored_setup)


def kv_rope_vres_pack_factored(
    kv0_lin: torch.Tensor, kv_lift: torch.Tensor, inv_rms: torch.Tensor,
    kv_act: torch.Tensor, b: torch.Tensor, t: torch.Tensor,
    cis: torch.Tensor, B, T, g: int, hd: int,
    gk: torch.Tensor | None = None,
    v0: torch.Tensor | None = None, v_lam: torch.Tensor | None = None,
    slot_map: torch.Tensor | None = None,
    kv0_shared=None,
    bijective_act: bool = False,
) -> torch.Tensor:
    """Single-pass fused Triton factored loop[0] KV pack: computes `(kv0_lin + kv_lift) * inv_rms` for stopped
    rows and substitutes `kv_act` on active rows `(b, t)` directly into QK-RMSNorm + RoPE + v_res -> `(B, g, T, 2*hd)`."""
    dev = kv0_lin.device
    empty = kv0_lin.new_empty(0)
    gk_t = empty if gk is None else gk
    use_vres = v0 is not None and v_lam is not None
    v0_t = v0 if use_vres else empty
    vlam_t = v_lam if use_vres else empty
    kv0_3d = kv0_lin.view(B, T, 2 * g * hd)
    irms_2d = inv_rms.view(B, T)
    if slot_map is None:
        slot_map = torch.full((B * T,), -1, device=dev, dtype=torch.int32)
        slot_map[b * T + t] = torch.arange(kv_act.shape[0], device=dev, dtype=torch.int32)
    sl_t = slot_map.reshape(-1)
    if sl_t.dtype != torch.int32:
        sl_t = sl_t.to(torch.int32)
    if kv0_shared is not None:
        kv0_token, kv0_bid = kv0_shared
        kv0_in = kv0_3d.detach()
    else:
        kv0_token = kv0_lin.new_empty(())
        kv0_bid = torch.empty(0, dtype=torch.int64, device="cpu")
        kv0_in = kv0_3d
    out, _ = _kv_pack_factored_fwd_op(
        kv0_in, kv_lift, irms_2d, kv_act, sl_t, cis, gk_t, v0_t, vlam_t,
        kv0_token, kv0_bid, int(g), int(hd), bool(bijective_act),
    )
    return out
