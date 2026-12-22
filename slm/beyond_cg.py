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
    from .triton_util import cur_stream, dev_idx, run_ck

    @triton.jit
    def _bag_read_ptr_kernel(
        table_ptr_ptr, comp_ptr_ptr, comp_bf16_ptr, z_idx_ptr, z_val_ptr, own_col_ptr,
        pk_start_ptr, pk_end_ptr, pk_pl_ptr,
        rows_out_ptr, out_ptr,
        k_real_ptr, stride_row,
        H: tl.constexpr, A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """CUDA-Graph-safe dynamic-pointer `F.embedding_bag(..., mode='sum')` read from external `laid_flat`
        plus optional in-graph loaded memory sets (`compact_flat`, `pk_start..pk_end`, zero table copies)."""
        k = tl.program_id(0)
        h = tl.program_id(1)
        k_real = tl.load(k_real_ptr)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < DV
        kh = k * H + h
        if k >= k_real:
            tl.store(out_ptr + kh * DV + offs_d, tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty), mask=d_mask)
            return
        tbl = tl.load(table_ptr_ptr).to(tl.pointer_type(out_ptr.dtype.element_ty))
        own_off = tl.load(own_col_ptr + k).to(tl.int64)
        offs_a = tl.arange(0, A)
        zi = tl.load(z_idx_ptr + kh * A + offs_a).to(tl.int64)
        rows = zi + own_off
        tl.store(rows_out_ptr + kh * A + offs_a, rows)
        zv = tl.load(z_val_ptr + kh * A + offs_a).to(tl.float32)
        vals = tl.load(tbl + rows[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        acc = tl.sum(vals * zv[:, None], axis=0)
        ps = tl.load(pk_start_ptr + k)
        pe = tl.load(pk_end_ptr + k)
        if ps < pe:
            is_bf = tl.load(comp_bf16_ptr)
            c_i64 = tl.load(comp_ptr_ptr)
            if is_bf != 0:
                ctbl_bf = c_i64.to(tl.pointer_type(tl.bfloat16))
                zv_c = zv.to(tl.bfloat16).to(tl.float32)
                for p in range(ps, pe):
                    crows_bf = zi + tl.load(pk_pl_ptr + p)
                    cv_bf = tl.load(ctbl_bf + crows_bf[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
                    acc += tl.sum(cv_bf * zv_c[:, None], axis=0)
            else:
                ctbl_f32 = c_i64.to(tl.pointer_type(tl.float32))
                for p in range(ps, pe):
                    crows_f32 = zi + tl.load(pk_pl_ptr + p)
                    cv_f32 = tl.load(ctbl_f32 + crows_f32[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
                    acc += tl.sum(cv_f32 * zv[:, None], axis=0)
        tl.store(out_ptr + kh * DV + offs_d, acc.to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _bag_dweights_ptr_kernel(
        table_ptr_ptr, comp_ptr_ptr, comp_bf16_ptr, dg_ptr, z_idx_ptr, own_col_ptr,
        pk_start_ptr, pk_end_ptr, pk_pl_ptr,
        d_zv_ptr,
        k_real_ptr, stride_row,
        H: tl.constexpr, A: tl.constexpr, DV: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """CUDA-Graph-safe dynamic-pointer `d_per_sample_weights` directly from external `laid_flat` + optional `compact_flat`."""
        k = tl.program_id(0)
        h = tl.program_id(1)
        k_real = tl.load(k_real_ptr)
        offs_a = tl.arange(0, A)
        kh = k * H + h
        if k >= k_real:
            tl.store(d_zv_ptr + kh * A + offs_a, tl.zeros((A,), dtype=d_zv_ptr.dtype.element_ty))
            return
        tbl = tl.load(table_ptr_ptr).to(tl.pointer_type(dg_ptr.dtype.element_ty))
        own_off = tl.load(own_col_ptr + k).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < DV
        dg = tl.load(dg_ptr + kh * DV + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        zi = tl.load(z_idx_ptr + kh * A + offs_a).to(tl.int64)
        rows = zi + own_off
        vals = tl.load(tbl + rows[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
        dw = tl.sum(vals * dg[None, :], axis=1)
        ps = tl.load(pk_start_ptr + k)
        pe = tl.load(pk_end_ptr + k)
        if ps < pe:
            is_bf = tl.load(comp_bf16_ptr)
            c_i64 = tl.load(comp_ptr_ptr)
            if is_bf != 0:
                ctbl_bf = c_i64.to(tl.pointer_type(tl.bfloat16))
                dg_c = dg.to(tl.bfloat16).to(tl.float32)
                for p in range(ps, pe):
                    crows_bf = zi + tl.load(pk_pl_ptr + p)
                    cv_bf = tl.load(ctbl_bf + crows_bf[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
                    dw += tl.sum(cv_bf * dg_c[None, :], axis=1)
            else:
                ctbl_f32 = c_i64.to(tl.pointer_type(tl.float32))
                for p in range(ps, pe):
                    crows_f32 = zi + tl.load(pk_pl_ptr + p)
                    cv_f32 = tl.load(ctbl_f32 + crows_f32[:, None] * stride_row + offs_d[None, :], mask=d_mask[None, :], other=0.0).to(tl.float32)
                    dw += tl.sum(cv_f32 * dg[None, :], axis=1)
        tl.store(d_zv_ptr + kh * A + offs_a, dw.to(d_zv_ptr.dtype.element_ty))

    def _launch_bag_read_ptr(table_ptr_t, comp_ptr_t, comp_bf16_t, z_idx, z_val, own_col, pk_start, pk_end, pk_pl, rows_out, out, k_real_t, kp: int, H: int, A: int, dv: int):
        bd = max(16, triton.next_power_of_2(dv))
        didx = dev_idx(out.device)
        stream = cur_stream(didx)
        al = ((table_ptr_t.data_ptr() | comp_ptr_t.data_ptr() | comp_bf16_t.data_ptr() | z_idx.data_ptr() | z_val.data_ptr() | own_col.data_ptr() | pk_start.data_ptr() | pk_end.data_ptr() | pk_pl.data_ptr() | rows_out.data_ptr() | out.data_ptr() | k_real_t.data_ptr()) & 15) == 0
        run_ck(
            ("bag_rp2", didx, z_idx.dtype, z_val.dtype, rows_out.dtype, out.dtype, al, H, A, dv, bd),
            _bag_read_ptr_kernel, kp, H, 1, stream,
            (table_ptr_t, comp_ptr_t, comp_bf16_t, z_idx, z_val, own_col, pk_start, pk_end, pk_pl, rows_out, out, k_real_t, dv),
            dict(H=H, A=A, DV=dv, BLOCK_D=bd, num_warps=4),
        )

    def _launch_bag_dweights_ptr(table_ptr_t, comp_ptr_t, comp_bf16_t, dg, z_idx, own_col, pk_start, pk_end, pk_pl, d_zv, k_real_t, kp: int, H: int, A: int, dv: int):
        bd = max(16, triton.next_power_of_2(dv))
        didx = dev_idx(dg.device)
        stream = cur_stream(didx)
        al = ((table_ptr_t.data_ptr() | comp_ptr_t.data_ptr() | comp_bf16_t.data_ptr() | dg.data_ptr() | z_idx.data_ptr() | own_col.data_ptr() | pk_start.data_ptr() | pk_end.data_ptr() | pk_pl.data_ptr() | d_zv.data_ptr() | k_real_t.data_ptr()) & 15) == 0
        run_ck(
            ("bag_dwp2", didx, dg.dtype, z_idx.dtype, d_zv.dtype, al, H, A, dv, bd),
            _bag_dweights_ptr_kernel, kp, H, 1, stream,
            (table_ptr_t, comp_ptr_t, comp_bf16_t, dg, z_idx, own_col, pk_start, pk_end, pk_pl, d_zv, k_real_t, dv),
            dict(H=H, A=A, DV=dv, BLOCK_D=bd, num_warps=4),
        )

    @triton.jit
    def _sdot_h2_fwd(
        qi_ptr, qv_ptr, wi_ptr, wv_ptr, wg_ptr, out_ptr,
        C: tl.constexpr, A: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        """Scalar-broadcast unrolled key match over A queries (zero 3D (BLOCK_C, A, A) tensor)."""
        k = tl.program_id(0)
        cb = tl.program_id(1)
        c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        a_offs = tl.arange(0, A)
        w_base = (k * C + c_offs[:, None]) * A + a_offs[None, :]
        wi = tl.load(wi_ptr + w_base)
        wv = tl.load(wv_ptr + w_base).to(tl.float32)
        wg = tl.load(wg_ptr + k * C + c_offs).to(tl.float32)
        acc0 = tl.zeros((BLOCK_C, A), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_C, A), dtype=tl.float32)
        qb0 = qi_ptr + (k * 2) * A
        vb0 = qv_ptr + (k * 2) * A
        qb1 = qi_ptr + (k * 2 + 1) * A
        vb1 = qv_ptr + (k * 2 + 1) * A
        for q in tl.static_range(A):
            k0 = tl.load(qb0 + q)
            v0 = tl.load(vb0 + q).to(tl.float32)
            acc0 = tl.where(wi == k0, acc0 + v0, acc0)
            k1 = tl.load(qb1 + q)
            v1 = tl.load(vb1 + q).to(tl.float32)
            acc1 = tl.where(wi == k1, acc1 + v1, acc1)
        tl.store(out_ptr + (k * 2) * C + c_offs, tl.sum(acc0 * wv, axis=1) * wg)
        tl.store(out_ptr + (k * 2 + 1) * C + c_offs, tl.sum(acc1 * wv, axis=1) * wg)

    @triton.jit
    def _sdot_h2_bwd(
        go_ptr, qi_ptr, qv_ptr, wi_ptr, wv_ptr, wg_ptr, dqv_ptr, dwv_ptr,
        C: tl.constexpr, A: tl.constexpr, BLOCK_C: tl.constexpr, C_PER_CTA: tl.constexpr,
    ):
        """2D grid (K, C // C_PER_CTA): both heads per CTA, direct dwv store (zero dwv atomics/memset),
        masked relaxed scalar atomic_add on dqv only when non-zero (~88% skipped)."""
        k = tl.program_id(0)
        cg = tl.program_id(1)
        a_offs = tl.arange(0, A)
        qb0 = qi_ptr + (k * 2) * A
        vb0 = qv_ptr + (k * 2) * A
        qb1 = qi_ptr + (k * 2 + 1) * A
        vb1 = qv_ptr + (k * 2 + 1) * A
        dqb0 = dqv_ptr + (k * 2) * A
        dqb1 = dqv_ptr + (k * 2 + 1) * A
        c_start = cg * C_PER_CTA
        for c0 in range(c_start, c_start + C_PER_CTA, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C)
            w_base = (k * C + c_offs[:, None]) * A + a_offs[None, :]
            wi = tl.load(wi_ptr + w_base)
            wv = tl.load(wv_ptr + w_base).to(tl.float32)
            wg = tl.load(wg_ptr + k * C + c_offs).to(tl.float32)
            g0 = tl.load(go_ptr + (k * 2) * C + c_offs).to(tl.float32) * wg
            g1 = tl.load(go_ptr + (k * 2 + 1) * C + c_offs).to(tl.float32) * wg
            g0w = g0[:, None] * wv
            g1w = g1[:, None] * wv
            dw = tl.zeros((BLOCK_C, A), dtype=tl.float32)
            for q in tl.static_range(A):
                k0 = tl.load(qb0 + q)
                v0 = tl.load(vb0 + q).to(tl.float32)
                m0 = wi == k0
                dw = tl.where(m0, dw + g0[:, None] * v0, dw)
                s0 = tl.sum(tl.where(m0, g0w, 0.0))
                if s0 != 0.0:
                    tl.atomic_add(dqb0 + q, s0, sem="relaxed")
                k1 = tl.load(qb1 + q)
                v1 = tl.load(vb1 + q).to(tl.float32)
                m1 = wi == k1
                dw = tl.where(m1, dw + g1[:, None] * v1, dw)
                s1 = tl.sum(tl.where(m1, g1w, 0.0))
                if s1 != 0.0:
                    tl.atomic_add(dqb1 + q, s1, sem="relaxed")
            tl.store(dwv_ptr + w_base, dw.to(dwv_ptr.dtype.element_ty))

    @torch.library.custom_op("slm::nearby_sdot_h2", mutates_args=())
    def _nearby_sdot_h2(
        qi: torch.Tensor, qv: torch.Tensor, wi: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
    ) -> torch.Tensor:
        K, H, A = qi.shape
        _, C, _ = wi.shape
        qi, qv, wi, wv, wg = qi.contiguous(), qv.contiguous(), wi.contiguous(), wv.contiguous(), wg.contiguous()
        out = torch.empty((K, H, C), dtype=torch.float32, device=qi.device)
        if K > 0:
            bc = 16 if (C % 16 == 0) else 8
            didx = dev_idx(qi.device)
            al = ((qi.data_ptr() | qv.data_ptr() | wi.data_ptr() | wv.data_ptr() | wg.data_ptr() | out.data_ptr()) & 15) == 0
            run_ck(
                ("sdot_f", didx, qi.dtype, qv.dtype, wi.dtype, wv.dtype, wg.dtype, al, C, A, bc),
                _sdot_h2_fwd, K, C // bc, 1, cur_stream(didx),
                (qi, qv, wi, wv, wg, out), dict(C=C, A=A, BLOCK_C=bc, num_warps=4),
            )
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
        dqv = torch.zeros((K, H, A), dtype=torch.float32, device=qi.device)
        dwv = torch.empty((K, C, A), dtype=wv.dtype, device=qi.device)
        if K > 0:
            bc = 16 if (C % 16 == 0) else 8
            cpc = 64 if (C % 64 == 0) else (32 if (C % 32 == 0) else bc)
            didx = dev_idx(qi.device)
            al = ((go.data_ptr() | qi.data_ptr() | qv.data_ptr() | wi.data_ptr() | wv.data_ptr() | wg.data_ptr() | dqv.data_ptr() | dwv.data_ptr()) & 15) == 0
            run_ck(
                ("sdot_b", didx, go.dtype, qi.dtype, qv.dtype, wi.dtype, wv.dtype, wg.dtype, al, C, A, bc, cpc),
                _sdot_h2_bwd, K, C // cpc, 1, cur_stream(didx),
                (go, qi, qv, wi, wv, wg, dqv, dwv), dict(C=C, A=A, BLOCK_C=bc, C_PER_CTA=cpc, num_warps=4),
            )
        return dqv.to(qv.dtype), dwv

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


BUCKETS = (15, 31, 63, 127)
BUCKET_E = {15: 64, 31: 128, 63: 256, 127: 512}
K_MAX = max(BUCKETS) + 1  # +1 dummy sink row at index K_b -> kp in (16, 32, 64, 128), 16-aligned for Blackwell cuBLASLt
E_MAX = max(BUCKET_E.values())
P_MAX = 512  # max (k, set) loaded-set pairs handled directly in-graph by `_bag_*_ptr_kernel`


def _load_pk_into_sb(sb, K: int, keys: int, has_pk: bool, pk, pl_col_flat, comp_c):
    if not has_pk:
        sb["pk_start"][:K].zero_()
        sb["pk_end"][:K].zero_()
        return
    P = len(pk)
    order = pk.argsort(stable=True)
    pk_s = pk.index_select(0, order)
    pl_s = pl_col_flat.index_select(0, order)
    bnds = torch.searchsorted(pk_s, sb["arange_kp"][:K + 1]).to(torch.int32)
    sb["pk_start"][:K].copy_(bnds[:-1])
    sb["pk_end"][:K].copy_(bnds[1:])
    sb["pk_pl_col"][:P].copy_(pl_s.to(torch.int64))
    sb["comp_ptr"].fill_(comp_c.data_ptr())
    sb["comp_is_bf16"].fill_(1 if comp_c.dtype == torch.bfloat16 else 0)


def _bag_dweights(grad: torch.Tensor, table: torch.Tensor, rows: torch.Tensor, offs: torch.Tensor, o2b: torch.Tensor) -> torch.Tensor:
    """Bit-exact `d_per_sample_weights` for 2D fixed-width `F.embedding_bag(..., mode='sum')` without recomputing forward."""
    return torch.ops.aten._embedding_bag_per_sample_weights_backward(
        grad.contiguous(), table, rows.reshape(-1), offs, o2b, 0, -1,
    ).view_as(rows)


def precompute_on_back(model, thoughts, points, start, last, top, b, t, place, place_cs, fd_all, x_dtype, shared_feeds=None):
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
        bf_back = model._feed_lookup(gf, hf, fd_all, x_dtype, shared_feeds=shared_feeds)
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


def _foreach_add_grouped(dsts, srcs):
    """In-place multi-tensor `dst += src` grouped by matching dtype (collapses ~60 GPU add kernels -> 1)."""
    by_dt = {}
    for d, s in zip(dsts, srcs):
        if s is None:
            continue
        if d.dtype == s.dtype:
            g = by_dt.get(d.dtype)
            if g is None:
                by_dt[d.dtype] = ([d], [s])
            else:
                g[0].append(d); g[1].append(s)
        else:
            d.add_(s)
    for ds, ss in by_dt.values():
        if len(ds) > 1:
            torch._foreach_add_(ds, ss)
        else:
            ds[0].add_(ss[0])


def _foreach_copy_grouped(dsts, srcs):
    """In-place multi-tensor `dst.copy_(src)` grouped by matching dtype (collapses N DtoD copies into 1 kernel/dtype)."""
    by_dt = {}
    for d, s in zip(dsts, srcs):
        if s is None:
            continue
        if d.dtype == s.dtype:
            g = by_dt.get(d.dtype)
            if g is None:
                by_dt[d.dtype] = ([d], [s])
            else:
                g[0].append(d); g[1].append(s)
        else:
            d.copy_(s)
    for ds, ss in by_dt.values():
        if len(ds) > 1:
            torch._foreach_copy_(ds, ss)
        else:
            ds[0].copy_(ss[0])


def _foreach_zero_grouped(tensors):
    """In-place multi-tensor zero grouped by dtype."""
    by_dt = {}
    for t in tensors:
        by_dt.setdefault(t.dtype, []).append(t)
    for ts in by_dt.values():
        if len(ts) > 1:
            torch._foreach_zero_(ts)
        else:
            ts[0].zero_()


def _foreach_clone_grouped(tensors):
    """Clone a list of tensors using one `_foreach_copy_` per dtype instead of N separate kernels."""
    outs = [torch.empty_like(t) for t in tensors]
    by_dt = {}
    for o, t in zip(outs, tensors):
        g = by_dt.get(t.dtype)
        if g is None:
            by_dt[t.dtype] = ([o], [t])
        else:
            g[0].append(o); g[1].append(t)
    for os_, ts in by_dt.values():
        if len(os_) > 1:
            torch._foreach_copy_(os_, ts)
        else:
            os_[0].copy_(ts[0])
    return tuple(outs)


USE_FOREACH = True  # collapse per-param/per-state copy/add/zero launches inside BeyondCGPool


class BeyondCGPool:
    """Shared-pool bucketed split CUDA Graphs for `SLM.beyond()` (`K in {16, 32, 64, 128}`) and story `_rows_tail`."""

    def __init__(self, model, compile_inner: bool = True, dynamic_compile: bool = True, deep_mode: bool = False):
        self.m = model
        self.compile_inner = compile_inner
        self.dynamic_compile = dynamic_compile
        self.deep_mode = bool(deep_mode)
        self.pool = torch.cuda.graph_pool_handle()
        self.buckets = {}
        self.shared_bufs = None
        self.buf_sig = None
        self.a_params = None
        self.b_params = None
        self.all_params = None
        self.param_ptrs = None
        self.model_param_sig = None
        self.training_sig = None
        self.d_params = None
        self.a_pidx = None
        self.b_pidx = None
        self._compiled_a = None
        self._compiled_b = None
        self._bag_meta = {}
        self.seg_counter = 0
        self.active_seg_id = -1
        self.gen = 0
        self._capture_stream = None

    def get_bag_meta(self, n_bags: int, A: int, idt, dev):
        key = (n_bags, A, idt, dev)
        val = self._bag_meta.get(key)
        if val is None:
            offs = torch.arange(0, n_bags * A, A, device=dev, dtype=idt)
            o2b = torch.arange(n_bags, device=dev, dtype=idt).repeat_interleave(A)
            val = (offs, o2b)
            if len(self._bag_meta) < 64:
                self._bag_meta[key] = val
        return val

    @staticmethod
    def pick_bucket(K: int, E: int):
        for kb in BUCKETS:
            if K <= kb and E <= BUCKET_E[kb]:
                return kb
        return None

    def _cur_param_sig(self):
        return tuple((id(p), p.data_ptr(), p.device, p.dtype, p.requires_grad) for p in self.m.parameters())

    def _check_params_valid(self):
        if self.all_params is not None:
            if (self.training_sig != self.m.training
                    or self._cur_param_sig() != self.model_param_sig
                    or tuple(p.data_ptr() for p in self.all_params) != self.param_ptrs):
                self.reset()

    def reset(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.gen += 1
        self.buckets.clear()
        self.pool = torch.cuda.graph_pool_handle()
        self.shared_bufs = None
        self.buf_sig = None
        self.all_params = self.a_params = self.b_params = self.param_ptrs = self.d_params = None
        self.model_param_sig = self.training_sig = None
        self._compiled_a = self._compiled_b = None
        self.active_seg_id = -1

    def _part_a(self, xk, sk, phk, on, lift, ck, sees, wi, wj, ww, tlim, bounds, wj32, ww32, weigh, err, widx, wval, xak, v0k, *rest):
        from .memory import nearby_rows_scatter_heads
        m = self.m
        n_kv = len(m.loop) - (1 if m._mid_mlp_idx() >= 0 else 0)
        wins = list(rest[:n_kv])
        midk = list(rest[n_kv:]) if len(rest) > n_kv else None
        hnk = m.norm(xk)
        xk_in = xk if xak is None else xk + xak
        xk_in = xk_in + torch.where(on[:, None], m._mhc_read_2d(hnk, sk), 0).to(xk.dtype)
        xk_in = xk_in + torch.where(on[:, None], m._ares_read_2d(hnk, phk, None), 0).to(xk.dtype)
        sg_msg = m._sg_msg(hnk, xk_in, xk, lift, on[:, None]) if m.c.loop_split_gates else None
        out_b = m._rows_blocks(xk_in, lift, ck, wins, sees, wi, wj, ww, on, v0k, midk, r_meta=(tlim, bounds, wj32, ww32), sg_msg=sg_msg)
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
            tlim=torch.zeros((K_MAX,), dtype=torch.int32, device=dev),
            bounds=torch.zeros((K_MAX + 1,), dtype=torch.int32, device=dev),
            wj32=torch.zeros((E_MAX,), dtype=torch.int32, device=dev),
            ww32=torch.zeros((E_MAX,), dtype=torch.int32, device=dev),
            arange_kp=torch.arange(K_MAX + 1, dtype=torch.long, device=dev),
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
            arange_e=torch.arange(E_MAX, dtype=torch.long, device=dev),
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
        tlim_s, bounds_s = sb["tlim"][:kp], sb["bounds"][:kp + 1]
        wj32_s, ww32_s = sb["wj32"][:eb], sb["ww32"][:eb]
        weigh_s, err_l, widx_s, wval_l = sb["weigh"][:kp], leaf(sb["err"][:kp]), sb["widx"][:kp], leaf(sb["wval"][:kp])
        xak_l = leaf(sb["xak"][:kp])
        v0k_buf = torch.zeros((1, g_h, kp, hd_h), dtype=vdt, device=dev)
        dv0k_buf = torch.zeros_like(v0k_buf)
        v0k_l = leaf(v0k_buf)
        wins_l = [leaf(w_[:kp]) for w_ in sb["wins"]]

        wi_s.fill_(kb)
        wj_s.fill_(kb)
        ww_s.copy_(torch.arange(eb, device=dev))
        tlim_s.zero_()
        bounds_s.zero_()
        wj32_s.zero_()
        ww32_s.zero_()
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
                oa = self._part_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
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
            self.model_param_sig = self._cur_param_sig()
            self.training_sig = self.m.training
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
                for td in (xk_l, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, weigh_s, err_l, widx_s, wval_l, xk_bl):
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
                    oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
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
        with torch.cuda.graph(ga_fwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
            with ac():
                oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, weigh_s, err_l, widx_s, wval_l, xak_l, v0k_l, *wins_l, *midk_l)
            with torch.no_grad():
                sb["y"][:kp].copy_(oa[0]); sb["h_m"][:kp].copy_(oa[1])
                sb["z_idx"][:kp].copy_(oa[2]); sb["z_val"][:kp].copy_(oa[3])
                sb["nb"][:kp].copy_(oa[4]); sb["hnk"][:kp].copy_(oa[5]); sb["xk_in"][:kp].copy_(oa[6])
                for i in range(n_mid):
                    sb["midk_out"][i][:kp].copy_(oa[7 + i])
        with torch.cuda.graph(gb_fwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
            with ac():
                ob = fn_b(xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, nb_l, hnk_l, xkin_l)
            with torch.no_grad():
                sb["new"][:kp].copy_(ob[0]); sb["hk"][:kp].copy_(ob[1]); sb["sk_stop"][:kp].copy_(ob[2])
                sb["counts"].copy_(ob[3]); sb["counts_sum"].add_(ob[3])
                sb["sk_out"][:kp].copy_(ob[4]); sb["phk_out"][:kp].copy_(ob[5]); sb["xn"][:kp].copy_(ob[6])
        with torch.cuda.graph(gb_bwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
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
                if USE_FOREACH:
                    _foreach_add_grouped([self.d_params[pi] for pi in self.b_pidx], gb[p:p + len(self.b_pidx)])
                else:
                    for pi in self.b_pidx:
                        if gb[p] is not None: self.d_params[pi].add_(gb[p])
                        p += 1
        del ob, gb
        with torch.cuda.graph(ga_bwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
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
                if USE_FOREACH:
                    _foreach_add_grouped([self.d_params[pi] for pi in self.a_pidx], ga[p:p + len(self.a_pidx)])
                else:
                    for pi in self.a_pidx:
                        if ga[p] is not None: self.d_params[pi].add_(ga[p])
                        p += 1
        # Release all autograd refs so other buckets reuse the exact same pool pages!
        del oa, ga

        bkt = dict(kb=kb, kp=kp, eb=eb, ga_fwd=ga_fwd, ga_bwd=ga_bwd, gb_fwd=gb_fwd, gb_bwd=gb_bwd,
                   v0k_buf=v0k_buf, dv0k_buf=dv0k_buf)
        self.buckets[key] = bkt
        return bkt

    def load_invariants(self, bkt, K, lift, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k, wins, gd=None):
        sb = self.shared_bufs
        kp, kb, eb = bkt["kp"], bkt["kb"], bkt["eb"]
        E = len(wi)
        with torch.no_grad():
            if lift is not None:
                sb["lift"].copy_(lift)
            sb["ck"][:K].copy_(ck); sb["ck"][K:kp].zero_()
            sb["sees"][:K].copy_(sees)
            sb["tlim"][:K].copy_(sees[:, 0, 0].sum(-1, dtype=torch.int32).clamp(min=1) - 1)
            if K < kp:
                sb["sees"][K:kp].zero_()
                sb["sees"][K:kp, :, :, 0] = True
                sb["tlim"][K:kp].zero_()
            if E:
                sb["wi"][:E].copy_(wi); sb["wj"][:E].copy_(wj); sb["ww"][:E].copy_(ww)
                sb["bounds"][:K + 1].copy_(torch.searchsorted(wi, sb["arange_kp"][:K + 1]).to(torch.int32))
                if K < kp:
                    sb["bounds"][K + 1:kp + 1].fill_(E)
                sb["wj32"][:E].copy_(wj.to(torch.int32))
                sb["ww32"][:E].copy_(ww.to(torch.int32))
            else:
                sb["bounds"][:kp + 1].zero_()
            if E < eb:
                sb["wi"][E:eb].fill_(kb); sb["wj"][E:eb].fill_(kb)
                sb["ww"][E:eb].copy_(sb["arange_e"][:eb - E])
            sb["weigh"][:K].copy_(weigh); sb["weigh"][K:kp].zero_()
            sb["err"][:K].copy_(err); sb["err"][K:kp].zero_()
            sb["widx"][:K].copy_(widx); sb["widx"][K:kp].zero_()
            sb["wval"][:K].copy_(wval); sb["wval"][K:kp].zero_()
            sb["xak"][:K].copy_(xak); sb["xak"][K:kp].zero_()
            bkt["v0k_buf"][:, :, :K].copy_(v0k); bkt["v0k_buf"][:, :, K:].zero_()
            for i, w in enumerate(wins):
                if w is not None:
                    sb["wins"][i][:K].copy_(w)
                sb["wins"][i][K:kp].zero_()
            if gd is not None:
                sb["gd"][:K].copy_(gd)
                if K < kp:
                    sb["gd"][K:kp].zero_()
            else:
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
                pk, pl, bag_bid, sets_bag_bid,
                xk, sk, phk, back_all, lift, err, wval, xak, v0k, compact_flat, bag_tok, sets_bag_tok, *wins_mid_params):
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
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            st_nxt = [sb["xn"][:K], sb["sk_out"][:K], sb["phk_out"][:K], *(m[:K] for m in sb["midk_out"])]
            for s in range(S):
                ck_s = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk)]
                if USE_FOREACH:
                    torch._foreach_copy_(ck_s, st_cur)
                else:
                    for d_, s_ in zip(ck_s, st_cur):
                        d_.copy_(s_)
                sb["on"][:K].copy_(on_all[s])
                sb["back"][:K].copy_(back_all[s])

                ga_fwd.replay()

                zi = sb["z_idx"][:K]
                zv = sb["z_val"][:K]
                ckpt_zv[s].copy_(zv)
                zi_i = zi if zi.dtype == idt else zi.to(idt)
                torch.add(zi_i, own_col, out=ckpt_rows[s].view(K, H, A))
                rows_s = ckpt_rows[s]
                gm = F.embedding_bag(rows_s, laid_flat, per_sample_weights=zv.flatten(0, 1).to(laid_flat.dtype), mode="sum").view(K, H, dv)
                if has_pk:
                    s_rows = (zi_i[pk] + pl_col).flatten(0, 1)
                    ge = F.embedding_bag(s_rows, compact_flat, per_sample_weights=zv[pk].flatten(0, 1).to(cdt), mode="sum").view(len(pk), H, dv)
                    gm = gm.index_add(0, pk, ge.to(gm.dtype))
                ckpt_got[s].copy_(gm)
                sb["got_mem"][:K].copy_(gm)

                gb_fwd.replay()

                if USE_FOREACH:
                    torch._foreach_copy_(
                        [xks_out[s], hs_out[s], *st_cur],
                        [sb["new"][:K], sb["hk"][:K], *st_nxt],
                    )
                    stops_out[s].copy_(sb["sk_stop"][:K])
                else:
                    xks_out[s].copy_(sb["new"][:K])
                    hs_out[s].copy_(sb["hk"][:K])
                    stops_out[s].copy_(sb["sk_stop"][:K])
                    for d_, s_ in zip(st_cur, st_nxt):
                        d_.copy_(s_)

            xk_final = sb["xk"][:K].clone()
            sk_final = sb["sk"][:K].clone()
            phk_final = sb["phk"][:K].clone()
            midk_final = tuple(sb["midk"][i][:K].clone() for i in range(n_mid))
            counts_sum = sb["counts_sum"].clone()

        ctx.pool_obj = pool_obj; ctx.bkt = bkt; ctx.K = K; ctx.S = S; ctx.gen = pool_obj.gen
        ctx.keys = keys; ctx.dv = dv; ctx.n_loop = n_loop; ctx.n_kv = n_kv; ctx.n_mid = n_mid
        ctx.seg_id = seg_id; ctx.bag_bid = bag_bid; ctx.sets_bag_bid = sets_bag_bid; ctx.has_pk = has_pk
        ctx.compact_req_grad = bool(has_pk and compact_flat.requires_grad)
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
        if ctx.gen != pool_obj.gen:
            raise RuntimeError(f"Stale BeyondCGPool context in backward (ctx.gen={ctx.gen} != pool.gen={pool_obj.gen})")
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
        offs_laid, o2b_laid = pool_obj.get_bag_meta(K * H, A, idt, dev)
        use_uni = (bkt["g_bwd"] is not None) and ((not ctx.has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
        if ctx.has_pk:
            P = len(pk)
            cdt = compact_flat.dtype
            if not use_uni:
                offs_pk, o2b_pk = pool_obj.get_bag_meta(P * H, A, idt, dev)
                set_rows_all = torch.empty((S, P * H, A), dtype=idt, device=dev)
                set_zv_all = torch.empty((S, P * H, A), dtype=cdt, device=dev)
                set_dg_all = torch.empty((S, P * H, dv), dtype=cdt, device=dev)

        with torch.no_grad():
            z_list = [sb["d_lift"], sb["d_err"][:kp], sb["d_wval"][:kp], sb["d_xak"][:kp], bkt["dv0k_buf"],
                      *(dw[:kp] for dw in sb["d_wins"]), *pool_obj.d_params]
            if K < kp:
                z_list += [sb["g_new"][K:kp], sb["g_hk"][K:kp], sb["g_stop"][K:kp],
                           sb["g_sk_out"][K:kp], sb["g_phk_out"][K:kp], sb["g_xn"][K:kp],
                           sb["d_z_val"][K:kp], *(gm_[K:kp] for gm_ in sb["g_midk_out"])]
            if USE_FOREACH:
                _foreach_zero_grouped(z_list)
            else:
                for t_ in z_list:
                    t_.zero_()
            sb["g_counts"].copy_(g_counts) if g_counts is not None else sb["g_counts"].zero_()

            sb["d_xk"][:K].copy_(g_xk_fin) if g_xk_fin is not None else sb["d_xk"][:K].zero_()
            sb["d_sk"][:K].copy_(g_sk_fin) if g_sk_fin is not None else sb["d_sk"][:K].zero_()
            sb["d_phk"][:K].copy_(g_phk_fin) if g_phk_fin is not None else sb["d_phk"][:K].zero_()
            for i in range(n_mid):
                if g_midk_fin[i] is not None: sb["d_midk"][i][:K].copy_(g_midk_fin[i])
                else: sb["d_midk"][i][:K].zero_()

            g_back_all = torch.empty_like(back_all)
            d_got_all = torch.empty((S, K * H, dv), dtype=laid_flat.dtype, device=dev)
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if ctx.has_pk else None
            g_out_dst = [sb["g_xn"][:K], sb["g_sk_out"][:K], sb["g_phk_out"][:K], *(g[:K] for g in sb["g_midk_out"])]
            d_st_src = [sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K], *(d[:K] for d in sb["d_midk"])]
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            if use_uni:
                g_bwd = bkt["g_bwd"]
                cur_s = torch.cuda.current_stream(dev)
                sb["laid_ptr"].fill_(laid_c.data_ptr())
                sb["k_real"].fill_(K)
                sb["own_col"][:K].copy_(own.to(torch.int64) * ctx.keys)
                _load_pk_into_sb(sb, K, ctx.keys, ctx.has_pk, pk, pl_col.reshape(-1) if ctx.has_pk else None, comp_c)
                for s in range(S - 1, -1, -1):
                    cp_d = [g_back_all[s], *g_out_dst, *st_cur, sb["back"][:K], sb["got_mem"][:K], sb["on"][:K]]
                    cp_s = [sb["d_xk"][:K], *d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), back_all[s], ckpt_got[s], on_all[s]]
                    if g_xks is not None:
                        cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                    else:
                        sb["g_new"][:K].zero_()
                    if g_hs is not None:
                        cp_d.append(sb["g_hk"][:K]); cp_s.append(g_hs[s])
                    else:
                        sb["g_hk"][:K].zero_()
                    if g_stops is not None:
                        cp_d.append(sb["g_stop"][:K]); cp_s.append(g_stops[s])
                    else:
                        sb["g_stop"][:K].zero_()
                    _foreach_copy_grouped(cp_d, cp_s)

                    g_bwd.replay()

                    d_got_all[s].copy_(sb["d_got_mem"][:K].reshape(-1, dv))
                laid_c.record_stream(cur_s)
                if comp_c is not None:
                    comp_c.record_stream(cur_s)
                if ctx.has_pk:
                    own_c_i = own.to(idt)[:, None, None] * ctx.keys
                    zi_all = ckpt_rows.view(S, K, H, A) - own_c_i[None]
                    set_rows_all = (zi_all[:, pk] + pl_col[None]).reshape(S, P * H, A)
                    set_zv_all = ckpt_zv[:, pk].reshape(S, P * H, A).to(cdt)
                    set_dg_all = d_got_all.view(S, K, H, dv)[:, pk].reshape(S, P * H, dv).to(cdt)
            else:
                bkt["ensure_split"]()
                ga_fwd, ga_bwd, gb_fwd, gb_bwd = bkt["ga_fwd"], bkt["ga_bwd"], bkt["gb_fwd"], bkt["gb_bwd"]
                for s in range(S - 1, -1, -1):
                    if USE_FOREACH:
                        cp_d = [g_back_all[s], *g_out_dst, *st_cur, sb["back"][:K]]
                        cp_s = [sb["d_xk"][:K], *d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), back_all[s]]
                        if g_xks is not None:
                            cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                        else:
                            sb["g_new"][:K].zero_()
                        if g_hs is not None:
                            cp_d.append(sb["g_hk"][:K]); cp_s.append(g_hs[s])
                        else:
                            sb["g_hk"][:K].zero_()
                        torch._foreach_copy_(cp_d, cp_s)
                        sb["g_stop"][:K].copy_(g_stops[s]) if g_stops is not None else sb["g_stop"][:K].zero_()
                        sb["on"][:K].copy_(on_all[s])
                        sb["got_mem"][:K].copy_(ckpt_got[s])
                    else:
                        g_back_all[s].copy_(sb["d_xk"][:K])
                        for d_, s_ in zip(g_out_dst, d_st_src):
                            d_.copy_(s_)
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
                bid_i = int(ctx.bag_bid.item())
                bucket = smem._SHARED_REG.require(bid_i)
                bucket.append((
                    ckpt_rows.reshape(-1, A),
                    ckpt_zv.reshape(-1, A),
                    d_got_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(bid_i, list.clear)

            d_compact = None
            g_sets_bag_tok = None
            if ctx.has_pk and ctx.sets_bag_bid is not None:
                sbid_i = int(ctx.sets_bag_bid.item())
                sbkt = smem._SHARED_REG.require(sbid_i)
                sbkt.append((
                    set_rows_all.reshape(-1, A),
                    set_zv_all.reshape(-1, A),
                    set_dg_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(sbid_i, list.clear)
                g_sets_bag_tok = compact_flat.new_zeros(())
            elif ctx.has_pk and ctx.compact_req_grad:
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
            g_params = _foreach_clone_grouped(pool_obj.d_params) if USE_FOREACH else tuple(dp.clone() for dp in pool_obj.d_params)
            g_bag_tok = laid_flat.new_zeros(()) if ctx.bag_bid is not None else None

        return (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
            g_xk0, g_sk0, g_phk0, g_back_all, g_lift, g_err, g_wval, g_xak, g_v0k, d_compact, g_bag_tok, g_sets_bag_tok,
            *g_wins, *g_midk0, *g_params,
        )


class _RowsTailCGFn(torch.autograd.Function):
    """Reuses `BeyondCGPool`'s already-captured split CUDA graphs (`ga_fwd/gb_fwd/ga_bwd/gb_bwd`, +0 MB pool VRAM)
    for story `_rows_tail` (`r2 = start_r .. D - 1`, `start_r >= PASS_HIST - 1`) with per-pass `lifts` and batched
    `loop[0]` window KV `kv0_all` (`(S, U, g, 2*hd)`), dynamic GPU stopping (`on_k & ~(stop_cur > cut_k)`),
    zero mid-loop host syncs, and one batched `_SHARED_BUCKETS` entry."""

    @staticmethod
    def forward(ctx, pool_obj, bkt, K, S, back, cut_k, ck, sees, wi, wj, ww, weigh, widx, own, laid_flat, keys, dv,
                pk, pl, bag_bid, sets_bag_bid, gdk,
                xk, hk_prev0, stop_prev0, sk, phk, lifts, kv0_all, err, wval, xak, v0k, compact_flat, bag_tok, sets_bag_tok,
                *wins_rest_mid_params):
        n_loop = len(pool_obj.m.loop)
        n_mid = n_loop - 1
        wins_rest = wins_rest_mid_params[:n_mid]
        midk = wins_rest_mid_params[n_mid:2 * n_mid]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        dev = xk.device
        C2, g_h, hd2 = sb["wins"][0].shape[1:]
        pool_obj.seg_counter += 1
        seg_id = pool_obj.seg_counter
        pool_obj.load_invariants(bkt, K, None, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k,
                                 (None, *wins_rest), gd=gdk)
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
        on_all = torch.empty((S, K), dtype=torch.bool, device=dev)

        ckpt_xk = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        ckpt_sk = torch.empty((S, K, sk.shape[1], sk.shape[2]), dtype=sk.dtype, device=dev)
        ckpt_phk = torch.empty((S, K, phk.shape[1], phk.shape[2]), dtype=phk.dtype, device=dev)
        ckpt_midk = [torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev) for _ in range(n_mid)]
        ckpt_rows = torch.empty((S, K * H, A), dtype=idt, device=dev)
        ckpt_zv = torch.empty((S, K, H, A), dtype=sb["z_val"].dtype, device=dev)
        ckpt_got = torch.empty((S, K, H, dv), dtype=laid_flat.dtype, device=dev)

        with torch.no_grad():
            kp = bkt["kp"]
            sb["counts_sum"].zero_()
            sb["back"][:kp].zero_()
            sb["xk"][:K].copy_(xk)
            sb["sk"][:K].copy_(sk)
            sb["phk"][:K].copy_(phk)
            for i in range(n_mid):
                sb["midk"][i][:K].copy_(midk[i])

            ga_fwd, gb_fwd = bkt["ga_fwd"], bkt["gb_fwd"]
            cdt = compact_flat.dtype if has_pk else laid_flat.dtype
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            st_nxt = [sb["xn"][:K], sb["sk_out"][:K], sb["phk_out"][:K], *(m[:K] for m in sb["midk_out"])]
            on_k = torch.ones((K,), dtype=torch.bool, device=dev)
            hk_prev = hk_prev0.to(xk.dtype)
            stop_prev = stop_prev0.to(torch.float32)

            for s in range(S):
                ck_s = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk)]
                if USE_FOREACH:
                    torch._foreach_copy_(ck_s, st_cur)
                else:
                    for d_, s_ in zip(ck_s, st_cur):
                        d_.copy_(s_)
                on_all[s].copy_(on_k)
                sb["on"][:K].copy_(on_k)
                sb["lift"].copy_(lifts[s])
                sb["wins"][0][:K].copy_(kv0_all[s].index_select(0, back).view(K, C2, g_h, hd2))

                ga_fwd.replay()

                zi = sb["z_idx"][:K]
                zv = sb["z_val"][:K]
                ckpt_zv[s].copy_(zv)
                zi_i = zi if zi.dtype == idt else zi.to(idt)
                torch.add(zi_i, own_col, out=ckpt_rows[s].view(K, H, A))
                rows_s = ckpt_rows[s]
                gm = F.embedding_bag(rows_s, laid_flat, per_sample_weights=zv.flatten(0, 1).to(laid_flat.dtype), mode="sum").view(K, H, dv)
                if has_pk:
                    s_rows = (zi_i[pk] + pl_col).flatten(0, 1)
                    ge = F.embedding_bag(s_rows, compact_flat, per_sample_weights=zv[pk].flatten(0, 1).to(cdt), mode="sum").view(len(pk), H, dv)
                    gm = gm.index_add(0, pk, ge.to(gm.dtype))
                ckpt_got[s].copy_(gm)
                sb["got_mem"][:K].copy_(gm)

                gb_fwd.replay()

                hk_cur = torch.where(on_k[:, None], sb["hk"][:K], hk_prev)
                stop_cur = torch.where(on_k, sb["sk_stop"][:K], stop_prev)
                if USE_FOREACH:
                    torch._foreach_copy_(
                        [xks_out[s], hs_out[s], *st_cur],
                        [sb["new"][:K], hk_cur, *st_nxt],
                    )
                else:
                    xks_out[s].copy_(sb["new"][:K])
                    hs_out[s].copy_(hk_cur)
                    for d_, s_ in zip(st_cur, st_nxt):
                        d_.copy_(s_)
                stops_out[s].copy_(stop_cur)
                hk_prev, stop_prev = hk_cur, stop_cur
                if s < S - 1:
                    on_k = on_k & ~(stop_cur > cut_k)

            counts_sum = sb["counts_sum"].clone()

        ctx.pool_obj = pool_obj; ctx.bkt = bkt; ctx.K = K; ctx.S = S; ctx.gen = pool_obj.gen
        ctx.keys = keys; ctx.dv = dv; ctx.n_loop = n_loop; ctx.n_kv = n_kv; ctx.n_mid = n_mid
        ctx.seg_id = seg_id; ctx.bag_bid = bag_bid; ctx.sets_bag_bid = sets_bag_bid; ctx.has_pk = has_pk
        ctx.has_gd = gdk is not None
        ctx.hk_dt = hk_prev0.dtype; ctx.stop_dt = stop_prev0.dtype
        ctx.save_for_backward(
            on_all, back, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
            laid_flat, ck, sees, wi, wj, ww, weigh, widx,
            lifts, kv0_all, err, wval, xak, v0k,
            *ckpt_midk, *wins_rest,
            *([gdk] if gdk is not None else []),
            *([pk, pl_col, compact_flat] if has_pk else []),
        )
        return hs_out, stops_out, xks_out, on_all, counts_sum

    @staticmethod
    def backward(ctx, g_hs, g_stops, g_xks, g_on_all, g_counts):
        from . import memory as smem
        pool_obj, bkt, K, S = ctx.pool_obj, ctx.bkt, ctx.K, ctx.S
        if ctx.gen != pool_obj.gen:
            raise RuntimeError(f"Stale BeyondCGPool context in _RowsTailCGFn.backward (ctx.gen={ctx.gen} != pool.gen={pool_obj.gen})")
        n_loop, n_mid, dv = ctx.n_loop, ctx.n_mid, ctx.dv
        kp = bkt["kp"]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        C2, g_h, hd2 = sb["wins"][0].shape[1:]
        saved = ctx.saved_tensors
        (on_all, back, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
         laid_flat, ck, sees, wi, wj, ww, weigh, widx,
         lifts, kv0_all, err, wval, xak, v0k) = saved[:22]
        p = 22
        ckpt_midk = saved[p:p + n_mid]; p += n_mid
        wins_rest = saved[p:p + n_mid]; p += n_mid
        gdk = saved[p] if ctx.has_gd else None
        if ctx.has_gd:
            p += 1
        if ctx.has_pk:
            pk, pl_col, compact_flat = saved[p:p + 3]
        else:
            pk = pl_col = compact_flat = None

        if pool_obj.active_seg_id != ctx.seg_id:
            pool_obj.load_invariants(bkt, K, None, ck, sees, wi, wj, ww, weigh, err, widx, wval, xak, v0k,
                                     (None, *wins_rest), gd=gdk)
            pool_obj.active_seg_id = ctx.seg_id

        dev = laid_flat.device
        idt = ckpt_rows.dtype
        A = ckpt_rows.shape[-1]
        offs_laid, o2b_laid = pool_obj.get_bag_meta(K * H, A, idt, dev)
        use_uni = (bkt["g_bwd"] is not None) and ((not ctx.has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
        if ctx.has_pk:
            P = len(pk)
            cdt = compact_flat.dtype
            if not use_uni:
                offs_pk, o2b_pk = pool_obj.get_bag_meta(P * H, A, idt, dev)
                set_rows_all = torch.empty((S, P * H, A), dtype=idt, device=dev)
                set_zv_all = torch.empty((S, P * H, A), dtype=cdt, device=dev)
                set_dg_all = torch.empty((S, P * H, dv), dtype=cdt, device=dev)

        with torch.no_grad():
            z_list = [sb["back"][:kp], sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K],
                      *(d[:K] for d in sb["d_midk"]),
                      sb["d_err"][:kp], sb["d_wval"][:kp], sb["d_xak"][:kp], bkt["dv0k_buf"],
                      *(dw[:kp] for dw in sb["d_wins"][1:]), *pool_obj.d_params]
            if K < kp:
                z_list += [sb["g_new"][K:kp], sb["g_hk"][K:kp], sb["g_stop"][K:kp],
                           sb["g_sk_out"][K:kp], sb["g_phk_out"][K:kp], sb["g_xn"][K:kp],
                           sb["d_z_val"][K:kp], *(gm_[K:kp] for gm_ in sb["g_midk_out"])]
            if USE_FOREACH:
                _foreach_zero_grouped(z_list)
            else:
                for t_ in z_list:
                    t_.zero_()
            sb["g_counts"].copy_(g_counts) if g_counts is not None else sb["g_counts"].zero_()

            carry_hk = torch.zeros((K, sb["xk"].shape[-1]), dtype=sb["xk"].dtype, device=dev)
            carry_stop = torch.zeros((K,), dtype=torch.float32, device=dev)
            g_lifts = torch.empty_like(lifts)
            g_kv0_all = torch.zeros_like(kv0_all)
            d_got_all = torch.empty((S, K * H, dv), dtype=laid_flat.dtype, device=dev)
            ga_fwd, ga_bwd, gb_fwd, gb_bwd = bkt["ga_fwd"], bkt["ga_bwd"], bkt["gb_fwd"], bkt["gb_bwd"]
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if ctx.has_pk else None
            g_out_dst = [sb["g_xn"][:K], sb["g_sk_out"][:K], sb["g_phk_out"][:K], *(g[:K] for g in sb["g_midk_out"])]
            d_st_src = [sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K], *(d[:K] for d in sb["d_midk"])]
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]

            for s in range(S - 1, -1, -1):
                on_s = on_all[s]
                tot_hk = carry_hk if g_hs is None else (g_hs[s] + carry_hk)
                ghk_s = torch.where(on_s[:, None], tot_hk, 0)
                carry_hk = torch.where(on_s[:, None], 0, tot_hk)
                tot_st = carry_stop if g_stops is None else (g_stops[s].to(torch.float32) + carry_stop)
                gst_s = torch.where(on_s, tot_st, 0.0)
                carry_stop = torch.where(on_s, 0.0, tot_st)

                win0_s = kv0_all[s].index_select(0, back).view(K, C2, g_h, hd2)
                if USE_FOREACH:
                    cp_d = [*g_out_dst, *st_cur, sb["g_hk"][:K]]
                    cp_s = [*d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), ghk_s]
                    if g_xks is not None:
                        cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                    else:
                        sb["g_new"][:K].zero_()
                    torch._foreach_copy_(cp_d, cp_s)
                else:
                    for d_, s_ in zip(g_out_dst, d_st_src):
                        d_.copy_(s_)
                    sb["g_new"][:K].copy_(g_xks[s]) if g_xks is not None else sb["g_new"][:K].zero_()
                    sb["g_hk"][:K].copy_(ghk_s)
                    sb["xk"][:K].copy_(ckpt_xk[s])
                    sb["sk"][:K].copy_(ckpt_sk[s])
                    sb["phk"][:K].copy_(ckpt_phk[s])
                    for i in range(n_mid):
                        sb["midk"][i][:K].copy_(ckpt_midk[i][s])
                sb["g_stop"][:K].copy_(gst_s)
                sb["on"][:K].copy_(on_s)
                sb["got_mem"][:K].copy_(ckpt_got[s])
                sb["lift"].copy_(lifts[s])
                sb["wins"][0][:K].copy_(win0_s)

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

                sb["d_lift"].zero_()
                sb["d_wins"][0][:kp].zero_()
                ga_bwd.replay()
                g_lifts[s].copy_(sb["d_lift"])
                g_kv0_all[s].index_add_(0, back, sb["d_wins"][0][:K].reshape(-1, g_h, hd2).to(g_kv0_all.dtype))

            if ctx.bag_bid is not None:
                bid_i = int(ctx.bag_bid.item())
                bucket = smem._SHARED_REG.require(bid_i)
                bucket.append((
                    ckpt_rows.reshape(-1, A),
                    ckpt_zv.reshape(-1, A),
                    d_got_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(bid_i, list.clear)

            d_compact = None
            g_sets_bag_tok = None
            if ctx.has_pk and ctx.sets_bag_bid is not None:
                sbid_i = int(ctx.sets_bag_bid.item())
                sbkt = smem._SHARED_REG.require(sbid_i)
                sbkt.append((
                    set_rows_all.reshape(-1, A),
                    set_zv_all.reshape(-1, A),
                    set_dg_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(sbid_i, list.clear)
                g_sets_bag_tok = compact_flat.new_zeros(())
            elif ctx.has_pk and compact_flat.requires_grad:
                with torch.enable_grad():
                    ctbl = compact_flat.detach().requires_grad_()
                    got_c = F.embedding_bag(set_rows_all.reshape(-1, A), ctbl, per_sample_weights=set_zv_all.reshape(-1, A), mode="sum")
                    d_compact = torch.autograd.grad(got_c, ctbl, set_dg_all.reshape(-1, dv))[0]

            g_xk0 = sb["d_xk"][:K].clone()
            g_sk0 = sb["d_sk"][:K].clone()
            g_phk0 = sb["d_phk"][:K].clone()
            g_midk0 = tuple(sb["d_midk"][i][:K].clone() for i in range(n_mid))
            g_err = sb["d_err"][:K].clone()
            g_wval = sb["d_wval"][:K].clone()
            g_xak = sb["d_xak"][:K].clone()
            g_v0k = bkt["dv0k_buf"][:, :, :K].clone()
            g_wins_rest = tuple(sb["d_wins"][i][:K].clone() for i in range(1, n_loop))
            g_params = _foreach_clone_grouped(pool_obj.d_params) if USE_FOREACH else tuple(dp.clone() for dp in pool_obj.d_params)
            g_bag_tok = laid_flat.new_zeros(()) if ctx.bag_bid is not None else None

        return (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
            g_xk0, carry_hk.to(ctx.hk_dt), carry_stop.to(ctx.stop_dt), g_sk0, g_phk0,
            g_lifts, g_kv0_all, g_err, g_wval, g_xak, g_v0k, d_compact, g_bag_tok, g_sets_bag_tok,
            *g_wins_rest, *g_midk0, *g_params,
        )


def _get_or_capture_bucket(model, kb, xk, sk, phk, midk, lift, ck, weigh, err, widx, wval, v0k, wins, got_dt):
    pool_obj = getattr(model, "_beyond_cg_pool", None)
    if pool_obj is None:
        pool_obj = BeyondCGPool(model, compile_inner=True, dynamic_compile=getattr(model, "_beyond_cg_dynamic", True))
        model._beyond_cg_pool = pool_obj
    ac_enabled = torch.is_autocast_enabled("cuda")
    ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else xk.dtype
    key = (kb, ac_enabled, ac_dtype)
    pool_obj._check_params_valid()
    if key not in pool_obj.buckets:
        with torch.no_grad(), torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
            hm0, _, z0 = model.mem.query_heads(xk[:1][None])
        sample = dict(xk=xk, sk=sk, phk=phk, midk=midk, lift=lift, ck=ck, weigh=weigh, err=err,
                      widx=widx, wval=wval, v0k=v0k, wins=wins, got_dt=got_dt,
                      hm_dt=hm0.dtype, zidx_dt=z0[0].dtype, zval_dt=z0[1].dtype)
        bkt = pool_obj.get_bucket(kb, ac_enabled, ac_dtype, sample)
    else:
        bkt = pool_obj.buckets[key]
    return pool_obj, bkt


def try_rows_tail_cg(model, x, h, stop, active, b, t, start_r, D, tie, cis, seen, sets, near,
                     cut, xa, lanes, v0, mid, records, xs, count, shared, phist, kv_mid=None, unstack=False):
    """Run story `_rows_tail` (`start_r .. D - 1`) via shared `BeyondCGPool` (or `PreLoopBeyondCGPool` for
    `mem_pre_loop=True, near=None`) CUDA graphs when all guards match."""
    from . import fastpaths as _fp
    from .memory import Loaded
    c = model.c
    if c.mem_pre_loop:
        return try_pre_loop_rows_tail_cg(
            model, x, h, stop, active, b, t, start_r, D, tie, cis, seen, sets, near,
            cut, xa, lanes, v0, mid, records, xs, count, shared, phist, kv_mid=kv_mid, unstack=unstack,
        )
    K = len(b)
    S = D - start_r
    if (not getattr(model, "rows_tail_cg", True) or not getattr(model, "beyond_cg", False)
            or not x.is_cuda or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or start_r < model.PASS_HIST - 1 or S <= 0
            or model.mem.slow or model.mem.read_h <= 1 or not c.mem_gate or not c.step_gate
            or lanes is None or phist is None or xa is None or v0 is None or mid is None or near is None
            or shared is None or K == 0 or K > max(BUCKETS)
            or c.loop0_frozen_kv
            or (sets is not None and not isinstance(sets, Loaded))):
        return None
    (B, T, _), n = x.shape, seen.shape[1]
    x_s, cis_s, v0_s, back, wins_rest, sees, wi, wj, ww = model._windows_prep(x, xa, cis, b, t, v0, mid, kv_mid=kv_mid)
    kb = BeyondCGPool.pick_bucket(K, len(wi))
    if kb is None:
        return None
    lifts = model.passes[start_r:D] + tie  # (S, d)
    kv_fn = getattr(model, "quick_win_kv0_batch", None)
    if kv_fn is not None and len(x_s) > 1 and S > 1:
        torch._dynamo.maybe_mark_dynamic(x_s, 0)
        torch._dynamo.maybe_mark_dynamic(lifts, 0)
        kv0_all = kv_fn(x_s, lifts, cis_s, v0_s)
    else:
        kv0_all = model._win_kv0_batch(x_s, lifts, cis_s, v0_s)
    own, pairs, inner = model._rows_ready(b, t, n, sets, near)
    weigh, err, widx, wval = inner
    laid = seen.flatten(0, 1)
    keys_n, dv = laid.shape[-2:]
    laid_flat = laid.detach().reshape(-1, dv)
    has_pk = isinstance(sets, Loaded) and pairs is not None and len(pairs[0]) > 0
    compact_flat = sets.compact.reshape(-1, dv) if has_pk else None
    pk, pl = pairs if has_pk else (None, None)
    xk, hk_prev, stop_prev = x[b, t], h[b, t], stop[b, t]
    ck, xak = cis[t], xa[b, t]
    v0k = v0[b, :, t].transpose(0, 1)[None].contiguous()
    midk = model._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [mm[b, t] for mm in mid]
    sk = model._lanes_pick(lanes, b, t, B, T)[0] if isinstance(lanes, tuple) else lanes[b, t]
    phk = model._phist_pick(phist, b, t, B, T)[0] if isinstance(phist, tuple) else phist[b, t]
    cut_k = cut.expand(K).clone() if cut.ndim == 0 else cut[b, t]
    gdk = None
    if c.gate_drop > 0 and c.step_gate:
        gdk = model._u1_gdrop[b, t, None] if model._u1_gdrop is not None else b.new_zeros((K, 1), dtype=torch.bool)
    win0_sample = wins_rest[0] if wins_rest else kv0_all[0].index_select(0, back).view(K, 2 * c.chunk, kv0_all.shape[2], kv0_all.shape[3])
    pool_obj, bkt = _get_or_capture_bucket(
        model, kb, xk, sk, phk, midk, lifts[0], ck, weigh, err, widx, wval, v0k,
        [win0_sample, *wins_rest], laid_flat.dtype,
    )
    bag_tok, bag_bid = shared
    sets_bag_tok, sets_bag_bid = sets.shared if (has_pk and getattr(sets, "shared", None) is not None) else (None, None)
    compact_arg = compact_flat.detach() if sets_bag_bid is not None else compact_flat
    hs_out, stops_out, xks_out, on_all, counts_sum = _RowsTailCGFn.apply(
        pool_obj, bkt, K, S, back, cut_k, ck, sees, wi, wj, ww, weigh, widx, own, laid_flat, keys_n, dv,
        pk, pl, bag_bid, sets_bag_bid, gdk,
        xk, hk_prev, stop_prev, sk, phk, lifts, kv0_all, err, wval, xak, v0k, compact_arg, bag_tok, sets_bag_tok,
        *wins_rest, *midk, *pool_obj.all_params,
    )
    if model._reads is not None:
        model._reads.append(counts_sum)
    if count is not None:
        count.index_put_((b, t), on_all.sum(0).to(count.dtype), accumulate=True)
    if unstack:
        x_base, h_base = x, h
        slot_map = torch.full((B, T), -1, dtype=torch.int32, device=x.device)
        slot_map[b, t] = torch.arange(K, dtype=torch.int32, device=x.device)
        for s in range(S):
            stop = stop.index_put((b, t), stops_out[s].to(stop.dtype))
            act_s = active if s == 0 else active.index_put((b, t), on_all[s])
            records.append((("sparse", h_base, hs_out[s].to(h.dtype), b, t, slot_map), stop, act_s))
            if xs is not None:
                xs.append(("sparse", x_base, xks_out[s].to(x.dtype), b, t, slot_map))
        x = x_base.index_put((b, t), xks_out[S - 1].to(x.dtype))
        h = h_base.index_put((b, t), hs_out[S - 1].to(h.dtype))
    else:
        for s in range(S):
            x = x.index_put((b, t), xks_out[s].to(x.dtype))
            h = h.index_put((b, t), hs_out[s].to(h.dtype))
            stop = stop.index_put((b, t), stops_out[s].to(stop.dtype))
            act_s = active if s == 0 else active.index_put((b, t), on_all[s])
            records.append((h, stop, act_s))
            if xs is not None:
                xs.append(x)
    return x, h, stop, on_all.sum()


def try_beyond_cg(model, x, rows, start, cis, seen, sets, feeds, place, thoughts, points, forced, near, shared,
                  count, xa, free, own_fed, lanes, v0, mid, place_cs, phist, ran, pick, said, aimed, cap, kv_mid=None, shared_feeds=None):
    """Run forced `SLM.beyond()` via `BeyondCGPool` (or `PreLoopBeyondCGPool` for `mem_pre_loop=True`) if all guards match; return `None` to fall back cleanly."""
    from .memory import Loaded
    c = model.c
    if c.mem_pre_loop:
        return try_beyond_pre_cg(
            model, x, rows, start, cis, seen, sets, feeds, place, thoughts, points, forced, near, shared,
            count, xa, free, own_fed, lanes, v0, mid, place_cs, phist, ran, pick, said, aimed, cap,
            kv_mid=kv_mid, shared_feeds=shared_feeds,
        )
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
    wins, sees, wi, wj, ww = model._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=kv_mid)
    kb = BeyondCGPool.pick_bucket(K, len(wi))
    if kb is None:
        return None
    v0k = v0[b, :, t].transpose(0, 1)[None].contiguous()
    midk = model._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [mm[b, t] for mm in mid]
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
    fd_all = (feeds if feeds is not None else model.feeds()) if c.feed else None
    on_all, _, back_all = precompute_on_back(model, thoughts, points, start, last, top, b, t, place, place_cs, fd_all, xk.dtype, shared_feeds=shared_feeds if fd_all is feeds else None)
    S = last - start + 1
    bag_tok, bag_bid = shared
    sets_bag_tok, sets_bag_bid = sets.shared if (has_pk and getattr(sets, "shared", None) is not None) else (None, None)
    compact_arg = compact_flat.detach() if sets_bag_bid is not None else compact_flat
    pool_obj, bkt = _get_or_capture_bucket(
        model, kb, xk, sk, phk, midk, lift, ck, weigh, err, widx, wval, v0k, wins, laid_flat.dtype,
    )
    out = _BeyondCGFn.apply(
        pool_obj, bkt, K, S, on_all, ck, sees, wi, wj, ww, weigh, widx, own, laid_flat, keys_n, dv,
        pk, pl, bag_bid, sets_bag_bid,
        xk, sk, phk, back_all, lift, err, wval, xak, v0k, compact_arg, bag_tok, sets_bag_tok,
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


# ---------------------------------------------------------------------------
# D293 (`mem_pre_loop=True`, `near=None`) indexed unique-spot CUDA Graph pool.
# Stores compact `(U_cap, g, 2*hd)` `kv_u` + `(g, U_cap, 2*hd)` fp32 `dkv_u`
# (3.6x less VRAM than dense `(K_MAX, 2*C, g, 2*hd)` windows) and accumulates
# `dkv_u` directly in-place via `slm::rows_sdpa_idx_shared_bwd` inside `gb_bwd`.
# ---------------------------------------------------------------------------
U_TIERS = (4096, 24576, 32768, 65536)
U_MAX = max(U_TIERS)


class PreLoopBeyondCGPool:
    """Shared-pool bucketed split CUDA Graphs for `c.mem_pre_loop=True, near=None` forced `SLM.beyond()`."""

    def __init__(self, model, compile_inner: bool = True, dynamic_compile: bool = True, deep_mode: bool = False):
        self.m = model
        self.compile_inner = compile_inner
        self.dynamic_compile = dynamic_compile
        self.deep_mode = bool(deep_mode)
        self.pool = torch.cuda.graph_pool_handle()
        self.buckets = {}
        self.shared_bufs = None
        self.buf_sig = None
        self.u_cap = 0
        self.kv_bids = None
        self.kv_bids_int = []
        self.moe_dw_bids = None
        self.moe_dw_bids_int = []
        self.moe_dw_layers = ()
        self.moe_dw_pidx = ()
        self.a_params = None
        self.b_params = None
        self.all_params = None
        self.param_ptrs = None
        self.model_param_sig = None
        self.training_sig = None
        self.d_params = None
        self.a_pidx = None
        self.b_pidx = None
        self._compiled_a = None
        self._compiled_b = None
        self._bag_meta = {}
        self.seg_counter = 0
        self.active_seg_id = -1
        self.gen = 0
        self._capture_stream = None

    def __del__(self):
        self._clear_kv_bids()
        self._clear_moe_bids()

    def _clear_moe_bids(self):
        if self.moe_dw_bids_int:
            try:
                from . import moe_kernel as mk
                for bid in self.moe_dw_bids_int:
                    mk._MOE_DW_REG.release_persistent(bid)
            except Exception:
                pass
            self.moe_dw_bids_int = []
        self.moe_dw_bids = None
        self.moe_dw_layers = ()
        self.moe_dw_pidx = ()

    def _clear_kv_bids(self):
        if self.kv_bids_int:
            try:
                from . import rows_sdpa_kernel as rsk
                for bid in self.kv_bids_int:
                    rsk._ROWS_KV_REG.release_persistent(bid)
            except Exception:
                pass
            self.kv_bids_int = []
        self.kv_bids = None

    def get_bag_meta(self, n_bags: int, A: int, idt, dev):
        key = (n_bags, A, idt, dev)
        val = self._bag_meta.get(key)
        if val is None:
            offs = torch.arange(0, n_bags * A, A, device=dev, dtype=idt)
            o2b = torch.arange(n_bags, device=dev, dtype=idt).repeat_interleave(A)
            val = (offs, o2b)
            if len(self._bag_meta) < 64:
                self._bag_meta[key] = val
        return val

    def _cur_param_sig(self):
        return tuple((id(p), p.data_ptr(), p.device, p.dtype, p.requires_grad) for p in self.m.parameters())

    def _check_params_valid(self):
        if self.all_params is not None:
            if (self.training_sig != self.m.training
                    or self._cur_param_sig() != self.model_param_sig
                    or tuple(p.data_ptr() for p in self.all_params) != self.param_ptrs):
                self.reset()

    def reset(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.gen += 1
        self._clear_kv_bids()
        self._clear_moe_bids()
        self.buckets.clear()
        self.pool = torch.cuda.graph_pool_handle()
        self.shared_bufs = None
        self.buf_sig = None
        self.u_cap = 0
        self.all_params = self.a_params = self.b_params = self.param_ptrs = self.d_params = None
        self.model_param_sig = self.training_sig = None
        self._compiled_a = self._compiled_b = None
        self.active_seg_id = -1

    def _part_a(self, xk, sk, phk, on, lift, xak, hm):
        m = self.m
        hnk = m.norm(xk)
        xk_in = xk if xak is None else xk + xak
        xk_in = xk_in + torch.where(on[:, None], m._mhc_read_2d(hnk, sk), 0).to(xk.dtype)
        xk_in = xk_in + torch.where(on[:, None], m._ares_read_2d(hnk, phk, None if m.c.infiloop else hm), 0).to(xk.dtype)
        y_in = xk_in + lift
        h_m, _, z = m.mem.query_heads(y_in[None])
        z_idx, z_val = z[0][0], z[1][0]
        return y_in, h_m[0], z_idx, z_val, hnk, xk_in

    def _part_b(self, xk, sk, phk, on, back, got_mem, gd, y_in, h_m, hnk, xk_in,
                lift, ck, sees, wi, wj, ww, tlim, bounds, wj32, ww32, back_2d, v0k, *rest):
        m = self.m
        n_loop = len(m.loop)
        n_kv = n_loop - (1 if m._mid_mlp_idx() >= 0 else 0)
        kv_u_list = list(rest[:n_kv])
        kv_toks = rest[n_kv:2 * n_kv]
        kv_bids = rest[2 * n_kv:3 * n_kv]
        p = 3 * n_kv
        n_moe = len(self.moe_dw_layers) if self.moe_dw_bids else 0
        if n_moe:
            moe_toks = rest[p:p + n_moe]; p += n_moe
            moe_bids = rest[p:p + n_moe]; p += n_moe
            moe_shared = [None] * n_loop
            for k_m, li in enumerate(self.moe_dw_layers):
                moe_shared[li] = (moe_toks[k_m], moe_bids[k_m])
        else:
            moe_shared = None
        midk = list(rest[p:]) if len(rest) > p else None
        win_shared = [(kv_toks[i], kv_bids[i]) for i in range(n_kv)]
        got = m.mem.out_heads(None, [got_mem])
        gate, counts = m._read_gate_parts(y_in, on[:, None], h_m)
        got = got * gate
        xk_mem = xk_in + torch.where(on[:, None], got, 0).to(xk.dtype)
        sg_msg = m._sg_msg(hnk, xk_in, xk, lift, on[:, None]) if m.c.loop_split_gates else None
        out_b = m._rows_blocks(
            xk_mem, lift, ck, kv_u_list, sees, wi, wj, ww, on, v0k, midk,
            r_meta=(tlim, bounds, wj32, ww32), back_2d=back_2d, win_shared=win_shared, sg_msg=sg_msg,
            moe_shared=moe_shared, deep_mode=self.deep_mode,
        )
        cand, new_midk = out_b if midk is not None else (out_b, [])
        dx = cand - xk
        cand = xk + m._step_gate(hnk, dx, gd) * dx
        new = torch.where(on[:, None], cand, xk).to(xk.dtype)
        hk = m.norm(new)
        sk_stop = m._halt(hk, new, xk)
        sk_out = m._mhc_write_2d(hk, new - xk_in, sk, use_bmm=False, on=on)
        phk_out = m._phist_push(phk, hk, on[:, None], delta=(new - xk_in) if m.c.loopback else None)
        xn = new + back
        return (new, hk, sk_stop, counts, sk_out, phk_out, xn, *new_midk)

    def _init_shared(self, sample, u_need: int):
        from . import rows_sdpa_kernel as rsk
        u_min = int(getattr(self.m, "beyond_cg_u_min", 0) or 0)
        u_target = max(u_need, u_min)
        u_cap = next((u for u in U_TIERS if u_target <= u), U_MAX)
        sig = (
            sample["xk"].device, sample["xk"].dtype, sample["got_dt"],
            sample["hm_dt"], sample["zidx_dt"], sample["zval_dt"],
            sample["kv_u"][0].dtype, sample["back_2d"].shape[1],
        )
        if self.shared_bufs is not None:
            if self.buf_sig == sig and u_cap <= self.u_cap:
                return
            u_cap = max(u_cap, self.u_cap)
            self.reset()
        dev = sample["xk"].device
        xdt = sample["xk"].dtype
        mdt = sample["got_dt"]
        kv_dt = sample["kv_u"][0].dtype
        d = sample["xk"].shape[-1]
        n_loop = len(sample["kv_u"])
        n_mid = len(sample["midk"])
        g, hd2 = sample["kv_u"][0].shape[1:]
        C2 = sample["back_2d"].shape[1]
        A = sample["z_a"]
        H = self.m.mem.read_h
        dv = self.m.c.dv
        S_l = sample["sk"].shape[1]
        P_h, P_d = sample["phk"].shape[1:]
        ck_tail = sample["ck"].shape[1:]

        kv_u = [torch.zeros((u_cap, g, hd2), dtype=kv_dt, device=dev) for _ in range(n_loop)]
        dkv_u = [torch.zeros((g, u_cap, hd2), dtype=torch.float32, device=dev) for _ in range(n_loop)]
        self._clear_kv_bids()
        bids = []
        for i in range(n_loop):
            bid, bid_t = rsk._ROWS_KV_REG.register_persistent([dkv_u[i]])
            self.kv_bids_int.append(bid)
            bids.append(bid_t)
        self.kv_bids = tuple(bids)

        sb = dict(
            xk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            sk=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            phk=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            midk=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            on=torch.zeros((K_MAX,), dtype=torch.bool, device=dev),
            back=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            got_mem=torch.zeros((K_MAX, H, dv), dtype=mdt, device=dev),
            gd=torch.zeros((K_MAX, 1), dtype=torch.bool, device=dev),
            hm=torch.ones((P_h,), dtype=torch.bool, device=dev),
            lift=torch.zeros_like(sample["lift"]),
            ck=torch.zeros((K_MAX, *ck_tail), dtype=sample["ck"].dtype, device=dev),
            sees=torch.zeros((K_MAX, 1, 1, C2), dtype=torch.bool, device=dev),
            wi=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            wj=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            ww=torch.zeros((E_MAX,), dtype=torch.long, device=dev),
            tlim=torch.zeros((K_MAX,), dtype=torch.int32, device=dev),
            bounds=torch.zeros((K_MAX + 1,), dtype=torch.int32, device=dev),
            wj32=torch.zeros((E_MAX,), dtype=torch.int32, device=dev),
            ww32=torch.zeros((E_MAX,), dtype=torch.int32, device=dev),
            back_2d=torch.zeros((K_MAX, C2), dtype=torch.int32, device=dev),
            arange_kp=torch.arange(K_MAX + 1, dtype=torch.long, device=dev),
            arange_e=torch.arange(E_MAX, dtype=torch.long, device=dev),
            xak=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            v0k_meta=(g, hd2 // 2, sample["v0k"].dtype),
            kv_u=kv_u,
            dkv_u=dkv_u,
            d_lift=torch.zeros_like(sample["lift"]),
            d_xak=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            y_in=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            h_m=torch.zeros((K_MAX, d), dtype=sample["hm_dt"], device=dev),
            z_idx=torch.zeros((K_MAX, H, A), dtype=sample["zidx_dt"], device=dev),
            z_val=torch.zeros((K_MAX, H, A), dtype=sample["zval_dt"], device=dev),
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
            g_midk_out=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            d_got_mem=torch.zeros((K_MAX, H, dv), dtype=mdt, device=dev),
            d_z_val=torch.zeros((K_MAX, H, A), dtype=sample["zval_dt"], device=dev),
            g_y=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_hm=torch.zeros((K_MAX, d), dtype=sample["hm_dt"], device=dev),
            g_hnk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            g_xk_in=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            d_xk=torch.zeros((K_MAX, d), dtype=xdt, device=dev),
            d_sk=torch.zeros((K_MAX, S_l, d), dtype=xdt, device=dev),
            d_phk=torch.zeros((K_MAX, P_h, P_d), dtype=xdt, device=dev),
            d_midk=[torch.zeros((K_MAX, d), dtype=xdt, device=dev) for _ in range(n_mid)],
            laid_ptr=torch.zeros((1,), dtype=torch.int64, device=dev),
            comp_ptr=torch.zeros((1,), dtype=torch.int64, device=dev),
            comp_is_bf16=torch.zeros((1,), dtype=torch.int32, device=dev),
            k_real=torch.zeros((1,), dtype=torch.int32, device=dev),
            own_col=torch.zeros((K_MAX,), dtype=torch.int64, device=dev),
            pk_start=torch.zeros((K_MAX,), dtype=torch.int32, device=dev),
            pk_end=torch.zeros((K_MAX,), dtype=torch.int32, device=dev),
            pk_pl_col=torch.zeros((P_MAX,), dtype=torch.int64, device=dev),
            rows_tmp=torch.zeros((K_MAX * H, A), dtype=torch.int64, device=dev),
            bag_meta_dims=(H, A, dv, mdt),
        )
        sb["sees"][:, :, :, 0] = True
        self.shared_bufs = sb
        self.buf_sig = sig
        self.u_cap = u_cap

    def get_bucket(self, kb: int, ac_enabled: bool, ac_dtype, sample, u_need: int):
        self._check_params_valid()
        if sample is not None:
            self._init_shared(sample, u_need)
        key = (kb, ac_enabled, ac_dtype)
        bkt = self.buckets.get(key)
        if bkt is not None:
            return bkt
        sb = self.shared_bufs
        kp = kb + 1
        eb = BUCKET_E[kb]
        n_loop = len(sb["kv_u"])
        n_mid = len(sb["midk"])
        g_h, hd_h, vdt = sb["v0k_meta"]
        dev = sb["xk"].device

        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
            torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)

        leaf = lambda t: t.detach().requires_grad_(True)
        xk_l, sk_l, phk_l = leaf(sb["xk"][:kp]), leaf(sb["sk"][:kp]), leaf(sb["phk"][:kp])
        lift_l, xak_l = leaf(sb["lift"]), leaf(sb["xak"][:kp])
        on_s, gd_s, hm_s = sb["on"][:kp], sb["gd"][:kp], sb["hm"]

        xk_bl, sk_bl, phk_bl = leaf(sb["xk"][:kp]), leaf(sb["sk"][:kp]), leaf(sb["phk"][:kp])
        midk_l = [leaf(m_[:kp]) for m_ in sb["midk"]]
        back_l, got_l = leaf(sb["back"][:kp]), leaf(sb["got_mem"][:kp])
        y_l, hm_l = leaf(sb["y_in"][:kp]), leaf(sb["h_m"][:kp])
        hnk_l, xkin_l = leaf(sb["hnk"][:kp]), leaf(sb["xk_in"][:kp])
        lift_bl = leaf(sb["lift"])
        ck_s, sees_s = sb["ck"][:kp], sb["sees"][:kp]
        wi_s, wj_s, ww_s = sb["wi"][:eb], sb["wj"][:eb], sb["ww"][:eb]
        tlim_s, bounds_s = sb["tlim"][:kp], sb["bounds"][:kp + 1]
        wj32_s, ww32_s = sb["wj32"][:eb], sb["ww32"][:eb]
        back2d_s = sb["back_2d"][:kp]
        v0k_buf = torch.zeros((1, g_h, kp, hd_h), dtype=vdt, device=dev)
        dv0k_buf = torch.zeros_like(v0k_buf)
        v0k_l = leaf(v0k_buf)
        kv_u_det = [kv.detach() for kv in sb["kv_u"]]
        kv_toks = [torch.zeros((), dtype=sb["kv_u"][0].dtype, device=dev, requires_grad=True) for _ in range(n_loop)]
        kv_bids = list(self.kv_bids)

        wi_s.fill_(kb); wj_s.fill_(kb); ww_s.copy_(torch.arange(eb, device=dev))
        tlim_s.zero_(); bounds_s.zero_(); wj32_s.zero_(); ww32_s.zero_()
        back2d_s.zero_(); sees_s.zero_(); sees_s[:, :, :, 0] = True
        on_s.zero_(); on_s[0] = True

        ac = lambda: torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False)

        if self.all_params is None:
            cand_p = [p for p in self.m.parameters() if p.requires_grad]
            with ac():
                oa = self._part_a(xk_l, sk_l, phk_l, on_s, lift_l, xak_l, hm_s)
                a_diff = [oa[0], oa[1], oa[3], oa[4], oa[5]]
                ga_all = torch.autograd.grad(a_diff, cand_p, [torch.ones_like(t) for t in a_diff], allow_unused=True)
                self.a_params = [p for p, g in zip(cand_p, ga_all) if g is not None]
                ob = self._part_b(
                    xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, hnk_l, xkin_l,
                    lift_bl, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s, v0k_l,
                    *kv_u_det, *kv_toks, *kv_bids, *midk_l,
                )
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
            self.model_param_sig = self._cur_param_sig()
            self.training_sig = self.m.training
            self.d_params = [torch.zeros_like(p) for p in self.all_params]
            self.a_pidx = [p_idx[id(p)] for p in self.a_params]
            self.b_pidx = [p_idx[id(p)] for p in self.b_params]
            self._clear_moe_bids()
            if (not self.deep_mode) and ac_dtype in (torch.bfloat16, torch.float16) and HAS_TRITON:
                try:
                    from . import moe_kernel as mk
                    from .layers import relu2 as _relu2
                except Exception:
                    mk = None
                if mk is not None:
                    mlayers, mbids, mbids_int, mpidx = [], [], [], []
                    skip_ids = set()
                    for li, blk in enumerate(self.m.loop):
                        if (blk.moe is not None and blk.moe.act is _relu2
                                and blk.moe.w_fc.requires_grad and blk.moe.w_out.requires_grad
                                and id(blk.moe.w_fc) in p_idx and id(blk.moe.w_out) in p_idx
                                and mk.can_triton_moe_relu2(xk_bl.to(ac_dtype), blk.moe.w_fc)):
                            pi_fc = p_idx[id(blk.moe.w_fc)]
                            pi_out = p_idx[id(blk.moe.w_out)]
                            bid_m, bid_mt = mk._MOE_DW_REG.register_persistent((self.d_params[pi_fc], self.d_params[pi_out]))
                            mlayers.append(li); mbids.append(bid_mt); mbids_int.append(bid_m)
                            mpidx.extend((pi_fc, pi_out))
                            skip_ids.add(id(blk.moe.w_fc)); skip_ids.add(id(blk.moe.w_out))
                    if mlayers:
                        self.moe_dw_layers = tuple(mlayers)
                        self.moe_dw_bids = tuple(mbids)
                        self.moe_dw_bids_int = mbids_int
                        self.moe_dw_pidx = tuple(mpidx)
                        self.b_params = [p for p in self.b_params if id(p) not in skip_ids]
                        self.b_pidx = [p_idx[id(p)] for p in self.b_params]
            del oa, a_diff, ga_all, ob, gb_all

        n_moe = len(self.moe_dw_layers) if self.moe_dw_bids else 0
        moe_toks = [torch.zeros((), dtype=ac_dtype, device=dev, requires_grad=True) for _ in range(n_moe)]
        moe_bids = list(self.moe_dw_bids) if n_moe else []

        if self.compile_inner:
            if self.dynamic_compile:
                if self._compiled_a is None:
                    self._compiled_a = torch.compile(self._part_a, fullgraph=True, dynamic=True)
                    self._compiled_b = torch.compile(self._part_b, fullgraph=True, dynamic=True)
                fn_a, fn_b = self._compiled_a, self._compiled_b
                for td in (xk_l, xk_bl, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s):
                    torch._dynamo.maybe_mark_dynamic(td, 0)
                torch._dynamo.mark_static(back2d_s, 1)
                torch._dynamo.mark_static(sees_s, 3)
            else:
                fn_a = torch.compile(self._part_a, fullgraph=True, dynamic=False)
                fn_b = torch.compile(self._part_b, fullgraph=True, dynamic=False)
        else:
            fn_a, fn_b = self._part_a, self._part_b

        a_targets = [xk_l, sk_l, phk_l, lift_l, xak_l, *self.a_params]
        b_targets = [xk_bl, sk_bl, phk_bl, *midk_l, got_l, y_l, hm_l, hnk_l, xkin_l, lift_bl, v0k_l, *kv_toks, *moe_toks, *self.b_params]
        a_gouts = [sb["g_y"][:kp], sb["g_hm"][:kp], sb["d_z_val"][:kp], sb["g_hnk"][:kp], sb["g_xk_in"][:kp]]
        b_gouts = [
            sb["g_new"][:kp], sb["g_hk"][:kp], sb["g_stop"][:kp], sb["g_counts"],
            sb["g_sk_out"][:kp], sb["g_phk_out"][:kp], sb["g_xn"][:kp],
            *(g[:kp] for g in sb["g_midk_out"]),
        ]

        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream()

        def _warmup_and_capture(s):
            H_b, A_b, dv_b, mdt_b = sb["bag_meta_dims"]
            can_uni = (
                HAS_TRITON
                and (A_b & (A_b - 1)) == 0
                and 1 <= A_b <= 32
                and dv_b <= 256
                and mdt_b in (torch.bfloat16, torch.float16, torch.float32)
            )
            sb["k_real"].zero_()
            sb["laid_ptr"].zero_()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    with ac():
                        oa_w = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, xak_l, hm_s)
                        if can_uni:
                            _launch_bag_read_ptr(
                                sb["laid_ptr"], sb["comp_ptr"], sb["comp_is_bf16"], sb["z_idx"][:kp], sb["z_val"][:kp], sb["own_col"][:kp],
                                sb["pk_start"][:kp], sb["pk_end"][:kp], sb["pk_pl_col"],
                                sb["rows_tmp"][:kp * H_b], sb["got_mem"][:kp], sb["k_real"], kp, H_b, A_b, dv_b,
                            )
                        ga_w = torch.autograd.grad([oa_w[0], oa_w[1], oa_w[3], oa_w[4], oa_w[5]], a_targets, a_gouts, allow_unused=True)
                        ob_w = fn_b(
                            xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, hnk_l, xkin_l,
                            lift_bl, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s, v0k_l,
                            *kv_u_det, *kv_toks, *kv_bids, *moe_toks, *moe_bids, *midk_l,
                        )
                        gb_w = torch.autograd.grad(ob_w, b_targets, b_gouts, allow_unused=True)
                        if can_uni:
                            _launch_bag_dweights_ptr(
                                sb["laid_ptr"], sb["comp_ptr"], sb["comp_is_bf16"], sb["d_got_mem"][:kp], sb["z_idx"][:kp], sb["own_col"][:kp],
                                sb["pk_start"][:kp], sb["pk_end"][:kp], sb["pk_pl_col"],
                                sb["d_z_val"][:kp], sb["k_real"], kp, H_b, A_b, dv_b,
                            )
                    del oa_w, ga_w, ob_w, gb_w
                for d_ in sb["dkv_u"]:
                    d_.zero_()
                for pi in self.moe_dw_pidx:
                    self.d_params[pi].zero_()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            bkt_dict = dict(kb=kb, kp=kp, eb=eb, v0k_buf=v0k_buf, dv0k_buf=dv0k_buf, kv_toks=kv_toks,
                            g_fwd=None, g_bwd=None, ga_fwd=None, ga_bwd=None, gb_fwd=None, gb_bwd=None)

            def _capture_split():
                if bkt_dict["ga_fwd"] is not None:
                    return
                with torch.enable_grad():
                    sb["k_real"].zero_()
                    s.wait_stream(torch.cuda.current_stream())
                    ga_fwd = torch.cuda.CUDAGraph()
                    gb_fwd = torch.cuda.CUDAGraph()
                    gb_bwd = torch.cuda.CUDAGraph()
                    ga_bwd = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(ga_fwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                        with ac():
                            oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, xak_l, hm_s)
                        with torch.no_grad():
                            if USE_FOREACH:
                                _foreach_copy_grouped(
                                    [sb["y_in"][:kp], sb["h_m"][:kp], sb["z_idx"][:kp], sb["z_val"][:kp], sb["hnk"][:kp], sb["xk_in"][:kp]],
                                    [oa[0], oa[1], oa[2], oa[3], oa[4], oa[5]],
                                )
                            else:
                                sb["y_in"][:kp].copy_(oa[0]); sb["h_m"][:kp].copy_(oa[1])
                                sb["z_idx"][:kp].copy_(oa[2]); sb["z_val"][:kp].copy_(oa[3])
                                sb["hnk"][:kp].copy_(oa[4]); sb["xk_in"][:kp].copy_(oa[5])
                    with torch.cuda.graph(gb_fwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                        with ac():
                            ob = fn_b(
                                xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, hnk_l, xkin_l,
                                lift_bl, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s, v0k_l,
                                *kv_u_det, *kv_toks, *kv_bids, *moe_toks, *moe_bids, *midk_l,
                            )
                        with torch.no_grad():
                            if USE_FOREACH:
                                _foreach_copy_grouped(
                                    [sb["new"][:kp], sb["hk"][:kp], sb["sk_stop"][:kp], sb["counts"],
                                     sb["sk_out"][:kp], sb["phk_out"][:kp], sb["xn"][:kp],
                                     *(sb["midk_out"][i][:kp] for i in range(n_mid))],
                                    [ob[0], ob[1], ob[2], ob[3], ob[4], ob[5], ob[6], *(ob[7 + i] for i in range(n_mid))],
                                )
                                sb["counts_sum"].add_(ob[3])
                            else:
                                sb["new"][:kp].copy_(ob[0]); sb["hk"][:kp].copy_(ob[1]); sb["sk_stop"][:kp].copy_(ob[2])
                                sb["counts"].copy_(ob[3]); sb["counts_sum"].add_(ob[3])
                                sb["sk_out"][:kp].copy_(ob[4]); sb["phk_out"][:kp].copy_(ob[5]); sb["xn"][:kp].copy_(ob[6])
                                for i in range(n_mid):
                                    sb["midk_out"][i][:kp].copy_(ob[7 + i])
                    with torch.cuda.graph(gb_bwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                        gb = torch.autograd.grad(ob, b_targets, b_gouts, allow_unused=True)
                        with torch.no_grad():
                            cp_dsts = [sb["d_xk"][:kp], sb["d_sk"][:kp], sb["d_phk"][:kp],
                                       *(sb["d_midk"][i][:kp] for i in range(n_mid)),
                                       sb["d_got_mem"][:kp], sb["g_y"][:kp], sb["g_hm"][:kp],
                                       sb["g_hnk"][:kp], sb["g_xk_in"][:kp]]
                            p = len(cp_dsts)
                            cp_srcs = gb[:p]
                            if USE_FOREACH:
                                z_dsts = [d_ for d_, g_ in zip(cp_dsts, cp_srcs) if g_ is None]
                                if z_dsts:
                                    _foreach_zero_grouped(z_dsts)
                                _foreach_copy_grouped(cp_dsts, cp_srcs)
                            else:
                                for d_, g_ in zip(cp_dsts, cp_srcs):
                                    if g_ is not None: d_.copy_(g_)
                                    else: d_.zero_()
                            if gb[p] is not None: sb["d_lift"].add_(gb[p])
                            p += 1
                            if gb[p] is not None: dv0k_buf.add_(gb[p])
                            p += 1
                            p += n_loop
                            p += n_moe
                            if USE_FOREACH:
                                _foreach_add_grouped([self.d_params[pi] for pi in self.b_pidx], gb[p:p + len(self.b_pidx)])
                            else:
                                for pi in self.b_pidx:
                                    if gb[p] is not None: self.d_params[pi].add_(gb[p])
                                    p += 1
                    del ob, gb
                    with torch.cuda.graph(ga_bwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                        ga = torch.autograd.grad([oa[0], oa[1], oa[3], oa[4], oa[5]], a_targets, a_gouts, allow_unused=True)
                        with torch.no_grad():
                            if ga[0] is not None: sb["d_xk"][:kp].add_(ga[0])
                            if ga[1] is not None: sb["d_sk"][:kp].add_(ga[1])
                            if ga[2] is not None: sb["d_phk"][:kp].add_(ga[2])
                            if ga[3] is not None: sb["d_lift"].add_(ga[3])
                            if ga[4] is not None: sb["d_xak"][:kp].add_(ga[4])
                            p = 5
                            if USE_FOREACH:
                                _foreach_add_grouped([self.d_params[pi] for pi in self.a_pidx], ga[p:p + len(self.a_pidx)])
                            else:
                                for pi in self.a_pidx:
                                    if ga[p] is not None: self.d_params[pi].add_(ga[p])
                                    p += 1
                    del oa, ga
                    torch.cuda.current_stream().wait_stream(s)
                    bkt_dict["ga_fwd"] = ga_fwd; bkt_dict["gb_fwd"] = gb_fwd
                    bkt_dict["gb_bwd"] = gb_bwd; bkt_dict["ga_bwd"] = ga_bwd

            bkt_dict["ensure_split"] = _capture_split

            if can_uni:
                # Capture unified 1-launch `g_fwd` (part_a + bag_read_ptr + part_b + state advance)
                # and 1-launch `g_bwd` (part_a + part_b + gb_bwd + bag_dweights_ptr + ga_bwd)!
                g_fwd = torch.cuda.CUDAGraph()
                g_bwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_fwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                    with ac():
                        oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, xak_l, hm_s)
                    with torch.no_grad():
                        _foreach_copy_grouped(
                            [sb["y_in"][:kp], sb["h_m"][:kp], sb["z_idx"][:kp], sb["z_val"][:kp], sb["hnk"][:kp], sb["xk_in"][:kp]],
                            [oa[0], oa[1], oa[2], oa[3], oa[4], oa[5]],
                        )
                        _launch_bag_read_ptr(
                            sb["laid_ptr"], sb["comp_ptr"], sb["comp_is_bf16"], sb["z_idx"][:kp], sb["z_val"][:kp], sb["own_col"][:kp],
                            sb["pk_start"][:kp], sb["pk_end"][:kp], sb["pk_pl_col"],
                            sb["rows_tmp"][:kp * H_b], sb["got_mem"][:kp], sb["k_real"], kp, H_b, A_b, dv_b,
                        )
                    with ac():
                        ob = fn_b(
                            xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, hnk_l, xkin_l,
                            lift_bl, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s, v0k_l,
                            *kv_u_det, *kv_toks, *kv_bids, *moe_toks, *moe_bids, *midk_l,
                        )
                    with torch.no_grad():
                        _foreach_copy_grouped(
                            [sb["new"][:kp], sb["hk"][:kp], sb["sk_stop"][:kp], sb["counts"],
                             sb["xk"][:kp], sb["sk"][:kp], sb["phk"][:kp],
                             *(sb["midk"][i][:kp] for i in range(n_mid))],
                            [ob[0], ob[1], ob[2], ob[3], ob[6], ob[4], ob[5], *(ob[7 + i] for i in range(n_mid))],
                        )
                        sb["counts_sum"].add_(ob[3])
                del oa, ob

                with torch.cuda.graph(g_bwd, pool=self.pool, stream=s, capture_error_mode="thread_local"):
                    with ac():
                        oa = fn_a(xk_l, sk_l, phk_l, on_s, lift_l, xak_l, hm_s)
                    with torch.no_grad():
                        _foreach_copy_grouped(
                            [sb["y_in"][:kp], sb["h_m"][:kp], sb["z_idx"][:kp], sb["z_val"][:kp], sb["hnk"][:kp], sb["xk_in"][:kp]],
                            [oa[0], oa[1], oa[2], oa[3], oa[4], oa[5]],
                        )
                    with ac():
                        ob = fn_b(
                            xk_bl, sk_bl, phk_bl, on_s, back_l, got_l, gd_s, y_l, hm_l, hnk_l, xkin_l,
                            lift_bl, ck_s, sees_s, wi_s, wj_s, ww_s, tlim_s, bounds_s, wj32_s, ww32_s, back2d_s, v0k_l,
                            *kv_u_det, *kv_toks, *kv_bids, *moe_toks, *moe_bids, *midk_l,
                        )
                    gb = torch.autograd.grad(ob, b_targets, b_gouts, allow_unused=True)
                    with torch.no_grad():
                        cp_dsts = [sb["d_xk"][:kp], sb["d_sk"][:kp], sb["d_phk"][:kp],
                                   *(sb["d_midk"][i][:kp] for i in range(n_mid)),
                                   sb["d_got_mem"][:kp], sb["g_y"][:kp], sb["g_hm"][:kp],
                                   sb["g_hnk"][:kp], sb["g_xk_in"][:kp]]
                        p = len(cp_dsts)
                        cp_srcs = gb[:p]
                        z_dsts = [d_ for d_, g_ in zip(cp_dsts, cp_srcs) if g_ is None]
                        if z_dsts:
                            _foreach_zero_grouped(z_dsts)
                        _foreach_copy_grouped(cp_dsts, cp_srcs)
                        if gb[p] is not None: sb["d_lift"].add_(gb[p])
                        p += 1
                        if gb[p] is not None: dv0k_buf.add_(gb[p])
                        p += 1
                        p += n_loop
                        p += n_moe
                        _foreach_add_grouped([self.d_params[pi] for pi in self.b_pidx], gb[p:p + len(self.b_pidx)])
                        _launch_bag_dweights_ptr(
                            sb["laid_ptr"], sb["comp_ptr"], sb["comp_is_bf16"], sb["d_got_mem"][:kp], sb["z_idx"][:kp], sb["own_col"][:kp],
                            sb["pk_start"][:kp], sb["pk_end"][:kp], sb["pk_pl_col"],
                            sb["d_z_val"][:kp], sb["k_real"], kp, H_b, A_b, dv_b,
                        )
                    ga = torch.autograd.grad([oa[0], oa[1], oa[3], oa[4], oa[5]], a_targets, a_gouts, allow_unused=True)
                    with torch.no_grad():
                        if ga[0] is not None: sb["d_xk"][:kp].add_(ga[0])
                        if ga[1] is not None: sb["d_sk"][:kp].add_(ga[1])
                        if ga[2] is not None: sb["d_phk"][:kp].add_(ga[2])
                        if ga[3] is not None: sb["d_lift"].add_(ga[3])
                        if ga[4] is not None: sb["d_xak"][:kp].add_(ga[4])
                        _foreach_add_grouped([self.d_params[pi] for pi in self.a_pidx], ga[5:5 + len(self.a_pidx)])
                del oa, ob, gb, ga
                torch.cuda.current_stream().wait_stream(s)
                bkt_dict["g_fwd"] = g_fwd
                bkt_dict["g_bwd"] = g_bwd
            else:
                _capture_split()
            return bkt_dict

        bkt = None
        for attempt in range(2):
            try:
                bkt = _warmup_and_capture(self._capture_stream)
                break
            except RuntimeError as exc:
                msg = str(exc)
                if not any(tok in msg for tok in ("CUBLAS", "cublas", "Capture", "capture")):
                    raise
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                self._capture_stream = torch.cuda.Stream()
                if attempt == 1:
                    print(f"WARNING [beyond_cg]: capture failed for kb={kb} u_cap={self.u_cap} ({msg.splitlines()[0][:140]}); falling back to eager", flush=True)
                    return None
        self.buckets[key] = bkt
        return bkt

    def load_invariants(self, bkt, K, U, lift, ck, sees, wi, wj, ww, back_2d, xak, v0k, kv_u_list, gd=None):
        sb = self.shared_bufs
        kp, kb, eb = bkt["kp"], bkt["kb"], bkt["eb"]
        E = len(wi)
        with torch.no_grad():
            if lift is not None:
                sb["lift"].copy_(lift)
            sb["hm"].fill_(True)
            sb["ck"][:K].copy_(ck); sb["ck"][K:kp].zero_()
            sb["sees"][:K].copy_(sees)
            sb["tlim"][:K].copy_(sees[:, 0, 0].sum(-1, dtype=torch.int32).clamp(min=1) - 1)
            if K < kp:
                sb["sees"][K:kp].zero_()
                sb["sees"][K:kp, :, :, 0] = True
                sb["tlim"][K:kp].zero_()
            if E:
                sb["wi"][:E].copy_(wi); sb["wj"][:E].copy_(wj); sb["ww"][:E].copy_(ww)
                sb["bounds"][:K + 1].copy_(torch.searchsorted(wi, sb["arange_kp"][:K + 1]).to(torch.int32))
                if K < kp:
                    sb["bounds"][K + 1:kp + 1].fill_(E)
                sb["wj32"][:E].copy_(wj.to(torch.int32))
                sb["ww32"][:E].copy_(ww.to(torch.int32))
            else:
                sb["bounds"][:kp + 1].zero_()
            if E < eb:
                sb["wi"][E:eb].fill_(kb); sb["wj"][E:eb].fill_(kb)
                sb["ww"][E:eb].copy_(sb["arange_e"][:eb - E])
            sb["back_2d"][:K].copy_(back_2d)
            if K < kp:
                sb["back_2d"][K:kp].zero_()
            sb["xak"][:K].copy_(xak); sb["xak"][K:kp].zero_()
            bkt["v0k_buf"][:, :, :K].copy_(v0k); bkt["v0k_buf"][:, :, K:].zero_()
            for i, kv in enumerate(kv_u_list):
                if kv is not None:
                    sb["kv_u"][i][:U].copy_(kv)
            if gd is not None:
                sb["gd"][:K].copy_(gd)
                if K < kp:
                    sb["gd"][K:kp].zero_()
            else:
                sb["gd"][:kp].zero_()
            sb["on"][K:kp].zero_()
            sb["back"][K:kp].zero_()
            sb["got_mem"][K:kp].zero_()
            sb["xk"][K:kp].zero_(); sb["sk"][K:kp].zero_(); sb["phk"][K:kp].zero_()
            for m_ in sb["midk"]:
                m_[K:kp].zero_()


class _PreBeyondCGFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pool_obj, bkt, K, S, U, on_all, ck, sees, wi, wj, ww, back_2d, own, laid_flat, keys, dv,
                pk, pl, bag_bid, sets_bag_bid,
                xk, sk, phk, back_all, lift, xak, v0k, compact_flat, bag_tok, sets_bag_tok, *kv_mid_params):
        n_loop = len(pool_obj.m.loop)
        n_kv = n_loop - (1 if pool_obj.m._mid_mlp_idx() >= 0 else 0)
        n_mid = n_loop - 1
        kv_u_list = kv_mid_params[:n_kv]
        midk = kv_mid_params[n_kv:n_kv + n_mid]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        dev = xk.device
        pool_obj.seg_counter += 1
        seg_id = pool_obj.seg_counter
        pool_obj.load_invariants(bkt, K, U, lift, ck, sees, wi, wj, ww, back_2d, xak, v0k, kv_u_list)
        pool_obj.active_seg_id = seg_id

        has_pk = pk is not None and len(pk) > 0 and compact_flat is not None
        idt = torch.int32 if (sb["z_idx"].dtype == torch.int32 and laid_flat.shape[0] < (1 << 30)) else torch.int64
        if has_pk and compact_flat.shape[0] >= (1 << 30):
            idt = torch.int64
        own_col = own.to(idt)[:, None, None] * keys
        pl_col = (pl.to(idt)[:, None, None] * keys) if has_pk else None
        A = sb["z_idx"].shape[-1]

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

            use_uni = (bkt["g_fwd"] is not None) and ((not has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if has_pk else None
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            if use_uni:
                g_fwd = bkt["g_fwd"]
                cur_s = torch.cuda.current_stream(dev)
                sb["laid_ptr"].fill_(laid_c.data_ptr())
                sb["k_real"].fill_(K)
                sb["own_col"][:K].copy_(own.to(torch.int64) * keys)
                _load_pk_into_sb(sb, K, keys, has_pk, pk, (pl.to(torch.int64) * keys) if has_pk else None, comp_c)
                for s in range(S):
                    ck_s = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), sb["back"][:K]]
                    torch._foreach_copy_(ck_s, [*st_cur, back_all[s]])
                    sb["on"][:K].copy_(on_all[s])

                    g_fwd.replay()

                    _foreach_copy_grouped(
                        [xks_out[s], hs_out[s], ckpt_zv[s], ckpt_got[s], stops_out[s]],
                        [sb["new"][:K], sb["hk"][:K], sb["z_val"][:K], sb["got_mem"][:K], sb["sk_stop"][:K]],
                    )
                    ckpt_rows[s].copy_(sb["rows_tmp"][:K * H])
                laid_c.record_stream(cur_s)
                if comp_c is not None:
                    comp_c.record_stream(cur_s)
            else:
                bkt["ensure_split"]()
                ga_fwd, gb_fwd = bkt["ga_fwd"], bkt["gb_fwd"]
                cdt = compact_flat.dtype if has_pk else laid_c.dtype
                st_nxt = [sb["xn"][:K], sb["sk_out"][:K], sb["phk_out"][:K], *(m[:K] for m in sb["midk_out"])]
                for s in range(S):
                    ck_s = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk)]
                    if USE_FOREACH:
                        torch._foreach_copy_(ck_s, st_cur)
                    else:
                        for d_, s_ in zip(ck_s, st_cur):
                            d_.copy_(s_)
                    sb["on"][:K].copy_(on_all[s])
                    sb["back"][:K].copy_(back_all[s])

                    ga_fwd.replay()

                    zi = sb["z_idx"][:K]
                    zv = sb["z_val"][:K]
                    ckpt_zv[s].copy_(zv)
                    zi_i = zi if zi.dtype == idt else zi.to(idt)
                    torch.add(zi_i, own_col, out=ckpt_rows[s].view(K, H, A))
                    rows_s = ckpt_rows[s]
                    gm = F.embedding_bag(rows_s, laid_c, per_sample_weights=zv.flatten(0, 1).to(laid_c.dtype), mode="sum").view(K, H, dv)
                    if has_pk:
                        s_rows = (zi_i[pk] + pl_col).flatten(0, 1)
                        ge = F.embedding_bag(s_rows, compact_flat, per_sample_weights=zv[pk].flatten(0, 1).to(cdt), mode="sum").view(len(pk), H, dv)
                        gm = gm.index_add(0, pk, ge.to(gm.dtype))
                    ckpt_got[s].copy_(gm)
                    sb["got_mem"][:K].copy_(gm)

                    gb_fwd.replay()

                    if USE_FOREACH:
                        torch._foreach_copy_(
                            [xks_out[s], hs_out[s], *st_cur],
                            [sb["new"][:K], sb["hk"][:K], *st_nxt],
                        )
                        stops_out[s].copy_(sb["sk_stop"][:K])
                    else:
                        xks_out[s].copy_(sb["new"][:K])
                        hs_out[s].copy_(sb["hk"][:K])
                        stops_out[s].copy_(sb["sk_stop"][:K])
                        for d_, s_ in zip(st_cur, st_nxt):
                            d_.copy_(s_)

            xk_final = sb["xk"][:K].clone()
            sk_final = sb["sk"][:K].clone()
            phk_final = sb["phk"][:K].clone()
            midk_final = tuple(sb["midk"][i][:K].clone() for i in range(n_mid))
            counts_sum = sb["counts_sum"].clone()

        ctx.pool_obj = pool_obj; ctx.bkt = bkt; ctx.K = K; ctx.S = S; ctx.U = U; ctx.gen = pool_obj.gen
        ctx.keys = keys; ctx.dv = dv; ctx.n_loop = n_loop; ctx.n_kv = n_kv; ctx.n_mid = n_mid
        ctx.seg_id = seg_id; ctx.bag_bid = bag_bid; ctx.sets_bag_bid = sets_bag_bid; ctx.has_pk = has_pk
        ctx.compact_req_grad = bool(has_pk and compact_flat.requires_grad)
        ctx.kv_dt = kv_u_list[0].dtype
        ctx.save_for_backward(
            on_all, back_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
            laid_c, ck, sees, wi, wj, ww, back_2d,
            lift, xak, v0k, own,
            *ckpt_midk, *kv_u_list,
            *([pk, pl_col, comp_c] if has_pk else []),
        )
        return (xk_final, hs_out, stops_out, xks_out, counts_sum, sk_final, phk_final, *midk_final)

    @staticmethod
    def backward(ctx, g_xk_fin, g_hs, g_stops, g_xks, g_counts, g_sk_fin, g_phk_fin, *g_midk_fin):
        from . import memory as smem
        pool_obj, bkt, K, S, U = ctx.pool_obj, ctx.bkt, ctx.K, ctx.S, ctx.U
        if ctx.gen != pool_obj.gen:
            raise RuntimeError(f"Stale PreLoopBeyondCGPool context in backward (ctx.gen={ctx.gen} != pool.gen={pool_obj.gen})")
        n_kv, n_mid, dv = ctx.n_kv, ctx.n_mid, ctx.dv
        kp = bkt["kp"]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        saved = ctx.saved_tensors
        (on_all, back_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
         laid_flat, ck, sees, wi, wj, ww, back_2d,
         lift, xak, v0k, own) = saved[:19]
        p = 19
        ckpt_midk = saved[p:p + n_mid]; p += n_mid
        kv_u_list = saved[p:p + n_kv]; p += n_kv
        if ctx.has_pk:
            pk, pl_col, compact_flat = saved[p:p + 3]
        else:
            pk = pl_col = compact_flat = None

        if pool_obj.active_seg_id != ctx.seg_id:
            pool_obj.load_invariants(bkt, K, U, lift, ck, sees, wi, wj, ww, back_2d, xak, v0k, kv_u_list)
            pool_obj.active_seg_id = ctx.seg_id

        dev = laid_flat.device
        idt = ckpt_rows.dtype
        A = ckpt_rows.shape[-1]
        offs_laid, o2b_laid = pool_obj.get_bag_meta(K * H, A, idt, dev)
        use_uni = (bkt["g_bwd"] is not None) and ((not ctx.has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
        if ctx.has_pk:
            P = len(pk)
            cdt = compact_flat.dtype
            if not use_uni:
                offs_pk, o2b_pk = pool_obj.get_bag_meta(P * H, A, idt, dev)
                set_rows_all = torch.empty((S, P * H, A), dtype=idt, device=dev)
                set_zv_all = torch.empty((S, P * H, A), dtype=cdt, device=dev)
                set_dg_all = torch.empty((S, P * H, dv), dtype=cdt, device=dev)

        with torch.no_grad():
            z_list = [sb["d_lift"], sb["d_xak"][:kp], bkt["dv0k_buf"], *pool_obj.d_params]
            if K < kp:
                z_list += [
                    sb["g_new"][K:kp], sb["g_hk"][K:kp], sb["g_stop"][K:kp],
                    sb["g_sk_out"][K:kp], sb["g_phk_out"][K:kp], sb["g_xn"][K:kp],
                    sb["d_z_val"][K:kp], *(gm_[K:kp] for gm_ in sb["g_midk_out"]),
                ]
            if USE_FOREACH:
                _foreach_zero_grouped(z_list)
            else:
                for t_ in z_list:
                    t_.zero_()
            for d_ in sb["dkv_u"]:
                d_[:, :U].zero_()
            sb["g_counts"].copy_(g_counts) if g_counts is not None else sb["g_counts"].zero_()

            sb["d_xk"][:K].copy_(g_xk_fin) if g_xk_fin is not None else sb["d_xk"][:K].zero_()
            sb["d_sk"][:K].copy_(g_sk_fin) if g_sk_fin is not None else sb["d_sk"][:K].zero_()
            sb["d_phk"][:K].copy_(g_phk_fin) if g_phk_fin is not None else sb["d_phk"][:K].zero_()
            for i in range(n_mid):
                if g_midk_fin[i] is not None: sb["d_midk"][i][:K].copy_(g_midk_fin[i])
                else: sb["d_midk"][i][:K].zero_()

            g_back_all = torch.empty_like(back_all)
            d_got_all = torch.empty((S, K * H, dv), dtype=laid_flat.dtype, device=dev)
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if ctx.has_pk else None
            g_out_dst = [sb["g_xn"][:K], sb["g_sk_out"][:K], sb["g_phk_out"][:K], *(g[:K] for g in sb["g_midk_out"])]
            d_st_src = [sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K], *(d[:K] for d in sb["d_midk"])]
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            if use_uni:
                g_bwd = bkt["g_bwd"]
                cur_s = torch.cuda.current_stream(dev)
                sb["laid_ptr"].fill_(laid_c.data_ptr())
                sb["k_real"].fill_(K)
                sb["own_col"][:K].copy_(own.to(torch.int64) * ctx.keys)
                _load_pk_into_sb(sb, K, ctx.keys, ctx.has_pk, pk, pl_col.reshape(-1) if ctx.has_pk else None, comp_c)
                for s in range(S - 1, -1, -1):
                    cp_d = [g_back_all[s], *g_out_dst, *st_cur, sb["back"][:K], sb["got_mem"][:K], sb["on"][:K]]
                    cp_s = [sb["d_xk"][:K], *d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), back_all[s], ckpt_got[s], on_all[s]]
                    if g_xks is not None:
                        cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                    else:
                        sb["g_new"][:K].zero_()
                    if g_hs is not None:
                        cp_d.append(sb["g_hk"][:K]); cp_s.append(g_hs[s])
                    else:
                        sb["g_hk"][:K].zero_()
                    if g_stops is not None:
                        cp_d.append(sb["g_stop"][:K]); cp_s.append(g_stops[s])
                    else:
                        sb["g_stop"][:K].zero_()
                    _foreach_copy_grouped(cp_d, cp_s)

                    g_bwd.replay()

                    d_got_all[s].copy_(sb["d_got_mem"][:K].reshape(-1, dv))
                laid_c.record_stream(cur_s)
                if comp_c is not None:
                    comp_c.record_stream(cur_s)
                if ctx.has_pk:
                    own_c_i = own.to(idt)[:, None, None] * ctx.keys
                    zi_all = ckpt_rows.view(S, K, H, A) - own_c_i[None]
                    set_rows_all = (zi_all[:, pk] + pl_col[None]).reshape(S, P * H, A)
                    set_zv_all = ckpt_zv[:, pk].reshape(S, P * H, A).to(cdt)
                    set_dg_all = d_got_all.view(S, K, H, dv)[:, pk].reshape(S, P * H, dv).to(cdt)
            else:
                bkt["ensure_split"]()
                ga_fwd, ga_bwd, gb_fwd, gb_bwd = bkt["ga_fwd"], bkt["ga_bwd"], bkt["gb_fwd"], bkt["gb_bwd"]
                for s in range(S - 1, -1, -1):
                    if USE_FOREACH:
                        cp_d = [g_back_all[s], *g_out_dst, *st_cur, sb["back"][:K]]
                        cp_s = [sb["d_xk"][:K], *d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), back_all[s]]
                        if g_xks is not None:
                            cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                        else:
                            sb["g_new"][:K].zero_()
                        if g_hs is not None:
                            cp_d.append(sb["g_hk"][:K]); cp_s.append(g_hs[s])
                        else:
                            sb["g_hk"][:K].zero_()
                        torch._foreach_copy_(cp_d, cp_s)
                        sb["g_stop"][:K].copy_(g_stops[s]) if g_stops is not None else sb["g_stop"][:K].zero_()
                        sb["on"][:K].copy_(on_all[s])
                        sb["got_mem"][:K].copy_(ckpt_got[s])
                    else:
                        g_back_all[s].copy_(sb["d_xk"][:K])
                        for d_, s_ in zip(g_out_dst, d_st_src):
                            d_.copy_(s_)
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
                bid_i = int(ctx.bag_bid.item())
                bucket = smem._SHARED_REG.require(bid_i)
                bucket.append((
                    ckpt_rows.reshape(-1, A),
                    ckpt_zv.reshape(-1, A),
                    d_got_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(bid_i, list.clear)

            d_compact = None
            g_sets_bag_tok = None
            if ctx.has_pk and ctx.sets_bag_bid is not None:
                sbid_i = int(ctx.sets_bag_bid.item())
                sbkt = smem._SHARED_REG.require(sbid_i)
                sbkt.append((
                    set_rows_all.reshape(-1, A),
                    set_zv_all.reshape(-1, A),
                    set_dg_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(sbid_i, list.clear)
                g_sets_bag_tok = compact_flat.new_zeros(())
            elif ctx.has_pk and ctx.compact_req_grad:
                with torch.enable_grad():
                    ctbl = compact_flat.detach().requires_grad_()
                    got_c = F.embedding_bag(set_rows_all.reshape(-1, A), ctbl, per_sample_weights=set_zv_all.reshape(-1, A), mode="sum")
                    d_compact = torch.autograd.grad(got_c, ctbl, set_dg_all.reshape(-1, dv))[0]

            g_xk0 = sb["d_xk"][:K].clone()
            g_sk0 = sb["d_sk"][:K].clone()
            g_phk0 = sb["d_phk"][:K].clone()
            g_midk0 = tuple(sb["d_midk"][i][:K].clone() for i in range(n_mid))
            g_lift = sb["d_lift"].clone()
            g_xak = sb["d_xak"][:K].clone()
            g_v0k = bkt["dv0k_buf"][:, :, :K].clone()
            g_kv_u = tuple(
                d_[:, :U].transpose(0, 1).to(dtype=ctx.kv_dt, memory_format=torch.contiguous_format)
                for d_ in sb["dkv_u"]
            )
            g_params = _foreach_clone_grouped(pool_obj.d_params) if USE_FOREACH else tuple(dp.clone() for dp in pool_obj.d_params)
            g_bag_tok = laid_flat.new_zeros(()) if ctx.bag_bid is not None else None

        return (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
            g_xk0, g_sk0, g_phk0, g_back_all, g_lift, g_xak, g_v0k, d_compact, g_bag_tok, g_sets_bag_tok,
            *g_kv_u, *g_midk0, *g_params,
        )


def _get_or_capture_pre_bucket(model, kb, U, xk, sk, phk, midk, lift, ck, v0k, kv_u_list, back_2d, got_dt, deep_mode: bool = False):
    attr = "_beyond_pre_cg_pool_deep" if deep_mode else "_beyond_pre_cg_pool"
    pool_obj = getattr(model, attr, None)
    if pool_obj is None:
        pool_obj = PreLoopBeyondCGPool(model, compile_inner=True, dynamic_compile=getattr(model, "_beyond_cg_dynamic", True), deep_mode=deep_mode)
        setattr(model, attr, pool_obj)
    ac_enabled = torch.is_autocast_enabled("cuda")
    ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else xk.dtype
    key = (kb, ac_enabled, ac_dtype)
    pool_obj._check_params_valid()
    if key not in pool_obj.buckets or U > pool_obj.u_cap:
        with torch.no_grad(), torch.autocast("cuda", dtype=ac_dtype, enabled=ac_enabled, cache_enabled=False):
            hm0, _, z0 = model.mem.query_heads(xk[:1][None])
        sample = dict(
            xk=xk, sk=sk, phk=phk, midk=midk, lift=lift, ck=ck, v0k=v0k, kv_u=kv_u_list,
            back_2d=back_2d, got_dt=got_dt, hm_dt=hm0.dtype, zidx_dt=z0[0].dtype, zval_dt=z0[1].dtype,
            z_a=z0[0].shape[-1],
        )
        bkt = pool_obj.get_bucket(kb, ac_enabled, ac_dtype, sample, U)
    else:
        bkt = pool_obj.buckets[key]
    return pool_obj, bkt


def try_beyond_pre_cg(model, x, rows, start, cis, seen, sets, feeds, place, thoughts, points, forced, near, shared,
                      count, xa, free, own_fed, lanes, v0, mid, place_cs, phist, ran, pick, said, aimed, cap,
                      kv_mid=None, shared_feeds=None):
    """Run forced `SLM.beyond()` for `c.mem_pre_loop=True, near=None` via `PreLoopBeyondCGPool` indexed CUDA graphs."""
    from . import fastpaths as _fp
    from .memory import Loaded
    c = model.c
    D = c.max_loops
    top = c.top if cap is None else min(c.top, max(D, int(cap)))
    last = thoughts.shape[1] if thoughts is not None else D - 1
    if (not forced or not x.is_cuda or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or pick is not None or said is not None or aimed is not None or free is not None
            or own_fed is not None or ran is not None or start < model.PASS_HIST - 1
            or model.mem.slow or model.mem.read_h <= 1 or not c.mem_gate or not c.step_gate or not c.mem_pre_loop
            or near is not None or lanes is None or phist is None or xa is None or v0 is None or mid is None
            or shared is None or last < start or len(rows) == 0 or len(rows) > max(BUCKETS)
            or (sets is not None and not isinstance(sets, Loaded))
            or (c.loop_deep_experts > 0 and start < c.loop_deep_from <= last)
            or not model._use_rows_idx(x)):
        if _fp._ACTIVE is not None and x.is_cuda and torch.is_grad_enabled() and c.mem_pre_loop:
            if len(rows) == 0 or last < start:
                _fp.note("beyond_pre_cg", "data_skip", reason="empty", K=len(rows))
            elif len(rows) > max(BUCKETS):
                _fp.note("beyond_pre_cg", "data_skip", reason="K_exceeds_max", K=len(rows), max_K=max(BUCKETS))
            elif not forced or free is not None or own_fed is not None or ran is not None or pick is not None or said is not None or aimed is not None:
                _fp.note("beyond_pre_cg", "data_skip", reason="unforced_or_eval", K=len(rows))
            else:
                reason = (
                    "near_not_none" if near is not None else
                    "no_shared" if shared is None else
                    "no_rows_idx" if not model._use_rows_idx(x) else
                    "sets_not_loaded" if (sets is not None and not isinstance(sets, Loaded)) else
                    "arch_guard"
                )
                _fp.note("beyond_pre_cg", "fallback", reason=reason, K=len(rows))
        return None
    (B, T, _), (b, t), K, lift = x.shape, rows.unbind(1), len(rows), model.passes[D - 1]
    kv_u_list, sees, wi, wj, ww, back_2d = model._windows(x, lift, cis, b, t, v0, mid, xa=xa, kv_mid=kv_mid, indexed=True)
    U = len(kv_u_list[0])
    kb = BeyondCGPool.pick_bucket(K, len(wi))
    if kb is None or U == 0 or U > U_MAX:
        if _fp._ACTIVE is not None:
            reason = "E_exceeds_max" if kb is None else ("U_zero" if U == 0 else "U_exceeds_max")
            _fp.note("beyond_pre_cg", "data_skip", reason=reason, K=K, E=len(wi), U=U, max_U=U_MAX)
        return None
    v0k = v0[b, :, t].transpose(0, 1)[None].contiguous()
    midk = model._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [mm[b, t] for mm in mid]
    xk, ck, xak = x[b, t], cis[t], xa[b, t]
    sk = model._lanes_pick(lanes, b, t, B, T)[0] if isinstance(lanes, tuple) else lanes[b, t]
    phk = model._phist_pick(phist, b, t, B, T)[0] if isinstance(phist, tuple) else phist[b, t]
    own, pairs, _ = model._rows_ready(b, t, seen.shape[1], sets, None)
    laid = seen.flatten(0, 1)
    keys_n, dv = laid.shape[-2:]
    laid_flat = laid.detach().reshape(-1, dv)
    has_pk = isinstance(sets, Loaded) and pairs is not None and len(pairs[0]) > 0
    compact_flat = sets.compact.reshape(-1, dv) if has_pk else None
    pk, pl = pairs if has_pk else (None, None)
    fd_all = (feeds if feeds is not None else model.feeds()) if c.feed else None
    on_all, _, back_all = precompute_on_back(
        model, thoughts, points, start, last, top, b, t, place, place_cs, fd_all, xk.dtype,
        shared_feeds=shared_feeds if fd_all is feeds else None,
    )
    S = last - start + 1
    bag_tok, bag_bid = shared
    sets_bag_tok, sets_bag_bid = sets.shared if (has_pk and getattr(sets, "shared", None) is not None) else (None, None)
    compact_arg = compact_flat.detach() if sets_bag_bid is not None else compact_flat
    deep_mode = bool(c.loop_deep_experts > 0 and start >= c.loop_deep_from)
    prev_pool = getattr(model, "_beyond_pre_cg_pool_deep" if deep_mode else "_beyond_pre_cg_pool", None)
    prev_gen = prev_pool.gen if prev_pool is not None else -1
    prev_ucap = prev_pool.u_cap if prev_pool is not None else 0
    ac_en = torch.is_autocast_enabled("cuda")
    ac_dt = torch.get_autocast_dtype("cuda") if ac_en else xk.dtype
    had_bkt = prev_pool is not None and (kb, ac_en, ac_dt) in prev_pool.buckets and U <= prev_ucap
    pool_obj, bkt = _get_or_capture_pre_bucket(
        model, kb, U, xk, sk, phk, midk, lift, ck, v0k, kv_u_list, back_2d, laid_flat.dtype, deep_mode=deep_mode,
    )
    if bkt is None:
        if _fp._ACTIVE is not None:
            _fp.note("beyond_pre_cg", "fallback", reason="capture_error", K=K, U=U, bucket=kb)
        return None
    if _fp._ACTIVE is not None:
        cg_st = "grew" if (prev_ucap > 0 and pool_obj.u_cap > prev_ucap) else ("replay" if (had_bkt and pool_obj.gen == prev_gen) else "capture")
        _fp.note("beyond_pre_cg", cg_st, K=K, E=len(wi), U=U, bucket=kb, u_cap=pool_obj.u_cap)
        _fp.note("rows_shared", "captured", layers=len(kv_u_list), u_cap=pool_obj.u_cap)
    out = _PreBeyondCGFn.apply(
        pool_obj, bkt, K, S, U, on_all, ck, sees, wi, wj, ww, back_2d, own, laid_flat, keys_n, dv,
        pk, pl, bag_bid, sets_bag_bid,
        xk, sk, phk, back_all, lift, xak, v0k, compact_arg, bag_tok, sets_bag_tok,
        *kv_u_list, *midk, *pool_obj.all_params,
    )
    xk_fin, hs_out, stops_out, xks_out, counts_sum = out[:5]
    if model._reads is not None:
        model._reads.append(counts_sum)
    more = on_all.sum()
    if count is not None:
        count.index_put_((b, t), on_all.sum(0).to(count.dtype), accumulate=True)
    late = (b, t, hs_out, stops_out, on_all) + ((xks_out,) if c.coda else ())
    return x.index_put((b, t), xk_fin.to(x.dtype)), more, late


class _PreRowsTailCGFn(torch.autograd.Function):
    """Multi-pass story `_rows_tail` (`start_r .. D - 1`) replaying shared `PreLoopBeyondCGPool` indexed CUDA graphs.
    Loads per-pass `lifts[s]`, `kv0_all[s]` (`loop[0]` unique-spot KV), and optional Pass-AttnRes mask `hm` while keeping
    `loop[1:]` unique-spot KV and backward accumulators invariant across all `S` passes."""

    @staticmethod
    def forward(ctx, pool_obj, bkt, K, S, U, start_r, cut_k, ck, sees, wi, wj, ww, back_2d, own, laid_flat, keys, dv,
                pk, pl, bag_bid, sets_bag_bid, gdk,
                xk, hk_prev0, stop_prev0, sk, phk, lifts, kv0_all, xak, v0k, compact_flat, bag_tok, sets_bag_tok,
                *wins_mid_params):
        n_loop = len(pool_obj.m.loop)
        n_mid = n_loop - 1
        l0_frozen = kv0_all is None
        n_wins = (n_loop if l0_frozen else n_mid) - (1 if pool_obj.m._mid_mlp_idx() >= 0 else 0)
        wins_rest = wins_mid_params[:n_wins]
        midk = wins_mid_params[n_wins:n_wins + n_mid]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        dev = xk.device
        pool_obj.seg_counter += 1
        seg_id = pool_obj.seg_counter
        pool_obj.load_invariants(bkt, K, U, None, ck, sees, wi, wj, ww, back_2d, xak, v0k, wins_rest if l0_frozen else (None, *wins_rest), gd=gdk)
        pool_obj.active_seg_id = seg_id

        has_pk = pk is not None and len(pk) > 0 and compact_flat is not None
        idt = torch.int32 if (sb["z_idx"].dtype == torch.int32 and laid_flat.shape[0] < (1 << 30)) else torch.int64
        if has_pk and compact_flat.shape[0] >= (1 << 30):
            idt = torch.int64
        own_col = own.to(idt)[:, None, None] * keys
        pl_col = (pl.to(idt)[:, None, None] * keys) if has_pk else None
        A = sb["z_idx"].shape[-1]

        hs_out = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        stops_out = torch.empty((S, K), dtype=torch.float32, device=dev)
        xks_out = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        on_all = torch.empty((S, K), dtype=torch.bool, device=dev)

        ckpt_xk = torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev)
        ckpt_sk = torch.empty((S, K, sk.shape[1], sk.shape[2]), dtype=sk.dtype, device=dev)
        ckpt_phk = torch.empty((S, K, phk.shape[1], phk.shape[2]), dtype=phk.dtype, device=dev)
        ckpt_midk = [torch.empty((S, K, xk.shape[-1]), dtype=xk.dtype, device=dev) for _ in range(n_mid)]
        ckpt_rows = torch.empty((S, K * H, A), dtype=idt, device=dev)
        ckpt_zv = torch.empty((S, K, H, A), dtype=sb["z_val"].dtype, device=dev)
        ckpt_got = torch.empty((S, K, H, dv), dtype=laid_flat.dtype, device=dev)

        use_hm = not pool_obj.m.c.infiloop
        hm_list = [pool_obj.m._phist_mask(start_r + s, dev) for s in range(S)] if use_hm else None

        with torch.no_grad():
            kp = bkt["kp"]
            sb["counts_sum"].zero_()
            sb["back"][:kp].zero_()
            sb["xk"][:K].copy_(xk)
            sb["sk"][:K].copy_(sk)
            sb["phk"][:K].copy_(phk)
            for i in range(n_mid):
                sb["midk"][i][:K].copy_(midk[i])

            use_uni = (bkt["g_fwd"] is not None) and ((not has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if has_pk else None
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            on_k = torch.ones((K,), dtype=torch.bool, device=dev)
            hk_prev = hk_prev0.to(xk.dtype)
            stop_prev = stop_prev0.to(torch.float32)

            if use_uni:
                g_fwd = bkt["g_fwd"]
                cur_s = torch.cuda.current_stream(dev)
                sb["laid_ptr"].fill_(laid_c.data_ptr())
                sb["k_real"].fill_(K)
                sb["own_col"][:K].copy_(own.to(torch.int64) * keys)
                _load_pk_into_sb(sb, K, keys, has_pk, pk, (pl.to(torch.int64) * keys) if has_pk else None, comp_c)
                for s in range(S):
                    cp_d = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), on_all[s], sb["on"][:K], sb["lift"]]
                    cp_s = [*st_cur, on_k, on_k, lifts[s]]
                    if not l0_frozen:
                        cp_d.append(sb["kv_u"][0][:U]); cp_s.append(kv0_all[s])
                    if hm_list is not None:
                        cp_d.append(sb["hm"]); cp_s.append(hm_list[s])
                    _foreach_copy_grouped(cp_d, cp_s)

                    g_fwd.replay()

                    hk_cur = torch.where(on_k[:, None], sb["hk"][:K], hk_prev)
                    stop_cur = torch.where(on_k, sb["sk_stop"][:K], stop_prev)
                    _foreach_copy_grouped(
                        [xks_out[s], hs_out[s], ckpt_zv[s], ckpt_got[s], stops_out[s]],
                        [sb["new"][:K], hk_cur, sb["z_val"][:K], sb["got_mem"][:K], stop_cur],
                    )
                    ckpt_rows[s].copy_(sb["rows_tmp"][:K * H])
                    hk_prev, stop_prev = hk_cur, stop_cur
                    if s < S - 1:
                        on_k = on_k & ~(stop_cur > cut_k)
                laid_c.record_stream(cur_s)
                if comp_c is not None:
                    comp_c.record_stream(cur_s)
            else:
                bkt["ensure_split"]()
                ga_fwd, gb_fwd = bkt["ga_fwd"], bkt["gb_fwd"]
                cdt = compact_flat.dtype if has_pk else laid_c.dtype
                st_nxt = [sb["xn"][:K], sb["sk_out"][:K], sb["phk_out"][:K], *(m[:K] for m in sb["midk_out"])]
                for s in range(S):
                    ck_s = [ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk)]
                    if USE_FOREACH:
                        torch._foreach_copy_(ck_s, st_cur)
                    else:
                        for d_, s_ in zip(ck_s, st_cur):
                            d_.copy_(s_)
                    on_all[s].copy_(on_k)
                    sb["on"][:K].copy_(on_k)
                    sb["lift"].copy_(lifts[s])
                    if not l0_frozen:
                        sb["kv_u"][0][:U].copy_(kv0_all[s])
                    if hm_list is not None:
                        sb["hm"].copy_(hm_list[s])

                    ga_fwd.replay()

                    zi = sb["z_idx"][:K]
                    zv = sb["z_val"][:K]
                    ckpt_zv[s].copy_(zv)
                    zi_i = zi if zi.dtype == idt else zi.to(idt)
                    torch.add(zi_i, own_col, out=ckpt_rows[s].view(K, H, A))
                    rows_s = ckpt_rows[s]
                    gm = F.embedding_bag(rows_s, laid_c, per_sample_weights=zv.flatten(0, 1).to(laid_c.dtype), mode="sum").view(K, H, dv)
                    if has_pk:
                        s_rows = (zi_i[pk] + pl_col).flatten(0, 1)
                        ge = F.embedding_bag(s_rows, compact_flat, per_sample_weights=zv[pk].flatten(0, 1).to(cdt), mode="sum").view(len(pk), H, dv)
                        gm = gm.index_add(0, pk, ge.to(gm.dtype))
                    ckpt_got[s].copy_(gm)
                    sb["got_mem"][:K].copy_(gm)

                    gb_fwd.replay()

                    hk_cur = torch.where(on_k[:, None], sb["hk"][:K], hk_prev)
                    stop_cur = torch.where(on_k, sb["sk_stop"][:K], stop_prev)
                    if USE_FOREACH:
                        torch._foreach_copy_(
                            [xks_out[s], hs_out[s], *st_cur],
                            [sb["new"][:K], hk_cur, *st_nxt],
                        )
                    else:
                        xks_out[s].copy_(sb["new"][:K])
                        hs_out[s].copy_(hk_cur)
                        for d_, s_ in zip(st_cur, st_nxt):
                            d_.copy_(s_)
                    stops_out[s].copy_(stop_cur)
                    hk_prev, stop_prev = hk_cur, stop_cur
                    if s < S - 1:
                        on_k = on_k & ~(stop_cur > cut_k)

            counts_sum = sb["counts_sum"].clone()

        ctx.pool_obj = pool_obj; ctx.bkt = bkt; ctx.K = K; ctx.S = S; ctx.U = U; ctx.start_r = start_r
        ctx.gen = pool_obj.gen; ctx.keys = keys; ctx.dv = dv; ctx.n_loop = n_loop; ctx.n_mid = n_mid; ctx.n_wins = n_wins
        ctx.seg_id = seg_id; ctx.bag_bid = bag_bid; ctx.sets_bag_bid = sets_bag_bid; ctx.has_pk = has_pk
        ctx.compact_req_grad = bool(has_pk and compact_flat.requires_grad)
        ctx.has_gd = gdk is not None
        ctx.l0_frozen = l0_frozen
        ctx.kv_dt = wins_rest[0].dtype if l0_frozen else kv0_all.dtype
        ctx.hk_dt = hk_prev0.dtype; ctx.stop_dt = stop_prev0.dtype
        ctx.save_for_backward(
            on_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
            laid_c, ck, sees, wi, wj, ww, back_2d,
            lifts, xak, v0k, own,
            *ckpt_midk, *wins_rest,
            *(() if l0_frozen else (kv0_all,)),
            *([gdk] if gdk is not None else []),
            *([pk, pl_col, comp_c] if has_pk else []),
        )
        return hs_out, stops_out, xks_out, on_all, counts_sum

    @staticmethod
    def backward(ctx, g_hs, g_stops, g_xks, g_on_all, g_counts):
        from . import memory as smem
        pool_obj, bkt, K, S, U = ctx.pool_obj, ctx.bkt, ctx.K, ctx.S, ctx.U
        if ctx.gen != pool_obj.gen:
            raise RuntimeError(f"Stale PreLoopBeyondCGPool context in _PreRowsTailCGFn.backward (ctx.gen={ctx.gen} != pool.gen={pool_obj.gen})")
        n_loop, n_mid, n_wins, dv = ctx.n_loop, ctx.n_mid, ctx.n_wins, ctx.dv
        kp = bkt["kp"]
        sb = pool_obj.shared_bufs
        H = pool_obj.m.mem.read_h
        saved = ctx.saved_tensors
        (on_all, ckpt_xk, ckpt_sk, ckpt_phk, ckpt_rows, ckpt_zv, ckpt_got,
         laid_flat, ck, sees, wi, wj, ww, back_2d,
         lifts, xak, v0k, own) = saved[:18]
        p = 18
        ckpt_midk = saved[p:p + n_mid]; p += n_mid
        wins_rest = saved[p:p + n_wins]; p += n_wins
        kv0_all = None if ctx.l0_frozen else saved[p]
        if not ctx.l0_frozen:
            p += 1
        gdk = saved[p] if ctx.has_gd else None
        if ctx.has_gd:
            p += 1
        if ctx.has_pk:
            pk, pl_col, compact_flat = saved[p:p + 3]
        else:
            pk = pl_col = compact_flat = None

        if pool_obj.active_seg_id != ctx.seg_id:
            pool_obj.load_invariants(bkt, K, U, None, ck, sees, wi, wj, ww, back_2d, xak, v0k, wins_rest if ctx.l0_frozen else (None, *wins_rest), gd=gdk)
            pool_obj.active_seg_id = ctx.seg_id

        dev = laid_flat.device
        idt = ckpt_rows.dtype
        A = ckpt_rows.shape[-1]
        offs_laid, o2b_laid = pool_obj.get_bag_meta(K * H, A, idt, dev)
        use_uni = (bkt["g_bwd"] is not None) and ((not ctx.has_pk) or (len(pk) <= P_MAX and compact_flat.dtype in (torch.float32, torch.bfloat16)))
        if ctx.has_pk:
            P = len(pk)
            cdt = compact_flat.dtype
            if not use_uni:
                offs_pk, o2b_pk = pool_obj.get_bag_meta(P * H, A, idt, dev)
                set_rows_all = torch.empty((S, P * H, A), dtype=idt, device=dev)
                set_zv_all = torch.empty((S, P * H, A), dtype=cdt, device=dev)
                set_dg_all = torch.empty((S, P * H, dv), dtype=cdt, device=dev)

        use_hm = not pool_obj.m.c.infiloop
        hm_list = [pool_obj.m._phist_mask(ctx.start_r + s, dev) for s in range(S)] if use_hm else None

        with torch.no_grad():
            z_list = [sb["back"][:kp], sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K],
                      *(d[:K] for d in sb["d_midk"]),
                      sb["d_xak"][:kp], bkt["dv0k_buf"], *pool_obj.d_params]
            if K < kp:
                z_list += [
                    sb["g_new"][K:kp], sb["g_hk"][K:kp], sb["g_stop"][K:kp],
                    sb["g_sk_out"][K:kp], sb["g_phk_out"][K:kp], sb["g_xn"][K:kp],
                    sb["d_z_val"][K:kp], *(gm_[K:kp] for gm_ in sb["g_midk_out"]),
                ]
            if USE_FOREACH:
                _foreach_zero_grouped(z_list)
            else:
                for t_ in z_list:
                    t_.zero_()
            for d_ in sb["dkv_u"][0 if ctx.l0_frozen else 1:]:
                d_[:, :U].zero_()
            sb["g_counts"].copy_(g_counts) if g_counts is not None else sb["g_counts"].zero_()

            carry_hk = torch.zeros((K, sb["xk"].shape[-1]), dtype=sb["xk"].dtype, device=dev)
            carry_stop = torch.zeros((K,), dtype=torch.float32, device=dev)
            g_lifts = torch.empty_like(lifts)
            g_kv0_all = None if ctx.l0_frozen else torch.empty_like(kv0_all)
            d_got_all = torch.empty((S, K * H, dv), dtype=laid_flat.dtype, device=dev)
            laid_c = laid_flat.contiguous()
            comp_c = compact_flat.detach().contiguous() if ctx.has_pk else None
            g_out_dst = [sb["g_xn"][:K], sb["g_sk_out"][:K], sb["g_phk_out"][:K], *(g[:K] for g in sb["g_midk_out"])]
            d_st_src = [sb["d_xk"][:K], sb["d_sk"][:K], sb["d_phk"][:K], *(d[:K] for d in sb["d_midk"])]
            st_cur = [sb["xk"][:K], sb["sk"][:K], sb["phk"][:K], *(m[:K] for m in sb["midk"])]
            if use_uni:
                g_bwd = bkt["g_bwd"]
                cur_s = torch.cuda.current_stream(dev)
                sb["laid_ptr"].fill_(laid_c.data_ptr())
                sb["k_real"].fill_(K)
                sb["own_col"][:K].copy_(own.to(torch.int64) * ctx.keys)
                _load_pk_into_sb(sb, K, ctx.keys, ctx.has_pk, pk, pl_col.reshape(-1) if ctx.has_pk else None, comp_c)
                for s in range(S - 1, -1, -1):
                    on_s = on_all[s]
                    tot_hk = carry_hk if g_hs is None else (g_hs[s] + carry_hk)
                    ghk_s = torch.where(on_s[:, None], tot_hk, 0)
                    carry_hk = torch.where(on_s[:, None], 0, tot_hk)
                    tot_st = carry_stop if g_stops is None else (g_stops[s].to(torch.float32) + carry_stop)
                    gst_s = torch.where(on_s, tot_st, 0.0)
                    carry_stop = torch.where(on_s, 0.0, tot_st)

                    cp_d = [*g_out_dst, *st_cur, sb["g_hk"][:K], sb["g_stop"][:K], sb["on"][:K], sb["got_mem"][:K], sb["lift"]]
                    cp_s = [*d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), ghk_s, gst_s, on_s, ckpt_got[s], lifts[s]]
                    if not ctx.l0_frozen:
                        cp_d.append(sb["kv_u"][0][:U]); cp_s.append(kv0_all[s])
                    if g_xks is not None:
                        cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                    else:
                        sb["g_new"][:K].zero_()
                    if hm_list is not None:
                        cp_d.append(sb["hm"]); cp_s.append(hm_list[s])
                    _foreach_copy_grouped(cp_d, cp_s)
                    sb["d_lift"].zero_()
                    if not ctx.l0_frozen:
                        sb["dkv_u"][0][:, :U].zero_()

                    g_bwd.replay()

                    d_got_all[s].copy_(sb["d_got_mem"][:K].reshape(-1, dv))
                    g_lifts[s].copy_(sb["d_lift"])
                    if not ctx.l0_frozen:
                        g_kv0_all[s].copy_(sb["dkv_u"][0][:, :U].transpose(0, 1))
                laid_c.record_stream(cur_s)
                if comp_c is not None:
                    comp_c.record_stream(cur_s)
                if ctx.has_pk:
                    own_c_i = own.to(idt)[:, None, None] * ctx.keys
                    zi_all = ckpt_rows.view(S, K, H, A) - own_c_i[None]
                    set_rows_all = (zi_all[:, pk] + pl_col[None]).reshape(S, P * H, A)
                    set_zv_all = ckpt_zv[:, pk].reshape(S, P * H, A).to(cdt)
                    set_dg_all = d_got_all.view(S, K, H, dv)[:, pk].reshape(S, P * H, dv).to(cdt)
            else:
                bkt["ensure_split"]()
                ga_fwd, ga_bwd, gb_fwd, gb_bwd = bkt["ga_fwd"], bkt["ga_bwd"], bkt["gb_fwd"], bkt["gb_bwd"]
                for s in range(S - 1, -1, -1):
                    on_s = on_all[s]
                    tot_hk = carry_hk if g_hs is None else (g_hs[s] + carry_hk)
                    ghk_s = torch.where(on_s[:, None], tot_hk, 0)
                    carry_hk = torch.where(on_s[:, None], 0, tot_hk)
                    tot_st = carry_stop if g_stops is None else (g_stops[s].to(torch.float32) + carry_stop)
                    gst_s = torch.where(on_s, tot_st, 0.0)
                    carry_stop = torch.where(on_s, 0.0, tot_st)

                    if USE_FOREACH:
                        cp_d = [*g_out_dst, *st_cur, sb["g_hk"][:K]]
                        cp_s = [*d_st_src, ckpt_xk[s], ckpt_sk[s], ckpt_phk[s], *(c[s] for c in ckpt_midk), ghk_s]
                        if g_xks is not None:
                            cp_d.append(sb["g_new"][:K]); cp_s.append(g_xks[s])
                        else:
                            sb["g_new"][:K].zero_()
                        torch._foreach_copy_(cp_d, cp_s)
                    else:
                        for d_, s_ in zip(g_out_dst, d_st_src):
                            d_.copy_(s_)
                        sb["g_new"][:K].copy_(g_xks[s]) if g_xks is not None else sb["g_new"][:K].zero_()
                        sb["g_hk"][:K].copy_(ghk_s)
                        sb["xk"][:K].copy_(ckpt_xk[s])
                        sb["sk"][:K].copy_(ckpt_sk[s])
                        sb["phk"][:K].copy_(ckpt_phk[s])
                        for i in range(n_mid):
                            sb["midk"][i][:K].copy_(ckpt_midk[i][s])
                    sb["g_stop"][:K].copy_(gst_s)
                    sb["on"][:K].copy_(on_s)
                    sb["got_mem"][:K].copy_(ckpt_got[s])
                    sb["lift"].copy_(lifts[s])
                    if not ctx.l0_frozen:
                        sb["kv_u"][0][:U].copy_(kv0_all[s])
                    if hm_list is not None:
                        sb["hm"].copy_(hm_list[s])
                    sb["d_lift"].zero_()
                    if not ctx.l0_frozen:
                        sb["dkv_u"][0][:, :U].zero_()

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
                    g_lifts[s].copy_(sb["d_lift"])
                    if not ctx.l0_frozen:
                        g_kv0_all[s].copy_(sb["dkv_u"][0][:, :U].transpose(0, 1))

            if ctx.bag_bid is not None:
                bid_i = int(ctx.bag_bid.item())
                bucket = smem._SHARED_REG.require(bid_i)
                bucket.append((
                    ckpt_rows.reshape(-1, A),
                    ckpt_zv.reshape(-1, A),
                    d_got_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(bid_i, list.clear)

            d_compact = None
            g_sets_bag_tok = None
            if ctx.has_pk and ctx.sets_bag_bid is not None:
                sbid_i = int(ctx.sets_bag_bid.item())
                sbkt = smem._SHARED_REG.require(sbid_i)
                sbkt.append((
                    set_rows_all.reshape(-1, A),
                    set_zv_all.reshape(-1, A),
                    set_dg_all.reshape(-1, dv),
                ))
                smem._SHARED_REG.arm_cleanup(sbid_i, list.clear)
                g_sets_bag_tok = compact_flat.new_zeros(())
            elif ctx.has_pk and ctx.compact_req_grad:
                with torch.enable_grad():
                    ctbl = compact_flat.detach().requires_grad_()
                    got_c = F.embedding_bag(set_rows_all.reshape(-1, A), ctbl, per_sample_weights=set_zv_all.reshape(-1, A), mode="sum")
                    d_compact = torch.autograd.grad(got_c, ctbl, set_dg_all.reshape(-1, dv))[0]

            g_xk0 = sb["d_xk"][:K].clone()
            g_sk0 = sb["d_sk"][:K].clone()
            g_phk0 = sb["d_phk"][:K].clone()
            g_midk0 = tuple(sb["d_midk"][i][:K].clone() for i in range(n_mid))
            g_xak = sb["d_xak"][:K].clone()
            g_v0k = bkt["dv0k_buf"][:, :, :K].clone()
            g_wins_rest = tuple(
                d_[:, :U].transpose(0, 1).to(dtype=ctx.kv_dt, memory_format=torch.contiguous_format)
                for d_ in sb["dkv_u"][0 if ctx.l0_frozen else 1:]
            )
            g_params = _foreach_clone_grouped(pool_obj.d_params) if USE_FOREACH else tuple(dp.clone() for dp in pool_obj.d_params)
            g_bag_tok = laid_flat.new_zeros(()) if ctx.bag_bid is not None else None

        return (
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
            g_xk0, carry_hk.to(ctx.hk_dt), carry_stop.to(ctx.stop_dt), g_sk0, g_phk0,
            g_lifts, g_kv0_all, g_xak, g_v0k, d_compact, g_bag_tok, g_sets_bag_tok,
            *g_wins_rest, *g_midk0, *g_params,
        )


def try_pre_loop_rows_tail_cg(model, x, h, stop, active, b, t, start_r, D, tie, cis, seen, sets, near,
                              cut, xa, lanes, v0, mid, records, xs, count, shared, phist, kv_mid=None, unstack=False):
    """Run story `_rows_tail` (`start_r .. D - 1`) for `c.mem_pre_loop=True, near=None` via shared `PreLoopBeyondCGPool`."""
    from . import fastpaths as _fp
    from .memory import Loaded
    c = model.c
    K = len(b)
    S = D - start_r
    if (not getattr(model, "rows_tail_cg", True) or not getattr(model, "beyond_cg", False)
            or not x.is_cuda or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or start_r < 1 or S <= 0
            or model.mem.slow or model.mem.read_h <= 1 or not c.mem_gate or not c.step_gate or not c.mem_pre_loop
            or near is not None or lanes is None or phist is None or xa is None or v0 is None or mid is None
            or shared is None or K == 0 or K > max(BUCKETS)
            or (sets is not None and not isinstance(sets, Loaded))
            or (c.loop_deep_experts > 0 and D > c.loop_deep_from)
            or not model._use_rows_idx(x)):
        if _fp._ACTIVE is not None and x.is_cuda and torch.is_grad_enabled() and c.mem_pre_loop:
            reason = (
                "K_exceeds_max" if K > max(BUCKETS) else
                "empty" if (K == 0 or S <= 0) else
                "near_not_none" if near is not None else
                "no_rows_idx" if not model._use_rows_idx(x) else
                "arch_guard"
            )
            _fp.note("rows_tail_cg", "data_skip" if reason in ("K_exceeds_max", "empty") else "fallback", reason=reason, K=K)
        return None
    (B, T, _), n = x.shape, seen.shape[1]
    x_s, cis_s, v0_s, back_2d, wins_rest, sees, wi, wj, ww = model._windows_prep(
        x, xa, cis, b, t, v0, mid, kv_mid=kv_mid, indexed=True,
    )
    U = len(x_s)
    kb = BeyondCGPool.pick_bucket(K, len(wi))
    if kb is None or U == 0 or U > U_MAX:
        if _fp._ACTIVE is not None:
            reason = "E_exceeds_max" if kb is None else ("U_zero" if U == 0 else "U_exceeds_max")
            _fp.note("rows_tail_cg", "data_skip", reason=reason, K=K, E=len(wi), U=U, max_U=U_MAX)
        return None
    lifts = model.passes[start_r:D] + tie  # (S, d)
    l0_frozen = bool(c.loop0_frozen_kv and kv_mid is not None)
    if l0_frozen:
        kv0_all = None
    else:
        kv_fn = getattr(model, "quick_win_kv0_batch", None)
        if kv_fn is not None and U > 1 and S > 1:
            torch._dynamo.maybe_mark_dynamic(x_s, 0)
            torch._dynamo.maybe_mark_dynamic(lifts, 0)
            kv0_all = kv_fn(x_s, lifts, cis_s, v0_s)
        else:
            kv0_all = model._win_kv0_batch(x_s, lifts, cis_s, v0_s)
    own, pairs, _ = model._rows_ready(b, t, n, sets, None)
    laid = seen.flatten(0, 1)
    keys_n, dv = laid.shape[-2:]
    laid_flat = laid.detach().reshape(-1, dv)
    has_pk = isinstance(sets, Loaded) and pairs is not None and len(pairs[0]) > 0
    compact_flat = sets.compact.reshape(-1, dv) if has_pk else None
    pk, pl = pairs if has_pk else (None, None)
    xk, hk_prev, stop_prev = x[b, t], h[b, t], stop[b, t]
    ck, xak = cis[t], xa[b, t]
    v0k = v0[b, :, t].transpose(0, 1)[None].contiguous()
    midk = model._mid_pick(mid, b, t, B, T)[0] if isinstance(mid, tuple) else [mm[b, t] for mm in mid]
    sk = model._lanes_pick(lanes, b, t, B, T)[0] if isinstance(lanes, tuple) else lanes[b, t]
    phk = model._phist_pick(phist, b, t, B, T)[0] if isinstance(phist, tuple) else phist[b, t]
    cut_k = cut.expand(K).clone() if cut.ndim == 0 else cut[b, t]
    gdk = None
    if c.gate_drop > 0 and c.step_gate:
        gdk = model._u1_gdrop[b, t, None] if model._u1_gdrop is not None else b.new_zeros((K, 1), dtype=torch.bool)
    prev_pool = getattr(model, "_beyond_pre_cg_pool", None)
    prev_gen = prev_pool.gen if prev_pool is not None else -1
    prev_ucap = prev_pool.u_cap if prev_pool is not None else 0
    ac_en = torch.is_autocast_enabled("cuda")
    ac_dt = torch.get_autocast_dtype("cuda") if ac_en else xk.dtype
    had_bkt = prev_pool is not None and (kb, ac_en, ac_dt) in prev_pool.buckets and U <= prev_ucap
    pool_obj, bkt = _get_or_capture_pre_bucket(
        model, kb, U, xk, sk, phk, midk, lifts[0], ck, v0k, list(wins_rest) if l0_frozen else [kv0_all[0], *wins_rest], back_2d, laid_flat.dtype,
    )
    if bkt is None:
        if _fp._ACTIVE is not None:
            _fp.note("rows_tail_cg", "fallback", reason="capture_error", K=K, U=U, bucket=kb)
        return None
    if _fp._ACTIVE is not None:
        cg_st = "grew" if (prev_ucap > 0 and pool_obj.u_cap > prev_ucap) else ("replay" if (had_bkt and pool_obj.gen == prev_gen) else "capture")
        _fp.note("rows_tail_cg", cg_st, K=K, E=len(wi), U=U, bucket=kb, u_cap=pool_obj.u_cap)
        _fp.note("rows_shared", "captured", layers=len(wins_rest) if l0_frozen else (1 + len(wins_rest)), u_cap=pool_obj.u_cap)
    bag_tok, bag_bid = shared
    sets_bag_tok, sets_bag_bid = sets.shared if (has_pk and getattr(sets, "shared", None) is not None) else (None, None)
    compact_arg = compact_flat.detach() if sets_bag_bid is not None else compact_flat
    hs_out, stops_out, xks_out, on_all, counts_sum = _PreRowsTailCGFn.apply(
        pool_obj, bkt, K, S, U, start_r, cut_k, ck, sees, wi, wj, ww, back_2d, own, laid_flat, keys_n, dv,
        pk, pl, bag_bid, sets_bag_bid, gdk,
        xk, hk_prev, stop_prev, sk, phk, lifts, kv0_all, xak, v0k, compact_arg, bag_tok, sets_bag_tok,
        *wins_rest, *midk, *pool_obj.all_params,
    )
    if model._reads is not None:
        model._reads.append(counts_sum)
    if count is not None:
        count.index_put_((b, t), on_all.sum(0).to(count.dtype), accumulate=True)
    if unstack:
        x_base, h_base = x, h
        slot_map = torch.full((B, T), -1, dtype=torch.int32, device=x.device)
        slot_map[b, t] = torch.arange(K, dtype=torch.int32, device=x.device)
        for s in range(S):
            stop = stop.index_put((b, t), stops_out[s].to(stop.dtype))
            act_s = active if s == 0 else active.index_put((b, t), on_all[s])
            records.append((("sparse", h_base, hs_out[s].to(h.dtype), b, t, slot_map), stop, act_s))
            if xs is not None:
                xs.append(("sparse", x_base, xks_out[s].to(x.dtype), b, t, slot_map))
        x = x_base.index_put((b, t), xks_out[S - 1].to(x.dtype))
        h = h_base.index_put((b, t), hs_out[S - 1].to(h.dtype))
    else:
        for s in range(S):
            x = x.index_put((b, t), xks_out[s].to(x.dtype))
            h = h.index_put((b, t), hs_out[s].to(h.dtype))
            stop = stop.index_put((b, t), stops_out[s].to(stop.dtype))
            act_s = active if s == 0 else active.index_put((b, t), on_all[s])
            records.append((h, stop, act_s))
            if xs is not None:
                xs.append(x)
    return x, h, stop, on_all.sum()
