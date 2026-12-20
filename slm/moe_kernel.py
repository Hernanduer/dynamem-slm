"""Zero-sync Persistent Triton Fused MoE Routed ReLU^2 Grouped GEMM (`slm::moe_route_sort` & `slm::moe_routed_combine_fwd`/`bwd`).

Why: On Ada Lovelace (`sm_89`, RTX 4080), `torch._grouped_mm` has no native CUTLASS grouped kernel and falls back
to a host-synchronizing `offs.cpu()` + per-expert `aten::mm` loop. Furthermore, naive PyTorch routing + gather/scatter
allocates `(M, D)` `x_s` and `(N, K, D)` `y_r`, casts FP32 expert weights to BF16 on every call, runs CUB radix sort
on 3-bit expert IDs, and falls back to contended BF16 `atomicAdd` `index_select_backward` on both `x2` and `y_s`.

This module eliminates all of those overheads with 100% deterministic, atomic-free, CUDA-Graph-safe Triton kernels:
  - `slm::moe_route_sort`: 1-CTA (M<=512) or 3-kernel (M>512) int32 counting sort -> `(counts, offs, order, inv_order)`
  - Fwd 1: `h[m] = relu(x2[order[m] // K] @ w_fc[e])^2` (direct gather from `x2` -> zero `x_s` allocation or saved tensor)
  - Fwd 2: `y_s[m] = h[m] @ w_out[e]`
  - Fwd 3: `y_r[n] = sum_k top_w[n, k] * y_s[inv_order[n, k]]` (zero `(N, K, D)` `y_r` allocation)
  - Bwd 0: `dy_s[m] = dy[order[m] // K] * top_w_flat[order[m]]` + `d_top_w_flat[order[m]] = dot(dy, y_s[m])` (zero atomics)
  - Bwd 1: `dW_out = h^T @ dy_s` (coalesced `tl.trans(h)` loads, FP32 accumulators)
  - Bwd 2: `dZ = (dy_s @ w_out^T) * (2 * sqrt(h))` (fused ReLU^2 backward in FP32 registers)
  - Bwd 3: `dW_fc = x2[order // K]^T @ dZ` (coalesced gather + `tl.trans`, zero `x_s` tensor)
  - Bwd 4: `dX_s = dZ @ w_fc^T`
  - Bwd 5: `dX2[n] = sum_k dX_s[inv_order[n, k]]` (zero-atomic deterministic gather-sum)
Small-M (`M <= 512`, e.g. `PreLoopBeyondCGPool` `kp in {16..128}`) uses exact `(E, num_n)` `BLOCK_M=16` dispatch
(1-instruction exit for empty experts, 4x less tile padding). Pre-cast BF16 weight shadow buffers (`w_fc_cast`,
`w_out_cast`) eliminate redundant FP32->BF16 weight copies across all loop passes while keeping FP32 grad accumulation.
"""
import torch
import triton
import triton.language as tl

from .shared_bwd import BucketRegistry

_MOE_DW_REG = BucketRegistry("moe_dw")
_CK_CACHE: dict[tuple, tuple] = {}


def _run_ck(key: tuple, jit_fn, gx: int, gy: int, gz: int, stream: int, args: tuple, kwargs: dict):
    """Direct C-extension Triton `CompiledKernel.run` cache (bypasses ~6-10us/call Python JITFunction dispatch)."""
    entry = _CK_CACHE.get(key)
    if entry is not None:
        entry[0](gx, gy, gz, stream, entry[1], entry[2], None, None, None, *args)
        return
    ck = jit_fn[(gx, gy, gz)](*args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        _CK_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)


def _s_sig(s: int) -> int:
    return 2 if s == 1 else (1 if (s & 15) == 0 else 0)


# ---------------------------------------------------------------------------
# 1. Zero-sync int32 Triton counting sort (`slm::moe_route_sort`)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _route_sort_small_kernel(
    flat_e_ptr, counts_ptr, offs_ptr, order_ptr, inv_order_ptr,
    M, E: tl.constexpr, BLOCK_M: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    valid = offs_m < M
    e_id = tl.load(flat_e_ptr + offs_m, mask=valid, other=E).to(tl.int32)
    cum = 0
    pos = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for e in tl.static_range(E):
        is_e = (e_id == e) & valid
        is_i = is_e.to(tl.int32)
        cnt_e = tl.sum(is_i, axis=0)
        rank_e = tl.cumsum(is_i, axis=0) - 1
        pos = tl.where(is_e, cum + rank_e, pos)
        tl.store(counts_ptr + e, cnt_e)
        cum += cnt_e
        tl.store(offs_ptr + e, cum)
    tl.store(inv_order_ptr + offs_m, pos, mask=valid)
    tl.store(order_ptr + pos, offs_m, mask=valid)


@triton.jit(do_not_specialize=["M"])
def _route_sort_chunked2_kernel(
    flat_e_ptr, counts_ptr, offs_ptr, order_ptr, inv_order_ptr,
    M, E: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Single-CTA 2-pass chunked counting sort for power-of-2 E <= 16 and M <= 8192 (1 launch, 0 temp allocs)."""
    offs_m = tl.arange(0, BLOCK_M)
    e_ids = tl.arange(0, E)
    cnt = tl.zeros((E,), dtype=tl.int32)
    for m0 in range(0, M, BLOCK_M):
        cur = m0 + offs_m
        valid = cur < M
        eid = tl.load(flat_e_ptr + cur, mask=valid, other=E).to(tl.int32)
        match = (eid[:, None] == e_ids[None, :]) & valid[:, None]
        cnt += tl.sum(match.to(tl.int32), axis=0)
    off = tl.cumsum(cnt, axis=0)
    tl.store(counts_ptr + e_ids, cnt)
    tl.store(offs_ptr + e_ids, off)
    base = off - cnt
    for m0 in range(0, M, BLOCK_M):
        cur = m0 + offs_m
        valid = cur < M
        eid = tl.load(flat_e_ptr + cur, mask=valid, other=E).to(tl.int32)
        match = (eid[:, None] == e_ids[None, :]) & valid[:, None]
        mi = match.to(tl.int32)
        rk = tl.cumsum(mi, axis=0) - 1
        pos = tl.sum(tl.where(match, base[None, :] + rk, 0), axis=1)
        tl.store(inv_order_ptr + cur, pos, mask=valid)
        tl.store(order_ptr + pos, cur, mask=valid)
        base += tl.sum(mi, axis=0)


@triton.jit(do_not_specialize=["M"])
def _route_hist_kernel(
    flat_e_ptr, hist_ptr, M,
    E: tl.constexpr, BLOCK_M: tl.constexpr,
):
    blk = tl.program_id(0)
    offs_m = blk * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = offs_m < M
    e_id = tl.load(flat_e_ptr + offs_m, mask=valid, other=E).to(tl.int32)
    for e in tl.static_range(E):
        cnt_e = tl.sum(((e_id == e) & valid).to(tl.int32), axis=0)
        tl.store(hist_ptr + blk * E + e, cnt_e)


@triton.jit(do_not_specialize=["N_BLKS"])
def _route_scan_kernel(
    hist_ptr, blk_base_ptr, counts_ptr, offs_ptr,
    N_BLKS, E: tl.constexpr, BLOCK_B: tl.constexpr,
):
    b_offs = tl.arange(0, BLOCK_B)
    b_mask = b_offs < N_BLKS
    cum = 0
    for e in tl.static_range(E):
        h_e = tl.load(hist_ptr + b_offs * E + e, mask=b_mask, other=0)
        tot_e = tl.sum(h_e, axis=0)
        ex_e = tl.cumsum(h_e, axis=0) - h_e
        tl.store(blk_base_ptr + b_offs * E + e, cum + ex_e, mask=b_mask)
        tl.store(counts_ptr + e, tot_e)
        cum += tot_e
        tl.store(offs_ptr + e, cum)


@triton.jit(do_not_specialize=["M"])
def _route_scatter_kernel(
    flat_e_ptr, blk_base_ptr, order_ptr, inv_order_ptr, M,
    E: tl.constexpr, BLOCK_M: tl.constexpr,
):
    blk = tl.program_id(0)
    offs_m = blk * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = offs_m < M
    e_id = tl.load(flat_e_ptr + offs_m, mask=valid, other=E).to(tl.int32)
    pos = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for e in tl.static_range(E):
        is_e = (e_id == e) & valid
        rank_e = tl.cumsum(is_e.to(tl.int32), axis=0) - 1
        base_e = tl.load(blk_base_ptr + blk * E + e)
        pos = tl.where(is_e, base_e + rank_e, pos)
    tl.store(inv_order_ptr + offs_m, pos, mask=valid)
    tl.store(order_ptr + pos, offs_m, mask=valid)


def _run_route_sort(
    flat_e: torch.Tensor, E: int, stream: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not flat_e.is_contiguous():
        flat_e = flat_e.contiguous()
    M = flat_e.numel()
    dev = flat_e.device
    counts = torch.empty((E,), device=dev, dtype=torch.int32)
    offs = torch.empty((E,), device=dev, dtype=torch.int32)
    order = torch.empty((M,), device=dev, dtype=torch.int32)
    inv_order = torch.empty((M,), device=dev, dtype=torch.int32)
    if M == 0:
        counts.zero_()
        offs.zero_()
        return counts, offs, order, inv_order
    if stream is None:
        stream = torch.cuda.current_stream(dev).cuda_stream
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    fe_al = (flat_e.data_ptr() & 15) == 0
    if E <= 16 and (E & (E - 1)) == 0 and M <= 8192:
        if M <= 256:
            bm, nw = 128, 4
        else:
            bm, nw = 512, 8
        key = ("sort_c2", dev_idx, flat_e.dtype, fe_al, E, bm, nw)
        _run_ck(
            key, _route_sort_chunked2_kernel, 1, 1, 1, stream,
            (flat_e, counts, offs, order, inv_order, M),
            dict(E=E, BLOCK_M=bm, num_warps=nw),
        )
        return counts, offs, order, inv_order
    if E <= 16 and M <= 512:
        bm = max(32, triton.next_power_of_2(M))
        nw = 2 if bm <= 128 else 4
        key = ("sort_sm", dev_idx, flat_e.dtype, fe_al, E, bm, nw)
        _run_ck(
            key, _route_sort_small_kernel, 1, 1, 1, stream,
            (flat_e, counts, offs, order, inv_order, M),
            dict(E=E, BLOCK_M=bm, num_warps=nw),
        )
        return counts, offs, order, inv_order
    if E <= 16:
        bm = 2048 if M >= 16384 else 1024
        n_blks = triton.cdiv(M, bm)
        hist = torch.empty((n_blks, E), device=dev, dtype=torch.int32)
        _run_ck(
            ("sort_hist", dev_idx, flat_e.dtype, fe_al, E, bm),
            _route_hist_kernel, n_blks, 1, 1, stream,
            (flat_e, hist, M),
            dict(E=E, BLOCK_M=bm, num_warps=4),
        )
        blk_base = torch.empty((n_blks, E), device=dev, dtype=torch.int32)
        if n_blks <= 1024:
            bb = max(16, triton.next_power_of_2(n_blks))
            _run_ck(
                ("sort_scan", dev_idx, E, bb),
                _route_scan_kernel, 1, 1, 1, stream,
                (hist, blk_base, counts, offs, n_blks),
                dict(E=E, BLOCK_B=bb, num_warps=4),
            )
        else:
            counts.copy_(hist.sum(dim=0, dtype=torch.int32))
            offs.copy_(counts.cumsum(0, dtype=torch.int32))
            ex_e = offs - counts
            ex_b = hist.cumsum(0, dtype=torch.int32) - hist
            blk_base.copy_(ex_b + ex_e.unsqueeze(0))
        _run_ck(
            ("sort_scat", dev_idx, flat_e.dtype, fe_al, E, bm),
            _route_scatter_kernel, n_blks, 1, 1, stream,
            (flat_e, blk_base, order, inv_order, M),
            dict(E=E, BLOCK_M=bm, num_warps=4),
        )
        return counts, offs, order, inv_order
    # General fallback for E > 16
    e_idx = torch.arange(E, device=dev, dtype=flat_e.dtype)
    counts.copy_((flat_e.unsqueeze(1) == e_idx).sum(dim=0, dtype=torch.int32))
    offs.copy_(counts.cumsum(0, dtype=torch.int32))
    ord64 = flat_e.to(torch.uint8 if E <= 256 else torch.int32).argsort()
    order.copy_(ord64.to(torch.int32))
    inv_order.scatter_(0, ord64, torch.arange(M, device=dev, dtype=torch.int32))
    return counts, offs, order, inv_order


@torch.library.custom_op("slm::moe_route_sort", mutates_args=())
def _moe_route_sort_op(flat_e: torch.Tensor, E: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_route_sort(flat_e, E)


@_moe_route_sort_op.register_fake
def _(flat_e: torch.Tensor, E: int):
    M = flat_e.numel()
    dev = flat_e.device
    return (
        torch.empty((E,), device=dev, dtype=torch.int32),
        torch.empty((E,), device=dev, dtype=torch.int32),
        torch.empty((M,), device=dev, dtype=torch.int32),
        torch.empty((M,), device=dev, dtype=torch.int32),
    )


def moe_route_sort(top_idx: torch.Tensor, E: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync int32 Triton counting sort for expert routing `top_idx (N, K)` -> `(counts, offs, order, inv_order)`."""
    return _moe_route_sort_op(top_idx.reshape(-1), E)


# ---------------------------------------------------------------------------
# 2. Grouped GEMM kernels (persistent large-M + exact (E, num_n) small-M)
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_gemm_fwd_kernel(
    A_ptr, B_ptr, C_ptr, offs_ptr, order_ptr,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn,
    E: tl.constexpr, N_DIM: tl.constexpr, K_DIM: tl.constexpr,
    K_TOP: tl.constexpr, GATHER_A: tl.constexpr, ACT_RELU2: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N_DIM, BLOCK_N)
    tile_idx = pid
    cum_tiles = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        num_m = tl.cdiv(m_len, BLOCK_M)
        e_tiles = num_m * num_n
        while tile_idx >= cum_tiles and tile_idx < cum_tiles + e_tiles:
            local = tile_idx - cum_tiles
            pid_m = local // num_n
            pid_n = local % num_n
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            m_mask = offs_m[:, None] < m_len
            if GATHER_A:
                row_idx = tl.load(order_ptr + m_start + offs_m, mask=offs_m < m_len, other=0) // K_TOP
                a_ptrs = A_ptr + row_idx[:, None] * stride_am + offs_k[None, :] * stride_ak
            else:
                a_ptrs = A_ptr + (m_start + offs_m[:, None]) * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = B_ptr + e * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            n_mask = offs_n[None, :] < N_DIM
            for k in range(0, K_DIM, BLOCK_K):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                    if EVEN_N:
                        b = tl.load(b_ptrs)
                    else:
                        b = tl.load(b_ptrs, mask=n_mask, other=0.0)
                else:
                    k_mask_a = (k + offs_k[None, :]) < K_DIM
                    k_mask_b = (k + offs_k[:, None]) < K_DIM
                    a = tl.load(a_ptrs, mask=m_mask & k_mask_a, other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask_b & n_mask, other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            if ACT_RELU2:
                r = tl.maximum(acc, 0.0)
                acc = r * r
            c_ptrs = C_ptr + (m_start + offs_m[:, None]) * stride_cm + offs_n[None, :] * stride_cn
            if EVEN_N:
                tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask)
            else:
                tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask & n_mask)
            tile_idx += NUM_SMS
        cum_tiles += e_tiles


@triton.jit
def _grouped_gemm_fwd_small_kernel(
    A_ptr, B_ptr, C_ptr, offs_ptr, order_ptr,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn,
    N_DIM: tl.constexpr, K_DIM: tl.constexpr,
    K_TOP: tl.constexpr, GATHER_A: tl.constexpr, ACT_RELU2: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Exact `(E, num_n)` small-M dispatch (`M <= 512`): 1-cycle exit on empty experts, 4x less BLOCK_M padding."""
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    m_end = tl.load(offs_ptr + e)
    m_len = m_end - m_start
    if m_len <= 0:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n[None, :] < N_DIM
    b_base = B_ptr + e * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for m0 in range(0, m_len, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m[:, None] < m_len
        if GATHER_A:
            flat_pos = tl.load(order_ptr + m_start + offs_m, mask=offs_m < m_len, other=0)
            row_idx = (flat_pos >> 1) if K_TOP == 2 else (flat_pos // K_TOP)
            a_ptrs = A_ptr + row_idx[:, None] * stride_am + offs_k[None, :] * stride_ak
        else:
            a_ptrs = A_ptr + (m_start + offs_m[:, None]) * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_base
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K_DIM, BLOCK_K):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                b = tl.load(b_ptrs) if EVEN_N else tl.load(b_ptrs, mask=n_mask, other=0.0)
            else:
                k_mask_a = (k + offs_k[None, :]) < K_DIM
                k_mask_b = (k + offs_k[:, None]) < K_DIM
                a = tl.load(a_ptrs, mask=m_mask & k_mask_a, other=0.0)
                b = tl.load(b_ptrs, mask=k_mask_b & n_mask, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if ACT_RELU2:
            r = tl.maximum(acc, 0.0)
            acc = r * r
        c_ptrs = C_ptr + (m_start + offs_m[:, None]) * stride_cm + offs_n[None, :] * stride_cn
        if EVEN_N:
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask)
        else:
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask & n_mask)


@triton.jit
def _grouped_gemm_dx_relu2bwd_kernel(
    A_ptr, B_ptr, H_ptr, C_ptr, offs_ptr,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_hm, stride_hn,
    stride_cm, stride_cn,
    E: tl.constexpr, N_DIM: tl.constexpr, K_DIM: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Fused `dZ = (dY_s @ w_out^T) * (2 * sqrt(max(h, 0)))` in FP32 registers."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N_DIM, BLOCK_N)
    tile_idx = pid
    cum_tiles = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        num_m = tl.cdiv(m_len, BLOCK_M)
        e_tiles = num_m * num_n
        while tile_idx >= cum_tiles and tile_idx < cum_tiles + e_tiles:
            local = tile_idx - cum_tiles
            pid_m = local // num_n
            pid_n = local % num_n
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            a_ptrs = A_ptr + (m_start + offs_m[:, None]) * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = B_ptr + e * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            m_mask = offs_m[:, None] < m_len
            n_mask = offs_n[None, :] < N_DIM
            for k in range(0, K_DIM, BLOCK_K):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                    b = tl.load(b_ptrs) if EVEN_N else tl.load(b_ptrs, mask=n_mask, other=0.0)
                else:
                    k_mask_a = (k + offs_k[None, :]) < K_DIM
                    k_mask_b = (k + offs_k[:, None]) < K_DIM
                    a = tl.load(a_ptrs, mask=m_mask & k_mask_a, other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask_b & n_mask, other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            h_ptrs = H_ptr + (m_start + offs_m[:, None]) * stride_hm + offs_n[None, :] * stride_hn
            h_val = tl.load(h_ptrs, mask=m_mask if EVEN_N else (m_mask & n_mask), other=0.0).to(tl.float32)
            dz = acc * (2.0 * tl.sqrt(tl.maximum(h_val, 0.0)))
            c_ptrs = C_ptr + (m_start + offs_m[:, None]) * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, dz.to(C_ptr.dtype.element_ty), mask=m_mask if EVEN_N else (m_mask & n_mask))
            tile_idx += NUM_SMS
        cum_tiles += e_tiles


@triton.jit
def _grouped_gemm_dx_relu2bwd_small_kernel(
    A_ptr, B_ptr, H_ptr, C_ptr, offs_ptr,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_hm, stride_hn,
    stride_cm, stride_cn,
    N_DIM: tl.constexpr, K_DIM: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    m_end = tl.load(offs_ptr + e)
    m_len = m_end - m_start
    if m_len <= 0:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n[None, :] < N_DIM
    b_base = B_ptr + e * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for m0 in range(0, m_len, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m[:, None] < m_len
        a_ptrs = A_ptr + (m_start + offs_m[:, None]) * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_base
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K_DIM, BLOCK_K):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                b = tl.load(b_ptrs) if EVEN_N else tl.load(b_ptrs, mask=n_mask, other=0.0)
            else:
                k_mask_a = (k + offs_k[None, :]) < K_DIM
                k_mask_b = (k + offs_k[:, None]) < K_DIM
                a = tl.load(a_ptrs, mask=m_mask & k_mask_a, other=0.0)
                b = tl.load(b_ptrs, mask=k_mask_b & n_mask, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        h_ptrs = H_ptr + (m_start + offs_m[:, None]) * stride_hm + offs_n[None, :] * stride_hn
        h_val = tl.load(h_ptrs, mask=m_mask if EVEN_N else (m_mask & n_mask), other=0.0).to(tl.float32)
        dz = acc * (2.0 * tl.sqrt(tl.maximum(h_val, 0.0)))
        c_ptrs = C_ptr + (m_start + offs_m[:, None]) * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, dz.to(C_ptr.dtype.element_ty), mask=m_mask if EVEN_N else (m_mask & n_mask))


@triton.jit
def _grouped_gemm_dw_kernel(
    A_ptr, B_ptr, C_ptr, offs_ptr, order_ptr,
    stride_am, stride_ak,
    stride_bm, stride_bn,
    stride_ce, stride_ck, stride_cn,
    K_DIM: tl.constexpr, N_DIM: tl.constexpr,
    K_TOP: tl.constexpr, GATHER_A: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    ACCUM: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Per-expert `dW[e] = A[s:e]^T @ B[s:e]` (or `dW[e] += ...` when `ACCUM=True`, skipping empty experts)."""
    e = tl.program_id(0)
    tile = tl.program_id(1)
    num_n = tl.cdiv(N_DIM, BLOCK_N)
    pid_k = tile // num_n
    pid_n = tile % num_n
    m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    m_end = tl.load(offs_ptr + e)
    m_len = m_end - m_start
    if ACCUM and m_len == 0:
        return
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    k_mask = offs_k[None, :] < K_DIM
    n_mask = offs_n[None, :] < N_DIM
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m in range(0, m_len, BLOCK_M):
        cur_m = m + offs_m
        m_mask = cur_m[:, None] < m_len
        if GATHER_A:
            flat_pos = tl.load(order_ptr + m_start + cur_m, mask=cur_m < m_len, other=0)
            row_idx = (flat_pos >> 1) if K_TOP == 2 else (flat_pos // K_TOP)
            a_ptrs = A_ptr + row_idx[:, None] * stride_am + offs_k[None, :] * stride_ak
        else:
            a_ptrs = A_ptr + (m_start + cur_m[:, None]) * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + (m_start + cur_m[:, None]) * stride_bm + offs_n[None, :] * stride_bn
        a_t = tl.load(a_ptrs, mask=m_mask if EVEN_K else (m_mask & k_mask), other=0.0)
        b = tl.load(b_ptrs, mask=m_mask if EVEN_N else (m_mask & n_mask), other=0.0)
        acc = tl.dot(tl.trans(a_t), b, acc)
    c_ptrs = C_ptr + e * stride_ce + offs_k[:, None] * stride_ck + offs_n[None, :] * stride_cn
    if ACCUM:
        if EVEN_K and EVEN_N:
            acc = acc + tl.load(c_ptrs).to(tl.float32)
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))
        else:
            cmask = (offs_k[:, None] < K_DIM) & n_mask
            acc = acc + tl.load(c_ptrs, mask=cmask, other=0.0).to(tl.float32)
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=cmask)
    else:
        if EVEN_K and EVEN_N:
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))
        else:
            tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=(offs_k[:, None] < K_DIM) & n_mask)


# ---------------------------------------------------------------------------
# 3. Atomic-free routed combine (fwd) & uncombine / gather-sum (bwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N"])
def _moe_combine_fwd_kernel(
    ys_ptr, w_ptr, inv_ptr, out_ptr,
    stride_ysm, stride_wn, stride_on,
    N, D: tl.constexpr, K_TOP: tl.constexpr, BLOCK_D: tl.constexpr,
):
    n = tl.program_id(0)
    if n >= N:
        return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in tl.static_range(K_TOP):
        m_idx = tl.load(inv_ptr + n * K_TOP + k)
        wk = tl.load(w_ptr + n * stride_wn + k).to(tl.float32)
        yk = tl.load(ys_ptr + m_idx * stride_ysm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += wk * yk
    tl.store(out_ptr + n * stride_on + offs_d, acc.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["N"])
def _moe_combine_bwd_kernel(
    dy_ptr, ys_ptr, w_ptr, inv_ptr, dys_ptr, dw_ptr,
    stride_dyn, stride_ysm, stride_wn, stride_dysm, stride_dwn,
    N, D: tl.constexpr, K_TOP: tl.constexpr, NEED_W: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Token-centric combine backward: loads `dy[n]` once contiguously and writes `dw[n, k]` contiguously (zero atomics)."""
    n = tl.program_id(0)
    if n >= N:
        return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    dy = tl.load(dy_ptr + n * stride_dyn + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    for k in tl.static_range(K_TOP):
        m_idx = tl.load(inv_ptr + n * K_TOP + k)
        wk = tl.load(w_ptr + n * stride_wn + k).to(tl.float32)
        tl.store(dys_ptr + m_idx * stride_dysm + offs_d, (dy * wk).to(dys_ptr.dtype.element_ty), mask=d_mask)
        if NEED_W:
            ys = tl.load(ys_ptr + m_idx * stride_ysm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            dw = tl.sum(dy * ys, axis=0)
            tl.store(dw_ptr + n * stride_dwn + k, dw.to(dw_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["N"])
def _moe_gather_sum_dx_kernel(
    dxs_ptr, inv_ptr, dx2_ptr,
    stride_dxsm, stride_dx2n,
    N, D: tl.constexpr, K_TOP: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Zero-atomic deterministic `dx2[n] = sum_{k=0..K-1} dxs[inv_order[n*K + k]]`."""
    n = tl.program_id(0)
    if n >= N:
        return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in tl.static_range(K_TOP):
        m_idx = tl.load(inv_ptr + n * K_TOP + k)
        acc += tl.load(dxs_ptr + m_idx * stride_dxsm + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(dx2_ptr + n * stride_dx2n + offs_d, acc.to(dx2_ptr.dtype.element_ty), mask=d_mask)


# ---------------------------------------------------------------------------
# 4. Launchers & Custom Ops
# ---------------------------------------------------------------------------


_NUM_SMS: dict[int, int] = {}


def _num_sms(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _NUM_SMS.get(idx)
    if n is None:
        n = _NUM_SMS[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    return n


def _tile_cfg(M: int, N_DIM: int):
    if M >= 4096 and N_DIM >= 128:
        return 128, 128, 32, 8, 3
    if N_DIM >= 128:
        return 64, 128, 32, 4, 3
    return 64, 64, 32, 4, 3


def _launch_fwd(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor,
    act_relu2: bool, order: torch.Tensor | None = None, k_top: int = 1, M_override: int | None = None,
    stream: int | None = None,
) -> torch.Tensor:
    M = a.shape[0] if M_override is None else M_override
    K_DIM = a.shape[1]
    E, _, N_DIM = b.shape
    dev = a.device
    out = torch.empty((M, N_DIM), device=dev, dtype=a.dtype)
    if M == 0:
        return out
    if stream is None:
        stream = torch.cuda.current_stream(dev).cuda_stream
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    gather_a = order is not None
    ord_arg = order if gather_a else offs
    al = ((a.data_ptr() | b.data_ptr() | offs.data_ptr() | ord_arg.data_ptr()) & 15) == 0
    s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1, s_b2 = b.stride(0), b.stride(1), b.stride(2)
    s_o0, s_o1 = out.stride(0), out.stride(1)
    ssig = (_s_sig(s_a0), _s_sig(s_a1), _s_sig(s_b0), _s_sig(s_b1), _s_sig(s_b2), _s_sig(s_o0), _s_sig(s_o1))
    args = (a, b, out, offs, ord_arg, s_a0, s_a1, s_b0, s_b1, s_b2, s_o0, s_o1)
    if M <= 512:
        bm, bn, bk, nw, ns = 16, 64, 64, 4, 1
        ek, en = (K_DIM % bk == 0), (N_DIM % bn == 0)
        key = ("fwd_sm", dev_idx, a.dtype, b.dtype, al, ssig, N_DIM, K_DIM, k_top, gather_a, act_relu2, ek, en, bm, bn, bk, nw, ns)
        _run_ck(
            key, _grouped_gemm_fwd_small_kernel, E, triton.cdiv(N_DIM, bn), 1, stream, args,
            dict(N_DIM=N_DIM, K_DIM=K_DIM, K_TOP=k_top, GATHER_A=gather_a, ACT_RELU2=act_relu2,
                 EVEN_K=ek, EVEN_N=en, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns),
        )
        return out
    bm, bn, bk, nw, ns = _tile_cfg(M, N_DIM)
    sms = _num_sms(dev)
    ek, en = (K_DIM % bk == 0), (N_DIM % bn == 0)
    key = ("fwd", dev_idx, a.dtype, b.dtype, al, ssig, E, N_DIM, K_DIM, k_top, gather_a, act_relu2, ek, en, bm, bn, bk, sms, nw, ns)
    _run_ck(
        key, _grouped_gemm_fwd_kernel, sms, 1, 1, stream, args,
        dict(E=E, N_DIM=N_DIM, K_DIM=K_DIM, K_TOP=k_top, GATHER_A=gather_a, ACT_RELU2=act_relu2,
             EVEN_K=ek, EVEN_N=en, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_SMS=sms, num_warps=nw, num_stages=ns),
    )
    return out


def _launch_dx_relu2bwd(
    dy: torch.Tensor, b_t: torch.Tensor, h: torch.Tensor, offs: torch.Tensor,
    stream: int | None = None,
) -> torch.Tensor:
    M, K_DIM = dy.shape
    E, _, N_DIM = b_t.shape
    dev = dy.device
    dz = torch.empty((M, N_DIM), device=dev, dtype=dy.dtype)
    if M == 0:
        return dz
    if stream is None:
        stream = torch.cuda.current_stream(dev).cuda_stream
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    al = ((dy.data_ptr() | b_t.data_ptr() | h.data_ptr() | offs.data_ptr()) & 15) == 0
    s_a0, s_a1 = dy.stride(0), dy.stride(1)
    s_b0, s_b1, s_b2 = b_t.stride(0), b_t.stride(1), b_t.stride(2)
    s_h0, s_h1 = h.stride(0), h.stride(1)
    s_c0, s_c1 = dz.stride(0), dz.stride(1)
    ssig = (_s_sig(s_a0), _s_sig(s_a1), _s_sig(s_b0), _s_sig(s_b1), _s_sig(s_b2), _s_sig(s_h0), _s_sig(s_h1), _s_sig(s_c0), _s_sig(s_c1))
    args = (dy, b_t, h, dz, offs, s_a0, s_a1, s_b0, s_b1, s_b2, s_h0, s_h1, s_c0, s_c1)
    if M <= 512:
        bm, bn, bk, nw, ns = 16, 64, 64, 4, 1
        ek, en = (K_DIM % bk == 0), (N_DIM % bn == 0)
        key = ("dz_sm", dev_idx, dy.dtype, b_t.dtype, h.dtype, al, ssig, N_DIM, K_DIM, ek, en, bm, bn, bk, nw, ns)
        _run_ck(
            key, _grouped_gemm_dx_relu2bwd_small_kernel, E, triton.cdiv(N_DIM, bn), 1, stream, args,
            dict(N_DIM=N_DIM, K_DIM=K_DIM, EVEN_K=ek, EVEN_N=en, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns),
        )
        return dz
    bm, bn, bk, nw, ns = _tile_cfg(M, N_DIM)
    sms = _num_sms(dev)
    ek, en = (K_DIM % bk == 0), (N_DIM % bn == 0)
    key = ("dz", dev_idx, dy.dtype, b_t.dtype, h.dtype, al, ssig, E, N_DIM, K_DIM, ek, en, bm, bn, bk, sms, nw, ns)
    _run_ck(
        key, _grouped_gemm_dx_relu2bwd_kernel, sms, 1, 1, stream, args,
        dict(E=E, N_DIM=N_DIM, K_DIM=K_DIM, EVEN_K=ek, EVEN_N=en, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_SMS=sms, num_warps=nw, num_stages=ns),
    )
    return dz


def _launch_dw(
    a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, out_dtype: torch.dtype,
    order: torch.Tensor | None = None, k_top: int = 1, stream: int | None = None,
    accum_out: torch.Tensor | None = None,
) -> torch.Tensor:
    E = offs.shape[0]
    M = b.shape[0]
    K_DIM = a.shape[1]
    N_DIM = b.shape[1]
    dev = a.device
    accum = accum_out is not None
    out = accum_out if accum else torch.empty((E, K_DIM, N_DIM), device=dev, dtype=out_dtype)
    if M == 0:
        if not accum:
            out.zero_()
        return out
    if stream is None:
        stream = torch.cuda.current_stream(dev).cuda_stream
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    gather_a = order is not None
    ord_arg = order if gather_a else offs
    if M <= 512:
        bk, bn, bm, nw, ns = 64, 64, 16, 4, 1
    elif N_DIM >= 128 and N_DIM % 128 == 0:
        bk, bn, bm, nw, ns = 64, 128, 32, 4, 3
    else:
        bk, bn, bm, nw, ns = 64, 64, 32, 4, 3
    ek, en = (K_DIM % bk == 0), (N_DIM % bn == 0)
    al = ((a.data_ptr() | b.data_ptr() | out.data_ptr() | offs.data_ptr() | ord_arg.data_ptr()) & 15) == 0
    s_a0, s_a1 = a.stride(0), a.stride(1)
    s_b0, s_b1 = b.stride(0), b.stride(1)
    s_o0, s_o1, s_o2 = out.stride(0), out.stride(1), out.stride(2)
    ssig = (_s_sig(s_a0), _s_sig(s_a1), _s_sig(s_b0), _s_sig(s_b1), _s_sig(s_o0), _s_sig(s_o1), _s_sig(s_o2))
    gy = triton.cdiv(K_DIM, bk) * triton.cdiv(N_DIM, bn)
    key = ("dw", dev_idx, a.dtype, b.dtype, out.dtype, al, ssig, K_DIM, N_DIM, k_top, gather_a, ek, en, accum, bk, bn, bm, nw, ns)
    _run_ck(
        key, _grouped_gemm_dw_kernel, E, gy, 1, stream,
        (a, b, out, offs, ord_arg, s_a0, s_a1, s_b0, s_b1, s_o0, s_o1, s_o2),
        dict(K_DIM=K_DIM, N_DIM=N_DIM, K_TOP=k_top, GATHER_A=gather_a, EVEN_K=ek, EVEN_N=en, ACCUM=accum,
             BLOCK_K=bk, BLOCK_N=bn, BLOCK_M=bm, num_warps=nw, num_stages=ns),
    )
    return out


def _launch_combine_fwd(y_s, top_w, inv_order, y_r, N, D, K_TOP, stream):
    bd = triton.next_power_of_2(D)
    nw = 4 if bd <= 512 else 8
    dev = y_s.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    al = ((y_s.data_ptr() | top_w.data_ptr() | inv_order.data_ptr()) & 15) == 0
    s_ys, s_w, s_o = y_s.stride(0), top_w.stride(0), y_r.stride(0)
    key = ("comb_f", dev_idx, y_s.dtype, top_w.dtype, y_r.dtype, al, _s_sig(s_ys), _s_sig(s_w), _s_sig(s_o), D, K_TOP, bd, nw)
    _run_ck(
        key, _moe_combine_fwd_kernel, N, 1, 1, stream,
        (y_s, top_w, inv_order, y_r, s_ys, s_w, s_o, N),
        dict(D=D, K_TOP=K_TOP, BLOCK_D=bd, num_warps=nw),
    )


def _launch_combine_bwd(dy, y_s, top_w, inv_order, dy_s, d_top_w, N, D, K_TOP, need_w, stream):
    bd = triton.next_power_of_2(D)
    nw = 4 if bd <= 512 else 8
    dev = dy.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    al = ((dy.data_ptr() | y_s.data_ptr() | top_w.data_ptr() | inv_order.data_ptr() | d_top_w.data_ptr()) & 15) == 0
    s_dy, s_ys, s_w, s_dys, s_dw = dy.stride(0), y_s.stride(0), top_w.stride(0), dy_s.stride(0), (d_top_w.stride(0) if need_w else 0)
    key = ("comb_b", dev_idx, dy.dtype, y_s.dtype, top_w.dtype, d_top_w.dtype, al,
           _s_sig(s_dy), _s_sig(s_ys), _s_sig(s_w), _s_sig(s_dys), _s_sig(s_dw), D, K_TOP, need_w, bd, nw)
    _run_ck(
        key, _moe_combine_bwd_kernel, N, 1, 1, stream,
        (dy, y_s, top_w, inv_order, dy_s, d_top_w, s_dy, s_ys, s_w, s_dys, s_dw, N),
        dict(D=D, K_TOP=K_TOP, NEED_W=need_w, BLOCK_D=bd, num_warps=nw),
    )


def _launch_gather_sum_dx(dx_s, inv_order, dx2, N, D, K_TOP, stream):
    bd = triton.next_power_of_2(D)
    nw = 4 if bd <= 512 else 8
    dev = dx_s.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    al = ((dx_s.data_ptr() | inv_order.data_ptr()) & 15) == 0
    s_dxs, s_dx2 = dx_s.stride(0), dx2.stride(0)
    key = ("gsum", dev_idx, dx_s.dtype, dx2.dtype, al, _s_sig(s_dxs), _s_sig(s_dx2), D, K_TOP, bd, nw)
    _run_ck(
        key, _moe_gather_sum_dx_kernel, N, 1, 1, stream,
        (dx_s, inv_order, dx2, s_dxs, s_dx2, N),
        dict(D=D, K_TOP=K_TOP, BLOCK_D=bd, num_warps=nw),
    )


def _weight_cast(w: torch.Tensor, w_cast: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if w_cast.numel() > 0 and w_cast.dtype == dt and w_cast.is_contiguous():
        return w_cast
    return w if (w.dtype == dt and w.is_contiguous()) else w.to(dt).contiguous()


@torch.library.custom_op("slm::moe_routed_combine_fwd", mutates_args=())
def _moe_routed_combine_fwd_op(
    x2: torch.Tensor, top_w: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    w_fc_cast: torch.Tensor, w_out_cast: torch.Tensor,
    order: torch.Tensor, inv_order: torch.Tensor, offs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not top_w.is_contiguous():
        top_w = top_w.contiguous()
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    dt = x2.dtype
    if order.dtype != torch.int32 or not order.is_contiguous():
        order = order.to(torch.int32).contiguous()
    if inv_order.dtype != torch.int32 or not inv_order.is_contiguous():
        inv_order = inv_order.to(torch.int32).contiguous()
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        offs = offs.to(torch.int32).contiguous()
    wfc_b = _weight_cast(w_fc, w_fc_cast, dt)
    wout_b = _weight_cast(w_out, w_out_cast, dt)
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    h = _launch_fwd(x2, wfc_b, offs, act_relu2=True, order=order, k_top=K_TOP, M_override=M, stream=stream)
    y_s = _launch_fwd(h, wout_b, offs, act_relu2=False, stream=stream)
    y_r = torch.empty((N, D), device=x2.device, dtype=dt)
    if N > 0:
        _launch_combine_fwd(y_s, top_w, inv_order, y_r, N, D, K_TOP, stream)
    return y_r, h, y_s


@_moe_routed_combine_fwd_op.register_fake
def _(x2, top_w, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs):
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    DE = w_fc.shape[2]
    return x2.new_empty((N, D)), x2.new_empty((M, DE)), x2.new_empty((M, D))


@torch.library.custom_op("slm::moe_routed_combine_bwd", mutates_args=())
def _moe_routed_combine_bwd_op(
    dy: torch.Tensor, x2: torch.Tensor, top_w: torch.Tensor,
    h: torch.Tensor, y_s: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    w_fc_cast: torch.Tensor, w_out_cast: torch.Tensor,
    order: torch.Tensor, inv_order: torch.Tensor, offs: torch.Tensor,
    need_x: bool, need_w: bool, need_fc: bool, need_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = x2.dtype
    if dy.dtype != dt or not dy.is_contiguous():
        dy = dy.to(dt).contiguous()
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not top_w.is_contiguous():
        top_w = top_w.contiguous()
    if not h.is_contiguous():
        h = h.contiguous()
    if not y_s.is_contiguous():
        y_s = y_s.contiguous()
    if order.dtype != torch.int32 or not order.is_contiguous():
        order = order.to(torch.int32).contiguous()
    if inv_order.dtype != torch.int32 or not inv_order.is_contiguous():
        inv_order = inv_order.to(torch.int32).contiguous()
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        offs = offs.to(torch.int32).contiguous()
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    stream = torch.cuda.current_stream(x2.device).cuda_stream

    dy_s = torch.empty((M, D), device=x2.device, dtype=dt)
    d_top_w = torch.empty((N, K_TOP), device=x2.device, dtype=top_w.dtype) if need_w else top_w.new_empty(1)
    if N > 0:
        _launch_combine_bwd(dy, y_s, top_w, inv_order, dy_s, d_top_w, N, D, K_TOP, need_w, stream)
    wout_b = _weight_cast(w_out, w_out_cast, dt)
    dw_out = _launch_dw(h, dy_s, offs, w_out.dtype, stream=stream) if need_out else w_out.new_empty(1)
    if need_x or need_fc:
        dz = _launch_dx_relu2bwd(dy_s, wout_b.transpose(1, 2), h, offs, stream=stream)
        dw_fc = _launch_dw(x2, dz, offs, w_fc.dtype, order=order, k_top=K_TOP, stream=stream) if need_fc else w_fc.new_empty(1)
        if need_x:
            wfc_b = _weight_cast(w_fc, w_fc_cast, dt)
            dx_s = _launch_fwd(dz, wfc_b.transpose(1, 2), offs, act_relu2=False, stream=stream)
            dx2 = torch.empty((N, D), device=x2.device, dtype=dt)
            if N > 0:
                _launch_gather_sum_dx(dx_s, inv_order, dx2, N, D, K_TOP, stream)
        else:
            dx2 = x2.new_empty(1)
    else:
        dx2 = x2.new_empty(1)
        dw_fc = w_fc.new_empty(1)
    return dx2, d_top_w, dw_fc, dw_out


@_moe_routed_combine_bwd_op.register_fake
def _(dy, x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs, need_x, need_w, need_fc, need_out):
    return (
        x2.new_empty(x2.shape) if need_x else x2.new_empty(1),
        top_w.new_empty(top_w.shape) if need_w else top_w.new_empty(1),
        w_fc.new_empty(w_fc.shape) if need_fc else w_fc.new_empty(1),
        w_out.new_empty(w_out.shape) if need_out else w_out.new_empty(1),
    )


def _combine_setup(ctx, inputs, output):
    x2, top_w, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs = inputs
    _y_r, h, y_s = output
    ctx.save_for_backward(x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs)


def _combine_bwd(ctx, grad_y_r, _grad_h, _grad_ys):
    x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs = ctx.saved_tensors
    nx, nw, nfc, nout = ctx.needs_input_grad[:4]
    dx2, d_top_w, dw_fc, dw_out = _moe_routed_combine_bwd_op(
        grad_y_r, x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast,
        order, inv_order, offs, nx, nw, nfc, nout,
    )
    return (
        dx2 if nx else None,
        d_top_w if nw else None,
        dw_fc if nfc else None,
        dw_out if nout else None,
        None, None, None, None, None,
    )


_moe_routed_combine_fwd_op.register_autograd(_combine_bwd, setup_context=_combine_setup)


@torch.library.custom_op("slm::moe_routed_fwd", mutates_args=())
def _moe_routed_fwd_op(
    x2: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    w_fc_cast: torch.Tensor, w_out_cast: torch.Tensor,
    E: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not top_w.is_contiguous():
        top_w = top_w.contiguous()
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    dt = x2.dtype
    stream = torch.cuda.current_stream(x2.device).cuda_stream
    counts, offs, order, inv_order = _run_route_sort(top_idx.reshape(-1), E, stream=stream)
    wfc_b = _weight_cast(w_fc, w_fc_cast, dt)
    wout_b = _weight_cast(w_out, w_out_cast, dt)
    h = _launch_fwd(x2, wfc_b, offs, act_relu2=True, order=order, k_top=K_TOP, M_override=M, stream=stream)
    y_s = _launch_fwd(h, wout_b, offs, act_relu2=False, stream=stream)
    y_r = torch.empty((N, D), device=x2.device, dtype=dt)
    if N > 0:
        _launch_combine_fwd(y_s, top_w, inv_order, y_r, N, D, K_TOP, stream)
    return y_r, counts, h, y_s, order, inv_order, offs


@_moe_routed_fwd_op.register_fake
def _(x2, top_idx, top_w, w_fc, w_out, w_fc_cast, w_out_cast, E):
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    DE = w_fc.shape[2]
    dev = x2.device
    return (
        x2.new_empty((N, D)),
        torch.empty((E,), device=dev, dtype=torch.int32),
        x2.new_empty((M, DE)),
        x2.new_empty((M, D)),
        torch.empty((M,), device=dev, dtype=torch.int32),
        torch.empty((M,), device=dev, dtype=torch.int32),
        torch.empty((E,), device=dev, dtype=torch.int32),
    )


def _routed_fwd_setup(ctx, inputs, output):
    x2, _top_idx, top_w, w_fc, w_out, w_fc_cast, w_out_cast, _E = inputs
    _y_r, _counts, h, y_s, order, inv_order, offs = output
    ctx.save_for_backward(x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs)


def _routed_fwd_bwd(ctx, grad_y_r, _g_cnt, _g_h, _g_ys, _g_ord, _g_inv, _g_off):
    x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs = ctx.saved_tensors
    nx, _, nw, nfc, nout = ctx.needs_input_grad[:5]
    dx2, d_top_w, dw_fc, dw_out = _moe_routed_combine_bwd_op(
        grad_y_r, x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast,
        order, inv_order, offs, nx, nw, nfc, nout,
    )
    return (
        dx2 if nx else None,
        None,
        d_top_w if nw else None,
        dw_fc if nfc else None,
        dw_out if nout else None,
        None, None, None,
    )


_moe_routed_fwd_op.register_autograd(_routed_fwd_bwd, setup_context=_routed_fwd_setup)


@torch.library.custom_op("slm::moe_routed_fwd_shared", mutates_args=())
def _moe_routed_fwd_shared_op(
    x2: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    w_fc_cast: torch.Tensor, w_out_cast: torch.Tensor,
    E: int, acc_tok: torch.Tensor, bid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _moe_routed_fwd_op(x2, top_idx, top_w, w_fc, w_out, w_fc_cast, w_out_cast, E)


@_moe_routed_fwd_shared_op.register_fake
def _(x2, top_idx, top_w, w_fc, w_out, w_fc_cast, w_out_cast, E, acc_tok, bid):
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    DE = w_fc.shape[2]
    dev = x2.device
    return (
        x2.new_empty((N, D)),
        torch.empty((E,), device=dev, dtype=torch.int32),
        x2.new_empty((M, DE)),
        x2.new_empty((M, D)),
        torch.empty((M,), device=dev, dtype=torch.int32),
        torch.empty((M,), device=dev, dtype=torch.int32),
        torch.empty((E,), device=dev, dtype=torch.int32),
    )


@torch.library.custom_op("slm::moe_routed_bwd_shared", mutates_args=())
def _moe_routed_bwd_shared_op(
    dy: torch.Tensor, x2: torch.Tensor, top_w: torch.Tensor,
    h: torch.Tensor, y_s: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    w_fc_cast: torch.Tensor, w_out_cast: torch.Tensor,
    order: torch.Tensor, inv_order: torch.Tensor, offs: torch.Tensor,
    bid: torch.Tensor, need_x: bool, need_w: bool, need_acc: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = x2.dtype
    if dy.dtype != dt or not dy.is_contiguous():
        dy = dy.to(dt).contiguous()
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not top_w.is_contiguous():
        top_w = top_w.contiguous()
    if not h.is_contiguous():
        h = h.contiguous()
    if not y_s.is_contiguous():
        y_s = y_s.contiguous()
    if order.dtype != torch.int32 or not order.is_contiguous():
        order = order.to(torch.int32).contiguous()
    if inv_order.dtype != torch.int32 or not inv_order.is_contiguous():
        inv_order = inv_order.to(torch.int32).contiguous()
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        offs = offs.to(torch.int32).contiguous()
    N, D = x2.shape
    K_TOP = top_w.shape[1]
    M = N * K_TOP
    stream = torch.cuda.current_stream(x2.device).cuda_stream

    dy_s = torch.empty((M, D), device=x2.device, dtype=dt)
    d_top_w = torch.empty((N, K_TOP), device=x2.device, dtype=top_w.dtype) if need_w else top_w.new_empty(1)
    if N > 0:
        _launch_combine_bwd(dy, y_s, top_w, inv_order, dy_s, d_top_w, N, D, K_TOP, need_w, stream)

    dw_fc_buf = dw_out_buf = None
    if need_acc:
        dw_fc_buf, dw_out_buf = _MOE_DW_REG.require(int(bid.item()))

    wout_b = _weight_cast(w_out, w_out_cast, dt)
    if dw_out_buf is not None:
        _launch_dw(h, dy_s, offs, dw_out_buf.dtype, stream=stream, accum_out=dw_out_buf)
    if need_x or dw_fc_buf is not None:
        dz = _launch_dx_relu2bwd(dy_s, wout_b.transpose(1, 2), h, offs, stream=stream)
        if dw_fc_buf is not None:
            _launch_dw(x2, dz, offs, dw_fc_buf.dtype, order=order, k_top=K_TOP, stream=stream, accum_out=dw_fc_buf)
        if need_x:
            wfc_b = _weight_cast(w_fc, w_fc_cast, dt)
            dx_s = _launch_fwd(dz, wfc_b.transpose(1, 2), offs, act_relu2=False, stream=stream)
            dx2 = torch.empty((N, D), device=x2.device, dtype=dt)
            if N > 0:
                _launch_gather_sum_dx(dx_s, inv_order, dx2, N, D, K_TOP, stream)
        else:
            dx2 = x2.new_empty(1)
    else:
        dx2 = x2.new_empty(1)
    return dx2, d_top_w, x2.new_zeros(())


@_moe_routed_bwd_shared_op.register_fake
def _(dy, x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs, bid, need_x, need_w, need_acc):
    return (
        x2.new_empty(x2.shape) if need_x else x2.new_empty(1),
        top_w.new_empty(top_w.shape) if need_w else top_w.new_empty(1),
        x2.new_empty(()),
    )


def _routed_fwd_shared_setup(ctx, inputs, output):
    x2, _top_idx, top_w, w_fc, w_out, w_fc_cast, w_out_cast, _E, _tok, bid = inputs
    _y_r, _counts, h, y_s, order, inv_order, offs = output
    ctx.save_for_backward(x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs, bid)


def _routed_fwd_shared_bwd(ctx, grad_y_r, _g_cnt, _g_h, _g_ys, _g_ord, _g_inv, _g_off):
    x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast, order, inv_order, offs, bid = ctx.saved_tensors
    nx, nw, nacc = ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[8]
    dx2, d_top_w, g_tok = _moe_routed_bwd_shared_op(
        grad_y_r, x2, top_w, h, y_s, w_fc, w_out, w_fc_cast, w_out_cast,
        order, inv_order, offs, bid, nx, nw, nacc,
    )
    return (
        dx2 if nx else None,
        None,
        d_top_w if nw else None,
        None, None, None, None, None,
        g_tok if nacc else None,
        None,
    )


_moe_routed_fwd_shared_op.register_autograd(_routed_fwd_shared_bwd, setup_context=_routed_fwd_shared_setup)


def can_triton_moe_relu2(x2: torch.Tensor, w_fc: torch.Tensor) -> bool:
    return (
        x2.is_cuda
        and x2.dtype in (torch.bfloat16, torch.float16)
        and w_fc.ndim == 3
        and x2.shape[-1] % 16 == 0
        and w_fc.shape[2] % 16 == 0
    )


def moe_routed_combine_relu2(
    x2: torch.Tensor, top_w: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor,
    order: torch.Tensor, inv_order: torch.Tensor, offs: torch.Tensor,
    w_fc_cast: torch.Tensor | None = None, w_out_cast: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync, atomic-free Triton fused routed ReLU^2 MoE combine over unsorted `x2 (N, D)`."""
    empty = x2.new_empty(0)
    y_r, _, _ = _moe_routed_combine_fwd_op(
        x2, top_w, w_fc, w_out,
        empty if w_fc_cast is None else w_fc_cast,
        empty if w_out_cast is None else w_out_cast,
        order, inv_order, offs,
    )
    return y_r


def moe_routed_fwd_relu2(
    x2: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor,
    w_fc: torch.Tensor, w_out: torch.Tensor, E: int,
    w_fc_cast: torch.Tensor | None = None, w_out_cast: torch.Tensor | None = None,
    dw_shared=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-op zero-sync Triton sort + fused routed ReLU^2 MoE combine -> `(y_r, counts)`.
    When `dw_shared=(acc_tok, bid)` is supplied, backward accumulates `dw_fc`/`dw_out` directly
    into persistent buffers registered in `_MOE_DW_REG` (skipping empty experts)."""
    empty = x2.new_empty(0)
    wfc_c = empty if w_fc_cast is None else w_fc_cast
    wout_c = empty if w_out_cast is None else w_out_cast
    if dw_shared is not None:
        acc_tok, bid = dw_shared
        y_r, counts, _, _, _, _, _ = _moe_routed_fwd_shared_op(
            x2, top_idx, top_w, w_fc.detach(), w_out.detach(), wfc_c, wout_c, E, acc_tok, bid,
        )
        return y_r, counts
    y_r, counts, _, _, _, _, _ = _moe_routed_fwd_op(
        x2, top_idx, top_w, w_fc, w_out, wfc_c, wout_c, E,
    )
    return y_r, counts
