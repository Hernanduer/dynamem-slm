"""Single-pass register-resident Triton kernels for Moonshot Block Attention Residual (`SLM._block_ar`).

Replaces multi-pass PyTorch/Inductor FP32 RMSNorm + dot + softmax + weighted sum for M in {2, 3, 4}:
  - Forward: reads each `v_j` (N, D) ONCE into registers, computes `rms_inv`, `s_j = dot(v_j, q) * rms_inv`,
    FP32 softmax weights `w`, and fused output `out = sum_j w_j * v_j`, storing only tiny `(N, M)` FP32
    `(w, r, s)` metadata (~1.1 MB at N=24,576, M=4) instead of ~144 MB of FP32 intermediates.
  - Backward: single-pass persistent CTA grid (`<= 256` CTAs) reads `dy` and `v_j` ONCE into registers,
    writes `dv_j` directly in each input's original dtype (handles mixed FP32 `x_emb` + BF16 deltas with
    zero upcast copies), and accumulates `dq` deterministically via partial sums (zero atomics).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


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


@triton.jit(do_not_specialize=["N"])
def _block_ar_fwd_kernel(
    V0_ptr, V1_ptr, V2_ptr, V3_ptr, Q_ptr,
    OUT_ptr, W_ptr, R_ptr, S_ptr,
    s0, s1, s2, s3, so,
    N,
    M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr, SAVE_META: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D
    q = tl.load(Q_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32) if not EVEN_D else tl.load(Q_ptr + offs_d).to(tl.float32)

    if EVEN_D:
        v0 = tl.load(V0_ptr + row * s0 + offs_d).to(tl.float32)
        v1 = tl.load(V1_ptr + row * s1 + offs_d).to(tl.float32)
    else:
        v0 = tl.load(V0_ptr + row * s0 + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        v1 = tl.load(V1_ptr + row * s1 + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    r0 = tl.rsqrt(tl.sum(v0 * v0, axis=0) * inv_d + 1e-6)
    r1 = tl.rsqrt(tl.sum(v1 * v1, axis=0) * inv_d + 1e-6)
    sc0 = tl.sum(v0 * q, axis=0) * r0
    sc1 = tl.sum(v1 * q, axis=0) * r1
    mx = tl.maximum(sc0, sc1)

    if M >= 3:
        v2 = (tl.load(V2_ptr + row * s2 + offs_d) if EVEN_D else tl.load(V2_ptr + row * s2 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
        r2 = tl.rsqrt(tl.sum(v2 * v2, axis=0) * inv_d + 1e-6)
        sc2 = tl.sum(v2 * q, axis=0) * r2
        mx = tl.maximum(mx, sc2)
    if M >= 4:
        v3 = (tl.load(V3_ptr + row * s3 + offs_d) if EVEN_D else tl.load(V3_ptr + row * s3 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
        r3 = tl.rsqrt(tl.sum(v3 * v3, axis=0) * inv_d + 1e-6)
        sc3 = tl.sum(v3 * q, axis=0) * r3
        mx = tl.maximum(mx, sc3)

    e0 = tl.exp(sc0 - mx)
    e1 = tl.exp(sc1 - mx)
    denom = e0 + e1
    if M >= 3:
        e2 = tl.exp(sc2 - mx)
        denom = denom + e2
    if M >= 4:
        e3 = tl.exp(sc3 - mx)
        denom = denom + e3
    inv_den = 1.0 / denom
    w0 = e0 * inv_den
    w1 = e1 * inv_den
    out = w0 * v0 + w1 * v1
    if M >= 3:
        w2 = e2 * inv_den
        out = out + w2 * v2
    if M >= 4:
        w3 = e3 * inv_den
        out = out + w3 * v3

    if EVEN_D:
        tl.store(OUT_ptr + row * so + offs_d, out.to(OUT_ptr.dtype.element_ty))
    else:
        tl.store(OUT_ptr + row * so + offs_d, out.to(OUT_ptr.dtype.element_ty), mask=d_mask)

    if SAVE_META:
        base_m = row * M
        tl.store(W_ptr + base_m + 0, w0)
        tl.store(W_ptr + base_m + 1, w1)
        tl.store(R_ptr + base_m + 0, r0)
        tl.store(R_ptr + base_m + 1, r1)
        tl.store(S_ptr + base_m + 0, sc0)
        tl.store(S_ptr + base_m + 1, sc1)
        if M >= 3:
            tl.store(W_ptr + base_m + 2, w2)
            tl.store(R_ptr + base_m + 2, r2)
            tl.store(S_ptr + base_m + 2, sc2)
        if M >= 4:
            tl.store(W_ptr + base_m + 3, w3)
            tl.store(R_ptr + base_m + 3, r3)
            tl.store(S_ptr + base_m + 3, sc3)


@triton.jit(do_not_specialize=["N", "NUM_CTAS"])
def _block_ar_bwd_kernel(
    DY_ptr, V0_ptr, V1_ptr, V2_ptr, V3_ptr, Q_ptr,
    W_ptr, R_ptr, S_ptr,
    DV0_ptr, DV1_ptr, DV2_ptr, DV3_ptr, DQP_ptr,
    sdy, s0, s1, s2, s3, sd0, sd1, sd2, sd3,
    N, NUM_CTAS,
    M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, EVEN_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    inv_d = 1.0 / D
    q = (tl.load(Q_ptr + offs_d) if EVEN_D else tl.load(Q_ptr + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
    dq_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(pid, N, NUM_CTAS):
        dy = (tl.load(DY_ptr + row * sdy + offs_d) if EVEN_D else tl.load(DY_ptr + row * sdy + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
        v0 = (tl.load(V0_ptr + row * s0 + offs_d) if EVEN_D else tl.load(V0_ptr + row * s0 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
        v1 = (tl.load(V1_ptr + row * s1 + offs_d) if EVEN_D else tl.load(V1_ptr + row * s1 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
        base_m = row * M
        w0 = tl.load(W_ptr + base_m + 0)
        w1 = tl.load(W_ptr + base_m + 1)
        r0 = tl.load(R_ptr + base_m + 0)
        r1 = tl.load(R_ptr + base_m + 1)
        sc0 = tl.load(S_ptr + base_m + 0)
        sc1 = tl.load(S_ptr + base_m + 1)
        gw0 = tl.sum(dy * v0, axis=0)
        gw1 = tl.sum(dy * v1, axis=0)
        dot_w = w0 * gw0 + w1 * gw1

        if M >= 3:
            v2 = (tl.load(V2_ptr + row * s2 + offs_d) if EVEN_D else tl.load(V2_ptr + row * s2 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
            w2 = tl.load(W_ptr + base_m + 2)
            r2 = tl.load(R_ptr + base_m + 2)
            sc2 = tl.load(S_ptr + base_m + 2)
            gw2 = tl.sum(dy * v2, axis=0)
            dot_w = dot_w + w2 * gw2
        if M >= 4:
            v3 = (tl.load(V3_ptr + row * s3 + offs_d) if EVEN_D else tl.load(V3_ptr + row * s3 + offs_d, mask=d_mask, other=0.0)).to(tl.float32)
            w3 = tl.load(W_ptr + base_m + 3)
            r3 = tl.load(R_ptr + base_m + 3)
            sc3 = tl.load(S_ptr + base_m + 3)
            gw3 = tl.sum(dy * v3, axis=0)
            dot_w = dot_w + w3 * gw3

        gs0 = w0 * (gw0 - dot_w)
        gs1 = w1 * (gw1 - dot_w)
        c0 = gs0 * r0
        c1 = gs1 * r1
        dq_acc = dq_acc + c0 * v0 + c1 * v1
        dv0 = w0 * dy + c0 * q - (c0 * sc0 * r0 * inv_d) * v0
        dv1 = w1 * dy + c1 * q - (c1 * sc1 * r1 * inv_d) * v1
        if EVEN_D:
            tl.store(DV0_ptr + row * sd0 + offs_d, dv0.to(DV0_ptr.dtype.element_ty))
            tl.store(DV1_ptr + row * sd1 + offs_d, dv1.to(DV1_ptr.dtype.element_ty))
        else:
            tl.store(DV0_ptr + row * sd0 + offs_d, dv0.to(DV0_ptr.dtype.element_ty), mask=d_mask)
            tl.store(DV1_ptr + row * sd1 + offs_d, dv1.to(DV1_ptr.dtype.element_ty), mask=d_mask)

        if M >= 3:
            gs2 = w2 * (gw2 - dot_w)
            c2 = gs2 * r2
            dq_acc = dq_acc + c2 * v2
            dv2 = w2 * dy + c2 * q - (c2 * sc2 * r2 * inv_d) * v2
            if EVEN_D:
                tl.store(DV2_ptr + row * sd2 + offs_d, dv2.to(DV2_ptr.dtype.element_ty))
            else:
                tl.store(DV2_ptr + row * sd2 + offs_d, dv2.to(DV2_ptr.dtype.element_ty), mask=d_mask)
        if M >= 4:
            gs3 = w3 * (gw3 - dot_w)
            c3 = gs3 * r3
            dq_acc = dq_acc + c3 * v3
            dv3 = w3 * dy + c3 * q - (c3 * sc3 * r3 * inv_d) * v3
            if EVEN_D:
                tl.store(DV3_ptr + row * sd3 + offs_d, dv3.to(DV3_ptr.dtype.element_ty))
            else:
                tl.store(DV3_ptr + row * sd3 + offs_d, dv3.to(DV3_ptr.dtype.element_ty), mask=d_mask)

    if EVEN_D:
        tl.store(DQP_ptr + pid * D + offs_d, dq_acc)
    else:
        tl.store(DQP_ptr + pid * D + offs_d, dq_acc, mask=d_mask)


def _launch_fwd(vs: tuple[torch.Tensor, ...], q: torch.Tensor, save_meta: bool):
    M = len(vs)
    v_last = vs[-1]
    dt = v_last.dtype
    dev = v_last.device
    D = v_last.shape[-1]
    v2d = [v.reshape(-1, D).contiguous() for v in vs]
    N = v2d[0].shape[0]
    q_c = q.contiguous()
    out = torch.empty((N, D), device=dev, dtype=dt)
    if save_meta:
        w = torch.empty((N, M), device=dev, dtype=torch.float32)
        r = torch.empty((N, M), device=dev, dtype=torch.float32)
        s = torch.empty((N, M), device=dev, dtype=torch.float32)
    else:
        w = r = s = torch.empty((1,), device=dev, dtype=torch.float32)
    if N == 0:
        return out, w, r, s
    v0 = v2d[0]
    v1 = v2d[1]
    v2 = v2d[2] if M >= 3 else v1
    v3 = v2d[3] if M >= 4 else v1
    bd = triton.next_power_of_2(D)
    nw = 2 if bd <= 256 else 4
    even_d = (bd == D)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    al = ((v0.data_ptr() | v1.data_ptr() | v2.data_ptr() | v3.data_ptr() | q_c.data_ptr() | out.data_ptr()) & 15) == 0
    ssig = (_s_sig(v0.stride(0)), _s_sig(v1.stride(0)), _s_sig(v2.stride(0)), _s_sig(v3.stride(0)), _s_sig(out.stride(0)))
    key = ("bar_fwd", dev_idx, v0.dtype, v1.dtype, v2.dtype, v3.dtype, q_c.dtype, dt, al, ssig, M, D, bd, even_d, save_meta, nw)
    args = (
        v0, v1, v2, v3, q_c, out, w, r, s,
        v0.stride(0), v1.stride(0), v2.stride(0), v3.stride(0), out.stride(0), N,
    )
    _run_ck(
        key, _block_ar_fwd_kernel, N, 1, 1, stream, args,
        dict(M=M, D=D, BLOCK_D=bd, EVEN_D=even_d, SAVE_META=save_meta, num_warps=nw),
    )
    return out, w, r, s


def _launch_bwd(dy: torch.Tensor, vs: tuple[torch.Tensor, ...], q: torch.Tensor, w: torch.Tensor, r: torch.Tensor, s: torch.Tensor):
    M = len(vs)
    dev = dy.device
    D = dy.shape[-1]
    dy2 = dy.reshape(-1, D).contiguous()
    v2d = [v.reshape(-1, D).contiguous() for v in vs]
    N = dy2.shape[0]
    q_c = q.contiguous()
    dvs = [torch.empty((N, D), device=dev, dtype=v.dtype) for v in v2d]
    if N == 0:
        return (*dvs, torch.zeros_like(q))
    v0 = v2d[0]; v1 = v2d[1]; v2 = v2d[2] if M >= 3 else v1; v3 = v2d[3] if M >= 4 else v1
    dv0 = dvs[0]; dv1 = dvs[1]; dv2 = dvs[2] if M >= 3 else dv1; dv3 = dvs[3] if M >= 4 else dv1
    num_ctas = min(_num_sms(dev) * 4, max(1, (N + 15) // 16))
    dqp = torch.empty((num_ctas, D), device=dev, dtype=torch.float32)
    bd = triton.next_power_of_2(D)
    nw = 2 if bd <= 256 else 4
    even_d = (bd == D)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    al = ((dy2.data_ptr() | v0.data_ptr() | v1.data_ptr() | v2.data_ptr() | v3.data_ptr() | q_c.data_ptr()
           | dv0.data_ptr() | dv1.data_ptr() | dv2.data_ptr() | dv3.data_ptr()) & 15) == 0
    ssig = (
        _s_sig(dy2.stride(0)), _s_sig(v0.stride(0)), _s_sig(v1.stride(0)), _s_sig(v2.stride(0)), _s_sig(v3.stride(0)),
        _s_sig(dv0.stride(0)), _s_sig(dv1.stride(0)), _s_sig(dv2.stride(0)), _s_sig(dv3.stride(0)),
    )
    key = ("bar_bwd", dev_idx, dy2.dtype, v0.dtype, v1.dtype, v2.dtype, v3.dtype, q_c.dtype, al, ssig, M, D, bd, even_d, nw)
    args = (
        dy2, v0, v1, v2, v3, q_c, w, r, s,
        dv0, dv1, dv2, dv3, dqp,
        dy2.stride(0), v0.stride(0), v1.stride(0), v2.stride(0), v3.stride(0),
        dv0.stride(0), dv1.stride(0), dv2.stride(0), dv3.stride(0),
        N, num_ctas,
    )
    _run_ck(
        key, _block_ar_bwd_kernel, num_ctas, 1, 1, stream, args,
        dict(M=M, D=D, BLOCK_D=bd, EVEN_D=even_d, num_warps=nw),
    )
    dq = dqp.sum(dim=0).to(q.dtype)
    return (*dvs, dq)


# --- Custom ops for M = 2, 3, 4 (torch.compile + autograd clean) ---

@torch.library.custom_op("slm::block_ar2_fwd", mutates_args=())
def _bar2_fwd(v0: torch.Tensor, v1: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, w, r, s = _launch_fwd((v0, v1), q, True)
    return out.view(v1.shape), w, r, s


@_bar2_fwd.register_fake
def _(v0, v1, q):
    N = v1.numel() // v1.shape[-1]
    return (torch.empty_like(v1),
            torch.empty((N, 2), device=v1.device, dtype=torch.float32),
            torch.empty((N, 2), device=v1.device, dtype=torch.float32),
            torch.empty((N, 2), device=v1.device, dtype=torch.float32))


@torch.library.custom_op("slm::block_ar2_bwd", mutates_args=())
def _bar2_bwd(dy: torch.Tensor, v0: torch.Tensor, v1: torch.Tensor, q: torch.Tensor,
              w: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dv0, dv1, dq = _launch_bwd(dy, (v0, v1), q, w, r, s)
    return dv0.view(v0.shape), dv1.view(v1.shape), dq


@_bar2_bwd.register_fake
def _(dy, v0, v1, q, w, r, s):
    return torch.empty_like(v0), torch.empty_like(v1), torch.empty_like(q)


def _bar2_setup(ctx, inputs, output):
    v0, v1, q = inputs
    _, w, r, s = output
    ctx.save_for_backward(v0, v1, q, w, r, s)


def _bar2_autograd(ctx, gdy, _gw, _gr, _gs):
    v0, v1, q, w, r, s = ctx.saved_tensors
    return _bar2_bwd(gdy, v0, v1, q, w, r, s)


_bar2_fwd.register_autograd(_bar2_autograd, setup_context=_bar2_setup)


@torch.library.custom_op("slm::block_ar3_fwd", mutates_args=())
def _bar3_fwd(v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, w, r, s = _launch_fwd((v0, v1, v2), q, True)
    return out.view(v2.shape), w, r, s


@_bar3_fwd.register_fake
def _(v0, v1, v2, q):
    N = v2.numel() // v2.shape[-1]
    return (torch.empty_like(v2),
            torch.empty((N, 3), device=v2.device, dtype=torch.float32),
            torch.empty((N, 3), device=v2.device, dtype=torch.float32),
            torch.empty((N, 3), device=v2.device, dtype=torch.float32))


@torch.library.custom_op("slm::block_ar3_bwd", mutates_args=())
def _bar3_bwd(dy: torch.Tensor, v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, q: torch.Tensor,
              w: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dv0, dv1, dv2, dq = _launch_bwd(dy, (v0, v1, v2), q, w, r, s)
    return dv0.view(v0.shape), dv1.view(v1.shape), dv2.view(v2.shape), dq


@_bar3_bwd.register_fake
def _(dy, v0, v1, v2, q, w, r, s):
    return torch.empty_like(v0), torch.empty_like(v1), torch.empty_like(v2), torch.empty_like(q)


def _bar3_setup(ctx, inputs, output):
    v0, v1, v2, q = inputs
    _, w, r, s = output
    ctx.save_for_backward(v0, v1, v2, q, w, r, s)


def _bar3_autograd(ctx, gdy, _gw, _gr, _gs):
    v0, v1, v2, q, w, r, s = ctx.saved_tensors
    return _bar3_bwd(gdy, v0, v1, v2, q, w, r, s)


_bar3_fwd.register_autograd(_bar3_autograd, setup_context=_bar3_setup)


@torch.library.custom_op("slm::block_ar4_fwd", mutates_args=())
def _bar4_fwd(v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, w, r, s = _launch_fwd((v0, v1, v2, v3), q, True)
    return out.view(v3.shape), w, r, s


@_bar4_fwd.register_fake
def _(v0, v1, v2, v3, q):
    N = v3.numel() // v3.shape[-1]
    return (torch.empty_like(v3),
            torch.empty((N, 4), device=v3.device, dtype=torch.float32),
            torch.empty((N, 4), device=v3.device, dtype=torch.float32),
            torch.empty((N, 4), device=v3.device, dtype=torch.float32))


@torch.library.custom_op("slm::block_ar4_bwd", mutates_args=())
def _bar4_bwd(dy: torch.Tensor, v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, q: torch.Tensor,
              w: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dv0, dv1, dv2, dv3, dq = _launch_bwd(dy, (v0, v1, v2, v3), q, w, r, s)
    return dv0.view(v0.shape), dv1.view(v1.shape), dv2.view(v2.shape), dv3.view(v3.shape), dq


@_bar4_bwd.register_fake
def _(dy, v0, v1, v2, v3, q, w, r, s):
    return torch.empty_like(v0), torch.empty_like(v1), torch.empty_like(v2), torch.empty_like(v3), torch.empty_like(q)


def _bar4_setup(ctx, inputs, output):
    v0, v1, v2, v3, q = inputs
    _, w, r, s = output
    ctx.save_for_backward(v0, v1, v2, v3, q, w, r, s)


def _bar4_autograd(ctx, gdy, _gw, _gr, _gs):
    v0, v1, v2, v3, q, w, r, s = ctx.saved_tensors
    return _bar4_bwd(gdy, v0, v1, v2, v3, q, w, r, s)


_bar4_fwd.register_autograd(_bar4_autograd, setup_context=_bar4_setup)


def can_triton_block_ar(vs, q: torch.Tensor) -> bool:
    M = len(vs)
    if M not in (2, 3, 4):
        return False
    v_last = vs[-1]
    return (
        v_last.is_cuda
        and v_last.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and v_last.shape[-1] <= 1024
        and q.is_cuda
    )


def block_ar_triton(vs, q: torch.Tensor) -> torch.Tensor:
    M = len(vs)
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        out, _, _, _ = _launch_fwd(tuple(vs), q, False)
        return out.view(vs[-1].shape)
    if M == 2:
        return _bar2_fwd(vs[0], vs[1], q)[0]
    if M == 3:
        return _bar3_fwd(vs[0], vs[1], vs[2], q)[0]
    if M == 4:
        return _bar4_fwd(vs[0], vs[1], vs[2], vs[3], q)[0]
    raise ValueError(f"Unsupported M={M}")
