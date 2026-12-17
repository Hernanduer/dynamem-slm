"""What the model (`slm.model`) and its memory (`slm.memory`) are built of: the RMS norm, `wide` (the rule that a softmax or
a gate's loss is taken in at least 32 bits), the squared ReLU, the rotary phases (`rope`) and the transformer block
(`Block`: attention over its chunk and the chunk before, the MLP, and the same a token a call). Moved out of `slm.model`
on 20 November; every name is still importable from there."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

_STEP_KERNELS = None
_THIN_SDPA_KERNELS = None
_MLP_KERNELS = None
CHUNK_MLP = True  # L2-tiled ReLU^2 MLP with backward h_pre recompute on wide dense CUDA bf16 passes (saves ~192 MiB/block)


def _step_kernels():
    global _STEP_KERNELS
    if _STEP_KERNELS is None:
        try:
            from . import step_kernel
        except ImportError:
            step_kernel = False
        _STEP_KERNELS = step_kernel
    return _STEP_KERNELS or None


def _thin_sdpa_kernels():
    global _THIN_SDPA_KERNELS
    if _THIN_SDPA_KERNELS is None:
        try:
            from . import thin_sdpa_kernel
        except ImportError:
            thin_sdpa_kernel = False
        _THIN_SDPA_KERNELS = thin_sdpa_kernel
    return _THIN_SDPA_KERNELS or None


def _mlp_kernels():
    global _MLP_KERNELS
    if _MLP_KERNELS is None:
        try:
            from . import mlp_kernel
        except ImportError:
            mlp_kernel = False
        _MLP_KERNELS = mlp_kernel
    return _MLP_KERNELS or None


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:], self.w, 1e-6)


def wide(t):
    """t in at least 32 bits: a softmax or a gate's loss is not taken in 16."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


@torch.compiler.assume_constant_result
def _flash_on():
    """torch.backends.cuda.flash_sdp_enabled() (off under `sdpa_kernel` without FLASH_ATTENTION, or `enable_flash_sdp(False)`),
    which the compiler cannot trace: compiled code reads it when traced and keeps that value (`Block.forward`)."""
    return torch.backends.cuda.flash_sdp_enabled()


def relu2(x):
    """The squared ReLU (`Config.relu2`)."""
    return F.relu(x).square()


_ROPE = {}  # the training pass's rotary tables, by (length, head width, device)
_MASK_MODS = {}  # cached 2-chunk causal mask_mod function, by C (one object across all T -> 0 recompiles)
_BLOCK_MASKS = {}  # cached 2-chunk causal BlockMask 8-tensor tuples for dynamic flex_attention, by (T, C, device)


def _mask_mod_2chunk(C: int):
    fn = _MASK_MODS.get(C)
    if fn is None:
        def _mask_2chunk(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & ((kv_idx // C) >= (q_idx // C) - 1)
        _MASK_MODS[C] = fn = _mask_2chunk
    return fn


def block_mask_2chunk(T: int, C: int, device):
    """Cached dynamic-shape `flex_attention` 8-tensor tuple for exact 2-chunk causal attention
    `(kv_idx <= q_idx) & (kv_idx // C >= q_idx // C - 1)`. Marks the `T // 128` dims dynamic so
    `torch.compile(dynamic=True)` compiles ONE graph across all `T in {1024, 2048, 4096, 8192}` with zero recompiles.
    Returns None when `T <= C`, `C < 128`, `C % 128 != 0`, or on CPU."""
    if not (torch.cuda.is_available() and str(device).startswith("cuda") and T > C and C >= 128 and C % 128 == 0):
        return None
    key = (int(T), int(C), str(device))
    bm = _BLOCK_MASKS.get(key)
    if bm is None:
        from torch.nn.attention.flex_attention import create_block_mask
        raw = create_block_mask(_mask_mod_2chunk(int(C)), B=None, H=None, Q_LEN=int(T), KV_LEN=int(T), device=device)
        bm = (
            raw.kv_num_blocks, raw.kv_indices, raw.full_kv_num_blocks, raw.full_kv_indices,
            raw.q_num_blocks, raw.q_indices, raw.full_q_num_blocks, raw.full_q_indices,
        )
        _BLOCK_MASKS[key] = bm
    for t in bm:
        torch._dynamo.maybe_mark_dynamic(t, 2)
        if t.ndim == 4:
            torch._dynamo.maybe_mark_dynamic(t, 3)
    return bm


_GROWN = {}  # (head width, device) -> the phases of positions 0..N-1, N doubled as a conversation read as it comes grows (`rope`)


def rope(start, n, hd, device, grown=False):
    """Rotary phases for positions start..start+n-1, as (cos, sin) pairs (n, 1, 1, hd/2, 2).

    Angles are computed in float64 because positions keep growing over a long conversation.
    The table from position 0 (a whole conversation, in training) is kept on the device: building
    it on the CPU and copying it over every step makes the host wait for the GPU. A conversation
    read as it comes (grown=True: `SLM.step` a token a call, `SLM.prefill` a run of tokens) reads
    its positions from a table kept the same way, made again twice as long when a conversation
    outgrows it: the same numbers (each position's angle is its position times the frequency in
    float64 either way), without making and copying one a call (19 November, build/es1: a
    review's S2). Any start after 0 is taken from it too. Until 20 November a run of more than one
    token was not: from a later position its phases were made on the CPU and copied every call,
    and from position 0 each new length of prompt left a table in `_ROPE` (a review of that day,
    docs/reviews/2026-11-20-perf3-patches-review.md, part 1).
    """
    if grown or start:
        table = _GROWN.get((hd, str(device)))
        if table is None or start + n > len(table):
            size = 1024
            while size < start + n:
                size *= 2
            freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
            ang = torch.arange(0, size, dtype=torch.float64)[:, None] * freq
            table = _GROWN[(hd, str(device))] = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
        return table[start:start + n]
    key = (n, hd, str(device))
    if key not in _ROPE:
        freq = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        ang = torch.arange(0, n, dtype=torch.float64)[:, None] * freq
        _ROPE[key] = torch.stack((ang.cos(), ang.sin()), -1).float().to(device)[:, None, None]
    return _ROPE[key]


QK_TOP = 8.0  # `qk_norm`: the highest score two normed vectors start with


_QK_ROPE_COMPILED = None


def _qk_norm_rope_fn(q_raw, k_raw, gq, gk, cis_flat):
    """Fused QK-RMSNorm + RoPE on flat `(N, h, hd)`, `(N, g, hd)` tensors (zero Python int args -> single dynamic graph)."""
    hd = q_raw.shape[-1]
    cos, sin = cis_flat.unbind(-1)
    q = F.rms_norm(wide(q_raw), (hd,), eps=1e-6) * gq
    qa, qb = q.unflatten(-1, (-1, 2)).unbind(-1)
    q = torch.stack((qa * cos - qb * sin, qa * sin + qb * cos), -1).flatten(-2).to(q_raw.dtype)
    k = F.rms_norm(wide(k_raw), (hd,), eps=1e-6) * gk
    ka, kb = k.unflatten(-1, (-1, 2)).unbind(-1)
    k = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(k_raw.dtype)
    return q, k


def enable_fast_qk_rope():
    """Lazily compile the stateless `_qk_norm_rope_fn` elementwise leaf kernel (shared across all blocks)."""
    global _QK_ROPE_COMPILED
    if _QK_ROPE_COMPILED is None:
        _QK_ROPE_COMPILED = torch.compile(_qk_norm_rope_fn, fullgraph=True, dynamic=True)
    return _QK_ROPE_COMPILED


class Block(nn.Module):
    _fast_qk_rope = False
    def __init__(self, c, group="pre", v_res=False):  # group: "pre", "loop" or "coda" (each with a size of its own: `Config.loop_mlp`, ...)
        super().__init__()
        self.h, self.hd = (c.coda_n_head if group == "coda" else 0) or c.n_head, c.hd  # heads need not add up to d: attention has its own width
        # Grouped keys and values (`kv_heads`): g heads of them serve h query heads, query head i reading head i // (h / g).
        # A token then carries g keys and values, not h: less to project, to copy and to keep in the window at inference.
        self.g = (c.coda_kv_heads if group == "coda" else 0) or c.kv_heads or self.h
        assert self.h % self.g == 0, "the query heads must divide evenly among the heads of keys and values"
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, (self.h + 2 * self.g) * self.hd, bias=False)  # queries, then keys, then values
        self.proj = nn.Linear(self.h * self.hd, c.d, bias=False)
        mlp = (c.loop_mlp if group == "loop" else c.coda_mlp if group == "coda" else 0) or c.mlp
        self.fc = nn.Linear(c.d, mlp, bias=False)
        self.out = nn.Linear(mlp, c.d, bias=False)
        self.act = relu2 if c.relu2 else F.gelu  # the MLP's activation (`Config.relu2`)
        self.agate = nn.Linear(c.d, self.h, bias=True) if getattr(c, "attn_gate", False) else None
        self._qkva_cache = None
        self.v_lam = nn.Parameter(torch.zeros(self.g)) if v_res else None
        self.canon = nn.Parameter(torch.zeros(c.d, 1, 4)) if (group == "pre" and getattr(c, "pre_canon", False)) else None
        self.qk = c.qk_norm
        if self.qk:  # `qk_norm`: a gain for each unit of a query head and of a key head. Two normed vectors score at most
            # gq * gk * sqrt(hd) under the kernel's division by sqrt(hd): QK_TOP to begin with
            gain = math.sqrt(QK_TOP / math.sqrt(self.hd))
            self.gq, self.gk = nn.Parameter(torch.full((self.hd,), gain)), nn.Parameter(torch.full((self.hd,), gain))

    def _val(self, v, v0):
        """ResFormer value residual on grouped values v (B, g, n, hd): v + v_lam * (v0 - v)."""
        if v0 is None or self.v_lam is None:
            return v
        return v + self.v_lam.view(1, self.g, 1, 1).to(v.dtype) * (v0.to(v.dtype) - v)

    def _mix_v(self, kv, v0):
        """ResFormer value residual on packed kv (B, g, n, 2*hd) (kept for external callers)."""
        if v0 is None or self.v_lam is None:
            return kv
        k, v = kv.chunk(2, -1)
        return torch.cat((k, self._val(v, v0)), -1)

    def _apply_canon(self, x, buf=None):
        """Allen-Zhu Canon-A width-4 causal depthwise conv residual (Prelude only): x + dwconv(x).
        Exact 0.0 no-op at init. Pure shifted pointwise sum (zero transpose, dynamic-T Inductor safe).
        With `buf` (B, 3, d) for step()/prefill(), returns (x_out, next_buf)."""
        if self.canon is None:
            return (x, None) if buf is not None else x
        w = self.canon[:, 0, :].to(x.dtype)
        if buf is None:
            p = F.pad(x, (0, 0, 3, 0))
            dx = p[:, 3:] * w[:, 3] + p[:, 2:-1] * w[:, 2] + p[:, 1:-2] * w[:, 1] + p[:, :-3] * w[:, 0]
            return x + dx
        cat = torch.cat((buf.to(x.dtype), x), dim=1)
        dx = cat[:, 3:] * w[:, 3] + cat[:, 2:-1] * w[:, 2] + cat[:, 1:-2] * w[:, 1] + cat[:, :-3] * w[:, 0]
        return x + dx, cat[:, -3:].to(buf.dtype)

    def keys(self, x, cis, v0=None):
        """-> queries (B, h, n, hd) and the tokens' keys|values (B, g, n, 2*hd)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        qkv = self.qkv(self.n1(x)).view(B, n, 1, h + 2 * g, self.hd)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:  # `qk_norm`: every head's query and key at unit size times its gains, so that a score is a matter of direction
            # (one norm over every head, each by its own units, and the gains laid out a head each: until 19 November two norms
            # and a copy to join them; build/es1, a review's T8)
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)  # each pair of units is turned by its position's angle,
        cos, sin = cis.unbind(-1)                                            # q and k together; in 32 bits even when the rest is in 16
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val(qkv[:, :, 0, h + g:].transpose(1, 2), v0)
        return qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1)

    def kv(self, x, cis, v0=None):
        """`keys`' keys|values alone, (B, g, n, 2*hd): what tokens show the tokens that attend to them, without their queries.
        The same numbers as `keys` gives them (the projection's rows for the keys and values, then the same norm and turn);
        for the windows of tokens run by themselves (`SLM._windows`), where `keys` worked out every position's queries and
        keys to keep a few windows (19 November, build/es1: a review's T3)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        if n == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                kv_in = F.linear(self.n1(x), self.qkv.weight[h * self.hd:])
                return sk.kv_rope_v_step(kv_in, cis, self.gk if self.qk else None, v0, self.v_lam, g, self.hd)
        kv = F.linear(self.n1(x), self.qkv.weight[h * self.hd:]).view(B, n, 1, 2 * g, self.hd)
        k = wide(kv[..., :g, :])
        if self.qk:
            k = F.rms_norm(k, (self.hd,), eps=1e-6) * self.gk
        a, b = k.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        k = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(kv.dtype)[:, :, 0].transpose(1, 2)
        v = self._val(kv[:, :, 0, g:].transpose(1, 2), v0)
        return torch.cat((k, v), -1)

    def qkv_gate(self, x, cis, v0=None):
        """`keys`, plus per-head sigmoid attention gate (B, h, n, 1) when `Config.attn_gate` (sharing `n1(x)`)."""
        (B, n, d), h, g = x.shape, self.h, self.g
        if n == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                xn = self.n1(x)
                qkv = self.qkv(xn)
                q, kv = sk.qkv_rope_v_step(qkv, cis, self.gq if self.qk else None, self.gk if self.qk else None,
                                           v0, self.v_lam, h, g, self.hd)
                gate = None if self.agate is None else torch.sigmoid(self.agate(xn)).transpose(1, 2).unsqueeze(-1)
                return q, kv, gate
        if self.agate is None:
            q, kv = self.keys(x, cis, v0)
            return q, kv, None
        xn = self.n1(x)
        qkv = self.qkv(xn).view(B, n, 1, h + 2 * g, self.hd)
        gate = torch.sigmoid(self.agate(xn)).transpose(1, 2).unsqueeze(-1)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val(qkv[:, :, 0, h + g:].transpose(1, 2), v0)
        return qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1), gate

    def _sdpa(self, q, kv, C):
        """Chunked causal-plus-previous-chunk SDPA: q (B, h, T, hd), kv (B, g, T, 2*hd) -> att (B, h, T, hd)."""
        B, n, shared = q.shape[0], q.shape[2] // C, self.g != self.h
        q, kv = q.unflatten(2, (n, C)), kv.unflatten(2, (n, C))
        k, v = kv[:, :, 0].chunk(2, -1)
        att = F.scaled_dot_product_attention(q[:, :, 0], k, v, is_causal=True, enable_gqa=shared)[:, :, None]  # (B, h, 1, C, hd)
        if n > 1:
            k, v = torch.cat((kv[:, :, :-1], kv[:, :, 1:]), 3).transpose(1, 2).flatten(0, 1).chunk(2, -1)  # (B*(n-1), g, 2C, hd)
            qr = q[:, :, 1:].transpose(1, 2).flatten(0, 1)  # (B*(n-1), h, C, hd)
            if qr.is_cuda and qr.dtype in (torch.float16, torch.bfloat16) and self.hd % 8 == 0 and self.hd <= 128 \
                    and torch.cuda.get_device_properties(qr.device).major >= 8 and _flash_on():
                rest = torch.ops.aten._scaled_dot_product_flash_attention(qr, k, v, 0.0, is_causal=True, scale=1 / math.sqrt(self.hd))[0]
            elif torch.compiler.is_compiling():  # (the CPU, 32 and 64 bits)
                bias = torch.arange(2 * C, device=q.device) - C <= torch.arange(C, device=q.device)[:, None]
                rest = F.scaled_dot_product_attention(qr, k, v, attn_mask=bias, enable_gqa=shared)
            else:
                rest = F.scaled_dot_product_attention(qr, k, v, attn_mask=causal_lower_right(C, 2 * C), enable_gqa=shared)
            att = torch.cat((att, rest.unflatten(0, (B, n - 1)).transpose(1, 2)), 2)
        return att.flatten(2, 3)

    def attn_thin_tail(self, x, cis, C, b, t, v0=None, thin_idx=None):
        """Exact attention + residual for running rows (b, t) (K,).
        When `thin_idx = (at_i32, bounds_i32)` is given on CUDA (bf16/fp32), projects Q only on the K running
        rows and calls packed chunk-grouped 2-chunk causal GQA SDPA (`slm::thin_sdpa_fwd`) directly on
        `(B, g, T, 2*hd)` KV with zero Q scatter or 2C KV concatenation."""
        (B, T, _), h, g, hd = x.shape, self.h, self.g, self.hd
        xn = self.n1(x)
        ts = _thin_sdpa_kernels() if thin_idx is not None else None
        if ts is not None and ts.can_triton_thin_sdpa_cfg(x, self.qkv.weight.dtype, C, h, g, hd):
            xn_k = xn[b, t]
            q_raw = F.linear(xn_k, self.qkv.weight[:h * hd]).view(-1, h, hd)
            kv_raw = F.linear(xn, self.qkv.weight[h * hd:]).view(B, T, 1, 2 * g, hd)
            qf = wide(q_raw)
            if self.qk:
                qf = F.rms_norm(qf, (hd,), eps=1e-6) * self.gq
            qa, qb = qf.unflatten(-1, (-1, 2)).unbind(-1)
            ct = cis[t, 0, 0]
            qcos, qsin = ct[:, None, :, 0], ct[:, None, :, 1]
            qk_q = torch.stack((qa * qcos - qb * qsin, qa * qsin + qb * qcos), -1).flatten(-2).to(q_raw.dtype)
            kf = wide(kv_raw[..., :g, :])
            if self.qk:
                kf = F.rms_norm(kf, (hd,), eps=1e-6) * self.gk
            ka, kb = kf.unflatten(-1, (-1, 2)).unbind(-1)
            cos, sin = cis.unbind(-1)
            k = torch.stack((ka * cos - kb * sin, ka * sin + kb * cos), -1).flatten(-2).to(kv_raw.dtype)[:, :, 0].transpose(1, 2)
            v = self._val(kv_raw[:, :, 0, g:].transpose(1, 2), v0)
            kv_full = torch.cat((k, v), -1)
            if ts.can_triton_thin_sdpa(qk_q, kv_full, C):
                att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1])
            else:
                q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
                att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
            if self.agate is not None:
                att_k = att_k * torch.sigmoid(self.agate(xn_k))[..., None]
            return x[b, t] + self.proj(att_k.flatten(1))
        qkv = self.qkv(xn).view(B, T, 1, h + 2 * g, hd)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        a, bb = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - bb * sin, a * sin + bb * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val(qkv[:, :, 0, h + g:].transpose(1, 2), v0)
        att_k = self._sdpa(qk[:, :, :h].transpose(1, 2), torch.cat((k, v), -1), C).transpose(1, 2)[b, t]
        if self.agate is not None:
            att_k = att_k * torch.sigmoid(self.agate(xn[b, t]))[..., None]
        return x[b, t] + self.proj(att_k.flatten(1))

    def attn_thin_frozen_kv(self, xk, kv_base, cis, C, b, t, keep=None, v0=None, thin_idx=None, kv_prev=None, shared_kv=None):
        """Exact `attn_thin_tail` for `loop[1:]` when stopped tokens' input (`mid[i-1]`) is frozen across passes:
        reuses `kv_base` (B, g, T, 2*hd), runs n1/qkv/qk_norm/RoPE/v_res ONLY on the K running tokens `(b, t)`,
        uses packed `slm::thin_sdpa_fwd` when `thin_idx` is supplied on CUDA (bf16/fp32), and returns `(out_k, kv_full)`
        (or `(out_k, kv_k)` when compact `kv_prev` (K, g, 2*hd) is supplied so `kv_full` is never held across passes)."""
        (B, _, T, _), h, g, hd = kv_base.shape, self.h, self.g, self.hd
        xn_k = self.n1(xk)
        qkv = self.qkv(xn_k).view(-1, h + 2 * g, hd)
        qk = wide(qkv[:, :h + g])
        if self.qk:
            qk = F.rms_norm(qk, (hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        qa, qb = qk.unflatten(-1, (-1, 2)).unbind(-1)
        ct = cis[t, 0, 0]
        cos, sin = ct[:, None, :, 0], ct[:, None, :, 1]
        qk = torch.stack((qa * cos - qb * sin, qa * sin + qb * cos), -1).flatten(-2).to(qkv.dtype)
        qk_q, kk = qk[:, :h], qk[:, h:]
        vk = qkv[:, h + g:]
        if v0 is not None and self.v_lam is not None:
            v0k = (v0 if v0.ndim == 3 else v0[b, :, t]).to(vk.dtype)
            vk = vk + self.v_lam.view(1, g, 1).to(vk.dtype) * (v0k - vk)
        kv_k = torch.cat((kk, vk), -1).to(kv_base.dtype)
        if keep is not None:
            kv_k = torch.where(keep[:, None], kv_k, kv_base.transpose(1, 2)[b, t] if kv_prev is None else kv_prev)
        ts = _thin_sdpa_kernels() if thin_idx is not None else None
        if shared_kv is not None and kv_prev is not None and ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_base, C):
            att_k = ts.thin_sdpa_frozen_shared(qk_q, kv_base, kv_k, b, t, C, thin_idx[0], thin_idx[1], shared_kv)
            if self.agate is not None:
                att_k = att_k * torch.sigmoid(self.agate(xn_k))[..., None]
            return xk + self.proj(att_k.flatten(1)), kv_k
        kv_full = kv_base.transpose(1, 2).index_put((b, t), kv_k).transpose(1, 2)
        if ts is not None and ts.can_triton_thin_sdpa(qk_q, kv_full, C):
            att_k = ts.thin_sdpa_packed(qk_q, kv_full, C, thin_idx[0], thin_idx[1])
        else:
            q_full = qk_q.new_zeros(B, T, h, hd).index_put((b, t), qk_q).transpose(1, 2)
            att_k = self._sdpa(q_full, kv_full, C).transpose(1, 2)[b, t]
        if self.agate is not None:
            att_k = att_k * torch.sigmoid(self.agate(xn_k))[..., None]
        return xk + self.proj(att_k.flatten(1)), (kv_k if kv_prev is not None else kv_full)

    def finish(self, x, att, gate=None, chunk_mlp=False):
        if gate is not None:
            att = att * gate
        x = x + self.proj(att.transpose(1, 2).flatten(2))
        xn = self.n2(x)
        if chunk_mlp and CHUNK_MLP and self.act is relu2:
            mk = _mlp_kernels()
            if mk is not None and mk.can_chunk_relu2_mlp(xn, self.fc.weight):
                return x + mk.relu2_mlp_chunked(xn, self.fc.weight, self.out.weight)
        return x + self.out(self.act(self.fc(xn)))

    def _qkv_split_gate(self, x, cis, v0=None):
        """Like `qkv_gate`, returning `(q, k, v, gate)` separately with zero `torch.cat((k, v), -1)` copy."""
        (B, n, d), h, g = x.shape, self.h, self.g
        xn = self.n1(x)
        if (self._fast_qk_rope and self.qk and _QK_ROPE_COMPILED is not None
                and torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.is_cuda and B * n > 1):
            qkv = self.qkv(xn).view(B, n, h + 2 * g, self.hd)
            gate = None if self.agate is None else torch.sigmoid(self.agate(xn)).transpose(1, 2).unsqueeze(-1)
            cis_b = cis[:, 0].unsqueeze(0).expand(B, n, 1, self.hd // 2, 2).reshape(B * n, 1, self.hd // 2, 2)
            qf, kf = _QK_ROPE_COMPILED(
                qkv[:, :, :h].reshape(B * n, h, self.hd),
                qkv[:, :, h:h + g].reshape(B * n, g, self.hd),
                self.gq, self.gk, cis_b,
            )
            q = qf.view(B, n, h, self.hd).transpose(1, 2)
            k = kf.view(B, n, g, self.hd).transpose(1, 2)
            v = self._val(qkv[:, :, h + g:].transpose(1, 2), v0)
            return q, k, v, gate
        qkv = self.qkv(xn).view(B, n, 1, h + 2 * g, self.hd)
        gate = None if self.agate is None else torch.sigmoid(self.agate(xn)).transpose(1, 2).unsqueeze(-1)
        qk = wide(qkv[..., :h + g, :])
        if self.qk:
            qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
        a, b = qk.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = cis.unbind(-1)
        qk = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(qkv.dtype)[:, :, 0]
        q = qk[:, :, :h].transpose(1, 2)
        k = qk[:, :, h:].transpose(1, 2)
        v = self._val(qkv[:, :, 0, h + g:].transpose(1, 2), v0)
        return q, k, v, gate

    def _sdpa_kv(self, q, k, v, C, bm=None):
        """Chunked 2-chunk causal SDPA on separate `k, v (B, g, T, hd)`. Uses zero-copy 1-graph dynamic
        `flex_attention` when a precomputed 2-chunk 8-tensor tuple `bm` is supplied inside `torch.compile` on CUDA bf16/fp16."""
        shared = self.g != self.h
        if (bm is not None and torch.compiler.is_compiling() and q.is_cuda
                and q.dtype in (torch.float16, torch.bfloat16) and self.hd in (16, 32, 64, 128)
                and torch.cuda.get_device_properties(q.device).major >= 8 and _flash_on()):
            from torch.nn.attention.flex_attention import BlockMask, flex_attention
            if isinstance(bm, tuple):
                T = q.shape[2]
                bm = BlockMask(
                    seq_lengths=(T, T),
                    kv_num_blocks=bm[0], kv_indices=bm[1],
                    full_kv_num_blocks=bm[2], full_kv_indices=bm[3],
                    q_num_blocks=bm[4], q_indices=bm[5],
                    full_q_num_blocks=bm[6], full_q_indices=bm[7],
                    BLOCK_SIZE=(128, 128), mask_mod=_mask_mod_2chunk(C),
                )
            return flex_attention(q, k, v, block_mask=bm, enable_gqa=shared)
        if q.shape[2] == C:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=shared)
        return self._sdpa(q, torch.cat((k, v), -1), C)

    def forward(self, x, cis, C, mlp=True, keep=False, v0=None, bm=None, keep_v=False):
        """Whole sequence at once: each chunk of C tokens attends to itself, causally, and to the
        chunk before. mlp=False: the attention alone, x + its projection (`SLM.thin_mlp`: the MLP is `mlp`, for some tokens).
        keep (with the MLP): -> (the output, the tokens' keys|values (B, g, T, 2 * hd), as `keys` gave them: `SLM._coda_kv`).
        keep_v (with the MLP): -> (the output, v (B, g, T, hd)) with zero `cat(k, v)` copy (`_prelude` `pre[0]`).
        v0: with `Config.v_res`, pre[0]'s grouped value vectors (B, g, T, hd) mixed into v."""
        if self.canon is not None:
            x = self._apply_canon(x)
        q, k, v, gate = self._qkv_split_gate(x, cis, v0)
        att = self._sdpa_kv(q, k, v, C, bm=bm)
        if gate is not None:
            att = att * gate
        if not mlp:
            return x + self.proj(att.transpose(1, 2).flatten(2))
        x = self.finish(x, att, chunk_mlp=True)
        if keep_v:
            return x, v
        return (x, torch.cat((k, v), -1)) if keep else x

    def mlp(self, x):
        """The MLP of `finish`, with its residual: x is the state after the attention's projection was added."""
        xn = self.n2(x)
        if CHUNK_MLP and self.act is relu2:
            mk = _mlp_kernels()
            if mk is not None and mk.can_chunk_relu2_mlp(xn, self.fc.weight):
                return x + mk.relu2_mlp_chunked(xn, self.fc.weight, self.out.weight)
        return x + self.out(self.act(self.fc(xn)))

    def _qkva_weight(self):
        """Cached `[qkv.weight; agate.weight]` for single-GEMM `Block.step` decode (stamped on weight versions)."""
        qw, aw = self.qkv.weight, self.agate.weight
        stamp = (qw._version, qw.data_ptr(), qw.dtype, aw._version, aw.data_ptr(), aw.dtype)
        c = self._qkva_cache
        if c is None or c[0] != stamp:
            w = torch.cat((qw, aw), dim=0)
            if c is not None and c[1].shape == w.shape and c[1].dtype == w.dtype and c[1].device == w.device:
                c[1].copy_(w)
                self._qkva_cache = (stamp, c[1])
                return c[1]
            self._qkva_cache = (stamp, w)
            return w
        return c[1]

    def step(self, x, cis, add, v0=None, keep_v=False, canon_buf=None, attn_mask=None, step_kv=None):
        """One new token per stream. add: given the token's keys|values (B, g, 1, 2 * hd), files
        them in the window and returns those of every token it attends to, itself last.
        A run of n tokens a stream (`SLM.prefill`) the same way: their keys|values (B, g, n, 2 * hd) filed, and each token
        attends to the window up to itself (the causal mask aligned to the lower right)."""
        if self.canon is not None:
            if x.shape[1] == 1 and canon_buf is not None and not torch.is_grad_enabled() and x.is_cuda:
                sk = _step_kernels()
                if sk is not None and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    x = sk.canon_step_inplace(x, canon_buf, self.canon)
                else:
                    x, next_buf = self._apply_canon(x, canon_buf)
                    canon_buf.copy_(next_buf)
            else:
                x, next_buf = self._apply_canon(x, canon_buf)
                canon_buf.copy_(next_buf)
        if x.shape[1] == 1 and not torch.is_grad_enabled() and x.is_cuda:
            sk = _step_kernels()
            if sk is not None and sk.can_triton_step(x, self.hd):
                xn1 = self.n1(x)
                qkv_dim = (self.h + 2 * self.g) * self.hd
                if self.agate is not None:
                    both = F.linear(xn1, self._qkva_weight())
                    qkv_in = both[..., :qkv_dim]
                    g_raw = both[..., qkv_dim:]
                    g_bias = self.agate.bias
                else:
                    qkv_in = self.qkv(xn1)
                    g_raw = g_bias = None
                q, new = sk.qkv_rope_v_step(
                    qkv_in, cis, self.gq if self.qk else None, self.gk if self.qk else None,
                    v0, self.v_lam, self.h, self.g, self.hd,
                )
                if step_kv is not None:
                    kv_buf, n_bound, row_idx, W = step_kv(new)
                    att_flat = sk.decode_sdpa_gate_step(q, kv_buf, n_bound, g_raw, g_bias, row_idx, W)
                else:
                    kv_win = add(new)
                    if attn_mask is not None:
                        # Derive per-stream `n_bound` from bool mask `(B, 1, 1, W)` if fallback caller didn't pass `step_kv`
                        n_bound = attn_mask[:, 0, 0].sum(-1) - 1
                    else:
                        n_bound = kv_win.shape[2] - 1
                    att_flat = sk.decode_sdpa_gate_step(q, kv_win, n_bound, g_raw, g_bias, None, kv_win.shape[2])
                proj_out = self.proj(att_flat)
                x2, xn2 = sk.add_rms_norm_step(x, proj_out, self.n2.w)
                fc_out = self.fc(xn2)
                h_act = sk.relu2_step(fc_out) if self.act is relu2 else self.act(fc_out)
                out = x2 + self.out(h_act)
                return (out, new[..., self.hd:]) if keep_v else out
        q, new, gate = self.qkv_gate(x, cis, v0)
        k, v = add(new).chunk(2, -1)
        n = q.shape[2]
        mask = causal_lower_right(n, k.shape[2]) if n > 1 else attn_mask
        out = self.finish(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.g != self.h), gate)
        return (out, new[..., self.hd:]) if keep_v else out
