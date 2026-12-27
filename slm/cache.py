"""The window of `SLM.step` (slm.model): what the tokens read so far, a token a call, leave for a later token to attend to or
point at, kept in the state of `SLM.init_state` (its entries "kv", "deep", "mid", "mid_end", "place" and "spot" are this
module's: `Window.fresh` makes them, `Window.stale` tells a saved state of an older layout; the state stays a dict of
tensors, lists and numbers, as `chat.py` saves it).

The invariant every buffer keeps: the token read at position `pos` stands in slot n = pos % chunk + chunk * (pos >= chunk),
the chunk before in the first half, the chunk being read in the second (until the first chunk ends, the first half holds
it). When a chunk ends with both halves full, the second half moves to the first (`Window.slide`). Moved out of `SLM.step`
on 20 November (docs/reviews/2026-11-20-cleanup-astra.md, item 3): the same operations, in the same order."""
import torch

_STEP_KERNELS = None


def _step_kernels():
    global _STEP_KERNELS
    if _STEP_KERNELS is None:
        try:
            from . import step_kernel
        except ImportError:
            step_kernel = False
        _STEP_KERNELS = step_kernel
    return _STEP_KERNELS or None


def _as_slot_tensor(rows, slot):
    if torch.is_tensor(slot):
        return slot
    return torch.full((len(rows),), int(slot), dtype=torch.long, device=rows.device)


def _coalesce_entries(entries, has_fend=False):
    """Merge a list of sparse KV overlay entries in-place into one flat tuple so scatter is always 1 launch."""
    if len(entries) <= 1:
        return entries
    if has_fend:
        rows = torch.cat([e[0] for e in entries], dim=0)
        slots = torch.cat([_as_slot_tensor(e[0], e[1]) for e in entries], dim=0)
        fends = torch.cat([e[2] for e in entries], dim=0)
        n_m = len(entries[0][3])
        mine = [torch.cat([e[3][j] for e in entries], dim=0) for j in range(n_m)]
        entries[:] = [(rows, slots, fends, mine)]
    else:
        rows = torch.cat([e[0] for e in entries], dim=0)
        slots = torch.cat([_as_slot_tensor(e[0], e[1]) for e in entries], dim=0)
        n_m = len(entries[0][2])
        mine = [torch.cat([e[2][j] for e in entries], dim=0) for j in range(n_m)]
        entries[:] = [(rows, slots, mine)]
    return entries


def _slide_entries(entries, C, has_fend=False):
    kept = []
    if has_fend:
        for rows, slot, fends, mine in entries:
            if torch.is_tensor(slot):
                ok = slot >= C
                if ok.any():
                    kept.append((rows[ok], slot[ok] - C, fends[ok], [m[ok] for m in mine]))
            elif slot >= C:
                kept.append((rows, slot - C, fends, mine))
    else:
        for rows, slot, mine in entries:
            if torch.is_tensor(slot):
                ok = slot >= C
                if ok.any():
                    kept.append((rows[ok], slot[ok] - C, [m[ok] for m in mine]))
            elif slot >= C:
                kept.append((rows, slot - C, mine))
    return kept


def _slide_rows_entries(entries, slid, C, has_fend=False):
    kept = []
    if has_fend:
        for rows, slots, fends, mine in entries:
            m_s = slid[rows]
            if m_s.any():
                st = _as_slot_tensor(rows, slots)
                ns = torch.where(m_s, st - C, st)
                ok = ns >= 0
                if ok.any():
                    kept.append((rows[ok], ns[ok], fends[ok], [m[ok] for m in mine]))
            else:
                kept.append((rows, slots, fends, mine))
    else:
        for rows, slots, mine in entries:
            m_s = slid[rows]
            if m_s.any():
                st = _as_slot_tensor(rows, slots)
                ns = torch.where(m_s, st - C, st)
                ok = ns >= 0
                if ok.any():
                    kept.append((rows[ok], ns[ok], [m[ok] for m in mine]))
            else:
                kept.append((rows, slots, mine))
    return kept


def compact_sparse_entries(entries, old_to_new, has_fend=False):
    """Filter and remap row indices for sparse overlay lists (`deep[r]`, `mid[r]`, `mid_end`)."""
    kept = []
    if has_fend:
        for rows, slot, fends, mine in entries:
            mapped = old_to_new[rows]
            hit = mapped >= 0
            if hit.any():
                s_new = slot[hit] if torch.is_tensor(slot) else slot
                kept.append((mapped[hit], s_new, fends[hit], [m[hit] for m in mine]))
    else:
        for rows, slot, mine in entries:
            mapped = old_to_new[rows]
            hit = mapped >= 0
            if hit.any():
                s_new = slot[hit] if torch.is_tensor(slot) else slot
                kept.append((mapped[hit], s_new, [m[hit] for m in mine]))
    return kept


def expand_sparse_entries(entries, by_old, dev, has_fend=False):
    """Gather/replicate sparse overlay lists (`deep[r]`, `mid[r]`, `mid_end`) under row expansion `by_old`."""
    kept = []
    for ent in entries:
        rows, slot = ent[0], ent[1]
        rows_l = rows.tolist()
        new_rows, src_k = [], []
        for k_i, old_r in enumerate(rows_l):
            for nr in by_old.get(old_r, ()):
                new_rows.append(nr)
                src_k.append(k_i)
        if new_rows:
            nr_t = torch.tensor(new_rows, dtype=torch.long, device=dev)
            sk_t = torch.tensor(src_k, dtype=torch.long, device=dev)
            s_new = slot.index_select(0, sk_t) if torch.is_tensor(slot) else slot
            if has_fend:
                kept.append((nr_t, s_new, ent[2].index_select(0, sk_t), [m.index_select(0, sk_t) for m in ent[3]]))
            else:
                kept.append((nr_t, s_new, [m.index_select(0, sk_t) for m in ent[2]]))
    return kept


class Window:
    """`SLM.step`'s window for one call, one token a stream. What a token leaves for later ones is computed once and kept in
    the state: each block's keys|values, (B, passes, g, 2 * chunk, 2 * hd), and with `point` the prelude's state and its key
    for being pointed at, (B, 2 * chunk, .). Each is one tensor, made at the first token and filled in place, a token a slot
    (`held`, `kept`).

    A block before the loop or after it keeps one pass; `loop[0]` keeps `min(top, max_loops + 1)` passes. Under
    `Config.loop_mid_kv`, `loop[1:]` keeps ONLY pass 0 densely (`passes == 1`) and stores the sparse multi-pass tokens
    (`r >= 1`) in `st["mid"]` (pass `r` KV) + `st["mid_end"]` (final stopped KV for `r >= filed`), cutting dense KV VRAM
    more than 2x and eliminating pass-0 duplication on 1-pass tokens with zero numerical error. With `kv_half=True` on CUDA,
    KV tensors are stored in `bfloat16` (decoded in `fp32` inside Triton SDPA), cutting KV VRAM and decode bandwidth another 2x."""

    @staticmethod
    def fresh(blocks):
        """The window's entries of a new state (`SLM.init_state`), for `blocks` blocks: "kv", each block's keys|values, made
        at the first token; "deep", "mid", "mid_end", "place" and "spot" are added when first needed."""
        return {"kv": [None] * blocks}

    @staticmethod
    def stale(st):
        """A saved state of the layout before 16 November 2026 (a block's keys|values a list, a pass each): it cannot be
        carried on (`chat.py`'s /load)."""
        return any(isinstance(kv, list) for kv in st["kv"])

    def __init__(self, st, B, C, D, top, first, loops, device, L=1, sparse_mid=False, kv_half=False, regimes=1):
        """st: the state; B: the streams; C: the chunk; D: `max_loops`; top: the most passes a token can take; first, loops:
        the number of the first loop block among the blocks, and how many there are; device: the tokens'. L: the tokens of
        this call a stream, in slots n..n+L-1 of one chunk (`SLM.prefill`'s run: `run`, `kept`, `rest`, `slide`); else one."""
        self.st, self.kv, self.deep = st, st["kv"], st.setdefault("deep", {})
        self.B, self.C, self.D, self.top, self.first, self.loops, self.L = B, C, D, top, first, loops, L
        self.R = max(1, int(regimes))
        sm = bool(sparse_mid and loops > 1)
        # Preserve compatibility with pre-existing dense loop[1:] states (e.g. loaded from an older `/save` file)
        if sm and first + 1 < len(self.kv) and self.kv[first + 1] is not None and self.kv[first + 1].shape[1] > 1:
            sm = False
        self.sparse_mid = sm
        self.kv_half = bool(kv_half)
        self.mid = st.setdefault("mid", {}) if sm else None
        self.mid_end = st.setdefault("mid_end", []) if sm else None
        self._last_mid = None
        self.true_filed = None
        pos = st["pos"]
        self.rag = isinstance(pos, torch.Tensor)
        if self.rag:
            pos_cpu = st["_pos_cpu"]
            self.n = pos % C + C * (pos >= C)  # (B,) per-stream slot in [0, 2C)
            self.max_n = max(p % C + C * (p >= C) for p in pos_cpu)
            self.W = self.max_n + 1
            self.b_all = torch.arange(B, device=device)
            self._attn_mask = None
        else:
            self.n = pos % C + C * (pos >= C)  # the slot of this token: after the n the window holds
            self.max_n = self.n
            self.W = self.n + L
            self.b_all = None
            self._attn_mask = None
        self._filed = None  # lazily allocated only on eager multi-pass paths (0ms on 1-pass & CG decode)
        self._dev = device

    @property
    def filed(self):
        if self._filed is None:
            self._filed = torch.zeros(self.B, dtype=torch.long, device=self._dev)
        return self._filed

    @filed.setter
    def filed(self, val):
        self._filed = val

    def _kv_dtype(self, new):
        if self.kv_half and new.is_cuda and new.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return new.dtype

    def _is_sparse_mid_block(self, b):
        return self.sparse_mid and (self.first < b < self.first + self.loops)

    def _deep_bi(self, b):
        return b - self.first

    @property
    def attn_mask(self):
        if not self.rag:
            return None
        if self._attn_mask is None:
            self._attn_mask = (torch.arange(self.W, device=self.n.device)[None, :] <= self.n[:, None])[:, None, None, :]
        return self._attn_mask

    def _record_mid(self, b, r, new, active, some, kv_dtype):
        mi = b - (self.first + 1)
        if mi == 0:
            r_rows = some if some is not None else (
                active[:, 0].nonzero()[:, 0] if active is not None else torch.arange(self.B, device=new.device)
            )
            slots = self.n.index_select(0, r_rows).clone() if self.rag else torch.full(
                (len(r_rows),), int(self.n), dtype=torch.long, device=new.device
            )
            self.mid.setdefault(r, []).append((r_rows, slots, []))
        else:
            r_rows = self.mid[r][-1][0]
        new_act = (new[:, :, 0] if some is not None else new[r_rows, :, 0]).to(kv_dtype)
        self.mid[r][-1][2].append(new_act)
        if self._last_mid is None:
            self._last_mid = [None] * (self.loops - 1)
        if self._last_mid[mi] is None:
            self._last_mid[mi] = new.new_empty(self.B, new.shape[1], new.shape[-1], dtype=kv_dtype)
        self._last_mid[mi][r_rows] = new_act

    def held_step(self, b, r, active=None, some=None):
        """Zero-copy, zero-sync KV writer for Triton `decode_sdpa_gate_step` (`n == 1`, CUDA `no_grad`).
        Returns callback `new -> (kv_buf, n_bound, row_idx, W)` reading directly from `kv[b][:, r]` on `r < D`
        and scattering sparse overlays (`mid`/`mid_end`/`deep`) on GPU with zero `.any()` syncs."""
        kv, deep, B, C, D, first, n = self.kv, self.deep, self.B, self.C, self.D, self.first, self.n
        sk = _step_kernels()
        is_sm = self._is_sparse_mid_block(b)

        if is_sm:
            mi = b - (first + 1)
            if r == 0:
                if self.rag:
                    W, b_all = self.W, self.b_all

                    def add_sm0_rag(new):
                        self._made(b, new)
                        if some is None:
                            kv[b][:, 0].transpose(1, 2)[b_all, n] = new[:, :, 0].to(kv[b].dtype)
                            return kv[b][:, 0], n, None, W
                        n_s = n.index_select(0, some)
                        kv[b][:, 0].transpose(1, 2)[some, n_s] = new[:, :, 0].to(kv[b].dtype)
                        return kv[b][:, 0], n_s, some, W
                    return add_sm0_rag

                def add_sm0(new):
                    self._made(b, new)
                    W = n + 1
                    if some is None:
                        kv[b][:, 0, :, n] = new[:, :, 0].to(kv[b].dtype)
                        return kv[b][:, 0], n, None, W
                    kv[b][:, 0, :, n].index_copy_(0, some, new[:, :, 0].to(kv[b].dtype))
                    return kv[b][:, 0], n, some, W
                return add_sm0

            # Sparse multi-pass `r >= 1` for `loop[1:]` under `loop_mid_kv`: base pass-0 + `mid_end` (f_end <= r) + `mid[r]`
            W = self.W if self.rag else (n + 1)
            b_all = self.b_all

            def add_sm_r(new):
                self._made(b, new)
                kdt = kv[b].dtype
                me = self.mid_end
                mr = self.mid.get(r)
                if me and len(me) >= 16 and mi == 0:
                    _coalesce_entries(me, has_fend=True)
                if mr and len(mr) >= 16 and mi == 0:
                    _coalesce_entries(mr, has_fend=False)
                if some is None:
                    win = kv[b][:, 0, :, :W].clone()
                    if me:
                        for rows, slots, fends, mine in me:
                            sk.deep_overlay_scatter(win, rows, slots, mine[mi], n, None, f_ends=fends, cur_r=r)
                    if mr:
                        for rows, slots, mine in mr:
                            if mi < len(mine):
                                sk.deep_overlay_scatter(win, rows, slots, mine[mi], n, None)
                    if self.rag:
                        win.transpose(1, 2)[b_all, n] = new[:, :, 0].to(kdt)
                    else:
                        win[:, :, n] = new[:, :, 0].to(kdt)
                    self._record_mid(b, r, new, active, None, kdt)
                    return win, n, None, W
                n_s = n.index_select(0, some) if self.rag else n
                win = kv[b][:, 0, :, :W].index_select(0, some)
                where = None
                if me or mr:
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                if me:
                    for rows, slots, fends, mine in me:
                        sk.deep_overlay_scatter(win, rows, slots, mine[mi], n, where, f_ends=fends, cur_r=r)
                if mr:
                    for rows, slots, mine in mr:
                        if mi < len(mine):
                            sk.deep_overlay_scatter(win, rows, slots, mine[mi], n, where)
                if self.rag:
                    win.transpose(1, 2)[torch.arange(len(some), device=some.device), n_s] = new[:, :, 0].to(kdt)
                else:
                    win[:, :, n] = new[:, :, 0].to(kdt)
                self._record_mid(b, r, new, active, some, kdt)
                return win, n_s, None, W
            return add_sm_r

        if self.rag:
            W, b_all = self.W, self.b_all

            def add_rag_fast(new):
                self._made(b, new)
                if r < D:
                    if some is None:
                        kv[b][:, r].transpose(1, 2)[b_all, n] = new[:, :, 0].to(kv[b].dtype)
                        return kv[b][:, r], n, None, W
                    n_s = n.index_select(0, some)
                    kv[b][:, r].transpose(1, 2)[some, n_s] = new[:, :, 0].to(kv[b].dtype)
                    return kv[b][:, r], n_s, some, W
                kdt = kv[b].dtype
                ts = min(max(D, min(r, self.R - 1)), kv[b].shape[1] - 1)
                entries = deep.get(r)
                if entries and len(entries) >= 16 and b == first:
                    _coalesce_entries(entries, has_fend=False)
                if some is None:
                    win = kv[b][:, ts, :, :W].clone()
                    if entries:
                        bi = self._deep_bi(b)
                        for rows, slots, mine in entries:
                            if bi < len(mine):
                                sk.deep_overlay_scatter(win, rows, slots, mine[bi], n, None)
                    win.transpose(1, 2)[b_all, n] = new[:, :, 0].to(kdt)
                    if b == first:
                        r_act = active[:, 0].nonzero()[:, 0]
                        deep.setdefault(r, []).append((r_act, n[r_act].clone(), []))
                    deep[r][-1][2].append(new[deep[r][-1][0], :, 0].to(kdt))
                    return win, n, None, W
                n_s = n.index_select(0, some)
                win = kv[b][:, ts, :, :W].index_select(0, some)
                if entries:
                    bi = self._deep_bi(b)
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    for rows, slots, mine in entries:
                        if bi < len(mine):
                            sk.deep_overlay_scatter(win, rows, slots, mine[bi], n, where)
                win.transpose(1, 2)[torch.arange(len(some), device=some.device), n_s] = new[:, :, 0].to(kdt)
                if b == first:
                    deep.setdefault(r, []).append((some, n_s, []))
                deep[r][-1][2].append(new[:, :, 0].to(kdt))
                return win, n_s, None, W
            return add_rag_fast

        def add_fast(new):
            self._made(b, new)
            W = n + 1
            if r < D:
                if some is None:
                    kv[b][:, r, :, n] = new[:, :, 0].to(kv[b].dtype)
                    return kv[b][:, r], n, None, W
                kv[b][:, r, :, n].index_copy_(0, some, new[:, :, 0].to(kv[b].dtype))
                return kv[b][:, r], n, some, W
            kdt = kv[b].dtype
            ts = min(max(D, min(r, self.R - 1)), kv[b].shape[1] - 1)
            entries = deep.get(r)
            if entries and len(entries) >= 16 and b == first:
                _coalesce_entries(entries, has_fend=False)
            if some is None:
                win = kv[b][:, ts, :, :W].clone()
                if entries:
                    bi = self._deep_bi(b)
                    for rows, slot, mine in entries:
                        if bi < len(mine):
                            sk.deep_overlay_scatter(win, rows, slot, mine[bi], n, None)
            else:
                win = kv[b][:, ts, :, :W].index_select(0, some)
                if entries:
                    bi = self._deep_bi(b)
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    for rows, slot, mine in entries:
                        if bi < len(mine):
                            sk.deep_overlay_scatter(win, rows, slot, mine[bi], n, where)
            win[:, :, n] = new[:, :, 0].to(kdt)
            if b == first:
                deep.setdefault(r, []).append((active[:, 0].nonzero()[:, 0] if some is None else some, n, []))
            deep[r][-1][2].append((new[:, :, 0] if some is not None else new[deep[r][-1][0], :, 0]).to(kdt))
            return win, n, None, W
        return add_fast

    def _made(self, b, new):
        """Block b's keys|values, made at the first token (`pre`/`coda`/`loop[1:]` under `sparse_mid` keep 1 pass)."""
        kv, first, D = self.kv, self.first, self.D
        if kv[b] is None:
            is_loop0 = (b == first and self.loops > 0)
            is_loop_mid = (first < b < first + self.loops)
            passes = min(self.top, max(D + 1, self.R)) if (is_loop0 or (is_loop_mid and not self.sparse_mid)) else 1
            kv[b] = new.new_zeros(self.B, passes, new.shape[1], 2 * self.C, new.shape[-1], dtype=self._kv_dtype(new))
        return kv[b]

    def held(self, b, r, active=None, some=None):
        """For `Block.step`: block b's window on pass r, with this token filed in it. active (B, 1): the streams that run the
        pass (read on a pass after the first D); some: the streams `new` is of, when not all of them (`few`)."""
        kv, deep, B, C, D, first, n = self.kv, self.deep, self.B, self.C, self.D, self.first, self.n
        if self._is_sparse_mid_block(b):
            mi = b - (first + 1)
            W = self.W if self.rag else (n + 1)
            b_all = self.b_all

            def add_sm(new):
                self._made(b, new)
                kdt = kv[b].dtype
                if r == 0:
                    if self.rag:
                        if some is None:
                            kv[b][:, 0].transpose(1, 2)[b_all, n] = new[:, :, 0].to(kdt)
                            return kv[b][:, 0, :, :W].to(new.dtype)
                        n_s = n.index_select(0, some)
                        kv[b][:, 0].transpose(1, 2)[some, n_s] = new[:, :, 0].to(kdt)
                        return kv[b][:, 0, :, :W].index_select(0, some).to(new.dtype)
                    if some is None:
                        kv[b][:, 0, :, n] = new[:, :, 0].to(kdt)
                        return kv[b][:, 0, :, :W].to(new.dtype)
                    kv[b][:, 0, :, n].index_copy_(0, some, new[:, :, 0].to(kdt))
                    return kv[b][:, 0, :, :W].index_select(0, some).to(new.dtype)

                me = self.mid_end
                mr = self.mid.get(r)
                if me and len(me) >= 16 and mi == 0:
                    _coalesce_entries(me, has_fend=True)
                if mr and len(mr) >= 16 and mi == 0:
                    _coalesce_entries(mr, has_fend=False)
                if some is None:
                    win = kv[b][:, 0, :, :W].clone().to(new.dtype)
                    if me:
                        for rows, slots, fends, mine in me:
                            n_lim = n[rows] if self.rag else n
                            hit = (fends <= r) & (slots < n_lim)
                            if hit.any():
                                s_h = slots[hit] if torch.is_tensor(slots) else slots
                                win.transpose(1, 2)[rows[hit], s_h] = mine[mi][hit].to(new.dtype)
                    if mr:
                        for rows, slots, mine in mr:
                            if mi < len(mine):
                                n_lim = n[rows] if self.rag else n
                                hit = (slots < n_lim) if torch.is_tensor(slots) else (slots < n_lim)
                                if torch.is_tensor(hit):
                                    if hit.any():
                                        s_h = slots[hit] if torch.is_tensor(slots) else slots
                                        win.transpose(1, 2)[rows[hit], s_h] = mine[mi][hit].to(new.dtype)
                                elif hit:
                                    win[rows, :, slots] = mine[mi].to(new.dtype)
                    if self.rag:
                        win.transpose(1, 2)[b_all, n] = new[:, :, 0]
                    else:
                        win[:, :, n] = new[:, :, 0]
                else:
                    win = kv[b][:, 0, :, :W].index_select(0, some).to(new.dtype)
                    where = None
                    if me or mr:
                        where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    if me:
                        for rows, slots, fends, mine in me:
                            w_r = where[rows]
                            n_lim = n[rows] if self.rag else n
                            hit = (w_r >= 0) & (fends <= r) & (slots < n_lim)
                            if hit.any():
                                s_h = slots[hit] if torch.is_tensor(slots) else slots
                                win.transpose(1, 2)[w_r[hit], s_h] = mine[mi][hit].to(new.dtype)
                    if mr:
                        for rows, slots, mine in mr:
                            if mi < len(mine):
                                w_r = where[rows]
                                n_lim = n[rows] if self.rag else n
                                hit = (w_r >= 0) & (slots < n_lim)
                                if hit.any():
                                    s_h = slots[hit] if torch.is_tensor(slots) else slots
                                    win.transpose(1, 2)[w_r[hit], s_h] = mine[mi][hit].to(new.dtype)
                    if self.rag:
                        win.transpose(1, 2)[torch.arange(len(some), device=some.device), n.index_select(0, some)] = new[:, :, 0]
                    else:
                        win[:, :, n] = new[:, :, 0]
                self._record_mid(b, r, new, active, some, kdt)
                return win
            return add_sm

        if self.rag:
            W, b_all = self.W, self.b_all

            def add_rag(new):
                self._made(b, new)
                kdt = kv[b].dtype
                if r < D:
                    if some is None:
                        kv[b][:, r].transpose(1, 2)[b_all, n] = new[:, :, 0].to(kdt)
                        return kv[b][:, r, :, :W].to(new.dtype)
                    n_s = n.index_select(0, some)
                    kv[b][:, r].transpose(1, 2)[some, n_s] = new[:, :, 0].to(kdt)
                    return kv[b][:, r, :, :W].index_select(0, some).to(new.dtype)
                ts = min(max(D, min(r, self.R - 1)), kv[b].shape[1] - 1)
                if some is None:
                    win = kv[b][:, ts, :, :W].clone().to(new.dtype)
                    bi = self._deep_bi(b)
                    for rows, slots, mine in deep.get(r, ()):
                        hit = slots < n[rows]
                        if hit.any():
                            s_h = slots[hit] if torch.is_tensor(slots) else slots
                            win.transpose(1, 2)[rows[hit], s_h] = mine[bi][hit].to(new.dtype)
                    win.transpose(1, 2)[b_all, n] = new[:, :, 0]
                    if b == first:
                        r_act = active[:, 0].nonzero()[:, 0]
                        deep.setdefault(r, []).append((r_act, n[r_act].clone(), []))
                    deep[r][-1][2].append(new[deep[r][-1][0], :, 0].to(kdt))
                    return win
                win = kv[b][:, ts, :, :W].index_select(0, some).to(new.dtype)
                entries = deep.get(r)
                if entries:
                    bi = self._deep_bi(b)
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    for rows, slots, mine in entries:
                        w_r = where[rows]
                        hit = (w_r >= 0) & (slots < n[rows])
                        if hit.any():
                            s_h = slots[hit] if torch.is_tensor(slots) else slots
                            win.transpose(1, 2)[w_r[hit], s_h] = mine[bi][hit].to(new.dtype)
                win.transpose(1, 2)[torch.arange(len(some), device=some.device), n.index_select(0, some)] = new[:, :, 0]
                if b == first:
                    deep.setdefault(r, []).append((some, n.index_select(0, some), []))
                deep[r][-1][2].append(new[:, :, 0].to(kdt))
                return win
            return add_rag

        def add(new):
            self._made(b, new)
            kdt = kv[b].dtype
            if r < D:
                if some is None:
                    kv[b][:, r, :, n] = new[:, :, 0].to(kdt)
                    return kv[b][:, r, :, :n + 1].to(new.dtype)
                kv[b][:, r, :, n].index_copy_(0, some, new[:, :, 0].to(kdt))
                return kv[b][:, r, :, :n + 1].index_select(0, some).to(new.dtype)
            ts = min(max(D, min(r, self.R - 1)), kv[b].shape[1] - 1)
            if some is None:
                win = kv[b][:, ts, :, :n + 1].clone().to(new.dtype)  # a pass after the first D: what stopped tokens show it (a copy) ...
                bi = self._deep_bi(b)
                for rows, slot, mine in deep.get(r, ()):            # ... the earlier tokens that ran it themselves ...
                    if torch.is_tensor(slot):
                        hit = slot < n
                        if hit.any():
                            win.transpose(1, 2)[rows[hit], slot[hit]] = mine[bi][hit].to(new.dtype)
                    elif slot < n:
                        win[rows, :, slot] = mine[bi].to(new.dtype)
            else:  # the same for these streams alone: a stream of an earlier token stands at `where` among them, or not at all
                win = kv[b][:, ts, :, :n + 1].index_select(0, some).to(new.dtype)
                entries = deep.get(r)
                if entries:
                    bi = self._deep_bi(b)
                    where = some.new_full((B,), -1).index_copy_(0, some, torch.arange(len(some), device=some.device))
                    for rows, slot, mine in entries:
                        w_r = where[rows]
                        if torch.is_tensor(slot):
                            hit = (w_r >= 0) & (slot < n)
                            if hit.any():
                                win.transpose(1, 2)[w_r[hit], slot[hit]] = mine[bi][hit].to(new.dtype)
                        elif slot < n:
                            hit = w_r >= 0
                            if hit.any():
                                win[w_r[hit], :, slot] = mine[bi][hit].to(new.dtype)
            win[:, :, n] = new[:, :, 0]                         # ... and this one
            if b == first:
                deep.setdefault(r, []).append((active[:, 0].nonzero()[:, 0] if some is None else some, n, []))  # (`some` are those streams)
            deep[r][-1][2].append((new[:, :, 0] if some is not None else new[deep[r][-1][0], :, 0]).to(kdt))
            return win
        return add

    def run(self, b):
        """`held` for `SLM.prefill`'s run of L tokens a stream, pass 0 of every stream: block b's window with their
        keys|values (B, g, L, 2 * hd) filed in slots n..n+L-1, (B, g, n + L, 2 * hd)."""
        n, L = self.n, self.L

        def add(new):
            kv = self._made(b, new)
            kv[:, 0, :, n:n + L] = new.to(kv.dtype)
            return kv[:, 0, :, :n + L].to(new.dtype)
        return add

    def rest(self, b, new):
        """`fill` for `SLM.prefill`'s run, which ran pass 0 alone: loop block b's keys|values of every other pass of every
        stream, (B, passes - 1, g, L, 2 * hd), filed in the run's slots."""
        self.kv[b][:, 1:, :, self.n:self.n + self.L] = new.to(self.kv[b].dtype)

    def kept(self, name, new):
        """`held` for one vector a token, (B, L, .), kept as st[name]: -> the window's, (B, n + L, .)."""
        st, n, L = self.st, self.n, self.L
        if st.get(name) is None:
            st[name] = new.new_zeros(self.B, 2 * self.C, new.shape[-1])
        if self.rag:
            st[name][self.b_all, n] = new[:, 0].to(st[name].dtype)
            return st[name][:, :self.W]
        st[name][:, n:n + L] = new.to(st[name].dtype)
        return st[name][:, :n + L]

    def ran(self, r, some=None):
        """The loop blocks have filed pass r for the streams `some` (all of them where None)."""
        if some is None:
            self.filed.fill_(min(r + 1, self.D))
        elif r < self.D:
            self.filed[some] = r + 1
        if self.sparse_mid and r >= 1:
            if self.true_filed is None:
                self.true_filed = torch.ones(self.B, dtype=torch.long, device=self.filed.device)
            if some is None:
                self.true_filed.fill_(r + 1)
            else:
                self.true_filed[some] = r + 1

    def commit_mid_end(self):
        """Record final stopped `loop[1:]` KV for multi-pass streams (`true_filed >= 2`) so future passes `r >= filed`
        overlay their stopped mid-loop KV over pass 0."""
        if not self.sparse_mid or self.true_filed is None or self._last_mid is None:
            return
        mask = self.true_filed >= 2
        if not mask.any():
            return
        rows = mask.nonzero()[:, 0]
        slots = self.n.index_select(0, rows).clone() if self.rag else torch.full(
            (len(rows),), int(self.n), dtype=torch.long, device=rows.device
        )
        f_ends = self.true_filed.index_select(0, rows)
        mine = [lm.index_select(0, rows) for lm in self._last_mid]
        self.mid_end.append((rows, slots, f_ends, mine))

    def unfiled(self):
        """The passes of this token's slot that no stream filed: -> (streams, passes), for `fill`."""
        return (torch.arange(self.kv[self.first].shape[1], device=self.filed.device) >= self.filed[:, None]).nonzero(as_tuple=True)

    def fill(self, b, row, left, new):
        """Loop block b's keys|values for the passes `unfiled` gave, (len(row), g, 1, 2 * hd), filed in this token's slot."""
        if self.rag:
            self.kv[b].permute(0, 1, 3, 2, 4)[row, left, self.n[row]] = new[:, :, 0].to(self.kv[b].dtype)
        else:
            self.kv[b][:, :, :, self.n][row, left] = new[:, :, 0].to(self.kv[b].dtype)

    def slide(self):
        """At a chunk's end: when both halves are full, the chunk just read is the chunk before from here on."""
        C, deep = self.C, self.deep
        if self.n + self.L == 2 * C:
            for w in (*self.kv, self.st.get("place"), self.st.get("spot")):
                if w is not None:
                    w[..., :C, :] = w[..., C:, :]
            for r in list(deep):  # ... and the tokens that ran later passes go with it, or out of the window
                deep[r] = _slide_entries(deep[r], C, has_fend=False)
                if not deep[r]:
                    del deep[r]
            if self.mid:
                for r in list(self.mid):
                    self.mid[r] = _slide_entries(self.mid[r], C, has_fend=False)
                    if not self.mid[r]:
                        del self.mid[r]
            if self.mid_end:
                self.mid_end[:] = _slide_entries(self.mid_end, C, has_fend=True)

    def slide_rows(self, rows_t):
        """Per-stream `slide` for ragged batched decoding: slides only the streams in `rows_t` whose second half filled."""
        C, deep = self.C, self.deep
        for w in (*self.kv, self.st.get("place"), self.st.get("spot")):
            if w is not None:
                w[rows_t, ..., :C, :] = w[rows_t, ..., C:, :]
        if deep or self.mid or self.mid_end:
            slid = torch.zeros(self.B, dtype=torch.bool, device=rows_t.device)
            slid[rows_t] = True
            for r in list(deep):
                kept = _slide_rows_entries(deep[r], slid, C, has_fend=False)
                if kept:
                    deep[r] = kept
                else:
                    del deep[r]
            if self.mid:
                for r in list(self.mid):
                    kept = _slide_rows_entries(self.mid[r], slid, C, has_fend=False)
                    if kept:
                        self.mid[r] = kept
                    else:
                        del self.mid[r]
            if self.mid_end:
                self.mid_end[:] = _slide_rows_entries(self.mid_end, slid, C, has_fend=True)
