"""Autoregressive decoding (`init_state`, `step`, `prefill`, and inference CUDA graphs) for `SLM`.

Extracted mechanically from `slm/model.py` as a stateless `DecodeMixin` (`class SLM(DecodeMixin, nn.Module)`):
- Zero `nn.Module` inheritance, `__init__`, parameters, buffers, or persistent mixin state (`state_dict` unchanged).
- Resolves `slm.model`-owned registries and monkeypatchable helpers (`_CG_POOLS`, `_step_kernels`, `_isin`,
  `given_now`, `given_run`, `stop_cut`, `_opens`, `_arange`, `_add_stat`, `_TURN`, `_RESULT`) dynamically
  through `sys.modules["slm.model"]` so there is no import cycle and test patches on `slm.model` apply transparently.
"""
import ctypes
import os
import sys

import torch
import torch.nn.functional as F

from .cache import Window
from .layers import rope
from .memory import Pending
from .tok import ASST, PAD


def _m():
    """Return the live `slm.model` module without creating a top-level import cycle."""
    return sys.modules["slm.model"]


class DecodeMixin:
    """Stateless inference/decode methods mixed into `SLM` (`init_state`, `step`, `prefill`, CUDA-graph step)."""

    _prefill_cg_enabled = True

    def init_state(self, B, device):
        w_dt = self.emb.weight.dtype
        dm_dt = self._dm_dtype(w_dt)
        return {
            "pos": 0,                                   # tokens consumed
            **Window.fresh(len(self.pre) + len(self.loop) + self.c.coda),  # the window's entries (slm/cache.py)
            **Pending.fresh(self.c, B, device, w_dt, dm_dtype=dm_dt),  # the memory's: the overlay, the key before, the chunk's writes (slm/memory.py)
            **(self.lex_ent.fresh(B, device, w_dt) if self.c.lex_ent else {}),
            "passes": torch.zeros((), dtype=torch.long, device=device),  # loop passes spent on real tokens, for reporting
            "tokens": torch.zeros((), dtype=torch.long, device=device),  # real (non-padding) tokens consumed
        }

    def reset_state(self, st):
        """Reset an existing non-ragged inference state to `pos=0` IN-PLACE, preserving tensor `data_ptr()`s
        and captured CUDA Graphs (`st['_cg']` / `st['_cg_cache']`) so subsequent conversations start with 0ms CG capture."""
        if isinstance(st.get("pos"), torch.Tensor):
            return self.init_state(len(st["pos"]), st["dM"].device)
        st["pos"] = 0
        st["passes"].zero_()
        st["tokens"].zero_()
        if "each" in st and torch.is_tensor(st["each"]):
            st["each"].zero_()
        for k_t in st.get("kv", ()):
            if k_t is not None:
                k_t.zero_()
        for opt_k in ("deep", "mid"):
            if opt_k in st:
                st[opt_k] = {}
        if "mid_end" in st:
            st["mid_end"] = []
        if "recent" in st:
            st["recent"].clear()
        for opt_t in ("place", "spot", "dM", "retro_kv", "lex_dM"):
            if st.get(opt_t) is not None:
                st[opt_t].zero_()
        if "dM" in st:
            from .memory import mark_dm_zero
            mark_dm_zero(st)
        if st.get("lex_dM") is not None:
            from .memory import mark_lex_zero
            mark_lex_zero(st)
        if st.get("canon") is not None:
            for cb in st["canon"]:
                if cb is not None:
                    cb.zero_()
        if "key" in st:
            kq, kz = st["key"]
            kq.zero_()
            if isinstance(kz, tuple):
                for part in kz:
                    part.zero_()
            else:
                kz.zero_()
        st["buf"] = []
        if st.get("buf_rag") is not None:
            for bt in st["buf_rag"]:
                if bt is not None:
                    bt.zero_()
        if st.get("retro_buf_rag") is not None:
            for bt in st["retro_buf_rag"]:
                if bt is not None:
                    bt.zero_()
        if st.get("near") is not None:
            for j in range(5):
                st["near"][j].zero_()
            st["near"][5] = 0
        if "retro_n" in st:
            st["retro_n"] = 0
            st["retro_buf"] = []
            st["retro_pos"] = None
        if "lex_prev" in st:
            st["lex_prev"].fill_(PAD)
            st["lex_buf"] = []
            st["lex_pend"] = None
            st["lex_has"] = False
            if st.get("lex_buf_rag") is not None:
                for bt in st["lex_buf_rag"]:
                    if bt is not None:
                        bt.zero_()
        if "turn" in st and torch.is_tensor(st["turn"]):
            st["turn"].fill_(PAD)
        if "res" in st and torch.is_tensor(st["res"]):
            st["res"].fill_(PAD)
        return st

    @staticmethod
    def _set_p0_src(cg, src_name, p0_d):
        cg["p0_cur"] = p0_d
        cg["p0_src_st"] = cg[f"{src_name}_st"]
        old = cg["p0_src"]
        if old != src_name:
            sc = cg["src_cache"]
            if old is not None:
                sc[old] = (
                    cg["fin_st"], cg["fin_g"], cg["fin_out"],
                    cg["coda_st"], cg["coda_g"], cg["coda_out"],
                    cg["pr_st"], cg["pr_g"], cg["pr_out"],
                    cg["fin_r_st"], cg["fin_r_g"], cg["fin_r_out"],
                )
            cg["p0_src"] = src_name
            saved = sc.get(src_name)
            if saved is not None:
                (
                    cg["fin_st"], cg["fin_g"], cg["fin_out"],
                    cg["coda_st"], cg["coda_g"], cg["coda_out"],
                    cg["pr_st"], cg["pr_g"], cg["pr_out"],
                    cg["fin_r_st"], cg["fin_r_g"], cg["fin_r_out"],
                ) = saved
            else:
                D = len(cg["pr_st"])
                cg["fin_st"], cg["fin_g"], cg["fin_out"] = 0, None, None
                cg["coda_st"], cg["coda_g"], cg["coda_out"] = 0, None, None
                cg["pr_st"], cg["pr_g"], cg["pr_out"] = [0] * D, [None] * D, [None] * D
                cg["fin_r_st"], cg["fin_r_g"], cg["fin_r_out"] = [0] * D, [None] * D, [None] * D

    @staticmethod
    def _cg_run_stage(cg, name, fn):
        """3-stage non-destructive CUDA Graph lifecycle:
        0 -> side-stream warmup (executes real step, 0 rollback)
        1 -> capture graph (no execution/mutation) + immediate replay (gated on `p0_src_st == 2` for downstream stages)
        2 -> direct graph replay"""
        st_key = f"{name}_st"
        g_key = f"{name}_g"
        o_key = f"{name}_out"
        stage = cg[st_key]
        if stage == 2:
            cg[g_key].replay()
            return cg[o_key]
        if stage == 0 or (name not in ("p0", "p0_fin", "p0_all") and cg["p0_src_st"] < 2):
            s = cg["stream"]
            cur = torch.cuda.current_stream(cg["dev"])
            s.wait_stream(cur)
            with torch.cuda.stream(s):
                out = fn(cg)
            cur.wait_stream(s)
            cg[o_key] = out
            if stage == 0:
                cg[st_key] = 1
            return out
        import gc
        gc_was = gc.isenabled()
        if gc_was:
            gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=cg["pool"], capture_error_mode="thread_local"):
                out = fn(cg)
        finally:
            if gc_was:
                gc.enable()
        cg[g_key] = g
        cg[o_key] = out
        cg[st_key] = 2
        g.replay()
        return out

    @staticmethod
    def _cg_run_indexed(cg, prefix, idx, fn):
        """3-stage CUDA Graph lifecycle for per-pass (`pr[r]`, `fin_r[r]`) stages sharing `cg['pool']`."""
        sts, gs, outs = cg[f"{prefix}_st"], cg[f"{prefix}_g"], cg[f"{prefix}_out"]
        stage = sts[idx]
        if stage == 2:
            gs[idx].replay()
            return outs[idx]
        if stage == 0 or cg["p0_src_st"] < 2:
            s = cg["stream"]
            cur = torch.cuda.current_stream(cg["dev"])
            s.wait_stream(cur)
            with torch.cuda.stream(s):
                out = fn(cg)
            cur.wait_stream(s)
            outs[idx] = out
            if stage == 0:
                sts[idx] = 1
            return out
        import gc
        gc_was = gc.isenabled()
        if gc_was:
            gc.disable()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=cg["pool"], capture_error_mode="thread_local"):
                out = fn(cg)
        finally:
            if gc_was:
                gc.enable()
        gs[idx] = g
        outs[idx] = out
        sts[idx] = 2
        g.replay()
        return out

    def _ensure_static_chunk_bufs(self, st, B, C, dev, overlay, bare, table):
        """Lazily allocate static `(B, C, ...)` chunk ring buffers for non-rag CUDA Graph states (flushing any
        prior `prefill`/eager list entries once) so `run_p0` writes in-place with zero per-token `.clone()` calls."""
        c = self.c
        if overlay and not bare and st.get("buf_rag") is None:
            kq_k, kz_k = st["key"][0], st["key"][1]
            v_dt = self.mem.v.weight.dtype
            g_dt = torch.promote_types(v_dt, torch.float32)
            if isinstance(kz_k, tuple):
                br = (
                    kq_k.new_zeros(B, C, kq_k.shape[-1]),
                    kz_k[0].new_zeros(B, C, kz_k[0].shape[-1]),
                    kz_k[1].new_zeros(B, C, kz_k[1].shape[-1]),
                    torch.zeros(B, C, self.mem.dv, dtype=v_dt, device=dev),
                    torch.zeros(B, C, 1, dtype=g_dt, device=dev),
                )
            else:
                br = (
                    kq_k.new_zeros(B, C, kq_k.shape[-1]),
                    None,
                    kz_k.new_zeros(B, C, kz_k.shape[-1]),
                    torch.zeros(B, C, self.mem.dv, dtype=v_dt, device=dev),
                    torch.zeros(B, C, 1, dtype=g_dt, device=dev),
                )
            if st.get("buf"):
                join = lambda parts: torch.cat(parts, 1)
                kq_l, kz_l, v_l, g_l = zip(*st["buf"])
                kq_c, v_c, g_c = join(kq_l), join(v_l), join(g_l)
                cl = kq_c.shape[1]
                br[0][:, :cl] = kq_c
                if br[1] is not None:
                    br[1][:, :cl] = join([z[0].to(br[1].dtype) for z in kz_l])
                    br[2][:, :cl] = join([z[1] for z in kz_l])
                else:
                    br[2][:, :cl] = join(kz_l)
                br[3][:, :cl] = v_c
                br[4][:, :cl] = g_c
                st["buf"] = []
            st["buf_rag"] = br
            if self.mem.retro_d and st.get("retro_buf_rag") is None:
                rb = (
                    torch.zeros(B, C, c.d, dtype=self.mem.q.weight.dtype, device=dev),
                    torch.zeros(B, C, self.mem.dv, dtype=v_dt, device=dev),
                    torch.zeros(B, C, dtype=torch.bool, device=dev),
                )
                if st.get("retro_buf"):
                    hs, vs, rs = zip(*st["retro_buf"])
                    hc = hs[0] if len(hs) == 1 else torch.cat(hs, 1)
                    vc = vs[0] if len(vs) == 1 else torch.cat(vs, 1)
                    rc = rs[0] if len(rs) == 1 else torch.cat(rs, 1)
                    cl = hc.shape[1]
                    rb[0][:, :cl] = hc
                    rb[1][:, :cl] = vc
                    rb[2][:, :cl] = rc
                    st["retro_buf"] = []
                    st["retro_pos"] = None
                st["retro_buf_rag"] = rb
        if c.lex_ent and overlay and st.get("lex_buf_rag") is None:
            lb = (
                torch.full((B, C), PAD, dtype=torch.long, device=dev),
                torch.zeros(B, C, c.d, dtype=table.dtype, device=dev),
            )
            if st.get("lex_buf"):
                ts_l, xs_l = zip(*st["lex_buf"])
                tc = ts_l[0] if len(ts_l) == 1 else torch.cat(ts_l, 1)
                xc = xs_l[0] if len(xs_l) == 1 else torch.cat(xs_l, 1)
                cl = tc.shape[1]
                lb[0][:, :cl] = tc
                lb[1][:, :cl] = xc
                st["lex_buf"] = []
            st["lex_buf_rag"] = lb

    @staticmethod
    def _advance_pos(self_m, st, win, pend, pos_b, pos_cpu, overlay, dev):
        C = self_m.c.chunk
        if win.rag:
            st["pos"] = pos_b + 1
            pos_cpu = [p + 1 for p in pos_cpu]
            st["_pos_cpu"] = pos_cpu
            done_c = [i for i, p in enumerate(pos_cpu) if p % C == 0]
            if done_c:
                done_t = torch.tensor(done_c, dtype=torch.long, device=dev)
                pend.end_rows(done_c, done_t)
                if self_m.c.lex_ent and overlay:
                    self_m.lex_ent.end_rows(st, done_t)
                slide_c = [i for i in done_c if pos_cpu[i] >= 2 * C]
                if slide_c:
                    win.slide_rows(torch.tensor(slide_c, dtype=torch.long, device=dev))
        else:
            st["pos"] += 1
            if st["pos"] % C == 0:
                pend.end()
                if self_m.c.lex_ent and overlay:
                    self_m.lex_ent.end(st)
                win.slide()

    def _get_step_cg(self, tok, st, win, pend, overlay, bare, table, sk_step, has_pick=False):
        """Return (or lazily initialize) the per-state CUDA Graph bundle for `SLM.step()`, or None if ineligible."""
        if os.environ.get("SLM_NO_CUDA_GRAPH") == "1":
            return None
        c = self.c
        if (not len(self.loop)) or c.chunk > 1024 or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return None
        # Require all lazy buffers already allocated (guaranteed after 1 eager step or prefill!)
        kv = st.get("kv")
        if not kv or any(k is None for k in kv):
            return None
        if c.pre_canon:
            cs = st.get("canon")
            if not cs or any(cb is None for cb in cs):
                return None
        if c.point and ("place" not in st or "spot" not in st):
            return None
        if c.fed_once and ("turn" not in st or "res" not in st):
            return None
        if not (torch.is_tensor(st.get("tokens")) and torch.is_tensor(st.get("passes"))):
            return None
        if not bare:
            if not isinstance(st["key"][1], tuple):
                return None
            if win.rag and overlay:
                br = st.get("buf_rag")
                if br is None or br[1] is None:
                    return None
                if self.mem.retro_d and st.get("retro_buf_rag") is None:
                    return None
        if c.lex_ent and overlay and win.rag and st.get("lex_buf_rag") is None:
            return None

        B, C, D, top = len(tok), c.chunk, c.max_loops, c.top
        first = len(self.pre)
        dev = tok.device
        if not win.rag:
            self._ensure_static_chunk_bufs(st, B, C, dev, overlay, bare, table)
        max_pos = max(st["_pos_cpu"]) if win.rag else int(st["pos"])
        rope_tbl = rope(0, max(16384, max_pos + 1), c.hd, dev, grown=True)
        tbl_read = self.table(read=True)
        out_bias = self.out_bias()
        qkva_ptrs = tuple(
            blk._qkva_weight().data_ptr()
            for grp in (self.pre, self._all_loop_blocks(), self.coda if c.coda else ())
            for blk in grp
            if blk.agate is not None
        )
        mem_ptrs = (self.mem._w_q_all().data_ptr(), self.mem._w_o_all().data_ptr()) if self.mem.read_h > 1 else ()
        lb_ptr = self._loopback_bias(torch.float32).data_ptr() if c.loopback else 0
        moe_cast_ptrs = tuple(
            (m._w_fc_cast.data_ptr() if m._w_fc_cast is not None else 0,
             m._w_out_cast.data_ptr() if m._w_out_cast is not None else 0)
            for m in self.modules() if hasattr(m, "_w_fc_cast") and getattr(m, "_tied_src", None) is None
        )
        # Unify `dm_zero_flag` and `lex_has_flag` when linear projections are bias-free (`f(0) == 0` exact!):
        # `st["dM"]` and `st["lex_dM"]` start at exact 0.0 and are updated in-place by `Pending.end()` / `LexEnt.end()`,
        # so reading them unconditionally inside the graph is 100% bit-exact and eliminates the ~30-46 ms CG recaptures
        # at chunk boundaries (`pos=1024` and `pos=2048`).
        from .memory import is_lex_zero
        lex_zero_safe = bool(
            c.lex_ent and overlay and self.lex_ent.o_ent.bias is None
            and (win.rag or bool(st.get("lex_has", False)) or is_lex_zero(st))
        )
        lex_has_flag = (
            True if lex_zero_safe else (
                (bool(st.get("_lex_has_any", False)) if win.rag else bool(st.get("lex_has", False)))
                if (c.lex_ent and overlay)
                else False
            )
        )
        ac_on = torch.is_autocast_enabled("cuda")
        ac_dt = torch.get_autocast_dtype("cuda") if ac_on else None
        dm_zero_safe = bool(
            overlay and not bare
            and self.mem.o.bias is None
            and (getattr(self.mem, "o_extra", None) is None or self.mem.o_extra.bias is None)
        )
        dm_zero_flag = False if dm_zero_safe else bool(pend.dm_zero)
        has_each = "each" in st
        br_cur = st.get("buf_rag") if (overlay and not bare) else None
        rb_cur = st.get("retro_buf_rag") if (overlay and not bare and self.mem.retro_d) else None
        lb_cur = st.get("lex_buf_rag") if (c.lex_ent and overlay) else None

        key = (
            B, len(self.loop), c.loop_regimes, win.rag, bool(win.sparse_mid), bool(overlay), bool(bare), dm_zero_flag, lex_has_flag, bool(has_pick),
            table.dtype, table.data_ptr(), tbl_read.data_ptr(), out_bias.data_ptr() if out_bias is not None else 0, ac_on, ac_dt,
            rope_tbl.data_ptr(),
            tuple((k.data_ptr(), k.shape, k.dtype) for k in kv),
            0 if bare else st["dM"].data_ptr(),
            0 if bare else st["key"][0].data_ptr(),
            0 if bare else st["key"][1][0].data_ptr(),
            0 if bare else st["key"][1][1].data_ptr(),
            st["place"].data_ptr() if c.point else 0,
            st["spot"].data_ptr() if c.point else 0,
            tuple(cb.data_ptr() for cb in st["canon"]) if c.pre_canon else (),
            br_cur[0].data_ptr() if br_cur is not None else 0,
            rb_cur[0].data_ptr() if rb_cur is not None else 0,
            lb_cur[0].data_ptr() if lb_cur is not None else 0,
            st["lex_dM"].data_ptr() if (c.lex_ent and overlay) else 0,
            st["turn"].data_ptr() if c.fed_once else 0,
            st["res"].data_ptr() if c.fed_once else 0,
            st["tokens"].data_ptr(), st["passes"].data_ptr(),
            st["each"].data_ptr() if has_each else 0,
            qkva_ptrs, mem_ptrs, lb_ptr, moe_cast_ptrs,
        )
        cg = st.get("_cg")
        if cg is not None and cg["key"] == key:
            return cg
        cg_cache = st.get("_cg_cache")
        if cg_cache is not None and key in cg_cache:
            cg = cg_cache[key]
            st["_cg"] = cg
            return cg

        W_static = 2 * C
        cg_pools = _m()._CG_POOLS
        pool_key = str(dev)
        if pool_key not in cg_pools:
            shared_pool = torch.cuda.graph_pool_handle()
            shared_stream = torch.cuda.Stream(device=dev)
            # Keep a 1-element sentinel graph attached so PyTorch never reaps `shared_pool` when
            # sequential states (`eval` -> `rollout`) momentarily have 0 active step graphs (`use_count > 0`).
            g_keep = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_keep, pool=shared_pool, capture_error_mode="thread_local"):
                _keep_t = torch.zeros(1, device=dev)
            cg_pools[pool_key] = (shared_pool, shared_stream, g_keep, _keep_t)
        shared_pool, shared_stream = cg_pools[pool_key][0], cg_pools[pool_key][1]
        if win.rag:
            meta_cpu = meta_gpu = meta_arr = meta_evs = meta_used = None
            tok_t = torch.empty((B,), dtype=torch.long, device=dev)
            pos_t = torch.empty((B,), dtype=torch.long, device=dev)
            n_t = torch.empty((B,), dtype=torch.long, device=dev)
            c_t = torch.empty((B,), dtype=torch.long, device=dev)
            pick_gmeta = pick_rep_ids = pick_bf_ids = pick_bd_ids = pick_rep_pen = pick_saved = None
        elif has_pick and B == 1:
            # Pack [tok, pos, n, c, n_rep, n_bf, n_bd, rep_ids[256], ban_fixed[32], ban_dyn[128]] into ONE pinned H2D buffer
            # (always synchronized on `pick_pack.tolist()` before `step()` returns -> race-free with 1 slot).
            meta_cpu = torch.zeros((423,), dtype=torch.long, pin_memory=True)
            meta_gpu = torch.zeros((423,), dtype=torch.long, device=dev)
            meta_arr = (ctypes.c_int64 * 423).from_address(meta_cpu.data_ptr())
            meta_evs = meta_used = None
            tok_t, pos_t, n_t, c_t = meta_gpu[0:1], meta_gpu[1:2], meta_gpu[2:3], meta_gpu[3:4]
            pick_gmeta = meta_gpu[4:7]
            pick_rep_ids = meta_gpu[7:263]
            pick_bf_ids = meta_gpu[263:295]
            pick_bd_ids = meta_gpu[295:423]
            pick_rep_pen = torch.ones((), dtype=torch.float32, device=dev)
            pick_saved = torch.empty((128,), dtype=table.dtype, device=dev)
        else:
            # 16-slot pinned ring with per-slot CUDA Events: 0-stall & 100% race-free even when `thr == 0.0` runs async!
            meta_cpu = torch.empty((16, 3, B), dtype=torch.long, pin_memory=True)
            meta_gpu = torch.empty((3, B), dtype=torch.long, device=dev)
            meta_arr = tuple((ctypes.c_int64 * 3).from_address(meta_cpu[s].data_ptr()) for s in range(16)) if B == 1 else None
            meta_evs = [torch.cuda.Event() for _ in range(16)]
            meta_used = [False] * 16
            tok_t = torch.empty((B,), dtype=torch.long, device=dev)
            pos_t, n_t, c_t = meta_gpu[0], meta_gpu[1], meta_gpu[2]
            pick_gmeta = pick_rep_ids = pick_bf_ids = pick_bd_ids = pick_rep_pen = pick_saved = None
        has_pr = bool(D > 1 and not win.sparse_mid)
        pr_x_t = torch.empty((B, 1, c.d), dtype=table.dtype, device=dev) if has_pr else None
        pr_active_t = torch.empty((B, 1), dtype=torch.bool, device=dev) if has_pr else None
        pr_lanes_t = torch.empty((B, 1, c.lanes - 1, c.d), dtype=table.dtype, device=dev) if (has_pr and c.lanes > 1) else None
        pr_phist_t = (
            torch.empty((B, 1, self.PASS_HIST, c.d + c.pass_attn), dtype=table.dtype, device=dev)
            if (has_pr and c.pass_attn)
            else None
        )
        pr_ymid_t = (
            [torch.empty((B, 1, c.d), dtype=table.dtype, device=dev) for _ in range(max(0, len(self.loop) - 1))]
            if (has_pr and c.loop_mid_kv and len(self.loop) > 1)
            else None
        )
        pr_sgmid_t = (
            torch.empty((B, 1, c.d), dtype=table.dtype, device=dev)
            if (has_pr and c.loop_split_gates and c.loop_mid_kv and len(self.loop) > 1)
            else None
        )
        cg = {
            "key": key,
            "dev": dev,
            "pool": shared_pool,
            "stream": shared_stream,
            "tok": tok_t,
            "pos": pos_t,
            "n": n_t,
            "c": c_t,
            "meta_cpu": meta_cpu,
            "meta_gpu": meta_gpu,
            "meta_arr": meta_arr,
            "meta_evs": meta_evs,
            "meta_used": meta_used,
            "meta_slot": 0,
            "has_pick": bool(pick_gmeta is not None),
            "pick_rep_pen": pick_rep_pen,
            "pick_last_rep": None,
            "pick_last_bf": None,
            "pick_bd_ids": pick_bd_ids,
            "pick_saved": pick_saved,
            "cut": torch.empty((B, 1), dtype=torch.float32, device=dev),
            "last_thr": None,
            "x_coda": None,
            "has_pr": has_pr,
            "pr_x": pr_x_t,
            "pr_active": pr_active_t,
            "pr_lanes": pr_lanes_t,
            "pr_phist": pr_phist_t,
            "pr_ymid": pr_ymid_t,
            "pr_sgmid": pr_sgmid_t,
            "p0_src": None, "p0_src_st": 0, "p0_cur": None, "src_cache": {},
            "p0_st": 0, "p0_g": None, "p0_out": None,
            "p0_fin_st": 0, "p0_fin_g": None, "p0_fin_out": None,
            "p0_all_st": 0, "p0_all_g": None, "p0_all_out": None,
            "fin_st": 0, "fin_g": None, "fin_out": None,
            "coda_st": 0, "coda_g": None, "coda_out": None,
            "pr_st": [0] * D, "pr_g": [None] * D, "pr_out": [None] * D,
            "fin_r_st": [0] * D, "fin_r_g": [None] * D, "fin_r_out": [None] * D,
            "need_say_chk": bool(c.feed and 0 < top - 1 and not (0 >= D - 1 and top > D)),
            "pin_flags": torch.empty(B + (1 if (c.feed and 0 < top - 1 and not (0 >= D - 1 and top > D)) else 0), dtype=torch.bool, pin_memory=True),
            "ev_p0": torch.cuda.Event(),
        }

        # Snapshot tensor refs so closures do NOT retain `st` (breaks st -> cg -> fn -> st cycle!)
        is_rag = win.rag
        sparse_mid = win.sparse_mid
        canon_t = tuple(st["canon"]) if c.pre_canon else None
        place_t = st["place"] if c.point else None
        spot_t = st["spot"] if c.point else None
        turn_t = st["turn"] if c.fed_once else None
        res_t = st["res"] if c.fed_once else None
        tok_cnt, pass_cnt = st["tokens"], st["passes"]
        each_t = st["each"] if has_each else None
        dM_t = st["dM"]
        key_t = st["key"]
        br_t = br_cur
        rb_t = rb_cur
        lex_buf_rag_t = lb_cur
        lex_dM_t = st["lex_dM"] if (c.lex_ent and overlay) else None
        lex_has_t = st["lex_has"] if (c.lex_ent and overlay and is_rag) else None

        def run_p0(cg_d):
            tok_g, pos_g, n_g, c_g, cut_g = cg_d["tok"], cg_d["pos"], cg_d["n"], cg_d["c"], cg_d["cut"]
            cis_g = rope_tbl[pos_g][:, None]
            x = F.embedding(tok_g, tbl_read)[:, None]
            v0 = None
            vs_p = [x] if (c.block_attn_res and len(self.pre)) else None
            for b, blk in enumerate(self.pre):
                cbuf = canon_t[b] if c.pre_canon else None
                kv_pass = kv[b][:, 0]
                def skv_pre(new, _kv=kv_pass):
                    sk_step.kv_write_step(_kv, new, n_g)
                    return _kv, n_g, None, W_static
                if c.v_res and b == 0:
                    hi, v0 = blk.step(x, cis_g, None, keep_v=True, canon_buf=cbuf, step_kv=skv_pre)
                else:
                    hi = blk.step(x, cis_g, None, v0=v0, canon_buf=cbuf, step_kv=skv_pre)
                if vs_p is not None:
                    vs_p.append(hi - x)
                    x = self._block_ar(vs_p, self.pre_ar_q[b])
                else:
                    x = hi
            if c.lex_ent and overlay:
                x = self.lex_ent.read_and_file_graph(tok_g, x, lex_buf_rag_t, lex_dM_t, lex_has_t, c_g, is_rag, lex_has_flag, sk_step)
            x_pre = x
            xa = self.anchor * x if c.anchor else None
            if c.point:
                here = F.rms_norm(x, x.shape[-1:])
                sk_step.vec_write_step(place_t, here[:, 0], n_g)
                sk_step.vec_write_step(spot_t, self.spots(here)[:, 0], n_g)
            real = (tok_g != PAD)[:, None]
            if c.fed_once:
                before_r = res_t.clone()
                new_t = torch.where(_m()._isin(tok_g, _m()._TURN), tok_g, turn_t)
                new_r = torch.where(_m()._isin(tok_g, _m()._RESULT), tok_g, res_t)
                turn_t.copy_(new_t)
                res_t.copy_(new_r)
                once = (~((new_t == ASST) & ~_m()._opens(tok_g, new_r, before_r)))[:, None]
            else:
                once = None
            real_sum = real.sum()
            tok_cnt.add_(real_sum)
            pass_cnt.add_(real_sum)
            if has_each:
                each_t[:, 1].add_(real[:, 0])
                each_t[:, 0].add_(real[:, 0])

            begin = x if xa is None else x + xa
            y = begin + self.passes[0]
            def _p0_mem(yin):
                h_m, q_m, code_m = self.mem.query_heads(yin) if self.mem.read_h > 1 else self.mem.query(yin)
                q_w = q_m[..., 0, :] if self.mem.read_h > 1 else q_m
                c_w = self.mem.each(code_m, lambda part: part[..., 0, :]) if self.mem.read_h > 1 else code_m
                v_f, g_f = self.mem.record(h_m, real)
                kq_p, kz_p = key_t[0], key_t[1]
                if self.mem.read_h > 1 and code_m[0].ndim == 4:
                    if dm_zero_flag:
                        got = q_m.new_zeros(B, 1, self.mem.o.out_features, dtype=self.mem.o.weight.dtype)
                    else:
                        got = self.mem.out_heads(q_m, [self.mem.recall_heads(code_m, dM_t)])
                else:
                    got = q_m.new_zeros(B, 1, self.mem.o.out_features, dtype=self.mem.o.weight.dtype) if dm_zero_flag else self.mem.read(q_m, code_m, dM_t)
                if br_t is not None:
                    sk_step.vec_write_step(br_t[0], kq_p[:, 0], c_g)
                    if br_t[1] is not None:
                        sk_step.vec_write_step(br_t[1], kz_p[0][:, 0].to(br_t[1].dtype), c_g)
                        sk_step.vec_write_step(br_t[2], kz_p[1][:, 0], c_g)
                    else:
                        sk_step.vec_write_step(br_t[2], kz_p[:, 0], c_g)
                    sk_step.vec_write_step(br_t[3], v_f[:, 0], c_g)
                    sk_step.vec_write_step(br_t[4], g_f[:, 0], c_g)
                    if rb_t is not None:
                        sk_step.vec_write_step(rb_t[0], h_m[:, 0], c_g)
                        sk_step.vec_write_step(rb_t[1], v_f[:, 0], c_g)
                        sk_step.vec_write_step(rb_t[2], real[:, 0], c_g)
                key_t[0].copy_(q_w)
                key_t[1][0].copy_(c_w[0])
                key_t[1][1].copy_(c_w[1])
                return yin + got.to(yin.dtype)

            if not bare:
                y = _p0_mem(y)
            y_mid_list = [] if (c.loop_mid_kv and not sparse_mid) else None
            for i, blk in enumerate(self.loop):
                kv_pass = kv[first + i][:, 0]
                def skv_loop(new, _kv=kv_pass):
                    sk_step.kv_write_step(_kv, new, n_g)
                    return _kv, n_g, None, W_static
                y = blk.step(y, cis_g, None, v0=v0, step_kv=skv_loop)
                if y_mid_list is not None and i < len(self.loop) - 1:
                    y_mid_list.append(y)
                    if pr_ymid_t is not None:
                        pr_ymid_t[i].copy_(y)

            x_new = y
            if pr_x_t is not None:
                pr_x_t.copy_(x_new)

            h = self.norm(x_new)
            stop = self._halt(h, x_new, x_pre)
            need_say_chk = cg_d["need_say_chk"]
            gate = self.says(h) if (c.feed and ((0 >= D - 1 and top > D) or need_say_chk)) else None
            if 0 >= D - 1 and top > D:
                active = self.onward(h, stop, cut_g, gate=gate) & real
            else:
                active = ~(stop > cut_g)
            if once is not None:
                active = active & ~once
            flags = torch.cat((active[:, 0], ((gate[..., 0] > 0) & active).any().view(1))) if need_say_chk else active[:, 0]
            return {
                "x": x_new, "x_pre": x_pre, "xa": xa, "v0": v0,
                "cis": cis_g, "begin": begin, "h": h, "gate": gate, "real": real, "real_sum": real_sum,
                "active": active, "flags": flags, "y_mid": y_mid_list,
            }

        def _fill_unrun_loop_kv_cg(last_r, base_x, y_mid_src, sg_mid_src, v0_f, cis_g, n_g, use_sparse_mid=False):
            P = kv[first].shape[1]
            p_start = last_r + 1
            if P <= p_start:
                return
            p_hi = min(P, D)
            n_blks = 1 if use_sparse_mid else len(self.loop)
            for i in range(n_blks):
                kv_blk = kv[first + i]
                if c.loop_mid_kv and i > 0:
                    src_reg = self._loop_regime(last_r)
                    max_reg = self._loop_regime(P - 1)
                    if src_reg == max_reg:
                        sk_step.kv_copy_pass0_step(kv_blk, n_g, src_p=last_r, dst_start=p_start)
                    elif (sg_mid_src is None and max_reg - src_reg >= 2
                          and sk_step is not None and sk_step.can_triton_step(y_mid_src[i - 1], self.loop[i].hd)
                          and y_mid_src[i - 1].shape[1] == 1 and not torch.is_grad_enabled() and y_mid_src[i - 1].is_cuda):
                        y_in = y_mid_src[i - 1]
                        y_norm = F.rms_norm(y_in, (y_in.shape[-1],), eps=1e-6)
                        w_fused = self._stacked_mid_kv_weight(i, src_reg, max_reg, y_norm.dtype)
                        kv_all = F.linear(y_norm, w_fused)
                        n_reg = max_reg - src_reg
                        kv_slices = kv_all.chunk(n_reg, dim=-1)
                        for k_off, reg in enumerate(range(src_reg + 1, max_reg + 1)):
                            blk_r = self._loop_for(reg)[i]
                            kv_r = sk_step.kv_rope_v_step(
                                kv_slices[k_off], cis_g, blk_r.gk if blk_r.qk else None, v0_f, blk_r.v_lam, blk_r.g, blk_r.hd,
                            )
                            sk_step.kv_write_step(kv_blk[:, reg], kv_r, n_g)
                            if reg == max_reg and reg + 1 < P:
                                sk_step.kv_copy_pass0_step(kv_blk, n_g, src_p=reg, dst_start=reg + 1)
                    else:
                        for reg in range(src_reg + 1, max_reg + 1):
                            kv_r = self._loop_for(reg)[i].kv(y_mid_src[i - 1], cis_g, v0=v0_f, sg_msg=sg_mid_src)
                            sk_step.kv_write_step(kv_blk[:, reg], kv_r, n_g)
                            if reg == max_reg and reg + 1 < P:
                                sk_step.kv_copy_pass0_step(kv_blk, n_g, src_p=reg, dst_start=reg + 1)
                else:
                    if p_start < p_hi:
                        cur = p_start
                        while cur < p_hi:
                            reg = self._loop_regime(cur)
                            pe_r = p_hi if reg == c.loop_regimes - 1 else min(p_hi, reg + 1)
                            copy_d_r = (P > D) and (pe_r == D) and (self._loop_regime(D) == reg)
                            if pe_r - cur == 1:
                                kv_1 = self._loop_for(reg)[i].kv(base_x + self.passes[cur], cis_g, v0=v0_f)
                                sk_step.kv_write_step(kv_blk[:, cur], kv_1, n_g)
                                if copy_d_r:
                                    sk_step.kv_copy_pass0_step(kv_blk, n_g, src_p=cur, dst_start=D)
                            else:
                                lifts_r = self.passes[_m()._arange(cur, pe_r, dev)]
                                kv_u = self._loop_for(reg)[i].kv_passes_factored(base_x, lifts_r, cis_g, v0=v0_f)
                                sk_step.kv_fill_1pass_step(kv_blk, kv_u, n_g, copy_d=copy_d_r, p_start=cur)
                            cur = pe_r
                    if P > D:
                        copied_d = (p_start < p_hi) and (self._loop_regime(D) == self._loop_regime(D - 1))
                        for s in range(D, P):
                            if s == D and copied_d:
                                continue
                            kv_s = self._loop_for(self._loop_regime(s))[i].kv(base_x + self.passes[D - 1], cis_g, v0=v0_f)
                            sk_step.kv_write_step(kv_blk[:, s], kv_s, n_g)

        def _fin_body(x_f, xa_f, v0_f, cis_g, n_g, y_mid_f=None):
            P = kv[first].shape[1]
            if P > 1:
                base_x = x_f if xa_f is None else x_f + xa_f
                _fill_unrun_loop_kv_cg(0, base_x, y_mid_f, None, v0_f, cis_g, n_g, use_sparse_mid=sparse_mid)
            xc = x_f
            if c.coda:
                coda_base = first + len(self.loop)
                vs_c = [xc] if c.block_attn_res else None
                for ci_b, (b, blk) in enumerate(enumerate(self.coda, coda_base)):
                    kv_pass = kv[b][:, 0]
                    def skv_coda(new, _kv=kv_pass):
                        sk_step.kv_write_step(_kv, new, n_g)
                        return _kv, n_g, None, W_static
                    hi = blk.step(xc, cis_g, None, step_kv=skv_coda)
                    if vs_c is not None:
                        vs_c.append(hi - xc)
                        xc = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                    else:
                        xc = hi
            return F.linear(self.project_out(self.norm(xc)), table, out_bias)[:, 0]

        use_pick_g = bool(pick_gmeta is not None)

        def _pick_on_logits(logits):
            sk_step.apply_guards_step(logits[0], pick_gmeta, pick_rep_pen, pick_rep_ids, pick_bf_ids, pick_bd_ids, pick_saved)
            mv, mi = logits[0].max(-1)
            return mi.view(1), torch.isfinite(mv).to(torch.long).view(1)

        def run_fin(cg_d):
            p0 = cg_d["p0_cur"]
            logits = _fin_body(p0["x"], p0["xa"], p0["v0"], p0["cis"], cg_d["n"], y_mid_f=p0["y_mid"])
            if use_pick_g:
                mi, ok = _pick_on_logits(logits)
                return logits, torch.cat((mi, ok))
            return logits

        def run_p0_fin(cg_d):
            """Single fused 1-pass CUDA Graph (`p0` + speculative `fin`): 1 graph launch & 0 mid-step sync bubble.
            Speculative KV writes at slot `n_g` for passes `1..P-1` and `coda` are 100% overwritten on multi-pass fallback."""
            p0 = run_p0(cg_d)
            logits = _fin_body(p0["x"], p0["xa"], p0["v0"], p0["cis"], cg_d["n"], y_mid_f=p0["y_mid"])
            p0["logits"] = logits
            if use_pick_g:
                mi, ok = _pick_on_logits(logits)
                p0["pick_pack"] = torch.cat((p0["flags"].to(torch.long), mi, ok))
            return p0

        def run_p0_all(cg_d):
            """Single fused all-D CUDA Graph (`p0` + masked passes `1..D-1` + pass-D fill + `coda` + LM head).
            1 graph launch & 1 2-bool D2H guard check for all D passes; falls back cleanly to `pr[1..]` / `r>=D`
            from untouched `p0` outputs if any thought fires or any stream continues past D."""
            p0 = run_p0(cg_d)
            x = p0["x"]
            xa_f, v0_f, cis_g = p0["xa"], p0["v0"], p0["cis"]
            real_g = p0["real"]
            n_g, cut_g = cg_d["n"], cg_d["cut"]
            active = p0["active"]
            # Check pass-0 thought trigger (only active streams)
            any_say_ever = ((p0["gate"][..., 0] > 0) & active).any() if (c.feed and p0["gate"] is not None) else torch.zeros((), dtype=torch.bool, device=dev)
            if 0 >= D - 1 and top > D:
                any_say_ever = any_say_ever | active.any()
            lanes_cur = self._mhc_write(p0["h"], x - p0["begin"], None, first=True) if c.lanes > 1 else None
            phist_cur = (
                self._phist_init(p0["x_pre"], p0["h"], delta0=(x - p0["begin"]) if c.loopback else None)
                if c.pass_attn
                else None
            )
            y_mid_cur = list(p0["y_mid"]) if p0["y_mid"] is not None else None
            sg_mid_cur = None
            extra_passes = torch.zeros((), dtype=torch.long, device=dev)
            extra_each = torch.zeros((B,), dtype=torch.long, device=dev) if has_each else None
            r_lim = min(D, top)
            for r_idx in range(1, r_lim):
                on = active[..., None]
                x_prev = x
                begin = x if xa_f is None else x + xa_f
                hn_in = self.norm(x) if (lanes_cur is not None or phist_cur is not None or c.step_gate or c.loop_split_gates) else None
                if lanes_cur is not None:
                    begin = begin + torch.where(on, self._mhc_read(hn_in, lanes_cur), 0)
                if phist_cur is not None:
                    hm_r = None if r_idx >= self.PASS_HIST - 1 else self._phist_mask(r_idx, dev)
                    begin = begin + torch.where(on, self._ares_read(hn_in, phist_cur, hm_r), 0)
                lift_r = self.passes[r_idx]
                sg_msg = self._sg_msg(hn_in, begin, x, lift_r, on) if c.loop_split_gates else None
                if sg_msg is not None and y_mid_cur is not None:
                    sg_mid_cur = sg_msg if sg_mid_cur is None else torch.where(on, sg_msg, sg_mid_cur)
                y = begin + lift_r
                if not bare:
                    y_m = _pr_mem_read(y)
                    y = torch.where(on, y_m, y)
                for i, blk in enumerate(self._loop_for(self._loop_regime(r_idx))):
                    sg_i = sg_mid_cur if (i > 0 and sg_mid_cur is not None) else sg_msg
                    kv_pass = kv[first + i][:, r_idx]
                    def skv_loop_a(new, _kv=kv_pass):
                        sk_step.kv_write_step(_kv, new, n_g)
                        return _kv, n_g, None, W_static
                    out = blk.step(y, cis_g, None, v0=v0_f, step_kv=skv_loop_a, sg_msg=sg_i)
                    if y_mid_cur is not None and i < len(y_mid_cur):
                        y = torch.where(on, out, y_mid_cur[i])
                        y_mid_cur[i] = y
                    else:
                        y = torch.where(on, out, y)
                x_new = y
                if c.step_gate:
                    x_new = self._step_gate_apply(hn_in, x_new, x_prev)
                x = torch.where(on, x_new, x_prev)
                h = self.norm(x)
                stop = self._halt(h, x, x_prev)
                act_real = active & real_g
                extra_passes = extra_passes + act_real.sum()
                if has_each:
                    extra_each = extra_each + act_real[:, 0]
                must_say_r = (r_idx >= D - 1 and top > D)
                need_say_r = bool(c.feed and r_idx < top - 1 and not must_say_r)
                gate = self.says(h) if (c.feed and ((r_idx >= D - 1 and top > D) or need_say_r)) else None
                if r_idx >= D - 1 and top > D:
                    active = active & self.onward(h, stop, cut_g, gate=gate) & real_g
                else:
                    active = active & ~(stop > cut_g)
                if r_idx < r_lim - 1:
                    if c.feed and gate is not None:
                        any_say_ever = any_say_ever | ((gate[..., 0] > 0) & active).any()
                    if lanes_cur is not None:
                        lanes_cur = self._mhc_write(h, x_new - begin, lanes_cur, on=on[..., 0])
                    if phist_cur is not None:
                        phist_cur = self._phist_push(phist_cur, h, on, delta=(x_new - begin) if c.loopback else None)
            still_deep = active.any() if (top > D) else torch.zeros((), dtype=torch.bool, device=dev)
            ok = ~(any_say_ever | still_deep)
            # Commit extra pass stats ONLY when fast path is accepted (0 rollback if fallback runs!)
            pass_cnt.add_(torch.where(ok, extra_passes, 0))
            if has_each:
                each_t[:, 0].add_(torch.where(ok, extra_each, 0))
            # Fill tail slots D..P-1 when P > D
            P = kv[first].shape[1]
            if P > D:
                base_x = x if xa_f is None else x + xa_f
                rest_d = base_x + self.passes[D - 1]
                same_all = (self._loop_regime(D) == self._loop_regime(D - 1)) and (self._loop_regime(D) == self._loop_regime(P - 1))
                for i in range(len(self.loop)):
                    kv_blk = kv[first + i]
                    if c.loop_mid_kv and i > 0 and same_all:
                        sk_step.kv_copy_pass0_step(kv_blk, n_g, src_p=D - 1, dst_start=D)
                        continue
                    for s in range(D, P):
                        blk_s = self._loop_for(self._loop_regime(s))[i]
                        if c.loop_mid_kv and i > 0:
                            kv_s = blk_s.kv(y_mid_cur[i - 1], cis_g, v0=v0_f, sg_msg=sg_mid_cur)
                        else:
                            kv_s = blk_s.kv(rest_d, cis_g, v0=v0_f)
                        sk_step.kv_write_step(kv_blk[:, s], kv_s, n_g)
            xc = x
            if c.coda:
                coda_base = first + len(self.loop)
                vs_c = [xc] if c.block_attn_res else None
                for ci_b, (b, blk) in enumerate(enumerate(self.coda, coda_base)):
                    kv_pass = kv[b][:, 0]
                    def skv_coda_a(new, _kv=kv_pass):
                        sk_step.kv_write_step(_kv, new, n_g)
                        return _kv, n_g, None, W_static
                    hi = blk.step(xc, cis_g, None, step_kv=skv_coda_a)
                    if vs_c is not None:
                        vs_c.append(hi - xc)
                        xc = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                    else:
                        xc = hi
            logits_all = F.linear(self.project_out(self.norm(xc)), table, out_bias)[:, 0]
            p0["logits"] = logits_all
            all_fl = torch.stack((any_say_ever, still_deep))
            p0["all_flags"] = all_fl
            if use_pick_g:
                mi, ok = _pick_on_logits(logits_all)
                p0["all_pick_pack"] = torch.cat((all_fl.to(torch.long), mi, ok))
            return p0

        def run_coda(cg_d):
            p0 = cg_d["p0_cur"]
            xc, cis_g, n_g = cg_d["x_coda"], p0["cis"], cg_d["n"]
            if c.coda:
                coda_base = first + len(self.loop)
                vs_c = [xc] if c.block_attn_res else None
                for ci_b, (b, blk) in enumerate(enumerate(self.coda, coda_base)):
                    kv_pass = kv[b][:, 0]
                    def skv_coda(new, _kv=kv_pass):
                        sk_step.kv_write_step(_kv, new, n_g)
                        return _kv, n_g, None, W_static
                    hi = blk.step(xc, cis_g, None, step_kv=skv_coda)
                    if vs_c is not None:
                        vs_c.append(hi - xc)
                        xc = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                    else:
                        xc = hi
            return F.linear(self.project_out(self.norm(xc)), table, out_bias)[:, 0]

        def _pr_mem_read(yin):
            if bare or dm_zero_flag:
                return yin
            shut = self._read_gate(yin) if c.mem_gate else None
            h_m, q_m, code_m = self.mem.query_heads(yin) if self.mem.read_h > 1 else self.mem.query(yin)
            if self.mem.read_h > 1 and code_m[0].ndim == 4:
                got = self.mem.out_heads(q_m, [self.mem.recall_heads(code_m, dM_t)])
            else:
                got = self.mem.read(q_m, code_m, dM_t)
            if shut is not None:
                got = got * shut
            return yin + got.to(yin.dtype)

        def _make_run_pr(r_idx):
            hm_r = None if (not c.pass_attn or r_idx >= self.PASS_HIST - 1) else self._phist_mask(r_idx, dev)
            must_say_r = (r_idx >= D - 1 and top > D)
            need_say_chk_r = bool(c.feed and r_idx < top - 1 and not must_say_r)

            def run_pr(cg_d):
                p0 = cg_d["p0_cur"]
                x = pr_x_t
                x_prev = x
                xa_f, v0_f, cis_g = p0["xa"], p0["v0"], p0["cis"]
                real_g = p0["real"]
                n_g, cut_g = cg_d["n"], cg_d["cut"]
                if r_idx == 1:
                    active_in = p0["active"]
                    lanes_cur = self._mhc_write(p0["h"], p0["x"] - p0["begin"], None, first=True) if c.lanes > 1 else None
                    phist_cur = (
                        self._phist_init(p0["x_pre"], p0["h"], delta0=(p0["x"] - p0["begin"]) if c.loopback else None)
                        if c.pass_attn
                        else None
                    )
                else:
                    active_in = pr_active_t
                    lanes_cur = pr_lanes_t
                    phist_cur = pr_phist_t
                on = active_in[..., None]
                begin = x if xa_f is None else x + xa_f
                hn_in = self.norm(x) if (lanes_cur is not None or phist_cur is not None or c.step_gate or c.loop_split_gates) else None
                if lanes_cur is not None:
                    begin = begin + torch.where(on, self._mhc_read(hn_in, lanes_cur), 0)
                if phist_cur is not None:
                    begin = begin + torch.where(on, self._ares_read(hn_in, phist_cur, hm_r), 0)
                lift_r = self.passes[r_idx]
                sg_msg = self._sg_msg(hn_in, begin, x, lift_r, on) if c.loop_split_gates else None
                sg_mid_r = None
                if sg_msg is not None and pr_sgmid_t is not None:
                    sg_mid_r = sg_msg if r_idx == 1 else torch.where(on, sg_msg, pr_sgmid_t)
                    pr_sgmid_t.copy_(sg_mid_r)
                y = begin + lift_r
                if not bare:
                    y = torch.where(on, _pr_mem_read(y), y)
                for i, blk in enumerate(self._loop_for(self._loop_regime(r_idx))):
                    sg_i = sg_mid_r if (i > 0 and sg_mid_r is not None) else sg_msg
                    kv_pass = kv[first + i][:, r_idx]
                    def skv_loop_r(new, _kv=kv_pass):
                        sk_step.kv_write_step(_kv, new, n_g)
                        return _kv, n_g, None, W_static
                    out = blk.step(y, cis_g, None, v0=v0_f, step_kv=skv_loop_r, sg_msg=sg_i)
                    if pr_ymid_t is not None and i < len(pr_ymid_t):
                        prev_ym = p0["y_mid"][i] if r_idx == 1 else pr_ymid_t[i]
                        y = torch.where(on, out, prev_ym)
                        pr_ymid_t[i].copy_(y)
                    else:
                        y = torch.where(on, out, y)
                x_new = y
                if c.step_gate:
                    x_new = self._step_gate_apply(hn_in, x_new, x_prev)
                x_out = torch.where(on, x_new, x_prev)
                h = self.norm(x_out)
                stop = self._halt(h, x_out, x_prev)
                gate = self.says(h) if (c.feed and ((r_idx >= D - 1 and top > D) or need_say_chk_r)) else None
                act_real = active_in & real_g
                pass_cnt.add_(act_real.sum())
                if has_each:
                    each_t[:, 0].add_(act_real[:, 0])
                if r_idx >= D - 1 and top > D:
                    active = active_in & self.onward(h, stop, cut_g, gate=gate) & real_g
                else:
                    active = active_in & ~(stop > cut_g)
                flags = torch.cat((active[:, 0], ((gate[..., 0] > 0) & active).any().view(1))) if need_say_chk_r else active[:, 0]
                if r_idx < top - 1:
                    if lanes_cur is not None:
                        pr_lanes_t.copy_(self._mhc_write(h, x_new - begin, lanes_cur, on=on[..., 0]))
                    if phist_cur is not None:
                        pr_phist_t.copy_(self._phist_push(phist_cur, h, on, delta=(x_new - begin) if c.loopback else None))
                pr_active_t.copy_(active)
                pr_x_t.copy_(x_out)
                return {"h": h, "gate": gate, "active": active, "flags": flags}

            return run_pr, must_say_r, need_say_chk_r

        def _make_run_fin_r(last_r):
            def run_fin_r(cg_d):
                p0 = cg_d["p0_cur"]
                x_f, xa_f, v0_f, cis_g, n_g = pr_x_t, p0["xa"], p0["v0"], p0["cis"], cg_d["n"]
                base_x = x_f if xa_f is None else x_f + xa_f
                _fill_unrun_loop_kv_cg(last_r, base_x, pr_ymid_t, pr_sgmid_t, v0_f, cis_g, n_g, use_sparse_mid=False)
                xc = x_f
                if c.coda:
                    coda_base = first + len(self.loop)
                    vs_c = [xc] if c.block_attn_res else None
                    for ci_b, (b, blk) in enumerate(enumerate(self.coda, coda_base)):
                        kv_pass = kv[b][:, 0]
                        def skv_coda(new, _kv=kv_pass):
                            sk_step.kv_write_step(_kv, new, n_g)
                            return _kv, n_g, None, W_static
                        hi = blk.step(xc, cis_g, None, step_kv=skv_coda)
                        if vs_c is not None:
                            vs_c.append(hi - xc)
                            xc = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                        else:
                            xc = hi
                logits_r = F.linear(self.project_out(self.norm(xc)), table, out_bias)[:, 0]
                if use_pick_g:
                    mi, ok = _pick_on_logits(logits_r)
                    return logits_r, torch.cat((mi, ok))
                return logits_r

            return run_fin_r

        cg["run_p0"] = run_p0
        cg["run_p0_fin"] = run_p0_fin
        cg["run_p0_all"] = run_p0_all
        cg["run_fin"] = run_fin
        cg["run_coda"] = run_coda
        if has_pr:
            run_pr_list = [None] * D
            must_say_list = [False] * D
            need_say_list = [False] * D
            run_fin_r_list = [None] * D
            for r_i in range(1, D):
                fn_r, ms_r, ns_r = _make_run_pr(r_i)
                run_pr_list[r_i] = fn_r
                must_say_list[r_i] = ms_r
                need_say_list[r_i] = ns_r
                run_fin_r_list[r_i] = _make_run_fin_r(r_i)
            cg["run_pr"] = run_pr_list
            cg["pr_must_say"] = must_say_list
            cg["pr_need_say"] = need_say_list
            cg["run_fin_r"] = run_fin_r_list
        st["_cg"] = cg
        cg_cache = st.setdefault("_cg_cache", {})
        if len(cg_cache) >= 4:
            cg_cache.pop(next(iter(cg_cache)))
        cg_cache[key] = cg
        return cg

    @torch.no_grad()
    def step(self, tok, st, overlay=True, thr=0.5, said=None, aimed=None, head=True, pad_thoughts=True, reuse_logits=False, pick=None):
        """Inference: feed one token per stream (B,), get next-token logits (B, V). thr: float or (B,).
        said: a list that collects, per pass, the thoughts read back, (B, 1, slots) with -1 for none.
        aimed: the same for the places pointed at: (B, 1, 2) first and last position in the conversation.
        head: False when the caller needs no logits (it already has every stream's next token): -> None. A LongTensor of
        streams: the logits of those alone (the streams that take the model's next token: `harness.run`), (len(head), V).
        st["each"], where the caller puts it ((B, 2), long): each stream's loop passes and tokens, added to as `passes` and
        `tokens` are (`evaluate.closed_loop` scores a column from some streams of another).
        With `Config.fed_once` a token whose next token is given (`given_now`, from the tokens fed so far: st["turn"],
        st["res"]) runs pass 0 alone, as `forward` runs it.

        What a token leaves for later ones to attend to or point at (each block's keys|values, and
        with `point` the prelude's state and its key for being pointed at) is computed once and
        kept in the state, a token a slot: `Window` (slm/cache.py) owns the slots, the passes
        after the first `max_loops` that a few tokens ran (`st["deep"]`), the keys|values of the
        passes a stream did not run, and the slide at a chunk's end. What a token reads and writes of the memory is kept in
        the state too: `Pending` (slm/memory.py) owns the overlay, the chunk's writes so far, and
        their fold into the overlay at the chunk's end; `step` keeps the order of the passes.
        With a `coda` its blocks run once a token, on every stream's final state when the last
        stream has stopped, and keep one pass of keys|values each, after the loop's: a later
        token's coda reads this one's finished state, as `forward` reads it."""
        c, first, table, out_bias = self.c, len(self.pre), self.table(), self.out_bias()
        B, C, D, top = len(tok), c.chunk, c.max_loops, c.top
        win = Window(st, B, C, D, top, first, len(self.loop), tok.device, sparse_mid=(c.loop_mid_kv and self.sparse_mid and c.loop_regimes == 1), kv_half=self.kv_half, regimes=c.loop_regimes)  # this token's slot in every buffer of the window: `win.n`
        pend = Pending(self.mem, st, C, overlay)  # the overlay and the chunk's writes

        sk_step = _m()._step_kernels() if (not torch.is_grad_enabled() and tok.is_cuda) else None
        use_fast_kv = (sk_step is not None) and sk_step.can_triton_step(table, c.hd)
        bare = not overlay  # no overlay: every read of the memory is zero, and nothing is written
        heard, shown = len(said or ()), len(aimed or ())
        pos_b, pos_cpu = (st["pos"], st["_pos_cpu"]) if win.rag else (None, None)
        use_pick = bool(pick is not None and B == 1 and not win.rag and head is True)
        cg = (
            self._get_step_cg(tok, st, win, pend, overlay, bare, table, sk_step, has_pick=use_pick)
            if (use_fast_kv and head is not False)
            else None
        )
        cg_coda = None
        if cg is not None:
            if cg["has_pick"]:
                tok_i, rep_ids, ban_fixed, ban_dyn, rep_pen = pick
                arr = cg["meta_arr"]
                pos_i = st["pos"]
                arr[0] = tok_i
                arr[1] = pos_i
                arr[2] = win.n
                arr[3] = pos_i % C
                n_rep = len(rep_ids)
                n_bf = len(ban_fixed)
                n_bd = len(ban_dyn)
                arr[4] = n_rep
                arr[5] = n_bf
                arr[6] = n_bd
                for idx_k, tid_k in enumerate(rep_ids):
                    arr[7 + idx_k] = tid_k
                if cg["pick_last_bf"] != ban_fixed:
                    for idx_k, tid_k in enumerate(ban_fixed):
                        arr[263 + idx_k] = tid_k
                    cg["pick_last_bf"] = ban_fixed
                for idx_k, tid_k in enumerate(ban_dyn):
                    arr[295 + idx_k] = tid_k
                cg["meta_gpu"].copy_(cg["meta_cpu"], non_blocking=True)
                if cg["pick_last_rep"] != rep_pen:
                    cg["pick_rep_pen"].fill_(float(rep_pen))
                    cg["pick_last_rep"] = rep_pen
            else:
                if tok is not cg["tok"]:
                    cg["tok"].copy_(tok)
                if win.rag:
                    cg["pos"].copy_(pos_b)
                    cg["n"].copy_(win.n)
                    cg["c"].copy_(pend.c_b)
                else:
                    slot = cg["meta_slot"]
                    cg["meta_slot"] = (slot + 1) & 15
                    if cg["meta_used"][slot]:
                        cg["meta_evs"][slot].synchronize()
                    pos_i = st["pos"]
                    arrs = cg["meta_arr"]
                    if arrs is not None:
                        arr = arrs[slot]
                        arr[0] = pos_i
                        arr[1] = win.n
                        arr[2] = pos_i % C
                    else:
                        mc = cg["meta_cpu"][slot]
                        mc[0].fill_(pos_i)
                        mc[1].fill_(win.n)
                        mc[2].fill_(pos_i % C)
                    cg["meta_gpu"].copy_(cg["meta_cpu"][slot], non_blocking=True)
                    cg["meta_evs"][slot].record()
                    cg["meta_used"][slot] = True

            def _ret_pick(logits_t, mi_val, ok_val):
                if ok_val:
                    return None, int(mi_val)
                # Degenerate all--inf fallback: restore dynamic bans in-place so harness can replay sequential guards
                n_bd_r = len(pick[3])
                if n_bd_r:
                    logits_t[0].index_copy_(0, cg["pick_bd_ids"][:n_bd_r], cg["pick_saved"][:n_bd_r])
                return logits_t, -2

            if isinstance(thr, (int, float)):
                thr_f = float(thr)
                thr_max = thr_f
                if cg["last_thr"] != thr_f:
                    cg["cut"].copy_(_m().stop_cut(thr_f, tok.device).reshape(1, 1).expand(B, 1))
                    cg["last_thr"] = thr_f
            elif isinstance(thr, (list, tuple)):
                thr_t = tuple(float(v) for v in thr)
                thr_f = None
                thr_max = max(thr_t) if thr_t else 0.0
                if cg["last_thr"] != thr_t:
                    cg["cut"].copy_(_m().stop_cut(thr_t, tok.device).reshape(-1, 1).expand(B, 1))
                    cg["last_thr"] = thr_t
            else:
                thr_f = None
                thr_max = None
                cg["last_thr"] = None
                cg["cut"].copy_(_m().stop_cut(thr, tok.device).reshape(-1, 1).expand(B, 1))

            # Single-launch / overlapped graph dispatch:
            # - `thr == 0.0`: 1 launch (`p0_fin`), 0 D2H syncs (1 sync if `pick` reads token ID).
            # - `0 < thr < 0.85` with `has_pick` (`Session.send()`): 1 launch (`p0_fin`), 1 sync for token ID + flags.
            # - `0 < thr < 0.85` without `has_pick` (raw `step()` / RLVR): early-event speculative `p0` -> async pinned
            #   `pin_flags` -> `ev_p0.record()` -> immediate speculative `fin` -> `ev_p0.synchronize()`, hiding the
            #   host-side sync & next-step launch completely behind `fin` on GPU!
            # - `thr_max >= 0.85` (scalar or mixed per-row list/tuple with any deep row): 1 launch (`p0_all`), 1 guard sync!
            use_p0_fin = (thr_f is not None and (thr_f == 0.0 or (thr_f < 0.85 and cg["has_pick"])))
            use_p0_all = (thr_max is not None and thr_max >= 0.85 and cg["has_pr"] and top > 1)
            use_p0_overlap = (thr_f is not None and 0.0 < thr_f < 0.85 and not cg["has_pick"] and not use_p0_all)
            if use_p0_fin:
                p0 = self._cg_run_stage(cg, "p0_fin", cg["run_p0_fin"])
                if thr_f == 0.0:
                    if pad_thoughts:
                        if c.feed and 0 < top - 1:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        for got, had in ((said, heard), (aimed, shown)):
                            if got is not None and len(got) > had:
                                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                    logits_cg = p0["logits"]
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if cg["has_pick"]:
                        pk = p0["pick_pack"].tolist()
                        return _ret_pick(logits_cg, pk[-2], pk[-1])
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()
                if cg["has_pick"]:
                    pk = p0["pick_pack"].tolist()
                    fl = pk[:-2]
                    pk_mi, pk_ok = pk[-2], pk[-1]
                else:
                    fl = p0["flags"].tolist()
                if cg["need_say_chk"]:
                    any_say = bool(fl[-1])
                    k_lst = fl[:-1]
                else:
                    any_say = True
                    k_lst = fl
                n_go = sum(k_lst)
                if n_go == 0:
                    if pad_thoughts:
                        if c.feed and 0 < top - 1:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        for got, had in ((said, heard), (aimed, shown)):
                            if got is not None and len(got) > had:
                                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                    logits_cg = p0["logits"]
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if cg["has_pick"]:
                        return _ret_pick(logits_cg, pk_mi, pk_ok)
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()
                # Rare multi-pass fallback from `p0_fin`: publish `p0` outputs so downstream `pr`/`coda` graphs read them!
                self._set_p0_src(cg, "p0_fin", p0)
            elif use_p0_all:
                p0 = self._cg_run_stage(cg, "p0_all", cg["run_p0_all"])
                if cg["has_pick"]:
                    ap = p0["all_pick_pack"].tolist()
                    af = ap[:2]
                    ap_mi, ap_ok = ap[2], ap[3]
                else:
                    af = p0["all_flags"].tolist()
                if not af[0] and not af[1]:
                    if pad_thoughts:
                        if c.feed and 0 < top - 1:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        for got, had in ((said, heard), (aimed, shown)):
                            if got is not None and len(got) > had:
                                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                    logits_cg = p0["logits"]
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if cg["has_pick"]:
                        return _ret_pick(logits_cg, ap_mi, ap_ok)
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()
                # Rare fallback (`any_say_ever` or `still_deep`): replay from untouched pass-0 outputs `p0`!
                self._set_p0_src(cg, "p0_all", p0)
                fl = p0["flags"].tolist()
                if cg["need_say_chk"]:
                    any_say = bool(fl[-1])
                    k_lst = fl[:-1]
                else:
                    any_say = True
                    k_lst = fl
                n_go = sum(k_lst)
                if n_go == 0:
                    fin_res = self._cg_run_stage(cg, "fin", cg["run_fin"])
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if cg["has_pick"]:
                        logits_cg, pk = fin_res[0], fin_res[1].tolist()
                        return _ret_pick(logits_cg, pk[0], pk[1])
                    logits_cg = fin_res
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()
            elif use_p0_overlap:
                p0 = self._cg_run_stage(cg, "p0", cg["run_p0"])
                self._set_p0_src(cg, "p0", p0)
                cg["pin_flags"].copy_(p0["flags"], non_blocking=True)
                cg["ev_p0"].record()
                if cg["p0_src_st"] == 2 and cg["fin_st"] == 2:
                    cg["fin_g"].replay()
                    fin_spec = cg["fin_out"]
                else:
                    fin_spec = None
                cg["ev_p0"].synchronize()
                fl = cg["pin_flags"].tolist()
                if cg["need_say_chk"]:
                    any_say = bool(fl[-1])
                    k_lst = fl[:-1]
                else:
                    any_say = True
                    k_lst = fl
                n_go = sum(k_lst)
                if n_go == 0:
                    if pad_thoughts:
                        if c.feed and 0 < top - 1:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        for got, had in ((said, heard), (aimed, shown)):
                            if got is not None and len(got) > had:
                                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                    logits_cg = fin_spec if fin_spec is not None else self._cg_run_stage(cg, "fin", cg["run_fin"])
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()
            else:
                p0 = self._cg_run_stage(cg, "p0", cg["run_p0"])
                self._set_p0_src(cg, "p0", p0)
                fl = p0["flags"].tolist()
                if cg["need_say_chk"]:
                    any_say = bool(fl[-1])
                    k_lst = fl[:-1]
                else:
                    any_say = True
                    k_lst = fl
                n_go = sum(k_lst)
                if n_go == 0:
                    if pad_thoughts:
                        if c.feed and 0 < top - 1:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        for got, had in ((said, heard), (aimed, shown)):
                            if got is not None and len(got) > had:
                                got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                    fin_res = self._cg_run_stage(cg, "fin", cg["run_fin"])
                    self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                    if cg["has_pick"]:
                        logits_cg, pk = fin_res[0], fin_res[1].tolist()
                        return _ret_pick(logits_cg, pk[0], pk[1])
                    logits_cg = fin_res
                    if isinstance(head, torch.Tensor):
                        return logits_cg.index_select(0, head)
                    return logits_cg if reuse_logits else logits_cg.clone()

            # Multi-pass handoff (n_go > 0): pass r = 0 already ran inside Graph A!
            cg_coda = cg
            attn_mask = None
            place = keys = origin = place_cs = kn_full = None
            kn_ready = False
            feeds = None
            vis_prev = vis_cnt = None
            w_idx_vis = None

            def _apply_cg_thoughts(h_cur, gate_cur, act_cur, must_say_cur, any_say_cur, x_dst):
                nonlocal place, keys, origin, place_cs, kn_full, kn_ready, feeds, vis_prev, vis_cnt, w_idx_vis
                if gate_cur is None:
                    gate_cur = self.says(h_cur)
                if (not must_say_cur) and not any_say_cur:
                    if vis_prev is not None:
                        vis_prev.zero_()
                    if said is not None:
                        said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                    if c.point and aimed is not None:
                        aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                    return
                if feeds is None:
                    feeds = self.feeds()
                x_dst.add_(self.reread(h_cur, table, act_cur, said=said, feeds=feeds, gate=gate_cur))
                if c.point:
                    if place is None:
                        place, keys = st["place"][:, :win.W], st["spot"][:, :win.W]
                        origin = ((pos_b - win.n)[:, None, None]) if win.rag else (st["pos"] - win.n)
                        if c.point_vis:
                            w_idx_vis = _m()._arange(0, 2 * C, tok.device)[None, :]
                    own = []
                    if not kn_ready:
                        kn_full = self._spots_kn_full(keys)
                        kn_ready = True
                    if c.point_mid and place_cs is None:
                        place_cs = self._place_cs(place)
                    vis_step = None
                    if c.point_vis and vis_cnt is not None:
                        if use_fast_kv and 2 * C <= 2048:
                            vis_step = sk_step.vis_pack_step(vis_prev, vis_cnt, None)
                        else:
                            vis_step = torch.stack((vis_prev, (0.5 * vis_cnt).clamp(max=1.0)), 1)
                    x_dst.add_(self.repoint(h_cur, place, keys, act_cur, aimed=own, here=win.n, place_cs=place_cs, gate=gate_cur, kn_full=kn_full, vis_step=vis_step))
                    if c.point_vis:
                        if vis_prev is None:
                            vis_prev = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                            vis_cnt = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                        o0 = own[0][:, 0]
                        if use_fast_kv and 2 * C <= 2048:
                            sk_step.vis_update_step(vis_prev, vis_cnt, o0, None)
                        else:
                            pointed = o0[:, 0] >= 0
                            p0_v = o0[:, 0:1]
                            p1_v = torch.maximum(p0_v, o0[:, 1:2])
                            cur = (pointed[:, None] & (w_idx_vis >= p0_v) & (w_idx_vis <= p1_v)).float()
                            vis_prev = cur
                            vis_cnt = vis_cnt + cur
                    if aimed is not None:
                        aimed.append(torch.where(own[0] >= 0, own[0] + origin, -1))

            # Fast per-pass CUDA Graph loop for `r = 1..min(D, top)-1` for ANY active count `1 <= n_go <= B`!
            if cg["has_pr"] and top > 1:
                must_say0 = (0 >= D - 1 and top > D)
                if c.feed and 0 < top - 1:
                    _apply_cg_thoughts(p0["h"], p0["gate"], p0["active"], must_say0, any_say, cg["pr_x"])
                r_lim = min(D, top)
                r_done = 0
                pr_last = None
                for r_cg in range(1, r_lim):
                    pr_last = self._cg_run_indexed(cg, "pr", r_cg, cg["run_pr"][r_cg])
                    r_done = r_cg
                    fl = pr_last["flags"].tolist()
                    if cg["pr_need_say"][r_cg]:
                        any_say = bool(fl[-1])
                        k_lst = fl[:-1]
                    else:
                        any_say = True
                        k_lst = fl
                    n_go = sum(k_lst)
                    if n_go == 0 or r_cg == top - 1:
                        if pad_thoughts:
                            if n_go == 0 and c.feed and r_cg < top - 1:
                                if said is not None:
                                    said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                                if c.point and aimed is not None:
                                    aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                            for got, had in ((said, heard), (aimed, shown)):
                                if got is not None and len(got) > had:
                                    got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
                        fin_res = self._cg_run_indexed(cg, "fin_r", r_cg, cg["run_fin_r"][r_cg])
                        self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
                        if cg["has_pick"]:
                            logits_cg, pk = fin_res[0], fin_res[1].tolist()
                            return _ret_pick(logits_cg, pk[0], pk[1])
                        logits_cg = fin_res
                        if isinstance(head, torch.Tensor):
                            return logits_cg.index_select(0, head)
                        return logits_cg if reuse_logits else logits_cg.clone()
                    if c.feed and r_cg < top - 1:
                        _apply_cg_thoughts(pr_last["h"], pr_last["gate"], pr_last["active"], cg["pr_must_say"][r_cg], any_say, cg["pr_x"])
                # Hand off to eager loop from `r_done + 1` (only when `r_done == D - 1` goes deep `r >= D`)
                x = cg["pr_x"].clone()
                x_pre = p0["x_pre"]
                xa = p0["xa"]
                v0 = p0["v0"]
                cis = p0["cis"] if win.rag else p0["cis"][0]
                active = pr_last["active"].clone()
                cut = _m().stop_cut(thr, tok.device).reshape(-1, 1)
                real = p0["real"]
                y_mid = [t.clone() for t in cg["pr_ymid"]] if cg["pr_ymid"] is not None else None
                sg_mid = cg["pr_sgmid"].clone() if cg["pr_sgmid"] is not None else None
                win.filed.fill_(r_done + 1)
                if c.point and place is None:
                    place, keys = st["place"][:, :win.W], st["spot"][:, :win.W]
                    origin = ((pos_b - win.n)[:, None, None]) if win.rag else (st["pos"] - win.n)
                    if c.point_vis and w_idx_vis is None:
                        w_idx_vis = _m()._arange(0, 2 * C, tok.device)[None, :]
                if c.feed and feeds is None:
                    feeds = self.feeds()
                lanes = cg["pr_lanes"].clone() if cg["pr_lanes"] is not None else None
                phist = cg["pr_phist"].clone() if cg["pr_phist"] is not None else None
                going = k_lst if n_go == B else torch.tensor([idx_k for idx_k, v_k in enumerate(k_lst) if v_k], dtype=torch.long, device=tok.device)
                r_start = r_done + 1
                last_r = r_done
            else:
                x = p0["x"].clone()
                x_pre = p0["x_pre"]
                xa = p0["xa"]
                v0 = p0["v0"]
                cis = p0["cis"] if win.rag else p0["cis"][0]
                begin = p0["begin"]
                h = p0["h"]
                gate = p0["gate"]
                real = p0["real"]
                active = p0["active"].clone()
                cut = _m().stop_cut(thr, tok.device).reshape(-1, 1)
                y_mid = [t.clone() for t in p0["y_mid"]] if p0["y_mid"] is not None else None
                sg_mid = None
                win.filed.fill_(1)
                if c.point:
                    place, keys = st["place"][:, :win.W], st["spot"][:, :win.W]
                    origin = ((pos_b - win.n)[:, None, None]) if win.rag else (st["pos"] - win.n)
                    if c.point_vis:
                        w_idx_vis = _m()._arange(0, 2 * C, tok.device)[None, :]
                feeds = self.feeds() if c.feed else None
                lanes = None
                phist = None
                going = k_lst if n_go == B else torch.tensor([idx_k for idx_k, v_k in enumerate(k_lst) if v_k], dtype=torch.long, device=tok.device)
                if 0 < top - 1 and (c.lanes > 1 or c.pass_attn):
                    if c.lanes > 1:
                        lanes = self._mhc_write(h, x - begin, None, first=True)
                    if c.pass_attn:
                        phist = self._phist_init(x_pre, h, delta0=(x - begin) if c.loopback else None)
                must_say0 = (0 >= D - 1 and top > D)
                if c.feed and 0 < top - 1:
                    _apply_cg_thoughts(h, gate, active, must_say0, any_say, x)
                r_start = 1
                last_r = 0
        else:
            if pick is not None:
                tok = torch.tensor([pick[0]], dtype=torch.long, device=tok.device)
            if win.rag:
                cis = rope(0, max(pos_cpu) + 1, c.hd, tok.device, grown=True)[pos_b][:, None]
            else:
                cis = rope(st["pos"], 1, c.hd, tok.device, grown=True)
            attn_mask = None if use_fast_kv else win.attn_mask
            x = F.embedding(tok, self.table(read=True))[:, None]
            v0 = None
            vs_p = [x] if (c.block_attn_res and len(self.pre)) else None
            cs = st.setdefault("canon", [None] * len(self.pre)) if c.pre_canon else None
            for b, blk in enumerate(self.pre):
                cbuf = None
                if cs is not None:
                    if cs[b] is None:
                        cs[b] = x.new_zeros(B, 3, c.d)
                    cbuf = cs[b]
                skv = win.held_step(b, 0) if use_fast_kv else None
                h_add = None if use_fast_kv else win.held(b, 0)
                if c.v_res and b == 0:
                    hi, v0 = blk.step(x, cis, h_add, keep_v=True, canon_buf=cbuf, attn_mask=attn_mask, step_kv=skv)
                else:
                    hi = blk.step(x, cis, h_add, v0=v0, canon_buf=cbuf, attn_mask=attn_mask, step_kv=skv)
                if vs_p is not None:
                    vs_p.append(hi - x)
                    x = self._block_ar(vs_p, self.pre_ar_q[b])
                else:
                    x = hi
            if c.lex_ent and overlay:
                x = self.lex_ent.read_and_file(tok, x, st)
            x_pre = x
            xa = self.anchor * x if c.anchor else None
            lanes = None
            phist = None
            y_mid = [None] * max(0, len(self.loop) - 1) if (c.loop_mid_kv and not win.sparse_mid) else None
            sg_mid = None
            if c.point:  # only the new token is projected: the rest of the window was, when it was new
                here = F.rms_norm(x, x.shape[-1:])
                place, keys = win.kept("place", here), win.kept("spot", self.spots(here))
                origin = ((pos_b - win.n)[:, None, None]) if win.rag else (st["pos"] - win.n)  # the position the window starts at
                place_cs = None   # computed lazily ONCE per step() on first point (0ms on 1-pass & silent tokens)
                kn_full = None    # computed lazily ONCE per step() on first point (avoids 99x redundant _spots_kn_full!)
                kn_ready = False
            feeds = self.feeds() if c.feed else None
            active, real = torch.ones(len(tok), 1, dtype=torch.bool, device=tok.device), (tok != PAD)[:, None]
            once = _m().given_now(tok, st)[:, None] if c.fed_once else None  # streams whose next token is given: pass 0 alone (`Config.fed_once`)
            cut = _m().stop_cut(thr, tok.device).reshape(-1, 1)
            _m()._add_stat(st, "tokens", real.sum())
            if "each" in st:
                st["each"][:, 1] += real[:, 0]
            going = None  # the streams still running, found once a pass, after its gates (`few`; until 19 November four looks at the card a pass)
            vis_prev = vis_cnt = None  # v23: lazy (B, 2C) window-coord visited trackers (0ms on 1-pass & silent tokens)
            w_idx_vis = _m()._arange(0, 2 * C, tok.device)[None, :] if (c.point and c.point_vis) else None
            r_start = 0
            last_r = -1
        did_deep = None
        for r in range(r_start, top):
            if r and not len(going):
                break
            last_r = r
            few = going if r and len(going) < B else None
            if r == D:
                did_deep = torch.zeros(B, dtype=torch.bool, device=tok.device)
                if few is not None:
                    did_deep[few] = True
                else:
                    did_deep.fill_(True)
            hm = None if (not r or phist is None or r >= self.PASS_HIST - 1) else self._phist_mask(r, tok.device)
            if few is not None:
                # Some streams have stopped: run the ENTIRE pass (loop, memory, norm, halt, says, reread, repoint, vis)
                # strictly on the active `few` streams instead of all B streams!
                xf = x.index_select(0, few)
                xa_f = None if xa is None else xa.index_select(0, few)
                lf = None if lanes is None else lanes.index_select(0, few)
                pf = None if phist is None else phist.index_select(0, few)
                v0_f = None if v0 is None else v0.index_select(0, few)
                cis_f = cis.index_select(0, few) if win.rag else cis
                mask_f = (attn_mask.index_select(0, few) if (win.rag and attn_mask is not None) else None)
                hnf = self.norm(xf) if (lf is not None or pf is not None or c.step_gate or c.loop_split_gates) else None
                begin_f = xf if xa_f is None else xf + xa_f
                if lf is not None:
                    begin_f = begin_f + self._mhc_read(hnf, lf)
                if pf is not None:
                    begin_f = begin_f + self._ares_read(hnf, pf, hm)
                lift_r = self.passes[min(r, D - 1)]
                sg_f = self._sg_msg(hnf, begin_f, xf, lift_r) if c.loop_split_gates else None
                if sg_f is not None and y_mid is not None:
                    sg_mid = (x.new_zeros(x.shape) if sg_mid is None else sg_mid).index_copy(0, few, sg_f.to(x.dtype))
                y = begin_f + lift_r
                if not (bare or pend.dm_zero):
                    if c.mem_gate and len(few) <= 256:
                        shut_f = self._read_gate(y)
                        h_m, q, code = self.mem.query_heads(y) if self.mem.read_h > 1 else self.mem.query(y)
                        y = (y + pend.pick(q, code, few, h=h_m) * shut_f).to(x.dtype)
                    else:
                        k = (self._read_gate(y)[:, 0, 0] > 0).nonzero()[:, 0] if c.mem_gate else None
                        rd, yr = (few, y) if k is None else (few.index_select(0, k), y.index_select(0, k))
                        if len(rd):
                            h_m, q, code = self.mem.query_heads(yr) if self.mem.read_h > 1 else self.mem.query(yr)
                            got = pend.pick(q, code, rd, h=h_m)
                            y = (yr + got if k is None else y.index_copy(0, k, (yr + got).to(y.dtype))).to(x.dtype)
                for i, blk in enumerate(self._loop_for(self._loop_regime(r))):
                    skv = win.held_step(first + i, r, active, few) if use_fast_kv else None
                    y = blk.step(y, cis_f, None if use_fast_kv else win.held(first + i, r, active, few), v0=v0_f, attn_mask=mask_f, step_kv=skv, sg_msg=sg_f)
                    if y_mid is not None and i < len(y_mid):
                        y_mid[i] = y_mid[i].index_copy(0, few, y.to(y_mid[i].dtype))
                win.ran(r, few)
                x_new_f = y.to(x.dtype)
                if c.step_gate:
                    x_new_f = self._step_gate_apply(hnf, x_new_f, xf)
                hf = self.norm(x_new_f)
                stop_f = self._halt(hf, x_new_f, xf)
                gate_f = self.says(hf) if c.feed else None
                real_f = real.index_select(0, few)
                _m()._add_stat(st, "passes", real_f.sum())
                if "each" in st:
                    st["each"][few, 0] += real_f[:, 0]
                cut_f = cut if cut.shape[0] == 1 else cut.index_select(0, few)
                if r >= D - 1 and top > D:
                    keep_f = self.onward(hf, stop_f, cut_f, gate=gate_f) & real_f
                else:
                    keep_f = ~(stop_f > cut_f)
                active.index_copy_(0, few, keep_f)
                must_say_f = (r >= D - 1 and top > D)
                need_say_chk_f = bool(c.feed and r < top - 1 and not must_say_f)
                if need_say_chk_f:
                    flags_f = torch.cat((keep_f[:, 0], ((gate_f[..., 0] > 0) & keep_f).any().view(1))).tolist()
                    any_say_f = bool(flags_f[-1])
                    k_lst_f = flags_f[:-1]
                else:
                    any_say_f = True
                    k_lst_f = keep_f[:, 0].tolist()
                n_go_f = sum(k_lst_f)
                if n_go_f == 0:
                    going = few[:0]
                elif n_go_f == len(few):
                    going = few
                else:
                    going = few.index_select(0, torch.tensor([idx_k for idx_k, v_k in enumerate(k_lst_f) if v_k], dtype=torch.long, device=tok.device))
                if n_go_f and r < top - 1 and (c.lanes > 1 or c.pass_attn):
                    if c.lanes > 1:
                        lanes = lanes.index_copy(0, few, self._mhc_write(hf, x_new_f - begin_f, lf))
                    if c.pass_attn:
                        phist = phist.index_copy(0, few, self._phist_push(pf, hf, delta=(x_new_f - begin_f) if c.loopback else None))
                if c.feed and r < top - 1:
                    if not n_go_f:
                        if pad_thoughts:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                    elif (not must_say_f) and not any_say_f:
                        if vis_prev is not None:
                            vis_prev.zero_()
                        if said is not None:
                            said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                        if c.point and aimed is not None:
                            aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                    else:
                        said_f = [] if said is not None else None
                        x_new_f = x_new_f + self.reread(hf, table, keep_f, said=said_f, feeds=feeds, gate=gate_f)
                        if said is not None:
                            s_full = torch.full((B, 1, c.slots), -1, device=tok.device, dtype=said_f[0].dtype)
                            s_full.index_copy_(0, few, said_f[0])
                            said.append(s_full)
                        if c.point:
                            own_f = []
                            if not kn_ready:
                                kn_full = self._spots_kn_full(keys)
                                kn_ready = True
                            if c.point_mid and place_cs is None:
                                place_cs = self._place_cs(place)
                            vis_step_f = None
                            if c.point_vis and vis_cnt is not None:
                                if use_fast_kv and 2 * C <= 2048:
                                    vis_step_f = sk_step.vis_pack_step(vis_prev, vis_cnt, few)
                                else:
                                    vis_step_f = torch.stack((vis_prev.index_select(0, few), (0.5 * vis_cnt.index_select(0, few)).clamp(max=1.0)), 1)
                            x_new_f = x_new_f + self.repoint(
                                hf, place.index_select(0, few), keys.index_select(0, few), keep_f,
                                aimed=own_f, here=win.n.index_select(0, few) if win.rag else win.n,
                                place_cs=None if place_cs is None else place_cs.index_select(0, few),
                                gate=gate_f,
                                kn_full=None if kn_full is None else kn_full.index_select(0, few),
                                vis_step=vis_step_f,
                            )
                            if c.point_vis:
                                if vis_prev is None:
                                    vis_prev = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                                    vis_cnt = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                                o0_f = own_f[0][:, 0]  # (K, 2)
                                if use_fast_kv and 2 * C <= 2048:
                                    sk_step.vis_update_step(vis_prev, vis_cnt, o0_f, few)
                                else:
                                    pointed_f = o0_f[:, 0] >= 0
                                    p0_f = o0_f[:, 0:1]
                                    p1_f = torch.maximum(p0_f, o0_f[:, 1:2])
                                    cur_f = (pointed_f[:, None] & (w_idx_vis >= p0_f) & (w_idx_vis <= p1_f)).float()
                                    vis_prev.index_copy_(0, few, cur_f)
                                    vis_cnt.index_add_(0, few, cur_f)
                            if aimed is not None:
                                orig_f = origin.index_select(0, few) if win.rag else origin
                                a_full = torch.full((B, 1, 2), -1, device=tok.device, dtype=own_f[0].dtype)
                                a_full.index_copy_(0, few, torch.where(own_f[0] >= 0, own_f[0] + orig_f, -1))
                                aimed.append(a_full)
                x = x.index_copy(0, few, x_new_f)
            else:
                on = active[..., None]
                x_prev = x
                begin = x if xa is None else x + xa
                hn_in = self.norm(x) if (r and (lanes is not None or phist is not None or c.step_gate or c.loop_split_gates)) else None
                if r and lanes is not None:
                    begin = begin + torch.where(on, self._mhc_read(hn_in, lanes), 0)
                if r and phist is not None:
                    begin = begin + torch.where(on, self._ares_read(hn_in, phist, hm), 0)
                lift_r = self.passes[min(r, D - 1)]
                sg_msg = self._sg_msg(hn_in, begin, x, lift_r, on) if (r and c.loop_split_gates) else None
                if sg_msg is not None and y_mid is not None:
                    sg_mid = sg_msg if sg_mid is None else torch.where(on, sg_msg, sg_mid)
                y = begin + lift_r
                if not bare:
                    shut = None if not (r and c.mem_gate) else self._read_gate(y)
                    no_mem = (r > 0 and pend.dm_zero)
                    any_read = False if no_mem else (True if (shut is None or B <= 256) else bool(shut.any()))
                    if any_read:
                        h_m, q, code = self.mem.query_heads(y) if self.mem.read_h > 1 else self.mem.query(y)
                        if r == 0:
                            q_w = q[..., 0, :] if self.mem.read_h > 1 else q
                            c_w = self.mem.each(code, lambda part: part[..., 0, :]) if self.mem.read_h > 1 else code
                            pend.file(h_m, q_w, c_w, real, pos=st["pos"])
                        got = pend.read(q, code, h=h_m)
                        got = got if shut is None else got * shut
                        if r:
                            got = torch.where(on, got, 0)
                        y = y + got.to(y.dtype)
                for i, blk in enumerate(self._loop_for(self._loop_regime(r))):
                    sg_i = sg_mid if (i > 0 and sg_mid is not None) else sg_msg
                    skv = win.held_step(first + i, r, active) if use_fast_kv else None
                    out = blk.step(y, cis, None if use_fast_kv else win.held(first + i, r, active), v0=v0, attn_mask=attn_mask, step_kv=skv, sg_msg=sg_i)
                    if y_mid is not None and i < len(y_mid):
                        y = torch.where(on, out, y if y_mid[i] is None else y_mid[i])
                        y_mid[i] = y
                    else:
                        y = torch.where(on, out, y)
                win.ran(r)
                x_new = y
                if r and c.step_gate:
                    x_new = self._step_gate_apply(hn_in, x_new, x)
                x = torch.where(on, x_new, x)
                h = self.norm(x)
                stop = self._halt(h, x, x_prev)
                must_say = (r >= D - 1 and top > D)
                need_say_chk = bool(c.feed and r < top - 1 and not must_say)
                gate = self.says(h) if (c.feed and ((r >= D - 1 and top > D) or need_say_chk)) else None
                _m()._add_stat(st, "passes", (active & real).sum())
                if "each" in st:
                    st["each"][:, 0] += (active & real)[:, 0]
                if r >= D - 1 and top > D:  # going on past the first D passes: the gate's own word, and a thought said (`onward`); padding does not
                    active = active & self.onward(h, stop, cut, gate=gate) & real
                else:
                    active = active & ~(stop > cut)
                if not r and once is not None:
                    active = active & ~once
                if need_say_chk:
                    flags = torch.cat((active[:, 0], ((gate[..., 0] > 0) & active).any().view(1))).tolist()
                    any_say = bool(flags[-1])
                    k_lst = flags[:-1]
                else:
                    any_say = True
                    k_lst = active[:, 0].tolist()
                n_go = sum(k_lst)
                if n_go == 0:
                    going = ()
                elif n_go == B:
                    going = k_lst  # len(going) == B -> `few` stays None on next pass
                else:
                    going = torch.tensor([idx_k for idx_k, v_k in enumerate(k_lst) if v_k], dtype=torch.long, device=tok.device)
                if n_go and r < top - 1 and (c.lanes > 1 or c.pass_attn):
                    if c.lanes > 1:  # lazy pass-0 write: 1-pass tokens pay 0ms for mHC
                        if r == 0:
                            lanes = self._mhc_write(h, x_new - begin, None, first=True)
                        else:
                            lanes = self._mhc_write(h, x_new - begin, lanes, on=on[..., 0])
                    if c.pass_attn:  # lazy pass-0 ring/summary: 1-pass tokens pay 0ms
                        if r == 0:
                            phist = self._phist_init(x_pre, h, delta0=(x_new - begin) if c.loopback else None)
                        else:
                            phist = self._phist_push(phist, h, on, delta=(x_new - begin) if c.loopback else None)
                if c.feed and r < top - 1:
                    if not n_go:  # every stream has stopped: no thought is read back and no place
                        if pad_thoughts:
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                    else:
                        if gate is None:
                            gate = self.says(h)
                        if (not must_say) and not any_say:
                            if vis_prev is not None:
                                vis_prev.zero_()
                            if said is not None:
                                said.append(torch.full((B, 1, c.slots), -1, device=tok.device))
                            if c.point and aimed is not None:
                                aimed.append(torch.full((B, 1, 2), -1, device=tok.device))
                        else:
                            x = x + self.reread(h, table, active, said=said, feeds=feeds, gate=gate)
                            if c.point:  # the window is the conversation as far as this pass can see: its last position is this token
                                own = []
                                if not kn_ready:
                                    kn_full = self._spots_kn_full(keys)
                                    kn_ready = True
                                if c.point_mid and place_cs is None:
                                    place_cs = self._place_cs(place)
                                vis_step = None
                                if c.point_vis and vis_cnt is not None:
                                    if use_fast_kv and 2 * C <= 2048:
                                        vis_step = sk_step.vis_pack_step(vis_prev, vis_cnt, None)
                                    else:
                                        vis_step = torch.stack((vis_prev, (0.5 * vis_cnt).clamp(max=1.0)), 1)
                                x = x + self.repoint(h, place, keys, active, aimed=own, here=win.n, place_cs=place_cs, gate=gate, kn_full=kn_full, vis_step=vis_step)
                                if c.point_vis:
                                    if vis_prev is None:
                                        vis_prev = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                                        vis_cnt = torch.zeros((B, 2 * C), dtype=torch.float32, device=tok.device)
                                    o0 = own[0][:, 0]  # (B, 2) window coords, -1 for none
                                    if use_fast_kv and 2 * C <= 2048:
                                        sk_step.vis_update_step(vis_prev, vis_cnt, o0, None)
                                    else:
                                        pointed = o0[:, 0] >= 0
                                        p0 = o0[:, 0:1]
                                        p1 = torch.maximum(p0, o0[:, 1:2])
                                        cur = (pointed[:, None] & (w_idx_vis >= p0) & (w_idx_vis <= p1)).float()
                                        vis_prev = cur
                                        vis_cnt = vis_cnt + cur
                                if aimed is not None:
                                    aimed.append(torch.where(own[0] >= 0, own[0] + origin, -1))
        # Everyone has stopped, or the cap has ended it. The passes a stream did not run see its frozen state, so their keys|values
        # are filed directly, without the attention and MLP work.
        if len(self.loop):
            P = win.kv[first].shape[1]
            n_fill_blks = 1 if win.sparse_mid else len(self.loop)
            if last_r == 0 and P > 1:
                p_hi = min(P, D)
                base_x = x if xa is None else x + xa
                for i in range(n_fill_blks):
                    if win.rag:
                        kv_p = win.kv[first + i].permute(0, 3, 2, 1, 4)  # (B, 2C, g, P, 2hd)
                        if y_mid is not None and i > 0:
                            if c.loop_regimes == 1:
                                src0 = kv_p[win.b_all, win.n, :, 0]
                                kv_p[win.b_all, win.n, :, 1:] = src0[:, :, None, :].expand(-1, -1, P - 1, -1)
                            else:
                                max_reg = self._loop_regime(P - 1)
                                for reg in range(1, max_reg + 1):
                                    kv_r = self._loop_for(reg)[i].kv(y_mid[i - 1], cis, v0=v0)[:, :, 0].to(kv_p.dtype)  # (B, g, 2hd)
                                    if reg == max_reg and reg + 1 < P:
                                        kv_p[win.b_all, win.n, :, reg:P] = kv_r[:, :, None, :].expand(-1, -1, P - reg, -1)
                                    else:
                                        kv_p[win.b_all, win.n, :, reg] = kv_r
                        else:
                            cur = 1
                            while cur < p_hi:
                                reg = self._loop_regime(cur)
                                pe_r = p_hi if reg == c.loop_regimes - 1 else min(p_hi, reg + 1)
                                lifts_r = self.passes[_m()._arange(cur, pe_r, tok.device)]
                                kv_u = self._loop_for(reg)[i].kv_passes_factored(base_x, lifts_r, cis, v0=v0)
                                kv_p[win.b_all, win.n, :, cur:pe_r] = kv_u[:, :, :, 0].transpose(1, 2).to(kv_p.dtype)
                                cur = pe_r
                            if P > D:
                                for s in range(D, P):
                                    if s == D and D > 1 and self._loop_regime(D) == self._loop_regime(D - 1):
                                        kv_p[win.b_all, win.n, :, D] = kv_p[win.b_all, win.n, :, D - 1]
                                    else:
                                        kv_s = self._loop_for(self._loop_regime(s))[i].kv(base_x + self.passes[D - 1], cis, v0=v0)[:, :, 0].to(kv_p.dtype)
                                        kv_p[win.b_all, win.n, :, s] = kv_s
                    else:
                        dst_k = win.kv[first + i][:, :, :, win.n]
                        if y_mid is not None and i > 0:
                            if c.loop_regimes == 1:
                                dst_k[:, 1:] = dst_k[:, :1]
                            else:
                                max_reg = self._loop_regime(P - 1)
                                for reg in range(1, max_reg + 1):
                                    kv_r = self._loop_for(reg)[i].kv(y_mid[i - 1], cis, v0=v0)[:, :, 0].to(dst_k.dtype)
                                    if reg == max_reg and reg + 1 < P:
                                        dst_k[:, reg:P] = kv_r[:, None]
                                    else:
                                        dst_k[:, reg] = kv_r
                        else:
                            cur = 1
                            while cur < p_hi:
                                reg = self._loop_regime(cur)
                                pe_r = p_hi if reg == c.loop_regimes - 1 else min(p_hi, reg + 1)
                                lifts_r = self.passes[_m()._arange(cur, pe_r, tok.device)]
                                kv_u = self._loop_for(reg)[i].kv_passes_factored(base_x, lifts_r, cis, v0=v0)
                                dst_k[:, cur:pe_r] = kv_u[:, :, :, 0].to(dst_k.dtype)
                                cur = pe_r
                            if P > D:
                                for s in range(D, P):
                                    if s == D and D > 1 and self._loop_regime(D) == self._loop_regime(D - 1):
                                        dst_k[:, D] = dst_k[:, D - 1]
                                    else:
                                        kv_s = self._loop_for(self._loop_regime(s))[i].kv(base_x + self.passes[D - 1], cis, v0=v0)[:, :, 0].to(dst_k.dtype)
                                        dst_k[:, s] = kv_s
            elif last_r != 0:
                if win.sparse_mid:
                    win.commit_mid_end()
                ran_deep = last_r >= D
                need = torch.arange(P, device=tok.device) >= win.filed[:, None]
                same_d_reg = (D > 1 and self._loop_regime(D) == self._loop_regime(D - 1))
                copy_d = (win.filed < D) if (P > D and same_d_reg) else None
                if copy_d is not None:
                    need[:, D] &= ~copy_d
                row, left = need.nonzero(as_tuple=True)
                if len(row):
                    xr = x.index_select(0, row)
                    rest = (xr if xa is None else xr + xa.index_select(0, row)) + self.passes[left.clamp(max=D - 1), None]
                    v0_r = None if v0 is None else v0.index_select(0, row)
                    cis_r = cis.index_select(0, row) if win.rag else cis
                    if c.loop_regimes == 1:
                        for i, blk in enumerate(self.loop[:n_fill_blks]):
                            if y_mid is not None and i > 0:
                                if not ran_deep:
                                    if win.rag:
                                        kv_p = win.kv[first + i].permute(0, 1, 3, 2, 4)
                                        n_r = win.n.index_select(0, row)
                                        kv_p[row, left, n_r] = kv_p[row, win.filed[row] - 1, n_r]
                                    else:
                                        dst_k = win.kv[first + i][:, :, :, win.n]
                                        dst_k[row, left] = dst_k[row, win.filed[row] - 1]
                                else:
                                    sg_r = None if sg_mid is None else sg_mid.index_select(0, row)
                                    win.fill(first + i, row, left, blk.kv(y_mid[i - 1].index_select(0, row), cis_r, v0=v0_r, sg_msg=sg_r))
                            else:
                                win.fill(first + i, row, left, blk.kv(rest, cis_r, v0=v0_r))
                    else:
                        left_reg = left.clamp(max=c.loop_regimes - 1)
                        for reg_g in range(c.loop_regimes):
                            idx_g = (left_reg == reg_g).nonzero(as_tuple=True)[0]
                            if not len(idx_g):
                                continue
                            row_g = row.index_select(0, idx_g)
                            left_g = left.index_select(0, idx_g)
                            rest_g = rest.index_select(0, idx_g)
                            v0_g = None if v0_r is None else v0_r.index_select(0, idx_g)
                            cis_g = cis_r.index_select(0, idx_g) if win.rag else cis_r
                            sg_g = None if sg_mid is None else sg_mid.index_select(0, row_g)
                            for i, blk in enumerate(self._loop_for(reg_g)[:n_fill_blks]):
                                if y_mid is not None and i > 0:
                                    win.fill(first + i, row_g, left_g, blk.kv(y_mid[i - 1].index_select(0, row_g), cis_g, v0=v0_g, sg_msg=sg_g))
                                else:
                                    win.fill(first + i, row_g, left_g, blk.kv(rest_g, cis_g, v0=v0_g))
                if copy_d is not None:
                    if win.rag:
                        cd_idx = copy_d.nonzero()[:, 0]
                        if len(cd_idx):
                            n_cd = win.n.index_select(0, cd_idx)
                            for i in range(n_fill_blks):
                                kv_p = win.kv[first + i].permute(0, 1, 3, 2, 4)
                                kv_p[cd_idx, D, n_cd] = kv_p[cd_idx, D - 1, n_cd]
                    else:
                        for i in range(n_fill_blks):
                            dst_k = win.kv[first + i][:, :, :, win.n]
                            dst_k[:, D] = torch.where(copy_d[:, None, None], dst_k[:, D - 1], dst_k[:, D])
        logits_coda = None
        if cg_coda is not None:
            if cg_coda["x_coda"] is None:
                cg_coda["x_coda"] = x.clone()
            else:
                cg_coda["x_coda"].copy_(x)
            logits_coda = self._cg_run_stage(cg_coda, "coda", cg_coda["run_coda"])
        elif c.coda:  # every stream's final state through the blocks after the loop, its keys|values filed for the tokens after it
            coda_base = first + len(self.loop)
            last = coda_base + c.coda - 1 if head is False else None  # no logits wanted (a prompt fed): the last block files its keys|values alone
            vs_c = [x] if c.block_attn_res else None
            for ci_b, (b, blk) in enumerate(enumerate(self.coda, coda_base)):
                if b == last:  # (`keys`, not `kv`: the same numbers as `step` files. Its queries, attention and MLP made only the logits)
                    win.held(b, 0)(blk.keys(x, cis)[1])
                else:
                    skv = win.held_step(b, 0) if use_fast_kv else None
                    hi = blk.step(x, cis, None if use_fast_kv else win.held(b, 0), attn_mask=attn_mask, step_kv=skv)
                    if vs_c is not None:
                        vs_c.append(hi - x)
                        x = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                    else:
                        x = hi
        if pad_thoughts:
            for got, had in ((said, heard), (aimed, shown)):  # passes skipped because every stream had stopped said nothing: top - 1 a token
                if got is not None and len(got) > had:
                    got += [got[-1].new_full(got[-1].shape, -1)] * (top - 1 - (len(got) - had))
        self._advance_pos(self, st, win, pend, pos_b, pos_cpu, overlay, tok.device)
        if logits_coda is not None:
            out_l = logits_coda.index_select(0, head) if isinstance(head, torch.Tensor) else (logits_coda if reuse_logits else logits_coda.clone())
            return (out_l, -1) if pick is not None else out_l
        if isinstance(head, torch.Tensor):  # the streams that take the model's next token alone
            out_l = F.linear(self.project_out(self.norm(x.index_select(0, head))), table, out_bias)[:, 0]
            return (out_l, -1) if pick is not None else out_l
        out_l = F.linear(self.project_out(self.norm(x)), table, out_bias)[:, 0] if head else None
        return (out_l, -1) if pick is not None else out_l

    @torch.no_grad()
    def prefill(self, toks, st, overlay=True):
        """Inference: a run of tokens a stream that the model is given, not ones it says (a prompt, a tool's result), toks
        (B, L), in one call where `step` takes them one at a time with head=False. -> how many of them it took: those before
        the first after which some stream's next token is not given (`given_now`); none without `Config.fed_once`. `step`
        takes the rest.

        Why. With `fed_once` such a token runs pass 0 alone, whatever the halt gate says, and nothing it does at pass 0 reads
        what a token after it does: so a run of them is the prelude, pass 0 of the loop and the coda over L tokens at once, each
        attending to the window up to itself, its memory read the overlay and its chunk's writes before it. A token a call it
        was about a hundred small operations a token (20 November, a review: docs/reviews/2026-11-20-design-perf-3.md, F).
        A run that crosses a chunk's end is taken a chunk's part at a time, the overlay written and the window slid between.
        The same state as `step`'s to rounding (batched products round otherwise; tests/test_core.py holds them in 64 bits)."""
        if not self.c.fed_once or not toks.shape[1]:  # (a run of no tokens: none taken)
            return 0
        once, turn, res = _m().given_run(toks, st)
        n = int(once.all(0).cumprod(0).sum())
        if n:
            t_end, r_end = turn[:, n - 1], res[:, n - 1]
            cur_t, cur_r = st.get("turn"), st.get("res")
            if (cur_t is not None and cur_r is not None
                    and cur_t.shape == t_end.shape and cur_t.device == t_end.device
                    and cur_r.shape == r_end.shape and cur_r.device == r_end.device):
                cur_t.copy_(t_end)
                cur_r.copy_(r_end)
            else:
                st["turn"], st["res"] = t_end.clone(), r_end.clone()
        a, C = 0, self.c.chunk
        while a < n:
            b = min(n, a + C - st["pos"] % C)
            self._prefill(toks[:, a:b], st, overlay)
            a = b
        return n

    def _prefill_chunk_cg(self, tok, st):
        """CUDA-graphed full-chunk (`B==1, L==C, pos>=2*C, pos%C==0, overlay=True`) prefill + `Pending.end` +
        `LexEntOverlay.end` + `Window.slide` in ONE graph replay."""
        c, first = self.c, len(self.pre)
        B, C, D, dev = 1, c.chunk, c.max_loops, tok.device
        tbl_read = self.table(read=True)
        has_each = "each" in st and torch.is_tensor(st["each"])
        ac_on = torch.is_autocast_enabled("cuda")
        ac_dt = torch.get_autocast_dtype("cuda") if ac_on else None
        qkva_ptrs = tuple(
            blk._qkva_weight().data_ptr()
            for grp in (self.pre, self._all_loop_blocks(), self.coda if c.coda else ())
            for blk in grp
            if blk.agate is not None
        )
        mem_ptrs = (self.mem._w_q_all().data_ptr(), self.mem._w_o_all().data_ptr()) if self.mem.read_h > 1 else ()
        moe_cast_ptrs = tuple(
            (m._w_fc_cast.data_ptr() if m._w_fc_cast is not None else 0,
             m._w_out_cast.data_ptr() if m._w_out_cast is not None else 0)
            for m in self.modules() if hasattr(m, "_w_fc_cast") and getattr(m, "_tied_src", None) is None
        )
        k1 = st["key"][1]
        k1_ptrs = (k1[0].data_ptr(), k1[1].data_ptr()) if isinstance(k1, tuple) else (k1.data_ptr(), 0)
        key = (
            B, C, D, len(self.loop), c.loop_regimes, has_each,
            tbl_read.dtype, tbl_read.data_ptr(), ac_on, ac_dt,
            tuple((k.data_ptr(), k.shape, k.dtype) for k in st["kv"]),
            st["dM"].data_ptr(), st["key"][0].data_ptr(), k1_ptrs,
            st["place"].data_ptr() if c.point else 0,
            st["spot"].data_ptr() if c.point else 0,
            tuple(cb.data_ptr() for cb in st["canon"]) if c.pre_canon else (),
            st["retro_kv"].data_ptr() if self.mem.retro_d else 0,
            st["lex_dM"].data_ptr() if c.lex_ent else 0,
            st["lex_prev"].data_ptr() if c.lex_ent else 0,
            st["tokens"].data_ptr(), st["passes"].data_ptr(),
            st["each"].data_ptr() if has_each else 0,
            qkva_ptrs, mem_ptrs, moe_cast_ptrs,
        )
        pf_cache = st.setdefault("_pf_cg_cache", {})
        pf_cg = pf_cache.get(key)
        if pf_cg is None:
            cg_pools = _m()._CG_POOLS
            pool_key = str(dev)
            if pool_key not in cg_pools:
                shared_pool = torch.cuda.graph_pool_handle()
                shared_stream = torch.cuda.Stream(device=dev)
                g_keep = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_keep, pool=shared_pool, capture_error_mode="thread_local"):
                    _keep_t = torch.zeros(1, device=dev)
                cg_pools[pool_key] = (shared_pool, shared_stream, g_keep, _keep_t)
            shared_pool, shared_stream = cg_pools[pool_key][0], cg_pools[pool_key][1]
            tok_g = torch.empty((1, C), dtype=torch.long, device=dev)
            cis_g = torch.empty((C, 1, 1, c.hd // 2, 2), dtype=torch.float32, device=dev)
            cis_r_g = torch.empty((C, 1, 1, self.mem.retro_d // 2, 2), dtype=torch.float32, device=dev) if self.mem.retro_d else None
            if c.lex_ent:
                p0_0, p1_0, px_0 = st["lex_pend"]
                lex_p_id0 = torch.empty_like(p0_0)
                lex_p_id1 = torch.empty_like(p1_0)
                lex_p_x = torch.empty_like(px_0)
                lex_pend_tuple = (lex_p_id0, lex_p_id1, lex_p_x)
            else:
                lex_p_id0 = lex_p_id1 = lex_p_x = lex_pend_tuple = None

            kv = tuple(st["kv"])
            canon_t = tuple(st["canon"]) if c.pre_canon else None
            place_t = st["place"] if c.point else None
            spot_t = st["spot"] if c.point else None
            dM_t = st["dM"]
            key_t = st["key"]
            retro_kv_t = st["retro_kv"] if self.mem.retro_d else None
            lex_dM_t = st["lex_dM"] if c.lex_ent else None
            lex_prev_t = st["lex_prev"] if c.lex_ent else None
            tok_cnt, pass_cnt = st["tokens"], st["passes"]
            each_t = st["each"] if has_each else None
            sparse_mid = bool(c.loop_mid_kv and self.sparse_mid and c.loop_regimes == 1)
            P = min(c.top, max(D + 1, c.loop_regimes))
            p_hi = min(P, D)
            left_u = torch.arange(1, p_hi, device=dev) if (P > 1 and p_hi > 1) else None
            from .memory import _lex_kernels
            lk_mod = _lex_kernels() if c.lex_ent else None

            def _win_run_c(b_idx):
                kv_b = kv[b_idx]
                def _add(new):
                    kv_b[:, 0, :, C:2 * C] = new.to(kv_b.dtype)
                    return kv_b[:, 0, :, :2 * C].to(new.dtype)
                return _add

            def _pf_body():
                x = F.embedding(tok_g, tbl_read)
                v0 = None
                vs_p = [x] if (c.block_attn_res and len(self.pre)) else None
                for b, blk in enumerate(self.pre):
                    cbuf = canon_t[b] if canon_t is not None else None
                    if c.v_res and b == 0:
                        hi, v0 = blk.step(x, cis_g, _win_run_c(b), keep_v=True, canon_buf=cbuf)
                    else:
                        hi = blk.step(x, cis_g, _win_run_c(b), v0=v0, canon_buf=cbuf)
                    if vs_p is not None:
                        vs_p.append(hi - x)
                        x = self._block_ar(vs_p, self.pre_ar_q[b])
                    else:
                        x = hi
                x_pre_lex = x
                if c.lex_ent:
                    le = self.lex_ent
                    with torch.autocast("cuda", enabled=False):
                        if lk_mod is not None and lex_dM_t.dtype == torch.float32:
                            out_l = lk_mod.lex_ent_read_triton(tok_g, lex_dM_t, le._h_mul1, le._h_mul2, le._h_add, le._h_off, le.blk, le.vocab_lo)
                        else:
                            li0, lv0 = le._hash(tok_g, lex_dM_t.dtype)
                            got0 = (lex_dM_t.reshape(le.K, le.dv).index_select(0, li0.reshape(-1)).view(1, C, le.A, le.dv) * lv0.unsqueeze(-1)).sum(dim=2)
                            out_l = got0 * le._is_key(tok_g)[..., None].to(lex_dM_t.dtype)
                        delta_l = le.o_ent(out_l.to(le.o_ent.weight.dtype))
                    x = x_pre_lex + delta_l.to(x_pre_lex.dtype)
                xa = self.anchor * x if c.anchor else None
                if c.point:
                    here = F.rms_norm(x, x.shape[-1:])
                    place_t[:, C:2 * C] = here.to(place_t.dtype)
                    spot_t[:, C:2 * C] = self.spots(here).to(spot_t.dtype)
                real = tok_g != PAD
                rs = real.sum()
                tok_cnt.add_(rs)
                if each_t is not None:
                    r1 = real.sum(1)
                    each_t[:, 1].add_(r1)
                y = (x if xa is None else x + xa) + self.passes[0]
                h, q, code = self.mem.query_heads(y) if self.mem.read_h > 1 else self.mem.query(y)
                q_w = q[..., 0, :] if self.mem.read_h > 1 else q
                c_w = self.mem.each(code, lambda part: part[..., 0, :]) if self.mem.read_h > 1 else code
                kq_prev, kz_prev = key_t
                shift = lambda was, now: torch.cat((was, now[:, :-1]), 1)
                v_f, g_f = self.mem.record(h, real)
                kq_c = shift(kq_prev, q_w)
                kz_c = tuple(map(shift, kz_prev, c_w)) if isinstance(c_w, tuple) else shift(kz_prev, c_w)
                kq_prev.copy_(q_w[:, -1:])
                if isinstance(c_w, tuple):
                    kz_prev[0].copy_(c_w[0][:, -1:])
                    kz_prev[1].copy_(c_w[1][:, -1:])
                else:
                    kz_prev.copy_(c_w[:, -1:])
                if self.mem.read_h > 1 and (code[0].ndim == 4 if isinstance(code, tuple) else code.ndim == 4):
                    got = self.mem.out_heads(q, [self.mem.recall_heads(code, dM_t)])
                else:
                    got = self.mem.read(q, code, dM_t)
                    if self.mem.read_h > 1:
                        q_ex, p_ex = [], []
                        for qe, ze in self.mem.query_extra(h):
                            q_ex.append(qe)
                            p_ex.append([self.mem.recall(ze, dM_t)])
                        got = got + self.mem.out_extra(q_ex, p_ex)
                y = y + got.to(y.dtype)
                y_mid = [] if (c.loop_mid_kv and not sparse_mid and len(self.loop) > 1) else None
                for i, blk in enumerate(self.loop):
                    y = blk.step(y, cis_g, _win_run_c(first + i), v0=v0)
                    if y_mid is not None and i < len(self.loop) - 1:
                        y_mid.append(y)
                x = y
                pass_cnt.add_(rs)
                if each_t is not None:
                    each_t[:, 0].add_(r1)
                if P > 1:
                    base_x = x if xa is None else x + xa
                    n_fill_blks = 1 if sparse_mid else len(self.loop)
                    for i in range(n_fill_blks):
                        dst_k = kv[first + i][:, :, :, C:2 * C]
                        if y_mid is not None and i > 0:
                            if c.loop_regimes == 1:
                                dst_k[:, 1:] = dst_k[:, :1]
                            else:
                                max_reg = self._loop_regime(P - 1)
                                for reg in range(1, max_reg + 1):
                                    kv_r = self._loop_for(reg)[i].kv(y_mid[i - 1], cis_g, v0=v0).to(dst_k.dtype)
                                    if reg == max_reg and reg + 1 < P:
                                        dst_k[:, reg:P] = kv_r[:, None]
                                    else:
                                        dst_k[:, reg] = kv_r
                        else:
                            cur = 1
                            while cur < p_hi:
                                reg = self._loop_regime(cur)
                                pe_r = p_hi if reg == c.loop_regimes - 1 else min(p_hi, reg + 1)
                                lifts_r = self.passes[_m()._arange(cur, pe_r, dev)]
                                kv_u = self._loop_for(reg)[i].kv_passes_factored(base_x, lifts_r, cis_g, v0=v0)
                                dst_k[:, cur:pe_r] = kv_u.to(dst_k.dtype)
                                cur = pe_r
                            if P > D:
                                for s in range(D, P):
                                    if s == D and D > 1 and self._loop_regime(D) == self._loop_regime(D - 1):
                                        dst_k[:, D] = dst_k[:, D - 1]
                                    else:
                                        dst_k[:, s] = self._loop_for(self._loop_regime(s))[i].kv(base_x + self.passes[D - 1], cis_g, v0=v0).to(dst_k.dtype)
                if c.coda:
                    last = first + len(self.loop) + c.coda - 1
                    vs_c = [x] if c.block_attn_res else None
                    for ci_b, (b, blk) in enumerate(enumerate(self.coda, first + len(self.loop))):
                        if b == last:
                            _win_run_c(b)(blk.kv(x, cis_g))
                        else:
                            hi = blk.step(x, cis_g, _win_run_c(b))
                            if vs_c is not None:
                                vs_c.append(hi - x)
                                x = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                            else:
                                x = hi
                # Inline Pending.end()
                if self.mem.retro_d:
                    retro, _ = self.mem.retro_step(h, v_f, real, cis_r_g, retro_kv_t, C)
                    retro_kv_t[:, :, :C].copy_(retro_kv_t[:, :, C:])
                    kq_c, kz_c, v_f, g_f = self.mem.join_writes((kq_c, kz_c, v_f, g_f), retro, dim=1)
                if self.mem.chunk_gamma != 1.0:
                    dM_t.mul_(self.mem.chunk_gamma)
                rows_p, scale_p = self.mem._plan_core(kz_c[0].unsqueeze(1), kz_c[1].unsqueeze(1), g_f.unsqueeze(1))
                self.mem.write_gathered_ng(dM_t, rows_p[:, 0], kz_c[1], None, v_f, scale_p[:, 0])
                # Inline LexEntOverlay.end()
                if c.lex_ent:
                    le = self.lex_ent
                    id1_cur = torch.cat((lex_prev_t.unsqueeze(1), tok_g[:, :-1]), dim=1)
                    lex_prev_t.copy_(tok_g[:, -1])
                    with torch.autocast("cuda", enabled=False):
                        v0_l, g0_l, v1_l, g1_l = le._project_writes(lex_p_x, lex_dM_t.dtype)
                        new_lex = le._consolidate_chunk(lex_dM_t, lex_p_id0, lex_p_id1, v0_l, g0_l, v1_l, g1_l)
                    lex_dM_t.copy_(new_lex)
                    lex_p_id0.copy_(tok_g)
                    lex_p_id1.copy_(id1_cur)
                    lex_p_x.copy_(x_pre_lex)
                # Inline Window.slide()
                for w in (*kv, place_t, spot_t):
                    if w is not None:
                        w[..., :C, :].copy_(w[..., C:, :])

            pf_cg = {
                "st": 0, "g": None, "pool": shared_pool, "stream": shared_stream, "dev": dev,
                "tok": tok_g, "cis": cis_g, "cis_r": cis_r_g,
                "lex_p_id0": lex_p_id0, "lex_p_id1": lex_p_id1, "lex_p_x": lex_p_x,
                "lex_pend_tuple": lex_pend_tuple, "body": _pf_body,
            }
            if len(pf_cache) >= 2:
                pf_cache.pop(next(iter(pf_cache)))
            pf_cache[key] = pf_cg

        pf_cg["tok"].copy_(tok)
        pf_cg["cis"].copy_(rope(st["pos"], C, c.hd, dev, grown=True))
        if pf_cg["cis_r"] is not None:
            pf_cg["cis_r"].copy_(rope(st["pos"], C, self.mem.retro_d, dev, grown=True))
        if c.lex_ent and st["lex_pend"] is not pf_cg["lex_pend_tuple"]:
            p0_c, p1_c, px_c = st["lex_pend"]
            pf_cg["lex_p_id0"].copy_(p0_c)
            pf_cg["lex_p_id1"].copy_(p1_c)
            pf_cg["lex_p_x"].copy_(px_c)
            st["lex_pend"] = pf_cg["lex_pend_tuple"]

        if pf_cg["st"] == 2:
            pf_cg["g"].replay()
        elif pf_cg["st"] == 0 and not getattr(self, "_pf_cg_warmed", False):
            s = pf_cg["stream"]
            cur = torch.cuda.current_stream(dev)
            s.wait_stream(cur)
            with torch.cuda.stream(s):
                pf_cg["body"]()
            cur.wait_stream(s)
            pf_cg["st"] = 1
            self._pf_cg_warmed = True
        else:
            import gc
            gc_was = gc.isenabled()
            if gc_was:
                gc.disable()
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pf_cg["pool"], capture_error_mode="thread_local"):
                    pf_cg["body"]()
            finally:
                if gc_was:
                    gc.enable()
            pf_cg["g"] = g
            pf_cg["st"] = 2
            g.replay()

        st["pos"] += C
        from .memory import clear_dm_zero, clear_lex_zero
        clear_dm_zero(st)
        if c.lex_ent:
            clear_lex_zero(st)

    def _prefill(self, tok, st, overlay):
        """`prefill` for a run inside one chunk: `step`'s work for tokens that run pass 0 alone, in its order."""
        c, first = self.c, len(self.pre)
        (B, L), C, D = tok.shape, c.chunk, c.max_loops
        if (self._prefill_cg_enabled and os.environ.get("SLM_NO_CUDA_GRAPH", "0") != "1"
                and not torch.is_grad_enabled() and tok.is_cuda and overlay
                and B == 1 and L == C and not isinstance(st["pos"], torch.Tensor)
                and st["pos"] >= 2 * C and st["pos"] % C == 0
                and st["kv"][0] is not None
                and not st.get("deep") and not st.get("mid") and not st.get("mid_end")
                and not st.get("buf") and not st.get("lex_buf") and not st.get("retro_buf")
                and (not c.lex_ent or (st.get("lex_has") and st.get("lex_pend") is not None))
                and (not self.mem.retro_d or st.get("retro_n") == C)
                and not st["dM"].requires_grad and st["dM"].dtype == torch.float32 and st["dM"].is_contiguous()
                and torch.is_tensor(st["tokens"]) and torch.is_tensor(st["passes"])
                and c.expand > 0):
            self._prefill_chunk_cg(tok, st)
            return
        win = Window(st, B, C, D, c.top, first, len(self.loop), tok.device, L, sparse_mid=(c.loop_mid_kv and self.sparse_mid and c.loop_regimes == 1), kv_half=self.kv_half, regimes=c.loop_regimes)  # the run's slots in every buffer of the window
        pend = Pending(self.mem, st, C, overlay)
        cis = rope(st["pos"], L, c.hd, tok.device, grown=True)  # (the table a conversation read as it comes keeps: `rope`)
        x = F.embedding(tok, self.table(read=True))
        v0 = None
        vs_p = [x] if (c.block_attn_res and len(self.pre)) else None
        cs = st.setdefault("canon", [None] * len(self.pre)) if c.pre_canon else None
        for b, blk in enumerate(self.pre):
            cbuf = None
            if cs is not None:
                if cs[b] is None:
                    cs[b] = x.new_zeros(B, 3, c.d)
                cbuf = cs[b]
            if c.v_res and b == 0:
                hi, v0 = blk.step(x, cis, win.run(b), keep_v=True, canon_buf=cbuf)
            else:
                hi = blk.step(x, cis, win.run(b), v0=v0, canon_buf=cbuf)
            if vs_p is not None:
                vs_p.append(hi - x)
                x = self._block_ar(vs_p, self.pre_ar_q[b])
            else:
                x = hi
        if c.lex_ent and overlay:
            x = self.lex_ent.read_and_file(tok, x, st)
        xa = self.anchor * x if c.anchor else None
        if c.point:  # what a later pass points at: the prelude's state and its key
            here = F.rms_norm(x, x.shape[-1:])
            win.kept("place", here), win.kept("spot", self.spots(here))
        real = tok != PAD
        _m()._add_stat(st, "tokens", real.sum())
        if "each" in st:
            st["each"][:, 1] += real.sum(1)
        y = (x if xa is None else x + xa) + self.passes[0]
        if overlay:
            h, q, code = self.mem.query_heads(y) if self.mem.read_h > 1 else self.mem.query(y)
            q_w = q[..., 0, :] if self.mem.read_h > 1 else q
            c_w = self.mem.each(code, lambda part: part[..., 0, :]) if self.mem.read_h > 1 else code
            pend.file_run(h, q_w, c_w, real, pos=st["pos"])
            y = y + pend.read_run(q, code, h=h).to(y.dtype)
        y_mid = [] if (c.loop_mid_kv and not win.sparse_mid and len(self.loop) > 1) else None
        for i, blk in enumerate(self.loop):
            y = blk.step(y, cis, win.run(first + i), v0=v0)
            if y_mid is not None and i < len(self.loop) - 1:
                y_mid.append(y)
        x = y
        _m()._add_stat(st, "passes", real.sum())  # (pass 0 of every token: the halt gate's word is not asked, `fed_once` stops them)
        if "each" in st:
            st["each"][:, 0] += real.sum(1)
        P = min(c.top, max(D + 1, c.loop_regimes))  # the passes of keys|values a loop block keeps for a token (`Window`)
        if P > 1:  # the passes they did not run show their state after pass 0 (`Window.unfiled`, `Window.fill`)
            p_hi = min(P, D)
            base_x = x if xa is None else x + xa
            n_fill_blks = 1 if win.sparse_mid else len(self.loop)
            for i in range(n_fill_blks):
                dst_k = win.kv[first + i][:, :, :, win.n:win.n + L]
                if y_mid is not None and i > 0:
                    if c.loop_regimes == 1:
                        dst_k[:, 1:] = dst_k[:, :1]
                    else:
                        max_reg = self._loop_regime(P - 1)
                        for reg in range(1, max_reg + 1):
                            kv_r = self._loop_for(reg)[i].kv(y_mid[i - 1], cis, v0=v0).to(dst_k.dtype)
                            if reg == max_reg and reg + 1 < P:
                                dst_k[:, reg:P] = kv_r[:, None]
                            else:
                                dst_k[:, reg] = kv_r
                else:
                    cur = 1
                    while cur < p_hi:
                        reg = self._loop_regime(cur)
                        pe_r = p_hi if reg == c.loop_regimes - 1 else min(p_hi, reg + 1)
                        lifts_r = self.passes[torch.arange(cur, pe_r, device=tok.device)]
                        kv_u = self._loop_for(reg)[i].kv_passes_factored(base_x, lifts_r, cis, v0=v0)
                        dst_k[:, cur:pe_r] = kv_u.to(dst_k.dtype)
                        cur = pe_r
                    if P > D:
                        for s in range(D, P):
                            if s == D and D > 1 and self._loop_regime(D) == self._loop_regime(D - 1):
                                dst_k[:, D] = dst_k[:, D - 1]
                            else:
                                dst_k[:, s] = self._loop_for(self._loop_regime(s))[i].kv(base_x + self.passes[D - 1], cis, v0=v0).to(dst_k.dtype)
        if c.coda:  # no logits wanted: the last block files its keys|values alone
            last = first + len(self.loop) + c.coda - 1
            vs_c = [x] if c.block_attn_res else None
            for ci_b, (b, blk) in enumerate(enumerate(self.coda, first + len(self.loop))):
                if b == last:  # (`kv`, without the queries `keys` makes: the same numbers to rounding as `step` files with `keys`)
                    win.run(b)(blk.kv(x, cis))
                else:
                    hi = blk.step(x, cis, win.run(b))
                    if vs_c is not None:
                        vs_c.append(hi - x)
                        x = self._block_ar(vs_c, self.coda_ar_q[ci_b])
                    else:
                        x = hi
        st["pos"] += L
        if st["pos"] % C == 0:  # chunk full: fold it into the overlay and slide the windows
            pend.end()
            if c.lex_ent and overlay:
                self.lex_ent.end(st)
            win.slide()

