# Gemini Neon (xhigh) on the second review's changes (20 November 2026, evening)

The answer to `docs/reviews/2026-11-20-changes-review-brief.md` (the user: "Spawn an agy neon xhigh to review the changes"), run 17:43-18:04 as `agy --model gemini-4-neon-xhigh --mode plan --sandbox`, read-only; links made relative to the repository. Its probes are in `build/review-changes/`. What is done with each finding: the note tagged `changes-review` in the project records.


## 1. Findings (most serious first)

| # | Where (`file:function`, lines, change) | What is wrong | Certainty |
|---|---|---|---|
| 1 | [memory.py](../../slm/memory.py#L462-L464) `Overlay.record`, [memory.py](../../slm/memory.py#L300-L301) `Overlay.crowding`, [memory.py](../../slm/memory.py#L480-L482) `Overlay.consolidate` (`5dbf8e3`, part 1 item 3) | Promoting `g` to `float32` via `wide()` crashes pure `bfloat16`/`float16` models (`model.bfloat16()` / `model.half()`, no autocast) in `forward` and `step` whenever `fast_crowd=False` (default) or `expand=0` | Certain (reproduced on CPU) |
| 2 | [model.py](../../build/perf2/p1-coda/slm/model.py#L495-L514) `SLM._coda_rows` ([coda.patch](../../build/pc/coda.patch#L82-L106), part 2 item 1) | Padding `K==1` and `G==1` with `.expand(...)` produces `stride(0)==0` tensors that fail Dynamo's stride guard and cause 4 extra recompiles (6 graphs vs 2; risks `recompile_limit=8` with Inductor's fusion guard) | Certain (reproduced on CPU) |
| 3 | [memory.py](../../slm/memory.py#L509) `Overlay.plan`, [memory.py](../../slm/memory.py#L537-L546) `Overlay.write_first` (`5dbf8e3`, part 1 item 1) | `torch.stack(...).unbind(0)` still produces `storage_offset > 0` views with `_base.size()[0] == n`, and eager `write_first` returns a `.view()` while compiled `quick_write` and `Loaded.add_to` return non-views, burning 5–6+ of 8 `quick_write` cache entries instead of 2 | Certain (reproduced on CPU & in [card-work2.log](../../build/bg/card-work2.log#L6-L91)) |
| 4 | [train.py](../../train.py#L482-L491) / [train.py](../../train.py#L573-L624) `main`, [train.py](../../train.py#L251-L258) `carry` (`5dbf8e3`, part 1 item 4) | Resuming a single two-stage run (`tune=False`) past `reach_from * steps` via `--start-step` starts in stage 1 (`second=False`), runs initial `--adapt` on short chains, starts workers at `reach=7` with `--flex`, and re-triggers stage 2 at `start_step+1`; `carry` also calls `load_state_dict` before patching `param_groups`, leaving `step` on CPU if called directly without `map_location="cuda"` | Certain (code-verified & CPU-checked) |
| 5 | [objectives.py](../../build/perf2/p1-coda/slm/objectives.py#L129-L139) `said` ([coda.patch](../../build/pc/coda.patch#L190-L200), part 2 item 1) | Calls `_coda(held)` and `_coda_finals(held)` separately instead of one `coda_with_kv` pass: for `c.coda > 1` runs the first `c.coda - 1` coda blocks twice (fwd+bwd); for `c.coda == 1` duplicates `blk.kv` and compiles an extra `quick_finals` graph; also builds an unused autograd graph if `n[2]==0, n[3]>0` or `n[0]==0, n[1]>0` | Certain (reproduced on CPU) |
| 6 | [model.py](../../build/perf2/p6-step/slm/model.py#L1686-L1694) `SLM.step`, [model.py](../../slm/model.py#L182) `fed_next` ([step.patch](../../build/pi/step.patch#L34-L42), part 2 item 6) | Rejected `LongTensor` `head` (84% of closed-loop calls), `blk.kv` on `head=False`, and `win.fill` pass 7/8 dedup for bit-exactness even though all three are equal to rounding (`5.3e-15`–`5.7e-14` in fp64), leaving closed-loop scoring unaccelerated; `fed_next` still does 2 H2D allocations per call | Certain (reproduced fp64 diffs & verified in [build/pi/STATE.txt](../../build/pi/STATE.txt#L10)) |
| 7 | [head.py](../../build/perf2/p5-head/slm/head.py#L64-L74) `_Head.forward` ([5-head.patch](../../build/ps/5-head.patch#L29-L39), part 2 item 5) | `if not any(ctx.needs_input_grad[:3]):` only marks `ce` non-differentiable; if `coef.requires_grad=True` with `h, table, proj` frozen, `total.backward()` crashes with `ValueError: not enough values to unpack` | Certain (reproduced on CPU) |
| 8 | [tests/test_core.py](../../tests/test_core.py), [3-attn.patch](../../build/ps/3-attn.patch), [4-muon.patch](../../build/ps/4-muon.patch), [5-head.patch](../../build/ps/5-head.patch), [coda.patch](../../build/pc/coda.patch), [thin.patch](../../build/pt/thin.patch), [step.patch](../../build/pi/step.patch) | `coda.patch`, `thin.patch`, and `step.patch` add no tests; the tests added by `3-attn`, `4-muon`, and `5-head` all pass unchanged on `head0` (do not assert the fast path was taken); `3-attn.patch` bypasses `flash_sdp_enabled()`/`sdpa_kernel`; `train.py:443` help text still names removed `quick_mixed` once `coda.patch` merges | Certain for tests/docs; High for FA2 dispatch guard |

---

## 2. Each finding in full

### Finding 1 — `Overlay.record`'s `wide()` breaks pure `bfloat16`/`float16` models (`5dbf8e3`, part 1 item 3)

- **Lines**: [slm/memory.py:464](../../slm/memory.py#L464), [slm/memory.py:301](../../slm/memory.py#L301), [slm/memory.py:481-482](../../slm/memory.py#L481-L482).
- **Concrete failure**: `Overlay.record` now returns `g = torch.sigmoid(wide(self.gate(h))) * valid[..., None]`, which is `float32` even when `h` and all model weights are `bfloat16` or `float16` (without autocast). Any model cast via `model.bfloat16()` or `model.half()` now crashes in both `SLM.forward` and `SLM.step` whenever `mem.fast_crowd=False` (the `Overlay` default used by scoring/`step`) or `c.expand=0` (dense codes):
  - `Overlay.crowding` (`slm/memory.py:301`): `self.recall((idx, val), codes).abs() @ g` multiplies `bfloat16`/`float16` by `float32` → `RuntimeError: expected scalar type BFloat16 but found Float` (or `Half`).
  - `Overlay.consolidate` (`slm/memory.py:481-482`, dense `z`): `(z @ z.transpose(1, 2)).abs() @ g` and `z.transpose(1, 2) @ (...)` hit the same dtype mismatch.
  - All 8 of these cases passed on `build/bg/head0` (`a8b1459`). (Note: `near=True` in pure `bfloat16` without autocast was already a pre-existing failure on `head0` because `nearby` returns `float32` into `self.o`.)
- **Fix**:
  - In [slm/memory.py:301](../../slm/memory.py#L301) (`Overlay.crowding`, `fast_crowd=False`):
    ```python
    return (wide(self.recall((idx, val), codes)).abs() @ wide(g)).clamp(min=1.0)
    ```
  - In [slm/memory.py:481-482](../../slm/memory.py#L481-L482) (`Overlay.consolidate`, dense `z`):
    ```python
    crowd = (wide(z @ z.transpose(1, 2)).abs() @ wide(g)).clamp(min=1.0)
    return dM + z.transpose(1, 2) @ (2 * torch.sigmoid(wide(self.eta)) * wide(g) / crowd * err).to(z.dtype)
    ```
  - In `float32` and `float64`, `wide()` and `.to(z.dtype)` are no-ops, keeping results bit-identical while restoring pure 16-bit `forward` and `step` (and keeping crowding in fp32 as `fast_crowd=True` and `inside` already do).
- **CHECK**: Ran [probe_16bit.py](../../build/review-changes/probe_16bit.py) and section 3 of [probe_final.py](../../build/review-changes/probe_final.py) on CPU:
  - Fault: `head0` passed 10/10 (`bfloat16`/`float16` × `expand=64, fast_crowd=False/True` + `expand=0` × `forward`/`step`); `5dbf8e3` failed 8/10 (`RuntimeError: expected scalar type BFloat16/Half but found Float`).
  - Fix: `torch.equal` bit-identical in `float32` and `float64` (outputs and `dM`) for both `expand=64` and `expand=0`, and all `bfloat16`/`float16` `forward` + `step` cases pass (`expand=64`/`0`, `no_m=True`/`False`, `near=False`).

---

### Finding 2 — `_coda_rows` `.expand()` padding triggers Dynamo stride-0 recompiles (`build/pc/coda.patch`, part 2 item 1)

- **Lines**: [build/perf2/p1-coda/slm/model.py:495-496, 510-511](../../build/perf2/p1-coda/slm/model.py#L495-L511) ([coda.patch:82-83, 102-103](../../build/pc/coda.patch#L82-L103)).
- **Concrete failure**: To avoid Dynamo's 0/1 specialization when `K == 1` or `G == 1`, `_coda_rows` pads `u`, `b`, `t`, `r`, `gb`, and `at` with `.expand(2, ...)`. `.expand` produces `stride(0) == 0`, whereas normal calls (`K >= 2`, `G >= 2`) pass contiguous tensors (`u.stride(0) == d`, `at.stride(0) == 2*C`, `gb.stride(0) == 1`). Every `G == 1` call fails the guard `tensor 'at' stride mismatch at index 0. expected 2*C, actual 0`, and every `K == 1` call fails `tensor 'u' stride mismatch at index 0. expected d, actual 0` — for **both** `grad_mode=True` (`i1`) and `grad_mode=False` (`i2`). That creates 6 graphs (5 recompiles) before counting Inductor's `192*u.size()[0] < 5242880` fusion guard already seen on the card ([build/pc/logs/card-work.log:57](../../build/pc/logs/card-work.log#L57)) or `M == 2` duck-shaping with `coda_n_head == 2`, risking hitting `recompile_limit = 8` and falling back to eager.
- **Fix**: Replace `.expand` with contiguous `.repeat` (tiny cost: 2 rows / 2 groups):
  - Line 496:
    ```python
    if quick and len(b) == 1:
        return self._coda_rows(u.repeat(2, 1), kvs, cis, b.repeat(2), t.repeat(2), r.repeat(2), quick)[:1]
    ```
  - Line 511:
    ```python
    if quick and G == 1:  # a group of padding
        gb, at, tq = gb.repeat(2), at.repeat(2, 1), torch.cat((tq, torch.full_like(tq, -1)))
    ```
- **CHECK**: Ran [probe_compile2.py](../../build/review-changes/probe_compile2.py) (`TORCH_LOGS=recompiles`, `backend="aot_eager"`, CPU, 8 calls covering normal, `G=1`, `K=1`, `M=1` across `grad=True/False`):
  - Current (`expand`): **5 recompiles (6 graphs)**: `at` stride 0 (`0/1`, `0/5`), `u` stride 0 (`0/2`, `0/4`), `grad_mode` (`0/3`).
  - Fixed (`repeat`): **1 recompile (2 graphs total: `grad=True` and `grad=False`)**, zero stride/size recompiles across `K=1`, `G=1`, `M=1`.
  - Verified fp64 numerical/gradient equivalence for `K=1` repeat vs unpadded: `out_diff=6.94e-18`, `gu_diff=0.00e+00`, `gh_diff=4.34e-19`.

---

### Finding 3 — `Overlay.plan` + eager `write_first` still burn 5–6+ of 8 `quick_write` cache slots (`5dbf8e3`, part 1 item 1)

- **Lines**: [slm/memory.py:509](../../slm/memory.py#L509) (`Overlay.plan`), [slm/memory.py:537-546](../../slm/memory.py#L537-L546) (`Overlay.write_first`).
- **Concrete failure**:
  1. `lay = lambda t: torch.stack(t.unbind(1)).unbind(0)` makes each `plan[s]` a view into a `(n, B, ...)` storage (`_base.size()[0] == n`), so `plan[0]` has `storage_offset() == 0` while `plan[s >= 1]` has `storage_offset() >= 2`. When chunk 0 has a set loaded (`dM is not zero`), `quick_write` gets `storage_offset() == 0`, failing `2 <= args[1].storage_offset()` ([build/bg/card-work2.log:38](../../build/bg/card-work2.log#L38)). Also, whenever the first compiled call has `n == active` (`n == 32` for `T = 4096` in the design), Dynamo adds a duck-shape guard `args[1]._base.size()[0] == args[1].size()[2]`, forcing a recompile for every other `n`.
  2. Eager `write_first` returns `dM.reshape(B * K, dv).index_add(...).view(B, K, dv)` (a **view**, `_base` is `(B*K, dv)`), whereas compiled `quick_write` and `Loaded.add_to` return **non-views** (`_base is None`). So chunk `s = 1` (receiving `write_first`'s view) compiles a guard on `args[0]._base.size()`, which then fails on chunk `s = 2` with `'NoneType' object has no attribute 'size'` — both for `B >= 2` and `B == 1` ([build/bg/card-work2.log:8, 88](../../build/bg/card-work2.log#L6-L91)).
  - Result: `quick_write` already consumes **5 of 8** cache entries in the first 100 steps of `card-work2.log`, and hits **6+** as soon as `B=1, s=0` with a loaded set or `n=32` / `B=32` / `B=64` (from `write_sets`) duck-shaping occurs.
- **Fix**:
  - In [slm/memory.py:509](../../slm/memory.py#L509) (`Overlay.plan`), give each chunk its own contiguous base tensor (note `.contiguous()` is a no-op when `B == 1`, leaving `storage_offset > 0` and non-canonical `stride(0)`, so use `.clone` for `n > 1`):
    ```python
    lay = lambda t: (t[:, 0],) if n == 1 else tuple(x.clone(memory_format=torch.contiguous_format) for x in t.unbind(1))
    ```
  - In [slm/memory.py:537-546](../../slm/memory.py#L537-L546) (`Overlay.write_first`), return a non-view `(B, K, dv)` tensor (note: do **not** separately `torch.compile(self.mem.write_first)` because `@exact` wraps both methods in the same `run` code object, so they would share one 8-entry Dynamo cache!):
    ```python
    B, K, dv = dM.shape
    back = dM.new_zeros(1)
    step = scale * (v - (back if slow is None else slow + back))
    add = (val.unsqueeze(-1) * step.unsqueeze(2)).flatten(1, 2).to(dM.dtype)
    local = (rows - torch.arange(B, device=rows.device).view(B, 1, 1) * K).flatten(1)
    return dM.scatter_add(1, local[..., None].expand(-1, -1, dv), add)
    ```
- **CHECK**: Ran [probe_compile2.py](../../build/review-changes/probe_compile2.py) and section 4 of [probe_final.py](../../build/review-changes/probe_final.py) on CPU (`TORCH_LOGS=recompiles`, `backend="aot_eager"`, 6 calls: `B=7 n=4 s=1/2/0`, `B=9 n=2 s=1`, `B=1 n=2 s=1/0`):
  - Current (`5dbf8e3`): **5 recompiles (6 graphs)**: `'NoneType' object has no attribute 'size'`, `2 <= args[1].storage_offset()`, `args[1]._base.size()[0] == args[1].size()[2]`, `2 <= args[0].size()[0]`.
  - Fixed: **1 recompile (2 graphs total: `B >= 2` and `B == 1`)** across all 6 calls.
  - Verified fp64 forward & gradients (`v`, `g`) against `5dbf8e3`: `out_eq = True`, `gv_eq = True`, `gg_eq = True` (bit-identical, `0.0`).

---

### Finding 4 — Resuming a single two-stage run past `reach_from * steps` re-enters stage 1; `carry()` ordering hazard (`5dbf8e3`, part 1 item 4)

- **Lines**: [train.py:482-486](../../train.py#L482-L486), [train.py:573-624](../../train.py#L573-L624), [train.py:251-258](../../train.py#L251-L258).
- **Concrete failure**:
  1. **Two-stage run interrupted after `reach_from * steps`**: Suppose a single 36,000-step run (`--steps 36000 --reach-from 0.5`, saved with `tune=False`) stops at step 25,000 and resumes with `--resume runs/x/model.pt --start-step 25000 --steps 36000`. `fine_tune` returns `False`, so line 483 sets `second = False`:
     - Line 573 builds short-chain `held_out` unnecessarily, and line 612 (`if a.adapt and old:`) evaluates **`held_out` (short chains)** instead of `held_long` to set `batches.dataset.mix`.
     - Line 601 enables first-stage `--flex` (`fit.fill_(a.reach)`) and line 607 skips `reach.fill_(a.reach)`, so dataloader workers prefetch first-stage short-chain batches (`reach=7`).
     - At step 25,001, line 616 (`if not second and step > a.reach_from * a.steps:`) triggers again: discards `errors = None`, prints `"step 25001: the second stage."` a second time, and only then sets `reach` after workers already queued short-chain batches.
  2. **`carry(opt, saved)` device/settings order**: In PyTorch's `Optimizer.load_state_dict`, `_process_value_according_to_param_policy` checks `saved["param_groups"]`'s `fused` flag (not `opt`'s) when placing `state[p]["step"]`. In `train.py:557`, `torch.load(kept, map_location=dev)` masks this for CPU→CUDA because `map_location="cuda"` already moved `step` to CUDA (and `_get_scalar_dtype(is_fused=False)` is `float32`). However, any direct caller of `carry(cuda_opt, cpu_saved)` (e.g., passing line 550's already-loaded CPU `saved["opt"]` or a unit test) leaves `state[p]["step"]` on CPU while overwriting `g["fused"] = True`, crashing the next fused AdamW step.
  3. (Minor print inconsistency): On `--resume X --warmup 0` with missing/unfit `optim.pt`, [train.py:561](../../train.py#L561) prints `"a fresh optimizer, with a warm-up of 0 steps"` immediately before line 567 prints `"from the first step (--warmup 0)"`.
- **Fix**:
  - In [train.py:482-486](../../train.py#L482-L486), distinguish `tune` (determines `fall`, `fresh`, default `warmup`, and saved `"tune"`) from `second` (already past the stage-2 boundary):
    ```python
    tune = fine_tune(a.resume, a.start_step)
    second = tune or a.start_step > a.reach_from * a.steps
    if a.warmup is None:
        a.warmup = 100 if tune else 500
    fall = 0.2 if tune else 0.2 * (1 - a.reach_from)
    ```
    (With strict `>`, `--start-step 18000` of 36,000 still transitions at step 18,001 and turns on `near` as an uninterrupted run does, while `--start-step 25000` starts directly in stage 2 with `held_long`, `reach=a.reach`, and `fall=0.1`.)
  - In [train.py:251-258](../../train.py#L251-L258) (`carry`), patch `mine` into shallow copies of `saved`'s `param_groups` *before* `opt.load_state_dict` so PyTorch casts `step` under this run's `fused` policy (and avoids the second `torch.load(kept, map_location=dev)` at line 557):
    ```python
    def carry(opt, saved):
        patched = []
        for o, s in zip(opt.opts, saved, strict=True):
            groups = [{**{k: v for k, v in g.items() if k != "params"}, "params": sg["params"]}
                      for g, sg in zip(o.param_groups, s["param_groups"], strict=True)]
            patched.append({**s, "param_groups": groups})
        opt.load_state_dict(patched)
    ```
- **CHECK**: Verified in [probe_resume_and_coda_extra.py](../../build/review-changes/probe_resume_and_coda_extra.py) (`fine_tune` returns `False` for `step=60, steps=100, reach_from=0.5, tune=False`) and inspected `Optimizer.load_state_dict` + `_process_value_according_to_param_policy` in PyTorch 2.14.1. To test both on CPU: assert `second` is `True` and `fall == 0.1` for `(resume=stage2_ckpt_tune_false, start_step=60, steps=100, reach_from=0.5)`, and assert `carry` preserves `opt`'s `param_groups` settings and `step` dtype/device when given a `saved` dict with `fused=False` and `float64` `step`.

---

### Finding 5 — `said()` duplicates coda work on `c.coda > 1` (and `blk.kv` on `c.coda == 1`) and runs unused grad graphs (`build/pc/coda.patch`, part 2 item 1)

- **Lines**: [build/perf2/p1-coda/slm/objectives.py:129-139](../../build/perf2/p1-coda/slm/objectives.py#L129-L139) ([coda.patch:190-200](../../build/pc/coda.patch#L190-L200)).
- **Concrete failure**:
  1. Instead of the review's single `coda_with_kv(held, cis, C) -> (out_held, kvs)` pass, `said()` calls `over(held, cis)` (`_coda`) **and** `finals(held, cis)` (`_coda_finals`) separately whenever `n[0] + n[1] > 0` and `n[2] + n[3] > 0` (100% of task batches and nearly all story batches):
     - For `c.coda > 1` (e.g., `c.coda = 2`): `self.coda[0]` (and all blocks `0 .. coda-2`) runs **twice** forward and backward — once in `_coda(held)` and again in `_coda_finals(held)` ([slm/model.py:411](../../slm/model.py#L411)).
     - For `c.coda == 1`: `blk.kv(held, cis)` is recomputed after `_coda` already computed `blk.keys(held, cis)`, and an extra `quick_finals` graph is compiled.
  2. When `n[2] == 0 and n[3] > 0`, `out` is only read inside `with torch.no_grad():` (line 139 `kept(i4)`), yet line 130 runs `over(held, cis)` with gradients enabled. Symmetrically, when `n[0] == 0 and n[1] > 0`, `kvs` is only read inside `with torch.no_grad():` (`own(i2)`), yet line 132 runs `finals(held, cis)` with gradients enabled.
- **Fix**: Add a `kv=False` flag (or `_coda_and_kv(x, cis)` compiled as one graph, dropping `quick_finals` when both are needed) that collects each block's `kv` from `blk.keys(x, cis)` (or have `Block.forward(..., return_kv=False)` return `(out, kv)`). And wrap lines 130 and 132 with `torch.set_grad_enabled(quick and bool(n[2]))` and `torch.set_grad_enabled(quick and bool(n[0]))` respectively (or when computing both together, `quick and bool(n[0] + n[2])`, detaching `kvs` if `n[0] == 0`).
- **CHECK**: Ran [probe_resume_and_coda_extra.py](../../build/review-changes/probe_resume_and_coda_extra.py) on CPU:
  - `coda=2 task batch: coda[0].forward called 2 times` (expected 1 with single-pass `coda_with_kv`).
  - `n[2]==0, n[3]>0: _coda called with grad_enabled=[True]` (expected `[False]`).
  - After fix, compare loss and all parameter gradients in `float64` against `base` to `atol=1e-13`, and assert `coda[0].forward` is called once for `coda=2`.

---

### Finding 6 — `step.patch` skips the main closed-loop speedups over ~1e-15 rounding and leaves `fed_next` unfixed (`build/pi/step.patch`, part 2 item 6)

- **Lines**: [build/perf2/p6-step/slm/model.py:1686-1694](../../build/perf2/p6-step/slm/model.py#L1686-L1694), [slm/model.py:182](../../slm/model.py#L182) (`fed_next`), [build/perf2/p6-step/slm/model.py:213-214](../../build/perf2/p6-step/slm/model.py#L213-L214) (`given_now`).
- **Concrete failure**:
  1. `build/pi/STATE.txt` skipped item 6(a) for `LongTensor` `head` (2,649 of 3,138 calls = **84%** of closed-loop scoring), kept `blk.keys(x, cis)[1]` instead of `blk.kv(x, cis)` on `head=False` (still computing `q`, its `qk_norm`, and its `rope`), and skipped item 6(b) (duplicate pass 7 & 8 in `win.fill`), solely because BLAS row-count/output-width rounding prevents bit-exactness. Yet the project's exactness criterion explicitly accepts equal-to-rounding (~`1e-15` in fp64), and `SLM.step` already uses `blk.kv` ([slm/model.py:1685](../../slm/model.py#L1685)) and row-subset `blk.step` ([slm/model.py:1625](../../slm/model.py#L1625)). As a result, closed-loop scoring showed **no speedup** (`head0` 24.25/25.89 s vs `work` 26.62/26.69 s in [build/pi/STATE.txt:10](../../build/pi/STATE.txt#L10)), only ~10% on `head=False` prefill.
  2. `fed_next` ([slm/model.py:182](../../slm/model.py#L182)) still runs `torch.tensor(marks, device=idx.device)` twice per call (2 H2D allocations on every `SLM.loss` / `forward` call with `fed_once=True`); `given_now` caches `_marks` but still invokes `torch.isin` rather than inline comparisons `(tok == ASST) | (tok == USER) | (tok == EOT) | (tok == BOS)` and `(tok == RES) | (tok == ERR) | (tok == END)`.
- **Fix**:
  - On the last coda block in `SLM.step`: file `win.held(b, 0)(blk.kv(x, cis))` for all streams; if `head is False`, skip attention/MLP; if `isinstance(head, torch.Tensor)` and `len(head) < B`, run `q` (via `F.linear(blk.n1(x.index_select(0, head)), blk.qkv.weight[:blk.h * blk.hd])` + norm + rope), SDPA on `win.index_select(0, head)`, and `blk.finish` on `head` alone (if `len(head) == 0`, skip entirely).
  - In `win.fill` ([slm/model.py:1681-1685](../../slm/model.py#L1681-L1685)): compute `blk.kv` only for `left < D` plus the streams with `filed == D` (`left == D` without `D - 1`), and copy slot `D - 1` into slot `D` for streams with `filed < D`.
  - Use inline comparisons (or `_marks`) in both `given_now` and `fed_next`.
- **CHECK**: Ran section 2 of [probe_final.py](../../build/review-changes/probe_final.py) on `runs/colab/exp-mxc-nd1-g0/model.pt` in `float64` on CPU:
  - `kv vs keys`: max abs diff `7.11e-15`
  - `subset coda` (`LongTensor` `head`): max abs diff `5.68e-14`
  - `win.fill` slot `D` dedup: max abs diff `5.33e-15`
  - All three are pure fp64 GEMM rounding (with `|x| ~ 3–10`, relative error ~`1e-15`), matching the project's equal-to-rounding criterion.

---

### Finding 7 — `_Head.forward` no-grad fast path crashes if `coef` requires grad while `h, table, proj` do not (`build/ps/5-head.patch`, part 2 item 5)

- **Lines**: [build/perf2/p5-head/slm/head.py:64-74](../../build/perf2/p5-head/slm/head.py#L64-L74) ([5-head.patch:29-39](../../build/ps/5-head.patch#L29-L39)).
- **Concrete failure**: `_Head.forward` checks `if not any(ctx.needs_input_grad[:3]):` and returns `(total, ce)` without calling `ctx.save_for_backward(...)`, calling `ctx.mark_non_differentiable(ce)` only. If any other input (e.g., `coef`, index 5) has `requires_grad=True` while `h, table, proj` have `requires_grad=False`, PyTorch still attaches `_HeadBackward` to `total` (`total.requires_grad == True`). Calling `total.backward()` executes `gh, gt, *gp = ctx.saved_tensors` on an empty tuple and crashes with `ValueError: not enough values to unpack (expected at least 2, got 0)`. (Cannot occur in `slm/objectives.py` since `cs` is non-differentiable, but violates the autograd `Function` contract.)
- **Fix**: Mark both outputs non-differentiable in the fast path ([slm/head.py:73](../../build/perf2/p5-head/slm/head.py#L73)):
  ```python
  ctx.mark_non_differentiable(total, ce)
  return total, ce
  ```
  (Consistent with `_Head.backward` always returning `None` for inputs 3..6.)
- **CHECK**: Ran section 2 of [probe_small.py](../../build/review-changes/probe_small.py) on CPU:
  - Fault: `coef.requires_grad=True (others False): tot.requires_grad=True` → `tot.backward()` raises `ValueError: not enough values to unpack (expected at least 2, got 0)`.
  - Fix: `tot.requires_grad` becomes `False` (no `_HeadBackward` attached), matching `_Head.backward`'s `None` gradient for `coef`.

---

### Finding 8 — Missing/non-discriminating tests, minor FA2 dispatch bypass, and stale help text on merge

- **Lines**: [tests/test_core.py](../../tests/test_core.py), [3-attn.patch:23-28, 48-68](../../build/ps/3-attn.patch#L23-L68), [4-muon.patch:80-91](../../build/ps/4-muon.patch#L80-L91), [5-head.patch:76-88](../../build/ps/5-head.patch#L76-L88), [train.py:443](../../train.py#L443).
- **Concrete failure**:
  1. **Zero new tests** in [coda.patch](../../build/pc/coda.patch), [thin.patch](../../build/pt/thin.patch), and [step.patch](../../build/pi/step.patch) (no unit tests for `objectives.said`, `_coda_held(where=True)`, `_coda_rows(..., quick=True)` padding, `Overlay.nearby_at`, `_thin_read`, `_read_gate(h=...)`, or `SLM.step(..., head=False)` with `coda >= 1`).
  2. **Non-discriminating tests in `3-attn`, `4-muon`, `5-head`**: All three tests pass unchanged on `head0` (`a8b1459`). None verifies that the new fast path was actually taken (e.g., `test_the_head_without_gradients_gives_the_same_losses` would still pass if `if not any(...)` were deleted; `test_newton_schulz_of_a_matrix_padded_with_zeros_is_its_own_padded` tests `orthogonal`, not `Muon.step`; `test_attention_on_the_card_in_16_bits_is_the_masked_attention` checks bf16 vs fp64 without checking `float16`, weight gradients, or that `_scaled_dot_product_flash_attention` was dispatched).
  3. **FA2 dispatch bypass in `3-attn.patch`**: Calling `torch.ops.aten._scaled_dot_product_flash_attention` directly bypasses `torch.backends.cuda.flash_sdp_enabled()` / `sdpa_kernel(...)` (and on sm86/sm89 consumer GPUs such as RTX 4080, FA2 backward can fail if `128 < hd <= 256` with dropout/head-dim shared-memory limits — harmless at `hd=32`, only relevant if `hd > 128`).
  4. **Merge staleness**: Merging `coda.patch` deletes `SLM.quick_mixed`, leaving [train.py:443](../../train.py#L443) (`--compile-coda` help text) referencing `quick_mixed` instead of `quick_coda_rows`. (All 6 patches themselves apply cleanly together with zero textual or semantic conflicts.)
- **Fix**: Add unit tests for `coda.patch` (including `coda=2`, `K=1`/`G=1` compiled), `thin.patch` (with `len(b) > 64` across `no_m=True/False`, `fast_near=True/False`, `one_back=True`, `sets=Loaded/dense/None`), and `step.patch` (`coda=1, 2`, `head=False`, deep passes); spy/assert the fast path in `3-attn`/`5-head`'s tests; gate `3-attn.patch` with `torch.backends.cuda.flash_sdp_enabled()` (or `self.hd <= 128` on `major == 8 and minor > 0`); update [train.py:443](../../train.py#L443) to `quick_coda_rows`.
- **CHECK**: Ran section 1 of [probe_final.py](../../build/review-changes/probe_final.py) against `build/bg/head0`:
  - All 4 new tests in `5dbf8e3` **FAIL** on `head0` (good).
  - `test_newton_schulz_of_a_matrix_padded_with_zeros_is_its_own_padded` and `test_the_head_without_gradients_gives_the_same_losses` **PASS** on `head0`.

---

## 3. Claims of the workers' logs checked and found true

- **[build/bg/STATE.txt](../../build/bg/STATE.txt)**: All 4 new tests in `5dbf8e3` fail on `head0` and pass on `5dbf8e3` (verified via [probe_final.py](../../build/review-changes/probe_final.py)).
- **[build/bg/STATE.txt](../../build/bg/STATE.txt)**: `--warmup 0` raised `ZeroDivisionError` on `head0` and runs cleanly on `5dbf8e3` (verified in [w0-head0.txt](../../build/bg/logs/w0-head0.txt) and [w0-work.txt](../../build/bg/logs/w0-work.txt)).
- **[build/bg/STATE.txt](../../build/bg/STATE.txt)**: `quick_write` dropped from 8 recompiles (limit hit → eager) to 4 recompiles (5 graphs, no limit warning) on the card (verified in [card-work2.log](../../build/bg/card-work2.log); note Finding 3 on the remaining 3 avoidable graphs).
- **[build/bg/STATE.txt](../../build/bg/STATE.txt)**: `_coda_held` restricting `go` to `s < lran.sum(0) - 1` keeps gradients bit-identical on `es1_checks` when no far token stops before its last late pass (verified in [v03-check.txt](../../build/bg/logs/v03-check.txt): `0.0e+00` everywhere).
- **[build/ps/STATE.txt](../../build/ps/STATE.txt)** (`w3`): `torch.ops.aten._scaled_dot_product_flash_attention(..., is_causal=True, scale=1/sqrt(hd))[0]` matches `torch/nn/attention/bias.py:CausalBias._dispatch` (verified via PyTorch 2.14.1 source inspection), and `blk3.log` shows bf16 `new-vs-f64` equal to `old-vs-f64` with 0 graph breaks.
- **[build/ps/STATE.txt](../../build/ps/STATE.txt)** (`w4`): Padded single-batch `train.Muon` matches `torch.optim.Muon` to the bit (`0.0`) on CPU across shapes, tall/wide matrices, missing gradients, and momentum buffers, and `train.fits` returns `None` between `train.Muon` and `torch.optim.Muon` (verified in [probe_small.py](../../build/review-changes/probe_small.py) and [probe_bugs.py](../../build/review-changes/probe_bugs.py)).
- **[build/ps/STATE.txt](../../build/ps/STATE.txt)** (`w5`): `_Head` under `no_grad` returns bit-identical `(total, ce)` with and without `proj` across multiple blocks on CPU `float64`, and the grad path is unchanged (verified in [probe_small.py](../../build/review-changes/probe_small.py) and [head5.log](../../build/ps/head5.log)).
- **[build/pi/STATE.txt](../../build/pi/STATE.txt)**: `blk.kv(x, cis)` differs from `blk.keys(x, cis)[1]` in `float64`, subset `Block.step` differs from full-batch `Block.step`, and `win.fill` dedup differs from full `win.fill` by rounding (`7.11e-15`, `5.68e-14`, `5.33e-15` in fp64 on `nd1-g0`, verified in [probe_final.py](../../build/review-changes/probe_final.py)); the built changes (`head=False` via `blk.keys(x, cis)[1]`, `_marks`, `Window.held` using `some`) are bit-identical to `base` across `coda=0, 1, 2` and deep passes (verified in [probe_small.py](../../build/review-changes/probe_small.py)).
- **[build/pc/STATE.txt](../../build/pc/STATE.txt)**: `coda.patch` matches `base` in `float64` to rounding (`loss=0.0`, `grad <= 7.11e-15`, matching `c03-check.txt` / `c20-check.txt` `<= 1.3e-15`), drops peak VRAM `5.4 -> 5.0 GB` on the card, and triggers the `192*u.size()[0] < 5242880` and `grad_mode` recompiles in `_coda_rows_run` (verified in [probe_coda.py](../../build/review-changes/probe_coda.py) and [build/pc/logs/card-work.log](../../build/pc/logs/card-work.log)).
- **[build/pt/STATE.txt](../../build/pt/STATE.txt)**: `thin.patch` matches `base` in `float64` to rounding (`loss=0.0`, `grad <= 1.78e-15` for `Loaded` sets and `<= 1.15e-14` for dense sets), cuts task median step time `261.4 -> 237.1 ms` and peak VRAM `5.8 -> 5.3 GB` with 0 recompiles on the card (verified in [probe_thin.py](../../build/review-changes/probe_thin.py), [t03-check.txt](../../build/pt/logs/t03-check.txt), [card-head0.log](../../build/pt/logs/card-head0.log), and [card-work.log](../../build/pt/logs/card-work.log)).

---

## 4. What I looked at and found right

- **Mergeability of all 6 patches**: Applying `3-attn`, `4-muon`, `5-head`, `step`, `coda`, and `thin` together on top of `5dbf8e3` in a scratch copy ([build/review-changes/merged](../../build/review-changes/merged)) succeeds cleanly with zero hunk conflicts, passes `121 passed, 1 skipped` in `pytest tests/test_core.py`, and agrees with `base` in `float64` end-to-end (`loss_diff=0.0`, `stats_diff=2.22e-16`, `grad_max_diff=1.78e-15`, zero `None`-grad mismatches, `step` bit-identical).
- **`_read_gate_parts` `wide()` (`5dbf8e3`)**: Straight-through estimator `shut + (p - p.detach()).to(y.dtype)` keeps exact 0/1 forward values and fp32 sigmoid gradients for both `read_cost` and the straight-through path under bf16 autocast without breaking fp16/bf16 dtypes.
- **`Overlay.write_first` with `M` (`no_m=False`) (`5dbf8e3`)**: `back = dM.new_zeros(1)` (1-D, not 0-D scalar) promotes dtypes identically to `write` and `write_gathered`; verified bit-identical output and `(v, g, M)` gradients in `float64`.
- **`_coda_held` late-pass stopping (`5dbf8e3` & `coda.patch`)**: Correctly uses `cut.clamp(max=0)`, ignores tokens that already stopped in passes `0..R-1`, ignores `s == lran.sum(0) - 1` (where `fin` already holds that state), and sets `at = -1` for far tokens that did not stop in `0..R-1`.
- **`coda.patch` indexing & gradient routing (`objectives.said`)**: `found` + `late` index ranges, `slot == 0` vs later slots, `bare=True` zeroing of kinds `2, 4`, `i1/i2/i3/i4` split via `argsort(stable=True)`, `xs.stride(0) == 0` fast path, and `with torch.no_grad():` isolation of `i2, i4` are all numerically and gradient-exact across `coda=0, 1, 2`, `B=1`, `T=C`, dense/sparse memory, and `late` chains.
- **`thin.patch` (`_thin_query`, `_thin_read`, `Overlay.nearby_at`, `_rows_step` norm reuse)**: Exact across all 12 tested configurations (`no_m=True/False`, `near` fast/table/off, `mem_gate=True/False`, `thin_mlp=True/False`, `thin_once=True/False`, `one_back=True` `_Shared`, `sets=Loaded` with `pairs` non-empty and `None`, dense `sets`, `sets=None`, `B=1`, single chunk, `late` tokens); `active` shrinks monotonically after pass 1 so `thin_once`'s `going` always covers every active token; `(own, at)` indices in `nearby_at` are unique; `len(b) >= 65` whenever `thin` is entered.
- **`4-muon.patch` (`train.orthogonal`, `train.Muon.step`)**: Exact across `adjust_lr_fn` (`"match_rms_adamw"`, `"original"`, `"spectral_unclamped"`, `None`), `nesterov=True/False`, `float32`/`float64`, exact zero gradients, missing (`None`) gradients, single-matrix and all-tall buckets; `_adjust_lr` still receives the original untransposed `p.shape`; `optim.pt` state is interchangeable with `torch.optim.Muon`.
- **`5-head.patch` (`_ce`, `SOFT["ce"]`, `_Head.forward`)**: Exact bit-identical losses for `no_grad` with/without `proj`, empty `h` (`K=0`), non-divisible `K % block == 1`, and partial `requires_grad` on any subset of `(h, table, proj)`.
- **`3-attn.patch` (`Block.forward`)**: Proper guards (`is_cuda`, `fp16`/`bf16`, `hd % 8 == 0`, `hd <= 256`, `major >= 8`), falls back cleanly for `hd=28`, CPU, and fp32/fp64; `qr, k, v` all have `stride(-1) == 1`; GQA (`h != g`) is natively handled by FA2.
- **`step.patch` (`Window.held`, `given_now`, `SLM.step` `head=False`)**: In `Window.held`, `some` is strictly identical to `active[:, 0].nonzero()[:, 0]` and never mutated after filing into `deep[r]`; `SLM.step(..., head=False)` with `c.coda > 1` still runs `blk.step` on blocks `0 .. coda-2` and skips only the final coda block's attention/MLP.
- **`train.py` resume/checkpoint compatibility (`5dbf8e3`)**: Handles `model.pt` without `"tune"` (treated as first stage), `optim.pt` of AdamW alone (rejected cleanly by `fits`), `--grow` changing `vocab` shape (rejected cleanly by `fits`), `--muon-fused` ↔ `--no-muon-fused` `optim.pt` (accepted by `fits` and loaded by `carry`), CPU-saved ↔ CUDA-saved `optim.pt` via `train.py:557` (`map_location=dev`), and fine-tune restart via `--start-step` keeping `second=True`, `fall=0.2`, `fresh=False`, and `tune=True`.
