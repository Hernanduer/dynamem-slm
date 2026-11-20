# Faster training and scoring with nothing changed: Gemini Neon (XHigh), 19 November 2026

Asked for by the user on 19 November ("go ahead and spawn a Gemini neon to look for as many non-changing improvements as
it can find for the model, focusing on training and scoring speed", D117) and run by the main session with
`agy --model gemini-4-neon-xhigh --mode plan --sandbox` on the brief `2026-11-19-speed-brief.md`, read-only, without the
GPU, from 20:39 to 21:14 local. The text below is Gemini's, unchanged but for links made relative and one space put into a code span
(`GEN[name] (s.w)`) that the documentation check read as a link. Its prototypes and
checks are in `build/review-speed/` (not tracked). Its timings were made on the CPU beside a training of ours, and its
savings on the card are ESTIMATES: nothing here has been timed on the GPU yet. Each item is a candidate to build in a
frozen copy, check in 64 bits against the tree and time on a free card before it is adopted. What was checked, built and
measured from each item is in the project records (the notes tagged `speed`) and in `docs/RESULTS.md`.

---

## Gemini's text

### Review: Faster Training and Scoring with Nothing Changed (19 November 2026)

All checks and timings below were run read-only on the CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python -B ...`; scratch prototypes and proofs in `build/review-speed/`). Because the host is shared with active training, every CPU timing is the least of 3–5 laps. Every E0/E1 rewrite was proved equal in 64 bits on the CPU against the tree (loss, stats, and every parameter gradient, or outputs, `dM`, `kv`, `passes`, `said`, `aimed`).

Against the **59.0 min** `exp-mxh-sf` test-run baseline (**43.2 min** Stage 1 [~35.0 min steps: ~23.5 min task + ~11.5 min story; ~8.2 min start, compile, 12 evals, shared-card jitter] + **8.4 min** Stage 2 [~7.4 min steps: ~5.0 min task + ~2.4 min story; ~1.0 min restart, compile, 3 evals] + **7.3 min** scoring [`evaluate.py` × 3 = 5.2 min, `unseen.py` = 2.0 min, `reach.py` = 0.1 min]), the E0/E1 findings below save roughly **26–32 minutes per run** (**~59 min -> ~27–33 min**, ~2× faster overall; training ~51.6 -> ~25–30 min, scoring ~7.3 -> ~1.8–2.4 min) while reducing peak GPU VRAM by **~0.7–1.5 GB** and host RAM by **~250–800 MB**.

---

## 1. Summary Table (Ordered by Wall Time Saved in One 59-Minute Test Run)

### E0 and E1 (Identical Output / Equal to Rounding)

| # | Name | Where (`file:function`, lines) | Mark | Wall time saved (59-min run) | Memory cost / saving | Confidence |
| --- | --- | --- | --- | --- | --- | --- |
| **T1** | Sparse active-token passes for `r = 1..max_loops-1` (`rest=True` story batches + hybrid row-split on `p_seq < 1` task batches) | [model.py](../../slm/model.py#L1218-L1280) `SLM.forward` | **E1** | **~10.0–11.0 min** (est. GPU from CPU-measured **3.20×** on 24×1024 story fwd & 6/6 full story batches running 7/8 dense passes for ≤109/24,576 toks; +hybrid row-split on Stage 2) | **−1.2 to −1.8 GB** VRAM on story batches | **High** |
| **T3** | `SLM.beyond` (runs on **100% of Stage-1 `--flex`** and Stage-2 task batches): unique-token KV-only `wins`, scatter-gather `nearby_rows`, pre-filtered `loaded_rows`, compiled pass | [model.py](../../slm/model.py#L786-L828) `Loaded.loaded_rows`, `nearby_rows_dense`; [L1365-L1448](../../slm/model.py#L1365-L1448) `SLM.beyond`, `compile_conv` | **E1** | **~3.4–5.0 min** (est. GPU: Stage 1 `--flex` 6k steps + Stage 2 1k steps; CPU-measured **7–22×** on `wins`, **16–19×** on `nearby_rows`; Opus measured 74 ms remaining in Stage 2 `beyond`) | **−0.25 to −0.35 GB** peak VRAM | **Med–High** |
| **T11** | In-run evals (`teacher_forced_multi`: merge `normal`+`chains`+`one_loop`, share prelude/pass-0/sets, skip `mem` on `no_overlay`, +T1) + single-process Stage 1→2 + drop unused startup eval sets | [train.py](../../train.py#L312-L358), [L424-L449](../../train.py#L424-L449); [evaluate.py](../../evaluate.py#L33-L70) | **E0/E1** | **~3.0–3.7 min** (CPU-measured **2.04×** on 5 eval calls, **3.20×** on stories -> ~2.3–2.8 min across 15 evals; +0.7–0.9 min single-process Stage 2 & startup) | **−250 MB** host RAM (no unused `held_long` forked to 4 workers) | **High** |
| **T2** | Coalesced single sort-based `embedding_bag` backward (`_BagAnchor`/`_BagRead`) for `seen` & `sets.compact` + skip chunk-0 zero `seen` & `write_set` recall | [model.py](../../slm/model.py#L489-L516), [L778-L794](../../slm/model.py#L778-L794), [L982-L985](../../slm/model.py#L982-L985), [L1236-L1257](../../slm/model.py#L1236-L1257), [L1376-L1392](../../slm/model.py#L1376-L1392) | **E1** | **~2.4–2.8 min** (est. GPU directly from Opus profile: `ViewBackward0` 31.2 ms + `FillFunctor` 9.1 ms in Stage 2; ~18–22 ms in Stage 1 `--flex`) | **−0.20 to −0.35 GB** peak VRAM | **High** |
| **T5** | Sparse `reread`/`repoint` + per-step cached `read_table`/`vectors` + skip dead `table()`, story `place`/`keys`/`feeds`/`explore_halt`/`slot>=1`/rest padding, task `calm_cost`, `searchsorted` sync & 132 MB `hs` double-copy | [model.py](../../slm/model.py#L912-L947), [L1035-L1280](../../slm/model.py#L1035-L1280), [L1562-L1643](../../slm/model.py#L1562-L1643); [train.py](../../train.py#L389-L391) | **E0** | **~2.1–2.7 min** (est. GPU from Opus profile: `R.feed` 3.1 + `GatherBwd` 1.9 + `EmbBwd` ~1.5 + `MulBwd` ~2.5 + `IndexSelectBwd` 2.6 + `cat` 1.8 + 5× `word_in`/`table` + dead `calm_cost`) | **−0.25 to −0.35 GB** peak VRAM | **High** |
| **S2** | `SLM.step` & `harness.run` exact rewrites (cached `feeds`, active-only `norm`/`halt`/`reread`/`repoint` + shared `says`, 1 `few` sync, generating-only `head`, `Block.kv` + slot D copy, growable `rope`/`stop_cut`, skip `mem` on `no_overlay`, `fast_crowd` in `consolidate`, lazy KV for `r>=5`) | [model.py](../../slm/model.py#L146-L182), [L1026-L1168](../../slm/model.py#L1026-L1168), [L1689-L1848](../../slm/model.py#L1689-L1848); [harness.py](../../slm/harness.py#L242-L287) | **E0/E1** | **~1.7–2.2 min** (CPU-measured **1.35×** `cl` / **1.54×** `cl,no_ov` at B=16; **2.74×** filing & **4.5×** head at B=256; est. ~1.8–2.3× on GPU across 3 `evaluate.py` calls) | **−536 MB** peak RAM/VRAM in `consolidate` (`B=256`); **+16 KB** `rope` table | **High** |
| **S1** | Fix `unseen.py`: drop unused 8-pass `forced` pass & full logits in `hops.score`, build all 4 ways once, run on GPU (or overlap on CPU) | [unseen.py](../../runs/diag/unseen.py#L32-L69); [hops.py](../../hops.py#L46-L68); [size-four.sh](../../runs/diag/size-four.sh#L33) | **E0/E1** | **~1.9–2.0 min** (CPU-measured **2.64×** without T1, ~8× with T1 -> 15 s CPU overlapped = **0 s** wall, or **~2 s** on GPU vs 120 s today) | **−280 MB** RAM/VRAM | **High** |
| **S3** | Skip non-diverged conversations in `cl, files kept` (~78% identical!) + `teacher_forced_multi` in `evaluate.py` + share `write_sets` (0 on `no_overlay`) | [evaluate.py](../../evaluate.py#L33-L70), [L134-L220](../../evaluate.py#L134-L220) | **E0/E1** | **~1.3–1.6 min** (CPU-measured **2.13×** `cl, files kept` at n=16, **~4×** at B=256 since 25/32 convs never diverge; **1.53×** 4 TF cols; combined with S2 saves ~3.0–3.5 min of 5.2 min) | Neutral (or −RAM for smaller `B` in `carry=True`) | **High** |
| **T4** | `Overlay.inside`/`nearby`: symmetric half in `inside`, reuse `both` on pass `r=0`, reuse `write`'s `back` in `inside`, drop `.abs()`/`zeros_like(v)` + fused Triton `overlap` kernel | [model.py](../../slm/model.py#L295-L363), [L583-L617](../../slm/model.py#L583-L617), [L679-L686](../../slm/model.py#L679-L686), [L730-L754](../../slm/model.py#L730-L754), [L1236-L1257](../../slm/model.py#L1236-L1257) | **E1** | **~1.1–1.5 min** (est. GPU from Opus profile: Stage 2 `R.near` 64.7 ms host + 6.2 ms GPU + `_PairsBwd` 16.6 ms host + 5.3 ms GPU; **~5–7 min** in a full 36k run) | **−0.15 to −0.35 GB** peak VRAM | **High** (PyTorch), **Med** (Triton) |
| **T8** | `Block.keys` (`qk_norm`) single `F.rms_norm` + compile `self.pre` & `write_set` trunk + `dynamic=True` on `think` + remove `pin_memory()` on tiny index tensors | [model.py](../../slm/model.py#L207-L249), [L808](../../slm/model.py#L808), [L953-L1003](../../slm/model.py#L953-L1003), [L1429-L1448](../../slm/model.py#L1429-L1448) | **E1** | **~0.8–1.5 min** (est. GPU: `qk_norm` cost 6% + 0.5–0.9 GB; `R.prelude` 4.4 GPU / 11.5 CPU ms + `R.sets` 4.2 GPU / 22.4 CPU ms uncompiled; 4-shape `think` recompile ~15–35 s) | **−0.10 to −0.25 GB** peak VRAM | **Medium** |
| **T7** | `_Head`/`_soft`: fuse `cb` into `_soft`, pre-cast `low`/`lowp` once, tune `block` (`2048`/`4096`) for 64 MB L2, skip `cb == 0` `late` rows | [model.py](../../slm/model.py#L365-L420), [L1587-L1600](../../slm/model.py#L1587-L1600) | **E1** | **~0.7–1.2 min** (est. GPU: `_Head` is 39 ms/step; `block=8192` is 145 MB > 64 MB L2 vs 36 MB at `block=2048`, plus −72 `cb*`/cast kernels/step) | **−109 MB** VRAM (4k vocab), **−208 MB** (8k vocab) | **Medium** |
| **T6** | `slm/swap.py` sparse `thoughts` & skip empty `thoughts`/`sheets` + `Plan.rows` `a == 1` fast path + `train.py` `far_lut` & drop redundant `.long()` | [swap.py](../../slm/swap.py#L69-L131); [train.py](../../train.py#L375-L402) | **E0** | **~0.5–1.1 min** (CPU-measured **6.7×** `5.24 -> 0.78 ms`; est. GPU 2–5 ms/step from removing 1.18M-way `atomicMin` collisions on column `W`) | **−20 to −40 MB** VRAM | **Medium** |
| **S4** | Single-process scoring driver + overlapped CPU conv gen (or test-set disk cache) + `reach.py` `spoken` logits + `exp-one7.sh` guard & poll interval | [size-four.sh](../../runs/diag/size-four.sh#L19-L35); [exp-one7.sh](../../runs/diag/exp-one7.sh#L44-L46); [reach.py](../../runs/diag/reach.py#L50-L51) | **E0** | **~0.3–0.5 min** (4× startup/CUDA/model load ~10 s + overlapped `fixed_convs` ~10 s + `optim.pt` guard 3 s + `sleep` 20→2 s) | **−280 MB** RAM/VRAM in `reach.py` | **High** |
| **T10** | Rewrite `Vocab.enc` (prebuilt mixed-case LUT + `[A-Za-z]+` regex) + move CPU batch scans (`chunks_used`, `pointed`, `loads`, `afar`, `thought_idx`) into workers | [tok.py](../../slm/tok.py#L37-L65); [data.py](../../slm/data.py#L35-L114); [train.py](../../train.py#L369-L374) | **E0** | **~0.2–0.4 min** on home (CPU-measured **2.25×** `enc`, **+66%** Stage-2 gen `125k -> 207k tok/s`/worker, **+73%** stories `960k -> 1,656k`, −1 ms/step main-thread; prevents Colab starvation) | Neutral (enables E2-1 **−550 MB** host RAM) | **High** |
| **T9** | Fuse `mem.o` (`Linear(64, 168)`) across `dM + sets + near` in `forward`, `beyond`, `step` | [model.py](../../slm/model.py#L1253-L1257), [L1390-L1394](../../slm/model.py#L1390-L1394), [L1777-L1800](../../slm/model.py#L1777-L1800) | **E1** | **~0.2–0.4 min** (est. GPU: removes 16 `(24576, 64)@(64, 168)` matmuls/step in Stage 2) | **−132 MB** VRAM in Stage 2 | **High** |

### E2 (Same Distribution, Different Random Draws — Listed Apart)

| # | Name | Where (`file:function`, lines) | Mark | Effect | Memory cost / saving | Confidence |
| --- | --- | --- | --- | --- | --- | --- |
| **E2-1** | Use `--workers 2` (instead of `4`) once `FastVocab.enc` (T10) is in | [train.py](../../train.py#L150) | **E2** | **~0.1 min** startup + less CPU contention on host-bound Stage 2; 2 workers produce ~415k Stage-2 tok/s (>290k Colab, >140k home) | **−550 MB** host RAM (cuts OOM-guard restarts on 15 GB host) | **High** |
| **E2-2** | Skip `torch.rand(tid.shape)` for `calm` on task batches when `--explore` only gates `story` (shifts `explore` RNG unless kept) | [train.py](../../train.py#L389) | **E2** | Minor (~0.1 min); note T5 gets the `calm_cost` skip as **E0** by leaving `calm=None` via CPU check while keeping RNG | **−0.1 MB** | **High** |

*(Note: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in `exp-one7.sh` lets `train.py:414` drop `torch.cuda.empty_cache()` every 100 steps cleanly as **E0**, saving ~1–2 s and avoiding post-empty_cache `cudaMalloc` stalls.)*

---

## 2. Training Findings in Full

### T1. Sparse Active-Token Passes for `r = 1..max_loops-1` (`rest=True` Stories & Hybrid Row-Split on `p_seq < 1` Tasks) — **E1**

**What is wasted & evidence.**
On `exp-mxh-sf` (end of Stage 1) and `exp-mxh-sf-g0` (end of Stage 2), we measured active tokens across 6 full `24 × 1024 = 24,576`-token story batches (`build/review-speed/probe5_unseen_and_batches.py`, `rest=True`):

```
exp-mxh-sf    batch 0: passes_run=7/8  active=[24569,  70, 35, 27, 16, 4, 3, 0]
exp-mxh-sf    batch 1: passes_run=7/8  active=[24572,  67, 32, 26, 15, 5, 1, 0]
exp-mxh-sf    batch 2: passes_run=7/8  active=[24576, 109, 49, 29, 22, 5, 3, 0]
exp-mxh-sf-g0 batch 0: passes_run=7/8  active=[24569,  43, 26, 17,  3, 2, 1, 0]
exp-mxh-sf-g0 batch 1: passes_run=7/8  active=[24572,  32, 21, 16,  5, 3, 2, 0]
exp-mxh-sf-g0 batch 2: passes_run=7/8  active=[24576,  55, 37, 20,  7, 3, 1, 0]
```

Every single story batch (50% of all 14,000 steps!) runs **7 full dense passes** over all 24,576 tokens even though passes `1..6` have only **92–217 active token-passes total out of 147,456** (**0.06%–0.15%**, a **680×–1,600×** waste!). In `exp-mxh-sf.log`, story `halt` drops below 0.015 by step 600, so >92% of Stage 1 and 100% of Stage 2 pay this tax.

On a full `24 × 1024` Stage-2 task batch (`p_seq = 0.5, p_think = 0.25`), the ~14 exploring rows stay 100% active while the ~10 non-exploring rows drop to `25.5% -> 10.0% -> 5.8% -> 4.6% -> 4.1% -> 3.8% -> 3.8%` active tokens across passes `1..7` — yet `SLM.forward` (`L1218-L1280`) runs all 24 rows densely through `think`, `topk(33)`, `mem.read`, `nearby`, `sets.loaded`, `norm`, and `halt`.

**Change.**
For `1 <= r < D` when `not (explore is not None and explore.all())` (i.e. `rest=True`, `p_seq < 1`, or scoring):
1. Compute `row_counts = active.sum(1)` (1 small sync; note `rest=True` and scoring already sync on `active.any()` every pass!). Split rows into `dense_mask = row_counts > int(T * 0.5)` and `sparse_mask = (~dense_mask) & (row_counts > 0)`.
2. **Dense rows** (`db = dense_mask.nonzero()[:, 0]`, empty on all story batches and scoring!): run compiled `think`, `mem.read`, `sets.loaded`, `nearby` ONLY on `db` rows, and write back with `x = x.index_copy(0, db, xd_new)`.
3. **Sparse rows** (`sb, st = (active & sparse_mask[:, None]).nonzero(as_tuple=True)`, `K` tokens): run the exact same per-token computation `SLM.beyond` uses, with `lift = self.passes[r]`:
   - Collect unique window positions `(ub, ut)` across `(sb, at)` (`at = base..min(T-1, base+2C-1)`), compute KV-only `wins` via `Block.kv` (`T3a`) on those unique tokens alone.
   - Run `self.loop` blocks, `self.mem.query`, `self.mem.pick`, `Loaded.loaded_rows`, and `nearby_rows_scatter` (`T3b`) on the `K` tokens alone; update `x = x.index_put((sb, st), (ys + got_s).to(x.dtype))`.
   - For `rest=True` story batches (where `dense_mask` is empty from `r = 1` on): even better, keep `h_k, stop_k, on_k` in sparse records (like `late`) or scatter into `h, stop` without running `norm`/`halt` on inactive rows, and compile the sparse pass alongside `beyond` (`T3d`).

*(Prototype code is complete in `build/review-speed/verify_training_64bit.py:test_T1_sparse_r_ge_1` and `verify_shared_tf_and_story24.py:story_sparse`.)*

**Why unchanged.**
Inactive tokens (`~active`) have `on = False`, so `SLM.think` and `L1258` leave their `x` frozen. Each active token `(sb, st)` attends only to tokens in its own row's 2-chunk window `[base..st]` (where inactive tokens show `x + passes[r]` and active tokens show their updated `y`, substituted via `win.index_put((wi, ww), ...)`), and reads only its own chunk's `seen`, `sets`, and `near`. Because `explore => active` for all `r < D`, inactive tokens always have `ran[r] == False` and `explore == False`.

**Check (executed on CPU).**
- 64-bit (`build/review-speed/verify_training_64bit.py`, model with `qk_norm`, `id_dim`, `near`, `fast_near`, `sets`, `slots=2`, `point`, `cap=12`, `calm_cost=0.02`, `regret=4.0`):
  - Story (`rest=True, near=True`): `loss_diff=0.00e+00`, `stat_diff=0.00e+00`, max grad rel `6.17e-16`.
  - Task hybrid (`p_seq=0.5, near=True`): `loss_diff=0.00e+00`, `stat_diff=0.00e+00`, max grad rel `1.22e-15`.
- Real 1M model (`exp-mxh-sf-g0`, CPU, 24×1024 story batch running 7/8 passes): `ref=7.17s -> sparse=2.24s` (**3.20× faster**), fp32 `max_diff=1.97e-06`, passes `24610 == 24610`.
- **GPU lap**: `build/review-perf/stepbench.py` on `exp-mxh-sf-g0` (both `near=False` Stage-1 story batches and `near=True, p_seq=0.5` Stage-2 task+story batches), plus a 200-step `train.py` run verifying identical loss curve and tok/s.

---

### T2. Coalesced Single-Backward `embedding_bag` (`_BagAnchor`/`_BagRead`) + Skip Chunk-0 Zero `seen` & `write_set` Recall — **E1**

**What is wasted & evidence.**
In `SLM.forward` (`L1246-L1257`) and `SLM.beyond` (`L1376, L1390`), `seen` (`(B, n, 4096, 64)` = **201.3 MB** fp32) is read by **8** passes of `forward` + **1** `inside` `back` + **3–6** passes of Stage-1 `--flex` `beyond` (or **9–17** passes of Stage-2 `beyond`) = **12–26 separate `F.embedding_bag` calls** on the same 201 MB tensor. In backward, each call zero-fills a fresh 201 MB gradient (`FillFunctor`: **9.1 ms** in `prof-trained-stage2-task.log`) and adds it via `ViewBackward0` (**31.2 ms** in `prof-trained-stage2-task.log`, **10.9 ms** in Stage 1 before `--flex` — **~40.3 ms/step = 16.2% of Stage-2 GPU time!**). The same pattern hits `sets.compact` (`L781, L792`).

Additionally:
- `seen[:, 0]` is **identically zero** (`L1239` appends `q.new_zeros(...)` before chunk 0 is written!) — 25% of `seen` at `T=512`, 12.5% at `T=1024`, 11.7% average across `lens` — read on every pass only to return zeros.
- In `SLM.write_set` (`L982-L984`), on chunk `s = 0` of sweep 0 (`80%` of all loaded sheets have `n = 1` chunk!), `dM` is all zeros, yet `consolidate` runs `self.recall(z, dM)` forward and allocates a dense `(L, 4096, 64)` backward gradient just to compute `v - 0`.

Why Opus's C9 (`_ReadAll`) was slower: it materialized a `(24576, 32, 64)` = 201 MB tensor per pass and used atomic `index_add_` (serialized on the key unit hit by 56% of tokens). Using PyTorch's own sort-based `aten._embedding_bag_dense_backward` **once** avoids BOTH atomic contention AND the 201 MB intermediate!

**Change.**
1. Add `_BagAnchor` and `_BagRead` (`build/review-speed/verify_training_64bit.py:114-154`):
   ```python
   class _BagAnchor(torch.autograd.Function):
       @staticmethod
       def forward(ctx, table, bucket):
           ctx.bucket, ctx.shape = bucket, table.shape
           return table.detach().view_as(table), table.new_zeros(())
       @staticmethod
       @torch.autograd.function.once_differentiable
       def backward(ctx, _, __):
           bucket = ctx.bucket
           if not bucket:
               return torch.zeros(ctx.shape, dtype=_.dtype, device=_.device), None
           rows, vals, grads = (torch.cat([b[i] for b in bucket], 0) for i in range(3))
           bucket.clear()
           M, A = rows.shape
           offset2bag = torch.arange(M, device=rows.device).repeat_interleave(A)
           bag_size = torch.full((M,), A, dtype=torch.long, device=rows.device)
           gw = torch.ops.aten._embedding_bag_dense_backward(
               grads.contiguous(), rows.reshape(-1), offset2bag, bag_size,
               torch.empty(0, dtype=torch.long, device=rows.device),
               math.prod(ctx.shape[:-1]), False, 0, vals.reshape(-1).to(grads.dtype), -1)
           return gw.view(ctx.shape), None

   class _BagRead(torch.autograd.Function):
       @staticmethod
       def forward(ctx, rows, val, table_flat, token, bucket):
           out = F.embedding_bag(rows, table_flat, per_sample_weights=val.to(table_flat.dtype), mode="sum")
           ctx.save_for_backward(rows, val, table_flat)
           ctx.bucket = bucket
           return out
       @staticmethod
       @torch.autograd.function.once_differentiable
       def backward(ctx, grad_out):
           rows, val, table_flat = ctx.saved_tensors
           M, A, g = *rows.shape, grad_out.to(table_flat.dtype).contiguous()
           gv = None
           if ctx.needs_input_grad[1]:
               offsets = torch.arange(0, M * A, A, device=rows.device)
               offset2bag = torch.arange(M, device=rows.device).repeat_interleave(A)
               gv = torch.ops.aten._embedding_bag_per_sample_weights_backward(
                   g, table_flat, rows.reshape(-1), offsets, offset2bag, 0, -1).view(M, A).to(val.dtype)
           ctx.bucket.append((rows, val, g))
           return None, gv, None, grad_out.new_zeros(()), None
   ```
   Because every `_BagRead` consumes the 0-d `token` from `_BagAnchor` and returns a 0-d zero grad to `token`, autograd guarantees `_BagAnchor.backward` runs **strictly after all readers** (`forward` passes `0..7`, `inside`, and `beyond` passes `8..23`), coalescing all 12–26 weight gradients into **one** sort-based `embedding_bag` backward (and holding only `(24576, 64)` = 6 MB `grad_out` per pass instead of two 201 MB buffers!).
2. Anchor `seen[:, 1:]` (skip chunk 0, pad chunk 0 read output with zeros) and `sets.compact`.
3. In `SLM.write_set` (`L983-L984`): on `s == 0` of sweep 0 with `not self.mem.slow`, skip `self.recall(z, dM)` (`err = v` directly).

**Why unchanged.**
Linearity of `embedding_bag` backward: $\sum_r \nabla_W L_r = \text{dense\_backward}(\text{cat}_r \text{rows}_r, \text{cat}_r \text{val}_r, \text{cat}_r g_r)$. Chunk 0 of `seen` and sweep-0 chunk-0 of `write_set` are identically zero.

**Check (executed on CPU).**
- Standalone 5-fwd + 4-beyond test (`verify_training_64bit.py`): `loss_diff=0.00e+00`, `grad_seen=1.78e-15`, `grad_val=0.00e+00`.
- Full `SLM.loss` with `sets`, `near`, `beyond` (`verify_training_part2.py`): `loss_diff=3.55e-15`, max grad rel `3.18e-15`.
- **GPU lap**: `prof.py` & `stepbench.py` on Stage-1 `--flex` and Stage-2 task batches; verify `ViewBackward0` drops from ~31 ms to ~0 ms and peak VRAM drops ~0.2–0.3 GB.

---

### T3. Fix `SLM.beyond` (Active on 100% of Stage-1 `--flex` & Stage-2 Task Batches) — **E1**

**What is wasted & evidence.**
With `--flex` (19 Nov), we measured (`probe1_startup_and_data.py`) that **`SLM.beyond` now runs on 8/8 (100%) of Stage-1 task batches** (`K = 5..11` tokens, `3..6` extra passes, unique window tokens `985..2,154` of `24,576` = **4.0%–8.8%**) in addition to **100% of Stage-2 task batches** (`K = 16..34`, `9..17` extra passes, unique window tokens `2,934..6,135` = **12%–25%**). Four exact wastes sit inside `SLM.beyond`:
1. **`wins` (`L1372`)**: `blk.keys(x + lift, cis)[1].transpose(1, 2)[b[:, None], at]` projects **all 24,576 tokens × 2 blocks × all 6 Q + 2 KV heads** (plus `qk_norm` & RoPE on 8 heads) just to slice out 4%–25% of tokens and discard all 6 Q heads! Saves two full-sequence `Block.keys` graphs in VRAM (~150 MB). CPU microbenchmark (`exp-mxh-sf-g0`, 3,500 unique tokens): `108–147 ms -> 6–21 ms` (**7×–22× faster**).
2. **`nearby_rows_dense` (`L813-L828`)**: allocates `hit = (idx[:, :, None, None] == widx[:, None]).to(v.dtype)` of shape `(K, 32, 128, 32)` = **16.8 MB/pass** (250 MB across 15 passes!) and re-gathers `widx, wval, weigh, err` every pass. Scattering `qv` into `(K, 4096)` (0.5 MB) and gathering `widx` (32× fewer ops & 32× less VRAM, pre-sliced once before the loop!) measured **15.6×–19.2× faster** on CPU (`32.9–50.6 ms -> 1.8–3.3 ms` for 15 passes, `fp32 diff = 0.00e+00`).
3. **`Loaded.loaded_rows` (`L786-L794`)**: runs `K × L` (~900) `embedding_bag` calls every pass even when `match` is all-False (~95% of passes) and recomputes `match` every pass.
4. **Uncompiled eager loop (`L1381-L1410`)**: 2,482 forward kernel launches and **97.4 ms host time** in Stage 2 (`prof-trained-stage2-task-host.log`; Opus ablation: **74 ms** even without `near`).

**Change.**
1. Add `Block.kv(self, x, cis)` projecting only `self.qkv.weight[self.h * self.hd:]` and applying `qk_norm`/`RoPE` only to the `g = 2` key heads. In `SLM.beyond` (`L1372`), replace full-batch `wins` with:
   ```python
   uniq, inv = torch.unique((b[:, None] * T + at).reshape(-1), return_inverse=True)
   x_u, cis_u = x[uniq // T, uniq % T] + lift, cis[uniq % T]
   wins = [blk.kv(x_u[None], cis_u)[0].transpose(0, 1)[inv].view(K, 2 * C, blk.g, 2 * blk.hd) for blk in self.loop]
   ```
2. Before `for r in range(start, last + 1)`, pre-slice `widx_k, wval_k = near[3][0][own], near[3][1][own]`, `weigh_k = near[1][own, t % C]`, `err_k = near[2][own]`. Replace `nearby_rows_dense` with:
   ```python
   def nearby_rows_scatter(mem, z, weigh_k, err_k, widx_k, wval_k):
       idx, val = z
       K, C, A = widx_k.shape
       with torch.autocast("cuda", enabled=False):
           v = wide(val)
           dense = v.new_zeros(K, len(mem.R)).scatter(1, idx, v)
           both = (dense.gather(1, widx_k.flatten(1)).view(K, C, A) * wide(wval_k).to(v.dtype)).sum(-1)
           return ((both * weigh_k)[:, None] @ err_k)[:, 0]
   ```
   (Note: `scatter` is safe and differentiable because `topk` indices `idx` are strictly distinct per token.)
3. Before `for r`, precompute `mk, ml = ((sets.lb[None] == b[:, None]) & (sets.chunk[None] == (t // C)[:, None]) & ((t % C)[:, None] >= (sets.lat % C)[None])).nonzero(as_tuple=True)`. Inside the loop, if `len(mk) == 0`, skip `loaded_rows` completely; else run `embedding_bag` only on `(mk, ml)` pairs (`index_add` into `(K, dv)`).
4. Extract the `forced=True` body of `L1382-L1408` (with `reread`/`_aim_rows` given tensors pre-sliced to `(S, K, ...)`) into `SLM._beyond_step` and compile in `compile_conv`: `self.quick_far = torch.compile(self._beyond_step, dynamic=True)`. With (1)–(3) and `_BagRead` (`T2`), the body has zero data-dependent control flow and zero GPU syncs; one compiled graph serves all `K` and both Stage 1 `--flex` and Stage 2.

**Why unchanged.**
`Block.kv` computes the exact K/V rows of `Block.keys`; `uniq/inv` gathers the identical window vectors; `scatter`+`gather` computes the exact inner product $\sum_a \sum_b \mathbf{1}[q_a = w_b] v_a w_b$; `mk, ml` selects the exact `match == True` pairs; `torch.compile` fuses the same ops.

**Check (executed on CPU).**
- 64-bit (`verify_training_64bit.py:test_T3_beyond_components`): `loss_diff=0.00e+00`, `stat_diff=0.00e+00`, max grad rel `1.22e-15`.
- Compile check on GPU: compare `self._beyond_step` eager vs `torch.compile(dynamic=True)` in fp32 (and `test_the_passes_past_max_loops_are_the_same_run_for_a_few_tokens_or_for_all`).
- **GPU lap**: `stepbench.py` on Stage-1 `--flex` batches (`far` present) and Stage-2 task batches; verify host launches drop from ~15,300 to ~7,500 and `beyond` tax drops from ~74–85 ms to ~10–15 ms.

---

### T4. `Overlay.inside`/`nearby` Exact Rewrites + Fused Triton `overlap` Kernel — **E1**

**What is wasted & evidence.**
In Stage 2 (`prof-trained-stage2-task-host.log`), `R.near` costs **64.7 ms host + 6.2 ms GPU** and `_PairsBackward` **16.6 ms host + 5.3 ms GPU** (~93 ms wall!), driven by 9 `.tolist()` CPU-GPU syncs (`_Pairs.blocks` `L321`) and 1,121 kernel launches per step. Four pure-PyTorch wastes exist even before Triton:
1. **`Overlay.inside` (`L610`)** computes `both = overlap(..., at=None)` over all $C^2$ pairs even though `both` is symmetric ($k_s \cdot k_j = k_j \cdot k_s$), doing **2×** the `_Pairs` work; and `L614` calls `both.abs()` on already non-negative `both` (`val >= 0`).
2. **Pass `r = 0` `Overlay.nearby` (`L1257`)** calls `_Pairs` + GPU sync to compute $z_0[c, t] \cdot k_z[c, s]$ for $s < t$, even though $k_z = \text{fold}(\text{\_shift}(z_0))$ implies $z_0[c, t] \equiv k_z[c, t+1]$ for all $0 \le t \le C-2$! Thus `both[c, t+1, :t]` from `inside` **already holds 127/128 (99.2%) of pass-0's overlaps**!
3. **`SLM.forward` (`L1248`)** calls `self.mem.recall(kz, seen)` over all 24,576 tokens (plus a 201 MB backward!) right after `Overlay.write` (`L750`) **already computed** `recall(kz[:, s], dM)` chunk by chunk! (And `Overlay.plan` `L743` allocates a 6.3 MB `torch.zeros_like(v)` and adds zeros in `write` when `no_m=True`.)
4. **Remaining passes `1..7` of `nearby` + `inside`** still call `_Pairs.blocks`'s `.tolist()` sync on CUDA.

**Change.**
- **Part A (pure PyTorch, CPU & GPU):**
  1. In `Overlay.inside` (`L610`): pass `at = torch.arange(C, device=dev).repeat(N)` to `overlap` to compute strict lower triangle `lower` (50% fewer pairs!), set `both = lower + lower.transpose(-1, -2) + torch.diag_embed((wide(val) ** 2).sum(-1))`, drop `.abs()` on `L614`, and return `lower` alongside `(table, weigh, err)`.
  2. On pass `r = 0` `nearby`: take `lower[:, 1:, :]` for `t = 0..C-2`, compute only the `N = 192` tokens `t = C - 1` via 3-line scatter+gather (`verify_training_64bit.py:249-253`), concatenate along dim 1, and multiply `(both_r0 * weigh) @ err`. **Eliminates 100% of pass-0 `_Pairs` (and 100% of all story `nearby` `_Pairs` once paired with T1!).**
  3. In `SLM.forward` (`L1238-L1251`): compute `back_s = recall(kz[:, s], dM)` **before** `sets.add_to(dM, s)` (zero on `s = 0`), precompute `kz_sets_got = recall(kz[sets.lb, sets.chunk], sets.compact)` once, add unmasked `kz_sets_got` into `back_s` for `write`, and stack `back_s` + masked `live * kz_sets_got` for `inside`! Drops `L1248` `self.mem.recall(kz, seen)` completely and skips `zeros_like(v)` in `plan` when `not self.slow`.
- **Part B (Fused Triton `overlap` kernel on CUDA, ~40 lines):**
  Replaces `_Pairs` completely with **zero `.tolist()` syncs**, **zero `BLOCK` loops**, and **zero temporary pair arrays**:
  - `listed, first, counts, written, C, A = keyed`; precompute `w_pos = (listed % C).to(tl.int32)` once in `keyed`.
  - **Forward kernel** (grid `(N * C,)`, 1 program per token `(n, t)`, register accumulator `acc[C]` via `BLOCK_C=128` or atomic-free write to row `(n, t)` of `both (N, C, C)`): loop `a = 0..A-1`, load `k = qi[n,t,a]`, `vq = qv[n,t,a]`, `p0 = first[n*K+k]`, `cnt = counts[n*K+k]`, loop `j = p0..p0+cnt-1`: load `s = w_pos[j]`; if `causal and s >= t: break`; `both[n, t, s] += vq * written[j]`. (Because each program exclusively owns row `(n, t)` of `both`, **zero atomics in forward**!)
  - **Backward kernel** (grid `(N * C,)`, 1 program per token `(n, t)`): same loop; accumulates `dq` in a register (zero atomics!) and writes `d_qv[n,t,a] = dq`; accumulates `tl.atomic_add(d_written + j, g_both[n,t,s] * vq)` (only ~1–3 writers per key, low contention; or transpose-free second pass over `w_pos` for zero atomics).

**Why unchanged.**
`kz[c, t+1] == z_0[c, t]` by definition of `_shift`, and `s < t < t+1` ensures distinct indices in autograd; `dM z` is linear across `seen + sets`; the Triton kernel executes the exact sum of `_Pairs`.

**Check (executed on CPU).**
- Part A (`verify_training_64bit.py:test_T4_near_reuse` & `verify_training_part2.py:test_T2_T4c_T9_full_model`): `loss_diff=0.00e+00`, max grad rel `1.82e-15` (Part A1+A2) and `3.18e-15` (Part A3).
- Part B algorithm simulation (`fp64` against `_Pairs`): `fwd=0.00e+00`, `dqv=0.00e+00`, `dwv=0.00e+00`.
- **GPU lap**: run `test_the_read_inside_a_chunk_by_keys_is_the_same_number` + `o1_checks.py` with the Triton kernel on CUDA (`fp64` & `fp32`), then `stepbench.py` on Stage-2 task+story batches; verify `R.near` host time drops from 64.7 ms to <3 ms.

---

### T5. Sparse `reread`/`repoint` + Cached Per-Step `read_table`/`vectors` + Skip Dead Work (with `AdamW` Zero-Grad Preservation) — **E0**

**What is wasted & evidence.**
1. **`SLM.table()` on `L1203` is computed and thrown away on every training step**: with `small_emb=True` and `thoughts is not None` (always true in training), neither `reread` nor `SLM.loss` (`L1598` uses `(self.vectors(), self.word.weight)`) ever touches `table`!
2. **`self.table(read=True)` and `self.vectors()` run 4–7× per training step**: once per chunk-count group in `write_sets` (2–4×), once in `_open`, once in `feeds()`, and once in `SLM.loss:1598` — recomputing `word_in(vectors())`, `cat(emb, vocab, id_scale * word_ids, swap_rows)`, and 5 separate backward graphs through `word_in`/`Plan.rows`!
3. **`reread` (`L1061`) & `repoint` (`L1165-L1167`) run densely over all 24,576 tokens × 7 passes** (`R.feed` 3.1 ms, `GatherBackward0` 1.9 ms, `EmbeddingBackward0` 2.1 ms, `MulBackward0` 4.6 ms in `prof-patched-task-p1.log` + ~200–300 MB saved activations!) even though only **~150–300 positions (0.7%)** have thoughts/points on task batches, and **0 (0.0%)** on story batches!
4. **Dead story-batch work (50% of steps)**: builds `place`, `keys = spots(place)`, `feeds`, runs `aims`/`nulls` on 0 rows, runs `slot >= 1` (`later`, `searchsorted` sync, `tensor_split`, 132 MB `cat`), runs `(sheets != PAD).sum()`, runs the 196k-row `explore` halt-loss (`L1625-L1631`, `m` all False), and pads `records` to `D=8` on `L1222` when `rest` breaks early!
5. **Dead task-batch work (50% of steps)**:
   - Runs the entire 196k-row `calm_cost` block (`L1632-L1643`, including `self.halt(h.detach())` + `BCE`) when `calm` is all False (`--explore story=0`).
   - `SLM.loss:1575-1586` triggers a **second GPU sync** (`searchsorted(...).tolist()`), copies all 132 MB of `hs` **twice** (`index_select` then `tensor_split` + `cat`), indexes 196,608 entries of `step[..., 1]` for ~300 slot-1 rows, and allocates `2*N` for `ce` (`L1601`) only to discard the second half `[:N]`.
   - `aims` (`L1097-L1099`) and `nulls` (`L1121-L1123`) compute `self.aim(hp)` + `self.sharp(ask)` twice on the exact same `hp`.

**Change.**
1. Cache `vecs = self.vectors()` and `read_tbl = wide(self.word_in(vecs))` once at the start of `SLM.loss`, pass `read_tbl` into `compact_sets`/`write_sets`/`_open`/`feeds`; skip `table = self.table()` on `L1203` when `deep and c.words and c.small_emb and thoughts is not None`.
2. Pre-extract per-pass sparse `(b_f, t_f, tok_f)` for thoughts and `(b_p, t_p, p0, p1)` for points on CPU (in workers, see `T10`); in `reread`/`repoint` with `given is not None`, index only those ~150–300 active rows and `index_put` (accumulate) into `x`.
3. On story batches (`rest=True` and no thoughts/points): skip `place`, `keys`, `feeds`, `reread`, `repoint`, `aims`/`nulls`, `slot >= 1`, `(sheets != PAD).sum()`, `L1625-L1631` (`explore` halt loss), and **do not pad `records` on `L1222`** (return only the `r_done` passes actually run; `R = len(h) <= D` works cleanly in `SLM.loss`!).
   - **CRITICAL `AdamW` INVARIANT (discovered by our 64-bit test!)**: when skipping `fed`, `aimed`, `spot`, `after`, `aim`, `none`, `aim_gain`, `spot_gain`, `aim_scale` on story batches, set `p.grad = torch.zeros_like(p)` before `opt.step()` (or add `0 * sum(p.sum() for ...)`): otherwise `p.grad is None` makes PyTorch's `AdamW` skip weight decay & momentum decay on those 9 parameters on 50% of steps!
4. On task batches with `--explore story=0`: pass `calm=None` (skipping `L1632-L1643` `calm_cost` completely; preserve `torch.rand` if strictly E0, or drop as E2-2).
5. In `SLM.loss:1575-1601`: compute `r0 = used.flatten().nonzero()[:, 0]` and (only if `has_thoughts`) `rk = ((step[..., k] >= 0) & used).flatten().nonzero()[:, 0]`, select slot `0` and slot `k` directly (avoiding `searchsorted` sync, `tensor_split`, double 132 MB `cat`, and 196k `step[..., 1]` `index_select`/`where`), and allocate `ce.new_zeros(N)` instead of `c.slots * N`. Have `aims(..., with_null=c.nowhere)` return `nulls` from the already-computed `ask`.

**Why unchanged.**
Every skipped term multiplies by 0 or is overwritten; preserving zero-grads on skipped parameters keeps `AdamW` bit-identical (`E0`).

**Check (executed on CPU).**
- 64-bit (`verify_training_64bit.py:test_T8_T9_T5` & `verify_training_part2.py:test_T5_story_dead_paths`):
  - Sparse `reread` + `repoint`: `loss_diff=0.00e+00`, `grad_rel=6.85e-17`.
  - Story skips + no `rest` padding (`R < D`) + `AdamW` zero-grad preservation: `loss_diff=0.00e+00`, `stat_diff=0.00e+00`, **`grad_abs=0.00e+00`** across every parameter!
- **GPU lap**: 100-step `train.py` run before vs after, verifying bit-equal losses and peak VRAM drop (~0.3 GB).

---

### T6. Optimize `slm/swap.py` & `train.py` Batch Prep — **E0**

**What is wasted & evidence.**
Added 19 Nov and never profiled:
1. In `train.py:375`, `thoughts, points = (t.long() for t in unpack(conv))` expands `(B, 24, 2, T)` × 2 = **2.36M int16s -> 18.8 MB int64** every step — even on story batches where 100% of entries are `-1`, and on task batches where only **0.194%** (`1,810 / 933,888`, measured in `probe5`) of `thoughts` are non-negative!
2. In `slm/swap.py:108`, `asked.scatter_reduce_(1, col(thoughts).flatten(1), ..., "amin")` launches **~1 million threads performing `atomicMin` into the same `B` (`6..48`) memory locations `(b, W)`**! Then `L112` runs `firsts` on `sheets` even when no sheets are loaded (all 7,000 story batches), and `train.py:382` remaps all 1M `thoughts` and `sheets` even on story batches!
3. `Plan.rows` (`L73-L79`) computes `v.norm`, `hat`, `u` projection, `u.norm`, `(1 - a*a).sqrt()` every step even under the default `--swap-a 1,1` (`lo == hi == 1.0`, where `mix` is literally `vocab[self.words]`).
4. `train.py:379` + `L402` calls `sheets.long()` twice; `L384` calls `torch.isin(tid, overlay_only)` instead of a 50-entry LUT.

**Change.**
1. Pass worker-extracted sparse thought word entries `(tb, tt, tw)` (only ~500–1,000 word entries, empty on stories!) and `has_loads = bool(len(held))` into `draw`:
   ```python
   if len(tb):
       asked.view(-1).scatter_reduce_(0, tb * (W + 1) + tw, tt, "amin")
   loaded = firsts(...)[:, :W] if (sheets is not None and has_loads) else torch.full((B, W), BIG, dtype=torch.long, device=dev)
   ```
   Skip `plan.remap(thoughts)` when `not has_thoughts`, skip `plan.remap(sheets)` when `not has_loads`.
2. In `Plan.rows` (`L73-L79`): if `lo == hi == 1.0` (pass flag `exact_idea=True` on `Plan`), set `mix = vocab[self.words]` directly (keeping the `a, u` RNG draws in `draw` so `tags` stays E0 bit-exact!).
3. In `train.py`: prebuild `far_lut = torch.ones(len(KINDS), device=dev); far_lut[OVERLAY_ONLY] = a.far_weight` and use `hard = far_lut[tid.long()]`; drop duplicate `sheets.long()` on `L402`.

**Why unchanged.**
Column `W` of `asked` is sliced off on `L113` (`asked[:, :W]`), so omitting `-1`/non-word sentinel writes is bit-identical; with `a == 1`, `1 * v + 0 * ... == v` bit-for-bit.

**Check (executed on CPU).**
- `verify_tok_and_swap.py`: `Plan` fields (`words, real, a, u, lut, eligible, blind, tag`) **all `torch.equal` (E0)**; `Plan.rows` values & `vocab` gradients **`torch.equal` (E0)**!
- CPU timing (least of 5 laps, Stage-2 task batch): `swap.draw` **`5.24 ms -> 0.78 ms` (6.7× faster!)**.
- **GPU lap**: time 200 iterations of `draw + remap + Plan.rows` on CUDA for `6 × 4096` Stage-2 batches (where `B = 6` suffers worst `atomicMin` contention on column `W`).

---

### T7. `_Head` & `_soft` Refinements (`cb` Fused, Pre-cast Weights, L2-Sized `block`) — **E1**

**What is wasted & evidence.**
After Opus's C1+C4, `_Head` is still **18.9% of Stage-1 GPU time** (`39.0 ms/step`, `prof-patched-task-p1.log`). Inside `_Head.forward` (`L404-L418`):
1. At `block = 8192` and `V = 4432`, `logits` and `g` are **72.6 MB each (145 MB together)** — 2.3× RTX 4080's **64 MB L2 cache**, forcing both `logits` and `g` (read twice by `g @ low` and `g.T @ z`) to spill to HBM. At `block = 2048`, `logits` + `g` = **36.2 MB**, fitting completely inside L2 (560 GEMM tiles still saturate 76 SMs) and cutting `_Head` peak VRAM by **109 MB** (208 MB at 8k vocab).
2. `cb` is multiplied in **3 separate kernels per block** (`gh`, `z * cb`, `hb * cb`, plus 2 bf16 casts = 72 extra kernels/step for 24 blocks), instead of multiplying inside `_soft` (0 extra memory traffic; bf16 shares fp32's 8-bit exponent down to `1e-38`, so `cb ~ 2e-6` never underflows!).
3. `F.linear(hb, proj.T)` and `F.linear(z, table)` re-cast fp32 `proj` and `table` to bf16 on all 24 blocks instead of using pre-cast `lowp` and `low`.
4. In `SLM.loss:1594-1597`, `late` appends all `S * K` rows (including halted `~lran` tokens and all `S * K` empty slot-1 entries where `cs == 0`) into `_Head`.

**Change.**
1. In `_soft` (`L377-L378`): multiply `g *= cb` in fp32 before `.to(logits.dtype)`.
2. In `_Head.forward` (`L404-L417`): pre-cast `low, lowp` once (before the loop or on block 0), then `gz = g @ low`, `gh[s:s+block] = gz @ lowp.T`, `gt += wide(g.T @ z.to(g.dtype))`, `gp += wide(hb.to(g.dtype).T @ gz)`.
3. Sweep `block` in `(2048, 4096, 8192)` on the RTX 4080 (default `2048` or `4096`).
4. Filter `late` rows to `lran` (slot 0) and `lran & (lstep[..., k] >= 0)` (slot `k`).

**Why unchanged.**
Scalar `cb` factors linearly out of `g @ low`, `g.T @ z`, and `hb.T @ gz`; changing `block` only changes summation order across blocks; filtering `cs == 0` rows omits zero contributions.

**Check (executed on CPU).**
- 64-bit (`verify_training_64bit.py:test_T7_head`, `N=4096, V=4432`): `loss_diff=0.00e+00`, `ce_diff=0.00e+00`, max `grad_rel=1.72e-15`.
- bf16 vs fp32 accuracy check at realistic `coef ~ 2e-6`: original `_Head` rel grad errors `(h, tbl, proj) = [0.247, 0.0849, 0.0307]` vs fused `_HeadCb` `[0.247, 0.0849, 0.0327]` — identical precision!
- **GPU lap**: `build/review-perf/head.py` sweeping `block in (2048, 4096, 8192)` with `_Head` vs `_HeadCb` at `N=196,608, V=4432` and `V=8463`.

---

### T8. `Block.keys` (`qk_norm`) Single Norm + Compile Prelude & `write_set` Trunk + `dynamic=True` + Drop Tiny `pin_memory()` — **E1**

**What is wasted & evidence.**
1. **`qk_norm` (`Block.keys` `L211-L213`)** slowed training by **6% in both stages** and added **+0.5–0.9 GB VRAM** (`docs/RESULTS.md:1952`). Line 213 runs two separate `F.rms_norm`, two multiplies (`* gq`, `* gk`), and `torch.cat` in fp32 — especially costly in the uncompiled prelude (`R.prelude`: **4.4 ms GPU, 11.5 ms CPU**) and `write_sets` (`R.sets`: **4.2 ms GPU, 22.4 ms CPU**).
2. **`SLM.compile_conv` (`L1447`)** calls `torch.compile(self.think, fullgraph=True)` **without `dynamic=True`**, so Dynamo compiles **4 separate graphs** for `--lens 512 1024 2048 4096` (~15–35 s compile tax at start of Stage 1 and Stage 2!).
3. **`compact_sets` (`L808`) and `write_sets` (`L1001`)** call `.pin_memory()` on tiny freshly-created 10–35-element CPU index tensors (`lb, ls, lat, at`) **6–10 times per step**, invoking heavy `cudaHostAlloc`/`cudaFreeHost` driver locks (`R.sets` had **13 waits** in `prof-trained-stage2-task-host.log`) to copy 200 bytes!
4. **`Block.forward` (`L217, L239, L242`)** packs `k` and `v` via `torch.cat((k, v), -1)` and immediately splits them via `.chunk(2, -1)` (non-contiguous strides -> extra `aten::copy_`).

**Change.**
1. In `Block.keys` (`L212-L213`): replace the split-norm-cat with a single norm:
   ```python
   if self.qk:
       gain = torch.cat((self.gq.expand(h, -1), self.gk.expand(g, -1)))
       qk = F.rms_norm(qk, (self.hd,), eps=1e-6) * gain
   ```
   (And return `(q, k, v)` separately to `Block.forward`, only concatenating `kv` in `Block.step`.)
2. In `SLM.compile_conv`: test `self.quick = torch.compile(self.think, fullgraph=True, dynamic=True)`, plus compile `self.pre_run` (the 2 prelude blocks + `place`/`spots`) and `write_set`'s trunk (`pre + loop + mem.query`, `dynamic=True`), and batch `write_sets`'s rare `n >= 2` sheets (only ~4–6 sheets!) together at `max_n` so `write_sets` makes at most 2 calls (`n == 1` and `n > 1`) instead of 4.
3. In `compact_sets` (`L808`) and `write_sets` (`L1001`): drop `.pin_memory()` on tiny index tensors; copy `loads.long().to(dev)` in **one** H2D transfer and `unbind(1)` on GPU.

**Why unchanged.**
`F.rms_norm` normalizes independently over the last dim `(hd,)`, so normalizing all `h + g` heads together is algebraically identical; `loads.to(dev)` transfers the same indices.

**Check (executed on CPU).**
- 64-bit (`verify_training_64bit.py:test_T8_T9_T5`): `Block.keys` single `F.rms_norm * gain`: `loss_diff=0.00e+00`, `stat_diff=0.00e+00`, max grad rel `5.19e-16`.
- **GPU lap**: time cold & warm compile time + steady-state tok/s + peak VRAM of `dynamic=True` + compiled `pre` + `Block.keys` single norm + removed tiny `pin_memory()` on `stepbench.py` (check that `dynamic=True` does not regress per-step speed on RTX 4080; if it does, keep static shapes for `think` and apply only the other three parts).

---

### T9. Fuse `mem.o` Across `dM + sets + near` — **E1**

**What is wasted & evidence.**
`SLM.forward` (`L1253-L1257`), `SLM.beyond` (`L1390-L1394`), and `SLM.step` (`L1777-L1800`) call `self.mem.o` (`Linear(64, 168, bias=False)`) up to **3 times per pass** (16 extra `(24576, 64)@(64, 168)` matmuls + 2 × 8 × 8.3 MB = **132 MB** of saved bf16 `(B, T, 168)` intermediates per Stage-2 step).

**Change.**
Sum the `(..., 64)` read vectors from `dM`, `sets`, and `near` (plus `q @ M.T` if `self.mem.slow`) first, then call `self.mem.o(acc)` **once**.

**Why unchanged.**
`self.mem.o` has `bias=False`, so $o(a) + o(b) + o(c) = o(a + b + c)$ to rounding.

**Check (executed on CPU).**
- 64-bit (`verify_training_part2.py:test_T2_T4c_T9_full_model`, combined with T2+T4c): `loss_diff=3.55e-15`, max grad rel `3.18e-15`.
- **GPU lap**: `stepbench.py` on Stage-2 task batches (check both ms/step and peak VRAM −0.13 GB).

---

### T10. Host-Side Tokenizer (`Vocab.enc`) 2.25× Speedup & Worker-Side Batch Scans — **E0**

**What is wasted & evidence.**
`cProfile` (`probe1_startup_and_data.py`) showed `slm/tok.py:Vocab.enc` (`L49-L65`) is **75% of all Stage-2 task generation** (`3.45s / 4.60s`), **73% of Stage-1 task gen**, and **65% of story gen**. `PIECE = re.compile(rb"[A-Za-z]+|[^A-Za-z]", re.S)` creates a Match object for every single space/digit/punctuation byte (1.82M matches in 8 batches!) and calls `t.lower()` 3× and `t.capitalize()` 1× on every match (6.2M calls!). Meanwhile `train.py:369-372` runs `chunks_used`, `pointed`, `loads`, `afar`, `story`, and `rest` synchronously on the main thread every step (~1.0 ms/step).

**Change.**
1. In `slm/tok.py:Vocab.__init__`, prebuild one bytes lookup table `self._lut` mapping lowercase `w.encode() -> wid` (`> 0`) and capitalized `w.encode().capitalize() -> -wid` (`< 0`), and a 256-byte `SPACED_LUT`:
   ```python
   WORD_RE = re.compile(rb"[A-Za-z]+")
   SPACED_LUT = bytes(1 if i in SPACED else 0 for i in range(256))
   # In Vocab.enc(self, text):
   data = text.encode("utf-8")
   lut = self._lut
   if not lut: return list(data)
   out, spaced, last = [], SPACED_LUT, 0
   append, extend, pop = out.append, out.extend, out.pop
   for m in WORD_RE.finditer(data):
       at = m.start()
       if at > last: extend(data[last:at])
       t = m.group()
       wid = lut.get(t)
       if wid is not None:
           if at:
               prev = data[at - 1]
               if prev == 32 and at >= 2 and spaced[data[at - 2]]: pop()
               elif spaced[prev]: wid = None
           if wid is not None:
               if wid > 0: append(wid)
               else: append(CAP); append(-wid)
               last = m.end(); continue
       extend(t); last = m.end()
   if last < len(data): extend(data[last:])
   return out
   ```
2. Move `chunks_used`, `pointed`, `loads`, `afar`, `th_sparse` (for `T6`), per-pass sparse thought/point lists (for `T5`), and `is_story` into `Batches.__iter__` so the worker processes compute them off the critical path (and `DataLoader(pin_memory=True)` pins index tensors in the background!).

**Why unchanged.**
`WORD_RE` finds the exact same maximal ASCII-letter spans as `PIECE`; `self._lut` matches `t in (t.lower(), t.capitalize())` (since all `words` are lowercase ASCII `a-z`); non-alpha gaps are copied byte-for-byte with identical `at`/`data[at-1]` checks.

**Check (executed on CPU).**
- `verify_tok_and_swap.py`: **E0 bit-exact** across 480+ edge cases (mixed case, punctuation, `a.txt`, `x2cat`, UTF-8), 16 full Stage-2 conversations (`as_tensor` `torch.equal`), and 200 `mix1` texts!
- CPU timing (least of 3–5 laps):
  - `Vocab.enc` (200 `mix1` texts): `31.94 ms -> 14.20 ms` (**2.25× faster**).
  - Stage-2 `24 × 1024` batch gen: `197.0 ms -> 118.5 ms` (**124.7k -> 207.4k tok/s** per worker, **+66%**!).
  - Story `24 × 1024` batch gen: `25.6 ms -> 14.8 ms` (**960k -> 1,656k tok/s** per worker, **+73%**!).
- **GPU lap**: time 1,000 steps of Stage 2 with 4 workers vs 2 workers (`E2-1`) and verify host wait drops.

---

### T11. In-Run Evaluations (`train.py`) & Single-Process Stage 1 → Stage 2 — **E0 / E1**

**What is wasted & evidence.**
1. **In-run evaluations (`train.py:425-433`, 12× Stage 1 + 2× Stage 2 + 1× Stage-2 start = 15×, ~4.5–5.0 min total!)**:
   Measured CPU breakdown (`probe4`, 1/8 scale): `held_out normal` (19.2%) + `held_out chains` (23.8%) + `held_out one` (5.6%) + `held_out blind` (19.3%) + `held_out full` (19.9%) + `unseen` (4.7%) + `held_stories` (7.4%).
   - `held_out normal` and `held_out chains` run the **exact same forward pass twice**!
   - `held_out one` (`thr=0.0`) is **literally pass-0 `h` of `held_out normal`**!
   - `held_out blind` (`overlay=False`) still calls `write_sets`, allocates 268 MB of zero `seen`, and runs `mem.query`/`topk`/`mem.read` across all 8 passes!
   - All 5 calls re-run `write_sets`, `_open`, `place`, `keys`, and pass-0 `think` separately, and run passes `1..7` densely even though `normal`, `blind`, `unseen`, and `held_stories` have 80–99.9% stopped tokens!
2. **Unused startup eval sets (`train.py:312-328`)**:
   - Stage 1 (`--stop-at 12000 < 18000`) builds `held_long` (**2.1 s CPU + ~50 MB × 5 forked procs = ~250 MB host RAM**) and **never uses it**!
   - Stage 2 (`second=True`) builds `held_out` (**1.8 s CPU**) and **immediately overwrites it on `L353`**!
   - All eval sets are built *before* `loader(...)` forks 4 workers, duplicating pages on copy-on-write.
3. **Stage-2 process restart (`size-four.sh:26`)**:
   Starts a fresh Python process that re-imports torch, rebuilds `unseen`/`held_stories`/`held_out`, respawns 4 workers, and **recompiles `think` × 4 + `_soft`** (`exp-mxh-sf-g0.log` L4: first 100 steps drop `104k -> 56k tok/s` = **~22 s lost just recompiling**, ~40–50 s total restart tax out of 8.4 min!).

**Change.**
1. Replace `train.py:426-429` with `teacher_forced_multi(model, held_out, want_chains=a.adapt and a.adapt_by == "chains", ...)` (`build/review-speed/verify_shared_tf_and_story24.py:55-285`): runs `write_sets`, `_open`, `place`, `keys`, pass-0 `think` **once** per batch; extracts `one_loop` from pass-0 `h0` (0 extra compute); runs `normal` + `chains` together; reuses `x0, h0, stop0, seen, sets, near` for `full_loop`; reuses `y0, place, keys` and skips `mem` for `no_overlay`; and applies `T1` sparse `r >= 1` to `normal`, `no_overlay`, `unseen`, and `held_stories`.
2. Build `held_out` only if `not second`; build `held_long` only if `second or last > a.reach_from * a.steps` — and build them **after** `batches = loader(...)` forks its workers (and optionally cache deterministic eval tensors under `build/eval-cache/<sha256>.pt`).
3. Add `--stage2 STEPS --stage2-out DIR --stage2-lr LR --stage2-warmup W` to `train.py` so after saving the Stage-1 checkpoint at `last`, the **same process** keeps its compiled graphs, workers, `unseen`, and `held_stories`, switches `model.c.near = True`, `batches.dataset.reach.fill_(a.reach)`, re-seeds `torch.manual_seed(a.seed)` and fresh `AdamW`, and runs Stage 2 with zero restart/recompile overhead (exact E0 match to the two-process run!).

**Why unchanged.**
`one_loop` halts every token at `r = 0`, returning `h0`; `normal` and `chains` share identical states; `no_overlay` with `no_m=True` has `got == 0`; re-seeding `train.py` before Stage 2 preserves exact Stage-2 RNG.

**Check (executed on CPU).**
- `verify_shared_tf_and_story24.py` on `exp-mxh-sf-g0` (`n=16`): **all 5 columns score-identical (0 turn diffs!)**, `loops 1.3136 == 1.3136`, **`24.69s -> 12.13s` (2.04× faster)**; `held_stories` (`24 × 1024`) **`7.17s -> 2.24s` (3.20× faster)**.
- **GPU lap**: time `train.py` 1,000-step eval wall time before vs after (expect ~17–20 s -> ~6–7 s), and verify Stage 2 chained in-process matches standalone `exp-mxh-sf-g0` loss at step 100.

---

## 3. Scoring and the Run Script in Full

### S1. Fix `runs/diag/unseen.py` (2.0 min → ~2 s GPU or 0 s Wall Time Overlapped on CPU) — **E0 / E1**

**What is wasted & evidence.**
`runs/diag/unseen.py:61` calls `hops.score(model, data, labels)` (`hops.py:46-68`) 4 times (`way in range(4)`), and `size-four.sh:33` runs it sequentially on CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4`) for **2.0 minutes**:
1. `unseen.py:77` reads **only `sc[i, "gate"]`**, yet `hops.score:54-56` runs an entire unused 8-pass forced forward `forced = model(idx, thr=1.0, deep=True)` AND projects full-sequence logits `F.linear(h[:, :-1], table).argmax(-1)` on **all 9 passes (`*forced, gated[-1]`) × all 1,023 positions** (**54× more logit rows than needed**)!
2. `hops.score:55` passes `deep=True`, disabling `SLM.forward:1219` early stop (and silently capping passes at 8 — see Section 5!).
3. `unseen.py:32-61` regenerates all 64 worlds and re-encodes all 4 prompt wordings 4 separate times (`way = 0..3`).
4. `size-four.sh:33` runs `unseen.py` on CPU while the GPU sits completely idle between `reach.py` and `eval-own.txt`.

**Change.**
1. Replace `hops.score` in `unseen.py` with a 15-line gated-only scorer using `spoken` logits (only on `mask[:, 1:] > 0` positions!) and `model(idx, thr=0.5, deep=True, rest=True)` (for **E0 bit-exact** match to current `unseen.py`, or `head=False` if fixing the 8-pass cap bug in Section 5), benefiting directly from `T1` sparse `r >= 1`.
2. Build all 4 ways' scripts in one loop over `i in range(n)` (4 separate `Script` instances advancing in lockstep from one `GEN[name] (s.w)` call).
3. Either run `unseen.py` on GPU (~2 s inside the shared scoring process, `S4`, **E1** CPU→GPU rounding), **or** keep it on CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4`, **E0** bit-exact to prior CPU runs) launched in the background in `size-four.sh` concurrently with GPU `evaluate.py` (`~15 s` CPU completely hidden behind `evaluate.py`'s ~100 s -> **0.0 s wall time**!).

**Why unchanged.**
`forced`, `passes`, and `deep` are never read by `unseen.py`; `rest=True` returns identical `h[-1]` once all real tokens stop; non-answer positions are masked out by `& told`.

**Check (executed on CPU).**
- `probe5_unseen_and_batches.py` (in `runs/diag/code-t1-sw`, `exp-mxh-sf-g0`, `n=8` = 1/8 of 64):
  - Current `hops.score`: `28.09 s` (×8 ≈ `225 s` on 2 threads ≈ `2.0 min` on 4 threads).
  - Fixed (`drop forced + spoken logits + rest=True`): **`10.65 s` (2.64× faster!), `0/624` turn diffs (E0)**; with `T1` sparse `r >= 1`, drops to ~3.5 s (~8× faster on CPU!).
- **GPU lap**: run fixed `unseen.py` on `exp-mxh-sf-g0` (both GPU and CPU), diff output against `runs/exp-mxh-sf-g0/unseen2.txt`.

---

### S2. Optimize `SLM.step` & `harness.run` (`closed_loop` in `evaluate.py`) — **E0 / E1**

**What is wasted & evidence.**
`evaluate.py` takes **1.7 + 1.8 + 1.7 = 5.2 min** on GPU; our CPU breakdown (`probe2`, `probe3`) shows `closed_loop` is **63.5%** of CPU time (and ~80–85% on GPU due to ~1,030 sequential steps × 3 columns). Inside `closed_loop` (`probe3`, `exp-mxh-sf-g0`):
1. **`reread` (10.6%) + `repoint` (6.3%) = 16.9% of `SLM.step`**:
   - `SLM.step:1815` calls `self.reread(h, table, active)` **without `feeds=`**, so `SLM.feeds()` (`L1026-L1033`) rebuilds two `(4368, 168)` tables (6 MB + `index_copy`) **on every single pass of every token (~2,500–7,000 times per `closed_loop`!)**.
   - `repoint` (`L1153-L1167`) has **no early return** when `not has.any()`, running two `place.gather` + multiplies over all `B = 256` streams even when 0 streams pointed!
   - `SLM.step` runs `norm`, `halt`, `reread`, `repoint` on all `B = 256` streams even when `few` has only ~5–20 active streams, and calls `self.says(h)` **2–3×** per pass (`onward`, `reread`, `repoint`).
2. **4 GPU-CPU syncs per pass**: `L1761` (`active.any()`), `L1764` (`active.all()` + `nonzero()`), `L1809` (`not active.any()` — immediately re-checked at `L1761`!).
3. **Generating-only `head` logits (`harness.py:273-274`, `SLM.step:1847`)**: `head=True` on **98.8%** of steps (`1018/1030`), yet on average only **17.2% of streams** (`5.5/32`, ~44/256) are generating; the rest are `forced` or `PAD`. At `B = 256`, head matmul drops **`1.76 -> 0.39 ms/step` (4.5× faster!)**.
4. **Filing unrun passes (`SLM.step:1823-L1827`)**: N224 rejected `Block.kv` after testing only `B = 1` (dispatch-bound). At `B = 256`, `rest` has **~1,970 rows/token** (7.7× larger than pass 0!). `Block.kv` + copying slot `D - 1` to slot `D` (bit-identical whenever `filed < D`, 99.9% of streams!) measured **`3.37 -> 1.23 ms/step` (2.74× faster!)** at `B = 256`. Furthermore, `verify_scoring_64bit.py` measured that **29.5%** of filed pass `1..7` slots (**38.5%** of pass 5, **64.2%** of pass 6, **86.0%** of pass 7, >95% of pass 8!) are **never read** before window eviction — lazy KV filing for `r >= 5` (keeping frozen `x` in a `(B, 2C, d)` buffer, ~43 MB at `B=256`, and projecting on demand) cuts another ~30% of remaining filing!
5. **`rope` (`L1748`) & `stop_cut` (`L1756`)**: `if start:` bypasses `_ROPE` on every token after pos 0, and `stop_cut` runs `torch.logit(as_tensor(0.5, device=dev))` every token -> **2,060 tiny CPU→GPU transfers + float64 trig/logit launches per `closed_loop` (6,180 per `evaluate.py`!)**.
6. **`overlay=False` (`cl, no overlay`, 1/3 of all `closed_loop`!)**: with `no_m=True`, `st["dM"]` is zero forever, yet `SLM.step` still runs `mem.query` (`topk(33)`, **12%** of `step`!), `mem.record`, `mem.read`/`pick`, and `st["buf"].append`, AND `evaluate.py:148-152` still runs `write_sets` on all ~450 sheets and throws them away!
7. **`consolidate` (`5.1%` of `step`)**: in scoring `fast_crowd=False`, allocating `(256, 4096, 128)` = **536 MB** every 128 tokens! Enabling `fast_crowd=True` (already used by `near_now` inside `SLM.step`!) eliminates the 536 MB table (E1; note `slm/model.py:533` keeps `fast_crowd=False` in scoring if strict backward rounding match to pre-Nov-18 checkpoints is desired — verify 0 turn diffs on `exp-mxh-sf-g0` below!).

**Change.**
Complete working implementation is in `build/review-speed/verify_scoring_64bit.py:fast_step` (L68-L253) and `fast_closed_loop` (L296-L364):
- Cache `self._feeds` on `SLM` (invalidated in `train()`, same stamp pattern as `_table`).
- Replace `_ROPE` with growable on-device table `_ROPE_GROW[(hd, dev)]` doubling from 1024, returning `tbl[start:start+n]`; cache scalar `stop_cut` by `(float(thr), dev)`.
- Compute `next_few = act[:, 0].nonzero()[:, 0]` **once** at the bottom of pass `r`; use `len(next_few) == 0` for both `reread`/`repoint` skip and loop `break`, and pass `next_few` to pass `r + 1`.
- Run `norm`, `halt`, `says`, `reread`, `repoint` only on `few` active streams; pass already-computed `gate_act` to `reread` & `repoint`; early-return in `repoint` if `not has_p.any()`.
- Allow `head` in `SLM.step` to accept a 1D `LongTensor` of generating stream indices `need_idx`; in `harness.py:273-286`, pass `need_idx` and scatter `picks` back into `guess`.
- File unrun passes `< D` with `Block.kv`, copy slot `D - 1` → slot `D` for `filed < D` (project slot `D` only for `filed == D`); optionally lazily file `r >= 5`.
- When `not overlay and not self.mem.slow`, skip `mem.query`/`record`/`read`/`pick`/`buf` in `SLM.step` and skip `write_sets` in `closed_loop`.

**Why unchanged.**
All caching, active-row slicing, `head` subsetting, `overlay=False` skips, and slot `D` copy are **E0**; `Block.kv`, fused `mem.o`, and optional `fast_crowd` are **E1**.

**Check (executed on CPU).**
- 64-bit (`verify_scoring_64bit.py`, 6 cases matching `o6_checks.py` with `qk_norm`, `id_dim`, `cap=12`, `near=True/False`, `ov=True/False`, `fast_crowd=True/False`, per-stream `thr`):
  - All 6 cases **PASS**: `out <= 3.89e-16`, `dM <= 1.39e-16`, `kv <= 3.11e-15`, `passes/said/aimed` **EXACT EQUAL**.
- Real 1M model (`exp-mxh-sf-g0`, `n=16`, CPU, 0 turn diffs across all 3 columns!):
  - `closed-loop`: `11.31s -> 8.35s` (**1.35×**); `cl, no overlay`: `10.13s -> 6.57s` (**1.54×**).
- **GPU lap**: time `evaluate.py runs/exp-mxh-sf-g0/model.pt` before vs after on GPU; verify byte-identical score file (test `fast_crowd=False` and `fast_crowd=True` separately).

---

### S3. Skip Non-Diverged Conversations in `cl, files kept` + Shared `teacher_forced_multi` in `evaluate.py` — **E0 / E1**

**What is wasted & evidence.**
1. **`cl, files kept` (`evaluate.py:219`)** runs all 256 conversations from scratch even though it is **mathematically bit-identical** to `closed-loop` (`L218`) for every conversation where `s.fs.files == t.fs_after` on every turn before the last! On `exp-mxh-sf-g0`, we measured (`probe3` & `verify_scoring_64bit.py`): only **7/32 (21.9%)** and **5/16 (31.3%)** of conversations ever had a file mismatch before their last turn — **~70–78% of `cl, files kept` is 100% duplicate work**!
2. **`write_sets` (`evaluate.py:50, 151`)** is called **7 times** on the exact same 256 conversations' sheets (4× in `teacher_forced`, 3× in `closed_loop`, including twice for `overlay=False`!).
3. **`teacher_forced` × 4 columns (`L214-L217`)** re-runs `_open`, `place`, `keys`, pass-0 `think`, `seen`, `near`, computes `tf, one loop` separately (free from pass-0 `h0`!), and runs passes `1..7` densely on 80–99.9% stopped tokens.

**Change.**
1. In `closed_loop(..., track_divergence=True)`: record per-conversation turn scores `per_conv_score[i]` and `diverged = {i : s.fs.files != t.fs_after before last turn}`, and return the already-ingested `sets` (plus per-conversation `passes/tokens` if needed for the `loops per token` row!).
2. For `cl, files kept`: run `closed_loop` **only on `[convs[i] for i in sorted(diverged)]`** reusing `[sets[i] for i in sorted(diverged)]`, and add `per_conv_score[i]` for `i not in diverged`! (If exact `loops per token` is also tracked per conversation: track `passes_per_stream` as a `(B,)` vector in `st["passes_each"]` — 1 trivial line `st["passes_each"] += (active & real)[:, 0]` — so even the `loops per token` line matches to the last digit!)
3. Replace the 4 `teacher_forced` calls in `evaluate.py:214-217` with `teacher_forced_multi(model, data, want_chains=False)` (sharing `write_sets`, `_open`, `place`, `keys`, pass-0 `think`, `seen`, `near`, `one_loop = h0`, skipping `mem` on `no_overlay`, and `T1` sparse `r >= 1`).

**Why unchanged.**
While `s.fs.files == t.fs_after` on every turn `0..k`, `carry=True`'s `fs` update (`L168-L171`) produces the exact `dict(t.fs_before)` that `carry=False` sets, so every prompt, tool result, token, and state is identical (E0 on CPU; E1 on GPU due to smaller `B` GEMM reduction order on the ~22% diverged conversations).

**Check (executed on CPU).**
- `verify_scoring_64bit.py` (`exp-mxh-sf-g0`, `n=16`): all 3 closed-loop columns **0 turn diffs**, `cl, files kept` `11.20s -> 5.25s` (**2.13×**; **~3.5–4.5×** at `B=256` where `B` is compute-bound!), total 3 CL cols `32.64s -> 20.17s` (**1.62×** on CPU, ~2.5× on GPU with S2).
- `verify_shared_tf_and_story24.py` (`exp-mxh-sf-g0`, `n=16`): all 4 TF columns **0 turn diffs**, `17.2s -> 11.25s` (**1.53×** on CPU, larger on GPU without dense `near` tables).
- **GPU lap**: run `evaluate.py runs/exp-mxh-sf-g0/model.pt` (`n=256`) before vs after; compare every row and `loops per token` against `runs/exp-mxh-sf-g0/eval-code-var2.txt`.

---

### S4. Single-Process Scoring Driver, `reach.py` `spoken` Logits, and Run-Script Fixes — **E0**

**What is wasted & evidence.**
1. `runs/diag/size-four.sh:30-34` spawns **5 sequential Python processes**, each re-importing PyTorch (~1.2 s), initializing CUDA, loading `model.pt` + `vocab.pt` + running `hash_id` (~0.3 s), and generating `fixed_convs` on a single CPU thread while the GPU sits idle (~10 s total across 5 calls).
2. `runs/diag/reach.py:50-51` computes full-sequence logits `(16, 1024, 4368)` instead of `evaluate.spoken` (`probe4`: `6.62s -> 6.20s` CPU, **−280 MB** RAM/VRAM).
3. `runs/diag/exp-one7.sh:46` spawns `$PY -c "import torch; ..."` (~1.5 s × 2 = 3 s) even when `optim.pt` does not exist! And `L44` (`sleep 20`) and `size-four.sh:20` (`sleep 20`) add up to 20 s dead wait per queue handoff.

**Change.**
1. Add a single-process scoring script `runs/diag/score_all.py CKPT OUTDIR EVAL EVAL_REC1 [OWN]` that loads `model` **once** onto GPU, loads each folder's `slm/tasks.py` cleanly via `importlib` (verified `model.py` identical by `size-four.sh:18`), and uses a 1-thread `ThreadPoolExecutor` (or deterministic disk cache in `build/eval-cache/` keyed by sha256 of `tasks.py`/`tok.py`/`words.txt`/`pools.txt`) to generate the next test set's `convs` **while the GPU scores the current one**! Run fixed `unseen.py` either in-process on GPU (~2 s) or as a background CPU child started before `var2` (0 s wall time!).
2. In `runs/diag/reach.py:50-51`, switch to `at, blocks, info = spoken(model, idx, mask, sets=..., load_at=..., said=said, aimed=aimed)`.
3. In `runs/diag/exp-one7.sh:46`: `[ -f "$R/runs/$N/optim.pt" ] && start=$($PY -c ...) || start=0`; lower `sleep 20` on `L44` (and `size-four.sh:20`) to `sleep 2`; export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**Why unchanged.**
Identical model weights, seeds, `tasks.py` modules, and output file formats; `spoken` computes the exact argmax on `mask[:, 1:] > 0`.

**Check.**
Diff all 5 output files (`eval-code-var2.txt`, `eval-code-rec1.txt`, `reach.txt`, `unseen2.txt`, `eval-own.txt`) produced by `score_all.py` on `runs/exp-mxh-sf-g0/model.pt` against `runs/exp-mxh-sf-g0/*.txt` — must match byte-for-byte (with `unseen` on CPU) or within GPU rounding (`unseen` on GPU).
- **GPU lap**: time the full scoring phase of `size-four.sh` on `exp-mxh-sf-g0` (expect **7.3 min -> ~1.8–2.4 min** combined with S1–S3!).

---

## 4. What We Looked At and Found Tight

- **`AdamW(..., fused=True)` & `opt.zero_grad(set_to_none=True)`** ([train.py](../../train.py#L310-L311), [L406](../../train.py#L406)): already uses CUDA fused multi-tensor AdamW and `set_to_none=True`.
- **`clip_grad_norm_` (`train.py:408`)**: PyTorch 2.14 defaults to `foreach=True` (2–3 fused kernels across the ~60 small parameter tensors).
- **`torch.set_float32_matmul_precision("high")` (`train.py:250`)**: TF32 already enabled for any fp32 matmuls.
- **`hash_id` startup (`slm/model.py:121-136`)**: measured `0.048 s` for all 4,096 words — negligible, do not touch.
- **`_Top` (`slm/model.py:271-289`)**: sparse `embedding_bag` backward on 33 rows is already tight; exact `topk(33)` has no faster exact PyTorch form (Opus C7).
- **`Overlay.crowding` (`fast_crowd=True`, `L536-L539`)**: `scatter_add` + `gather` in 3 lines is optimal.
- **`Overlay.near_add` / `near_now` / `nearby_now` (`L632-L671`)**: incremental preallocated chunk buffers and 16 KB/stream `bins`+`dense` scatter-gather are tight (`0.4% + 0.9% + 2.6%` of `SLM.step`).
- **`DataLoader` plumbing (`slm/data.py:59-60`)**: already uses `batch_size=None`, `pin_memory=True`, `prefetch_factor=4`, `persistent_workers=True`, shared-memory `mix`/`reach`/`fit`.
- **`as_tensor` & `pack` (`slm/data.py:98-114`, `slm/tasks.py:2836-2868`)**: measured only `9.5–10.6 ms` per 24,576-token batch (2% of worker time).
- **Statistics logging (`train.py:415-423`)**: stats and swap `tally` stay on GPU as tensors and sync only once every 100 steps.
- **Sliding KV window copy in `SLM.step` (`L1839-L1842`)**: runs only once every 128 tokens — negligible.
- **`PAD` tokens in `SLM.forward` scoring (`L1219`)**: checked on `exp-mxh-sf-g0` (`verify_shared_tf_and_story24.py`); all 151 `PAD` tokens halted on pass 0 (`PAD_active = 0` for `p >= 1`), so not a real slowdown on trained models (though still worth fixing `L1219` to `(active & real).any()` for untrained/early checkpoints).

---

## 5. Mistakes Found on the Way

1. **`hops.py:55` (used by `runs/diag/unseen.py:61`) silently caps every token at `max_loops = 8` passes on `cap = 100` models.**
   `hops.score` calls `gated, _, ran, *_ = model(idx, thr=thr, deep=True)` with `far=None`. In `SLM.forward:1264-1268`, `own and deep` forces `active = torch.zeros_like(active)` whenever `far is None`, terminating every token at pass 8 even when `model.c.cap == 100` and the pass said a thought — contradicting `unseen.py`'s docstring ("The model drives") and `hops.py`'s long-hop intent. (On `exp-mxh-sf-g0`, `probe5` found `0/624` turns differed on `unseen.py`'s `n=8` sample because `unseen.py`'s small problems stayed within 8 passes, but any >7-step chain in `hops.py` or `unseen.py` is silently cut at 8 passes.)
2. **`train.py:312-317, 353` builds a 262k-token evaluation set at startup that is immediately thrown away.**
   Stage 1 (`--stop-at 12000 < 0.5 * 36000`) builds `held_long` and never touches it; Stage 2 (`second = True`) builds `held_out` and immediately overwrites it with `held_long` on line 353.
3. **`slm/model.py:1219` checks `not active.any()` instead of `not (active & real).any()` in scoring.**
   Unlike `L1221` (`rest`) and `L1225` (`r >= D`), `L1219` does not mask out `PAD` tokens. Because `PAD` tokens never train their stop gate (`L1627`, `L1635`), an early or untrained checkpoint whose gate stays open on `PAD` will not stop early in scoring. (Same in `SLM.step:1808`, which masks `& real` only for `r >= D - 1` on `L1806`.)
4. **`slm/model.py:1432` docstring is inaccurate about `think` shape sharing.**
   It claims `think` is "a small graph that every pass and every batch length shares the shape of", whereas without `dynamic=True`, `torch.compile(self.think, fullgraph=True)` compiles 4 separate graphs for `lens = [512, 1024, 2048, 4096]`.
5. **Pitfall for any dead-module skip (`T5`)**: skipping unused modules (`fed`, `aimed`, `spot`, `after`, `aim`, `none`, `aim_gain`, `spot_gain`, `aim_scale`) on story batches leaves `p.grad = None`, which causes PyTorch's `AdamW` to skip weight-decay and momentum updates on those parameters (unlike today's zero-grad!). Explicitly zero-filling their `.grad` (as verified in `T5`) is required to stay E0 exact.

---

## 6. Faster, But It Would Change Results

1. **Run `evaluate.py` and in-run `train.py` evaluations in `bfloat16` autocast** (currently all GPU scoring runs in fp32; bf16 roughly halves eval GEMM/bandwidth time across 9.7 min of GPU evals, shifting borderline turn rounding).
2. **Use FP8 linear GEMMs (`torchao` Float8) on RTX 4080 (Ada) / Colab RTX PRO 6000 (Blackwell)** for `_Head`, MLPs, and `qkv` projections (2× Tensor Core throughput; lowers GEMM precision).
3. **Skip swap training (`--swap`) on story batches** (50% of steps; `exp-mxh-sf.log` shows only 1.3% of story word tokens are swapped vs 5.5% in tasks, and stories never test closed-form retrieval of swapped words).
4. **Evaluate `--eval-every 2000` (or log `blind`/`one`/`full`/`unseen` only every 4,000 steps while adapting on `strict` every 1,000)** (cuts in-run eval wall time in half; changes mix-adaptation cadence or log cadence).
5. **Quantize `dM` and `vocab` to int8 / bf16 in `SLM.step` + CUDA-Graph static `closed_loop` in bf16** (eliminates Python dispatch and cuts state bandwidth 2–4× for 3–5× faster GPU scoring, changing fp32 rounding).
