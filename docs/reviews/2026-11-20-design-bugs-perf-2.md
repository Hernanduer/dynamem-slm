# A second review of the design's bugs and performance (20 November 2026, afternoon)

Pasted by the user at about 16:27 on 20 November 2026, after the code of the first review's fixes and the split (`deaae64`)
was sent for an outside review. The user's own words with it:

> Here is yet another set of bugs + performance fixes, please have them implemented. DO NOT have the agents run long
> running tasks where the agent is sitting around waiting - it breaks their cache and wastes time. Have the changes made,
> then we can perform a new control on the local card with them afterwards. Performance changes can be tested
> individually to see if they get any gains, but all bug fixes go in first, performance are then done on short
> performance samples at the part where they matter most (1000 steps a piece to verify the performance difference.)

The review as pasted (line numbers are of the tree at `deaae64`):

---

  Part 1: Errors & Bugs Missed by Previous Reviews

  1. quick_write hits torch._dynamo recompile_limit (8) in the first ~50 steps and falls back to eager

  • Where: slm/memory.py:505, slm/memory.py:518-529, slm/model.py:880-890, slm/model.py:1390
  • Evidence: This warning is already firing in the live lap logs (build/laps3/out2/tree-s1.log:6-10 and build/laps3/out2/base-s1.log:6-10):
  torch._dynamo hit config.recompile_limit (8) ... function: 'run' (slm/memory.py:20) ... last reason: tensor 'args[0]' requires_grad mismatch. expected requires_grad=0.
  • Root cause (confirmed via TORCH_LOGS="recompiles"):
      1. Overlay.plan calls t.unbind(1) on (B, n, C, ...) tensors, making every plan[s] slice non-contiguous with stride(0) = n * C * A (different for every chunk count n ∈ {1, 2, 3, 4, 8, 16, 32}) and storage_offset = s * C * A (even triggering duck-
      shape guards args[3].storage_offset() == args[1].stride()[0]).
      2. dM (args[0]) alternates requires_grad=False on chunk s = 0 (when no set is loaded in chunk 0) and requires_grad=True on chunks s >= 1.
      3. Combined with dynamic=None and variable sheet batch sizes (B = 1, 2, 26, 28, ...), Dynamo burns through all 8 cache entries in the first few steps and silently runs uncompiled eager for all remaining shapes/strides.
      4. Side effect on startup time: TORCH_LOGS="recompiles" also showed quick_pre and quick (think) compiling 6 separate graphs each on cold start because write_sets hits them first with B = 1, n = 1, and n = 2 (causing 0/1 specialization on B == 1
      and n - 1 == 1 in Block.forward).
  • Fix: Make Overlay.plan transpose/layout (n, B, ...) contiguously before unbind(0) (constant contiguous strides for every n), compile quick_write with dynamic=True, and handle chunk s = 0 when dM is all zeros without calling write_gathered on a
  requires_grad=False zero tensor (when dM == 0, back is identically 0 anyway — also skipping the wasted gather/sum on zeros). While there, skip torch.zeros_like(v) (slow) in Overlay.plan when not self.slow (no_m=True).
  2. Commit 83272a8's story-batch fast path (xs.stride(0) == 0) has a 0% hit rate in real training
  • Where: slm/model.py:949-950, slm/objectives.py:109-116
  • Evidence: Tested on 40 real story batches (data/mix/mix1-train.txt, B*T = 24,576, rest=True) on both trained checkpoints:
      • Stage 1 (exp-mxc-nd1, 12k steps): 0 / 20 hit xs.stride(0) == 0 (32–105 tokens, median 50, ran pass 1; up to 8 passes run).
      • Stage 2 (exp-mxc-nd1-g0, 14k steps): 0 / 20 hit xs.stride(0) == 0 (5–22 tokens, median 14, ran pass 1; up to 7 passes run).
      • Directly visible in build/laps3/out2/tree-s1.log and build/laps3/out2/tree-s2.log: every printed story step has reads 0.000, which SLM.loss only emits when self._reads is non-empty (≥ 1 token ran pass ≥ 1).
  • Impact: Because even 1 token out of 24,576 running pass 1 makes all(s is x for s in xs) False, quick_coda never runs. Every story batch still pays torch.stack(xs) (144 MB fp32), _coda_held, quick_finals, quick_mixed (3C masked attention + 9.4 MB
  mask), 3–4 full (8, B, T, 192) said/h_tok copies, and eager _coda_rows (3.57 ms for 50 tokens — 2× slower than a full 24,576-token compiled coda block at 1.76 ms). This largely explains why 83272a8 only gained ~1.5–2.2% and −0.1 GB in
  build/laps3/out2. (See Part 2 #1 for the exact fix that works for all story and task batches.)
  3. bfloat16 sigmoid saturation (dead zero gradient) in _read_gate_parts (E2) and Overlay.record
  • Where: slm/model.py:1192-1198, slm/memory.py:464
  • Evidence: Verified under torch.autocast("cuda", dtype=torch.bfloat16):
      • self.reads(...) and self.gate(h) output bfloat16, and torch.sigmoid stays bfloat16 (unlike halt and says, which both call wide() per slm/layers.py:22-24).
      • In CUDA bfloat16, torch.sigmoid(6.5) rounds to 1.000000 with exact grad = 0.0 (whereas reads.bias initializes at 3.0). Once a logit drifts ≥ 6.5, both read_cost and straight-through gradients vanish completely. (On CPU bf16, w.sum() in
      _read_gate_parts would also lose precision in bf16; CUDA autocast promotes .sum() to fp32.)
  • Fix: Use wide(self.reads(...)) in _read_gate_parts and wide(self.gate(h)) in Overlay.record (negligible cost on (..., 1)).
  4. Stage-2 interruption / --start-step resume breaks WSD decay and optimizer settings
  • Where: train.py:472-475, train.py:561-563, train.py:637, train.py:643-644, runs/diag/exp-one8.sh:50
  • Details:
      • When exp-one8.sh restarts an interrupted Stage-2 fine-tune (e.g. after a low-RAM kill at step 1000 of 2000) with --resume runs/x-g0/model.pt --start-step 1000 --steps 2000: second flips to False, which halves fall from 0.2 to 0.1 (decay starts
      at step 1800 instead of 1600), sets fresh = True (jumping p_seq from 0.5 back to 0.833), and re-triggers the Stage-2 transition at step 1001 (errors = None).
      • At train.py:563, --start-step calls raw opt.load_state_dict(...) instead of carry(opt, ...) (and skips fits()). If an optim.pt saved on CPU (fused=False) is resumed on GPU, AdamW silently runs unfused; it also silently overwrites a changed --wd.
      • Minor: train.py:534-535 prints "after a warm-up of 100 steps" right before line 572 prints "no warm-up, the rate 0.002 from the first step" (visible in build/laps3/out2/tree-s2.log:4-5); --warmup 0 without restored divides by zero at line 637;
      --kv-heads help text at line 312 still cites 1,003,806 base weights.

  (Minor note on _coda_held: for far tokens running beyond, _coda_held only checks stop on passes 0..7 and falls back to fin, ignoring lstop/onward on passes 8..L-1 — harmless once halt/says converge.)
  ──────
  Part 2: Major Performance & VRAM Gaps Missed by Previous Reviews (All Exact / Equal to Rounding)
  All timings below are measured on the local RTX 4080 (exp-mxc-nd1*, 1,400,104 base weights, V = 8,465, B*T = 24,576, bf16 autocast).

  1. HUGE (Peak VRAM −1.0 to −1.5 GB, Speed −5 to −12 ms/step): Eliminate the 4× 144 MB said/h_tok copies, replace _coda_finals + _coda_mixed with 1-pass coda(held), and compile _coda_rows

  • Where: slm/objectives.py:102-181, slm/model.py:401-489
  • Measured VRAM & timing:
      • Dissecting peak VRAM on real T = 1024 and T = 4096 task batches: forward() peaks at 7.0–7.3 GB, and objective() alone adds +1,646 to +1,856 MB (+1.65–1.86 GB) to peak VRAM!
      • Why: run.h (144 MB fp32) + xs (144 MB fp32) + said = torch.cat((..., h[1:])) (144 MB) + said.index_put(...) for chain=False (144 MB) + said.index_put(...) for chain=True (144 MB, executed outside torch.no_grad(), creating a 144 MB
      IndexPutBackward graph for a no-grad tensor!) + h_tok = torch.where(...) (144 MB) — all live simultaneously while _Head allocates its (8192, 8465) logits/gradients!
      • _coda_rows is never compiled in compile_conv, runs eagerly up to 4× per task step with 8–12 GPU→CPU syncs (nonzero, unique_consecutive, int(count.max())), taking 7.61 ms (Stage 1, ~27.5k rows), 4.59 ms (Stage 2, ~13.8k rows), and 3.57 ms on a
      story batch of just 50 rows. Even on bare=True story batches, the chain=True loop iteration still triggers a wasted .nonzero() GPU→CPU sync.
      • _coda_see's cache is bypassed when compiled (slm/model.py:449: if not compiling and key in self._sees), so quick_mixed rebuilds and materializes the (B*n, 1, C, 3C) = 9.4 MB boolean mask on every step (.expand(B, n, ...).flatten(0, 1) forces a
      B× copy).
  • Bit-exact fix (for coda = 1, the design):
      1. Run one compiled 2C causal coda_with_kv(held, cis, C) -> (out_held, kv) (1.76 ms vs 2.31 ms for quick_finals + quick_mixed, and drops 2 compiled graphs from cold start).
          • Wherever xs[r, b, t] is held[b, t] (99.6–99.9% of story tokens, 83–95% of task pass-0 tokens, AND every halted token's own stop pass!), out_held[b, t] is already the exact coda output — completely eliminating _coda_finals, _coda_mixed, and
          the 3C mask on 100% of story and task batches!
          • Only the small minority of used rows with r != r_held[b, t] go to _coda_rows (which should also be compiled with dynamic=True, and skip chain=True when bare=True).
      2. Never materialize (8, B, T, 192) said or h_tok: assemble the flat (len(found), d) input to _Head directly from out_held, _coda_rows's flat (K, d) output, and h.


  2. HUGE (Task Speed −10+ ms/task-step in both stages, VRAM −~500 MB, and directly impacts the Stage-2 Triton decision): thin_fed scatters 16% active codes back to dense (B, T, 32) filled with 83% fake idx=0, val=0
  • Where: slm/model.py:871-910, slm/model.py:1130-1145, slm/model.py:1189-1199
  • Measured evidence (real Stage-2 task batch 24×1024, K = 3,936 active = 16%, summed over passes r = 1..7, fwd+bwd):
   Operation (7 passes r = 1..7, fwd+bwd)                       │                                       Current dense (24,576) │                                               Sparse (3,936) │                                                       Delta
  ──────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────┼──────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────
   mem.recall vs mem.picked                                     │                                                     14.03 ms │                                                      6.29 ms │                                            −7.74 ms (2.23×)
   sets.loaded vs sets.loaded_pairs (thin_once)                 │                                                      7.63 ms │                                                      5.16 ms │                                            −2.47 ms (1.48×)
   mem.out + _read_gate + where + norm + halt                   │                                                     11.28 ms │                                             10.16 ms (eager) │                      −1.12 ms+ (more compiled + reusing hm)

      • On every pass r = 1..7, the ~20,600 stopped tokens have idx = [0]*32, val = [0]*32, firing 656,000 dummy threads/pass into row 0 of dM.grad's atomicAdd!
      • _read_gate also recomputes self.mem.norm(y) over all 24,576 tokens even though _thin_query just computed self.mem.norm(y[b, t]) (same redundant mem.norm in _rows_step line 1067 vs 1078!).
      • Verified exact in fp64: max_diff = 3.47e-18.
  • Crucial Stage-2 nearby / Triton nuance (tying directly to build/tri/read_share.log:16-23):
      • read_share.log just showed nearby runs 8.0 calls/task-step (12.03 ms fwd + 8.35 ms pairs_bwd = 7.7% of task step, 5.0% of all steps). 7 of those 8 calls are thin_fed passes r = 1..7 pushing 83% fake idx=0 entries through searchsorted + _Pairs!
      • Measured caveat: do not drop in the existing nearby_rows (15.98 ms) or nearby_rows_scatter (20.94 ms) at K = 3,936 — both are slower than dense nearby (15.62 ms) because err[own] copies (3936, 128, 64) = 129 MB/pass (× 7 = 900 MB!). Instead,
      either scatter only the (K, 128) overlap (2 MB) into (192, 128, 128) before @ err (no err[own] copy) or build the fused Triton overlap + @ err kernel on only the active rows for r = 1..7.
      • (Note: we also tested slicing [b, t] before blk.proj inside compiled blocks_rows; it was −3.7 ms slower due to backward scatter-add vs. fused residual, so keep blk.proj as-is.)
  3. HIGH (Speed −6.5 ms/task-step across both stages): Compiled Block.forward falls back to explicit boolean attn_mask=bias (2× slower than FlashAttention lower-right)

  • Where: slm/layers.py:147-151
  • Measured evidence (168 chunks × 6/2 heads × 128×256, bf16 fwd+bwd):
      • eager causal_lower_right: 0.544 ms
      • compiled explicit bias (currently used in all 19 compiled blocks/step!): 1.075 ms
      • torch.compile(causal_lower_right) still fails in PyTorch 2.14, but calling torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, is_causal=True, return_debug_mask=False, scale=1/math.sqrt(self.hd))[0] directly (the exact op
      causal_lower_right dispatches to in torch/nn/attention/bias.py:248, where is_causal=True is lower-right causal) compiles cleanly with fullgraph=True and supports native 6/2 GQA:
      • compiled FA2 native GQA: 0.727 ms (32% faster, max_diff = 7.81e-3 = 1 bf16 ULP) → ~6.5 ms saved per task step across 19 blocks (2 pre + 16 loop + 1 coda), and drops the materialized (128, 256) boolean mask. Guard with q.is_cuda and q.dtype in
      (torch.float16, torch.bfloat16) so CPU/fp64 stays on the standard path.


  4. MODERATE-HIGH (Muon 4.0× faster without torch.compile: 6.18 ms → 1.53 ms): Collapse train.Muon's 12 eager NS loops into 1 zero-padded batch

  • Where: train.py:177-229
  • Details & measurement:
      • train.Muon groups by exact p.shape, leaving 12 separate buckets (~230 eager launches, 6.18 ms/step vs torch.optim.Muon's 8.01 ms and --compile-muon's 4.2 ms). It doesn't even merge transposed pairs ((384,192)+(192,384), (512,192)+(192,512),
      (192,64)+(64,192)), which have identical transposed NS shape and identical match_rms_adamw lr.
      • Because zero-padding a matrix to (192, 512) is mathematically exact for Newton-Schulz (zero cross-talk in XXᵀ, identical Frobenius norm) and all 26 matrices padded to (26, 192, 512) bf16 are only 5.1 MB (~60 µs GPU compute), running one single
      batched NS loop takes 1.53 ms eager (4.03× faster than train.Muon, 2.7× faster than --compile-muon, zero compile overhead; 1-step max|diff| vs torch.optim.Muon = 3.49e-5 from bf16 GEMM tiling). On Colab RTX PRO 6000 (~75–90 ms/step), saving ~4.6
      ms/step is ~5–6% of total step time.


  5. MODERATE (−1.5 to −2.0 ms/task-step): _Head.apply at objectives.py:179 computes and discards all 3 full-vocabulary backward GEMMs under torch.no_grad()

  • Where: slm/objectives.py:177-179, slm/head.py:51-81
  • Measured evidence: _Head.forward unconditionally computes _soft (exp_ + one-hot), g @ low, gz @ lowp.T, g.T @ (z * 0), and (hb * 0).T @ gz even when called inside with torch.no_grad(): with coef = 0!
  • Fix: Check if not any(ctx.needs_input_grad[:3]): inside _Head.forward (or use a 3-line CE-only helper at objectives.py:179) to compute only logsumexp - logit[y]: 2.4×–2.7× faster (3.45 ms → 1.44 ms at K=3000, 0.81 ms → 0.30 ms at K=1000, max_diff =
  0.00e+00).

  6. MODERATE (Closed-Loop Inference & chat.py Speed): SLM.step wastes coda compute on non-head tokens, duplicates pass 7/8 KV in win.fill, and copies constants H2D in given_now

  • Where: slm/model.py:1663-1680, slm/model.py:196-206, slm/cache.py:76
  • Measured evidence (B = 128, n = 64 on RTX 4080):
      • Coda on head=False / partial head: On the last (only) coda block, streams not in head (~80% of tokens in closed_loop and all prompt prefill in chat.py) only need blk.kv(x, cis) filed into win.kv[4], not q, SDPA, proj, or the 384-wide MLP — 1.
      85× faster (0.505 ms → 0.273 ms, bit-exact).
      • Duplicate pass 7 & 8 in win.fill: For every stream stopping before pass 7 (~99% of tokens), left contains both 7 and 8, and left.clamp(max=D - 1) computes blk.kv(x + self.passes[7], cis) twice identically. Copying left == 7 into slot 8 saves
      ~12.5% of win.fill.
      • given_now / fed_next H2D copies: torch.isin(tok, torch.tensor(_TURN, device=tok.device)) allocates 2 H2D transfers per token (0.314 ms → 0.251 ms with inline comparisons).
      • Window.held redundant sync: slm/cache.py:76 runs active[:, 0].nonzero()[:, 0] even when some (few) already is that index tensor.
