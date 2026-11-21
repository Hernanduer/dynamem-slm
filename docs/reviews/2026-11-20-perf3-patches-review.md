# A review of the third speed round's patches (20 November 2026)

Pasted by the user on 20 November 2026 at about 22:30, while the patches' laps ran, with these words: "Take a look at these
and tell me which, if not all, should be fixed, then fix them" (decision D160). The paths are of the timing copies
build/perf4/A, Ds, E, F (the tree at 0b22fae plus each patch of docs/reviews/2026-11-20-design-perf-3.md). The findings as
pasted:

  Findings to Fix / Watch

  1. Patch F (SLM.prefill, harness.run, nearby_run) — 4 issues

  • harness.run permanently turns off prefill once any stream finishes: At build/perf4/F/slm/harness.py:267, many = min(min(len(s.forced) for s in streams) - 1, max_steps - steps) includes finished (s.turn_done) streams whose len(s.forced) == 0. As soon as the shortest conversation ends, many is -1 for the rest of the batch — which is why build/perf4/proof/cl-all.txt only prefilled 343 positions and still ran 146 head=False step() calls. Since a turn_done stream simply feeds PAD (and st["turn"] is EOT/PAD != ASST, so given_run is True and real is False), computing many over [s for s in streams if not s.turn_done] and padding finished streams with PAD keeps prefill active across the whole batch.
  • _prefill misses rope's _GROWN cache and leaks into _ROPE: build/perf4/F/slm/model.py:1836 calls rope(st["pos"], L, c.hd, tok.device), but slm/layers.py:57 only uses _GROWN when start and n == 1. For every L > 1:
      • when st["pos"] > 0, it recomputes float64 trig on the CPU and copies it to CUDA on every chunk;
      • when st["pos"] == 0, it permanently caches (L, hd, device) in the global _ROPE dict (one tensor per unique initial prompt length).
      Extending _GROWN in rope() to slice grown[start:start + n] fixes both.
  • Small edge cases:
      • model.prefill(toks, st) with L == 0 crashes in given_run (toks[:, 0]). Guard if not self.c.fed_once or not toks.shape[1]: return 0.
      • build/perf4/F/slm/harness.py:285-286 drains s.pending after the prefill block. <load> calls from Stream.next_token already drain on their <end> step before the next turn's prefill, so live <load> works, but if on_idle ever queues a set into s.pending at turn start, prefill would run before state["dM"] gets it. Draining s.pending before prefill closes that gap.
      • build/perf4/F/slm/model.py:1869 calls blk.keys(x, cis)[1] on the last coda block (computing and discarding q); blk.kv(x, cis) saves half the coda QKV projection (prefill already allows 1e-13 rounding).
  • Watch nearby_run on CPU (time_cpu.py) and large B, L: build/perf4/F/slm/memory.py:451-474 builds bins of shape (b, L, 4096) and runs cumsum(1) over 4096 keys + two (b, L, P, 32) gathers (67M cumsum elements + 134M gathers at B=128, L=128). If time_cpu.py shows nearby_run bottlenecking, compute initial crowd once from before ((b, P, 32) gather) and cumsum the (b, P, L - 1) pairwise write overlaps instead (32× smaller than (b, L, 4096)). Also prefer scatter_add_ over scatter_ at L467 (safe even if write indices ever repeat).

  2. Patch A (_thin_go, _thin_step, _thin_read, blocks_rows) — size-1 recompiles

  • Unpadded L == 1 / P == 1 on compact, pk, pl triggers extra cold compiles: At build/perf4/A/slm/model.py:1213-1241, quick_thin_step and quick_thin_read are compiled with dynamic=True, which still specializes dim size 1 separately from >= 2. Whenever a batch loads 1 sheet (compact.shape[0] == 1) or 1 active token reads a sheet (len(pk) == 1), Dynamo compiles up to 5 graphs instead of 2 (test_the_thin_passes_compiled_give_the_pass_over_everything only hit L > 1, P > 1). You can already see this in Stage 1: A-s1 dropped to 20k tok/s on step 12100 (vs base 31k) and all-s1 dipped to 199k on step 12200 (vs base 214k) before settling at 233–250k.
  • Two quick cleanups: pass fullgraph=True on quick_thin_step / quick_thin_read at build/perf4/A/slm/model.py:1530-1531 (matching the test), and initialize new = y[b, t] before the loop in blocks_rows (build/perf4/A/slm/model.py:1287-1304) so n_loop == 0 can't raise UnboundLocalError.
  • (Good catch by the worker: cloning stop when stop._base is not None at L1227 cleanly prevents pass-1 view vs pass-2+ non-view recompiles.)

  3. Patch Ds (_Near sync-free gather) — watch D vs Ds in Stage 2

  • _near_bwd runs heavy non-fusable atomic scatters: In build/perf4/Ds/slm/memory.py:166-178, scatter_add(1, wi, ...) and index_add(0, own, ...) run over all 512 × 4096 = 2.1M (K_tile, C * A) entries per tile (~8 tiles × 7 passes = ~117M atomics/step), and because Inductor can't fuse index_select into scatter_add/index_add, it materializes wi (16 MB) and wval[own] (8 MB) per tile and accumulates gw = gw + w across 8 tiles. Wait for out-s2 before choosing Ds over D: _Pairs only touches the ~300k matching pairs, so D (without _Near) may beat Ds.
  • Repeated bf16 → fp32 cast on writes[1]: build/perf4/Ds/slm/memory.py:568 calls wide(writes[1]) on all 7 passes instead of doing wide(val) once in near_units (L546) (which would also save 6 backward fp32→bf16 casts, just like near_pack caches weigh[own, at]). Also a tail tile of size 1 (K % 512 == 1) compiles an extra specialized graph for NEAR["fwd"]/NEAR["bwd"].

  4. Patch E (_Lay, Scan, swap.draw) — _Lay double-copies + a free bonus finding

  • _Lay copies every tensor twice and still makes 4 × n allocations: build/perf4/E/slm/memory.py:50-66 copies the full tensor once in t.transpose(0, 1).contiguous(), then allocates n separate tensors (128 allocations on T = 4096) and copies the full tensor a second time via _foreach_copy_. Passing the 4 (n, B, ...) contiguous tensors + a 0-d chunk index tensor s into quick_write (indexing rows_n[s] inside the compiled graph) would actually remove both the extra copy and the 128 per-chunk allocations.
  • Minor leftover in train.py: build/perf4/E/train.py:665 still calls plan.remap(thoughts) (516k -1s on stories) and plan.remap(sheets) even when not got["thinks"] / not len(held). Harmless (lut[0] == -1), just an extra GPU gather on story batches.
  • Bonus finding noticed while auditing _Lay.backward: _Lay.backward (torch.stack(grads, 1)) relies on autograd's default set_materialize_grads(True) because chunk n - 1's quick_write in SLM.forward(..., deep=True) is dead code — seen.append(dM) happens before the write (slm/model.py:956-963), and deep=True never returns dM. Skipping the s == n - 1 write when deep=True is bit-exact and saves 1 chunk write every step (25% of chunk writes at T = 512).
