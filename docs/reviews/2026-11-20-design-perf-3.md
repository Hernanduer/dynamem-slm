# A third review of the design's speed (20 November 2026)

Pasted by the user on 20 November 2026 at 21:20, with these words: "Have these investigated same as the prior performance
improvements. Run them after the vload task, we'll hold off on the define task until after these performances are run (1k
token tests.)" (decision D157). The line numbers are those of the tree at e53a0bf. The review follows as pasted.

---

 1. Exact Speed & Host-Overhead Wins (Zero Model Change)
  A. Fuse the thin_fed tail + sparse norm/halt + skip the last loop block's (B, T, d) scatter
  Files: slm/model.py:943-986, slm/model.py:1206-1268
  On every thin_fed pass r = 1..7 (~16% of tokens active), three avoidable costs still run 7× per task step:

  1. Dead last-block scatter in blocks_rows: At L1257-L1260, the last loop block (loop[-1]) still runs y = y.index_put((b, t), ...) — cloning and scattering into a full (B, T, 192) (~19 MB) tensor — only for _thin_query (L1213) and _thin_read (L1237)
  to immediately gather y[b, t] back out. Nothing else reads y. Returning yk (K, d) directly eliminates 7 full (B, T, d) clones/scatters forward and backward.
  2. Dense norm and halt over all 24,576 tokens: Lines L984-L985 still compute self.norm(x) and self.halt(h) on all 24,576 tokens after _thin_read, even though 84% of x is untouched since pass 0 (fed_into only modifies active tokens, which are always a
  subset of thin). Computing hk = self.norm(newk) and self.halt(hk) on (K,) alone and index_put-ing into h and stop — exactly as _rows_pass already does at L1312-L1313 — is bit-exact and removes 84% of post-pass norm/halt work.
  3. Compile _thin_read + cache own, at: _thin_read (L1217-L1240) is still completely eager (~25 fwd + ~50 bwd launches × 7 passes ≈ 500 launches/step) and recomputes own, at on all 7 passes even under thin_once. Cache own, at in going, and in Stage 1
  (near is None) fuse blocks_rows → _thin_query → _thin_read → sparse norm/halt into one compiled graph (just like _rows_step at L1136-L1158); in Stage 2, compile the post-nearby_at tail.

  B. Stop padding records/xs to D = 8 on story batches + score says only on used rows

  Files: slm/model.py:908-915, slm/model.py:1025-1026, slm/objectives.py:160-272

  • Story batches (rest=True, 50% of training): Usually ~10–100 tokens run pass 1 and stop by pass 2–3. Padding records and xs out to D = 8 at L912-L914 breaks the all(s is x for s in xs) shortcut at L1026, triggering two 151 MB torch.stack copies (h
  and xs = 302 MB fwd + 302 MB bwd gradient reductions) and forcing objective() to scan 8 × 24,576 = 196k slots across _coda_held, used, found, ce, halt, and says even though passes r..7 have ran=False and explore=False. Because objective() already
  parameterizes R = len(h) (slm/objectives.py:160) and opened=True (cap > max_loops), breaking without padding records/xs is bit-exact and cuts story-batch stacking and objective work by 3–4× (and when r == 1, h/stop/ran avoid stacking too).
  • Task batches (says): slm/objectives.py:271 runs model.says(h[:n]) and BCE over all 8 × 24,576 = 196k rows, then multiplies ~80% of them by m = 0 (used[:n]). Scoring says only on the already-gathered slot-0 used rows cuts 75–80% of says compute and
  activation memory, bit-identically.
  C. Drop r from _coda_rows's grouping key (with a tile cap)
  File: slm/model.py:521-559

  Line L521 sorts rows by ((r * B + b) * n + t // C) — yet r is never even passed to _coda_rows_run. Every pass of every token in (b, chunk) attends to the exact same held KV window win (2C, g, 2*hd), and own = torch.eye(M) (L549) already isolates
  every row in a group from every other row (even for coda > 1).

  Including r inflates G by ~7× (up to ~1,300 groups plus tiny 1-row late groups), duplicating win 7× (~40 MB gather forward + 7× backward scatter into kvs) and padding tiny groups up to the single largest M. Grouping by b * n + t // C alone — and
  splitting any oversized chunk group into fixed tiles via slot // 64 so one dense chunk never pads the rest — is exact and cuts G and win traffic by 3–5×.

  D. Stage 2 near speedups: chunk-packed nearby_at, half-work symmetric inside, and sync-free nearby_at
  Files: slm/memory.py:103-115, slm/memory.py:370-379, slm/memory.py:453-466

  1. Chunk-packed nearby_at (zero-risk exact win): Currently nearby_at (L464-L465) allocates a (192, 128, 128) float32 tensor (12.6 MB, 84% zeros), multiplies full * weigh over all 3.15M elements, and runs dense (192, 128, 128) @ (192, 128, 64) on all
  7 passes (~175 MB saved for backward). Under thin_once, (own, at) is fixed across passes 1..7: pack active tokens by chunk once at pass 1, multiply both * weigh[own, at] before scattering into (G_act, M_act, C), and run (G_act, M_act, C) @
  err[active_chunks] — ~3–4× less GEMM FLOPs and activation VRAM with no err[own] copy.
  2. Half-work Overlay.inside: At L372, both (z_s · z_t) is strictly symmetric, yet overlap(..., at=None) computes both triangles. Passing at = torch.arange(1, C + 1, device=idx.device).repeat(N) computes only the lower triangle (s <= t, since
  searchsorted counts writes strictly < key * C + at, and (key + 1) * C stops before the next key's writes) and reconstructs both = low + low.tril(-1).transpose(-1, -2) — half the _Pairs work forward and backward.
  3. Eliminating the 7 Stage 2 _Pairs.blocks host syncs (to time): _Pairs.blocks (L111) calls .tolist(), stalling CPU↔GPU 7 times per Stage 2 task step inside nearby_at even though K ≈ 3,936 only produces ~300k pairs (14× below BLOCK). Testing a torch.
  compile K-tiled gather (dense = zeros(K_tile, 4096).scatter(...), 8 MB L2-resident, fused with int16 widx[own] — 3 MB total, never materializing (K, C, A) or err[own]) removes all 7 syncs and lets the entire Stage 2 _thin_read fuse into quick_thin.

  E. Remove Overlay.plan's 128 .clone() launches + offload main-thread CPU batch scans + skip dead swap.draw scatters

  Files: slm/memory.py:528-529, train.py:646-652, slm/data.py:35-48, slm/swap.py:118-125

  • Overlay.plan clones: On T = 4096 (n = 32), lay = lambda t: [x.clone(...) for x in t.unbind(1)] (slm/memory.py:528) runs 128 eager .clone() launches forward + 128 backward copies just to avoid storage-offset guards in quick_write. Passing the 4 (n,
  B, ...) contiguous tensors (t.transpose(0, 1).contiguous(), 4 launches total) plus a 0-d chunk index tensor s into quick_write (indexing rows_n[s] inside the compiled graph) keeps 1 graph for all s, n, B and deletes ~250 eager launches/step on T =
  4096 (and compiling plan removes the eager crowding/scale launches too).
  • Main-thread CPU scans: At train.py:646-651, the already-saturated main Python thread synchronously runs 8 CPU scans (chunks_used, pointed, loads, story, afar, rest, quiet, and fed over up to 1.8M int16s) before every GPU launch while the 4
  DataLoader workers idle at ~9% CPU (N283). Computing those pure batch-metadata fields inside Batches.__iter__ (slm/data.py:35-48) overlaps them completely with GPU execution with zero change to draws or numbers.
  • Dead swap.draw scatters on stories: On 50% of steps (rest=True), thoughts is all -1 (516k elements) and load_at is all -1, yet swap.draw (slm/swap.py:118-125) still allocates two (B, 9217) buffers and scatters 516k -1s into SPREAD columns. Passing
  thoughts=None, sheets=None, load_at=None when rest is bit-identical.

  F. Inference (SLM.step / harness.run): chunked SLM.prefill for forced tokens

  Files: slm/harness.py:259-277, slm/model.py:1654-1787
  The recent rounding tweaks to SLM.step timed slower because single-token stepping is dominated by per-token Python/dispatcher overhead (~100 tiny ops/token). Because fed_once=True guarantees every forced token (prompt or tool result prior to
  <asst>/<end>) runs pass 0 only, any within-chunk run of L forced tokens (every user prompt and tool result in chat.py / Session.send, and synchronized prompt runs in evaluate.closed_loop) can be ingested in one batched SLM.prefill(toks, st) call — 1
  prelude, 1 pass-0 loop, 1 batched win.fill, 1 coda KV write — collapsing L sequential step() loops into 1 without needing the paused CPU compiler.
