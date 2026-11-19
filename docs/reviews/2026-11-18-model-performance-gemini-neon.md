# Model performance review: Gemini Neon, 18 November 2026

Passed on by the user on the evening of 18 November 2026 ("here's the ideas from Gemini Neon this time"), after the
user asked for an Opus review of the same question (D093). The text below is the list as pasted: the words are
Gemini's, unchanged; the bullets, the line wrapping and the layout of the last table were normalized to Markdown. What
was checked, built and measured from it is in the project records (the notes tagged `neon`) and the README. The Opus review of
the same question, made without sight of this one, is `2026-11-18-model-performance-opus.md`.

---

I reviewed the committed tree (c317f4a, 1,003,806 base weights), the project records through N210 / D093, the prior reviews (2026-11-16 Gemini/Fable, 2026-11-17 Opus data
review, Astra/Gemini lists), and ran lightweight CPU-only probes on runs/colab/exp-long1/model.pt (70k) and runs/colab/exp-mxs-g0/model.pt (near=True).
Everything below builds on top of what is already adopted or tested (omitting already-adopted items like kv_heads=2, n_pre=2, fast_crowd, _Pairs in blocks, near from stage 2,
and already-rejected/in-flight options like loop3 at mlp=272, SwiGLU, product keys, stream16, late16, GPU --fast-head, --spell 6, and --own-past).

## 1. CPU & Compute Speed (Inference, Scoring, and Training)

### C1. Lazy, KV-Only Frozen-Pass Caching in SLM.step() (Exact rewrite, 0 weights)

- Evidence (slm/model.py:1498-1502): On CPU (exp-mxs-g0, B=1, 256 realistic task tokens, 1.44 loops/tok, 2.82 ms/tok), eagerly filling the unrun passes left = arange(ran + 1, D + 1) took 137.8 ms out of 721.6 ms (19.1% of total CPU step time)—more than the prelude (16.4%) and almost as much as the loop blocks (22.3%).
- Three wastes inside those 5 lines:
  1. Calls blk.keys(rest, cis)[1], which projects all 6 discarded query heads (320 rows instead of 128: 2.5× wasted matmul) and rotates all 8 heads with RoPE only to throw away 6 (4× wasted RoPE).
  2. Computes slot D (8) separately from slot D - 1 (7), even though passes[left.clamp(max=D - 1)] makes them bit-identical for every token that halted before pass 7 (>99% of tokens).
  3. Eagerly computes all 8 unrun passes on every token even when no later token in the 256-token window ever reaches passes 3..8.
- Fix: Keep frozen x in a (B, 2C, d) ring buffer (172 KB/stream) and lazily materialize pass r >= 1 K/V only when a token enters pass r, using a KV-only projection (qkv.weight[h*hd:], RoPE on g=2 K heads only) in one batched call over unmaterialized slots, sharing slot D - 1 for tokens halted before D - 1.
- Payoff: ~17–18% faster B=1 CPU inference + avoids allocating unused pass KV slabs (saving ~60–75% of KV RAM on prose/short-hop chats).

### C2. Replace Overlay.inside_now()'s Dense (B, 4096, n) Table & O(n²) Crowding (Exact rewrite, 0 weights)

- Evidence (slm/model.py:538-548, slm/model.py:1472-1479): In SLM.step(), inside_now (53.9 ms) + nearby (15.9 ms) = 9.7% of B=1 CPU time. On every single token, inside_now concatenates Python lists (O(n²) copying per chunk), allocates and zeroes a dense (B, 4096, n) float32 table (2.0 MB/stream, 508 MB per step at B=256 in evaluate.py:121-163 closed_loop!), and computes crowding via O(n²) embedding_bag instead of the fast_crowd identity.
- Fix: Preallocate (B, C, ...) chunk buffers (idx, val, g, err) plus one incremental (B, 4096) bins vector (16 KB/stream, updated by scatter_add_ on 32 entries per token). Then:
  - crowd = (bins.gather(1, write_idx[:, :n]) * write_val[:, :n]).sum(-1).clamp(min=1.0) — O(n · 32) instead of O(n² · 32) (up to 64× fewer ops).
  - For nearby(code, ...): scatter pass r's 32 query entries into a reusable (B, 4096) scratch buffer (16 KB/stream, cleared at those 32 indices afterward), gather write_idx[:, :n], multiply by write_val * weigh, and dot with err[:, :n].
- Payoff: ~7–8% faster B=1 CPU step, eliminates the 508 MB peak temporary allocation in closed_loop(B=256), and scales O(n) instead of O(n²).

### C3. Fix the Story-Batch Training Waste (sets=None + --explore story=0.05 + Early-Exit rest) (Training recipe + exact empty-set skip, 0 weights)

- Two measured bugs affecting 50% of all training batches (p_story = 0.5):
  1. All-zero sets computed across all 8 passes (train.py:278-304, slm/model.py:989-1006, slm/model.py:1273): On every story batch (any(used) == False), write_sets still allocates a (24, 4, 4096, 64) (~100 MB) all-zero sets tensor (not None), causing SLM.forward to execute n chunk einsums, 9 _loaded (embedding_bag + index_put) calls, and 8 extra mem.o projections on zeros. Even on task batches, 69–76% of sheet slots are empty -1 padding (23/96 used at T=1024, 30/96 at T=4096), all still evaluated in _loaded (slm/model.py:1041-1049). Passing sheets=None when not any(used) and indexing only load_at >= 0 slots in _loaded is 100% exact.
  2. --explore story=0 breaks rest=True and causes 2.40× over-looping on English (train.py:128-131, slm/model.py:970-972): Because calm=True sets explore=False on 100% of story batches, the halt gate never receives a single gradient update on stories over all 70,000 steps. Measured on exp-long1 (TinyStoriesV2-GPT4-valid, 8×1024, rest=True):
     - Active tokens per pass: r0: 100%, r1: 47.1%, r2: 33.9%, r3: 24.9%, r4: 16.8%, r5: 10.4%, r6: 5.8%, r7: 1.37% (112/8192 tokens).
     - Story loss: 1-loop (thr=0.0): 0.5847 bpc (1.00 loops/tok) vs gate (thr=0.5): 0.5827 bpc (2.40 loops/tok) vs all-8: 0.6612 bpc (8.00 loops/tok).
     - Because 1.37% stay alive at pass 7 (0.66% on exp-mxs-g0), rest=True never breaks early on a single story batch—running all 8 full loop passes + 2.4× _Head rows on half of training for 0.002 bpc, and slowing tell.py/English generation >2×.
- Fix: Set --explore story=0.05 (or 0.10) so the gate actually learns to stop on English text (2.40 -> ~1.05 loops/tok), and on the remaining 90–95% non-exploring story batches cap passes (thr=0.0 or switch to sparse active rows once < 3% active).
- Payoff: ~30–40% faster overall training throughput (cutting story-batch loop blocks ~4×) + ~2× faster English inference + -100 MB VRAM on story batches.

### C4. Active-Row Compaction in Batched SLM.step() + Small Exact Rewrites (Exact, 0 weights)

- Batched SLM.step() lockstep waste (slm/model.py:1434-1480): Measured at B=32, mean loops/token is 1.33, yet SLM.step() executes 3.73 full-batch loop iterations (2.79× wasted compute) because torch.where(on, ...) runs blk.step, mem.query (4096-row matmul + topk), mem.read, nearby, and (at r >= 8) kv[b][:, D].clone() for all B streams even when 1 stream is active. At B=256 (evaluate.py closed_loop), the waste is 5×–7×. Gathering idx_on = active[:, 0].nonzero()[:, 0] for passes r >= 1 eliminates it.
- Dead reread/repoint + duplicate says(h) (slm/model.py:900-917, slm/model.py:1025-1029, slm/model.py:1488-1494): Took 54.6 ms (7.6% of B=1 CPU step time) because SLM.step runs both even on every token's final halted pass (active all False), calls self.says(h) twice, and repoint still runs two place.gathers before multiplying by 0. Short-circuiting on not active.any() / not has.any() saves ~7% on B=1 CPU; in forward, scattering only the ~0.7% active thought/point positions (already precomputed on CPU via pointed(conv)) eliminates 14 full (B, T, 168) masked gather/embedding tensors from backward (~300–400 MB VRAM).
- Fuse mem.o across dM + sets + near (slm/model.py:1002-1006, slm/model.py:1137-1141, slm/model.py:1477-1479): self.mem.o is Linear(64, 168, bias=False). Summing the dv=64 vectors before self.o(...) is exact and cuts mem.o matmuls and (B, T, 168) activations 3× in forward/beyond and 2× in step.
- Cache rope() for start > 0 (slm/model.py:126-141): if start: bypasses _ROPE on every token after position 0, recomputing float64 pow/cos/sin (6.24 ms per 256 tokens on CPU) and issuing a tiny H2D copy per token on GPU. Keep a growable on-device table (doubling chunks of 1024).
- Scoring nearby_rows for r >= 1 (slm/model.py:1005-1006): Already noted in N166 and still unbuilt: on exp-long1 scoring (8×1024), active tokens drop 100% -> 6.5% -> 2.25% -> 1.0% -> 0.5% -> 0.2% -> 0.1% -> 0.07%. Using nearby_rows for r >= 1 cuts scoring near overhead from 13.5% to ~2%.

### C5. Fused Triton Kernel for Overlay.nearby (GPU Training) & Native C/C++ Step Runner (CPU Deployment)

- Triton nearby (slm/model.py:243-310, slm/model.py:556-563): Even with _Pairs in blocks, near still costs 10–14% training speed and +0.4 GB VRAM (N192), because _Pairs.blocks executes 9 .tolist() CPU–GPU syncs/step (#L269) and nearby still saves 8 (192, 128, 128) fp32 overlap matrices (~350 MB). A ~50-line Triton kernel (already shipped with PyTorch 2.14) accumulates sum_k z_t[k] * sum_{s<t} written[s,k] * weigh[t,s] * err[s,:64] directly in SRAM registers (BLOCK_DV=64), removing all 9 GPU syncs, all (N, C, C) matrices, and all BLOCK-sized index arrays (near overhead -> ~1–2% speed, ~0.05 GB VRAM).
- Single-stream CPU deployment (chat.py): Our PyTorch CPU profiler shows aten::mm is only 15.0% of B=1 CPU time while aten::rms_norm alone takes 19.7% (29 µs/call unfused CPU fallback × 36 calls/tok) and ~85% is Python/ATen eager dispatch. A 1-pass token of this 1M-param model is only ~2.34M MACs (~4.7M FLOPs) and the entire base model fits in 4 MB L2/L3 cache (1 MB at int8)—a small C/C++ or AOTInductor step() kernel would push B=1 CPU generation from ~350 tok/s to 2,000–5,000+ tok/s. (Note: testing OMP_NUM_THREADS=1/2/4 on B=1 gave nearly identical 3.5–3.7 ms/tok, confirming it is dispatch-bound, not OpenMP-bound.)

## 2. Memory (Runtime RAM/VRAM & Associative Overlay Capacity)

### M1. Fix Overlay Key Collapse (q_erank = 28–41 / 168, Single R Row Hit by 56% of Tokens!) (0–168 base weights)

- Empirical smoking gun (measured on CPU):
  - exp-long1 (70k): q collapses to effective rank 30.9 / 168 (28.2 / 168 on 200-fact conversations), mean pairwise cosine +0.148, hottest R row hit 50× median (709 vs 14).
  - exp-mxs-g0 (near=True): One single row of R is hit by 55.7% of all tokens (2,280 / 4,096), second row by 30% (1,224), 22.2% of all token pairs have z_i · z_j > 0.2, and crowding spikes to mean 1.82, p90 3.46, max 6.65 (vs 1.00 without hubs), shrinking write steps eta * g / crowd by 3–6× and inflating _Pairs pair counts ~5–10×!
  - Model-free capacity check (K=4096, A=32, C=128, 1 sweep, N=3,200 writes ≈ 500–600 facts):
    - Current anisotropic erank=30 keys: 51.5% exact / 42.8% noisy(0.25)
    - Same K=4096, A=32 with isotropic erank=168 keys: 96.8% exact / 91.8% noisy(0.25) (+45–49 points at 0 extra weights, 0 extra RAM, 0 extra compute!)
    - Signed top-k (top-k of |q @ R.T| keeping sign) even on anisotropic erank=30 at N=1,600: 68.6% -> 82.1% (cancels positive DC drift and doubles directional capacity to 8,192 antipodal half-spaces inside the same 4,096 × 64 dM).
- Fixes:
  1. Batch Key Isotropy Regularizer (0 base weights, 0 inference cost): Add lambda_iso * (q.mean(0).pow(2).sum() + off_diag(q.T @ q / N).pow(2).mean()) on pass-0 write queries q in SLM.loss(), plus a learned q.bias (+168 weights) or mean-centering before F.normalize (slm/model.py:380). Keeps z >= 0 so fast_crowd and fast_near stay exact—while cutting _Pairs matching pairs 3×–5×!
  2. Tight-Frame Orthogonal R (0 weights, 0 compute): Build R from stacked random QR-orthogonal (168, 168) blocks instead of i.i.d. Gaussian rows (slm/model.py:363-364), removing spherical density clumping.
  3. Signed Top-k Codes (optional, 0 weights, test on fresh run): Replace proj.topk with proj.abs().topk preserving signs (using tight upper bound |z_t| · sum_s g_s |z_s| in fast_crowd).

### M2. Static Pass-0 KV Sharing for Loop Passes r >= 1 (Architectural — 0 weights; 4.5× smaller loop KV, ~1 GB less training VRAM, unlocks sparse r >= 1)

- The key observation: At inference (1.09 loops/tok in exp-long1), prompt tokens stop at pass 0, so a thinking token on pass r >= 1 already only attends to other tokens' frozen pass-0 states (x^{(0)} + passes[r]), never their pass-r states. Yet today:
  - SLM.step() allocates 9 KV pass slots per loop block (2,304 KB/stream = 90% of KV cache; 576 MB at B=256) + st["deep"], purely because passes[r] is added before K/V projection (slm/model.py:1168-1170, slm/model.py:1430).
  - SLM.forward() computes and saves 16 full-sequence K/V tensors (8 passes × 2 blocks) in VRAM, which is why flat/split failed in runs/speed/REPORT.md:35-38.
  - Training (p_seq=1.0/0.5) feeds deep-looped prompt K/V to passes r >= 1, creating a train–inference mismatch against 1-pass prompt K/V at inference.
- Design: Pass r = 0 runs standard self-attention (giving every token 4 full blocks: pre[0..1] + loop[0..1]), then projects ONE static (K^{(0)}, V^{(0)}) per loop block from x^{(0)} (without passes[r] on K/V; passes[r] goes only into active queries/residual). Passes r = 1..cap attend causally to (K^{(0)}, V^{(0)}).
  - Invariant: forward == step holds to 1e-7 because x^{(0)} depends solely on pass 0 (same as Overlay writes and SLM.spots).
  - Subtlety to test: On loop[1], s == t currently attends to loop[0]'s pass-r output y_mid^{(r)}[t]; either rely on the residual stream (simplest, 100% fused SDPA) or merge an O(1) self-KV dot product (q_t · k_t^{(r)}) via online softmax.
- Payoff: Shrinks total KV cache 2,560 KB -> 768 KB/stream (640 MB -> 192 MB at B=256), deletes st["deep"] and frozen_kv, drops 14/16 loop K/V projections + saved autograd tensors (~0.8–1.2 GB VRAM), fixes train–inference mismatch, and finally unlocks sparse active-token execution (beyond-style) starting at r = 1 on non-explore / story / scoring passes!

### M3. Sparse Write Gate, Decoupled Write Keys, and Quantized Inference State

- Dead-zone sparse write gate + small --write-cost (0 weights): On a 200-fact probe.py conversation (2,816 tokens), exp-long1 opens g > 0.3 on 970 tokens (~5 writes/fact, writing every byte of 4-letter values!) and g > 0.1 on 1,748 tokens (62% of the conversation); exp-mxs-g0 doubles non-remember write gates (0.066 -> 0.120) with --write-cost 0.0 (train.py:162-163). Replacing sigmoid(gate(h)) with a dead-zone gate ((sigmoid(gate(h)) - 0.1) / 0.9).clamp(min=0) + small --write-cost 0.005–0.01 gives exact zeros (g == 0), which both protects dM at 400–1,600 facts and lets Overlay.keyed (slm/model.py:463-473) drop all g == 0 tokens (2×–4× fewer _Pairs in fast_near).
- Low-rank decoupled write-key offset (+5,376 weights): Now that no_m=True (removing the old M-side objection in N098), pass 0 still forces one vector q = normalize(self.q(h)) to simultaneously read memory for token t AND act as the write key for token t + 1. A zero-init rank-16 residual q_write = normalize(q_read + B(A(h))) (2 × 168 × 16 = 5,376 weights) decouples write addressing from pass-0 reading without touching dM size.
- bf16/fp16 inference state (0 weights): slm/harness.py:133-141 already shows dM loses 0% even at 4-bit quantization (pack_set), yet init_state (slm/model.py:1388-1399) keeps kv, dM, place, spot in fp32 (3.85 MB/stream, 985 MB at B=256). Storing inference state in bf16/fp16 cuts per-stream RAM 2× immediately (1.9 MB/stream), and int8 dM cuts dM 4× (256 KB/stream).

## 3. Overall Intelligence & Architecture (Targeting the Remaining 70k / Complex-Logic / Unseen-English Gaps)

Even at 70,000 steps (exp-long1, 97.4% overall), the real remaining gaps are clear: unseen English wordings (73–76% vs 98.1% trained), multi-key binding under distractors (either two-thing 46% vs 99%, who/color swaps on mixed text, sub 98% -> 88% after 8+ sums, sort middle item 71%), unstable phase-transition onset of number comparisons across 14k runs (N199), un-chained/half-chained tasks (fileq 90.4%, deref/deref_multi 91.6–94.7% despite 100% chain accuracy, concat 91.7%), and runaway / over-looping (chain_multi 53.5 passes; all-8 stories 0.661 vs 0.583 bpc).

### I1. QK-Norm in Attention & RMSNorm + Temperature in the Pointer (+322 weights, ~0% speed cost)

- Why: Neither Block.keys (slm/model.py:161-165) nor SLM.aims (slm/model.py:861) normalizes queries/keys. Pointer scores grow unboundedly (~29–36, N048), and in long distractor-heavy windows (row_probe 8+ sums, either 2-thing passages, who/color on mixed text), high-norm distractor tokens dominate softmax sharpness.
- Change: Per-head RMSNorm(hd=32) on Q and K in all 4 blocks (4 × 2 × 32 = 256 weights, standard in Gemma-2/3 & Qwen-3) + RMSNorm(point=32) on aim and spot with a learned logit scale (+66 weights).
- Expected gain: Stabilizes sharp retrieval under distractors (sub 8+ sums, either, who), reduces run-to-run onset variance on var_if/numq/bigger (N199), and acts cleanly alongside near.

### I2. Orthogonalized repoint Channels + Wider / 2-Head Pointer (0 weights for ortho; +5k–11k weights for wider pointer)

- Why (two structural limits in slm/model.py:843-917):
  1. reread gives slot 0 and slot 1 fixed random orthogonal signed permutations (order/flip, 0 weights, #L653-L656) so they don't collide in x, whereas repoint adds place[first] * aimed[0] + place[last] * aimed[1] in the exact same coordinate frame (#L916)—forcing both operands in add/sub/var_if and both span ends in deref_multi/chain_multi to fight over the same 168 dims (earlier inspection showed aimed[0] rms 0.09 vs aimed[1] 0.31). Applying a fixed signed permutation to end 1 (0 weights, 0 compute!) separates the two read-back ends cleanly.
  2. In either with two things ("The blanket is not with Anne. The cup is not with Anne."), spot compresses a token's context into a single 32-dim vector and aim has 1 head of 32 dims to match two keys at once (thing + name), failing 94/387 passes (N207). Widening point from 32 -> 48 (or 64, +5,376 to +10,752 weights) or using a 2-head pointer (2 × 24, summing/maxing heads before softmax) gives much cleaner conjunctive matching.

### I3. Recurrent-Depth Stabilizers: Input-Injection Skip (beta * x_pre) + Delta-Aware Halt Gate (h - h_prev) (+336 weights, ~0% speed cost)

- Why:
  - Running 8 passes on exp-long1 stories degrades bpc from 0.5827 -> 0.6612, and in reach.txt chain_multi occasionally runs away to 53.5 passes. A weight-tied loop with no anchor back to x_pre drifts when over-iterated.
  - Meanwhile, halt only sees h (168 -> 1), so it cannot directly detect fixed-point convergence or loop stagnation (||h_r - h_{r-1}|| ≈ 0). (Note: Astra raised delta-aware halting in N099, and it was never built or tested.)
- Change:
  1. Prelude anchor (+168 weights): On passes r >= 1, inject self.anchor * x_pre (zero-initialized diagonal vector, standard in Deep Equilibrium / Huginn recurrent-depth LMs) into y, preventing prompt representation drift over 8–24+ passes.
  2. Delta-aware halt (+168 weights): self.halt(torch.cat((h, h - h_prev), -1)) (with h_prev = x_pre at r=0, zero-init on the delta half). Lets the gate immediately recognize when a pass produced no new information (stopping cap-runaways and reducing premature stops on bool_var/every).
  3. Optional per-pass LayerScale (+2,688 weights): Learned (max_loops, 2, d) residual scales on loop attention & MLP outputs (init 1.0), letting pass 0 act as a strong retrieval layer while later passes act as lighter refinement steps without the +34k weight / 2.5% speed cost of --late 16.

### I4. Breaking the Unseen-Wordings Wall (73–76% -> 90%+) & Closing the Final 70k Task Gaps (0 base weights)

- Native Q&A formatting for mix1 (slm/stories.py:51-73): N184 showed mixing TinyDialogues and TinyHelen dramatically lowered held-out English bpc (1.78 -> 1.12, 2.30 -> 1.33), yet unseen task wordings didn't budge (70.9 / 69.8%) because every text—including dialogues and Q&A instructions—was wrapped in "tell a story ..."! Formatting TinyDialogues and TinyHelen instruction pairs natively as <user>QUESTION<asst>ANSWER<eot> teaches the exact <user>..<asst> protocol on hundreds of thousands of real English phrasings.
- Compositional cue-word grammar (slm/tasks.py) + mixed-corpus words.txt + vocab_bias (0 base weights):
  - Replace fixed templates in WORDED with a small compositional grammar (frame × cue synonym × slot order × polite prefix, holding out entire cue words for UNSEEN) to stop surface-trigger memorization ("in what place" 14%, "let me see" 23%).
  - Rebuild slm/words.txt (8,192 words) & slm/pools.txt from mix1 (N184 notes half of mix1 currently falls back to raw bytes!).
  - Add vocab_bias (words,) in vocab.pt (0 base weights, output logits only; still untested from 16 Nov review) so rare/held-out words don't waste semantic dimensions encoding TinyStories unigram rarity.
- Close the last un-chained/half-chained 70k tasks (0 base weights):
  - t_fileq (90.4% on 70k, slm/tasks.py:2070-2082): Give contains (k==3) the exact 2-pass pointer chain that pushed t_cond to 99.1%, and lines (k==0) count's running-count chain.
  - t_deref / t_deref_multi (91.6–94.7% on 70k despite 100% chain accuracy, slm/tasks.py:1358-1365): Add a final pointed step at the resolved number's digits (and avoid repeating the entire 4–7 hop variable chain from scratch for the 2nd digit—point at digit 2 directly!).
  - Bridge Overlay memory + multi-hop logic: Currently memory tasks (remember/recall/lookup) and reasoning tasks (chain/bool_var/every/var_if) are completely disjoint. Adding even a lightweight remember + bool_var/var_if task (facts stored in dM, then reasoned over in the loop) tests and trains true joint memory + thinking.

## Recommended Priority & Cheapest Validation Order

| Priority | Idea | Category | Weights | Cheapest Test | Expected Win |
|---|---|---|---|---|---|
| 1 | C1 + C2 + C4 (lazy KV-only frozen passes, incremental inside_now, active-row compaction in step, skip dead reread/repoint, fuse mem.o, cache rope, sets=None on empty sheets) | CPU + RAM + GPU | 0 | 64-bit exactness tests in tests/test_core.py + CPU/GPU timing laps (no retraining!) | ~30–35% faster B=1 CPU, 3–5× faster closed_loop, -508 MB closed_loop RAM, -100 MB story VRAM |
| 2 | C3 (--explore story=0.05 + fast non-explore story batches) | Training + CPU | 0 | 800-step Colab speed check + 12k+2k run checking story bpc & loops/tok | +30–40% training tok/s, ~2× faster English generation (2.40 -> ~1.05 loops/tok) |
| 3 | M1 + M3a (key isotropy loss + q.bias + orthogonal R + dead-zone write gate / small --write-cost) | Memory + Speed | +168 | 12k+2k run scored with probe.py (100/400/1600 facts) + _Pairs count check | Major jump in 400–1600 fact capacity (erank 30 -> ~150+), 3–5× fewer _Pairs in fast_near |
| 4 | I1 + I2a + I3 (QK-Norm + pointer norm, ortho repoint end-1, x_pre anchor + h - h_prev halt) | Intelligence | +658 | 12k+2k run (eval, reach.txt, lg_probe, row_probe, story all-8 bpc) | Less distractor collapse (either/who/sub), steadier onset of comparisons, no all-8 drift or cap runaways |
| 5 | M2 (Static Pass-0 KV sharing for r >= 1) | Memory + Compute | 0 | 12k+2k scratch test (with & without loop[1] self-KV) | 4.5× smaller loop KV cache, -1 GB VRAM, unlocks sparse r >= 1 in training & scoring |
| 6 | I4 (native <user>..<asst> for TinyDialogues/TinyHelen, compositional WORDED, mix1 words.txt, fileq/deref chains) | Intelligence | 0 | 12k+2k scratch run on unseen2.txt + eval | Closes the 73–76% unseen-wordings gap and remaining 70k task misses (fileq, deref_multi) |
| 7 | C5 (Triton fused nearby for GPU training; small C/C++ step() runner for CPU) | GPU + CPU | 0 | 64-bit check vs table + Colab speed bench / CPU microbench | Cuts near GPU tax from 10–14% / 0.4 GB to ~1–2% / 0.05 GB; ~6–10× faster B=1 CPU |
