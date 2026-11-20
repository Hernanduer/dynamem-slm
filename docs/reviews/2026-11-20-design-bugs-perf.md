# Review of the design's test copy (`runs/diag/code-nd1`): bugs and performance gaps

Pasted by the user on 20 November 2026 in two messages, about 13:13 and 13:16 local, after the design's first run
(`exp-mxc-nd1-g0`). The reviewer is not named. The text is as pasted. The user's words with it:

- With part 1: "I've disconnected colab for now, here are bugs that need fixing; validate they're errors first"
- With part 2: "secondly, performance gaps, mostly in the new cuda code. Just take all of these at once. We'll need a fresh
  run with the bugs fixed + these performance fixes."

What was checked and what was done is in the project records (`tools/pm.sh grep design-192 -k decision,note`).

## Part 1: Things Done Wrong (Bugs & Training Flaws)

### 1. BUG: Muon takes full-size phantom updates on spot, aim, and after during EVERY story batch (50% of training!)

- In SLM._loss + #L2499-L2500, on story batches (keyed = False), idle adds 0 * p.sum() so spot.weight, aim.weight, and
  after.weight receive an exact zero gradient instead of None (a workaround originally written for AdamW weight decay).
- Look at what torch.optim.Muon (_single_tensor_muon) does when grad == 0 and momentum buf != 0:
  1. buf.lerp_(0, 0.05) scales buf by 0.95, keeping the exact same stale direction.
  2. _zeropower_via_newtonschulz divides by buf.norm() — completely erasing the 0.95 decay and re-normalizing the stale
     direction back to a 100% full-size Muon step!
- I verified this directly in your .venv: 5 consecutive story batches move spot/aim/after by 5.04× a full real step with
  zero gradient.
- Fix (1 line): Do not put MUON matrices into idle (when p.grad is None, torch.optim.Muon skips them cleanly with
  delta = 0.0), or keep those 3 small pointer matrices (20k weights total) in AdamW.

### 2. BUG: Stage 2 discards optim.pt and shocks a converged model with a cold-start lr = 2e-3 (and only 400 decay steps)

- In runs/diag/code-nd1/FROZEN:36-39, Stage 2 launches with --resume ... --steps 2000 --lr 2e-3 --muon --wsd 0.2 without
  --start-step.
- Because runs/diag/code-nd1/train.py:487-490 only loads optim.pt when a.start_step is set, Stage 2 wipes out 12,000
  steps of AdamW variance (exp_avg_sq) and Muon momentum (0.95) and immediately blasts back up to lr = 2e-3 (6.7× higher
  than old Stage 2's 3e-4) right as near=True and REACH=24 turn on.
- Also, --wsd 0.2 on a 2,000-step Stage 2 only decays for 400 steps (1600 → 2000), stopping at 0.1 × lr (2e-4) — very
  abrupt for WSD.
- Fix: Restore optim.pt when transitioning Stage 1 → Stage 2 at stable 2e-3 (or run Stage 1 + Stage 2 as one continuous
  run with --reach-from and cooldown over the final ~1,500–2,000 steps down to 0.0–0.05).

### 3. Minor fidelity gaps

- Missing 1/sqrt(d) init scaling: SLM.__init__ still hardcodes 0.02 instead of 0.02 * sqrt(168 / c.d) (0.0187 at d=192).
- Fused Block.qkv in Muon: MUON orthogonalizes [Q; K; V] jointly as one (320, 192) matrix, coupling Q/K/V singular values
  (standard Kimi/Moonlight Muon splits Q, K, V before Newton-Schulz — minor, worth keeping in mind if you ever split q
  and kv).

## Part 2: Big Performance Wins Missing From code-nd1 (All Bit-Exact)

### 1. HUGE: _coda_finals runs and throws away an entire 32,768-token Coda block on EVERY training step!

Look at SLM._coda_finals:

    for blk in self.coda:
        kvs.append(blk.keys(x, cis)[1])
        x = blk(x, cis, self.c.chunk)
    return kvs

With coda = 1:

1. Line 1251 calls blk.keys(x, cis)[1] (computes & discards Q) instead of blk.kv(x, cis).
2. Line 1252 runs a complete full-sequence blk(x, cis, C) (QKV + SDPA + proj + 384-MLP over all 32,768 tokens, eager!)
   and immediately throws x away on return kvs!

- 2-line fix: kvs.append(blk.kv(x, cis)) and if i + 1 < len(self.coda): x = blk(x, cis, self.c.chunk).

### 2. HUGE (50% of training): Story batches still pay full _coda_held + _coda_finals + masked 3C _coda_mixed + 8× xs stack

- On ~99% of story batches (rest = True), every token halts at pass 0 (held == xs[0]), yet:
  - SLM.forward still calls torch.stack(xs) — allocating 8 copies of (B, T, 192) (~100–200 MB)!
  - SLM._loss still runs _coda_held, _coda_finals, and _coda_mixed (which builds a (B*n, 1, C, 3C) explicit boolean
    attn_mask=see, kicking SDPA off FlashAttention's fast is_causal path!).
- Fix: When rest and not ran[1].any(), skip all three and run plain self._coda(xs[0], cis) (bit-identical, fast
  is_causal / causal_lower_right over 2C, zero 3C mask, zero xs stack!).

### 3. HUGE: None of the Coda is compiled in compile_conv!

- SLM.compile_conv compiles _prelude, think, thin_pass, write_gathered, _rows_step, _rows_after, and fed_into — zero Coda
  functions are compiled.
- Compiling _coda, _coda_finals, and _coda_mixed (plus caching _coda_mixed's (n, C, 3C) see mask instead of rebuilding it
  on GPU every step) will recover a large chunk of the Coda's -14% speed overhead.

### 4. Moderate (Task VRAM + backward): _coda_rows runs full autograd on chain-step passes that are only used under no_grad()

- In SLM._loss and #L2398-L2400, _coda_rows builds autograd graphs on ALL used[1:] (and ALL lran passes of 15–24 step
  chains), even though for chain-step passes (step[..., 0] >= 0), h_tok discards said and only reads it inside with
  torch.no_grad(): at #L2419. Running chain-step rows under torch.no_grad() drops unneeded backward work and saved
  activations.

### 5. Moderate (Optimizer launches): PyTorch's torch.optim.Muon runs ~570 eager CUDA launches/step

- Inspecting torch.optim._muon._single_tensor_muon: it loops in Python over all 26 matrices, launching ~22 small kernels
  per matrix (5 Newton-Schulz iterations of 3 GEMMs + norm/div/lerp/add) = ~570 eager launches every step (vs ~3 for
  fused AdamW).
- Fix: torch.compile the Muon step (or batch identical shapes — e.g. 4× (320,192), 4× (192,192), 3× (384,192),
  3× (192,384) — into batched bmm Newton-Schulz). (Worth also timing once on Colab to see exact ms/step vs AdamW's 2 ms!)

(Bonus pre-existing E1/E2 win in _thin_query: mem.norm(y) and mem.q(h) still run over all 32,768 tokens on r >= 1 instead
of just y[b, t] when no_m=True, and mem.recall/nearby run before _read_gate masks 98% of them to 0.)
