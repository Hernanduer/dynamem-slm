# The loop as a chain of thought: Gemini's review (19 November 2026)

The user asked Gemini for help with improving the chain of thought and pasted its answer into the
session at about 23:20, with these words: "Okay, I asked Gemini for help with improving CoT. Put
aside any of the less important runs for this evening, and run these instead. Focus on the
performance improvements first. Don't lose track of these, each one seems valuable and should be
visited unless you can justify it." (decision D125).

The text below is the paste as it arrived (it starts inside the review's first section). Its
numbers are the review's own, measured by it on `exp-mxh-sf-g0`; none is ours until we have
measured it. What became of each item is in the records: `tools/pm.sh show N280`.

```text
  1. Over-expensive: 83.3% of all extra inference loop passes — and 83.7% of all Stage-1 r=1..7 training compute — are spent looping on prompt/tool-output tokens (fed), mostly
  punctuation and glue words ('.', 'the', ' ', 'if', 'is', 'then'). When I forcibly capped fed tokens to 1 pass on exp-mxh-sf-g0 without even retraining, loops/tok plunged from 1.
  338 → 1.056 (cutting 83% of extra passes), while CoT token accuracy stayed identical (99.37% → 99.37%, CoT CE actually improved 0.1563 → 0.1508) and overall answer accuracy
  moved -0.08% (99.29% → 99.21%). Why? Because Overlay writes already happen at r == 0 only (slm/model.py:1231-1246, #L1793-L1799) and pointer keys (place/keys) are frozen before
  r == 0 (#L1206-L1207)!
  2. Under-expensive: Outside of hand-scripted chains, the loop has almost completely shut down (1.001 loops/tok on stories, 1.02 on non-CoT outputs). Even when an extra silent
  pass does help (the hardest 10% of story tokens gain -0.184 nats at r=1), the model almost never takes it — AND SLM.loss compares ce[0] against ce[7] (7.83 > 6.88), which
  actively tells the gate that looping hurt even though pass 1 helped!
  ──────
  ### 2. Honest Readout on Your Prior Loop Proposals
  Your instincts on the loop were remarkably close to what frontier reasoning research ended up doing — where they stalled, it was almost always because of a subtle mechanical
  bottleneck in the training loss, not because the idea was bad:
  • Open cap (--cap 100, D057) + Flexible Stage 1 (--flex, D103): Both clear wins and already adopted (16+ step chains jumped 75% → 95%).
  • Story pass malus / no forced exploration (D098/D099, --calm-cost 0.02): Fixed the immediate story waste (1.001 loops/tok, +12% Stage-1 speed), but created a "one-way ratchet":
  because nothing explores on stories, the gate can only learn to stop earlier, never to spend 1–2 extra passes on genuinely hard prose/dialogue tokens.
  • Letting the model find shorter/novel own chains with a small pass malus (D078/D079/D087): You essentially proposed RLVR (Reinforcement Learning with Verifiable Rewards) /
  thought compression! It plateaued in exp-own-cost-g0 (N156: 92.3% of scripted steps, same as control) for two mechanical reasons:
      1. During a chain, pass r is trained to output thought token step[r], not the final answer y. So ce[r] against y is huge until the end — halt literally cannot see an early
      shortcut.
      2. reread uses greedy argmax (slm/model.py:1056), which has zero gradient and never explores an alternative shorter thought path to discover it still works.
  • Intent-naming first pass (D101, code-gi): Your diagnosis was right (unseen phrasings shot up 4→73% on gives, 22→91% on var, 39→94% on with when the keyword matched), but
  forcing a discrete spoken word on pass 0 taxed 96% of turns (even easy ones) and collided with REACH=7. You want that routing to be silent/latent (or conditional on uncertainty),
  not a mandatory spoken pass on every turn.
  ──────
  ### 3. Fresh Ideas: Cutting the "Over-Expensive" Parts

  (Acknowledging what's already in flight: --static-kv in exp-mxb-m2 (N249) and o-sp's exact sparse r>=1 (T1) / fast beyond (T3) in build/es1/ — the ideas below complement and
  multiply those rather than duplicating them.)
  #### E1. Stop Looping on fed (Prompt / Tool-Result) Tokens — 0 weights (Biggest immediate win)
  • What happens now: In train.py:391-408, explore forces all 8 passes on fed tokens (~think, 83.7% of a task batch) for 100% of the first 40% of training and 50% after, and SLM.
  loss trains halt on predicting the user's next word (w = ctx_weight = 0.25). At inference (slm/model.py:1758-1811), prefill runs those extra passes too even though head=False
  throws the logits away.
  • Change: Cap fed positions (~think) at 1 pass (r = 0) — both in explore/halt during training and during prefill in step() (keep <asst> and all output-predicting positions
  mask[:, 1:] > 0 fully looped!).
  • Payoff: Combined with T1 (sparse r >= 1) and --static-kv, passes r = 1..7 in Stage 1 drop from running on 100% of tokens to ~16% (think only) — a massive Stage-1 speedup, plus
  ~20% fewer total inference loop passes (1.34 → 1.06) and cleaner prompt KV caches.
  • Cheap test: 2,000-step Stage-1/fine-tune check (R003), watching passage and /far memory closely to confirm 1-pass prompt encoding loses nothing on comprehension.

  #### E2. Skip Overlay Lookup on Pure-Reasoning Loop Passes — +169 base weights

  • What happens now: Every single pass r = 0..23 in forward, beyond, and step runs the full Overlay query (168×4096 + topk(33)) + dM read + nearby. Yet logic and english score
  97.0% / 96.8% with overlay completely off — a 20-step arithmetic or logic chain pays 20 memory lookups it never uses.
  • Change: Keep r == 0 always querying Overlay (needed for writing dM and initial fact retrieval). For r >= 1, add a 1-unit gate need_mem = Linear(d, 1) (+169 weights) trained
  with a tiny L1 cost (e.g. 1e-3). In sparse beyond and inference step, when need_mem <= 0, skip mem.query + read + nearby completely.
  • Payoff: Cuts per-step compute in long multi-hop chains (beyond and inference) by roughly 35–45%, while still allowing multi-hop memory lookups (lookup, recall) to open the
  gate when needed.

  #### E3. Prelude → Loop → Coda (1 pre + 2 loop + 1 post) for Cross-Token Thought Sharing — 0 net weights

  • What happens now: Today's layout is 2 pre → 2 loop → Head. Because training runs pass r in parallel across all T tokens, token t at r = 0 only attends to token t-1's pass-0 KV
  — never to token t-1's finished post-thought state! So when <asst> finishes a 6-pass chain for a multi-digit number or multi-word answer, the next output token starts nearly
  blind to <asst>'s internal scratchpad and often has to run redundant passes of its own.
  • The modern fix (Huginn / Geiping et al., 2025): Almost all recent recurrent-depth transformers use a Prelude → Recurrent Core → Coda split. Moving pre[1] after the loop (1 pre
  → 2 loop → 1 post, 0 extra weights, 0 extra FLOPs on 1-pass tokens) means post runs once on every token's final post-thought state x_final:
      • Token t (even on a 1-pass token!) attends directly to <asst>'s and t-1's completed thoughts while staying 100% parallel in forward().
      • It also decouples the loop's internal "thinking space" from the final "next-token logits" space (so the loop doesn't have to keep its residual looking like a next-token
      embedding at every step!).
  • Caveat to verify: Because spot/place pointing currently reads after 2 prelude blocks (slm/model.py:1206), a 2k probe should verify whether 1 prelude block keeps chain/repoint
  sharp (if not, a slim post block with smaller MLP is an alternative within the ~1M budget).
  ──────
  ### 4. Fresh Ideas: Fixing the "Under-Expensive" Parts & Making Looping a True CoT
  Right now, slm's loop is a great compiled state machine for scripted recipes, but not yet a general thinker: when it meets an unfamiliar phrasing or an outside benchmark (bAbI
  3.5%, ProofWriter 33%, StepGame 0%), it has no way to think without a memorized pass-by-pass script. These four ideas target that directly.

  #### U1. Fix Halt Myopia + Break the Story Ratchet (Uncertainty-Triggered Exploration + PonderNet) — 0 weights

  Two small, zero-weight changes to SLM.loss:
  1. Compare to the best future pass, not ce[-1] (pass 7):
      • Right now gain = ce[r] - ce[-1]. On hard story tokens we just saw ce0 = 6.88 → ce1 = 6.70 → ce7 = 7.83. Comparing to ce7 tells halt that looping hurt, hiding the real gain
      at pass 1!
      • Fix (PonderNet / Expected-Loss Halt — Banino et al.): Instead of a brittle binary rule gain <= 0.1, treat λ_r = sigmoid(halt(h[r])) as the probability of stopping at pass
      r, giving an exact stopping distribution pᵣ = λᵣ ∏_{j<r}(1 - λⱼ) over passes. Train halt directly on:
                     detach
    ℒ     = ∑ pᵣ · CE       + β · 𝔼ₚ[r]
     halt   r        r

     In plain English: **`halt` simply picks whichever pass minimizes `loss + β × passes`!** Here `β` (say `0.03–0.05` nats/pass) is a single clean "price of a thought" knob. If
  pass 1 saves `0.18` nats and pass 7 drifts worse, PonderNet automatically puts probability mass on **pass 1** and stops there!

  2. Uncertainty-triggered exploration on open text (breaks the one-way ratchet cheaply):
      • Instead of --explore story=0 (never learn to think on prose) or story=1 (waste 8 passes on "the" and "."), run pass 0 on all story tokens, then only explore r = 1..2 on
      the top ~10% highest pass-0 entropy/loss tokens (using sparse T1).
      • Cost: only ~15% of 1 extra pass on story batches. Payoff: passes 1–2 actually learn to refine hard open-text predictions, and halt gets a two-way signal — staying at 1.00
      on easy prose while actually taking 1–2 silent thinking passes on genuinely ambiguous reasoning/dialogue tokens.
  #### U2. Latent Thinking + Differentiable Self-Feeding (Coconut / Soft-CoT Hybrid) — 0 weights
  Right now, reread and repoint have two rigid constraints:
  • Training is 100% teacher-forced (given gold words/positions), so the model never gets a gradient through its own thought choices (argmax blocks gradients).
  • Past pass 7, SLM.onward forbids continuing unless says[..., 0] > 0 — it is literally illegal to think silently past pass 7!

  Three progressive upgrades (all 0 extra weights):

  1. Stage-2 Chain Step-Dropout ("Latent Internalization", inspired by Coconut / iCoT-SI): In Stage 2, randomly mask out the discrete thought supervision on ~20–30% of
  intermediate chain steps (step[r] = -1, given[r] = -1). The model isn't told what word to say on that pass and gets no teacher-forced reread embedding — it has to carry the
  intermediate state silently in its 168-dim residual and is graded on the rest of the chain and final answer.
      • Why it helps: Compresses bookkeeping micro-passes (not false → true, redundant carry steps) into silent continuous thought, and trains passes r >= 1 to reason without
      needing a spoken vocabulary word at every hop.
  2. Soft / Straight-Through Self-Feeding in Stage 2: On a fraction (e.g. 25–50%) of Stage-2 chains, replace teacher-forced given in reread with Straight-Through Gumbel/Softmax
  (one_hot + probs - probs.detach() against feeds[k], and similarly soft attention weights with straight-through argmax in repoint).
      • Why it helps: Closes the train/inference gap (the model recovers from its own imperfect thoughts) AND finally lets gradients from the final answer flow back through
      earlier thought choices!
  3. Allow silent passes in onward once PonderNet β is in place: Once every pass has a smooth per-pass cost β (and convergence-aware halt below), remove the & says lock in onward
  so unfamiliar problems can take silent latent passes beyond pass 7 when halt says it isn't done.
  #### U3. Making Your "Shorter / Novel Chains + Pass Malus" Idea Actually Work (Mini-RLVR / GRPO-lite) — 0 weights
  Because slm/tasks.py already has exact programmatic ground truth for every task, you have a built-in RLVR gym (the exact paradigm behind DeepSeek-R1's emergent CoT, at 1M-
  parameter scale where rollouts take milliseconds!).
  • How to run it as a short Stage-3 fine-tune (from a converged checkpoint like exp-mxh-sf-g0):
      1. Pick a slice of reasoning turns (add, sub, chain, bool_var, deref — and eventually un-scripted reasoning tasks where you don't write any gold chain!).
      2. Turn OFF step[r] / says imitation loss on those turns, and sample K = 4 stochastic rollouts per question (small temperature T ≈ 0.7 on halt, says, reread thoughts, and
      repoint pointers).
      3. Score each rollout purely by outcome + speed:

    Rₖ = 𝕀[answer exact] - α · passesₖ

  4. Apply a simple group-relative policy gradient (GRPO: advantage Aₖ = Rₖ - meanⱼ(Rⱼ)) to the log-probs of the halt/says/reread/repoint decisions — reinforcing the shortest
  correct trajectory and penalizing wrong or bloated ones, alongside normal supervised batches as an anchor so nothing regresses.

  • Why this works where exp-own-cost-g0 didn't: Sampling (K=4) actually tries shorter and novel thought sequences, and outcome-only reward directly rewards any shortcut that
  still nails the answer — without fighting a per-pass step[r] imitation loss!

  #### U4. Small Architectural Upgrades for Time-Invariant, Non-Drifting Deep Loops — ~336 base weights net (actually saves 672 weights!)

  Three tiny structural cleanups in slm/model.py:1229-1260:

  1. Collapse passes[0..7] into 2 vectors (pass_0 + shared pass_think, saves 1,008 weights): Right now passes[0..7] are 8 separate learned embeddings and r >= 8 repeats passes[7].
  That ties skills to fixed pass indices and creates a seam at pass 7→8. Using pass_0 for "initial read" and one shared pass_think for every r >= 1 makes the loop truly time-
  invariant, so a reasoning step learned at pass 1–2 transfers identically to pass 20.
  2. Prelude Residual Anchor (x_pre injection, +168 weights — Opus A3 / Huginn): Adding alpha * x_pre (one learned vector alpha of size d=168) at the start of each loop pass
  prevents the state from drifting off-manifold over 10–50 passes (directly fighting the 1.80 → 3.54 drift we measured on stories).
  3. Convergence-Aware Halt ([h_r, h_r - h_{r-1}], +168 weights): Right now halt(h_r) can't see whether pass r actually changed the state. Giving halt the step delta h_r - h_{r-1}
  lets it directly detect "my state converged → stop" vs "still updating → keep going", curbing the 50-pass cap runaways (chain_multi 53.5 in reach.txt).
```
