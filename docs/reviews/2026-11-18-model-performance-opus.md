# Review of the model's compute, memory and architecture, 18 November (Opus)

Scope: the tree as committed (`git log -2`: the base model of 1,003,806 base weights that `train.py` builds with no options), `slm/model.py`, `train.py`, `slm/data.py`, `evaluate.py`, with `slm/tasks.py` read only for what the batches hold. The question: what makes the model cheaper, or better per unit of cost, in compute, memory and architecture. Line numbers are `slm/model.py`'s unless another file is named.

Method. Every number marked *measured* was taken for this review on the home RTX 4080, from the tree's own classes (nothing in the repository was changed: the prototypes patch the classes in memory), in 16-bit autocast with the compiled pass, as `train.py` trains. The card was shared with other sessions all evening (an engine job held it at 90-100% for long stretches, and the host's load average was 8-11 on 16 cores), so every timed lap first waited until no other work was on the card (`wait_free` in `build/review-perf/common.py`: utilization under 10% for three seconds, no other process's memory beyond the idle 1.1 GB), and each lap records what else was on the card when it ended; the later benchmarks take a lap again when another process came onto the card during it. I give the least over laps, and the lap-by-lap values where they spread. The host was never free: steps that are bound by the host (section 2, C2) are noisier than the others, ±10% between laps.

Everything is in `build/review-perf/` (not tracked):

| file | what it is |
| --- | --- |
| `common.py` | the model as `train.py` builds it, fixed batches of the training stream, one training step exactly as `train.py` takes it |
| `prof.py`, `prof-*.log` | torch.profiler over whole steps: GPU kernel time by labelled region (forward) or autograd node (backward); host time, kernel launches |
| `shapes.py` | which tensors the costly backward nodes work on |
| `patches.py` | the prototypes of the exact changes below (`apply("head", "slot", "sets", "nearrows")`), applied to the classes at run time |
| `check.py` | the prototypes against the tree in 64 bits on the CPU: the training loss and every gradient, with sets loaded, two slots, places pointed at, a cap (so `beyond` runs), and with `NEAR=1` the read inside a chunk |
| `stepbench.py`, `step-*.log` | whole training steps with the prototypes switched on in turn, laps alternating between variants |
| `head.py`, `topk.py`, `attn.py`, `score_mem.py`, `workers.py` | the loss head, the key expansion's top-k, the chunked attention, scoring memory on the CPU, the loader's host memory |
| `queue*.sh` | the order the GPU measurements ran in |

Two settings were measured. **First stage**: 8 task batches of the training stream (seed 5; two of each length 512, 1,024, 2,048, 4,096; 24,576 tokens each) and 4 story batches, on the base model with the 8,192-word list (`slm/words.txt`, what the retrain uses), untrained (seed 0), at `p_seq` 1, which is the first 40% of a run from scratch: every task token runs every pass. An untrained gate stops no token, so these story batches run every pass too. **Second stage**: the same kind of batches made with chains of up to 24 steps, on a trained model in its second stage (`runs/colab/exp-mxs-g0`: 4,096 words, the read inside a chunk on), at `p_seq` 0.5. In both the weights are held still (learning rate 0), so every variant steps the same model.

## Summary

In the first stage, the transformer blocks are about a sixth of a training step's GPU time. The rest is machinery around them: the loss head over 8,463 tokens at every pass (38%), the memory sets a batch might load, carried as a dense (rows, 16 sets, 4,096 keys, 64) tensor that is three quarters empty, the overlay's read and its gradient, the key expansion's top-k. In the second stage the step is bound by the host instead: the passes past the eighth, run for about 30 tokens a batch, cost a third of a task step.

Three exact rewrites (C1, C3, C5), each checked against the tree in 64 bits (the loss equal to the last digit, gradients to 4e-16), take a first-stage task step from 347 to 238 ms (-31%) and a half-task, half-story mix from 83k to 123k tokens a second (+48%), with the peak from 5.99 to 5.41 GB. With a fourth (C2, change 1), the second stage's task steps go from 384 to 337 ms (-12% by the least lap; the laps spread ±10%) and its story steps from 166 to 144 ms (-13%). None of them touches a weight or a number the model computes beyond rounding. The largest cost left that I could not remove by an exact rewrite I built is the second stage's passes past the eighth (C2, change 2: compile them; not built).

| # | group | finding | effect | evidence |
| --- | --- | --- | --- | --- |
| C1 | compute, memory | loss head: the softmax chain between its two products as one compiled kernel | head 114 -> 47 ms at 196,608 rows; first-stage task step 335 -> 262 ms (-22%); peak -0.64 GB | measured; exact to rounding |
| C2 | compute | second stage: the passes past the eighth (`beyond`) cost 135 of 400 ms of a task step, 62 of it the read inside a chunk; (1) that read done by direct key matching for those few tokens, (2) one `beyond` pass compiled | (1) task step -9% by the least lap (noisy), with C1, C3, C5: -12%; (2) up to about 70 ms more, not built | ablations measured; (1) measured, exact to rounding; (2) untested |
| C3 | compute | memory sets: compact the batch's (rows, 16, 4,096, 64) set tensor to the sets it loads (27% of the slots) | first-stage task step 347 -> 319 ms (-8%) | measured; exact to rounding |
| C4 | compute | words scored in their 64 dimensions, once C1 is in (the old `--fast-head`) | head 47 -> 32 ms at 196,608 rows (about -15 ms a first-stage task step) | measured on the head alone; exact to rounding |
| C5 | compute | the second slot's reshuffle only on that slot's rows, by a gather | a few percent (-2% by the least lap; the laps spread 5-10%) | measured; exact (bitwise in 64 bits) |
| C6 | memory | scoring over full logits: `text_loss`'s cross-entropy over every position | about 1.9 GB of peak host memory a batch of 32,768 tokens on the CPU | measured at a quarter of the batch; change exact, not built |
| C7 | compute | the key expansion's top-k (5% of a first-stage step) | no exact saving: k = 32 or 32-bit scores are no faster | measured (micro) |
| C8 | compute | the chunked attention as FlexAttention | none clear: 0.67-1.50 against 1.12-1.24 ms a block | measured (micro); do not build now |
| C9 | compute | the overlay read's gradient added into one buffer for all passes | slower (26 against 24 ms of GPU time a step) | measured; do not build |
| A1 | recipe | fed tokens: the token loss's gradient at one sampled pass, forward-only cross-entropy at the others (the gate's targets need only the number) | head 47 -> about 27 ms at `p_seq` 1 | cost from measured parts; untested in training (approximation) |
| A2 | architecture | one unit a block (32 blocks of 128) in place of a global top-32 | about -14 ms a first-stage step (5%); recall unknown | cost measured; untested in training |
| A3 | architecture | the prelude's state put back in at every pass (input injection) | unknown; aimed at passes far past eight | untested (published work); 1,344 base weights |

No correctness bug found (section 5). Not new here and so not ranked: story batches run all eight passes over every token whatever the gate says (Gemini Neon's C3, confirmed by the main session, N212). My second-stage story numbers include that cost and do not separate it.

## 1. Where a training step's time goes (measured)

### First stage

torch.profiler over six task batches at `p_seq` 1, compiled pass, the card free. The first run laps at 82.8k, 82.7k, 82.9k tokens a second without the profiler, 296 ms a step, 267 ms of it GPU kernel time; its log was overwritten by a disturbed run, and the same profile run again later (`prof-tree-task-p1-host.log`, the host busier: 352 ms a step) gives 267.9 ms of GPU time and the same parts to within 1-2%. GPU time by region of the forward pass or by autograd node of the backward pass, and which tensors those nodes work on (`shapes.py`):

| part | ms a step | share | what it is |
| --- | --- | --- | --- |
| loss head (`_Head`) | 102.0 | 38.1% | logits of 196,608 rows (8 passes x 24,576 tokens) against 8,463 tokens, widened to 32 bits, log-softmax, `exp_`, `scatter_add_`, narrowed to 16 bits, two products. Of it: softmax 22, exp 22, the 16-bit copy about 22, the 32-bit copy about 21, the products about 28 |
| the compiled pass, backward | 28.6 | 10.7% | the two loop blocks and the memory's query, every pass |
| the compiled pass, forward | about 15 | about 6% | no labels inside a compiled graph: its Triton kernels and the `mm` of `q R^T` |
| `EmbeddingBagBackward0` | 22.5 | 8.4% | the overlay read of every pass, a dense (B, n, 4,096, 64) gradient each pass: 13.8; the memory sets read every pass (`_loaded`, (B, 16, 4,096, 64) at 4,096 tokens): 6.9 |
| top-k of the key expansion | 14.8 | 5.5% | `topk(33)` of 4,096 a token a pass, radix select |
| `ToCopyBackward0` | 13.6 | 5.1% | the memory sets cast to 16 bits by the `einsum` of every chunk (line 990) and their gradients added up: tensors of (6, 16, 4,096, 64) at 4,096 tokens |
| `IndexBackward0` | 11.2 | 4.2% | `self.slot(hs, 1)` over all 196,608 rows: a sort-based scatter of 33 million numbers |
| `ViewBackward0` | 10.9 | 4.0% | the eight passes' overlay gradients added up, (B, n, 4,096, 64) each |
| prelude, writes, feed, pointer, sets written, the rest of the loss | 1-3 each | | |

The two loop blocks, run eight times, and the prelude are about a sixth of the step; the head is two fifths. The memory sets cost about as much as the blocks: the eight batches load 20-37 sets out of 96 slots each (204 of 768). An ablation that drops the sets altogether (not a training step: nothing is loaded) puts the whole set path at 50 ms of a 258 ms step once C1 and C5 are in (`step-p1.log`, `nosets`). The host adds about 30 ms a step of waiting on top of the GPU's 267 ms when it is free.

After C1, C3, C5 and C9 (`prof-patched-task-p1.log`) the same batches take 206 ms of GPU time a step (-28%): the head 39 ms, the compiled pass's backward 29, C9's read backward 26 (which C9 makes worse, below), the top-k 24 (it measured 15-24 ms in different runs), the `mm` 15. With less GPU work the host's share grows: that run's laps were 286 ms a step against 206 of GPU time.

### Second stage

On the trained model with the read inside a chunk and chains of up to 24 steps (`prof-trained-stage2-task.log`, `-host.log`): a task step takes 425-494 ms of which 249-282 ms is GPU work; the card waits for the host for 40-50% of the step. The host launches 15,300 kernels a task step, against 7,200 in the first stage; the labelled regions with the most host time are `beyond` (2,482 launches a step forward alone) and the read inside a chunk (486 launches and a wait for the card in every call of `_Pairs`). Story batches are 193 ms of GPU work in 210 ms. Section 2, C2, has the ablations.

## 2. Compute

### C1. The loss head's softmax chain as one compiled kernel (exact to rounding; measured)

Where: `_Head.forward`, lines 326-335. Each block of 8,192 rows makes 16-bit logits (8,192 x 8,463), copies them to 32 bits (`wide`), takes `log_softmax` (a second 32-bit tensor), `exp_` in place, `scatter_add_`, and copies to 16 bits for the two products: six passes over a 277 MB tensor a block, for numbers a fused kernel reads twice. The products are a quarter of the head's time; the rest is these copies. This is also why `--fast-head` (17 November, scoring in 64 dimensions) gained nothing (N108): it cut the products, not the passes over the logits.

Change (`patches.py`, `_HeadF`): keep `_Head` as it is and put the chain between the two products into one function, compiled once with `dynamic=True`:

```python
def _soft(logits, yb, tb, cb):  # -> ce against y, sum of coef * ce against tgt, (softmax - onehot(tgt)) in the logits' dtype
    l = wide(logits)
    lse = torch.logsumexp(l, -1, keepdim=True)
    ce = (lse - l.gather(1, yb))[:, 0]
    tot = ((lse - l.gather(1, tb)) * cb).sum()
    col = torch.arange(l.shape[1], device=l.device)
    g = (torch.exp(l - lse) - (col == tb).to(l.dtype)).to(logits.dtype)
    return ce, tot, g
```

The one-hot is a comparison inside the kernel, not a `scatter_add_` on a materialised tensor, so Inductor makes one reduction kernel that writes `g` in 16 bits (`triton_red_fused__to_copy_arange_eq_exp_logsumexp_sub_0`, 11 ms a step in the patched profile). The softmax stays in 32 bits.

Measured (`head.py`, the card free, 6 laps each, twice; `head-variants.log`): the head alone at 196,608 rows, forward and backward: 112.6-114.2 ms -> 47.0-47.1 ms; extra memory over its inputs 1,196 MB -> 537 MB. Whole steps (`step-p1.log`, three laps, the variants in turn): first-stage task steps 335 -> 262 ms by the least lap (-22%; lap by lap 343 -> 290, 335 -> 268, and 491 -> 262 in a lap whose tree run another process came onto); story steps 247 -> 179 ms; peak 5.99 -> 5.35 GB; a half-task, half-story mix 84k -> 112k tokens a second (+32%). Exactness: on the CPU in 64 bits (`head.py check`, `check.py head`) the loss equal to the last digit and the gradients to 3e-16 relative; on the card the head's loss is 8.103470 against 8.103469 (16-bit logits either way, summed in another order).

Weights: none. Risk: low; one compiled function more (about 20 s to compile here, then cached; with `dynamic=True` one graph serves every number of rows). Test: `check.py head`, then a 60-step `train.py` run before and after, loss and tokens a second.

Further, not built: the products and the softmax can share one kernel that never writes the logits to memory (Wijmans et al., "Cut Your Losses in Large-Vocabulary Language Models", ICLR 2025; the chunked form of Liger Kernel's fused linear cross-entropy is what `_Head` already does). After C1 and C4 the head is about two thirds products and one third the passes over 16-bit logits; such a kernel removes the latter. A Triton kernel of its own, with two targets and a coefficient a row: worth it only after A1 is decided.

### C2. The second stage: the passes past the eighth cost a third of a task step (ablations measured; one fix built and checked, one not built)

The ablations (`step-trained-ablate.log`, three laps, least over laps):

| variant | task step | story step |
| --- | --- | --- |
| the tree | 400 ms | 170 ms |
| no passes past the eighth (chains cut at 7 steps, so `beyond` is not run) | 265 ms (-34%) | 165 ms |
| no read inside a chunk | 317 ms (-21%) | 145 ms (-14%) |
| neither | 243 ms (-39%) | 147 ms |

Cut chains and a missing read make steps a run would not take; the rows measure what the parts cost, nothing else. So `SLM.beyond`, which runs the passes after the eighth for the 16-34 tokens a batch whose chains are longer than seven steps (counted in eight second-stage batches), costs 135 ms of a 400 ms task step, and 62 ms of that is the read inside a chunk done inside it (`beyond` costs 74 ms with the read off). The batches have chains of 18-23 steps, so `beyond` runs 11-16 passes, each a hundred-odd small operations forward and as many backward for about 30 tokens: the GPU's part is tiny (5.4 ms a step in the profile), the host's is not. Inside it, `Overlay.nearby_rows` goes through `overlap` and `_Pairs`, whose `blocks` asks the card how many pairs there are (`.tolist()`, line 269): a wait for the card in every one of those passes, forward, and Python loops in the backward.

The read inside a chunk is settled (D085, D091) and its cost was measured before (10-14% on Colab); what is new here is that a third of the second stage's task step goes to 0.1% of its tokens, and half of every run from scratch is second stage. The README has the second stage "about a sixth slower" than the first (107k against 131k tokens a second): this is where it goes.

Change 1, built (`patches.py`, `nearby_rows_dense`, `apply("nearrows")`): for the K tokens of `beyond`, match each token's 32 keys against the 32 keys of each of its chunk's 128 writes directly, a (K, 32, 128, 32) comparison (4 million numbers for 30 tokens), and weigh by `weigh` as now (it is zero for the writes at and after the token, so matching them too changes nothing). No `_Pairs`, no wait. `forward` keeps the chunks' write codes beside `near` for it. 64-bit check (`check.py nearrows`, `NEAR=1`, with a cap so that `beyond` runs; the prototype was called six times): the loss equal to the last digit, gradients to 2e-16. Measured (`step-trained-nearrows.log`, four laps): task steps 384 -> 349 ms by the least lap (-9%), but lap by lap 384-428 against 349-433: inside the spread of this host-bound step; with C1, C3 and C5 as well, 337 ms by the least lap (-12%; laps 337-406) and stories 166 -> 144 ms (-13%); a half-task, half-story mix 89.5k -> 102.2k tokens a second (+14%). The comparison tensor costs 0.14 GB of peak (5.77 -> 5.91 GB alone); kept as booleans for the backward pass it would cost a quarter of that.

Change 2, not built: compile one pass of `beyond` (`torch.compile` with the number of tokens dynamic), so that its operations become a few kernels forward and backward, as `think` is for the passes over everything. It is aimed at the 74 ms that `beyond` costs without the read, and at what change 1 leaves of the 62. Not measured. With change 1 the graph has no data-dependent loop left in it.

Weights: none. Risk: change 1 low (exact, checked); change 2 the usual compile risks (a graph per shape, compile time at the start of the second stage). Test: `check.py nearrows`; for change 2 the same check against the uncompiled pass and `tests/test_core.py::test_the_passes_past_max_loops_are_the_same_run_for_a_few_tokens_or_for_all`; then the second stage's tokens a second on a quiet host.

### C3. The memory sets, compacted to the ones a batch loads (exact to rounding; measured)

Where: `SLM.loss`, line 1273 (`write_sets`); `forward`, lines 989-990 and 997-1004; `_loaded`, lines 1041-1049; `beyond`, line 1139. A batch carries its sets as one (B, S, 4,096, 64) tensor, S the most sets a row of that length can load (`slm.data.most_sheets`: 16 at 4,096 tokens, 2 at 512), so 96 slots in every batch, of which the batches load 20-37 (27%). The rest are zeros, and every operation on the sets runs over all 96: at every chunk an `einsum` over the whole tensor (32 of them at 4,096 tokens), cast to 16 bits by autocast each time, each with a full-size gradient in the backward pass, added up; and at every pass `_loaded` reads all 96 slots and gets a dense (B, S, 4,096, 64) gradient back. That is the profile's `ToCopyBackward0` and much of its `EmbeddingBagBackward0`.

Change (`patches.py`, `Loaded`, `compact_sets`): write only the loaded sheets (every non-empty sheet is a loaded one, `slm.data.as_tensor`), keep them as (L, 4,096, 64) with each one's row and load position, add each to its row's overlay at its chunk with `index_add` (only at the chunks where something is loaded), and read only those L sets at every pass (`Loaded.loaded`, and `Loaded.loaded_rows` for `beyond`). In the tree the positions would come from the batch on the CPU, as `sheets_used` does now; the prototype asks the card for them (two short waits). Scoring keeps its dense sets; the two paths are told apart by type.

Measured (`step-p1-sets.log`, three laps, least over laps): first-stage task steps 347 -> 319 ms with C3 alone (-8%), and 238 ms with C1 and C5 (-31%); story steps 245 -> 238 ms alone. Peak 5.99 -> 5.93 GB alone: the 16-bit copies of the sets were not what set the peak. Of the 50 ms the set path costs (the `nosets` ablation above), compaction removes about 20 (comparing across two runs); what is left is mostly writing the loaded sheets with gradients through the prelude and a pass, which is real work. 64-bit check (`check.py sets`, also with `NEAR=1`, and with a cap so that `beyond` reads sets): the loss equal to the last digit, gradients to 2e-16. The `einsum` added the sets in 16 bits under autocast; `index_add` adds them in 32, which moves training's numbers by that rounding (section 5).

Weights: none. Risk: low; the one subtle part is `beyond`'s per-token read, which the 64-bit check covers. Test: `check.py sets`, then a 60-step run before and after.

### C4. Words scored in their 64 dimensions, once C1 is in (exact to rounding; measured on the head alone)

Where: `SLM.table`, lines 703-704, and `_Head`. The output table is `word(cat(emb, vocab))`, 8,463 x 168, so the head's two big products are 168 wide. They can be taken in the words' own 64 dimensions: `logits = (h @ word.weight) @ cat(emb, vocab).T`, with the gradients of the 64-wide vectors and of `word` following from it. This is the `--fast-head` of 17 November, which gained nothing then because the passes over the logits were in the way; after C1 the products are about half of the head.

Measured (`head.py`, `head-variants.log`, the card free, twice; the products at 64 wide standing in for the factored form): the fused head over 196,608 rows 47.1 -> 32.0 ms, extra memory 537 -> 452 MB. About -15 ms a first-stage task step, if the factored form costs what the 64-wide products cost (its two small products, 196,608 x 168 x 64, are under a millisecond). Exact to rounding: the same product associated the other way. Weights: none. Test: a 64-bit check of loss and gradients as `check.py` does, then a whole step. With A1, the rows it saves on are fewer.

### C5. The second slot's reshuffle only on its rows, by a gather (exact; measured)

Where: `SLM.loss`, lines 1309-1310. `hs = torch.where(slot[:, None] == k, self.slot(hs, k), hs)` reshuffles all of `hs` (196,608 x 168 at `p_seq` 1) to keep a few thousand of its rows (271-424 items a batch have a second slot). `self.slot` is `h[..., order[k]]`, advanced indexing, whose backward is a sort-based `index_put_(accumulate=True)` over all 33 million numbers (`IndexBackward0`, 11 ms a step); the `where` and the product with `flip` add three more passes over the 132 MB tensor, forward and backward.

Change: `found` lists slot 0's rows first and then each later slot's in order, so each later slot's rows are one contiguous run:

```python
if c.slots > 1:  # a later slot's rows stand last, slot by slot (`found`): reshuffle those alone, by a gather
    cut = torch.searchsorted(found, torch.arange(1, c.slots, device=dev) * N).tolist()
    part = list(hs.tensor_split(cut))
    hs = torch.cat([part[0]] + [p.index_select(1, self.order[k]) * self.flip[k] for k, p in enumerate(part[1:], 1)])
for k in range(1, c.slots):
    ts = ...; cs = ...   # as before
```

The `.tolist()` waits for the card once more, just after `found`'s own wait; the counts could come with `found` instead.

Measured: on top of C1, task steps 262.4 -> 257.8 ms by the least lap (-2%), stories 178.5 -> 171.4 ms; lap by lap the task steps moved -24, +5 and -5 ms, and one variant's laps spread by 5-10% on this host. So a few percent, about what the profile's 11 ms of `IndexBackward0` less one more wait predicts. 64-bit check (`check.py slot`): the loss and every gradient equal to the last bit. Weights: none. Risk: none that I see. Test: `check.py slot`; `tests/test_core.py::test_the_loss_is_the_plain_computation` with `slots=2` covers it as it stands.

### C6. Scoring over full logits (exact; memory measured on the CPU, change not built)

Where: `evaluate.teacher_forced` and `evaluate.text_loss`, `evaluate.py` lines 53 and 114-115. `forward` returns logits for every position, (B, T, 8,464) in 32 bits, and `text_loss` takes `cross_entropy` over all of them, which makes another tensor of that size. Batches are 32,768 tokens: 1.1 GB of logits and more for the loss, on the CPU, where scoring runs with `OMP_NUM_THREADS=4` on a 15 GB machine.

Measured (`score_mem.py`, the base model untrained, the read inside a chunk on, two conversations of 4,096 tokens, peak RSS over the 645 MB the process held before): the forward pass +613 MB; the forward without its last product +468 MB; with `text_loss`'s `cross_entropy` +1,079 MB. At `text_loss`'s batch of 32,768 tokens the loss over full logits adds about 1.9 GB of peak host memory (four times the 466 MB measured), the logits about 0.6 GB.

Change: let `forward` return the normed final states when asked (`head=False`, as `step` has), and score blocks of rows: `teacher_forced` needs the argmax only where `mask` is 1 (17% of the positions), `text_loss` the cross-entropy only there. The same numbers. Risk: none beyond the edit; every caller keeps the default. Test: one checkpoint's scores before and after, equal turn for turn.

### C7. The key expansion's top-k: no cheaper exact form (measured)

Where: `Overlay.code`, line 391; `_Top`. 14.8 ms a first-stage step (5.5%), forward; the backward reads the 33 chosen rows (3 ms). Per pass of 24,576 tokens (`topk.py`): `topk(33)` on 16-bit scores 1.95 ms, `topk(32)` 1.91 ms, on 32-bit scores 4.9 ms. No exact saving in k or precision; the scores are already 16-bit under `Overlay.half`. To remove the cost the code has to change (A2).

### C8. The chunked attention as FlexAttention: no clear gain (measured)

Where: `Block.forward`, lines 184-197. In the compiled pass the lower-right causal mask is written out as a (C, 2C) table (line 192), which sends the attention to the memory-efficient kernel with a mask; the first chunk runs apart and the keys and values are copied into (chunk before, chunk) pairs. FlexAttention (`torch.nn.attention.flex_attention`, Dong et al. 2024) takes the whole sequence with a block mask (`k <= q` and `k // C >= q // C - 1`, blocks of 128): one kernel, no copy.

Measured (`attn2.log`, one block's attention forward and backward, 16-bit, the card free; an earlier run, `attn.log`, was disturbed and is not used): at 6 x 4,096 tokens eager 1.15 ms, the compiled pass's form 1.24 ms, FlexAttention 1.11 ms; at 12 x 2,048: 1.67, 1.21, 1.50 ms; at 48 x 512: 1.38, 1.12, 0.67 ms. The outputs agree to 16-bit rounding. Attention is about 12 ms of a 268 ms step, and FlexAttention saves a part of it at some lengths and loses at others. Not worth the change now; it would become worth it with a longer window, where it skips masked blocks that today's copy materialises.

### C9. The overlay read's gradient in one buffer for all passes (tried: slower; do not build)

Where: `forward`, line 1002: `self.mem.read(fold(q), z, seen)` every pass, `seen` the (B, n, 4,096, 64) stack of every chunk's overlay (201 MB at any length). Autograd gives each pass's `embedding_bag` a dense gradient of `seen` and adds the eight up (`ViewBackward0`, 11 ms; the read's share of `EmbeddingBagBackward0`, 13.8 ms).

Tried (`patches.py`, `_ReadAll`): a function whose backward adds each pass's rows into one shared buffer with `index_add_` and hands it back once, from pass 0's read (the last whose backward runs). Exact in 64 bits (4e-16, also with the read inside a chunk). Slower on the card: its backward is 26.3 ms a step (`prof-patched-task-p1.log`; 12.3 ms of it the atomic `scatter_add` into 201 MB, where many tokens share the busiest key rows) against about 24 ms for autograd's form, and whole steps showed nothing (257.8 -> 257.8 ms by the least lap). Autograd's sort-based form wins here because the keys are crowded (N212: the busiest unit is on for 56% of the tokens). Listed so that it is not tried again blind.

## 3. Memory

The peak of a training step at `train.py`'s batch: first stage, untrained base model, task batches at `p_seq` 1, 5.99 GB in the tree and 5.41 GB with C1, C3 and C5 (`step-p1-sets.log`); second stage, trained model, 5.77 GB in the tree and 5.76 GB with C1, C3, C5 and C2's change 1 (`step-trained-nearrows.log`). `--gpu-gb 11` is far above both: memory does not bound the batch today; it matters on the shared card and for a larger batch.

- **M1. The head's working tensors** (C1): 1,196 -> 537 MB over the head's inputs at 196,608 rows (measured); the step's peak falls 0.64 GB. The 32-bit logits and log-softmax of a block (277 MB each) no longer exist. C4 takes another 85 MB.
- **M2. The memory sets** (C3): compaction lowers the peak only 0.06 GB. Without any sets the peak is 0.4 GB lower (5.42 -> 4.99 GB, `nosets`): the loaded sheets' own pass through the model, which compaction keeps.
- **M3. Scoring on the CPU** (C6): about 1.9 GB of peak host memory at `text_loss`'s batch.
- **M4. The data loader is not a problem** (measured, `workers.py`): four workers hold 250-293 MB each by PSS (510-557 MB RSS, the rest shared with the trainer through `fork`), 1.1 GB together, and make 553,000 tokens a second when nothing else runs, more than twice what Colab's card trains at. No change proposed.
- **The eight passes' saved activations** (roughly 2 GB for the sixteen block runs at 24,576 tokens, by my count from the shapes; not measured) are most of the rest; keeping nothing for passes after the first was measured on 16 November (`ckpt`: 4.0 GB at 87k tokens a second, `runs/speed/REPORT.md`) and is the known way to a larger batch.

## 4. Architecture and recipe

These change what the model computes, so each needs a run to judge it, by the project's rule: a short run judged by the relevant probe, against a spread of about 2 points overall and 10 or more on one task between two seeds.

### A1. Fed tokens: the token loss's gradient at one sampled pass, forward-only cross-entropy at the others (approximation; cost from measured parts; untested in training)

Where: `SLM.loss`, lines 1296-1324. In a batch that explores, every real token is scored at every pass it ran, the passes that say the token sharing one weight (`coef`, line 1301). In the eight task batches 17.2% of the real tokens are ones the model must produce (`mask` 1); the other 82.8% are fed, at `--ctx-weight` 0.1. At `p_seq` 1 that is 8 x 24,576 head rows a step, 83% of them fed tokens' passes carrying an eighth of 0.1 each, and every one pays the head's full forward and backward. The gate needs each of those passes' cross-entropy (its targets compare a pass with the last), but only as a number.

Change: for a fed token, keep every pass's cross-entropy for the gate's targets, and give the token-loss gradient to one of the passes it ran, drawn uniformly, with the token's whole weight; the other passes' rows go through a forward-only kernel (log-sum-exp and one gather). The expected gradient is today's (each pass w / n in expectation); its variance on fed tokens is higher. Tokens to produce, and every step of a chain, keep every pass.

Cost (`head-variants.log`, the card free): the fused head (C1) forward and backward over all 196,608 rows of a first-stage task batch, 47.1 ms; the forward-only cross-entropy over the same rows, 19.9 ms (a second run, with another process on the card, 46 ms). With A1, 27.5% of the rows keep their gradient (the 17.2% of tokens to produce at all eight passes, and one pass of each fed token) and 72.5% are forward-only: about 0.275 x 47.1 + 0.725 x 19.9 = 27 ms, against 47 ms with C1 alone and 102 ms in the tree; with C4 less again. A further 20 ms a first-stage task step, about 8% of it after C1, C3 and C5; less at `p_seq` 0.5, where fewer rows explore. An estimate from two measured parts, not a measured step.

Risk: the fed tokens' per-pass predictions are trained an eighth as often. At inference they are fed, so what they predict is not used, but their later-pass states are what thinking tokens attend to, and their gate decides how long they loop. Stories are unaffected (calm: their rows are already only the passes they ran). Test: two runs of 12,000 + 2,000 steps from scratch, the tree and this, on both test sets and the stories; the gate's passes a token compared.

### A2. One unit a block in place of a global top-32 for the key expansion (changes the model; cost measured; untested)

Where: `Overlay.code`, lines 389-393, for every token at every pass (inside the compiled `think`) and every write. `q R^T` makes 4,096 scores a token and `topk(33)` keeps the strongest 32 and the floor.

Change: cut the 4,096 units into 32 blocks of 128 and keep the strongest unit of each, weighted by its height above its block's runner-up (continuous in q, as today's height above the strongest unit left off), normalised as now. A code still has 32 units and the overlay 4,096 rows; the read, the write, `fast_crowd` and `fast_near` take it unchanged. The selection becomes a reduction the compiler fuses into the pass. Such codes are sparse block codes (Laiho et al., 2015; Frady, Kleyko and Sommer, "Variable Binding for Sparse Distributed Representations", 2023). No weights.

Cost (`topk.py`, per pass of 24,576 tokens, forward): `topk(33)` 1.95 ms plus the product, about 0.9 ms, against the product and the strongest unit of each block compiled together, 1.06 ms (the block maximum alone; the runner-up is one more reduction over the same numbers). About 1.8 ms a pass, 14 ms a first-stage step (5%): all of the top-k's cost in the profile.

Risk: real, and why this is an architecture item. Product keys (16 November), another structured code, held fewer facts (58% against 75% of 100 facts recalled from outside the window). A block code cannot keep one unit on for half the tokens (today's busiest unit is on for 56.4% of the tokens in `exp-mxs-g0`, N212), but it forces a unit in every block, including blocks the query does not point into. Test: `probe.py` capacity on two short runs from scratch, then the test set's memory tasks.

### A3. The prelude's state put back in at every pass (input injection; untested)

Where: `SLM.think`, line 1168 (`y = x + lift`), and `beyond`, line 1129. A pass starts from the token's running state; what the prelude made of the token reaches pass r only through the residual stream, which the earlier passes have written over. Looped transformers that run many iterations usually add the input back at every one: Yang et al., "Looped Transformers are Better at Learning Learning Algorithms" (ICLR 2024); Fan et al., "Looped Transformers for Length Generalization" (2024); the recurrent-depth model of Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning" (2025), which joins the embedded input to the state at every iteration and trains with random iteration counts. This model now has passes far past eight (a cap of 100, chains of up to 24 steps).

Change: `y = x + lift + self.inject[min(r, D - 1)] * place`, with `place` the normed prelude output that `forward` already computes for the pointer (line 955) and `inject` (8, 168) starting at zero, so that a new model starts as the tree's does: 1,344 base weights (1,005,150 in all). `step` and `beyond` take `place` from what they keep already. No measurable compute.

How I know: published work on other tasks; nothing measured here. Whether it helps a model whose passes also read back an explicit thought and place is a guess; the case is strongest for the second stage's long chains. Test: one run from scratch beside the base, scored by `reach.py` on chains of 8-24 steps.

## 5. Correctness, found on the way

None. One thing I first took for a fault is by design: in training a loaded set joins the overlay through an `einsum` that autocast runs in 16 bits (line 990), where scoring adds it in 32. Training sets `Overlay.half`, under which the memory's products run in 16 bits anyway, so it is the same choice made once more. C3 adds the sets in 32 bits, which moves training's numbers by that rounding.

## 6. What I did not get to

- **No training runs.** A1-A3 change the model and need runs of 12,000 + 2,000 steps; the brief allowed 100 steps. Every speed number here is of steps with the weights held still.
- **C2's change 2** (compiling a pass of `beyond`) is not built; it is the largest cost left that I know of in the second stage.
- **The prototypes are prototypes.** They ask the card for positions that the tree would read from the batch on the CPU (C3, C5), which adds waits that a tree version would not have. C1-C5 were checked together and alone in 64 bits on a small model; they were not run through `tests/test_core.py` (which tests the tree's classes, unpatched) or through a real `train.py` run.
- **Not measured on Colab's card.** With 1.8 TB/s of memory bandwidth the head's copies cost less there, so C1 may give less than here; the host-bound second stage depends on Colab's CPU.
- **`--compile whole`** was not profiled; it addresses the host's share (a quarter more tokens a second than the uncompiled step, README) at ten to twenty minutes of compiling a run.
- **Inference** (`step`, `chat.py`, the closed-loop scoring) beyond C6's memory: not examined.
- **The cut-cross-entropy kernel** (C1, further) is not built.
- **Activation memory by region** (what the 2 GB of saved states are, pass by pass) is my count from the shapes, not a measurement.
