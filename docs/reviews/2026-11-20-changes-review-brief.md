# Brief: a review of the second review's changes (20 November 2026, evening)

You are asked for one review, read-only, of a set of code changes in this project.

The user, 20 November, verbatim: "Spawn an agy neon xhigh to review the changes".

## The question

Are these changes right? Find what is wrong in them: a wrong result, a fix that does not do what it claims, an
"exact" change that is not exact, a path or a configuration it breaks, a missing check. They implement a review
pasted by the user this afternoon, `docs/reviews/2026-11-20-design-bugs-perf-2.md` (read it first; its line numbers
are of commit `deaae64`). The changes:

1. **Committed: the review's part 1 (bugs)**, `git diff deaae64 5dbf8e3` (slm/memory.py, slm/model.py,
   slm/objectives.py, train.py, tests/test_core.py). The worker's log: `build/bg/STATE.txt`. In short: `Overlay.plan`'s
   slices and `Overlay.write_first` with `quick_write` compiled with open sizes (item 1); `wide()` before the read and
   write gates' sigmoid (item 3); `train.fine_tune`, `tune` saved in model.pt, `fits`/`carry` on `--start-step`, the
   warm-up print, `--warmup 0` (item 4); `_coda_held` taking the later passes of far tokens (the note on `_coda_held`).
   Item 2 is not fixed here (its fix is part 2 item 1, still being built).
2. **Waiting, not committed: six performance patches**, each against `5dbf8e3` and each applied alone in a copy:
   - `build/ps/3-attn.patch` (copy `build/perf2/p3-attn`): the flash attention op called directly in `Block` on CUDA
     (part 2 item 3);
   - `build/ps/4-muon.patch` (`build/perf2/p4-muon`): `train.Muon`'s Newton-Schulz in one zero-padded batch (item 4);
   - `build/ps/5-head.patch` (`build/perf2/p5-head`): `_Head` computing the loss alone where no gradient is wanted
     (item 5);
   - `build/pi/step.patch` (`build/perf2/p6-step`): inference, `SLM.step`'s coda with `head=False`, `given_now`,
     `Window.held` (item 6; two of its parts were not built as not exact: the log says why).
   - `build/pc/coda.patch` (`build/perf2/p1-coda`): the coda of training run once over the held states, `_coda_rows`
     compiled, no (R, B, T, d) `said` / `h_tok` copies (item 1, which also answers part 1 item 2; its worker found it
     equal to rounding, not bit-exact);
   - `build/pt/thin.patch` (`build/perf2/p2-thin`): `thin_fed`'s later passes over the running tokens alone
     (`_thin_read`, `Overlay.nearby_at`; item 2; equal to rounding).
   Their workers' logs: `build/ps/STATE.txt`, `build/pi/STATE.txt`, `build/pc/STATE.txt`, `build/pt/STATE.txt`. The
   six are meant to be merged (items 1 and 2 both change `slm/model.py`): say where two of them would not go together.

What "exact" means here: a speed change must leave what the model computes as it is, either to the bit or equal to
rounding (the same arithmetic in another order: about 1e-15 in 64 bits on the CPU; on the card in bf16 autocast as far
from a 64-bit result as before). The bug fixes are meant to change results only where the bug was (item 3: under bf16
autocast only; the `_coda_held` note: only far tokens that stop in a later pass); everything else equal to the bit.

## What to look at

- Each change against what the review asked: does it fix the cause, all of it, and nothing else?
- Edge cases: configurations the tree still supports (no coda, a coda tied to the loop, more than one coda block,
  dense memory codes, no M (`slow`), `near` on and off, `point`), a batch of one, a single chunk, CPU and CUDA,
  64-bit, float16 and bfloat16; checkpoints from before (model.pt without `tune`; optim.pt of AdamW alone, of before the
  design; optim.pt saved on the CPU and resumed on the card).
- Gradients: what reaches each weight, and whether a path now carries a gradient another way (a `torch.where`, an
  `index_put`, a write into a fresh zero tensor, a stacked copy).
- `train.py`'s resume logic: every combination of `--resume`, `--start-step`, `--carry-optim`, a fine-tune's checkpoint
  and a first stage's, the schedule (`wsd`, `fall`), `p_seq`'s curriculum, `second`, the warm-up.
- Compilation: graph breaks, recompiles, guards that will still trip (`TORCH_LOGS=recompiles` reasoning from the code).
- The tests the workers added: do they test the thing, and would they fail without the fix?

## Rules for this review

- Read only. Do not edit or delete any file of the repository; no `git` command that changes anything; no
  `tools/pm.sh add`, `set`, `log` or `backup` (`show`, `grep`, `ls` only read). You may create files under ONE new
  scratch folder, `build/review-changes/` (probes, checks, logs), if your sandbox lets you; if it does not, run probes
  from standard input.
- No GPU: two workers use the card for short checks and timing laps follow. Probes run on the CPU:
  `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python -B ...`, under 2 GB of memory, a minute or two at most each.
  A change to the card's work is argued from the code and, where it can be, shown on the CPU in 64 bits.
- The worker folders hold copies of the tree (`build/*/head0`, `build/*/work`, `build/perf2/*`): read them, never run
  anything that writes into them.
- Stay inside this folder. Send nothing from it anywhere. A library's documentation or source is fine to read.
- `docs/RESULTS.md` is long: search it (`rg -n NAME docs/RESULTS.md`) and read the part.
- Answer with one Markdown text on standard output, in the form below.

## The form of the answer

1. **The findings, most serious first**, a table: where (`file:function`, lines, which change), what is wrong in one
   line, how sure you are.
2. **Each finding in full**: the lines; a concrete failure (the inputs or state, and the wrong output, crash or lost
   speed); the fix, concrete enough that we can write it from your text; the CHECK that shows the fault and its fix (a
   test we can run on the CPU: what is compared with what, to which tolerance; if you ran it, its output).
3. **Claims of the workers' logs you checked and found true**, a line each, so that we know what was covered.
4. **What you looked at and found right**, a line each.

Be concrete and brief. A finding we cannot reproduce from your text is not useful to us. No style remarks.
