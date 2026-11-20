# Brief: faster training and scoring with nothing changed (19 November 2026)

You are asked for one review, read-only, of one question about this project.

## The question

Which changes make this model's **training** and **scoring** faster while leaving what the model
computes as it is? Find as many as you can.

The user, 19 November, verbatim: "go ahead and spawn a Gemini neon to look for as many non-changing
improvements as it can find for the model, focusing on training and scoring speed."

Our reading of "non-changing" (ours, not the user's words): the same base weights, the same
architecture, the same loss, the same data and mix, the same schedule; a run made with the change
gives the numbers it gave before. Every finding carries one of three marks:

- **E0, the same bits**: every output equal to the last bit.
- **E1, equal to rounding**: the same arithmetic in another order or in one fused step (losses equal
  to about 1e-12 in 64 bits; in 16-bit autocast as far from the 32-bit result as today).
- **E2, the same distribution, other draws**: the random numbers come in another order (the loader,
  the generators, the swap draws), so a run's scores move as between two seeds (about 2 points
  overall here, 10 or more on one task). We take these too, but they are listed apart, because a
  control run has to be made again.

Anything that changes what is learned (the architecture, a loss term, the precision of a result,
the number of passes a token runs, the share of a task, the schedule) is NOT asked for. If you see
one that is large, name it in one line in the last section and leave it there.

Speed comes first; less memory (GPU or host), a quicker start and a simpler run script count as well
when they are exact.

## Rules for this review

- Read only. Do not edit or delete any file of the repository; no `git` command that changes
  anything; no `tools/pm.sh add`, `set`, `log` or `backup` (`show`, `grep`, `ls`, `resume` only
  read). You may create files under ONE new scratch folder, `build/review-speed/` (prototypes,
  checks, logs), if your sandbox lets you; if it does not, run probes from standard input.
- No GPU. The card is training a run of ours: a second process slows it and its own timings would
  be wrong. Probes run on the CPU: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python -B ...`,
  under 2 GB of memory, a few seconds to a minute each. The host has 15 GB and the training's
  loader is on it, so CPU timings are disturbed too: take the least of several laps and say so.
  A change to the GPU's work is therefore argued from the code and proved EQUAL on the CPU in 64
  bits; we time it on the card afterwards. Say exactly which lap we should run.
- Stay inside this folder. Send nothing from it anywhere. Looking up a public paper or a library's
  documentation is fine.
- `docs/RESULTS.md` is long: search it (`rg -n NAME docs/RESULTS.md`) and read the part.
- Answer with one Markdown text on standard output, in the form given at the end.

## The project in short

A language model of about 1M base weights (1,013,855 now) that takes text prompts, thinks in a loop
of up to eight passes a token with a learned stop (up to 100 for long chains of thought), says a
short thought at each pass that the next pass reads back, can point at a place in the prompt, keeps
older context as weight offsets (an overlay), loads memory sets, and reads and writes files through a
harness. Trained from scratch. Tasks are generated on the fly with a chain of thought for each
answer token; about half the batches are open text. `README.md` describes it; `docs/PROJECT.md` has
the layout and the invariants.

| What | Where |
| --- | --- |
| The model: forward for training (`loss`, the loop, `beyond` for the passes past the eighth), the loss head (`_Head`, `_soft`), the overlay and its keys, memory sets (`Loaded`), the token-a-call path that scoring and chat use (`SLM.step`) | `slm/model.py` (1,903 lines) |
| Training: options, the recipe (`BASE`), the word table and swap training, the loop, the evaluations inside a run, checkpoints, the memory guard | `train.py` |
| Batches: the loader and its workers, the task generators, the open text, swap draws | `slm/data.py`, `slm/tasks.py` (2,914 lines), `slm/stories.py`, `slm/swap.py`, `slm/tok.py` |
| Scoring: the test sets, seven columns a set (teacher-forced: as trained, one loop, every loop, no overlay; closed-loop: as used, files kept, no overlay) | `evaluate.py`; `runs/diag/reach.py`, `runs/diag/unseen.py` |
| The harness loop | `slm/harness.py` (`Stream`, `run`) |
| How a test run is made: two stages and five scoring programs, one after the other | `runs/diag/size-four.sh`, `runs/diag/exp-one7.sh` |
| The tree's code as the runs use it (a frozen copy) and its trained model | `runs/diag/code-sw`; `runs/exp-mxh-sf-g0/model.pt` with `vocab.pt`; logs `runs/exp-mxh-sf.log`, `runs/exp-mxh-sf-g0.log` |
| The tests, and the gate | `tests/` (`OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests`, about 10 seconds) |

Machine: one RTX 4080 (16 GB; `train.py --gpu-gb 11`), 16 CPU threads, 15 GB of host memory, WSL2;
torch 2.14.1 with CUDA 13.0, Python 3.10. Training runs in 16-bit autocast with one compiled pass
(`--compile pass`), four loader workers, 24,576 tokens a batch. Long runs go to a Colab GPU that is
about twice as fast, with the same code.

## Where the time goes today

One test run on a free card (`exp-mxh-sf`, the tree's code, 19 November; wall clock from the logs
and the files' times), 59 minutes:

| Part | Wall time | Notes |
| --- | --- | --- |
| First stage, 12,000 steps | 43.2 min | 141,000 tokens a second over the last 100 steps, 115,000 over the whole stage: about 35 minutes are steps, about 8 are the start, the compile and the 12 evaluations (`--eval-every 1000`). Peak 5.8 GB. |
| Second stage, 2,000 steps (a new process, the read inside a chunk on, chains to 24) | 8.4 min | 104,000 tokens a second. Peak 6.8 GB. The host was the bound here when it was last measured. |
| `evaluate.py`, the newer test set (GPU) | 1.7 min | |
| `evaluate.py`, the older test set (GPU) | 1.8 min | a second process, the model loaded again |
| `reach.py` (GPU) | 0.1 min | |
| `unseen.py` (CPU, 4 threads) | 2.0 min | |
| `evaluate.py`, the run's own test set (GPU) | 1.7 min | only when the run's tasks differ |

Inside a step, the last measurement is of 18 November, BEFORE the exact rewrites below went in
(`docs/reviews/2026-11-18-model-performance-opus.md`; its tools and logs are in
`build/review-perf/`: `prof.py`, `patches.py`, `check.py`): in the first stage the loss head was 38%
of a step's GPU time, the memory sets about as much as the two loop blocks, the overlay read's
gradient 8%, the key expansion's top-k 5.5%; in the second stage the host was the bound and the
passes past the eighth were a third of a task step. **Nothing has been measured part by part since
the rewrites**, and nothing added since has been looked at for speed at all: the split word table
and swap training (`slm/swap.py`, `train.py` `word_table`, `SLM.vectors`: up to 64 fresh rows a
batch), the flexible first stage (`--flex`), the newer generators and their chains.

## What has been done already (do not hand these back; build on them)

Two reviews of 18 November asked a wider question (compute, memory and architecture):
`docs/reviews/2026-11-18-model-performance-opus.md` and
`docs/reviews/2026-11-18-model-performance-gemini-neon.md`. What became of every item is in the
records: `tools/pm.sh show N214` (the merged list), `N216`, `N218`, `N219`, `N221`, `N224`, `N227`;
`tools/pm.sh ls note --tag neon`; and `rg -n "exact rewrites" docs/RESULTS.md`.

- **In the tree** (exact, checked in 64 bits by `runs/diag/o1_checks.py`, `o5_checks.py`,
  `o6_checks.py`): the loss head's softmax chain as one compiled kernel; words scored in their own
  dimensions with the state projected first; only the memory sets a batch loads; a later slot's
  reshuffle on its own rows; the read inside a chunk by matching keys for the tokens past the eighth
  pass; in scoring, no logits for the positions a model only reads; a token a call: the chunk's
  writes kept up token by token, and a later pass run for the streams still thinking alone. Together
  +28 to +37% in the first stage and +12% in the second; scoring's rewrites took `evaluate.py --n 64`
  on the CPU from 155 s to 89 s and from 3.4 to 2.8 GB of host memory.
- **Measured and not worth it**: a cheaper exact top-k, FlexAttention, the overlay read's gradient
  in one buffer, the whole forward compiled (`--compile whole`: slower than one compiled pass),
  frozen-pass keys filed with a keys-only projection (no gain for one stream), key windows in 16
  bits (smaller state, no speed).
- **Named and never built**: one pass of `beyond` compiled; a Triton kernel for `nearby`; a pass
  that skips the chunks in which no token is still running (task batches do about 3.5 passes' work
  in 8). If one of these is still the best next step, say so with what is new: where exactly, how,
  and the check.

## What we want you to look at

Every place, but these in particular, because nobody has:

1. **A training step as it is now.** Read `SLM.loss` and what it calls with today's profile in mind
   (the head is cheaper now, so something else leads). Work done for tokens that have stopped, for
   rows that are padding, for slots nothing reads; tensors built again each pass that do not change
   between passes; copies, `.item()` and other waits for the card inside the step; index building on
   the host that could be done once a batch or in the loader's workers; what `torch.compile` cannot
   fuse and why; autocast casts back and forth; the optimizer step and gradient clipping; anything
   the swap rows or the split table add each step.
2. **The host side.** The second stage was bound by the host. The loader (`slm/data.py`), the
   generators, the tokenizer, the collation, what crosses to the card and how (pinned memory,
   non-blocking copies), Python loops in the step, the logging.
3. **The evaluations inside a run** (12 in a first stage) and **the start of a process** (imports,
   building the word table, the compile; the second stage starts a new process and compiles again).
4. **Scoring.** `evaluate.py` asks a test set under seven settings: what is computed more than once
   across the columns or across the three calls, what is run a token a call that could be run as a
   batch with the same result, how the batch is formed, what a second process loads again.
   `unseen.py` runs on the CPU for two minutes: why, and need it. Whether the five programs can
   share one process and one loaded model with the same outputs.
5. **The run script.** `runs/diag/size-four.sh` and `exp-one7.sh`: waits, sleeps, restarts, things
   done in sequence that do not depend on each other (bearing in mind: one training on the card at
   a time, and the host is small).
6. **Memory**, where it is exact: peaks that force a smaller batch or a restart by the memory
   guard, tensors kept alive past their use.

Mistakes you come across on the way (a wrong result, not a slow one) belong in the answer too, in
their own section.

## The form of the answer

1. **The list, in order of the wall time each saves in one test run** (the 59 minutes above), a
   table first: name, where (`file:function`, lines), mark (E0 / E1 / E2), what it saves (measured
   on the CPU, or estimated: say which and how), what it costs in memory, how sure you are.
2. **Each finding in full**: what is wasted today and the evidence (the lines; a count or a timing
   you made); the change, concrete enough that we can write it from your text (the code, or a
   difference against the current lines); why the result is unchanged; the CHECK that proves it (a
   test in 64 bits we can run on the CPU: what is compared with what, to which tolerance; if you ran
   it, its output); and the timing lap we should run on the card.
3. **Scoring and the run script** in the same form, apart from training.
4. **What you looked at and found tight**, a line each, so that we know what was covered.
5. **Mistakes found on the way**, if any.
6. **Faster, but it would change results**: at most five lines, one each. We are not asking for
   these.

Be concrete and brief. A change we cannot write from your description is not useful to us, and an
"exact" change without a check is a guess. Many small sure things are welcome beside the large ones.
