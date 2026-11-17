# Brief: the results of 16 November (night) and the steps to take next

You are asked for an independent analysis of a small research project's results of one night, and for the experiments to run next. Another analyst is working on the same brief; neither sees the other's answer, and the two will be compared.

Work read-only: do not edit, create or delete any file; do not run training, tests or anything on the GPU; keep any command light (reading and searching files is enough: a training run is using the machine and host memory is short); read only inside this folder; do not start other agents.

## The project

A language model of about 1M base weights (1,063,534; the word-vector table is kept apart and does not count), text only, PyTorch. One prelude block, then two weight-tied loop blocks applied up to 8 passes to each token, with a learned stop gate. A pass can say a "thought" (2 token slots, read back by the next pass: `SLM.reread`, `SLM.feeds`) and can point at a stretch of the prompt (the prelude's states at its two ends are read back: `SLM.repoint`). Memory is a per-conversation offset on a weight matrix plus an attention window of the previous and the current chunk of 128 tokens. Training data: generated task conversations (`slm/tasks.py`) and TinyStories. Vocabulary: bytes, 16 protocol tokens, 4,096 word tokens (8,192 planned).

Where to read:

- `README.md`, section "Where it stands", and in it "What `v22` cannot do yet, and why (16 November, night)": tonight's account, with the tables.
- `docs/PROJECT.md`: layout and invariants.
- The project's own `slm/`, `train.py`, `evaluate.py` are the state of the trained model `v22`. Everything built tonight is in frozen copies under `runs/diag/`: `code-next3/` is the full candidate (all of it merged; 59 tests pass), `code-next2/` what the from-scratch runs a, b and a2 used, `code-near/` run c.
- Diagnostics: `runs/diag/steps_and.py` (a chain's passes, each alone, split by first and later pass), `before_why.py` (the lookups asked directly), `hops_and.py` (whole questions, the model driving), `sums_why.py` (a sum's passes), `said.py`, `held_words.py`, `place_probe.py`, `exists_why.py`.
- Results: every run named below has a folder `runs/NAME/` with the diagnostics' outputs (`steps-and.txt`, `before-why.txt`, `hops-and.txt`, `sums-why.txt`, `held-words.txt`, `said.txt`, `by-prompt.txt`, `eval-1024.txt`) and a training log `runs/NAME.log`. Run scripts: `runs/diag/exp-*.sh`.
- A first review by another model: `docs/reviews/2026-11-16-gemini-carbon-high.md`. Of its claims, checked against the code: the one-digit column flaw in the sums layout was real (fixed); the word pools were not rebuilt for 8,192 words (done since); the stop gate IS NOT taught to halt inside a chain (its target is the loss against the token, `_Head` in `slm/model.py`); its explanation of the later-pass failure (a thought read back is only scaled unit by unit) was tested and not borne out (see `exp-v22-feed` below).

## The task at the centre

`chain_and` (`slm.tasks.both`): rules `if x then y`, some needing two things (`if x and p then y` or `if p and x then y`), facts `p is true`, a question `a is true. is b true?`. The chain of thought is a lookup a pass: a plain rule says the next thing; a rule with a second thing first names it (a pass), then takes the rule if that thing is said to be true. A second thing can be worked out: nothing says `p is true`, but `if d then p` and `d is true`; then the pass after p's name says `d p` (or `nothing p`).

Two of these lookups read the word that stands BEFORE the word looked up: p from x in `if p and x then y`, and d from p in `if d then p`. Every other lookup of the tasks reads the word after. The tasks `gives` ("what gives p?") and `with` ("what goes with x?") ask for these lookups alone (`slm.tasks.before`).

## Results

### Fine-tunes from `v22` (each 2,000-3,000 steps, 7-10 minutes)

| Run | What | Result |
| --- | --- | --- |
| `exp-v22-ctl` | `v22` carried on 2,000 steps, the control | 97.4 / 96.0 / 90.2% on short lists / long lists / held-out words |
| `exp-v22-back` | tasks `gives`, `with`; `chain_and` at 8 times its share; 3,000 steps | asked directly: with / before 95.4%, gives 72.1%. In a chain, second thing named BEFORE the first: first pass 77.0% of 496, later pass 0.0% of 485. `d p`: 0 of 611 |
| `exp-v22-back2` | 3,000 steps more, third layout (`d p` or `nothing p`) | directly: gives 88.3%, with / before 89.7%. Chain: before, first pass 85.7% of 502, later pass 0.0% of 471; after, first pass 99.8%, later pass 83.7%; `d p` 0.0% of 628 (right word at probability 0.003, median rank 797); `nothing p` 65.8% |
| `exp-v22-feed` | `exp-v22-back2` + 3,000 steps + `--feed-rank 32` (a learned projection on the thought read back) | before, later pass 0.0% of 471; `d p` 0.0% of 628; other later passes up (plain rule 85.3 -> 94.8%) |
| `exp-v22-sums2` | sums a column a pass, second layout (a pass says the column it has just read back, points at the next) | place 99.7-100%; digit of a column with both digits there 38.6%, one digit 56.3%; a + b of 3 digits 40% (`v22`: 85%) |
| `exp-v22-sums3` | the same with the one-digit column fix | both digits 40.4% (34.5% at step 1,000), one digit 56.8%, the digit written after the chain 75.9% |
| `exp-v22-sums-aim` | `sums3` + `--aim-rank 32` (a projection on each state the pointer reads back) | both digits 40.9%, one digit 56.8% |
| `exp-v22-find` | `exists` thinks in two passes (name the asked file; find it in the listing) | 69.9% of 83 closed loop (unchanged turn: 80.7%; answering by reading the file: 100% of 86). The first pass always right, the second as hard as the one-pass answer |
| `exp-v22-words` | `v22` + 4,096 more words | stories 0.597 bits a character (control 0.598); questions with new words training draws 94.4%, held out of it 79.2% |

A probe (`runs/diag/place_probe.py`): from the state the prelude leaves at a position (what a pointer reads back), a linear read-out gives the token itself 100% of the time and the token two places before it 2%.

The afternoon's `exp-and-n` (48 fixed words, an older layout; `runs/exp-and-n/steps-and.txt`) names a second thing at a later pass 95.8% of 1,092, the two orders together.

### From scratch (6,000 steps, 22 minutes; one recipe, mix and seed; one seed each)

| | `exp-fresh-a`: `v22`'s kind | `exp-fresh-b`: `--kv-heads 2` | `exp-fresh-c`: `--kv-heads 2 --near 64` |
| --- | --- | --- | --- |
| Base weights | 1,063,534 | 934,510 | 977,518 |
| Evaluation turns right at steps 2,000 / 4,000 / 5,000 / 6,000 | 53.1 / 65.4 / 67.1 / 71.0% | 50.5 / 65.8 / 67.2 / 67.8% | 53.3 / 65.3 / 68.6 / 68.3% |
| Short lists / long lists / held-out words | 71.0 / 68.7 / 66.0 | 67.7 / 66.5 / 63.4 | 68.8 / 68.2 / 65.5 |
| Stories, bits a character | 0.728 | 0.743 | 0.722 |
| "What goes with x?", the answer after x / before x | 79.3 / 0.8% | 7.4 / 0.0% | 19.9 / 3.1% |
| "What gives p?" | 1.8% | 4.6% | 4.4% |
| A chain's first pass: plain rule / second thing after / before | 87.6 / 91.8 / 1.2% | 12.0 / 9.1 / 6.2% | 14.8 / 10.9 / 8.0% |
| A chain's later passes: plain rule | 6.6% | 4.1% | 4.2% |
| Sums: digit of a column with both digits there | 11.1% | 11.2% | 11.3% |
| Tokens a second (median of 100-step laps) | 123k | 128k | 113k |
| Peak GPU memory | 6.6 GB | 5.9 GB | 7.8 GB |

`--kv-heads 2`: keys and values shared by groups of query heads. `--near 64`: the input vectors of the three tokens before a position, each through its own rank-64 projection, added to what the position reads (`SLM.nearby` in `runs/diag/code-near/slm/model.py`).

`exp-fresh-a2`: `exp-fresh-a` carried on from step 6,000 to 12,000 (a warm restart: the learning rate starts again at about 1e-3). Its result is at the end of this brief.

## Readings of the main session, to be challenged

1. A chain's later pass cannot be taught by fine-tuning to read the word before a thought, and direct questions do not teach it, because with the key in the prompt the key's own position can do the looking (not measured).
2. The projections on the read-backs do nothing; the review's mechanism is not the cause.
3. In the sums the pointing is solved and the arithmetic on what is read back is the failing step; fine-tunes are slow at it partly because `v22` has a one-pass sum of its own to unlearn.
4. Six thousand steps from scratch are too few to judge chains or sums; they show only that the word before a key lags far behind the word after it from the start.
5. Shared keys and values show no gain and may delay the first-pass rule lookup; one seed cannot say more.
6. The mix of the tokens before does not help at this length.
7. For the real run: keep `v22`'s architecture, take the night's data and evaluation work, and watch the per-pass diagnostics at checkpoints.

## What is asked

1. What do these results show? Which of the readings above hold, which do not, and what other explanations fit the numbers.
2. Why is the word before a key not read at a later pass (the key a thought read back) when it is read with the key in the prompt, and why does it lag from scratch? Give mechanisms that a test can tell apart, and the test.
3. The experiments to run next, ranked. For each: what to change (file and function), the run (from which checkpoint or from scratch, how many steps, which options), the row of which diagnostic decides, and the number that would count as success or as failure. Costs: a fine-tune of 2,000-3,000 steps is 7-10 minutes, 6,000 steps from scratch 22 minutes, 12,000 about 45; one run at a time; about eight hours of the night are left.
4. The recipe for the real from-scratch training: architecture within about 1M base weights (a target; 6% over has been accepted), tasks and layouts, mix, schedule and length, what to read at which checkpoints, and when to intervene.
5. Method: what in the way these experiments were run could mislead (one seed, the run lengths, the warm restart, the mix tilted to the rule tasks, passes scored teacher-forced), and the cheapest repair for each.

Answer in Markdown, most important first, under 2,000 words. For every claim about the code or a result, cite the file (and the line where it helps). Mark guesses as guesses. Do not propose what is already tried here unless you think its measurement was wrong. End with the list of files you read.

## Result of `exp-fresh-a2` (step 12,000; files in `runs/exp-fresh-a2/`)

| | `exp-fresh-a`, step 6,000 | `exp-fresh-a2`, step 12,000 |
| --- | --- | --- |
| Evaluation turns right (every 1,000 steps from 7,000: 69.2, 73.9, 77.4, 79.1, 81.3, 83.2) | 71.0% | 83.2% |
| Short lists / long lists / held-out words | 71.0 / 68.7 / 66.0 | 83.8 / 81.5 / 74.4 |
| Stories, bits a character | 0.728 | 0.684 |
| "What goes with x?", the answer after x / before x | 79.3 / 0.8% | 99.3 / 17.6% |
| "What gives p?" (a rule ends in it / no rule does) | 1.8 / 95.5% | 5.7 / 85.2% |
| A chain's first pass: plain rule / second thing after / before | 87.6 / 91.8 / 1.2% | 99.7 / 98.8 / 2.2% |
| A chain's later passes: plain rule / second thing after / before | 6.6 / 5.5 / 0.4% | 92.3 / 86.7 / 0.4% |
| `d p` (what the second thing follows from; always a later pass) | 0.2% of 628 | 0.2% of 628 |
| `nothing p` | 14.6% | 73.5% |
| A rule taken after its second thing was named (said after / before the rule) | 1.1 / 0.5% | 56.4 / 63.7% |
| Whole questions, the model driving (`hops_and.py`): all / yes | 59.0 / 17.2% | 77.0 / 51.1% |
| Sums: place / digit of a column with both digits / with one / the digit written | 98.1 / 11.1 / 41.7 / 31.6% | 100 / 17.3 / 39.9 / 89.6% |
| `add` / `sub` answers (long lists) | 2.6 / 0.0% | 18.4 / 2.6% |

So a fresh model of `v22`'s kind learns a chain's later passes where the word to say stands AFTER the key (a thought read back): 92% and 87% by step 12,000. Where it stands BEFORE the key it has not begun inside a chain (2.2% at the first pass, 0.4% at later ones, `d p` 0.2%) and is at 17.6% asked directly.
