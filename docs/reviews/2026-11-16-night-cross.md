# The two analyses of the night of 16 November, compared and checked

The brief: [2026-11-16-night-brief.md](2026-11-16-night-brief.md). The answers, unedited: [Gemini 4 Carbon (High)](2026-11-16-night-gemini.md) and [a Fable sub-agent](2026-11-16-night-fable.md). Neither saw the other. This page is the main session's comparison; "checked" means against the code or a result file, and says which. What was then tested is in the README section "What `v22` cannot do yet, and why" and in the project records (notes tagged `result`).

## Where both agree

| Point | Checked |
| --- | --- |
| "A later pass cannot be taught by fine-tuning" is too strong: the afternoon's `exp-and-n` was a fine-tune (from `v21`, lr 7e-4, no stories, 48 words) and named second things at later passes 95.8% | True: `runs/diag/chain-and/exp-and-named.sh`. The claim now reads "was not, at lr 3e-4 with open word lists" |
| Two things act together at the failing pass: two words after x in `if p and x then y` stands y, as in a plain rule, so the forward lookup answers first; and a thought has one position and two blocks to look with, where a key in the prompt has every position after it and the prelude | The first half is measured (`runs/diag/instead.py`): the fine-tuned model says y 61-63% of the time, "no" 20-22%, a word outside the prompt 14-19%, the right word never. The second half is not measured yet |
| The direct questions (`gives`, `with`) never train a lookup keyed by a thought: their key is in the question. Ask them with the key reached by a thought ("what goes with what follows a?") | True by construction (`slm.tasks.before` gives no chain of thought). To build |
| A step of a chain counts 1/8 of a token (`coef = share / share.sum(0)`); try `--chain-weight 1` | True (`SLM.loss`). Built, run `exp-v22-cw` |
| `--near` was not tested: its base (`--kv-heads 2`) had learned no lookup at all, and `nearby` adds three tokens in one space of rank 64, the width of one word | True (`runs/diag/code-near/slm/model.py`, `nearby`). A second form is to be built: one projection in, one out per place |
| Sums: "the arithmetic fails" is not shown. The carry is right 95% and the digit 17% | True (`runs/exp-fresh-a2/sums-why.txt`). The digit is the first slot and the carry the second, and `--slot-weight 8` gives the second slot 8 times the first's loss (`columns`: `f"{d}{c}"`; `SLM.loss`: `cs = slot_weight * cs` for slots after the first) |
| The warm restart is good for "does it form" only; probe with the schedule of the real length (`--stop-at`), one cosine, copies of the checkpoints | `--stop-at` exists (`train.py`). Used from now on |
| The real run: `v22`'s architecture without `--feed-rank` / `--aim-rank`, 36,000-38,000 steps, the per-pass diagnostics at checkpoints | - |

## Where they differ

| Point | Gemini | Fable | Checked |
| --- | --- | --- | --- |
| `--kv-heads 2` | "Reject": a 73-83 point drop at the first pass in both runs with it is far beyond seed noise | "No gain" holds, "delays" is unproven: one transition's timing | **Fable is right.** A second seed of the unchanged model (`exp-fresh-s1`) has no first-pass lookup at step 6,000 either: plain rule 7.6% (seed 0: 87.6%; `-b` 12.0%, `-c` 14.8%), 68.1% of evaluation turns (71.0 / 67.8 / 68.3). The onset in seed 0 was that seed |
| The key stands twice in the prompt at every later pass (`... then x` and `if p and x`) | not raised | raised as a second difference between first and later passes, with its test | **Ruled out**: at the first pass a key with a second mention is read as well as one without (88.1% of 59 against 86.3% of 175; with the gate 86.4 / 86.0), `runs/exp-v22-feed/instead.txt` |
| The diagnostic runs every position eight passes (`thr=1.0`), unlike use | named as a flaw | named as a mechanism (D), with its test | **Ruled out**: with the rules' tokens obeying the gate (1.17 passes a token) the later pass is still 0 of 131, `runs/exp-v22-feed/instead-gate.txt` |
| The stop gate | A thought that defaults to "no" makes pass 0 look as good as the last, so the gate is taught to stop there; add `step[..., 0] < 0` to the target | not raised | The mechanism is real (`SLM.loss`: `target = gain <= delta`; `said.py`: the gate opens on 69.4% of `chain_and` chains in `exp-fresh-a2`). It costs at most the half of training that obeys the gate. To test with the rest |
| A way round the lookup | carry y in the second slot (`p y`, `d y`) so the pass after next need not find the rule again | let each pass POINT at what the next must say, the pointer's keys also holding the two tokens after a place: no word before a key is looked up any more | Not tested. Fable's is the larger change and the only one that removes the backward lookup |
| The recipe of the afternoon | named | proposed as a test: tonight's code, tasks alone, lr 7e-4, `chain_and=30` | Run `exp-v22-recipe` |
| Sums | apply the column layout to `sum` too; say at pass 0 whether the operands are swapped (a - b with a < b swaps them: true, `columns`) | the first end is read back at a third of the second's strength (`aimed` rms 0.09 / 0.31: true, and unchanged from `v22` after the 2,000 steps of `exp-v22-sums3`); `add` and `sub` are 1/218 of the mix each | To test: `--chain-weight 1` with `add` and `sub` boosted |
| 8,192 words | in the recipe | not mentioned | The user's decision of 19:19 stands |

## What neither said and the checks added

- A second seed changes the reading of all four 6,000-step runs: `-b`, `-c` and seed 1 of the unchanged model are the same within 0.5 points (67.8, 68.3, 68.1); seed 0 is the outlier. Nothing at this length separates the three models.
- `exp-fresh-d` (`--near 64` on the unchanged model) did not run: 1,106,542 weights is over `train.py`'s limit of 1,100,000. My mistake.

## The tests, in the order they are run

Fine-tunes from `exp-v22-back2` (the model whose first pass reads the word before 86% and whose later passes never do), each read at `steps-and.txt` "it stands before the first, at a later pass" (0.0% of 471) and "what the second thing follows from, named" (0.0% of 628):

1. `exp-v22-near`: `--near 32` as built (running when this was written).
2. `exp-v22-cw`: `--chain-weight 1` (both).
3. `exp-v22-recipe`: the afternoon's recipe (Fable E1a).
4. The direct questions keyed by a thought, with `--chain-weight 1` (both).
5. `--near` in its second form.
6. The stop-gate guard and y in the second slot (Gemini), if 2-5 leave the rows at zero; the pointing layout (Fable E3) after that.

Then from scratch, on the schedule of a 36,000-step run stopped at 12,000, the unchanged model against whatever moved the rows; and the sums with `--chain-weight 1` and boosted shares.

## What the tests gave (17 November, 00:00-07:20)

Each is a note tagged `result` in the project records, with the files; the README section "What `v22` cannot do yet, and why" has the tables. The two rows are "the second thing, written before the first, named at a later pass" and "what the second thing follows from, named (`d p`)", both 0.0% before.

| Test | The two rows | What it settles |
| --- | --- | --- |
| 1. `exp-v22-near` (`--near 32`, first form) | 0.0% / 0.0% | Nothing by itself |
| 2. `exp-v22-cw` (`--chain-weight 1`) | **82.2%** / 0.0% | Both reviews were right about the loss: a step of a chain counted 1/8 of a token. The later pass lacked signal, not a mechanism |
| 3. `exp-v22-recipe` (Fable E1a) | **96.8%** / 0.0% | The afternoon's recipe works too, at the cost of the held-out words (71.9%) and the stories |
| 4. `exp-v22-keyed` (both: the direct questions keyed by a thought) | 82.4% / 0.0% | As an answer after a thought the read two back works after `and` (92.0%) and not after `then` (4.4% of 477): the failing read is one specific read, not "a thought as a key" |
| 5. `exp-v22-near2cw` (`--near 64`, second form, with the weight) | 85.4% / 0.0% | The mix adds nothing (three tries). Not adopted |
| `exp-v22-sumscw` (the weight, `add` and `sub` at 12) | sums: both digits 40.4 -> 87.6%, a + b of three digits 46.7 -> 85-87% | The sums were the same loss weight, as both said (the digit is slot 0 at 1/8) |
| `exp-v22-ask` (mine: a pass of its own before `d p`) | 81.7% / 0.0% of 544 | A second pass at the answering position is not what the direct question has: dropped |
| 6. `exp-v22-point` (Fable E3: each pass points at its next step; keys that hold the two tokens after a place) | 92.1% / **65.4%** | The only thing that moved `d p`. The model driving is behind after 3,000 steps (72.1% of whole questions against 88.7%): the first pass points worst (57-82%) |
| `exp-v22-find2` (the two-sided keys for `exists`, Fable's aside) | 54% of 76, worse than without | Not like for like (the base had most of the new tasks to learn at once): no verdict |

The pointing layout was then taken further, each step a fine-tune of 3,000 steps from the same model (whole `chain_and` questions with the model driving; the weight alone: 88.7%):

| Step | Whole questions | What it settles |
| --- | --- | --- |
| `exp-v22-point2`: a first pass that says the question's thing and points at the first step | 83.6% (72.1%) | The first pass looking its own step up and pointing as well was most of the gap: first-pass places 88-99.6% (57-82%) |
| `exp-v22-point3`: the direct questions `gives` and `with` point at their answer | 84.7% | "What gives p?" 84.9% (68.4% with the weight alone), the other thing before x 97.0%; but "nothing" answers 16.9%: the pass points anyway |
| `exp-v22-point4`: the gate that says whether a pass points gets the pointer's best score (`--found`) | 81.9% | No gain: the best score is no sign of a match (36 with an answer, 29 without). Taken out |
| `exp-v22-point5`: the pointer has a place for "nowhere", scored where a pass should point at nothing (`--nowhere`) | **93.8%** | "Nothing" answers 92.2% (16.9%), a rule that lacks its second thing 95.6% (70.3%) |

From scratch, one seed, the first 12,000 steps of a 36,000-step schedule and then 2,000 steps with half the sequences obeying the stop gate (14,000 in all):

| | The weight (`exp-fresh-cw`, `-cw-g0`) | The weight and the pointing layout (`exp-fresh-point`, `-point-g0`) |
| --- | --- | --- |
| `d p` at 12,000 / 14,000 steps | 1.9% / 3.8% | 88.0% / 99.7% |
| The second thing written before the first, named | 45.5% / 69.6% (later pass) | 99.0% / 100% |
| Whole questions, the gate deciding, at 14,000 | 86.2% | 93.6% |
| ... yes, chains of 4-7 steps | 49.0% | 91.6% |
| "What gives p?", a rule ends in p | 7.1% | 89.4% |
| ... no rule does | 84.4% | 25.1% (no `--nowhere` in this run) |
| Evaluation turns; stories, bits a character | 84.0%; 0.680 | 85.2%; 0.685 |

Gemini's stop-gate guard (`--chain-runs`) was tested on the same model (`exp-fresh-point-g1`): 93.0% against 93.6% without, yes 93.5% against 95.4%: no gain shown. The stop gate lets chains run once sequences obey it; at step 12,000 of that schedule none does yet, and both models answer "no" (yes 29.9% and 0.2%). Gemini's "y in the second slot" was not tried: the pointing layout made it unnecessary.

`exists` with the pointer's two additions and its second pass always there (`exp-v22-find3`, 2,000 steps): a missing file is answered no 100% of 45, look-alikes listed or not (one pass: 71.1%), and a file that is there is found 54.1% of 37 (86.5%); 3,000 more steps left it there. The pointer was right every time (`runs/diag/exists_scores.py`); the `says` gate, still taught from the pass's state that a pass pointing at nothing does not point, vetoed it. With the gate leaving that to the pointer (`runs/diag/code-point6`, `exp-v22-find5`, 2,000 steps): 100% of 82 turns, both answers, and 100% on short lists, long lists and held-out words. The same fix on the chains (`exp-v22-point6`): whole questions 95.0% (93.8%), nothing lost.

The pointing layout with `--nowhere` from scratch (`exp-fresh-full`, `-full-g0`, `-full18`): at 14,000 steps whole `chain_and` questions 95.8% and the direct questions 96.3% with the gate deciding; the reading questions `who` and `where` formed about 5,000 steps later than in the other two runs (from step 14,000, not 9,000). One run: timing or cost is not known.

Corrections to this page: "A second form is to be built" (`--near`): built and tested, row 5. "The second half is not measured yet" (a thought has one position to look with): measured in part by `runs/diag/by_pass.py` and `relay_probe.py`: with the key in the question "what gives p?" is right 3-7% at the first pass and 65-87% at the second, and no position of the question holds the answer after one pass.
