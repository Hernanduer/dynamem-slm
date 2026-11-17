# Night of 16 November: independent analysis

Line numbers are of `runs/diag/code-next2/` (`slm/model.py`, `slm/tasks.py`, `train.py`) unless a path is given.

## 1. What the files show, most important first

**1. "First pass" and "later pass" differ in two things at once.** A key reached through a rule stands twice in the prompt (`… then x` and `if p and x …`). That holds for all 471 later-pass rows and for 29.1% of the 502 first-pass rows (my count: the diagnostic's questions regenerated from `both`, no model; row counts match `runs/exp-v22-back2/steps-and.txt`). The first pass misses 14.3%. No result separates "the key is a thought" from "the key has a second mention, the one just read".

**2. What the code fixes about a thought.**
- A pass attends only to what was filed for that same pass (`think`, `model.py:710-718`; `held`, `:894-900`). A thought is added at the one position that said it (`:688-692`) and attention is causal (`:169-176`), so no prompt position ever sees a thought. A lookup keyed by a thought is therefore one position with two blocks.
- A key in the prompt can be worked on by every position from the key on, with the prelude too. `runs/diag/before_why.py:39` lets the gate run several passes, while a chain's first thought must be right at pass 0 (`runs/diag/steps_and.py:49`). The 89.7% asked directly and the 85.7% in the chain are not one test.
- The word before never arrives first-hand: p's position cannot know that x follows. p must be copied into x's position and again from there, exactly. The word after is copied once from its own place; x only has to be recognisable in that place's key. Heads are 32 wide, a word vector 64 (`Config`, `model.py:52`, `:65`).
- Two results fit this. `gives` / `with` fall to 52.7 / 58.4% on held-out words, from 85-100% (`runs/exp-v22-back2/held-words.txt:19-20`). From scratch the direct lookup crawls, 0.8 to 17.6% (`runs/exp-fresh-a/before-why.txt`, `runs/exp-fresh-a2/before-why.txt`).
- A halted position leaves, for pass r, the keys and values of its frozen state plus `passes[r]`, in both blocks (`model.py:715-717`, `:919-926`). `steps_and.py:43` scores with `thr=1.0`: nothing halts and the rules run eight passes. At inference tokens run 1.1 on average (`runs/exp-v22-back2/thresholds.txt`, last line). Fine-tunes train half their sequences each way (`train.py:206-207`).

**3. Not the architecture, the amount, or the test words.**
- `exp-and-n`, a fine-tune of `v21`, names second things at later passes 95.8% of 1,092 with the orders mixed (`runs/exp-and-n/steps-and.txt`), so at least 91% in before-order.
- About half of tonight's 471 rows draw the same 48 words (`World.open`, `tasks.py:203`) and all fail.
- What differs from that run: lr 7e-4 against 3e-4, no stories and `chain_and=30` (`runs/diag/chain-and/exp-and-named.sh`), 48 words in training, the layout, the parent.
- My rough estimate of `chain_and` tokens seen: 4,000 × 12,288 × 14% there; 9,000 × 24,576 × about 5.5% by `exp-v22-feed`, which is more.

**4. No fault found** in the gold thoughts, the supervision or `steps_and.py` for these rows.
- Labels and path grow together (`tasks.py:577-594`).
- `d p` is one pass of two slots (`said`, `tasks.py:94-108`).
- Thoughts are shifted to the saying position alike in `loss` (`model.py:802`) and the diagnostic (line 42).
- Pass r is scored against item r (`model.py:826`, `steps_and.py:47-49`).

Three things in the diagnostic can still mislead: `thr=1.0`; conversations made only of `chain_and` questions sharing words inside one attention window (lines 24-33); and point 1.

## 2. The readings

| | Verdict |
| --- | --- |
| 1 | Half. "Cannot be taught by fine-tuning" is contradicted by `exp-and-n`; say "was not, at lr 3e-4 with open lists". "The key's own position looks" fits the direct questions. At pass 0 it needs the prelude to have put p at x's place (block 1 reads prelude states there, `model.py:715-717`), which the README's probe denies (`README.md:666-668`). One of the two is wrong (E0c). |
| 2 | Partly. The projection trained (norm 4.6 beside 6.5 for the unit scales, slot 0). Slot 1's is one direction (singular values 5.96, 0.19) and slot 0's is led by one (4.07, 1.30): a flag, not the word laid elsewhere (my inspection of `runs/exp-v22-feed/model.pt`). There is no control of the same 3,000 steps, so "other passes up" cannot be credited to it. Shown insufficient, not absent. |
| 3 | Pointing: yes (99.7-100%). "Arithmetic fails": not shown. With one digit read back the pass is right 56.8% and 39.9% (`runs/exp-v22-sums3/sums-why.txt`, `runs/exp-fresh-a2/sums-why.txt`), so reading the digit out may be the failing step. The first end comes back at a third of the second's strength (`aimed` rms 0.09 / 0.31, my inspection). "Unlearning" is not supported: from scratch 17.3% at 12,000, the fine-tune 40.4% at 2,000. `add` and `sub` are 1 of 218 each (`tasks.py:1294`, my sum with the boosts). |
| 4 | Holds. |
| 5 | "No gain" holds. "May delay" is unproven: at step 5,000 logic was 50.3 / 51.2 / 55.0 for a / b / c, and a alone jumped to 58.7 by 6,000 (`runs/exp-fresh-a.log`, `-b.log`, `-c.log`, lines 69, 83). That is one transition's timing. |
| 6 | Not tested. Its base, b, looks nothing up (plain rule 12.0%, `runs/exp-fresh-b/steps-and.txt`). `nearby` adds three tokens in one space of rank 64, one word's width (`runs/diag/code-near/slm/model.py:495`). |
| 7 | Architecture: yes. Data: not before one run moves the two rows off zero, because `--adapt-by chains` pours share into them (`runs/exp-fresh-a2.log:85`: sub ×4.2, gives ×3.1, 10 tasks under ×0.5). |

## 3. Mechanisms, and the test that tells each apart

| | Mechanism | Its mark |
| --- | --- | --- |
| A | Two mentions: looking up the key's own place lands on the mention just read (`… then x`) | The pass says the word two before that mention. First-pass rows with a second mention ≤ 55%, without ≥ 95% (E0a, E0b) |
| B | The after-lookup answers first: in `if p and x then y`, y stands two after x, as in a plain rule | The pass says y in ≥ 70% of the rows (E0a) |
| C | No lookup of its own place from a thought; at pass 0 the key's prompt position looks and the answer position copies | E0c. For `d p` the right word ranks 797 (brief): not A, which would rank it 2 or 3 |
| D | Rule positions are eight passes deep, not frozen | Later-pass row above 5% with the gate (E0d) |
| E | Copying a word twice does not scale past a short list | E1b ≥ 80% where E1a is near 0 |

My guess is B and C together: each new piece is useless without the other, which would explain "stuck, not slow".

## 4. Experiments, ranked (about 5 hours)

All thresholds are mine.

| | Change | Run | Decides |
| --- | --- | --- | --- |
| E0 | No training, 20 minutes. (a) `runs/diag/derived_prob.py`: class what is said at the two rows. (b) `steps_and.py:52`: split by a second mention of the key. (c) Mask in `Block.forward` (`model.py:152`), patched as `runs/diag/place_probe.py:28-29` patches `repoint`: answer position to the rule's tokens, then to the question's key, at pass 0. (d) `steps_and.py:43` with the gate, only the scored position forced (`explore`) | `exp-v22-back2` | Table above. (c) 85.7% falls under the first mask only: the answer position looks. Under the second only: reading 1 holds, and the place probe is wrong |
| E1 | The afternoon's recipe on tonight's code: tasks alone, lr 7e-4, `chain_and=30`, 4,000 steps, 12 minutes each. (a) As is. (b) If a fails, `WIDE = 0` (`tasks.py:56`). (c) If b fails, `runs/diag/chain-and/tasks.py` on `v22` | from `exp-v22-back2` | "Before, at a later pass" ≥ 50% in a: the recipe was the block. In b: open lists are (go to E3). In c: tonight's layout is. In none: the parent is, and only E4 tells |
| E2 | `--chain-weight 1` (`runs/diag/code-next3/slm/model.py:863-866`) with lr 1e-3. Also a form of `before` (`tasks.py:613`) whose key is not in the question ("what goes with what follows a?", thought x, answer p), so a thought-keyed lookup carries an answer's weight: 7 passes of 8 against 1 (`model.py:824`) | `exp-v22-back2` + 3,000 | Either row ≥ 10% is a start. Both under 1%: signal is not it |
| E3 | Hand the word over first-hand. In `SLM.aims` (`model.py:568-578`) a place's key also holds `spot` of the two tokens after it, where they precede the pointing position (`:641-642`; in `step`, `:912-914`). +10,752 weights: 1,074,286. In `both`, each pass points at what the next must say, as `links` does (`tasks.py:464-471`); the next pass reads it back (`model.py:609-610`). No lookup of a word before a key remains. It would also tell `tmp.txt` from `tmp2.txt` | `exp-v22-back2` + 3,000, then 12,000 from scratch | `said.py` place on `chain_and` ≥ 80% and both rows ≥ 50%. Under 10%: drop it |
| E4 | One cosine from scratch, 24,000 steps (90 minutes), `v22`'s kind, with what passed above. Copy `model.pt` every 2,000 steps (`train.py:245` overwrites it) and run the three diagnostics on each | from scratch | Direct "before" ≥ 50% and the first pass ≥ 40% by 24,000; otherwise the lag is not a matter of length |
| E5 | Sums: a linear read-out of what `repoint` returns (`model.py:610`) for each digit. If ≥ 95%: `--chain-weight 1` with `add=6 sub=6`. If not: lay the two ends on fixed reshuffles, as the slots are (`:409-412`) | `exp-v22-sums3` + 3,000 | "Both digits" ≥ 60% |

## 5. Recipe for the real run

- **Architecture:** `v22`'s kind, 1,063,534, without `--kv-heads`, `--feed-rank`, `--aim-rank`, `--near`. Add E3's keys only if E3 passes.
- **Tasks:** tonight's, with `chain_and` in the layout that E1 or E3 clears. Sums a column a pass only if E5 reaches 60%, else `v22`'s.
- **Mix:** tonight's boosts with `--adapt-max 2`.
- **Schedule:** one cosine, lr 2e-3, warmup 500, 36,000 steps, no restart.
- **Checkpoints:** every 2,000 steps, `steps_and`, `before_why`, `sums_why` on a kept copy.
- **Expect, from a and a2:** first-pass plain rule ≥ 80% by 6,000; later-pass plain rule ≥ 85% and direct "before" ≥ 15% by 12,000.
- **Intervene:** stop if a milestone is missed by 4,000 steps. If both zero rows are under 2% at 18,000 (my guess at a fair wait), set `chain_and` back to 6 and go on.

## 6. Method

- **One seed:** compare the step at which a row passes 50%, on two seeds, not a score at 6,000.
- **No checkpoints between evaluations:** copy them; one run then gives a curve.
- **Warm restart:** a2 went from 2e-4 to 1.1e-3 with no ramp (`train.py:200-201`; `runs/exp-fresh-a.log:81`, `runs/exp-fresh-a2.log:2`) and fell 71.0 to 69.2 (`runs/exp-fresh-a2.log:13`). Good for "does it form" only.
- **Fine-tunes:** three restarts of 3e-4 in a row (`runs/diag/exp-v22q.sh:26`), and `exp-v22-feed` lacks a control.
- **Scoring regimes:** passes are scored three ways (`thr=1.0`, the gate, own thoughts). Add E0d, and ask one question a conversation.
- **Place probe:** it fits one linear map on every position for the exact token (`place_probe.py:41-45`). It cannot see a rough trace, and the README does not name its checkpoint. Fit it on positions after `and`, and report k = 1 as a check.

## Files read

- **Reviews and docs:** `docs/reviews/2026-11-16-night-brief.md`; `docs/reviews/2026-11-16-gemini-carbon-high.md` (A1, D2, section 5); `README.md` (560-709).
- **Code:** `runs/diag/code-next2/` (`slm/model.py`, `slm/tasks.py` in part, `train.py`); `runs/diag/code-next3/` (diff against it); `runs/diag/code-near/slm/model.py` (`nearby`); `probe.py` (`Script`); `evaluate.py:23`.
- **Diagnostics in `runs/diag/`:** `steps_and.py`, `before_why.py`, `hops_and.py`, `said.py`, `derived_prob.py`, `place_probe.py`; heads of `attn.py`, `back_look.py`, `sums_why.py`.
- **Run scripts:** `exp-fresh*.sh`, `exp-v22q.sh`, `exp-v22r.sh`, `exp-v22u.sh`, `chain-and/exp-and-named.sh`.
- **Results:** `runs/exp-v22-back2/`, `exp-v22-back/`, `exp-v22-feed/`, `exp-v22-sums3/`, `exp-fresh-a/`, `-a2/`, `-b/`, `-c/`, `exp-and-n/`.
- **Logs:** the four from-scratch runs, `exp-v22-back2`, `exp-v22-feed`, `exp-and-n`.
- **Two light CPU checks of my own:** the count in point 1 (generator only), and parameter norms of six `model.pt` files (no forward pass).
