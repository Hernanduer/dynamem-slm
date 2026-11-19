# Data review: Gemini Neon (XHigh), 19 November 2026

Asked for by the user on the night of 18 November ("Use Gemini neon xhigh to determine what new data should be added, or
how data should be modified to get more and better results from the model", D100) and run by the main session with
`agy --model gemini-4-neon-xhigh --mode plan --sandbox` on the brief `2026-11-19-data-brief.md`, read-only, from 00:57 to
01:20 local. The text below is Gemini's, unchanged. What was built and measured from each item is in the project records
(the notes tagged `gneon2`) and in `docs/RESULTS.md`.

---

# Data review: what to add or change (19 November 2026)

All measurements below come from existing result files (`runs/colab/exp-mxb-d1-g0/`, `runs/colab/exp-mxs-nq-g0/`, `runs/colab/exp-long1/`) and read-only CPU probes (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2`, no gradients) run on `runs/colab/exp-mxb-d1-g0/model.pt` (the current tree's adopted base, 14k steps), `runs/colab/exp-long1/model.pt` (70k steps), and `data/mix/mix1-train.txt`.

---

## 1. The five changes to run first

Each change is independent, adds 0 base weights, preserves `eval-code-rec1` and `eval-code-var2` comparisons, and can run alone on the short schedule (12,000 + 2,000 steps).

### 1. Pointer-match chain for `passage` yes/no questions

- **What changes:** Give the yes/no branch of `passage` (`is_color`, `does_have`, `is_where`, `does_like`) a pointer chain that finds the fact in the passage (sharing `who`/`color`/`where`'s lookup) and then points at the passage's value inside the question—or `NOWHERE` if the question asks a different value.
- **Exact change:** [slm/tasks.py](file:///home/lucas/agents/slm/slm/tasks.py#L1591-L1663) (`passage`):
  1. In sentence construction (lines 1599–1602), also record `src["likes_p", who] = (i, 0)` so `"does P like F?"` can point at `P` in `"{who} likes {food}."`.
  2. In the yes/no branch (lines 1644–1657), compute `prompt` first (`reword(...)`), find `q_start = len(prompt) - len(w.q[2])`, and build `(steps, spots)` where pass 0 points at the subject in the answering passage sentence (`src[kind, key]`) and the final thought pass says the true passage value and points at that value *inside* `prompt[q_start:]` if `yes`, else `NOWHERE`:
     - `is_color` (`The kitchen is orange?`, true color `blue`): `steps = [key, actual]`, `spots = [passage_spot(key), q_spot(actual) if yes else NOWHERE]`.
     - `does_have` (`Does Lily own the cake?`, owner chain `hands[key]`): `steps = [key] + hands[key]`, `spots = [passage_spot(key)] + [QUIET] * (len(hands[key]) - 1) + [q_spot(cap(owner)) if yes else NOWHERE]`.
     - `is_where` (`Is the cat in the box?`, true place `under the bed`): `steps = [key, f"{p0} {p2}"]` (preposition + noun in 2 slots), `spots = [passage_spot(key), q_spot(actual) if yes else NOWHERE]`.
     - `does_like` (`Does Tom like eggs?`, Tom likes `rice`): `steps = [key.lower(), actual]`, `spots = [passage_spot(key), q_spot(actual) if yes else NOWHERE]`.
  3. Example turns (wire format + chains on `at=0`):
     - `<user>The fire is orange. Anna likes juice. Tom has a blue kitchen. The kitchen is orange, yes or no?<asst>no<eot>`
       - `at=0` (`no`): pass 0 `kitchen` -> `kitchen` in `Tom has a blue kitchen.`; pass 1 `blue` -> `NOWHERE`.
     - `<user>Mary has a red toy. Ben has a gray cake. Ben gave the cake to Lily. Does Lily own the cake?<asst>yes<eot>`
       - `at=0` (`yes`): pass 0 `cake` -> `cake` in `Ben gave the cake to Lily.`; pass 1 `ben` -> `QUIET`; pass 2 `lily` -> `Lily` in `Does Lily own the cake?`.
     - `<user>Tom likes rice. Anna likes eggs. tell me if Tom likes eggs.<asst>it does not say<eot>`
       - `at=0` (`it`): pass 0 `tom` -> `Tom` in `Tom likes rice.`; pass 1 `rice` -> `NOWHERE`.
- **Evidence:**
  - [slm/tasks.py:1620](file:///home/lucas/agents/slm/slm/tasks.py#L1620), [slm/tasks.py:1644-1662](file:///home/lucas/agents/slm/slm/tasks.py#L1644-L1662): yes/no turns leave `about = None`, so `spots = None` (no pointer) and pass 2 must judge equality between a `reread` token and an arbitrary position in a reworded question.
  - [runs/colab/exp-mxb-d1-g0/eval-code-var2.txt:25-28](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0/eval-code-var2.txt#L25-L28): `passage` is **86.5%** while `who` is **98.4%**, `color` **97.3%**, `where` **99.6%**.
  - CPU probe on `exp-mxb-d1-g0` (12 single-task `passage` convs of 1,024 tokens, 313 turns): `wh_other` **112/112 (100%)**, `what_does` **73/75 (97%)**, whereas yes/no collapses—`is_color` **37/69 (54%)**, `does_have` **5/11 (45%)**, `does_like_yes` **10/13 (77%)**, `does_like_unsaid` **9/11 (82%)**, `is_where` **18/22 (82%)**. In **44 of 47 (93.6%)** failing yes/no turns, the model said the **exact gold thoughts** (`['kitchen', 'blue']`, `['cake', 'ben']`) and still answered the wrong `yes`/`no`. On 32-conv `held_words` CPU probe, `passage` drops **91.1% -> 72.7%** (-18.4%).
- **Expected move & risk:** `passage` on `eval-code-rec1` and `eval-code-var2` from **86.5% -> 96–98%** (+10–11 pts, ~+0.6–0.8 pts overall, `english` +2.5 pts); `held_words.py` `passage` **72.7% -> ~88–92%**. Low risk; check `is_where` span length (`under the bed`, 3 tokens) and make sure `q_spot` searches only `prompt[q_start:]` so distractor occurrences in the passage are never pointed at.
- **Share & user decision:** `passage` is weight 10 / 211 (**4.7%** of task turns, **2.4%** of all batches; yes/no is ~40% of `passage`). Needs user's decision: **no** (chains only; prompts, answers, weights, and test sets unchanged).

---

### 2. Cue-varied `WORDED` expansion (breaking locked cue words) + `"every"` in `unseen.py`

- **What changes:** Add cue-varied templates to `WORDED` for the question kinds whose current templates lock onto one trigger word, remove the misleading `"write "` prefix in `WORDED["concat"]`, and add `"every"` to `runs/diag/unseen.py` so `UNSEEN["is a"]` is actually measured.
- **Exact change:** [slm/tasks.py](file:///home/lucas/agents/slm/slm/tasks.py#L88-L157) (`WORDED`) and [runs/diag/unseen.py](file:///home/lucas/agents/slm/runs/diag/unseen.py#L27) (`NAMES`):
  1. Add templates verified to use only words in the 4,096-word list, zero `held()` words (outside `TAUGHT`), and zero overlap with `UNSEEN`:
     - `"where"`: `"what spot is the {} in?"`, `"which spot has the {}?"`, `"tell me the spot of the {}."`, `"the {} is sitting where?"`, `"at which spot can we find the {}?"`, `"what place has the {}?"`.
     - `"sum"`: `"what is the result of {}?"`, `"what is the value of {}?"`, `"{} makes what?"`, `"{} comes to what?"`.
     - `"gives"`: `"what makes {}?"`, `"what starts {}?"`, `"what comes before {}?"`, `"which one makes {}?"`, `"{} needs what?"`, `"tell me what makes {}."`.
     - `"is a"`: `"{0} is {1}, isn't it?"`, `"{0} is {1}, really?"`.
     - `"cmp"`: `"{0} {2} {1}, right?"`, `"is it true that {0} {2} {1}?"`, `"is {0} really {3} than {1}?"`.
     - `"true"`: `"{} is true, right?"`, `"is {} really true?"`.
     - `"read"`: `"look at {}"`, `"check {}"`, `"view {}"`, `"print {}"`, `"give me {}"`, `"show me what is in {}"`.
     - `"recall"`: `"{}, tell me."`, `"{}, what was it?"`, `"do you remember {}?"`, `"what is the value of {}?"`, `"tell me what {} is."`.
     - `"with"`: `"what is next to {}?"`, `"what is beside {}?"`, `"what is together with {}?"`, `"{} is with what?"`.
     - `"color"`: `"what shade is the {}?"`, `"the {} is painted what color?"`, `"how is the {} colored?"`.
     - `"has"`: `"whose {} is it?"`, `"who is holding the {}?"`, `"which person has the {}?"`, `"the {} is held by who?"`.
  2. In `WORDED["concat"]` ([slm/tasks.py:149](file:///home/lucas/agents/slm/slm/tasks.py#L149)), replace `"write {0} and then {1} into {2}"` with `"combine {0} and {1} into {2}"` or `"put {0} and then {1} into {2}"` (or keep it and ensure `concat` sees `"put"`/`"join"` cleanly; verify `"combine"` in 4k vocab—use `"put {0} and then {1} into {2}"`, 100% in 4k and non-`held`).
  3. In [runs/diag/unseen.py:27](file:///home/lucas/agents/slm/runs/diag/unseen.py#L27), add `"every"` to `NAMES`. (Keep `WORDED[kind][0]` and `UNSEEN` untouched.)
  4. Example turns (wire format + existing chains unchanged):
     - `<user>The bear is on the wheel. The cat is under the table. what spot is the bear in?<asst>on the wheel<eot>` (`at=0`: `bear` -> `bear` in `The bear is on the wheel.`).
     - `<user>if queen then bloom. if bloom and storm then cup. storm is true. what makes bloom?<asst>queen<eot>` (`at=0`: `bloom` -> `queen` in `if queen then bloom.`).
     - `<user>Every flower is a drum. Lucy is a flower. Lucy is a drum, isn't it?<asst>yes<eot>` (`at=0`: `lucy` -> `flower`, `flower` -> `drum`, `drum` -> `NOWHERE`).
- **Evidence:**
  - [runs/colab/exp-mxb-d1-g0/unseen2.txt](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0/unseen2.txt#L3-L18): unseen 1 **87.2%**, unseen 2 **77.7%**; dead cells are `"what comes out of {}?"` (**1.6%**), `"what do we need for {}?"` (**3.0%**, fell from 30.0%), `"in what place is the {}?"` (**12.5%**), `"{}, what is it?"` (**57.4%**), `"let me see {}"` (**67.2%**); and `is {0} {1}?` has **0 turns** because `"every"` was never added to `unseen.py:27`.
  - Automated `WORDED` cue-lock audit + 16-turn CPU probe per unseen wording on `exp-mxb-d1-g0`:
    - `WORDED["where"]` ([slm/tasks.py:118-119](file:///home/lucas/agents/slm/slm/tasks.py#L118-L119)) has `"where"` in **7 of 7** templates -> on `"in what place is the bear?"` (4/16), the model thinks `['on']`/`['under']` instead of `['bear']`.
    - `WORDED["sum"]` ([slm/tasks.py:102](file:///home/lucas/agents/slm/slm/tasks.py#L102)) has 0 `"comes"`/`"result"`/`"value"` templates -> on `"what comes out of 44 + 90?"` (1/16), the model emits **`thoughts=[]`** and never triggers `columns`.
    - `WORDED["gives"]` ([slm/tasks.py:92-93](file:///home/lucas/agents/slm/slm/tasks.py#L92-L93)) has 0 prerequisite verbs -> on `"what do we need for bloom?"` (0/16), the model thinks `['bloom']` and answers `'no'` on all 16 turns.
    - On the unmeasured `UNSEEN["is a"]`: `"is it true that {0} is {1}?"` scores **16/16 (100%)**, while `"{0} is {1}, is that so?"` scores **3/16 (19%)**—the model finishes the entire chain (`anna -> ... -> hat`) and then outputs `nothing`/`it` instead of `yes` (same failure on `cmp` `"{0} {2} {1}, is that so?"`: 11/16, chain right -> outputs `no`).
    - On `concat` (`steps/86` CPU probe), `"write draft3.txt and then log3.txt into x2.txt"` emits `<write>` instead of `<read>`.
- **Expected move & risk:** `unseen2.txt` unseen 1 **87.2% -> ~94–96%**, unseen 2 **77.7% -> ~88–92%** (dead cells jumping +40–75 pts each); `"is a"` unseen 2 **19% -> ~75–90%**. Risk: spreading each task over ~10–13 templates instead of 6–8 can cost ~0.3–0.5 pts on `eval-code-rec1` at 14k (bare first wording seen less often).
- **Share & user decision:** Touches all reworded tasks (~80% of task turns, ~40% of all batches). Needs user's decision: **no** to test against `eval-code-rec1`, `eval-code-var2`, and `unseen2.txt` (the first-eight N089 aggregate is unchanged); **yes** before changing the tree's canonical `eval` test set or replacing `unseen2.txt`'s headline `every question` row with `"every"` included.

---

### 3. Fix `worked()`'s final-pass column overwrite and Markov shrink bug (`sub`, `add`, `mul`, `sum`, `solve`, `evalto`)

- **What changes:** In `worked()`, stop repeating the last column pointer on the final pass of every digit's chain (`QUIET` instead of `aims[-1]`) and replace the off-by-one/borrow-losing `down` backtracking for leading-zero cancellation in `sub` with a 100%-Markov 1-shrink carry-over and 2-shrink jump to units.
- **Exact change:** [slm/tasks.py](file:///home/lucas/agents/slm/slm/tasks.py#L1144-L1178) (`worked`):
  1. Keep `aims` of length `len(digits)` (one pointer per column read, NO `aims = aims + aims[-1:]`), and append `QUIET` (`(-3, -3)`) as the spot of the **final** pass of every digit's chain (including the carry-out pass `f"{c}0"` and the sign chain `s0` when `op == "-" and a < b`):
     - Normal digit `q` (no shrink): `chain = says[:q + 2]`, `where = aims[:q + 1] + [QUIET]`.
     - Sign chain `s0` (`op == "-" and a < b`): `where = aims[:len(s0) - 1] + [QUIET]`.
  2. For leading-zero cancellation in `sub` (`q == written - 1` and `len(digits) > written`, with `m = len(digits)` <= 3):
     - **1-digit shrink** (`m - written == 1`, e.g. `102 - 59 = 43`, `831 - 750 = 81`, `54 - 53 = 1`): pass `m` reads col `m - 1` (diff = `0`) while `reread` ALREADY holds `says[m - 1]` = `f"{digits[m - 2]}{c}"` (the exact leading answer digit, borrow already applied!). So pass `m` keeps that digit: `says_top = says[:-1] + [f"{digits[q]}0"]`, `where_top = aims[:m] + [QUIET]` (4 passes instead of 5 for 3-digit operands; zero lost borrow!).
     - **2-digit shrink** (`m == 3, written == 1`, e.g. `504 - 498 = 6`): pass 3 sees col 2 is `0` AND `prev` (`says[2]`) is `'01'`, so it says `'00'` and points at `aims[0]` (units—which NEVER has an incoming borrow!), and pass 4 computes col 0 (`4 - 8 -> 6`, `'60'`) with `QUIET`: `chain = says + [f"{digits[0]}0"]`, `where = aims[:3] + [aims[0], QUIET]`.
  3. Example turns (wire format + chains):
     - `<user>45 - 743 is?<asst>-698<eot>`
       - `at=0` (`-`): `0` -> `(5, 3)`, `20` -> `(4, 4)`, `00` -> `(-, 7)`, `31` -> `QUIET`.
       - `at=1` (`6`): `0` -> `(5, 3)`, `81` -> `(4, 4)`, `91` -> `(-, 7)`, `60` -> `QUIET` (was `(-, 7)`).
       - `at=2` (`9`): `0` -> `(5, 3)`, `81` -> `(4, 4)`, `91` -> `QUIET`.
       - `at=3` (`8`): `0` -> `(5, 3)`, `81` -> `QUIET`.
     - `<user>what is 102 - 59?<asst>43<eot>`
       - `at=0` (`4`): `0` -> `(2, 9)`, `31` -> `(0, 5)`, `41` -> `(1, -)`, `40` -> `QUIET`.
       - `at=1` (`3`): `0` -> `(2, 9)`, `31` -> `QUIET`.
     - `<user>what is 504 - 498?<asst>6<eot>`
       - `at=0` (`6`): `0` -> `(4, 8)`, `61` -> `(0, 9)`, `01` -> `(5, 4)`, `00` -> `(4, 8)`, `60` -> `QUIET`.
- **Evidence:**
  - [slm/tasks.py:1156](file:///home/lucas/agents/slm/slm/tasks.py#L1156) (`aims = aims + aims[-1:]`) and [slm/tasks.py:1162-1163](file:///home/lucas/agents/slm/slm/tasks.py#L1162-L1163) (`down` appends `[aims[j]]` one pass late AND loses col `j - 1`'s borrow).
  - [runs/colab/exp-mxb-d1-g0/eval-code-var2.txt:7-8](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0/eval-code-var2.txt#L7-L8): `sub` is **77.8%** (`84.3%` on `rec1`), `add` **90.5%**.
  - CPU probe on `exp-mxb-d1-g0` (8 single-task `sub` convs, 466 turns): `pos_same` **182/208 (88%)**, `neg_same` **175/216 (81%)**, **`pos_shrink` 1/21 (5%)**, **`neg_shrink` 2/21 (10%)**. Pass-by-pass logit trace on failing `sub` turns proves the `aims[-1]` overwrite directly:
    - `45 - 743 = -698` (`off=1`, gold `'6'`): `r=0..3` predicts `['0', '8', '9', '6']` (`stop=0.49` at `r=3`), then `r=4` reads `'60'` + repeated `(-, 7)` and overwrites `'6'` with **`'7'`** (`7 - 0 - 0`).
    - `177 - 673 = -496` (`off=1`, gold `'4'`): `r=0..3` predicts `['0', '6', '9', '4']` (`stop=0.49` at `r=3`), then `r=4` reads `'40'` + repeated `(1, 6)` and overwrites `'4'` with **`'5'`** (`6 - 1 - 0`).
    - `867 - 444 = 423` (`off=0`, gold `'4'`): `r=0..3` predicts `['0', '3', '2', '4']`, then `r=4` overwrites with **`'6'`**.
    - `831 - 750 = 81` (`off=0`, gold `'8'`): `r=0..4` predicts `['0', '1', '8', '0', '8']`, then `r=5` overwrites with **`'0'`**.
- **Expected move & risk:** `sub` on `eval-code-rec1`/`var2` from **78–84% -> 92–96%** (+10–14 pts); targeted `sub` shrink probe (`pos_shrink` + `neg_shrink`, 200 turns) from **7% -> ~85–90%**; `add`/`sum`/`solve`/`evalto` +1–3 pts (and steadier on `row_probe.py` after 8+ turns). Low risk: changing the final spot from `aims[-1]` to `QUIET` only removes conflicting input on the answer pass; test that `chain_misses` still lets the gate stop one pass early when `r=3` already answers.
- **Share & user decision:** 6 tasks (`add` 2, `sub` 2, `mul` 4, `sum` 2, `solve` 3, `evalto` 3) = 16 / 211 (**7.6%** of task turns, **3.8%** of all batches). Needs user's decision: **no** (chains only; prompts, answers, weights, and test sets unchanged).

---

### 4. Short-circuit pointer chain for `bexpr` (`bool`, `solve`, `evalto`) + fix `aside("false")`

- **What changes:** Give boolean expressions in `bexpr` (`t_bool` and the boolean halves of `t_solve` and `t_evalto`) a short-circuit pointer chain using `bool_var`'s `not true -> false` mechanism, and stop `aside()` from holding bare `"false"` out of training.
- **Exact change:** [slm/tasks.py](file:///home/lucas/agents/slm/slm/tasks.py#L606-L638) (`bexpr`, `expr`, `t_bool`), [slm/tasks.py:2168-2203](file:///home/lucas/agents/slm/slm/tasks.py#L2168-L2203) (`t_solve`, `t_evalto`):
  1. Fix the `aside("false")` bug: `zlib.crc32(b"false") % 8 == 0`, so `SPLIT == "train"` currently rejects 100% of bare `"false"` turns while keeping 100% of bare `"true"` turns (`crc % 8 == 5`). In `t_bool` (line 636) and `expr` (line 625), use `if (s in ("true", "false") and SPLIT != "held") or aside(s):` (or disallow bare depth-0 literals in `bexpr` when `depth >= 1`).
  2. Have `bexpr_chain(node)` walk the expression tree left-to-right with short-circuiting (zero stack needed!):
     - Pass 0 says `"true"` and points at the leftmost atomic span (`a op b`, or literal).
     - After evaluating a leaf `(a op b)` -> `v`, if wrapped in `not (...)`, point at that `not` token, next pass says `f"not {v}"` (`QUIET`), pass after says `tf(not v)`.
     - After evaluating the left child `L` of `(L op R)` to `v`: if `(op == "and" and not v)` or `(op == "or" and v)`, **short-circuit** (skip `R` completely, climb to parent `not`/next sibling or `NOWHERE`); otherwise `(L op R) == R`, so drop `v` and point at the leftmost atomic span of `R`.
     - Verified on 5,000 random `bexpr(r, 1..3)` trees: 5,000/5,000 match Python `eval`, **98.1%** fit in `<= 7` passes (`STEPS`), 100% fit in `<= 13` passes (`REACH = 24`); redraw expressions whose chain exceeds `REACH`, just as `valued()` (`bool_var`) does.
     - Attach the chain via `think` in `t_bool`, `env.think` (using `env.spot`) in `t_solve`, and `env.think_body` (using `env.asked`) in `t_evalto`.
  3. Example turns (wire format + chains):
     - `<user>what is not (false and false) or not (false and true)?<asst>true<eot>`
       - `at=0` (`true`): `true` -> `false and false`, `false` -> `not` (left), `not false` -> `QUIET`, `true` -> `NOWHERE` (short-circuits `or`).
     - `<user>eval not (true and true) and ((false or false) or (true or false))<asst>false<eot>`
       - `at=0` (`false`): `true` -> `true and true`, `true` -> `not` (left), `not true` -> `QUIET`, `false` -> `NOWHERE` (short-circuits `and`).
     - `<user>what does memo3.txt come to?<asst><read>memo3.txt<end><res>not (true and true)<end>false<eot>`
       - `at=0` (`false`): `true` -> `true and true`, `true` -> `not`, `not true` -> `QUIET`, `false` -> `NOWHERE`.
- **Evidence:**
  - [slm/tasks.py:633-637](file:///home/lucas/agents/slm/slm/tasks.py#L633-L637): `t_bool` has no chain at all, while `t_bool_var` (which has variable lookup + chain) scores **99.2%** on `eval-code-var2`.
  - [runs/colab/exp-mxb-d1-g0/eval-code-rec1.txt:2](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0/eval-code-rec1.txt#L2) and [eval-code-var2.txt:2](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0/eval-code-var2.txt#L2): `bool` is **79.7% / 89.4%**.
  - CPU probe on `exp-mxb-d1-g0` (8 single-task `bool` convs, 604 turns): `ops=0` **78/78 (100%)**, `ops=1` **211/216 (98%)**, **`ops=2` 56/84 (67%)**, **`ops=3` 91/126 (72%)**, **`ops=4+` 65/100 (65%)**. In our 64-conv eval autopsy, 100% of `solve` (1/1) and `evalto` (1/1) failures were their un-chained `bool` half (`sum` half was 29/29 = 100%).
  - 32-conv `held_words` CPU probe on `exp-mxb-d1-g0`: `bool` drops **77.3% -> 57.1%** (-20.1%), and `exp-mxb-d1-g0` fails bare `"false is?"` / `"tell me false."` **100%** (predicts `true`), confirmed by `zlib.crc32(b"false") % 8 == 0`.
- **Expected move & risk:** `bool` on `eval-code-rec1`/`var2` from **80–89% -> 96–99%** (+10–15 pts); `held_words.py` `bool` from **57% -> 95%+** (+38 pts); `solve` and `evalto` +3–5 pts. Low risk; redrawing the 1.9% of depth-3 trees with >7 passes in Stage 1 keeps Stage 1 inside `STEPS` without touching `eval-code-rec1`/`var2`.
- **Share & user decision:** `bool` (4) + half of `solve` (1.5) + half of `evalto` (1.5) = 7 / 211 (**3.3%** of task turns, **1.7%** of all batches). Needs user's decision: **no** (chains + `aside("false")` train fix only; test sets and weights unchanged).

---

### 5. Clean `mix1` open-text turns in `slm/stories.py` (strip `TinyDialogues` `Role:` prefixes, fix `TinyHelen` 21.4% mis-splits, stop `"tell a story"` on `Tatoeba` & `TinyHelen` lessons)

- **What changes:** Clean how `slm/stories.py` turns `data/mix/mix1-train.txt` into `<user>...<asst>...<eot>` turns so `TinyDialogues` stops burning 19.8% of its tokens on byte-spelled `Role:` tags, `TinyHelen` instructions stop mis-splitting 21.4% of turns, and `"tell a story"` only trains on actual stories.
- **Exact change:** [slm/stories.py](file:///home/lucas/agents/slm/slm/stories.py#L33-L54) (`PARTS`, `pairs`, `request`):
  1. Split `PARTS[700181]` into all 5 layout kinds (exact indices from [data/mix/mix1.manifest.json](file:///home/lucas/agents/slm/data/mix/mix1.manifest.json#L5-L41)):
     `((449980, "story"), (560005, "talk"), (611463, "ask"), (640180, "other"), (700181, "sents"))`.
  2. For `how == "talk"` (`TinyDialogues`): strip leading speaker label `re.sub(r"^[^:]{1,30}:\s*", "", line)` and strip matching outer double quotes `line[1:-1]` when the whole line is one quoted utterance (`line[0] == line[-1] == '"' and line.count('"') == 2`).
  3. For `how == "ask"` (`TinyHelen` instruction): guard `cut = 2` so output line 0 is not mistaken for an input—only set `cut = 2` when `len(lines) > 2 and len(lines[1]) <= 60` AND `lines[1]` does not start with list/reply markers (`"1."`, `"- "`, `"Here "`, `"Sure"`, `"Yes"`, `"No"`, `"The "`, `"A "`) and does not end with `":"`. (For a future `mix2` rebuild in [runs/colab/mix_text.py:109](file:///home/lucas/agents/slm/runs/colab/mix_text.py#L109), join `instruction+input` and `output` with an explicit separator like `\t` to make the split 100.0% exact, recovering the 5,208 `len(input) > 60` turns too.)
  4. For `how == "other"` (`TinyHelen` books/textbooks/conversations): prompt `Lesson` texts with `"explain " + topic` / `"teach me about " + topic` instead of `"tell a story about ..."`.
  5. For `how == "sents"` (`Tatoeba`, 12 unrelated sentences): prompt with `"write some sentences"` / `"give some sentences about ..."` instead of `"tell a story about ..."`, so `"tell a story"` trains exclusively on coherent narratives (`TinyStories` + `SimpleStories`).
  6. Example turns (wire format, no chain of thought):
     - `TinyDialogues` (was `<user>Child: "Paint!"<asst>Dad: "Yes, we'll use these brushes..."<eot>`):
       `<user>Paint!<asst>Yes, we'll use these brushes. But first, let's put on your apron so we don't get paint on your clothes.<eot>`
     - `TinyHelen` instruction (was mis-split into `<user>How can we keep the air clean?\nHere are some ways to keep the air clean:<asst>1. Use less energy...<eot>`):
       `<user>How can we keep the air clean?<asst>Here are some ways to keep the air clean:\n1. Use less energy: When we use less energy at home, it helps keep the air clean.<eot>`
     - `Tatoeba` (was `<user>tell a story about ago and grocery<asst>I feel like going to sleep.\nCan you lend me your lighter?...<eot>`):
       `<user>write some sentences about ago and grocery<asst>I feel like going to sleep.\nCan you lend me your lighter?\nI went to the grocery store and bought some vegetables.<eot>`
- **Evidence:**
  - Direct measurement on [data/mix/mix1-train.txt](file:///home/lucas/agents/slm/data/mix/mix1-train.txt) (500 `story_conv` rows of 1,024 tokens, 4k vocab): `TinyDialogues` is **51.0% of all open-text turns** (21.6% of tokens). On 1,000 `TinyDialogues` texts, **`Role:` prefixes consume 19.8% of all tokens** (`has_colon_l0` = 1,000/1,000, fully quoted lines = 40.4%), and those role tags are the **#1, #2, #4, #5, #6 most frequent OOV byte-spelled words across the entire 653 MB `mix1` corpus** (`sibling` 1,544, `babysitter` 1,216, `grandparent` 495, `classmate` 428, `younger` 364 in 1,000 samples/source).
  - Direct measurement on all 51,519 raw records in `data/samples-2026-11-18/tinyhelen/instruction0000.jsonl`: [slm/stories.py:49](file:///home/lucas/agents/slm/slm/stories.py#L49) (`cut = 2 if len(lines) > 2 and len(lines[1]) <= 60 else 1`) puts **5,208** long inputs (`len > 60`) into `<asst>` and steals **5,800** short first output lines (`"Here are some ways..."`, `"1. To say oops"`) into `<user>`—**11,008 / 51,519 (21.4%) mis-split turns**.
  - Direct inspection of texts `640180..700180` (`Tatoeba`, 4.9% of turns) and `611463..640180` (`TinyHelen_other`, 2.2% of turns): 12 unrelated sentences and `Lesson:` textbooks are still wrapped under `"tell a story about ..."`.
- **Expected move & risk:** Held-out `TinyStories` bpc (`eval stories`) down ~0.015–0.025 (from `0.744`), `runs/diag/text_loss.py` improved on `simplestories`/`tinydialogues` (reclaiming 19.8% wasted dialogue tokens -> ~25% more real English dialogue content per batch), `unseen2.txt` +2–4 pts (cleaner natural `<user>`/`<asst>` pairs without `Dad:`/`Child:` prefix mismatch), and better `tell.py` coherence. Risk: low; check that stripping `Role:` leaves multi-turn dialogue continuity intact (it does, since `<user>`/`<asst>` alternates speakers) and note that `text_loss.py` on `held/tinydialogues.txt` still wraps as stories unless updated to test dialogue turns too.
- **Share & user decision:** Affects **36.8%** of open-text tokens / **62.3%** of open-text turns (**18.4%** of all training tokens). Needs user's decision: **no** for the `slm/stories.py` change on existing `mix1-train.txt`; **yes** only if rebuilding and uploading a new `mix2-train.txt.gz` to Google Drive (rule R008).

---

## 2. Further changes (ranked)

### 6. `t_fileq` `contains` 2-pass pointer chain (permanent 70k ceiling)
- **What changes:** Give `t_fileq`'s `contains` branch (`k == 3`, [slm/tasks.py:2081-2082](file:///home/lucas/agents/slm/slm/tasks.py#L2081-L2082)) the exact 2-pass pointer chain that took `t_cond` ([slm/tasks.py:2140-2150](file:///home/lucas/agents/slm/slm/tasks.py#L2140-L2150)) to 97–99%: pass 0 says `wd` and points at `wd` in the prompt (`env.asked`), pass 1 says `wd` and points at `wd` in the file result (`env.spot`) or `NOWHERE`; answer is `yes`/`no`.
- **Example:** `<user>is gold in plan1.txt?<asst><read>plan1.txt<end><res>tree ixxiw gold<end>yes<eot>` (`at=0`: `gold` -> `gold` in prompt, `gold` -> `gold` in `<res>...<end>`).
- **Evidence:** CPU probes on both 14k (`exp-mxb-d1-g0`, 258 turns) and 70k (`exp-long1`, 235 turns): `first`, `last`, and `lines` are **97–100%** on both models, while `contains` is **30/49 (61%)** at 14k (19 of 22 total `fileq` errors) and **still 24/42 (57%, `contains_no` 7/22 = 31.8%!) at 70,000 steps** (18 of 22 errors). (Note: Gemini's Nov 18 I4 proposed this for `contains` plus `counted` for `lines`; our probe shows `lines` is already 97–98.5% and needs no chain.)
- **Expected move / share / decision:** `fileq` **87–88% -> 97–99%** at 14k and **90.4% -> 98%+** at 70k. Share: 0.6% of task turns (1/4 of weight 5). User decision: **no**.

### 7. `t_deref` / `t_deref_multi` 1-digit `<eot>` chain (1-line fix for a permanent 70k ceiling)
- **What changes:** In [slm/tasks.py:1363](file:///home/lucas/agents/slm/slm/tasks.py#L1363) (`t_deref`), change `for at in range(len(w.tok.enc(answer))):` to `for at in range(2):` so 1-digit answers (`0..9`) also run `path` at `at=1` (before `<eot>`), removing the pass-0 halt-gate guess between 1-digit and 2-digit numbers.
- **Example:** `<user>remembers=ipvgbxq. ipvgbxq=5. re=zuzifw. zuzifw=remembers. re is?<asst>5<eot>` — `at=0` (`5`): `zuzifw` -> `remembers` -> `ipvgbxq`; `at=1` (`<eot>`): same chain `zuzifw` -> `remembers` -> `ipvgbxq` (sees `5.` followed by `.`, emits `<eot>`).
- **Evidence:** CPU probes on 14k (`exp-mxb-d1-g0`) and 70k (`exp-long1`): at 14k, `deref` `d2` is **188/188 (100%)** vs `d1` **26/29 (90%)** (3/3 errors are `d1_off1_g=<eot>_p=digit`), and `deref_multi` `d2` is **125/134 (93%)** vs `d1` **6/14 (43%)** (15/17 errors are `off=1` `<eot>` misfires). At **70,000 steps** (`exp-long1`), `deref` `d2` is **188/195 (96%)** vs **`d1` 6/22 (27%)**, and `deref_multi` `d2` is **128/129 (99%)** vs **`d1` 3/14 (21%)**! This explains why `deref_alike` (always 2 digits) scored 99.3% at 70k while `deref`/`deref_multi` stuck at 94.7%/91.6% despite 100% chain accuracy in `reach.txt`.
- **Expected move / share / decision:** `d1` **21–43% -> 95%+**; `deref_multi` **89–91% -> 96–98%**; `deref` 70k **94.7% -> 99%**. Share: ~0.4% of task turns (1-digit 10% of `deref`+`deref_multi`). User decision: **no**.

### 8. `t_order` walk-to-extreme pointer chain
- **What changes:** Give [slm/tasks.py:1013-1020](file:///home/lucas/agents/slm/slm/tasks.py#L1013-L1020) (`t_order`, currently zero thoughts) a pointer chain starting from the first statement `rel[0]` (`x > y`): for `"biggest"`, start at `x` and walk up (`cur` -> point at `parent` in `parent > cur`, using the exact `ahead` key lookup of `gives`) until `NOWHERE`; for `"smallest"`, start at `y` and walk down (`cur` -> point at `child` in `cur > child`) until `NOWHERE`. Max 5 passes for `n=5`.
- **Example:** `<user>fireman > zoomy. big > fireman. bell > big. carrot > bell. who is the biggest of all?<asst>carrot<eot>` — `at=0`: `fireman` -> `big` (in `big > fireman`), `big` -> `bell`, `bell` -> `carrot`, `carrot` -> `NOWHERE`.
- **Evidence:** `eval-code-var2.txt:4`: `order` **82.0%** (`89.9%` on `rec1`); 284-turn CPU probe: `n=3` **94%**, `n=4` **90%**, **`n=5` 76%** (hallucinating out-of-prompt words like `'ice'`, `'eat'`); 32-conv `held_words` probe: drops **87.5% -> 50.0%** (-37.5%).
- **Expected move / share / decision:** `order` **82–90% -> 97–99%** (and far less seed swing); `held order` **50% -> ~80%**. Share: weight 4 / 211 (**1.9%** of tasks). User decision: **no**.

### 9. Point at the chosen word on the `'yes'`/`'no'` pass of `t_if` and `t_var_if`
- **What changes:** In [slm/tasks.py:1396](file:///home/lucas/agents/slm/slm/tasks.py#L1396) (`t_if`) and [slm/tasks.py:1495](file:///home/lucas/agents/slm/slm/tasks.py#L1495) (`t_var_if`, word branch), replace `[QUIET]` on the final `[yn(holds)]` pass with `[place(w, prompt, chosen_at, answer)]`—pointing at the chosen word (`x` if `holds` else `y`) in the prompt so the answer pass reads it back via `repoint`.
- **Example:** `<user>when 32 > 19 say combed, else say standing<asst>combed<eot>` — `at=0`: `0` -> `(2, 9)`, `31` -> `(3, 1)`, `10` -> `QUIET`, `yes` -> `combed` (in prompt).
- **Evidence:** On our 32-conv `held_words` CPU probe on `exp-mxb-d1-g0`, **`if` collapses 100.0% -> 30.0% (-70.0%!)** and **`var_if` drops 91.7% -> 69.2% (-22.4%)**, substituting synonyms (`scarves -> hats`, `combed -> brushed`, `luck -> experience`, `only -> almost`) *after* getting `['0', ..., 'yes']` 100% right. Even on trained `var_if` (167 turns), **3 of 3** word-branch misses had the exact `'yes'` thought yet hallucinated a wrong word (`rain -> road`, `weighed -> wishing`, `smiley -> soap`).
- **Expected move / share / decision:** `held if` **30% -> 75–85%**, `held var_if` **69% -> 85%+**, trained `var_if` +2–3 pts. Share: weights 4 + 3 = **3.3%** of tasks. User decision: **no**.

### 10. Fix `counted()`'s repeated final span + add wording variety to `t_str` (and optionally split `count` out)
- **What changes:** In [slm/tasks.py:1280](file:///home/lucas/agents/slm/slm/tasks.py#L1280) (`counted`), change `spans + spans[-1:]` to `spans + [QUIET]` (or `[NOWHERE]`) so the model stops double-counting the final character pair (`count 3 in 231`: `0 -> 0 -> 1 -> 2`). Also give the 6 `t_str` subtasks ([slm/tasks.py:1283-1307](file:///home/lucas/agents/slm/slm/tasks.py#L1283-L1307)) `WORDED` entries instead of `ask(w, None, ...)`, and consider splitting `count` out of `t_str` (see Section 3 weight table).
- **Evidence:** CPU probe on 14k (497 `str` turns): **`count` 26/84 (31%)** vs `length` 99%, `upper` 94%, `join` 86%, `last` 85%, `first` 81%, `reverse` 78%. At **70,000 steps** ([runs/colab/exp-long1/probes/kind.txt:2](file:///home/lucas/agents/slm/runs/colab/exp-long1/probes/kind.txt#L2)), `count` is still **78%** while all other 5 subtasks are 96–100%. `steps/86` shows `count 3 in 231` looping on `[574, 575]` (`'0' -> '0' -> '1' -> '2'`).
- **Expected move / share / decision:** `count` **31% -> 75–90%** (`str` **78% -> 88–93%**). Share: `str` is 1.9% of tasks (`count` alone 0.3%). User decision: **no** for the `QUIET` fix alone; **yes** for splitting/reweighting `count` or adding `str` to `WORDED`.

### 11. Running-best pointer chain for `t_arith` `pick` (`max`/`min` of 3–5 numbers)
- **What changes:** In [slm/tasks.py:1240-1243](file:///home/lucas/agents/slm/slm/tasks.py#L1240-L1243) (`t_arith`, `k == 0`), add a 3–5 pass running-best chain: pass 0 says `xs[0]` (1–2 digits fit in `SLOTS = 2`) and points at `xs[1]`; pass `j` says `best(xs[:j+1])` and points at `xs[j+1]` (final pass `QUIET`), attached to `at in range(2)` (like `t_deref`) so 1-digit answers don't repeat a digit before `<eot>`.
- **Evidence:** CPU probe on 14k (486 `arith` turns): `even` **98%**, `cmp` **97%**, **`pick` 113/148 (76%)**. At 70k ([runs/colab/exp-long1/probes/kind.txt:3](file:///home/lucas/agents/slm/runs/colab/exp-long1/probes/kind.txt#L3)), `pick` is still **91%** while `cmp` is 99% and `even/odd` is 100%.
- **Expected move / share / decision:** `pick` **76% -> 94–97%**, `arith` **87–90% -> 96–98%**. Share: ~0.6% of tasks. User decision: **no**.

### 12. Rebuild `words.txt` (from `mix1`) and clean `slm/pools.txt`
- **What changes:** Rebuild the 4k/8k word list from `mix1` (after stripping `TinyDialogues` `Role:` prefixes!) using [make_words.py](file:///home/lucas/agents/slm/make_words.py) so common English words (`sentence`, `information`, `example`, `changes`, `main`, `section`, `topic`, `system`, `within`, `among`, `crowd`, `doubt`) stop falling back to raw bytes. In [make_pools.py](file:///home/lucas/agents/slm/make_pools.py) / [slm/pools.txt](file:///home/lucas/agents/slm/slm/pools.txt#L1-L2), filter out superlatives/plurals/exclamations currently leaking into `pools.txt` (`arrr`, `hmm`, `eww`, `dvd`, `sundays`, `fastest`, `longest`, `loudest`, `nearby`, `groceries`, `tummies`, `oars`).
- **Evidence:** Measured on `mix1-train.txt` with the 4k vocab used by the short schedule: non-word token share is **57.2%** (`TinyDialogues`), **52.6%** (`TinyHelen_other`), **50.1%** (`TinyHelen_inst`), **46.0%** (`SimpleStories`) vs **30.4%** (`TinyStories`). Note: changing the word list requires rebuilding `vocab.pt` from scratch and shifts which words fall under `held()` for newly added words.
- **Expected move / share / decision:** Lower bpc across all non-TinyStories sources in `text_loss.py` and faster token efficiency on English. Share: 100% of batches. User decision: **yes** (changes vocabulary/pools and `held_words` comparability; test on a fresh run first).

### 13. New tasks & open-text reading-comprehension source (requires user's decision)
- **Memory + reasoning bridge (`t_recall_if` / `t_lookup_cmp`):** Currently the memory tasks (`remember`/`recall`/`lookup`) and looped reasoning tasks (`var_if`/`chain`/`every`) are 100% disjoint. Add a small task (proposed weight `3`, with a matching test) that recalls two remembered/loaded numerical attributes (`remember tom age is 24`, `remember lee age is 19`, ..., `is tom age > lee age?` or `if tom age > 20 say cat else say dog`), running a 2-pass memory-read thought (`[val_a, ...]` -> `lesser`) so the model learns to feed overlay retrievals into the loop. Needs user's decision: **yes** (new task + test set).
- **Narrative QA corpus (`FairytaleQA`, Apache-2.0, 10,580 expert Q&A pairs over 278 children's stories, `WorkInTheDark/FairytaleQA` on Hugging Face):** Fits the simple-English target and free-licence rule, and directly bridges `passage` templates to real multi-paragraph reading comprehension formatted natively as `<user>STORY_SECTION\nQUESTION<asst>ANSWER<eot>`. Needs user's decision: **yes** (external dataset + Drive upload if used on Colab, rule R008).

---

## 3. Changes to how data is ordered or mixed

1. **Lower `NEAR` / `INVIEW` in [slm/tasks.py:2385-2386](file:///home/lucas/agents/slm/slm/tasks.py#L2385-L2386) now that `Config.near` is in the model.**
   - **Evidence:** Measured over 250 × 2,048 training conversations (`v4`, `TRAIN`): `NEAR = 0.5` + `INVIEW = 0.12` inflates easy in-window `recall` from **2.37% -> 6.67%** (**+4.30% of ALL task turns**) while slightly reducing `recall_write/far` (`0.95% -> 0.75%`). Those overrides were added *before* `Config.near` existed; in Stage 1 (`reads_inside = False`) they force same-chunk recalls without `near` (which [docs/RESULTS.md:1503](file:///home/lucas/agents/slm/docs/RESULTS.md#L1503) showed hurts "fact never told" from 97% -> 71%), and in Stage 2 (`near = True`) `recall` is already **98.3–99.4%**.
   - **Change:** Set `near=0.0` in Stage 1 and `NEAR = 0.15, INVIEW = 0.04` in Stage 2 (or `NEAR = 0.10, INVIEW = 0.03` throughout). Reclaims ~3.5–4% of task turns for harder tasks; test alone on one short run watching `near_probe.py` (same-chunk and "never told" rows) + `eval`. Needs user's decision: **no** (stream-only option like `NARROW`, test sets untouched).

2. **Explicit source weights in `slm/stories.py` + multi-source `--stories-eval` file.**
   - **Evidence:** Uniform text-index sampling in [slm/stories.py:102](file:///home/lucas/agents/slm/slm/stories.py#L102) gives `TinyStories` **35.0%** of open-text tokens, `SimpleStories` **28.3%**, `TinyDialogues` **21.6%** (**51.0% of turns**), `TinyHelen_inst` only **5.2%** (4.2% of turns), `TinyHelen_other` **5.6%**, and `Tatoeba` **4.4%**. Meanwhile `data/mix/mix1-valid.txt` is a symlink to `TinyStoriesV2-GPT4-valid.txt`, so `eval stories` during training never measures dialogues or instructions.
   - **Change:** Draw the `PARTS` bucket first with explicit target shares (e.g., `TinyStories 30%`, `SimpleStories 20%`, `TinyDialogues 25%`, `TinyHelen_inst 18%`, `TinyHelen_other 5%`, `Tatoeba 2%`—tripling instruction exposure without rebuilding `mix1-train.txt`), and evaluate `runs/diag/text_loss.py` on `data/samples-2026-11-18/held/*.txt`. Needs user's decision: **no** for testing on existing `mix1-train.txt`.

3. **Cap `sort` at `x1.0` in `remix()` ([train.py:38-56](file:///home/lucas/agents/slm/train.py#L38-L56)) while spelling is deferred (D009, D087).**
   - **Evidence:** In [runs/colab/exp-mxb-d1.log:169](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1.log#L169) and [exp-mxb-d1-g0.log:29](file:///home/lucas/agents/slm/runs/colab/exp-mxb-d1-g0.log#L29), `sort` hits `x3.1` in Stage 1 and **`x5.0` (ceiling)** in Stage 2, silently inflating `sort` from 0.5% to ~2.4% of task turns despite D087 ("No higher weight for sort"). Needs user's decision: **yes** (alters effective training mix via `--adapt`).

4. **Proposed `TRAIN` weight table (for the user's decision; `TASKS` eval weights unchanged):**

| Task | Weight now (`TRAIN`) | Weight proposed | Why |
| --- | --- | --- | --- |
| `str` / `count` | `str: 4` (`count` = 0.67 inside it) | `str: 4`, split `count: 2` (or `str: 6`) | `count` is 31% at 14k and 78% at 70k solely for lack of turns (0.3% of tasks; 99% when given turns, [slm/tasks.py:1270](file:///home/lucas/agents/slm/slm/tasks.py#L1270)) |
| `sub` | `2` (0.95% of tasks) | `3` | Covers positive, negative sign chain, and leading-zero shrink; currently half of `mul`'s weight (`4`) and only 0.74% of realized turns |
| `recall` | `16` (~28 effective with `NEAR`) | `12` (with `NEAR` lowered) | Already 98.3–99.4% with `Config.near`; `recall/far` keeps its `4x` `--far-weight` |

5. **Stage-2 long chains (`LONG` in [slm/tasks.py:54](file:///home/lucas/agents/slm/slm/tasks.py#L54)):** In Stage 2 (`REACH = 24`), `LONG = 0.5` puts only ~1.5% of turns at 16+ steps (~300 effective steps in the 2,000-step Stage 2). Worth testing `LONG = 0.65` only *after* building a larger `16+` probe (Section 5).

---

## 4. What you looked at and found sound

- **`chain`, `chain_and`, `chain_not`, `gives`, `with` ([slm/tasks.py:640-1011](file:///home/lucas/agents/slm/slm/tasks.py#L640-L1011)):** 97.3–100.0% on `eval-code-var2`, 94–100% through 15 steps on `reach.txt`; all Nov 17 Opus shortcuts/errors (E3, E5, S4, S7) are fixed in the tree.
- **`bool_var`, `every`, `either` ([slm/tasks.py:1691-1960](file:///home/lucas/agents/slm/slm/tasks.py#L1691-L1960)):** 98.5–100.0% on `eval-code-var2` (including two-thing `either` after the `lg6` first-pass mend); chains are cleanly Markov.
- **`who`, `color`, `where` ([slm/tasks.py:1512-1680](file:///home/lucas/agents/slm/slm/tasks.py#L1512-L1680)):** 97.3–99.6% on `eval-code-var2`; Nov 17 Opus issues (E2, E4, S5, S6) are fixed in the tree.
- **`bigger`, `mul`, `numq`, `sum`, `cond`, `exists` ([slm/tasks.py](file:///home/lucas/agents/slm/slm/tasks.py)):** 95.3–100.0% on `eval-code-var2` (`mul` 100%, `exists` 100%, `sum` 98%); Nov 17 shortcuts (S3, S8) are fixed.
- **`remember`, `recall`, `recall_write`, `lookup`, `lookup/again`, `lookup/miss` ([slm/tasks.py:2208-2276](file:///home/lucas/agents/slm/slm/tasks.py#L2208-L2276)):** 97.3–99.9% (`memory/far` 92.2–95.8%) with `Config.near` and `--far-weight 4`.
- **`write`, `read`, `append`, `ls`, `copy`, `xform` ([slm/tasks.py:1964-2068](file:///home/lucas/agents/slm/slm/tasks.py#L1964-L2068)):** 90–100% at 14k (97–100% at 70k), sharing `slm/harness.py` (`execute`/`load_set`) so train and inference wire behavior match exactly.
- **`TAUGHT` & `held` split ([slm/tasks.py:311-343](file:///home/lucas/agents/slm/slm/tasks.py#L311-L343)):** Nov 17 Opus E1 leakage is fixed; `SPLIT="held"` cleanly excludes short-list and template words.
- **`evaluate.py` `closed_loop(carry=True)` ([evaluate.py:165-172](file:///home/lucas/agents/slm/evaluate.py#L165-L172)) and `chain_misses` ([evaluate.py:72-103](file:///home/lucas/agents/slm/evaluate.py#L72-L103)):** Both D088 and D083 fixes work; a 16-conv CPU probe on `exp-mxb-d1-g0` confirms `cl, files kept` is **88.9%** (vs 95.8% `closed-loop`), not the stale 53–60% printed by older frozen `eval` scripts.
- **`NARROW = 0.15` ([slm/tasks.py:2384](file:///home/lucas/agents/slm/slm/tasks.py#L2384)), `lens = [512, 1024, 2048, 4096]` ([train.py:98](file:///home/lucas/agents/slm/train.py#L98)), story cap at 1024 ([slm/data.py:39](file:///home/lucas/agents/slm/slm/data.py#L39)), and disjoint train/eval/held seeds:** All sound.

---

## 5. What you could not judge

1. **How much of the remaining held-out word copy gap (`either` -50%, `who` -23%, `gives` -23%, `lookup` -13%) is solvable by data vs `vocab` synonym collapse.**
   - Probing `exp-mxb-d1-g0/model.pt` showed held-out words collapse onto story-trained synonyms in `vocab.pt` (`V_cos(cindy, marie) = 0.932`, `V_cos(annoyed, sighs) = 0.716`, `V_cos(beach, sand) = 0.668`, `V norm` 1.732 held vs 1.372 trained), causing synonym swaps (`cindy -> marie/sophie`, `scarves -> hats`, `nice -> happy`) even on pointed tasks (`either`, `gives`, `who`). Change 9 (pointing in `if`/`var_if`) and Change 8 (`order`) should cut the unpointed -38% to -70% drop, but we cannot tell without a run whether the remaining -15% to -23% on *pointed* held-out outputs can be closed by data alone or needs a 1-line model change (e.g., per-word output `vocab_bias` in `vocab.pt` or a small orthogonality regularizer on `vocab`, 0 base weights).
   - **Measurement to make first:** Extend `runs/diag/held_words.py` (`--n 128`) on `exp-mxb-d1-g0` and `exp-long1` to log pointer-hit rate vs answer accuracy *given* pointer hit on `who`, `gives`, and `either`.

2. **Whether `p_story = 0.5` or switching the short schedule from 4k TinyStories words to 8k `mix1` words helps or slows 14k task convergence.**
   - Larger vocab cuts byte fallback on `SimpleStories`/`TinyDialogues`/`TinyHelen` by 7–11 points, but spreads per-word embedding updates thinner over 14k steps.
   - **Measurement to make first:** One 14k run comparing `words-mix1-8k.txt` vs current 4k on `eval-code-var2`, `held_words.py`, and `runs/diag/text_loss.py` across all 8 files in `data/samples-2026-11-18/held/`.

3. **Real accuracy on `16+`-step chains (`reach.txt` has only 20 turns in the `16+` bucket).**
   - `exp-mxb-d1-g0` (15/20 = 75%) vs `exp-mxs-nq-g0` (19/20 = 95%) is a 4-turn difference, too small to diagnose Stage-2 `LONG` or step count.
   - **Measurement to make first:** Run `runs/diag/reach.py --n 256` (or a dedicated chain-only `REACH=24` probe with >= 200 turns at `16+` steps) on `exp-mxb-d1-g0`.

4. **Multi-turn `concat` degradation (89.6% in mixed `eval-code-var2`, 91.7% at 70k, but 59% in our `concat`+`write` multi-turn probe) and full 256-conv fixed `cl, files kept`.**
   - Half the `concat` failures are `\n` vs `<end>` boundary confusion when joining multi-line files; whether a newline/boundary thought or simpler multi-turn `concat` chaining fixes it needs a targeted run after checking the real 256-conv `cl, files kept` breakdown.
   - **Measurement to make first:** Score `exp-mxb-d1-g0` with the tree's fixed `evaluate.py` (`--n 256`) and inspect per-task `cl, files kept` drops.

5. **Zero-shot composition of overlay memory (`remember`/`<load>`) with looped reasoning (`var_if`/`add`/`passage`).**
   - No benchmark in the repo tests this yet.
   - **Measurement to make first:** A 50-turn CPU probe (using `probe.py`'s `Script`) that states two numeric facts, inserts two chunks of filler, and asks a `var_if` or `add` question over the recalled facts.
