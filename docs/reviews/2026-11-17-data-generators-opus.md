# Review of the training-data generators, 17 November (Opus)

Scope: `slm/tasks.py` as it stands in the working tree (with today's uncommitted changes), `slm/data.py`, and as needed `slm/tok.py`, `slm/harness.py`, `slm/pools.txt`. Line numbers refer to `slm/tasks.py` unless another file is named.

Method: every finding below was measured by generating data with the project's own generators on the CPU and checking it with code written for this review. The scripts are in the session scratchpad, `/tmp/claude-1000/-home-lucas-agents-slm/f46818a6-2256-4861-90e9-52ce430b3c94/scratchpad/opus-review/` (they may be cleared; each finding gives enough to rebuild it). All of them use `Vocab(open("slm/words.txt").read().split())`. Examples are reproducible as `w = World(random.Random(SEED), 0, tok)` followed by the first call named. Where a statement rests on reading the code alone, it says so.

Summary: no generated answer, chain of thought or pointed place was wrong in any sample (section 4). The problems are leakage into the held-out test, two answers that depend on a reading the prompt does not fix, and several shortcuts that answer 80-92% of a task's questions without the reasoning it is meant to teach. The worst shortcuts are in `var_if`, the `deref` family, `bigger`, and the blocked questions of `chain_and` / `chain_not`.

## 1. Errors, most severe first

### E1. The held-out test contains words that training draws (leakage)

`held` (line 177) holds one word in eight out of the long lists, and `World.open` (line 223) removes those words from the long lists. The short lists the same calls fall back to are not filtered, and 16 of their words are held-out words. Training therefore draws them about half the time a short list is used:

- `WORDS`: cat, moon, eel. `NAMES`: bob, kim. `PEOPLE`: sam, lucy, jack, bob, kim. `THINGS`: apple, bike, drum, balloon, blanket. `ANIMALS`: cat, horse. `SPOTS`: barn, yard (and the preposition "on").
- Template and fixed-list words are held-out words as well: "have" and "min" (templates), "on" (`PREPS`), black and orange (`COLORS`), carrots and berries (`FOODS`), code, job and id (`ATTRS`), and file, last, contain and list in file prompts. None of these is in `STOP`, so `SPLIT = "held"` can draw any of them as an atom, a name or a thing.

Measured: fixed test conversations with `SPLIT = "held"` (seed "test", 256 conversations of 1,024 tokens, the set `runs/diag/held_words.py` uses), counting turns that contain at least one of the 16 short-list words above:

| task | share of turns | turns |
| --- | --- | --- |
| where | 44.1% | 256 |
| passage | 31.1% | 424 |
| who | 29.9% | 318 |
| color | 28.7% | 247 |
| chain_not | 22.1% | 122 |
| gives | 21.8% | 119 |
| with | 19.0% | 116 |
| chain_and | 18.9% | 244 |
| bigger | 18.2% | 132 |
| chain | 13.3% | 323 |
| deref / deref_multi / deref_alike / var_if | 10.9-15.6% | 117-230 |

In training, each of these words stands in a sizeable share of a task's prompts (1,200 training conversations of 1,024 tokens, standing boosts):
- eel, cat and moon each stand in 13-14% of `chain_not` and `gives` prompts.
- kim and bob each stand in 12-13% of `order` prompts.
- yard, horse and barn each stand in 9-10% of `where` prompts.

Effect: the "held-out words" column of `held_words.py` and `evaluate.py --split held` counts as unseen a word the model was trained on in 13-44% of the turns of the tasks that column exists for. Scores in that column are inflated by an amount nobody has measured. Training itself is not harmed.

Fix, which leaves training unchanged: in `World.open`, when `SPLIT == "held"`, also leave out every word on any short list and every template word (the words of `WORDED`, `PREPS`, `COLORS`, `FOODS`, `ATTRS`, `STEMS` and the fixed prompt texts). The alternative is to drop held-out words from the short lists. That changes training, which costs nothing now because the next run starts from scratch. Under the invariant in `docs/PROJECT.md` it also ends comparisons with older models.

### E2. `passage`: "does P like F?" uses a closed world, "who likes F?" an open one

Lines 1235-1242: a "no" to `does {0} like {1}?` borrows a food that another person likes, or a food from `FOODS` that nobody in the passage likes. Since today, `who likes F?` about a food nobody is said to like is answered "it does not say" (line 1222). The two questions now teach contradictory semantics for the same unstated fact. Unlike colour, owner and place, liking is not one-valued: "Tom likes cookies" does not exclude "Tom likes cake".

- Example: seed 98, `passage(w)`: `Jack likes candy. The baseball is on the plug. does Jack like apples?` -> `no`. Asked as "who likes apples?", the same passage gives `it does not say`.
- Measured: 3,000 `passage` turns. "does P like F?" was answered "no" 134 times (4.5% of the turns, half of all "does P like" questions). In 71 of these nobody in the passage likes F; in 63 someone else does. In every one of the 134 the passage does not say that P dislikes F.
- Fix: answer "it does not say" when the passage does not state the liking, or ask "does P like F?" only with F = the stated food ("yes") or with another person's food when one food per person is made an explicit rule. Keep the closed-world "no" for colour, owner and place, which are one-valued.

### E3. `with`: "what goes with y?" is asked of the conclusion of a two-thing rule, answer "nothing"

Line 748: `lost` is every thing that stands in no rule's condition, so it includes y of `if x and p then y`. The definition used ("the other thing of the rule that needs two") makes the answer "nothing", but a reader of "what goes with y?" can reasonably answer from the rule in which y stands.

- Example: seed 3, `before(w, "with")`: `... if luckiest and lives then number. ... what goes with number?` -> `nothing`.
- Measured: 3,000 `with` turns. 885 were answered "nothing", and 310 of those (10.3% of all `with` turns) ask about such a conclusion.
- `gives` asks nothing of the kind, because `found` / `lost` (lines 744-745) leave out the conclusions of two-thing rules. The two tasks are asymmetric here.
- Fix: leave conclusions of two-thing rules out of `lost` for "with", as "gives" leaves them out.

### E4. `passage` / `where`: "where is the X?" -> "it does not say" when the passage says who has X

Line 1221 asks "where" about every thing with a colour, owned ones included. "Sally has a gray drum. Where is the drum?" -> `it does not say` (seed 105, `passage(w)`). The answer is defensible, since no place is given. "Sally has it" is a reading the prompt does not rule out, and stories answer "where" that way.

- Measured: 119 of 3,000 `where` turns (4.0%) and 64 of 3,000 `passage` turns (2.1%).
- Fix: ask "where" unsaid questions only of things that are not owned (`The X is red.`), of animals that are not placed, or of absent things.

### E5. `laid`: a question whose start leads nowhere has no chain of thought at all

When the stated atom `a` has no rule (the path is empty), `laid` (line 701) returns no places and `think` gets no steps. The turn then has no thought. The docstring says "the chain starts with a pass of its own: it says the thing the question gives", and the empty-path case is the only exception.

- Measured: 230 of 4,000 `chain_and` turns (5.8%) and 192 of 4,000 `chain_not` turns (4.8%). Every one of them is answered "no".
- Effect: "the model was given no thought here" predicts "no" perfectly on these turns, and the halting gate can learn it without looking. Finding that `a` leads nowhere is legitimate reasoning, so this is minor. It is still an inconsistency with the docstring.
- Fix: give these turns the one-pass chain `[a]` with place NOWHERE.

No answer in any sample was wrong (section 4). The errors above are leakage, readings the prompt does not fix, and one docstring mismatch.

## 2. Shortcuts

Each entry gives the heuristic, its accuracy, the majority-class baseline, and the sample. "Tree" means a decision tree with at least 20 examples per leaf, scored by 5-fold cross-validation, on the features named. All heuristics read the prompt only, except S8, which reads the conversation before the turn.

### S1. `var_if`: the first number in the prompt, or the number nearest to n, decides the comparison (87%)

`var_if` (line 1055) takes a `deref` chain and compares the asked variable's number v with a number n in the question. n is drawn within 9 of v 60% of the time (line 1078). The docstring (lines 1065-1067) says "the other variables hold numbers on both sides of it, so that neither the size of the numbers in sight nor any one of them tells the answer". Nothing in the code does this.

| heuristic: compare n with ... | accuracy |
| --- | --- |
| the number in the statements nearest to n | 87.5% |
| the first number in the prompt | 87.2% |
| the median of the numbers in sight | 75.8% |
| 50 (the size of n alone) | 61.4% |
| majority (the comparison is false) | 51.6% |

Sample: 4,000 turns (`var_if`, seed prefix "varif"); the turns that choose a word were scored as the comparison they depend on. Other facts from the same sample:

- In 56.5% of prompts, every other number is on the same side of n as v.
- 20.8% of prompts have only one number.
- The first number is v's own number 70.3% of the time.
- The number stated last at or before the asked variable's own statement is v 78.4% of the time.

Example: seed 4, `var_if(w)`: `raven=28. course=raven. lesson=course. be=3. squishy=lesson. palms=39. printer=93. mostly=lesson. ashore=77. pushed=ashore. is squishy > 30?` -> `no`. Following the chain, squishy -> lesson -> course -> raven -> 28, takes four lookups. The first number, 28, which is also the number nearest to 30, gives the same answer at once.

Fix:
- Put a decoy number close to n on the other side of v: for example, give another root variable the value n ± d' with d' about |n - v|, so that the nearest number is v only at chance.
- Reject about half the prompts in which v is the first number (or see S2).

### S2. `deref`, `deref_multi`, `deref_alike`: the number stated last before the asked variable is the answer (82%)

Statements stand in definition order and are not shuffled. A variable refers to the one just before it half the time (line 1015), and the asked variable is the one with the most hops half the time (line 1022). The number stated last at or before the asked variable's own statement is therefore usually its number.

| task | that heuristic | the first number | only one number | 0 hops (the asked variable holds a number) |
| --- | --- | --- | --- | --- |
| deref | 82.1% | 64.9% | 18.9% | 21.7% |
| deref_multi | 83.0% | 63.8% | 19.2% | 23.3% |
| deref_alike | 80.8% | 50.3% | 0% | 29.9% |

Sample: 4,000 turns per task. The answer is a number from 0 to 99, so the majority baseline is about 1%. A fairer baseline is a random number in sight: there are 2.1-3.3 numbers in sight, so 30-48%.

By hops in `deref`, the heuristic is right 88.8% at 1 hop, 75.1% at 2-3 hops and 68.5% at 4 or more hops. In `deref_alike` it is right 84.7%, 66.0% and 55.1%.

Example: seed 142, `deref(w)`: `w=41. l=w. a=38. x=a. h=x. q=h. f=99. q?` -> `38`, three hops, and the nearest number before `q=` is 38.

`var_if` inherits this through `deref` (S1).

Fix: shuffle the statements, as `chain` shuffles its rules. A lookup by name does not need definition order. If definition order is wanted, draw references uniformly from the earlier variables and reject questions whose answer is the nearest number before, down to chance.

### S3. `bigger`: "b > a" stands in the prompt in 61% of the "no"s (79.5%, tree 86.7%)

For a "no", `i = n - 1 - deep` and `j = r.randrange(1, i)` (lines 840-841). `deep` is the deeper of two draws from 1 to n - 3 (line 835), so i is usually small and j is usually i - 1. The asked pair is then the reverse of a stated neighbour pair.

| heuristic | accuracy |
| --- | --- |
| "no" exactly when "b > a" is stated | 79.5% |
| tree on eight features (a biggest, b smallest, b biggest, a smallest, "a > b" stated, "b > a" stated, number of statements, wording) | 86.7% (depth 2) |
| majority | 50.3% |

Sample: 4,000 turns of `bigger`, all three wordings. A second sample of 6,000 `bigger(w)` calls found "b > a" stated in 1,830 of 3,007 "no"s (60.9%), against "a > b" stated in 639 of 2,993 "yes"s (21.3%). The share is 53-87% at every walk length. Most of these "no"s carry the kind "no, hard".

The chain-length correlation that the docstring fixed is indeed gone: the length of the chain predicts the answer at 50-52%.

Example: seed 11, `bigger(w)`: `... fay > vic. ... is vic > fay?` -> `no` ("no, hard").

Fix: draw j so that the gap i - j has the same distribution as the hops of a "yes". Then a reversed neighbour pair is about as common among the "no"s as a stated pair is among the "yes"s.

### S4. `chain_and` / `chain_not`: checking only the rule into b answers 92%

`stop`, the rule that lacks its second thing (or, with a `not`, has it), is the deeper of two draws over the way (line 610). So it is usually the last rule, the one into b. A model that follows the links, ignoring second things, and then checks only the rule into b gets almost everything right:

| heuristic | chain_and | chain_not |
| --- | --- | --- |
| majority ("no") | 53.8% | 56.1% |
| links only: b can be reached from a, second things ignored | 73.6% | 72.0% |
| links, then check the rule into b alone | 92.2% | 92.4% |
| links, then check the first rule and the rule into b | 95.0% | 94.9% |
| links, then check every rule on the way (the reasoning; confirms the solver) | 100% | 100% |

- Sample: 4,000 calls of `both(w, nots)` per row group.
- The blocking rule is the rule into b in 695 of 1,055 blocked `chain_and` questions (65.9%) and 753 of 1,118 blocked `chain_not` questions (67.4%). It is in the middle of the way in only 22%.
- In `chain_not`, links-only reachability that also drops the rules whose `not p` has `p is true` written out gets 84.4%. A depth-2 tree on that feature and one-rule checks gets 90.7%.
- Without following any links, a tree on counts and other surface features gets 71.7% (`chain_and`) and 67.2% (`chain_not`). The features are: numbers of statements, rules, two-thing rules and `not`s; "X is true" statements; whether b concludes a rule or a two-thing rule; whether a is a condition; the wording; prompt length; how many `not p` have `p is true` said; how many plain second things nothing can make true. The strongest single features are "b concludes a two-thing rule" (60.1%) and the count of second things nothing can make true (60.1%).

Example: seed 19, `both(w, 0.0)`: `... if elm and fire then blue. ... door is true. is blue true?` -> `no`. The blocking rule is the one into blue: fire is not said and nothing gives it.

Fix: draw `stop` uniformly over the way, or the shallower of two draws, so that the middle rules carry most of the blocking. Then measure "last rule only" again; it should fall toward the links-only rate.

### S5. `who` / `color` / `where` / `passage`: "it does not say" is told by the asked word being absent (92-98%)

`lost` (lines 1218-1223) always includes one thing absent from the passage. In the `who` task the other kinds of "not said" question are rare: a thing only given a colour, while the passage leans towards "has" and "likes" sentences, and for "who likes" only absent foods (line 1222). So most "it does not say" answers are about a word that is not in the passage at all:

| task | heuristic: the asked thing is absent -> "it does not say" | majority (a said answer) | unsaid answers whose thing is absent |
| --- | --- | --- | --- |
| who | 97.7% | 77.2% | 616 of 685 |
| color | 95.4% | 75.5% | 596 of 735 |
| where | 92.1% | 75.5% | 500 of 736 |
| passage (who / color / where questions) | 81.5% | 61.3% | 231 of 443 |

Sample: 3,000 turns per task.

The case the docstring motivates the change with is the harder one: the thing is in the passage, but in another kind of sentence. It is 10% of the unsaid answers in `who`, 19% in `color` and 32% in `where`, which is 2.3-7.9% of each task's turns.

In `passage`, a "who" question is answered "it does not say" 186 times in 220 (84.5%). The HARD redraw of one-candidate "who" questions (line 1232) applies only to the said branch, so the unsaid branch (line 1227) now supplies most of the "who" questions that `passage` asks.

Example: seed 2, `passage(w)`: `Billy likes rice. Jen likes pizza. Who owns the bottle?` -> `it does not say`.

Fix:
- Draw the absent thing for at most a third of the unsaid questions.
- Add other-relation cases for "who likes" (a food that stands in the passage as a thing someone has).
- Apply the HARD redraw to unsaid "who" questions in `passage` as well.

### S6. `passage` yes / no: the asked value stands in the passage -> "yes" (67-75%)

A "no" borrows another value of the same kind of fact from the passage when there is one, and otherwise takes one from the pool, which is absent from the passage (line 1239). When the passage has only one fact of the asked kind, "the asked value appears in the passage" tells the answer:

| question | heuristic accuracy | sample |
| --- | --- | --- |
| does P like F? | 75.5% | 261 |
| is the A in the X? | 74.6% | 279 |
| does P have the T? | 67.7% | 229 |
| is the T C? | 67.3% | 441 |

The yes / no baseline is 50% (602 yes, 608 no of 1,210). Sample: 3,000 `passage` turns.

Fix: when the passage has one fact of the asked kind, add a distractor sentence that mentions the value used for the "no" in another fact of the same kind. Or ask the yes / no question only of kinds with two or more facts.

### S7. `chain` / `chain_multi`: where a and b sit in their runs (67%, tree 74-75%), and the length of the chain (66-68%)

The HARD redraw (line 486) targets the "two ends" heuristic (a leads somewhere and b follows from something), and that heuristic is indeed weak: 57.2% (`chain`) and 58.7% (`chain_multi`). But a "yes" starts near the beginning of its run, because the hops are the deeper of two draws, while a backwards "no" starts later in its run. Two other ends features predict the answer:

| task | majority ("no") | "nothing leads to a" -> yes | "b leads nowhere" -> yes | tree, depth 6 |
| --- | --- | --- | --- | --- |
| chain | 54.9% | 67.2% | 67.0% | 73.8% |
| chain_multi | 54.5% | 69.5% | 68.1% | 75.1% |

The trees use these features and the order of the statements.

The length of the chain of thought predicts the answer at 68.0% (`chain`) and 66.4% (`chain_multi`): a 1-pass chain is "no" 72% of the time, and 6-7 passes are "yes" 75%. The `bigger` docstring records that a model learned to answer by this length; `bigger` was fixed, `chain` was not. The same correlation is weaker in `chain_and` (60.9% against 54.6%) and `chain_not` (63.4% against 54.8%). Sample: 4,000 turns per task.

Fix: draw the start of a "yes" uniformly within its run, and the walk length of "no"s to match that of "yes"s, as `bigger` now does.

### S8. `exists`: the asked name stood earlier in the conversation -> "yes" (89.5%)

Measured over 1,500 conversations of 1,024 tokens (449 `exists` turns, standard mix): the heuristic is right 89.5% of the time, against a majority ("no") of 56.1%.

This is weaker as a shortcut than it looks. The model calls `<ls>` and the listing is in context, and the chain of thought points at the name in the listing. But the answer can be produced without reading the listing. Fix, if it matters: make more of the missing names ones that were mentioned before and deleted (`tidy`), and more of the present ones files the user made between turns.

### S9. `order`: the last name mentioned (43% against 26%)

The name mentioned last is the answer 43.4% of the time, against 26.1% for a random name. The cause is that end names appear once and so are mentioned late. The reasoning needed is one lookup anyway, so this is minor. Sample: 4,000 turns.

## 3. Lesser concerns

- **Blocked kinds in `chain_not` are imbalanced.** "A second thing is true and must not be" occurs 686 times against 432 for "a rule lacks its second thing" (61 / 39, from 4,000 calls). Rule sets without any `not` are rejected (line 622), and that preferentially rejects sets whose blocking rule is a positive one.
- **Wordings.**
  - "who likes F?" has no alternative wording, so the `who` task keeps its first wording 75.5% of the time against about 50% elsewhere.
  - "what about X?" for "is X true?" is vague as English: it does not ask for yes or no.
  - The answer distribution does not depend on the wording in any reworded task (3,000 turns each; for example `color`: 24.5% unsaid in the first wording, 25.3% in the others).
- **Syntax words as content.** Words to say, or variables, can be "say" or "else", which are not in `STOP`: 5 of 4,000 `var_if` turns. Example from the 4,000-turn sample of S1 (`s4_varif.py`): `p=48. l=p. s=51. if 78 > l say marveling else say say`. `t_if` and `t_cond` draw from the same pool. The rate is negligible, but adding "say" and "else" to `STOP` costs nothing.
- **`t_if` with equal numbers.** a = b in 30 of 3,000 `t_if` turns (1%). The answer is the else word, which is correct.
- **Test prompts that the training stream also produces.** The fixed test set (seed "test", 256 x 1,024) was compared with a training sample of 2,500 conversations at the four lengths, about 4.8M tokens. A full run of 36,000 steps x 24,576 tokens is about 180 times that, less stories. Share of test prompts already in this sample:

  | task | share |
  | --- | --- |
  | exists, read, ls, solve | 100% |
  | fileq | 80.7% |
  | bool | 68.4% |
  | recall | 38-45% |
  | lookup | 29-33% |
  | mul | 17.5% |
  | copy | 16.4% |
  | evalto | 14.7% |
  | arith | 9.8% |
  | sum | 7.3% |
  | sub | 3.3% |
  | add | 2.6% |

  For the file and memory tasks the prompt does not fix the answer, so this is harmless. For `bool`, `mul` and parity questions it does: their test scores largely measure recall of seen items. This is inherent in small prompt spaces. It is worth knowing when reading those rows.
- **Bytes models.** They get no pointing and no unsaid questions in the reading tasks (verified: 1,500 turns each). But `chain_and` and `chain_not` do point in bytes (92% of turns), because `pointed` works on byte positions. This is not an error, but it differs from the summary given in the brief.
- **Separate list draws in `passage`.** The two `w.open("thing", THINGS)` calls on line 1218 draw `WIDE` independently, so the absent thing can come from the long list while the passage's things come from the short one. This does no harm that I could measure.

## 4. Checked and found sound

- **Smoke test.** All 42 tasks: 2,000 turns each with words and 300 with bytes. No crash, and no rejection loop longer than 16 ms (the slowest call, in `with`).
- **`chain_and` and `chain_not` answers.** An independent solver parses the prompt and evaluates it stratified (plain rules first, then the two-thing rules, with `not p` judged against the first stratum). It also asserts that no negated thing is the conclusion of a two-thing rule. 0 answers wrong in 8,000 word turns and 3,000 byte turns. No negated second thing could be derived another way in any sample.
- **`chain_and` and `chain_not` chains and places.** The chain was rebuilt from the prompt text following the documented procedure: name the second thing, then `d p` / `nothing p` where it is not said, then take the rule or stop. 0 mismatches in the steps. Every place pointed at was checked against the exact token of the expected word in the expected statement, including NOWHERE before `nothing p` and at the end, after rewording: 0 wrong.
- **`var_if`.** Answers 0 wrong, and chains (the variables on the way, then the number) 0 wrong, in 4,000 turns, across all three wordings and both sides.
- **`deref`, `deref_multi`, `deref_alike`.** Answers 0 wrong in 12,000 turns, across all four wordings.
- **`passage`, `who`, `color`, `where`.** An independent parser reads every sentence form and every question wording.
  - Answers: 0 wrong in 12,000 turns.
  - No thing has two owners or two colours, and nobody gives away what they do not have.
  - The first place is always the asked thing in the sentence that answers, or in the last sentence that gave it away. The passes after it are QUIET, and unsaid questions point at NOWHERE. 0 wrong.
  - The unsaid share is 22.8-24.5% in `who` / `color` / `where` and 38.7% of the reading questions in `passage`, as the docstring says.
- **`chain`, `chain_multi`, `bigger` (three wordings) and `order` (four wordings).** Answers 0 wrong, 4,000 turns each. The answer of `bigger` does not depend on the chain's length (50-52%).
- **`arith` (all forms) and `if` (both forms).** 0 wrong, 3,000 turns each.
- **Pointed places of the other pointing tasks.** 0 wrong among:

  | task | pointed passes checked |
  | --- | --- |
  | chain_multi | 5,538 |
  | deref_multi | 7,881 |
  | deref_alike | 2,256 |
  | gives, with | 2,500 each |
  | exists | 5,000 |
  | add | 21,822 |
  | sub | 18,816 |

  Each place's tokens were decoded and compared with the step: the whole multi-token name, after "then" or "=", never inside the question. The answers of `add` and `sub` are 0 wrong, and the last pass of each digit's chain says that digit.
- **`reword`.**
  - It rewords about half the questions of each task (48.4-51.8%) and changes only the last sentence.
  - Places computed before rewording (`chain_multi`, `deref_multi`, `gives`, `with`) still point at the right tokens afterwards.
  - The new wordings use no held-out word; "have" and "min" were held-out template words before today.
  - No reworded question took the form of another task's question in the samples.
- **`gives` / `with` "nothing" share.** 29.6% and 31.2%, as the docstring says ("three in ten").
- **Seeds.** The training stream uses `f"{int seed}-{worker}"`. The test sets use "test" (`evaluate.py`, `held_words.py`), "eval" (the loss set in `train.py`) and "unseen". These are disjoint. The story test reads the valid file, not the training corpus.
- **`World.open` cache.** The cache keeps the `Vocab` object alive, so a reused `id()` cannot return a stale list (read, not run).

## 5. Not checked

- How the model and the loss consume QUIET (-3, packed as -1) and NOWHERE (-2). Only `pack` and `data.pointed` were read.
- The file-tool tasks (`write`, `read`, `append`, `copy`, `xform`, `concat`, `cond`, `sum`, `numq`, `solve`, `evalto`) and the memory tasks (`remember`, `recall`, `lookup`, `recall_write`) beyond the smoke test, the leakage counts and the `exists` history heuristic.
- `story_conv` and the story corpus.
- `SPLIT = "short"` and `"long"`, and `SPAN`.
- The generators inside `hops.py`, `probe.py` and the diagnostics.
- Whether trained models actually use any shortcut above. No checkpoint was loaded. Each shortcut is a measured property of the data, not of a model.
- Conversation-level interactions other than `exists`: for example, facts or files from earlier turns that make a later answer predictable.
