"""The data of the task scoreboard: every scored run as a row, a column for each task.

    PYTHONPATH=. .venv/bin/python runs/diag/scoreboard.py     -> build/scoreboard/{runs,recipes,tasks,testsets}.json

The page shows tasks down and runs across, with the steps from 0, the recipe, the test set, the machine and the training
speed (tokens a second: `speed`) of each run above its column, and beside the tasks the share of the training turns each recipe gives them. Its address and how the files get
there are in docs/PROJECT.md ("The scoreboard").

To add a run: add it to RUNS (its recipe to RECIPES and its test set to TESTSETS if they are new), run this, and send
the files that changed. A run is a column on each test set it has an evaluation file for.

A score is the percent of a task's turns in which every token the model had to say was right: teacher-forced, the
model's gate deciding its passes (the first column of `evaluate.py`), on the test set of the code version named. The
task generator changes from version to version, so scores compare only on one test set.
"""
import json
import re
import statistics
from pathlib import Path

from slm.tasks import TASKS

R = Path(__file__).resolve().parents[2]
BOOST5 = {"chain_multi": 12, "deref_multi": 9, "chain_and": 24, "gives": 6, "with": 6}  # the committed base run's
RECIPES = [  # (id, from, what it is, the training weights that are not the test set's)
    ("r1", "17 Nov 2026, 11:00", "The data of 17 November (rules with NOT, a lookup then a comparison, passages that do not say, 1-3 wordings a "
     "question) with nine tasks boosted: chain_and 24, chain_multi 12, deref_multi 9, gives 6, with 6, chain_not 12, add 12, sub 12, var_if 6. "
     "8 passes at most.", {**BOOST5, "chain_not": 12, "var_if": 6, "add": 12, "sub": 12}),
    ("r2", "17 Nov 2026, 15:00", "r1, and: if, arith and order boosted to 12 as well; a comparison is a step of thought before the word is said; "
     "a cap of 100 passes, trained in two stages (chains of up to 7 steps, then up to 24).",
     {**BOOST5, "chain_not": 12, "var_if": 6, "add": 12, "sub": 12, "if": 12, "arith": 12, "order": 12}),
    ("r3", "17 Nov 2026, 18:16", "No boosts. Weights add 2, sub 2, mul 4, chain_multi 8, if 4, arith 4, order 4, every other task its test "
     "weight. Every question asked in 4-8 wordings and styled (words before it, no question mark, a capital). The cap of 100, the two stages "
     "and the comparison step as in r2.", {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}),
    ("r4n", "18 Nov 2026, 04:52", "Adopted by the user on 18 November, 07:20 (\"adopt all the data fixes\"): r3 with the data changes of the "
     "night of 18 November (runs/diag/code-long1; the tree's data from then on). Chains of thought a column a pass for sum, solve, evalto, mul and the sign of a difference; every comparison "
     "(var_if, if, arith, numq) worked as the sign of a difference; count kept as a running number; cond's word pointed at where it stands. "
     "In training, 15% of the conversations are about one to four tasks only, and facts are asked for while they are still in view. "
     "A pass's two ends may be 256 tokens apart. The weights are r3's.",
     {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}),
    ("r4o", "18 Nov 2026, 06:49", "Adopted by the user on 18 November, 08:44 (\"Adopt the fix, definitely\"): r4n, and the adapting mix no longer counts a chain whose last step is left unsaid as "
     "wrong (runs/diag/code-long2). Until now add, sub, mul and sum were held at five times their weight although the model answers them: "
     "about a quarter of all turns.", {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}),
    ("r4p", "18 Nov 2026, 07:57", "A TEST, not adopted (the user's training idea with the order of the stages turned round, agreed 18 November): "
     "r4n, and in the second stage the data's chain of thought is a reference. Before each step the model is run as at inference; where it "
     "says a token right with a chain of its own that is no longer than the data's, that chain is what is taught, and the data's where "
     "it does not (runs/diag/code-own1). Variants: only where it gives the answer a probability of 0.9 or more; a cost for the passes of a "
     "chain in what the stop gate is taught.", {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}),
    ("r4q", "18 Nov 2026, 09:20", "A TEST of whether sort can be learned, not a recipe (the user, 17 November: weights may be raised to prove learning): "
     "r4o with sort at 8 times its weight in the 2,000 steps of the second stage. Read sort on it, not the totals.",
     {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4, "sort": 8}),
    ("r4s", "18 Nov 2026, 17:07", "The three logic tasks, their weights settled by the user on the evening of 18 November (D091; the user that afternoon: \"We also need complex logic added to tests, boolean and text based\"): "
     "r4o with three new tasks at their test weights: bool_var 3 (truth values behind names, and / or / not), every 4 (rules about kinds in sentences: yes, no, it does not say), "
     "either 3 (one of several, the others ruled out). No boost.", {"add": 2, "sub": 2, "mul": 4, "chain_multi": 8, "if": 4, "arith": 4, "order": 4}),
]
LOGIC3 = {"bool_var": 0, "every": 0, "either": 0}  # the tasks of 18 November are in no recipe before r4s
TESTSETS = [  # (id, the code version that makes it, what its questions are)
    ("rec1", "runs/diag/code-rec1", "256 conversations; a question has 1-3 wordings, all of them trained by r1, r2 and r3"),
    ("var2", "runs/diag/code-var2", "256 conversations; a question has 4-8 wordings and is styled: new to a model of r1 or r2"),
]
DAY = "17 Nov 2026"
RUNS = [  # (run, steps from 0, recipe, model: "base" or what differs from it, base weights, scored, the run its arrows are against or None)
    ("exp-data3-g0", 14000, "r1", "base", 945294, DAY, None),
    ("exp-rec-g0", 14000, "r2", "base", 945294, DAY, "exp-data3-g0"),
    ("exp-var-g0", 14000, "r3", "base", 945294, DAY, "exp-rec-g0"),
    ("exp-var-mlp632-g0", 14000, "r3", "mlp 632", 1074318, DAY, "exp-var-g0"),
    ("exp-var-d192-g0", 14000, "r3", "d 192", 1077990, DAY, "exp-var-g0"),
    ("exp-var-pre2-g0", 14000, "r3", "2 blocks before the loop, mlp 408", 1071966, DAY, "exp-var-g0"),
    ("colab/exp-var-swiglu-g0", 14000, "r3", "SwiGLU MLPs, 336 wide", 945294, DAY, "exp-var-g0"),  # colab/: trained and scored on Colab,
    ("colab/exp-var-h10-g0", 14000, "r3", "10 query heads", 1074318, DAY, "exp-var-g0"),            # pulled into runs/colab/ (runs/diag/colab-watch.sh)
    ("exp-var-hd48-g0", 14000, "r3", "6 heads, 48 wide", 1074318, "18 Nov 2026", "exp-var-g0"),
    ("exp-var-c256-g0", 14000, "r3", "window 256", 945294, "18 Nov 2026", "exp-var-g0"),
    # the night of 17-18 November: Colab's chain 4 (colab/...) and the home queue (runs/diag/home.list)
    ("colab/exp-var-lean-g0", 14000, "r3", "savings: keys 168, no M, small byte vectors, ahead from keys", 877134, "18 Nov 2026", "exp-var-g0"),
    ("colab/exp-var-pre2-lean-g0", 14000, "r3", "2 blocks before the loop, mlp 408, with the savings", 1003806, "18 Nov 2026", "exp-var-g0"),
    ("colab/exp-var-sw288-g0", 14000, "r3", "SwiGLU MLPs, 288 wide", 872718, "18 Nov 2026", "exp-var-g0"),
    ("exp-var-loop3-g0", 14000, "r3", "3 loop blocks, mlp 408", 1071966, "18 Nov 2026", "exp-var-g0"),
    # on the second block with the savings (p2l = --n-pre 2 --mlp 408 --dk 168 --no-m --small-emb --after-spot), arrows against it
    ("colab/exp-var-p2l-place-g0", 14000, "r3", "2 blocks before the loop + savings; places read after the first pass", 1003806, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-pre3-lean-g0", 14000, "r3", "3 blocks before the loop, mlp 276, with the savings", 1005486, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-p2l-late16-g0", 14000, "r3", "2 blocks before the loop + savings; rank-16 weights on later passes", 1037854, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-p2l-lr1-g0", 14000, "r3", "2 blocks before the loop + savings; learning rate 1e-3 (half)", 1003806, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-p2l-lr3-g0", 14000, "r3", "2 blocks before the loop + savings; learning rate 3e-3 (half again)", 1003806, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-p2l-hd24-g0", 14000, "r3", "2 blocks before the loop + savings; heads 24 wide", 917790, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("colab/exp-var-p2l-sw232-g0", 14000, "r3", "2 blocks before the loop + savings; SwiGLU MLP 232 wide", 923166, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("exp-long1-ref-g0", 14000, "r4n", "2 blocks before the loop + savings (the long run's model), on the data of 18 November", 1003806, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("exp-long2-ref-g0", 14000, "r4o", "2 blocks before the loop + savings, on the data of 18 November, the mix's chain score fixed", 1003806, "18 Nov 2026", "exp-long1-ref-g0"),
    ("exp-own-sure-g0", 14000, "r4p", "the long run's model: the second stage teaches the model's own chain where it answers right and is sure (0.9)", 1003806, "18 Nov 2026", "exp-long1-ref-g0"),
    ("exp-own-any-g0", 14000, "r4p", "the long run's model: the second stage teaches the model's own chain wherever it answers right", 1003806, "18 Nov 2026", "exp-long1-ref-g0"),
    ("exp-own-cost-g0", 14000, "r4p", "the long run's model: own chains where sure (0.9), and a pass of a chain has to buy 0.05 nats", 1003806, "18 Nov 2026", "exp-long1-ref-g0"),
    ("colab/exp-long2-loop3-g0", 14000, "r4o", "2 blocks before the loop and 3 in it (the base model + a third loop block), MLPs 272 wide to stay at about 1M", 998766, "18 Nov 2026", "exp-long2-ref-g0"),
    ("colab/exp-mix1-g0", 14000, "r4o", "the base model; its text half drawn from a mix of six open sources (TinyStories 43%, SimpleStories 21%, TinyDialogues 16%, TinyHelen 11%, Tatoeba 9%) in place of TinyStories alone", 1003806, "18 Nov 2026", "exp-long2-ref-g0"),
    # Gemini's list of 18 November (runs/diag/code-g2), each a second stage of exp-long2-ref's first stage: beside exp-long2-ref-g0
    ("exp-g2-near-g0", 14000, "r4o", "the base model; in the second stage a token also reads what its own chunk's earlier tokens wrote to the memory (no weights)", 1003806, "18 Nov 2026", "exp-long2-ref-g0"),
    ("exp-g2-turn-g0", 14000, "r4o", "the base model; in the second stage each query head and the pointer get a weight on a turn's distance (26 weights)", 1003832, "18 Nov 2026", "exp-long2-ref-g0"),
    ("exp-g2-gate-g0", 14000, "r4o", "the base model; in the second stage a pass can turn down what it reads from the memory (169 weights)", 1003975, "18 Nov 2026", "exp-long2-ref-g0"),
    ("exp-g2-sortb-g0", 14000, "r4q", "the base model; the second stage with sort at 8 times its weight (the control of the spelling test)", 1003806, "18 Nov 2026", "exp-long2-ref-g0"),
    ("exp-g2-spell-g0", 14000, "r4q", "the base model; in the second stage a word's vector gets six letters of its spelling (10,368 weights), sort at 8 times its weight", 1014174, "18 Nov 2026", "exp-g2-sortb-g0"),
    ("exp-g3-past-g0", 14000, "r4o", "the base model; in the second stage each query head of the loop also reads its token's own earlier passes (24 weights)", 1003830, "18 Nov 2026", "exp-long2-ref-g0"),
    # ... and from scratch on Colab (codeg = runs/diag/code-g3), 12,000 + 2,000 steps as exp-long2-ref-g0 was trained
    ("colab/exp-g3s-near-g0", 14000, "r4o", "the base model; a token also reads what its own chunk's earlier tokens wrote to the memory (no weights), from scratch", 1003806, "18 Nov 2026", "exp-long2-ref-g0"),
    # ... the other switches on top of the read inside a chunk, which the user adopted at 10:27 (D085): beside exp-g3s-near-g0
    ("colab/exp-g3n-turn-g0", 14000, "r4o", "the base model with the read inside a chunk; each query head and the pointer get a weight on a turn's distance (26 weights), from scratch", 1003832, "18 Nov 2026", "colab/exp-g3s-near-g0"),
    # ... from 18 November, 13:33 (D089: "start using the new dataset on colab") the Colab runs draw their text from the mixed corpus (runs/colab/mix_text.py):
    # the base model with the read inside a chunk is trained on it once as the new reference, and the user's remaining switches beside that
    ("colab/exp-mixn-g0", 14000, "r4o", "the base model with the read inside a chunk (by keys in training), from scratch, its text half drawn from the mix of six open sources: the reference of the runs on the mix", 1003806, "18 Nov 2026", "colab/exp-g3s-near-g0"),
    ("colab/exp-mix1n-g0", 14000, "r4o", "the base model on the mixed text, the read inside a chunk only from the second stage on (exp-mix1's first stage, then 2,000 steps with the read by keys)", 1003806, "18 Nov 2026", "colab/exp-mix1-g0"),
    ("colab/exp-mxs-g0", 14000, "r4o", "the base model on the mixed text, the read inside a chunk from the second stage on (first stage without it, the current code): the reference of that schedule", 1003806, "18 Nov 2026", "colab/exp-mix1n-g0"),
    ("colab/exp-mxs-past-g0", 14000, "r4o", "the base model on the mixed text, the read inside a chunk from the second stage on; each query head of the loop also reads its token's own earlier passes (24 weights), from scratch", 1003830, "18 Nov 2026", "colab/exp-mxs-g0"),
    ("colab/exp-mxs-sp1o-g0", 14000, "r4o", "as exp-mxs-spell-g0 (letters in the word vectors, the read from the second stage, the mixed text), and sort with the letter chain; the model's own shorter chain taught where it answers right, from scratch", 1014174, "18 Nov 2026", "colab/exp-mxs-spell-g0"),
    ("exp-mxh-sp3o-g0", 14000, "r4o", "as exp-mxs-spell-g0, and sort with the comparison chain (the least of the items left, a comparison a pass); the model's own shorter chain taught where it answers right, from scratch: steps 1-8,000 on Colab (its runtime ended), the rest at home", 1014174, "18 Nov 2026", "colab/exp-mxs-spell-g0"),
    ("colab/exp-mxs-sp4o-g0", 14000, "r4o", "as exp-mxs-sp1o-g0 (the letter chain for sort), with one pass of thought before every other token of a sort's answer: a later letter of a string in bytes says itself and points at itself in the item, a full stop before the end (layout 4, mine), from scratch on Colab", 1014174, "18 Nov 2026", "colab/exp-mxs-sp1o-g0"),
    ("exp-mxh-lg-g0", 14000, "r4s", "the base model on the mixed text, the read inside a chunk from the second stage on, with the three logic tasks of 18 November (bool_var, every, either), from scratch at home; its newer test set is its own (the task list changed), the older one is shared", 1003806, "18 Nov 2026", "colab/exp-mxs-g0"),
    ("colab/exp-mxs-lg6-g0", 14000, "r4s", "as exp-mxh-lg-g0, with the first pass of either's chain of thought saying the thing asked about and pointing at its list, and a list of two names said with `either` half the time (code-lg6), from scratch on Colab", 1003806, "18 Nov 2026", "exp-mxh-lg-g0"),
    ("colab/exp-mxs-st1-g0", 14000, "r4s", "as colab/exp-mxs-lg6-g0, with a batch of stories run one pass and no further, but for one such batch in twenty, which runs every pass and trains the stop gate (code-n1: a review's finding, that story batches ran all eight passes whatever the gate said), from scratch on Colab", 1003806, "18 Nov 2026", "colab/exp-mxs-lg6-g0"),
    ("colab/exp-mxs-ni-g0", 14000, "r4s", "as colab/exp-mxs-lg6-g0, with attention's queries and keys normed (a gain a head and unit; the pointer's too, with a learned sharpness) and the pointer's second end read back through a fixed shuffle of its own (code-n2 --qk-norm --ortho-end: ideas of a review), from scratch on Colab", 1004127, "18 Nov 2026", "colab/exp-mxs-lg6-g0"),
    ("colab/exp-mxs-nm-g0", 14000, "r4s", "as colab/exp-mxs-lg6-g0, with the memory's keys spread: a bias on the memory's query, a loss term (0.02) asking a batch's first-pass queries to be spread evenly over the key space, key units as rows of orthogonal blocks, a write gate exactly shut below 0.1 and a write cost of 0.005 (code-n2 --key-bias --iso 0.02 --ortho-r --dead-gate 0.1 --wcost 0.005: ideas of a review), from scratch on Colab", 1003974, "18 Nov 2026", "colab/exp-mxs-lg6-g0"),
    ("colab/exp-mxs-o1-g0", 14000, "r4s", "as colab/exp-mxs-lg6-g0, on the code with the exact rewrites of a review of the model's speed (code-o1: the loss head's softmax chain as one compiled function and scored in 64 dimensions, only the memory sets a batch loads, a later slot's reshuffle on its own rows, the read inside a chunk past the eighth pass by matching keys): the same arithmetic, from scratch on Colab", 1003806, "18 Nov 2026", "colab/exp-mxs-lg6-g0"),
    ("colab/exp-mxs-nq-g0", 14000, "r4s", "as colab/exp-mxs-o1-g0 (the code with the exact rewrites), with attention's queries and keys normed and nothing else (--qk-norm alone: the first half of colab/exp-mxs-ni-g0's pair), from scratch on Colab", 1004127, "18 Nov 2026", "colab/exp-mxs-o1-g0"),
    ("colab/exp-mxs-ne-g0", 14000, "r4s", "as colab/exp-mxs-o1-g0 (the code with the exact rewrites), with the pointer's second end read back through a fixed shuffle of its own and nothing else (--ortho-end alone: the second half of colab/exp-mxs-ni-g0's pair), from scratch on Colab", 1003806, "18 Nov 2026", "colab/exp-mxs-o1-g0"),
    ("colab/exp-mxb-d1-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base: the exact rewrites and normed queries and keys), with the mixed text's dialogues and instructions given as the turns they are (code-d1: a dialogue line answers the line before it, an instruction is the user's turn and its reply the answer; 55% of the open-text turns), from scratch on Colab", 1004127, "18 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("colab/exp-mxb-s1-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base), with the stop gate taught on story tokens from the passes it let them run: a pass that went on counts as worth it only if it cut the loss by more than 0.1 nats plus 0.02 nats for every pass run after it; nothing is forced (code-s1; the user's weighting, D098), from scratch on Colab", 1004127, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("colab/exp-mxb-nh-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base), with the prelude's state given to every later pass and a stop gate that also sees how far a pass moved the state (--anchor --halt-delta; Gemini N1 and N2), from scratch on Colab", 1004463, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("colab/exp-mxb-bk-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base), with the memory read taking the strongest key unit of each of 32 blocks in place of the 32 strongest of all (--block-keys; the Opus review's cheaper top-k), from scratch on Colab", 1004127, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("colab/exp-mxb-f1-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base), with a given token's loss taken with its gradient at one of its passes, drawn each step, the other passes scored for the stop gate alone (--fed-one; the Opus review's cheaper loss head), from scratch on Colab", 1004127, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("colab/exp-mxb-ps-g0", 14000, "r4s", "as colab/exp-mxs-nq-g0 (the adopted base), with a size for each pass on what the loop's blocks add to the state (--pass-scale; Gemini N3), from scratch on Colab", 1006815, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("exp-mxh-s2-g0", 14000, "r4s", "as colab/exp-mxb-s1-g0 (the stop gate taught on story tokens from the passes it let them run, the user's weighting), with that term read from the state without a gradient into the layers and averaged over every pass after which the gate decided (code-s2), from scratch at home", 1004127, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("exp-mxh-t1-g0", 14000, "r4s", "the tree of 19 November as it stands, the first run of the night's adoptions together: normed queries and keys, the mixed text's dialogues and instructions as turns, and the stop gate taught on story tokens (code-t1), from scratch at home", 1004127, "19 Nov 2026", "colab/exp-mxs-nq-g0"),
    ("exp-mxh-da-g0", 14000, "r4s", "the tree with the passage's yes/no questions given a chain that points at the sentence asked about, and the open text cleaned (speaker names taken off dialogue lines, instructions split from their replies by a better rule) (code-da), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-t1-g0"),
    ("exp-mxh-dc-g0", 14000, "r4s", "the tree of the evening with nine chain changes in one copy: sums and differences worked a pass a column in a new layout, a word in a file looked for by pointing, a chain before the end of a one-digit answer, the word of an if pointed at, a pointing walk for order, counting and picking by pointing (code-dc), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-t1-g0"),
    ("exp-mxh-dd-g0", 14000, "r4s", "the tree of the evening with 38 more wordings over twelve kinds of question, and boolean expressions given a chain of thought (one literal a pass, a settled operator skips its group) with a bare false asked in training (code-dd), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-t1-g0"),
    ("exp-mxh-de-g0", 14000, "r4s", "the tree of the evening with fewer easy recalls in training: a fact asked right after it was told in one conversation turn in ten instead of one in two, and a fact still in view asked a quarter as often (code-de), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-t1-g0"),
    ("exp-mxh-dg-g0", 14000, "r4s", "the tree with a pointing walk for order, the same walk for bigger, and a chain before the end of a one-digit deref answer (code-gn8), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-da-g0"),
    ("exp-mxh-dh-g0", 14000, "r4s", "the tree as it stands after the night of 19 November: the walks for order and bigger, the one-digit deref chain, and a chain of thought for boolean expressions (code-gn9), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-dg-g0"),
    ("exp-mxh-p48-g0", 14000, "r4s", "the tree of 19 November with the pointer's keys 48 wide instead of 32 (--point 48), from scratch at home", 1014799, "19 Nov 2026", "exp-mxh-dh-g0"),
    ("exp-mxh-dp-g0", 14000, "r4s", "the tree of 19 November with 38 more trained wordings, a bare false in training and fewer recalls inside the view (code-gp), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-dh-g0"),
    ("exp-mxh-di-g0", 14000, "r4s", "the tree of 19 November (before the hold-outs were dropped) with a first pass that names what is asked (code-gi), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-dh-g0"),
    ("exp-mxh-dn-g0", 14000, "r4s", "the tree of 19 November without the hold-outs: every word and every wording trained, a bare false (code-nh), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-dh-g0"),
    ("exp-mxh-df-g0", 14000, "r4s", "the tree of 19 November with a flexible first stage: chains kept whole up to 24 passes where they were cut past 7 (code-nf), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-dn-g0"),
    ("exp-mxh-vw-g0", 14000, "r4s", "the tree with word swapping in training: each batch up to 64 shown words become fresh words with a new random part (code-vs), from scratch at home", 1004127, "19 Nov 2026", "exp-mxh-df-g0"),
    ("exp-mxh-st-g0", 14000, "r4s", "the split table: a learned idea of 48 numbers + a name tag of 32 from the spelling, the tag's scale learned; word swapping with a fresh tag (code-sp), from scratch at home", 1013856, "19 Nov 2026", "exp-mxh-df-g0"),
    ("exp-mxh-sf-g0", 14000, "r4s", "the split table with the name tag's length fixed at 1.0 (code-sf, --id-scale): a learned idea of 48 numbers + a tag of 32 from the spelling; word swapping with a fresh tag, from scratch at home", 1013856, "19 Nov 2026", "exp-mxh-df-g0"),
    ("exp-mxh-sfd-g0", 14000, "r4s", "the split table with the tag fixed at 1.0 + the define task (a masked dictionary definition, the answer is the word; 5% of task turns; code-def2), from scratch at home", 1013856, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mxh-sh-g0", 14000, "r4s", "the split table with the name tag at half length (code-sf, --id-scale 0.5), from scratch at home", 1013856, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mxh-dxb-g0", 14000, "r4s", "the tree + a fresh word's idea in swap training composed from its definition by the model, through a projection of its own (code-dx, --def-swap 0.5 --def-proj), from scratch at home", 1021919, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mxh-dxa-g0", 14000, "r4s", "the tree + a fresh word's idea in swap training composed from its definition by the model, through the scoring projection, no new weights (code-dx, --def-swap 0.5), from scratch at home", 1013855, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mxh-vl2-g0", 14000, "r4s", "the tree + a <vload> call the model makes for a word it lacks; the harness answers with the word's token (code-vl2, --vload 0.25: 9% of task turns call), from scratch at home", 1013855, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mx8-sw-g0", 14000, "r4s", "the tree on the long word list (8,193 words: slm/words.txt + plural), the control of the long-list runs, from scratch at home", 1013855, "19 Nov 2026", "exp-mxh-sf-g0"),
    ("exp-mx8-e1f2-g0", 14000, "r4s", "a second stage alone from exp-mx8-sw with fed positions held to one pass (--fed-once, E1 of the review of the loop): 1.05 passes a token against 1.32", 1013855, "20 Nov 2026", "exp-mx8-sw-g0"),
    ("exp-mx8-e1-g0", 14000, "r4s", "from scratch with fed positions held to one pass (--fed-once --thin-mlp, code-e1b: E1 of the review of the loop, the first layer of the stack): 1.05 passes a token against 1.32", 1013855, "20 Nov 2026", "exp-mx8-sw-g0"),
    ("exp-mx8-cot2-g0", 14000, "r4s", "from scratch with E1 + the memory's read gate (--mem-gate, E2; code-cot2): the same scores as E1 alone with about 98% of the later-pass memory reads skipped", 1014024, "20 Nov 2026", "exp-mx8-e1-g0"),
    ("exp-mx8-skv-g0", 14000, "r4s", "E1 + E2 with static keys and values in the loop (--static-kv, code-cot3dk): one set a block, the first pass's; overall inside the spread, arith 71 -> 93, stories the same", 1014024, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-cot3f-g0", 14000, "r4s", "E3 mended: the coda as its own block, the place's value alone from the loop's first pass (--place-pass0-part value, code-cot3f): the first hop back (chain 98, deref 98), binding kept; 2.7 / 2.2 under the base without a coda, stories 0.722", 1014024, "20 Nov 2026", "exp-mx8-cot3c-g0"),
    ("exp-mx8-hm1-g0", 14000, "r4s", "E1 + E2 with the user's mixed head layout: 6 / 2 at 32 before the loop, 7 / 1 at 24 in it (--loop-n-head 7 --loop-head 24 --loop-kv-heads 1, code-cot3dm): 43,040 weights fewer; task turns inside the spread of the 6 / 2 base, stories 0.740 against 0.730", 970984, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-h71-g0", 14000, "r4s", "E1 + E2 with 7 query heads of 24 over one head of keys and values in every block (--n-head 7 --head 24 --kv-heads 1, code-cot3dh): 86,080 weights fewer; inside the spread of the 6 / 2 base on the task turns, stories 0.741 against 0.730", 927944, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-cot3e-g0", 14000, "r4s", "from scratch with E1 + E2 + the coda mended + a short causal convolution before the first block (--coda 1 --coda-gated --canon 4, code-cot3es; the user's idea): about half of the coda's task loss back (who 86 / 92, color 90 / 92, sum 98 / 98), its story gain kept (0.719)", 1043088, "20 Nov 2026", "exp-mx8-cot3b-g0"),
    ("colab/exp-mxc-nd1-g0", 14000, "r4s", "THE DESIGN OF 20 NOVEMBER, first run, on Colab: d 192, dk 160, 2 + 2 + an added coda block, the squared ReLU, Muon + AdamW, the rate flat through both stages (code-nd1): task turns as the old model's, stories 0.679 against 0.714", 1400104, "20 Nov 2026", "colab/exp-mxc-relu2-g0"),
    ("exp-mx8-nd2-g0", 14000, "r4s", "THE NEW CONTROL at home: the design of 20 November with both reviews' bug fixes and speed changes (code-nd2 = the tree at e53a0bf): 97.1 / 97.3, stories 0.676, +0.4 / +0.8 against the first run with the bugs", 1400104, "20 Nov 2026", "colab/exp-mxc-nd1-g0"),
    ("exp-mx8-nd2-vl-g0", 14000, "r4s", "the <vload> call on the design (task turns and open text, D155): calls 100%, exactly right 82.8%; open text 90 of 90; 96.6 / 96.6, -0.5 / -0.7 against the new control", 1400104, "20 Nov 2026", "exp-mx8-nd2-g0"),
    ("colab/exp-mxc-cot2m-g0", 14000, "r4s", "on Colab (RTX PRO 6000): E1 + E2 with U1 mended alone (--ponder 0.1 --ponder-from-step --pass0-full calm --explore-hard 0.1, code-cot5b): no cost on tasks or stories (0.728 against 0.733)", 1014024, "20 Nov 2026", "colab/exp-mxc-cot2-g0"),
    ("colab/exp-mxc-relu2-g0", 14000, "r4s", "on Colab (RTX PRO 6000): E1 + E2 with the squared ReLU in the blocks' MLPs in place of GELU (--relu2, code-cot3dr; the user's item): task turns as the control's, stories 0.714 against 0.733", 1014024, "20 Nov 2026", "colab/exp-mxc-cot2-g0"),
    ("colab/exp-mxc-cot2-g0", 14000, "r4s", "on Colab (RTX PRO 6000): E1 + E2 from the sped copy code-cot3ds, the control of Colab's speed items and stack runs; the same model and seed as exp-mx8-cot2-g0 at home", 1014024, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-cot3c-g0", 14000, "r4s", "from scratch with E1 + E2 + the coda mended + a place taken from the loop's first pass (--coda 1 --coda-gated --place-pass0, from the sped copy code-cot3ds): the binding tasks are back (who 98, color 98) but chain 60, deref 69, deref_alike 68, add 76; stories 0.725; not a candidate as built", 1014024, "20 Nov 2026", "exp-mx8-cot3b-g0"),
    ("exp-mx8-cot3d-g0", 14000, "r4s", "from scratch with E1 + E2 + the coda tied to the loop's last block (--coda 1 --coda-gated --coda-tied, code-cot3d): the binding loss of the coda as its own block is gone, inside the spread of E1 + E2 on the task turns, stories 0.730 (no gain)", 1014024, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-cot4n-g0", 14000, "r4s", "from scratch with E1 + E2 + U4 + U1 and no coda (code-cot4b with the coda's flags off; the main session's variant): inside the spread of E1 + E2 on the task turns, stories 0.744 against 0.730", 1013352, "20 Nov 2026", "exp-mx8-cot2-g0"),
    ("exp-mx8-cot4b-g0", 14000, "r4s", "from scratch with E1 + E2 + the coda mended + U4 (--two-passes --anchor --halt-delta) + U1 (--ponder 0.03 --explore-hard 0.1; code-cot4b): who, sort and arith back up, the tool turns with numbers down, stories 0.735 against 0.718", 1013352, "20 Nov 2026", "exp-mx8-cot3b-g0"),
    ("exp-mx8-cot3b-g0", 14000, "r4s", "from scratch with E1 + E2 + the coda mended (--coda 1 --coda-gated, code-cot3b): the stop gate's gap is gone, but the answers that point into the context lose (who, color, concat) and the stories gain 0.011 bits a character; not a candidate as built", 1014024, "20 Nov 2026", "exp-mx8-e1-g0"),
    ("exp-mx8-cot3-g0", 14000, "r4s", "from scratch with E1 + the memory's read gate (--mem-gate, E2) + the coda (--coda 1, E3; code-cot3, the stack's second run): the coda was trained on keys that use never shows, so the stop gate stops too early; not a candidate", 1014024, "20 Nov 2026", "exp-mx8-e1-g0"),
    ("colab/exp-mxn-gate-g0", 14000, "r4o", "the base model with the read inside a chunk; a pass can turn down what it reads from the memory (169 weights), from scratch, the text from the mix", 1003975, "18 Nov 2026", "colab/exp-mixn-g0"),
    ("colab/exp-mxs-spell-g0", 14000, "r4o", "the base model on the mixed text, the read inside a chunk from the second stage on; a word's vector gets six letters of its spelling (10,368 weights), from scratch", 1014174, "18 Nov 2026", "colab/exp-mxs-g0"),
    ("colab/exp-long1", 70000, "r4o", "2 blocks before the loop + savings, on the data of 18 November: THE LONG RUN, one training of 70,000 steps "
     "(a look at what is still missing, not a baseline)", 1003806, "18 Nov 2026", "exp-long1-ref-g0"),
    ("exp-var-p2l-taps4-g0", 14000, "r3", "2 blocks before the loop + savings; tokens read with the 3 before them", 1004310, "18 Nov 2026", "colab/exp-var-pre2-lean-g0"),
    ("exp-var-ovl-g0", 14000, "r3", "savings 1: overlay keys 168 wide, no M", 914126, "18 Nov 2026", "exp-var-g0"),
    ("exp-var-emb64-g0", 14000, "r3", "savings 2: byte vectors 64 wide", 917006, "18 Nov 2026", "exp-var-g0"),
    ("exp-var-aspot-g0", 14000, "r3", "savings 3: ahead keys from the 32-wide key", 936590, "18 Nov 2026", "exp-var-g0"),
]  # each is a column on every test set it has an evaluation file for: runs/<run>/eval-<the test set's code folder>.txt
WHAT = {
    "bool": "work out an expression of true and false", "chain": "follow if-then rules to a yes or no",
    "order": "who is biggest or smallest, from a > b statements", "bigger": "is a > b, through a chain of statements",
    "arith": "compare two numbers; even or odd; the largest of a list", "add": "a sum, a column a pass", "sub": "a difference, a column a pass",
    "mul": "a product", "str": "letters of a string: reverse, upper, length, count, join", "sort": "alphabetical order",
    "deref": "follow variables to a number", "if": "if a < b say x else say y", "chain_multi": "rule chains over names of several tokens",
    "deref_multi": "variables with names of several tokens", "deref_alike": "variables whose names start alike",
    "chain_and": "rules that need two things", "gives": "what gives x: the thing before it in a rule",
    "with": "what goes with x: the other thing its rule needs", "chain_not": "rules that need a thing not to be true",
    "var_if": "look a variable up, compare its number, then choose a word",
    "bool_var": "work out an expression of names whose truth values are stated", "every": "what somebody is, from Every / No rules in sentences: yes, no, or it does not say",
    "either": "who a thing is with, once the others are ruled out", "passage": "yes or no, and what somebody has or likes, from a passage",
    "who": "who has it, who likes it, from a passage", "color": "what color it is, from a passage", "where": "where it is, from a passage",
    "write": "write text to a file", "read": "read a file", "append": "add a line to a file", "ls": "list the files",
    "exists": "is there a file of that name", "copy": "copy a file", "xform": "a file's lines reversed, or its first or last line, into another",
    "fileq": "how many lines, the first or last line, does it contain a word", "numq": "compare the number in a file",
    "sum": "add the numbers of two files", "cond": "write one word or another by what a file holds", "concat": "join two files",
    "solve": "work out the expression in a file", "evalto": "work out an expression and write it to a file",
    "remember": "take a fact the user states", "recall": "say a stated fact", "recall_write": "write a stated fact to a file",
    "lookup": "answer from a library entry, loading it first",
    "recall/far": "say a fact stated before the attention window", "recall_write/far": "write a fact stated before the attention window",
    "lookup/again": "answer from an entry that is already loaded", "lookup/miss": "the entry lacks what is asked",
}
NAMES = [name for name, _, _ in TASKS]
GROUP = {**{n: "logic" for n in NAMES[:NAMES.index("passage")]}, **{n: "english" for n in NAMES[NAMES.index("passage"):NAMES.index("write")]},
         **{n: "tools" for n in NAMES[NAMES.index("write"):NAMES.index("remember")]}, "remember": "memory", "recall": "memory", "recall_write": "memory",
         "recall/far": "memory far", "recall_write/far": "memory far", "lookup": "lookup", "lookup/again": "lookup", "lookup/miss": "lookup"}
GROUPS = {"all": "all", "logic": "g_logic", "english": "g_english", "tools": "g_tools", "memory": "g_memory", "memory/far": "g_memory_far", "lookup": "g_lookup"}
ROW = re.compile(r"^(\S+)\s+([\d.]+)%")
LAP = re.compile(r"^step\s+(\d+) .*?, (\d+)k over the last 100")
MACHINE = {True: "Colab, RTX PRO 6000", False: "home, RTX 4080 (shared)"}  # a run under runs/colab/ was trained and scored on Colab


def read(path):
    """-> ({task: percent right}, {task: turns}, {group column: percent right}) of an evaluation file, or None if it is not there yet."""
    if not (R / path).exists() or "teacher-forced" not in (R / path).read_text():
        return None
    tasks, turns, groups, part = {}, {}, {}, 0
    for line in (R / path).read_text().splitlines():
        if line.startswith("task "):
            part = 1
        elif not line.strip():
            part = 2 if part else 0
        elif part and (m := ROW.match(line)):
            if part == 1:
                tasks[m[1]], turns[m[1]] = round(float(m[2])), int(line.split()[-1])
            elif m[1] in GROUPS:
                groups[GROUPS[m[1]]] = float(m[2])
    return tasks, turns, groups


def speed(run):
    """-> the tokens a second the run trained at, as (average, median lap), each to the nearest thousand, or (None, None)
    without its logs.

    A training log prints the rate of every 100 steps (the evaluations are not in them). Both stages of the run count
    (runs/NAME.log, 12,000 steps, and runs/NAME-g0.log, 2,000), without the first two laps of each, which hold the compiling.
    The average is the tokens of the laps kept over the time they took. The home card is shared with other work, which
    slows a run while it lasts and lowers its average (exp-var-d192: 96,000 against a median lap of 115,000); the median
    lap is the rate with the card to itself. Rates compare only between runs on one machine."""
    laps = []
    for log in (R / f"runs/{run.removesuffix('-g0')}.log", R / f"runs/{run}.log"):
        if log.exists():
            laps += [int(m[2]) for m in map(LAP.match, log.read_text().splitlines()) if m and int(m[1]) > 200]
    if not laps:
        return None, None
    return round(len(laps) / sum(1 / lap for lap in laps)) * 1000, round(statistics.median(laps)) * 1000


def main():
    out = R / "build/scoreboard"
    out.mkdir(parents=True, exist_ok=True)
    code = {"label": "scoreboard.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"}
    base = {name: weight for name, _, weight in TASKS}
    runs, used, last = [], [], {}
    for testset, folder, _ in TESTSETS:  # the columns of one test set stand together
        for run, steps, recipe, model, weights, scored, against in RUNS:
            path = f"runs/{run}/eval-{Path(folder).name}.txt"
            got = read(path)
            if got is None:
                print(f"not there yet: {path}")
                continue
            log = R / f"runs/{run}.log"
            if log.exists() and (m := re.search(r"([\d,]+) base weights", log.read_text())):
                assert int(m[1].replace(",", "")) == weights, (run, m[1], weights)
            tasks, turns, groups = got
            toks, mid = speed(run)
            runs.append({"id": f"{run}@{testset}", "run": run, "steps": steps, "recipe": recipe, "model": model, "weights": weights, "testset": testset,
                         "scored": scored, "against": against, "machine": MACHINE[run.startswith("colab/")], "toks": toks, "toks_mid": mid, **groups, **tasks})
            used.append(path)
            last = turns
    recipes = []
    for rid, date, what, weights in RECIPES:
        mix = {**base, **({} if rid == "r4s" else LOGIC3), **weights}
        total = sum(mix.values())
        recipes.append({"recipe": rid, "date": date, "what": what, "total": total, **{name: round(100 * mix[name] / total, 2) for name in NAMES}})
    order = NAMES + [k for k in GROUP if k not in NAMES]
    tasks = [{"task": name, "order": i, "group": GROUP[name], "weight": base.get(name), "what": WHAT[name], "turns": last.get(name)} for i, name in enumerate(order)]
    testsets = [{"testset": t, "code": c, "what": what} for t, c, what in TESTSETS]
    files = {"runs": (runs, ", ".join(used)), "recipes": (recipes, "slm/tasks.py (TASKS: the test weights) and RECIPES in this script"),
             "tasks": (tasks, "slm/tasks.py (TASKS), WHAT in this script; turns: " + (used[-1] if used else "-")), "testsets": (testsets, "TESTSETS in this script")}
    for name, (rows, source) in files.items():
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": [code, {"label": "Input", "value": source}]}, indent=1))
        print(f"{name}.json: {len(rows)} rows")
    print("runs:", ", ".join(r["id"] for r in runs))


if __name__ == "__main__":
    main()
