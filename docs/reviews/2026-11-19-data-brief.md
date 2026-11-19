# Brief: what data to add or change (night of 18 to 19 November 2026)

You are asked for one review, read-only, of one question about this project.

## The question

What new training data should be added, or how should the existing data be changed, to get more and
better results from this model?

"Data" means everything the model is trained on and how it is laid out: the task generators and their
chains of thought (`slm/tasks.py`), the open text and how it is turned into turns (`slm/stories.py`,
`data/mix/mix1.manifest.json`, `runs/colab/mix_text.py`), the mix and its order in training
(`slm/data.py`, the curriculum and the adapted mix in `train.py`), and what a test asks
(`evaluate.py`, `runs/diag/`). The model itself (its layers, widths, loss) is not the subject, unless a
piece of data cannot be learned without a change you can name in one line.

## Rules for this review

- Read only. Do not create, edit or delete any file; do not run `git` commands that change anything;
  do not call `tools/pm.sh add`, `set`, `log` or `backup` (`show`, `grep`, `ls` and `resume` only read).
- No training and no GPU. The machine is shared and a training of ours may be running: any probe you
  run is on the CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python ...`), without
  gradients, a few conversations at a time, under 2 GB of memory. Generating and reading task
  conversations (`python -m slm.tasks --n 5 --words slm/words.txt`) is cheap and encouraged.
- Stay inside this folder. Send nothing from it anywhere. Looking up a public dataset's own page is fine.
- `docs/RESULTS.md` is 180 KB: search it (`rg -n NAME docs/RESULTS.md`) and read the part.
- Answer with one Markdown text on standard output, in the form given at the end.

## The project in short

A language model of about 1M base weights (1,004,127 now; a target to stay close to, not a cap) that
takes text prompts, thinks in a loop of up to eight passes with a learned stop (more passes for long
chains), says a short thought at each pass that the next pass reads back, can point at a place in the
prompt, keeps older context as weight offsets, and reads and writes files through a harness. The goal
is simple English first. Tasks are generated on the fly with a chain of thought for each answer token;
half the batches are open text. `README.md` describes it, `docs/PROJECT.md` has the layout and the
invariants.

Where to look:

| What | Where |
| --- | --- |
| Task generators, their chains of thought | `slm/tasks.py` (`TASKS` near line 2278: name, generator, weight in the test sets; `TRAIN` near 2309: the weights training draws by where they differ) |
| How questions are worded; wordings never trained | `slm/tasks.py`: `WORDED` (line 88), `UNSEEN` (line 158), `STYLE`, `ask` |
| Words never drawn in training | `slm/tasks.py`: `held` (line 337); `runs/diag/held_words.py` |
| Open text as turns | `slm/stories.py` (stories asked for; dialogue lines answering each other; instructions and their replies) |
| The open text itself | `data/mix/mix1-train.txt` (653 MB; 700,180 texts: TinyStories 43%, SimpleStories 21%, TinyDialogues 16%, TinyHelen 11%, Tatoeba 9%), `data/mix/mix1.manifest.json`, built by `runs/colab/mix_text.py` |
| Batches, the two stages, the adapted mix | `slm/data.py`, `train.py` (`--reach`, `--reach-from`, `--no-adapt`, `--explore`) |
| The newest results | `runs/colab/exp-mxs-nq-g0/` (the base) and `runs/colab/exp-mxb-d1-g0/` (the base with dialogues and instructions as turns, which is the tree now): `eval-code-rec1.txt`, `eval-code-var2.txt` (two test sets, by task), `unseen2.txt` (the same problems asked four ways), `reach.txt` (by length of chain) |
| Every earlier test | `docs/RESULTS.md`: "The data of 18 November" (line 1425), "A wording that training never shows" (1139), "Chains of thought for `sort`" (1702), "Complex logic" (1791), the open text sources (near 1669), "Dialogues and instructions as turns" (2032) |
| Earlier reviews | `docs/reviews/2026-11-17-data-generators-opus.md` (every generator), `docs/reviews/2026-11-18-model-performance-gemini-neon.md` and `-opus.md` (the model's cost; data items I1-I6 in the first) |
| Decisions and open problems | `tools/pm.sh grep PATTERN -k decision,rule`, `tools/pm.sh show N233` (the backlog), `tools/pm.sh show N234` (the newest run) |

## Where the model stands (short test schedule: 12,000 + 2,000 steps from scratch, one run each)

- Turns fully right, the model driving the harness: 94.9% and 95.4% on the two test sets
  (`exp-mxb-d1-g0`).
- Tasks under 92% on the older test set: sort 26, str 79, bool 80, sub 84, passage 86, arith 87,
  fileq 87, xform 89, order 90, solve 91, deref_multi 91. On the newer one: sort 40, sub 78, str 78,
  order 82, passage 86, fileq 88, deref_multi 89, bool 89, concat 90, arith 90, xform 90, add 90.
- The same problems in wordings never trained: 87.2% and 77.7% (trained wordings 96.8% and 97.0%).
  Still unanswered: "what comes out of {}?" for "what is {}?" (1.6%), the second unseen wording of
  "where is the {}?" (12.5%) and of "what gives {}?" (3.0%).
- With the model's own files kept through a conversation ("cl, files kept"): 50-69% by task at this
  length of training (93% for a model of 70,000 steps).
- Chains of 16 and more steps: 75% (20 turns); 8-15 steps: 97-98%.
- Open text: 0.744 bits a character on held-out stories.
- Two runs of one recipe with different seeds differ by about 2 points overall and by 10 or more on a
  single small task (sort, sub, order move that much between runs). A claim about one task needs
  more than one run's difference.

## What is settled (propose inside it, or say plainly that an item needs the user's decision)

- About 1M base weights; knowledge of the world goes into memory sets the model loads, not into the
  base weights; the model is trained from scratch, so nothing that only helps a fine-tune.
- No standing boosts of single tasks. A change of the mix is a change of the task weights, proposed
  as a table (task, weight now, weight proposed, why): the user decides weights.
- What the test sets hold is the user's decision. A new task may be proposed with its test.
- A chain of thought in the data is a reference: a model that answers right with a shorter chain is
  allowed to. Story text has no chain of thought and its tokens stop the loop early.
- Spelling and typo noise are deferred by the user: do not propose them now.
- Open text sources that fit: TinyStories, SimpleStories, TinyDialogues, TinyHelen, Tatoeba.
  CHILDES was looked at and does not fit. Other sources with a free licence may be proposed.
- Already in the tree, so not to be proposed again: the chains of 18 November (sums and differences a
  column a pass, comparisons as the sign of a difference), `bool_var`, `every`, `either`, wording
  variety with held-out wordings, one word in eight held out, dialogues and instructions as turns.
  The eight chain layouts tried for `sort` and why none was adopted are in `docs/RESULTS.md`.

## What we can test

One data change is one run of the short schedule: about 70 to 90 minutes on one RTX 4080 at home, one
run at a time, so four or five runs in a night. A change must therefore be testable alone, on the
schedule above, and judged by a measurement that exists (`evaluate.py`'s tables, `runs/diag/unseen.py`,
`runs/diag/reach.py`, `runs/diag/held_words.py`, bits a character on stories) or by a probe you
specify exactly.

## The form of the answer

1. **The five changes to run first**, in order, each independent of the others. For each:
   - a short name and one sentence of what changes;
   - the change exactly: file and function, and two or three example conversations in the wire format
     the generator prints, with their chains of thought;
   - the evidence: `file:line`, a number from the result files, or a probe you ran (say how);
   - what should move, by how much, on which measurement; and what it could cost elsewhere;
   - its share of the training stream, and whether it needs a decision of the user's (a weight, the
     test sets): yes or no.
2. **Further changes**, ranked, in the same form but shorter.
3. **Changes to how data is ordered or mixed** (the stages, the adapted mix, the share of open text,
   the lengths of conversations), if you find any worth a run.
4. **What you looked at and found sound**, in a line each, so that it is not looked at again.
5. **What you could not judge** without a training run or a measurement we do not have, and the
   measurement you would make first.

Be concrete and brief. A change we cannot write from your description is not useful to us; neither is
one that repeats what the earlier reviews proposed and the records show was adopted or disproved.
