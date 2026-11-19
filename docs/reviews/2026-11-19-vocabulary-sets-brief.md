# Brief: vocabulary as swappable sets (19 November 2026)

You are asked for one review, read-only, of one question about this project.

## The question

How should this project organise vocabulary so that the model can read and write words it was never
specifically trained on (the user's examples: "exceptional", "incorporate"), with the words kept
outside the base weights in sets that the harness stores, indexes, and swaps in and out as needed?

The user, 19 November, verbatim: "maybe I'm getting ahead of myself and the model needs its own
tooling improved first. We need a good way for it to store these greater vocabulary items, access them
quickly and easily, and have them indexed. Most of this work is in the harness, some is not. Call up
Gemini to get its ideas on how to organize this information and have a model that can use words like
"exceptional" and "incorporate" without specifically learning them. This is why I built the set idea,
my hope is sets of vocabulary can be swapped in and out as needed and the model only needs the idea of
the words, not the actual words."

So two things are asked, and both matter:

1. **Organisation** (mostly harness): how vocabulary items are stored on disk, indexed, found quickly
   by spelling and by vector, grouped into sets, loaded into and dropped from a conversation, and how
   the tokenizer and the output layer work with a vocabulary that changes during use.
2. **The model** (the part that is not harness): what the base weights have to learn, and from what
   training data, so that a word whose vector arrives in a set is usable at once: read in a prompt,
   reasoned with, and written as an answer or a thought, exactly and not as a near word.

## Rules for this review

- Read only. Do not create, edit or delete any file; do not run `git` commands that change anything;
  do not call `tools/pm.sh add`, `set`, `log` or `backup` (`show`, `grep`, `ls` and `resume` only read).
- No training and no GPU. The machine is shared and a training of ours is running: any probe you run is
  on the CPU (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .venv/bin/python ...`), without gradients, a few
  conversations at a time, under 2 GB of memory.
- Stay inside this folder. Send nothing from it anywhere. Looking up a public paper or dataset page is
  fine.
- `docs/RESULTS.md` is 190 KB: search it (`rg -n NAME docs/RESULTS.md`) and read the part.
- Answer with one Markdown text on standard output, in the form given at the end.

## The project in short

A language model of about 1M base weights (1,004,127 now; a target to stay close to, not a cap; ONLY
base weights count) that takes text prompts, thinks in a loop of up to eight passes a token with a
learned stop (more passes for long chains), says a short thought at each pass that the next pass reads
back, can point at a place in the prompt, keeps older context as weight offsets (an overlay), and reads
and writes files through a harness. Trained from scratch; simple English first. Tasks are generated on
the fly with a chain of thought for each answer token; half the batches are open text. `README.md`
describes it; `docs/PROJECT.md` has the layout and the invariants.

What exists today that this question builds on:

| What | Where |
| --- | --- |
| Words as tokens: a word on the list is one token, `<cap>` capitalises it, anything else is spelled in bytes | `slm/tok.py` (`Vocab.enc`, `Vocab.dec`); README "Text between protocol tokens ..." |
| The vocabulary table: one 64-number vector a word, saved apart from the model in `vocab.pt`; ONE projection in the base weights turns a vector into the input embedding and scores it as an output, so the table is the only place a word's meaning is stored; the table is memory, not base weights | `slm/model.py`: `Config.dw`, `SLM.word`, `SLM.table`, `save` / `load`; README "Vocabulary" |
| Adding words to a trained model: a new word starts as the mean vector of the rarest 512 words plus noise; then training moves it | `slm/model.py` `grow`; `train.py --grow` |
| Letters inside a word's vector (tried, not adopted) | `train.py --spell`; `rg -n "spell" docs/RESULTS.md` |
| Memory sets: a fact sheet ("sun color is yellow") is run through the model once, the overlay it writes (4,096 x 64 numbers) is stored under the headword, and the model asks for it with a `<load>NAME` call; it was trained on RANDOM libraries, so it learned the procedure and any sheet works without retraining | `slm/harness.py` (`ingest`, `SetDir`, `load_set`, `pack_set`); README "Memory sets"; `chat.py --sets`, `/ingest` |
| The harness loop, tool calls, files | `slm/harness.py` (`Stream`, `run`, `Session`, `execute`) |
| The word lists | `slm/words.txt` (8,192, in order of frequency), `runs/diag/code-next2/slm/words.txt` (the 4,096 the current models train with), `make_words.py` |
| The newest model and its code | `runs/exp-mxh-dn-g0/model.pt` with `vocab.pt`; code `runs/diag/code-nh` (= the tree) |

## What today's measurements say (19 November; `tools/pm.sh show N253`, `N259`, `N261`)

- **Reading is not writing.** Until today one word in eight was never drawn by a task in training (it
  stood in stories only). Asked with such words, the model answered yes / no questions as with any other
  word (rules transfer: 97-100%), but where the answer WAS the word it wrote a trained word near in
  meaning: "under the stair" -> "under the triangle", "Drums" -> "music", "slip" -> "fall", "bounced"
  -> "bounce" (96 of 101 such misses). The pointer hands the next pass the STATE of the place it points
  at; the word is then said through the ordinary output layer. There is no path that copies a token.
  Once tasks drew every word, the gap closed (87% -> 96%). So today a word is usable only after tasks
  have had the model write it some dozens of times.
- **Words outside the list are expensive and derail it.** On outside benchmarks 3-19% of a prompt's
  words were not on the 4,096-word list ("sandra", "journeyed", "travelled", "visits", "contains",
  "agent") and were spelled letter by letter; the model then mostly fell into story voice. (The user
  does not want these benchmarks trained on: they are tests only.)
- **The table is small and trained end to end.** 4,096 x 64 numbers, every vector learned by gradient
  from the tasks and the stories. Nothing today gives a vector to a word the training text does not
  hold.

## What is settled (propose inside it, or say plainly that an item needs the user's decision)

- About 1M base weights; knowledge of the world goes into memory the model loads, not into the base
  weights. The table and the sets may be as large as is useful: they are memory.
- Trained from scratch. If an idea needs anything made by another model (word vectors, definitions,
  a dictionary written by a large model), say so in its first line: that is the user's decision. An
  open, human-made resource (a dictionary, a word list with parts of speech) is fine to propose.
- Text only. One training at a time on one RTX 4080; a test is one run of 12,000 + 2,000 steps (about
  50 minutes), so an idea must be testable alone on that schedule, judged by a measurement that exists
  or a probe you specify exactly.
- Nothing is held out of grammar and words in training any more; number pairs still are.
- Spelling noise and typos are deferred by the user.

## The form of the answer

1. **The design you recommend, end to end, in one page**: where a word lives on disk, how a set of
   words is described and indexed, what happens when a prompt holds a word that is not active, how a
   set is swapped in and out during a conversation, how the model reads such a word, how it writes
   one, and what the base weights must have learned for that to work. Say what "the idea of a word"
   is in your design: what the model is given for a word it has never seen in training.
2. **Where the vector of a new word comes from**, for each source you consider (for example: composed
   by the model itself from a definition written in words it knows, as `ingest` composes a fact sheet;
   from its letters or parts; from a few example sentences; from an outside resource): what it costs,
   what it needs, how good you expect it to be, and how to measure it here.
3. **The harness work**, as a list of concrete changes: file and function, the on-disk format, the
   index (by spelling, by vector, by set), the calls or automatic steps the loop gains (is a
   vocabulary set loaded by the model with a call, by the harness when the tokenizer meets an unknown
   word, or both?), and how an output over a changing vocabulary is scored and decoded quickly.
4. **The model and training work**, as a list of concrete changes: what in `slm/model.py` changes (for
   example a path that copies the token a pass points at; scoring outputs against the active table
   only), with the base weights each costs; and what training data teaches the PROCEDURE instead of
   the words (the memory sets learned theirs from random libraries: what is the equivalent for
   vocabulary?). Two or three example training conversations in the wire format the generators print
   (`python -m slm.tasks --n 3 --words slm/words.txt`), with their chains of thought.
5. **The first three experiments**, in order, each one run of the short schedule: the change, the
   probe that judges it (exactly: what is asked, of which words, what counts as right), what result
   would make you drop the idea, and what it could cost elsewhere.
6. **What you looked at and found sound**, a line each; and **what you could not judge** without a
   training run, with the measurement you would make first.

Be concrete and brief. A change we cannot write from your description is not useful to us. Where you
are choosing between two designs, give the choice and the reason, not a survey.
