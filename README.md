# slm

A language model with about 1M base weights that takes text prompts, reasons, and reads and writes
text files through a harness it is trained inside of. It is an experiment in four ideas:

- **Looped thinking.** The same two transformer blocks are applied to each token up to eight times.
  After each pass a learned halt gate decides whether that token is done, so the model spends
  depth only where it needs it. This is the latent "thought chain", and the gate is its stop
  signal. Training can say what each pass should have worked out (a chain of thought), which
  is what makes reasoning over several steps learnable. A pass can say a step of up to two
  tokens, or point at a stretch of the prompt of any length, and the next pass reads it back.
- **Memory as weight offsets.** Attention only sees the last 128-256 tokens. Older context survives
  in an overlay `dM`, which the model writes itself as the conversation proceeds and which can be
  saved, loaded, or reset per conversation. (In the models before 18 November it is added to a
  trained memory matrix `M`; a new model has the overlay alone.)
- **Knowledge as loadable memory sets.** Facts about the world are not in the weights. A fact sheet
  is turned into an overlay once, stored by name, and the model asks the harness for it with a
  `<load>` call when a question needs it.
- **Vocabulary as memory.** Common words are single tokens whose vectors sit in a table saved
  apart from the model. The base weights hold only the projection that reads the table. A word's
  row is a learned idea and a name tag made from its spelling, so a word never trained can borrow
  another's idea and still be written by its own name.

Only the base weights count toward the budget, and 1M is a target to stay close to, not a cap.
`train.py` builds 1,400,104, the user's design of 20 November (`docs/designs/2026-11-20-design-192.md`):
192 wide; two blocks before the loop (six query heads over two heads of keys and values, 32 wide,
MLPs of 384), two looped blocks (MLPs of 512) and one block after the loop (two query heads over one,
MLP 384) that every token's final state goes through to the head; squared ReLUs; word tokens read
through a projection of their own, eight passes, thoughts that are read back, a pointer whose keys
hold what follows a place and which has a place for "nowhere", a 160-wide memory query with no
trained memory matrix beside the overlay, byte vectors as wide as the words' (80), attention that
scores normed queries and keys, one pass for a token whose next token is given (the prompt, a
tool's result), and at a later pass a read of the memory only where a gate of the token's own
opens. Overlays,
memory sets and the vocabulary table (8,192 words x 48 learned numbers; the 32 of a word's name
tag are made from its spelling) are memory. How the count got here is in `docs/RESULTS.md`,
"Base weights over time".

## Layout

| File | What it holds |
| --- | --- |
| `slm/tok.py` | Bytes, 15 protocol tokens, and `Vocab`: word tokens on top of them |
| `slm/words.txt` | The word list: the task grammar plus the most common TinyStories words |
| `slm/pools.txt` | The long lists the tasks take names and things from: 185 names and 844 things of the story corpus |
| `slm/harness.py` | The file tools, memory sets, the tool-call parser, and the loop that drives the model |
| `slm/tasks.py` | Training data: generators for logic, tool use, memory, and lookup tasks |
| `slm/stories.py` | Training data: stories from a text corpus, wrapped as conversation turns |
| `slm/data.py` | Streams generated conversations into training; builds fixed evaluation sets |
| `slm/model.py` | The model: prelude blocks, looped core, halt gate, the block after the loop, vocabulary table |
| `slm/objectives.py` | The training objective: what each pass is held to and how the loss scores it (`SLM.loss` is its entry point) |
| `slm/memory.py` | The overlay memory (`Overlay`: addressing, recall, consolidation) and the memory sets as training loads them |
| `slm/layers.py` | What the model and its memory are built of: `RMSNorm`, `wide`, the rotary phases, the transformer block |
| `slm/head.py` | The loss head of training: every scored row against the word table, a block of rows at a time |
| `slm/swap.py` | Swap training: words of a batch stand in the table as fresh words, their own rows as decoys |
| `slm/cache.py` | The window of `SLM.step`: which token stands in which slot of the cached keys and values, and the slide at a chunk's end |
| `train.py`, `evaluate.py`, `chat.py` | Training, scoring, and an interactive session |
| `probe.py` | How many facts one overlay holds, and how many loaded sets coexist |
| `hops.py` | Whether the loop earns its passes: accuracy by number of reasoning steps, pass by pass |
| `tell.py` | Prints stories a trained model tells, sampled at a temperature |
| `make_words.py`, `make_pools.py` | Rebuild `slm/words.txt` and `slm/pools.txt` |

## Wire format

Every `<...>` is one token outside the byte range, so text never needs escaping and the model
cannot forge a tool result by typing.

    <user>PROMPT<asst> { <op>ARG[<sep>CONTENT]<end> <res|err>TEXT<end> }* ANSWER<eot>

Tools: `<read>PATH`, `<write>PATH<sep>TEXT`, `<append>PATH<sep>TEXT` (adds a line), `<ls>`, and
`<load>NAME` (adds a memory set to the conversation's overlay). The harness runs each call and
writes the result back into the stream. Training traces are recorded through the same functions,
so the model never sees tool behaviour that differs from what it meets at inference.

Text between protocol tokens is words where it can be and bytes everywhere else. A word on the
list is one token; it also stands for the space before it when it follows a letter, a digit or
closing punctuation, and `<cap>` in front capitalises it. File names, numbers, punctuation and
unlisted words are spelled in bytes, so any text still round-trips exactly. `The cat sat.` is
`<cap> the cat sat .`: five tokens. A model trained without a word list reads bytes only.

## How the loop works

Two prelude blocks run once per token (one, in the models before 18 November). Then the two looped blocks run, the token reads the memory,
and the halt gate outputs a stop probability. Above the threshold (`--thr`, default 0.5) the token
freezes and later passes of other tokens see its frozen state; otherwise it goes round again, up
to eight passes (`max_loops`). A learned per-pass embedding tells the shared blocks which pass they are in.

A new model has a cap of 100 passes above those eight (`Config.cap`; `train.py --cap 0` for
none): a backstop for a loop that does not stop itself, not a number of passes anything is
meant to take. The
passes after the eighth share the eighth's embedding, so they add no weights, and they are
run only for the tokens whose own gate asks for them and whose last pass said a thought to
read back (`SLM.onward`, `SLM.beyond`): a chain of thought of twenty steps is one token's
twenty passes, not twenty passes over the conversation. See "A cap of 100 passes" under
"Where it stands".

Training supervises the prediction at every pass a token runs, so stopping early is always safe.
The gate learns from positions that are forced to run every pass: it is trained to stop at a pass
unless the final pass would have beaten it by more than 0.1 nats. Training starts with every token
running every pass and phases in gate-following sequences later (see `train.py`).

Reasoning that takes several steps is taught a step at a time. A task can give its answer a
chain of thought: what the loop passes before the answer should say, a step each. For
`if a then b. if b then c. a is true. is c true?` the chain is `b`, `c`, and then the answer
`yes`; for `x=5. y=x. y?` it is `x`, then `5`. Pass r is scored against the chain's r-th step
and the passes after its end against the answer, so the gate learns to keep looping until the
chain is done. The thoughts are never part of the text.

A pass can say two tokens (`Config.slots`), so a step named by two words (`red ball`) is one
pass; a longer one, such as a string spelled in bytes, runs on into the next. The first token
is read where the answer is read. The second is read from the same state through a fixed
reshuffle of its units, so the two sit side by side in one vector, and a small gate (`says`)
tells which slots of which passes hold a thought. Two is what a loop of two blocks learns:
the first block finds the step's first token and the second the token after it. With four
slots the third and fourth stayed at chance.

The next pass reads the thought back (`Config.feed`): the tokens a pass said are embedded as
input tokens are and added to the state the next pass starts from. In training these are the
chain's own tokens; at inference they are whatever the gate and the slots say. It is a
scratchpad that takes no room in the conversation.

A pass can also point (`Config.point`). Where a step stands in the prompt, the pass names the
first and the last token of it: two small projections of its state are scored against a key of
every position in the attention window, and a third output of the `says` gate tells whether the
pass points at all. The next pass reads back the states the prelude left at those two tokens,
and what stands between them is in the window for it to read. So a step is one pass whatever
its length: the pass still says the step's first two tokens, and the place tells apart two
names that start alike. A pointer reaches what attention reaches, the current chunk and the
one before; a thought that stands nowhere in the prompt (a sum, a carry) still has to be said,
two tokens a pass. Chains through names of several tokens point; the other tasks' thoughts
are said as before. `chat.py` prints the stretch a pass pointed at as its thought.

A chain can have at most `max_loops - 1` passes, seven with eight, so the tasks only ask
questions whose chain fits: seven links, whatever the names' length where the chain points.
Trained on answers alone, the model never learned to follow links; it guessed from the two
ends of the question.

## How the memory works

Each token issues a query `q` and reads `(M + dM) q` at the end of every loop pass (a model
built from 18 November has no trained `M`, `Config.no_m`: it reads what the conversation wrote
and nothing else, and where nothing was written, nothing). When a
128-token chunk fills, every token in it is written into `dM`: the key is the query of the token
before it, the value is a projection of the token itself, so a later position in a similar context
retrieves what came next last time. The write is a delta-rule step (it stores the error, so a new
value for an old key replaces it) scaled by a learned gate. A token's write is fixed by its first
loop pass, before it has read the memory.

From its second stage on a model also reads its own chunk as it goes (`Config.near`,
`Overlay.inside`; `train.reads_inside`): on every pass a token is given what the overlay would
return if its chunk had ended just before it, that is, the writes of the tokens before it in
the chunk. Without that, a fact told and asked for inside one chunk was not in the memory yet.
It has no weights, reads nothing from a later token, and is the same over a whole conversation
and a token a call. See "A token reads what its own chunk has written" and "When the read comes
in matters" below.

`dM` is state, not parameters, like the KV cache. With `--expand`, keys are spread over a much
larger space by a fixed random projection that keeps only the 32 strongest units, which lets one
overlay hold more associations without adding a single parameter. Such keys are sparse, so a read
is a weighted lookup of 32 rows of `dM` and a write adds to 32 rows.

## Memory sets

A fact sheet is a short text file in the fact grammar, one fact per line, all about one headword:

    sun color is yellow
    sun kind is star

`ingest` runs a blank model over the sheet and keeps the overlay it writes; that overlay is the
memory set, stored under the headword. Overlays add, so loading a set is one addition to the live
overlay. The model is trained on random libraries: when asked `what is sun color?` and nothing
comes back from memory, it calls `<load>sun`, then answers, or says `unknown` if there is no such
set or the set lacks the fact. Because the training facts are random, what it learns is the
procedure; any sheet in the grammar then works without retraining. A set belongs to the model and
vocabulary that wrote it.

A set is not text. It is a matrix the size of the overlay (4,096 x 64 numbers, about 1 MB), and
the model computes it itself: one pass of the prelude and the first loop pass over the sheet gives
each token a key, a value and a write gate, and the delta rule folds them into a blank matrix,
128 tokens at a time. The harness only asks for it, stores it, and adds it on `<load>`. On disk a
set keeps only the rows it uses, at 4 bits a number (32 KB for a two-fact sheet, 128 KB at most);
rounding that hard costs no recall. A sheet
can be any length, but the matrix cannot grow, so a set holds about as many stored tokens as it
has key rows. `ingest` repeats the write eight times over the sheet (`sweeps`); each repeat
corrects what the last left wrong, which about doubles what a set holds at no extra model pass.
`probe.py` measures the capacity; `train.py --write-cost` charges the model for every write, so
that it stores what later turns need and skips the filler.

## Vocabulary

`model.pt` holds the base weights. `vocab.pt`, next to it, holds the word list and each word's
idea, 48 learned numbers; `load` reads both. A word's row in the table is its idea followed by its
name tag: 32 numbers made from its spelling by a hash (`slm.model.hash_id`), never saved, of a
fixed length (`Config.id_scale`, 1.0). The same projection turns a row into the word's input
embedding and scores it as an output, so the table is the only place a word's meaning is stored.

Why a tag: two words with one idea are still two words. In training up to 64 words a batch that
the conversation shows before it asks for them stand in the table as fresh words, with their
original's idea and a fresh tag (`slm/swap.py`; the original stays as a decoy), so the model learns
to read and write whatever row stands in the table. From scratch on the mixed text, a word never
trained and given a known word's idea is written exactly 89.6% of the time (the table of before:
12.5%; the model's own words 88.5%), at a cost of 0.2 to 0.6 points on the newer test set over
three runs and of 0.008 bits a character on stories (`docs/RESULTS.md`, "The split table ...").
`train.py --id-dim 0` builds the table of before: one learned vector of 64 a word, and no swapping.

Words are atoms to the model: it is not trained to spell them (a known gap). Tasks that work on letters
(reverse, upper, length, join) are trained on strings that are not on the word list.

Scoring pushes words that can stand in the same places (two names, two colours) towards each
other, which makes them hard to tell apart when the model has to find one of them again in its
context. A new model has a second projection, used only to read words (`Config.in_proj`,
13,440 more base weights for rows of 80); the table itself stays one row per word.

## Use

    source .venv/bin/activate
    python -m pytest                      # includes: parallel training == token-by-token inference
    python -m slm.tasks --n 2 --words slm/words.txt   # print two training conversations
    python -m slm.tasks --n 1000 --dump data/sample.jsonl
    python train.py --out runs/v23                                  # a new model: the whole recipe, no options
    python train.py --out runs/x --resume runs/v23/model.pt --steps 2000   # a fine-tune: the second stage
    python evaluate.py runs/v4/model.pt   # per-task scores; gate, overlay and loop ablations
    python probe.py runs/v4/model.pt      # memory capacity
    python hops.py runs/v4/model.pt       # chain questions by number of steps, after each loop pass
    python tell.py runs/v8/model.pt       # sample stories (after story training)
    python chat.py runs/v4/model.pt --dir sandbox

Task data is generated on the fly and never stored; `--dump` writes a sample to look at. Stories
come from a text file of stories separated by `<|endoftext|>` lines (TinyStories).

**The base run.** `train.py` with no options trains a new model of 1,400,104 base weights
(`train.BASE`, the split table `train.TABLE`, swap training) on the 8,192-word list
(`slm/words.txt`) and the stories in `data/tinystories/`:
26,000 steps of 24,576 tokens, in 16-bit, one loop pass compiled, in two stages under a cap of
100 passes (D164). Muon trains the blocks', the memory's and the pointer's matrices (`train.MUON`), AdamW
the rest; the learning rate is 2e-3 after a warm-up of 500 steps, flat to step 22,000, then falls in a line to
0.05 of it (1e-4) at step 26,000 (`train.wsd`). Until step 14,000 the chains of thought have up to 7 steps, on which
the loop is learned, and the rows that obey the stop gate come in from 40% to 70% of those steps (`train.curriculum`);
then chains of up to 24, and a token also reads what its own chunk has written. A run can be stopped at any step
(`--stop-at`) and carried on (`--resume RUN/model.pt --start-step N`, with the `optim.pt` beside it): it gets the
batches, task mix, optimizer and random draws of the run that did not stop (equal to the bit on the CPU); where `--adapt-by`, the
tasks or `--boost` differ, the task mix is worked out anew from the checkpoint before the first step. Tasks are drawn
by their training weights (`slm.tasks.TRAIN`, no boosts) and the mix is adapted after every
evaluation. A checkpoint from before a change of the model runs as it was.

The runs from 21 November (`runs/diag/v2-run.sh`, on a mixed text): the schedule in four parts, each carried on from
the one before, whose checkpoints are the branch points: 14,000 steps (the first stage), to 16,000, to 22,000 (with
`--adapt-by answers`), and the fall to 26,000, all with `--words` the 8,192-word list and
`--stories data/mix/mix1-train.txt`. The short test schedule before (the tests of 18-20 November):
`--steps 36000 --stop-at 12000`, then `--resume RUN/model.pt --steps 2000`. On that
text, dialogues and instructions are given as the turns they are, and pages, lessons and loose lines are
asked for as that (`slm.stories.PARTS`). Branch `v2/mix` (D167, under test): each source is drawn by its share of
the tokens (`slm.stories.SHARES`), `data/mix/mix2-train.txt` marks its turns (`<|reply|>`, `<|user|>`) and adds
FairytaleQA, `data/mix/mix3-train.txt` adds e-SNLI, QASC, SocialIQA, wiki articles, Cosmopedia and TinyStories-Instruct
(Tatoeba out), `data/mix/mix4-train.txt` the same and SQuAD v2 and BoolQ, gated with the 16,384-entry list whose
regular endings are tokens of their own (`slm.tok.ENDINGS`, `runs/diag/words/16384-endings.txt`), and every evaluation scores each source's held-out text (`--held`, the `-held.json` beside the corpus).

`train.py --gpu-gb` (default 11) caps the GPU memory a run may hold: a run that grows past the
card's own memory slows more than tenfold instead of failing.

Other `train.py` options (`train.py --help` has all of them with their defaults):

| Option | What it does |
| --- | --- |
| `--start-step N`, `--stop-at N` | Carry a stopped run on from step N as the run that did not stop (its batches, mix, optimizer, random draws); stop at step N on the schedule of the full `--steps` |
| `--second-at N`, `--fall N`, `--floor F` | The second stage after step N (default 14,000 of 26,000); the rate's fall over the last N steps (4,000), down to F of it (0.05) |
| `--cap 100` | The most passes a token can take, a backstop (0 = eight and no more) |
| `--reach 24`, `--reach-from 0.54` | The second stage: chains of up to this many steps (0 = one stage), from that share of the steps on (7/13; `--second-at` gives the step) |
| `--near`, `--no-near` | The read inside a chunk comes in with the second stage unless `--no-near` |
| `--explore story=0` | The share of its forced passes a task keeps (stories keep none: a story token runs only the passes its gate lets it) |
| `--halt-regret 4` | How much more a stop that costs counts in the stop gate's loss |
| `--calm-cost 0.02` | The stop gate learns on story tokens from the passes it let them run: going on was right if it bought more than 0.1 nats and this many for each further pass. Nothing is forced, and the term's gradient stays out of the layers. 0 = the gate learns nothing from stories |
| `--read-cost 1e-3` | What a read of the memory at a pass after the first costs in the loss, times its probability (a new model reads there only where its gate opens) |
| `--no-thin-mlp`, `--no-thin-fed`, `--no-thin-once`, `--alone-fed` | In a batch of tasks the passes after the first work out the memory's key code and the MLPs for the running tokens alone (the same numbers to rounding) |
| `--slot-weight`, `--point-weight` | How many times a thought's second token, and the place a pass points at, count in the loss |
| `--boost if=12` | A test, not the recipe: more or less of a task than its training weight |
| `--no-adapt` | Do not shift the task mix towards the tasks the model gets wrong |
| `--lr 2e-3`, `--warmup`, `--no-carry-optim` | The learning rate, and its warm-up (500 steps; none in a second stage, which carries the first stage's optimizer; 100 where it starts a fresh one) |
| `--head 32`, `--kv-heads 2`, `--mlp 384`, `--point 32`, `--no-feed` | A new model's shape: head width, heads of keys and values shared by the query heads, the MLP width of the blocks before the loop, pointer width, no thoughts read back |
| `--compile whole`, `--no-compile` | One loop pass is compiled unless `--no-compile`; `whole` compiles the whole forward (ten minutes at every start) |
| `--no-compile-rows`, `--no-compile-prelude`, `--compile-graphs` | On a GPU the pass of tokens run by themselves and the blocks before the loop are compiled for training too (the same numbers to rounding; one to three minutes at a code version's first start); `--compile-graphs` replays the pass over every token as CUDA graphs (its check passed on Colab's card on 20 November; not yet timed) |
| `--compile-workers 8` | Processes that compile the kernels at a start (default 1, the home machine's limit). On a machine with memory to spare 8 take about a quarter off a cold start; a warm compile cache takes off far more (`TORCHINDUCTOR_CACHE_DIR`, on disk at home: `build/inductor-cache`) |
| `--no-bf16` | 32-bit forward and backward on a GPU |
| `--write-cost` | A charge for what the model writes to the overlay (tested, not adopted) |

`chat.py` acts on real files in `--dir` (a flat directory; `--dir .` for the current one) and
overwrites without asking. Under an answer it prints the chain of thought the model said on the
way (`thought: moon | cup`), a step for each pass. `--thr` sets how readily tokens stop looping; higher thinks longer.
`/ingest NAME FILE` turns a fact sheet in `--dir` into a memory set kept in `--sets`. `/temp 0.7`
switches from always taking the likeliest token to sampling, which suits stories and hurts exact
work such as tool calls.

Prompts must look like the training data. At this size the model learns the task grammar it was
shown; it does not understand free-form English.

## Where it stands

The base model is the one `train.py` builds, the user's design of 20 November; its first run is
`exp-mxc-nd1` (`tools/pm.sh show E075`). The base of 19 November answered 96.6% and 96.3% of the
turns of the two test sets on the short test schedule (`exp-mxh-dh-g0`).

Results are not kept in this file:

- `docs/RESULTS.md`: every test and its numbers, in the order they were made. Sections cited as
  `README, "..."` in code comments, tests and records written before 19 November 2026 are there
  under the same titles. It is long: search it (`rg -n NAME docs/RESULTS.md`) and read the part.
- `tools/pm.sh resume`: what is in force and in flight. `tools/pm.sh grep` and `show`: the
  decisions, a note for every run, the backlog of open problems.
- `docs/reviews/`: outside reviews. `runs/diag/`: the frozen code copies the tests ran from and
  their check scripts.

## Setup

`.venv` borrows PyTorch from another project through
`.venv/lib/python3.10/site-packages/borrowed_torch.pth`. To make it standalone, delete that file
and run `.venv/bin/pip install torch numpy`.
