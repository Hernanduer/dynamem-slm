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
  in an overlay `dM` added to a trained memory matrix `M`. The model writes `dM` itself as the
  conversation proceeds, and it can be saved, loaded, or reset per conversation.
- **Knowledge as loadable memory sets.** Facts about the world are not in the weights. A fact sheet
  is turned into an overlay once, stored by name, and the model asks the harness for it with a
  `<load>` call when a question needs it.
- **Vocabulary as memory.** Common words are single tokens whose vectors sit in a table saved
  apart from the model. The base weights hold only the projection that reads the table.

Only the base weights count toward the budget, and 1M is a target to stay close to, not a cap:
`train.py` now builds 1,074,318: word tokens read through a projection of their own, eight
passes, thoughts that are read back, and a pointer whose keys hold what follows a place and
which has a place for "nowhere" (1,063,534 without those two, as `v22` is; 1,046,901 without
the pointer, as `v20` is; `runs/v5`, with narrower attention heads and four passes, has
997,171). Overlays, memory sets and the vocabulary table (8,192 words x 64 numbers) are memory.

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
| `slm/model.py` | The model: prelude block, looped core, halt gate, overlay memory, vocabulary table |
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

One prelude block runs once per token. Then the two looped blocks run, the token reads the memory,
and the halt gate outputs a stop probability. Above the threshold (`--thr`, default 0.5) the token
freezes and later passes of other tokens see its frozen state; otherwise it goes round again, up
to eight passes (`max_loops`). A learned per-pass embedding tells the shared blocks which pass they are in.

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

Each token issues a query `q` and reads `(M + dM) q` at the end of every loop pass. When a
128-token chunk fills, every token in it is written into `dM`: the key is the query of the token
before it, the value is a projection of the token itself, so a later position in a similar context
retrieves what came next last time. The write is a delta-rule step (it stores the error, so a new
value for an old key replaces it) scaled by a learned gate. A token's write is fixed by its first
loop pass, before it has read the memory.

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

`model.pt` holds the base weights. `vocab.pt`, next to it, holds the word list and one 64-number
vector per word; `load` reads both. The same projection turns a word's vector into its input
embedding and scores it as an output, so the table is the only place a word's meaning is stored.

Words are atoms to the model: it is not trained to spell them (a known gap). Tasks that work on letters
(reverse, upper, length, join) are trained on strings that are not on the word list.

Scoring pushes words that can stand in the same places (two names, two colours) towards each
other, which makes them hard to tell apart when the model has to find one of them again in its
context. A new model has a second projection, used only to read words (`Config.in_proj`,
10,752 more base weights); the table itself stays one vector per word.

## Use

    source .venv/bin/activate
    python -m pytest                      # includes: parallel training == token-by-token inference
    python -m slm.tasks --n 2 --words slm/words.txt   # print two training conversations
    python -m slm.tasks --n 1000 --dump data/sample.jsonl
    python train.py --out runs/v23                                  # a new model: the whole recipe, no options
    python train.py --out runs/x --resume runs/v23/model.pt --steps 2000 --lr 3e-4 --warmup 100   # a fine-tune
    python evaluate.py runs/v4/model.pt   # per-task scores; gate, overlay and loop ablations
    python probe.py runs/v4/model.pt      # memory capacity
    python hops.py runs/v4/model.pt       # chain questions by number of steps, after each loop pass
    python tell.py runs/v8/model.pt       # sample stories (after story training)
    python chat.py runs/v4/model.pt --dir sandbox

Task data is generated on the fly and never stored; `--dump` writes a sample to look at. Stories
come from a text file of stories separated by `<|endoftext|>` lines (TinyStories).

**The base run (from 17 November).** `train.py` with no options trains the candidate described
under "What v22 cannot do yet, and why": a new model of 1,074,318 base weights on the
8,192-word list (`slm/words.txt`) and the stories in `data/tinystories/`, 36,000 steps of
24,576 tokens, in 16-bit, the mix adapted after every evaluation on top of the standing
boosts for the chains (`slm.tasks.BOOST`), `--halt-regret 4`, `--slot-weight 8`,
`--point-weight 8`. What used to be switched on is now what the code does: a step of a chain
counts as a token in the loss; `chain_and`, `gives` and `with` point at their next step or
their answer; `exists` thinks in two lookups; the pointer's keys hold what follows a place
and it has a place for "nowhere". The options that were tried that night and not adopted are
not in the code (`runs/diag/code-*` keeps the folders the tests ran from). The tree gives the
same conversations, the same training batches and the same loss, to the last digit, as the
folder the candidate was trained from (`runs/diag/code-point6-find` with its options). The
candidate's own runs used the 4,096-word list: `--words runs/diag/code-next2/slm/words.txt`.

`train.py --gpu-gb` (default 11) caps the GPU memory a run may hold. Batches differ a lot in
shape, and a run that grows past the card's own memory slows more than tenfold instead of failing.
At eight passes a step of 24,576 tokens peaks at 6.2 GB, measured on an RTX 4080.

Other `train.py` options:

| Option | What it does |
| --- | --- |
| `--head 32` | Width of one attention head (default 32; six heads make attention 192 wide on a 168-wide residual). `runs/v5` used 28 |
| `--no-bf16` | On a GPU the forward and backward pass run in 16-bit unless this says not to. Weights and the optimizer stay 32-bit. The fast attention kernel needs a head width divisible by 8 |
| `--boost chain=24` | Trains on more of one task than the standard mix (weight 24 where chain normally has 8), on top of the standing boosts (`slm.tasks.BOOST`: `chain_multi=12 deref_multi=9 chain_and=24 gives=6 with=6`); naming one of those changes it. Evaluation keeps the standard mix |
| `--no-adapt` | Unless this says not to, a run shifts the task mix after every evaluation towards the tasks the model gets wrong: a task's weight is multiplied by its error over the mean error, between 0.3 and 5 (`--adapt-max`). Needs no hand-set boosts and scored level with them |
| `--compile whole`, `--no-compile` | On a GPU one loop pass's blocks are compiled (`torch.compile`) unless `--no-compile` says not to: about a minute of compiling the first time and 15 seconds after (PyTorch keeps the compiled graphs between runs), for about a seventh more tokens a second. The default since 16 November (evening); every run before `v22` ran uncompiled. `--compile whole` compiles the whole conversation pass instead: about 139k tokens a second where the uncompiled step ran 101k, after ten to twenty minutes of compiling at the start of every run (one compile worker; the default of one per core ran a 15 GB machine out of memory) and some 3 GB of host memory on top of the run's own. For a long pre-training run |
| `--explore story=0` | The share of its forced passes a task keeps (the default: stories keep none). A story token then runs only the passes its gate lets it, a batch of stories ends when every token has stopped, and the gate learns nothing from stories. `--explore` alone forces stories like everything else |
| `--halt-regret 4` | The stop gate's loss counts a stop that costs by 1 + this times what it costs the token loss (the nats, times the token's weight), and a position by that weight (the default, 4). With 0 every explored position counts alike, and stopping too soon and thinking too long cost the same. With 4 the gate decides as well as running every pass does, at 1.07 passes a token where it spent 1.04 (see "The stop gate stopped too soon") |
| `--kv-heads 2` | A new model with 2 heads of keys and values shared by the 6 query heads (3 works too): 129,024 base weights fewer (945,294), a tenth less memory and 7-9% more tokens a second untrained. Its effect on what the model learns is not tested. Default: a head of keys and values for every query head |
| `--lean` | Does nothing now; older run scripts pass it. The loss no longer keeps its logits (see "Speed and memory") |
| `--start-step N` | Carries a stopped run on from step N with its schedule, curriculum and optimizer state (`optim.pt`, saved beside each checkpoint) |
| `--stop-at N` | Stops at step N while keeping the schedule of the full `--steps` |
| `--slot-weight 8` | Counts the loss of a thought's second token, and of the gate that says whether there is one, this many times (default 1). Few thoughts have a second token; at 1 it was not learned in 2,000 steps, at 8 it was 100% right after 4,000 |
| `--no-feed` | A new model, or one carried on, does not read its thoughts back |
| `--point 32` | Width of the key a pass points with (default 32: 16,633 weights); 0 = passes do not point. A model carried on from before the pointer gets it new |
| `--point-weight 8` | Counts the loss of the place a pass points at, and of the gate that says it points, this many times (default 1), as `--slot-weight` does for the second token |
| `--write-cost` | Charges the model for what it writes to the overlay (tested, not adopted) |

`chat.py` acts on real files in `--dir` (a flat directory; `--dir .` for the current one) and
overwrites without asking. Under an answer it prints the chain of thought the model said on the
way (`thought: moon | cup`), a step for each pass. `--thr` sets how readily tokens stop looping; higher thinks longer.
`/ingest NAME FILE` turns a fact sheet in `--dir` into a memory set kept in `--sets`. `/temp 0.7`
switches from always taking the likeliest token to sampling, which suits stories and hurts exact
work such as tool calls.

Prompts must look like the training data. At this size the model learns the task grammar it was
shown; it does not understand free-form English.

## Where it stands (16 November 2026)

The current models were trained in stages, each carried on from the last: `v7c` (tasks only,
from scratch) -> `v8` (half the batches TinyStories) -> `v9`, `v11` (weak tasks given more
examples; questions about short passages) -> `v13`, `v15` (grown from four passes to eight),
in `runs/colab/`, -> `v16` (`runs/v16`: the passage lookups below, learned in test runs and
carried back onto the full recipe). `v17` (`runs/v17`, `sh runs/v17.sh`) is the whole recipe
from scratch in one run of 30,000 steps (two and a half hours on an RTX 4080); `v18` carries
it on for 10,000 more, and `v20` (`runs/v20`, `sh runs/v20.sh`) carries `v18` on for another
10,000 on the layout in which a pass says a whole step of a thought and the next reads it back.

Turns fully correct, with the model driving the real harness, 128 conversations of 1,024
tokens. The task generator got harder between rows, so a row compares only with the row on the
same questions. "English" is the passage tasks: a few plain sentences and a question about them.

| Model | Passes | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v11`, on its own questions | 4 | 95.9% | 86.8% | 97.9% | 99.1% | 97.0% | 0.619 |
| `v11`, on the questions of `v13` (chains up to 7 links deep) | 4 | 91.2% | 87.5% | 97.6% | 98.8% | 95.4% | |
| `v13` | 8 | 95.5% | 88.1% | 97.7% | 98.9% | 96.7% | 0.614 |
| `v15` | 8 | 96.0% | 87.8% | 98.0% | 97.8% | 96.8% | 0.604 |
| `v15`, on the questions of `v16` | 8 | 95.4% | 80.4% | 98.9% | 97.6% | 96.4% | |
| `v16` | 8 | 95.5% | 91.4% | 98.9% | 98.1% | 97.3% | 0.665 |

`v16` reads passages better and tells stories worse than `v15`: the test runs in its line were
tasks only (10,000 steps), and 5,000 steps with stories brought back part of what that cost.

**The recipe from scratch.** On the task list of 16 November (the passage questions below are
tasks of their own, which makes "English" harder than in the rows above):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v16` (staged, trained before two of the new tasks) | 96.9% | 74.8% | 98.1% | 98.8% | 93.4% | 0.665 |
| the staged line after its last test runs (`runs/exp-isit-step1000`; tasks only, so stories suffered) | 94.5% | 97.0% | 95.9% | 98.6% | 96.3% | |
| `v17`: one run from scratch, 30,000 steps | 92.4% | 93.8% | 95.6% | 95.5% | 94.7% | 0.619 |

One run from nothing gets within two points of a line that has about 80,000 steps behind it,
and that is the spread between two seeds. It is behind on single tasks by more than that:
`exists` 64% against 93%, `sum` 79% against 95%, `arith` 81% against 92%, `recall` 87% against
97%. Its training score was still rising when the run ended, so `v18` carried it on for
10,000 steps, on the task list with `deref_alike` (below):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v17` | 89.8% | 95.2% | 94.0% | 95.3% | 93.5% | 0.619 |
| **`v18`** = `v17` + 10,000 steps | 95.4% | 95.2% | 95.3% | 94.4% | **95.4%** | **0.608** |

`v18`'s tasks are within a point of the test models that were trained on tasks alone, and its
stories are level with `v15`'s (0.604). Letting it think longer buys little: with the stop
gate's threshold at 0.9 instead of 0.5 it is 95.8% right at 2.8 passes a token instead of 1.05.

**`v20`** is `v18` carried on for 10,000 steps, half the batches stories,
on the layout of "A step a pass, read back" below. Both on the questions of 16 November's
second task list, where chains through names of several tokens run past what a pass per token
could reach (`runs/v18/eval-1024-push20.txt`, `runs/v20/eval-1024.txt`):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v18` | 94.0% | 95.1% | 95.0% | 94.6% | 95.0% | 0.608 |
| **`v20`** = `v18` + 10,000 steps, two tokens a pass, read back | 97.0% | 96.5% | 95.7% | 95.2% | **96.2%** | **0.607** |

The 1.2 points overall are less than two runs of one recipe differ by. The gain that is not is
where the layout was meant to give it: `if a then b` chains through names of several tokens
84.9% -> 96.5% and variable chains through them 85.3% -> 98.5% (86 and 68 questions), and
stories did not pay for it. `v20` says 96.9% of its thought steps as the data has them (the
second token of a step 99.1%), and of the chains too long for a pass per token it answers 95.0%
("yes"), 93.3% (a "no" that looks like a "yes") and 96.7% (variables).

**`v21`.** It is `v20` carried on for 10,000 steps, half the batches stories,
on the code with the pointer ("A pass points at its step" below; 1,063,534 base weights). Both
on the questions of 16 November's third task list, which has names of up to eight tokens and
names that start alike (`runs/v20/eval-1024-push22.txt`, `runs/v21/eval-1024.txt`):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v20` | 94.9% | 95.9% | 95.3% | 96.1% | 95.6% | 0.607 |
| **`v21`** = `v20` + 10,000 steps, a pass points at its step | 96.6% | 97.9% | 96.4% | 95.0% | **96.6%** | **0.605** |

The point overall is less than two runs of one recipe differ by. The gain that is not is on
the chains `v20` had no way to do, with the model driving (`hops-point.txt` of each): `if a
then b` through a name that starts like another 53.4% -> 95.3% (234 questions) and through
names of 5-8 tokens 61.9% -> 97.6% (84); variable chains 65.4% -> 91.8% (306) and 63.6% ->
95.9% (121). `v21` points at both ends of its step 98.6% of the time with the data's thoughts
read back and 98.1% with its own. Memory is a point lower (95.0% against 96.1%, far recall
95.1% against 96.1%): inside what two runs differ by, and the thing to watch. The run took 41
minutes at 99,000 tokens a second (median lap), with the speedups of 16 November and no
`--lean`.

**`v22` is the best model now** (`runs/v22`, `sh runs/v22.sh`): `v21` carried on for 10,000
steps on the code of the evening of 16 November, of which three things matter (each has its
section below): the tasks take their words from long lists and not from a few dozen words
each, the stop gate's loss counts what a stop costs, and comparisons are asked on long orders.
Both models on the new questions, where half the questions use the long lists, with the model
driving the harness (256 conversations; `runs/v22/eval-1024.txt`, `runs/v21/eval-1024-v22.txt`):

| Model | Logic | English | Tools | Memory | All | Passes a token | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v21` | 76.5% | 75.5% | 96.6% | 94.6% | 86.6% | 1.05 | 0.605 |
| **`v22`** = `v21` + 10,000 steps | 94.6% | 94.8% | 97.2% | 96.5% | **96.0%** | 1.09 | **0.597** |

And by where the words come from (`held-words.txt` of each, 192 conversations a column):

| | each task's short list | long lists | words held out of training |
| --- | --- | --- | --- |
| `v21`, all tasks | 94.7% | 78.5% | 78.0% |
| `v22`, all tasks | 96.6% | 95.5% | 90.0% |
| `v22`: logic, English | 94.9%, 97.4% | 92.7%, 94.3% | 84.0%, 80.5% |
| `v22`: tools, memory | 97.3%, 97.0% | 96.9%, 98.3% | 96.9%, 96.0% |

`v21` had learned its tasks' word lists; `v22` answers about any word of its vocabulary nearly as
well as about the old lists, and about the words it never met in a task 90% of the time. On
the old lists it is two points up (94.7 -> 96.6%), most of it memory (93.2 -> 97.0%, `recall`
78.9 -> 91.4%), which is the gate's new loss, and `chain_and` (68.7 -> 89.1%), which `v21`
had never trained on. With its gate deciding it scores 96.1% and with every pass forced 96.3%
(`v21`: 95.7 / 96.5%). The run took 31 minutes at 140,000 tokens a second (median lap).

What it does not do: a chain of thought through held-out words breaks at about one step in
four, so a "yes" that takes five steps through such words is answered 13% of the time (98-100%
with the words training draws; the questions of `hops.py` with `slm.tasks.SPLIT = "held"`, 20
conversations). Each step has to say a word that no task ever had the model say. `order` with held-out names is at 43%, `who` at
73%. `bigger` is at 81% on its own short list, `exists` at 76%, `recall` still gains from
every pass (89.4 -> 94.2%).

**Eight passes, a pass for each token of a thought.** `v11` grown to eight passes and trained
3,000 steps on tasks (`exp-loops8`), chain questions right with the gate deciding, by number
of links:

| Links | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- |
| `if a then b` chains, `v11` (four passes) | 1.4% | 2.2% | 6.5% | 2.6% |
| `if a then b` chains, eight passes | 100% | 100% | 100% | 100% |
| variable chains (`x=5. y=x. y?`), `v11` | 12.5% | 16.7% | 12.5% | 42.9% |
| variable chains, eight passes | 96.5% | 97.0% | 100% | 100% |

With the passes forced, n links are right after n + 1 passes and not before, and decoding the
passes shows the thoughts in full: for a chain through `gold bee`, `owl`, `salt` they read
`gold`, `bee`, `owl`, `salt`, `yes`. Eight passes cost 1.5 times the training time of four
(190k tokens a second against 290k on an RTX PRO 6000); at inference the gate still spends
1.02 passes a token.

**Questions that have to be told apart (16 November).** Three kinds of passage question were
answered from something cheaper than the passage, and each was right whenever the cheap cue
could not go wrong:

| Question | What models did | Right, by number of candidates (1 / 2 / 3+) |
| --- | --- | --- |
| "Who likes eggs?", "who has the ball?" when several people like or have something | named one of them | 100 / 50 / 26% and 100 / 53 / 30% |
| "What color is the ball?" after "Tom has a red ball." (the colour stands before the thing) | named one of the colours | 100 / 86 / 50% |
| "Where is the cow?" when two places start with the same word ("in the house", "in the car") | said "in the" and went on with either | 47% (and 147 of 147 when no other place starts alike) |

What did not teach the first of them: a thought that names the thing and then the person,
more passage turns (6,000 steps with such questions at 4-5% of the turns), and a loss term
that puts the answer's attention on the thing in the passage (the attention moved, the answers
did not). A linear read-out showed the owner is written at the thing; the answer never looked
there. What did: turns. With nearly half the turns such questions the lookup was learned in
1,000 steps of 12,288 tokens, and it stayed when the ordinary mix came back. So each kind is
now a task of its own (`who`, `color`, `where`; `passage` leaves those questions to them),
and `train.py --adapt` gives a task that is wrong up to five times its weight and takes it
back as the task is learned. Two test runs of 2,000 steps, each from a model that had the
kind at the level on the left (`runs/exp-who7-step2000`, `runs/exp-apart-step2000`):

| | Before | After |
| --- | --- | --- |
| who has, 2 / 3+ candidates | 53 / 30% | 95 / 91% |
| who likes, 2 / 3+ candidates | 50 / 26% | 98 / 94% |
| who has it after "Tom gave the ball to Lily" | 76% | 97% |
| does Tom have the ball? (its thoughts now start with the thing, as "who has" does) | 78% | 97% |
| what color, after "has a", 2 / 3+ colours | 86 / 50% | 100 / 98% |
| where, another place starts alike | 41 of 87 | 87 of 87 |

`v17` learned all of them from nothing in its one run (`color` 97%, `where` 99%, `who` 90%).
The second of the two test models has the four passage tasks 97.9% right in its training
evaluation.
One kind was left: "is the ball red?" after "Tom has a red ball." with other colours about,
which still thought the colour first: a "no" was right 53-63% of the time. With the thing as
its first thought it was at 83-88% after 1,000 steps and rising (`runs/exp-isit-step1000`).

**The same failure in numbers.** A variable question ("h=51. l=56. p=h. v=p. p?") thought its
way to the variable and said the first digit; the second digit had no chain and was taken
from whichever number starts with that digit. With such a rival in the prompt (one question in
seven) the answer was right about half the time: 15 of the 16 variable questions `v16` got
wrong were that, and `v17` got 73 of 159 such questions wrong. Now every digit has the chain
as its thoughts and a task `deref_alike` asks only such questions. 2,000 steps from `v17` (`runs/exp-deref`): 73 of 159 wrong -> 1 of 159,
variable chains as a whole 93.8% -> 99.3%, with names of several tokens 91.2% -> 97.4%. The
answer costs more passes for it (2.2 a token instead of 1.6).

**A step a pass, read back (16 November).** Until now a thought took a pass for each of its
tokens, so a chain through names of several tokens ran out of passes after seven tokens. Now a
pass says a whole step of up to two tokens and the next pass reads it back (see "How the loop
works"). `v18` carried on for 4,000 steps on tasks alone, both ways, with the same task boost,
scored on the same questions (`runs/exp-ctl4`, `runs/exp-two-b`; one run each):

| | A pass per token | Two tokens a pass, read back |
| --- | --- | --- |
| `if a then b` through names of several tokens, "yes", chain fits seven tokens (441 questions) | 97.7% at 3.0 passes | 97.7% at 2.2 |
| the same, longer chains (160) | 16.9% | 95.0% |
| "no" that looks like a "yes": chain fits (499) / longer (60) | 92.4% / 78.3% | 96.6% / 91.7% |
| variables with names of several tokens: fits (1,796) / longer (183) | 98.2% at 2.8 passes / 4.4% | 98.8% at 2.1 / 98.9% |
| chains through one-token names: `if a then b` / variables | 99.3% / 98.9% | 99.0% / 98.2% |
| every task, the model driving the harness | 96.4% | 96.3% |

Inside the old layout's reach the two are level and the new one spends a quarter fewer passes;
beyond it the old layout cannot answer and the new one can. What the tests showed on the way
(`runs/exp-item`, `exp-item-nofeed`, `exp-focus`, `exp-focus2`, `exp-two`):

- **Two tokens a pass, not four.** With four slots only the first was said right (97%); the
  others stayed at 5-7%, also when such chains were most of the mix. The second went from 5%
  to 46% to 80% over 5,000 steps of that mix. A loop of two blocks fetches two tokens: one
  finds the step's first token, the other the token after it.
- **The second token needs its share of the training signal.** One thought token in six is a
  second token. At equal weight it was not learned in 2,000 steps; with its loss counted eight
  times (`--slot-weight 8`) it was 99-100% right after 4,000, on the ordinary mix.
- **So does the gate that says whether there is one.** With only the token weighted, the model
  said `hill` for `hill pen` or added a word to a one-word name: 79% of its own steps on these
  chains were right. With the gate weighted too, 95%.
- **A step said by its first token alone is worse than spelling it.** While the second slot was
  unlearned, "no" answers that look like a "yes" fell from 90.5% to 85.0%: names were told
  apart by their first word.
- **Reading back is not what gives the gain; the layout is.** At 2,000 steps the run that read
  its thoughts back was 0.5 to 1.3 points ahead of the one that did not on the four kinds of
  chain, one run each, which is inside what two runs of one recipe differ by.
- **The thoughts are the model's own at inference.** On the test conversations
  (`runs/diag/said.py`) 97.6% of the steps it says are the data's, the gate opens for 99.4% of
  them, and it says a thought where there is none 0.4 times in 1,000 tokens (never in stories:
  0 in 31,540 tokens).

**A pass points at its step (16 November, afternoon).** The user's direction: more than two
tokens a pass, by a pointer of any size. `v20` carried on for 4,000 steps on tasks alone, twice
on the same questions: pointing (`runs/exp-point`), and saying only a step's first two tokens
(`runs/exp-point-ctl`). The data now has names of up to eight tokens, and half the long ones
start as another name does for two tokens. One run each; the model driving
(`runs/diag/hops_point.py`):

| Chains through | `if a then b`: pointing / not | Variables: pointing / not |
| --- | --- | --- |
| a name that starts like another | 93.2% / 73.9% (234 questions) | 96.1% / 87.3% (306) |
| names of 1-2 tokens | 98.6% / 96.8% (505) | 97.6% / 99.0% (625) |
| names of 3-4 tokens | 99.4% / 96.1% (334) | 95.5% / 98.2% (379) |
| names of 5-8 tokens | 98.8% / 96.4% (84) | 95.0% / 98.3% (121) |

- **The pointer is learned in 4,000 steps.** With the data's thoughts read back a pass names
  both ends of its step 97.8% of the time (steps of 5-8 tokens 90.9%, 33 of them); with its own,
  93.9%.
- **What it adds is where two tokens do not tell a step apart**: 74% -> 93% and 87% -> 96% on
  chains through a name that starts like another. Two tokens nearly always identify a name
  otherwise, which is why the run that does not point reads long names as well.
- **Elsewhere the two are level as far as one run each can show.** `if a then b` is 2-3 points
  higher pointing and variables 1-3 lower; single tasks differ by 10 points or more between
  runs. Every task together: 97.1% against 96.7%.

`runs/diag/pointer/RESULTS.md` has the full numbers. `v21` (`sh runs/v21.sh`) is `v20` carried
on for 10,000 steps with stories on this code; its scores are with the models above.

**Rules with two premises (16 November, afternoon): the task `chain_and`.** The first step past
chains of one kind of link: `if a and p then b` gives b only where p is true as well, and
whether it is stands among the rules (`p is true`) or nowhere. Half the "no" questions are
blocked: the rules link the stated atom to the asked one and a rule on the way lacks its
second thing, so following the links alone is right three times in four and gets none of
these. Sample: `if rain then bat. fire is true. if bat then rock. if oak then fig. if tree and
fire then oak. tree is true. is fig true?` -> thoughts `fire | oak | fig`, answer yes.

Two layouts of the chain of thought, each `v21` + 4,000 steps on tasks alone on the same
2,289 questions, the model driving (`runs/diag/hops_and.py`; runs `exp-and-p`, `exp-and-n`):

| | `v21` before | The pass that takes the rule checks its second thing | A pass names the second thing first |
| --- | --- | --- | --- |
| Every question | 69.9% | 86.2% | **97.5%** |
| Yes, through 1 rule with a second thing | 31.8% | 93.0% | 96.6% |
| Yes, through 2 or more | 4.0% | 87.7% | 95.2% |
| No: a rule on the way lacks its second thing | 79.1% | 58.5% | 94.8% |
| No: asked backwards / not linked | 99.3% / - | 99.3% / 98.9% | 100% / 100% |

- **A pass does one lookup well.** Asked to find the rule and then see whether its other half
  is said, in one pass, a model learns to take such rules and hardly checks them: at the first
  step it stops at a missing second thing 49% of the time. Carrying a run of this kind on to
  12,000 steps moved its total from 83.7% to 87.6%, the last 4,000 steps adding 0.6
  (`runs/exp-and`, `-2`, `-3`, on questions that also had second things to work out).
- **With the name in a pass of its own each pass is a lookup of what was just read back**, and
  each is learned: naming the second thing 97.9% right, taking the rule once it is found said
  97-99%, stopping where it is not 91.5% (`runs/diag/steps_and.py`).
- **It costs a pass a rule**, of the seven a chain has. The cap is to be lifted (the user, 16
  November), so the tasks do not save passes.
- **Against the same steps without the task** (`runs/exp-and-ctl`), the first run with it scored
  96.4% on the other tasks where the control scored 97.6%: every group but far recall 0.6 to
  2.8 points lower, with the new task at 14% of the turns. In the standard mix it has 3.5%.
- **Not built:** a second thing that has to be worked out (`if d then p. d is true`). In the
  first layout a pass said it 8-22% of the time; in the named layout it has not been tried.

The task is in the standard mix from push 23; `v21` has not trained on it.

**The stop gate stopped too soon (16 November, evening).** `v21` with its gate deciding against
`v21` forced through every pass, same questions (`runs/v21/thresholds.txt`): `recall` 85.6
against 94.7%, `sum` 88.8 / 96.6%, `order` 90.5 / 96.3%, all tasks 95.7 / 96.5%. About a quarter
of its misses were the gate's: 49 of 340 `recall` answers are wrong with the gate, 47 of them
at their first token, and 18 with every pass (`runs/v21/first-wrong.txt`). A higher threshold
buys them back at 2.9 to 3.6 passes a token where the gate spends 1.04.

The gate was trained to stop where the last pass is no more than 0.1 nats better, on every
explored position alike. Nine positions in ten are fed tokens (prompts, tool results) where
stopping is right, and stopping too soon cost the loss as much as thinking too long, so where
most answers of a kind need one pass the gate learned to stop on all of them. A review of the
code (by Gemini) proposed weighting the gate's loss by what a stop costs. Three forms of it,
each `v21` carried on for 2,000 steps, against the same steps with the loss as it was; gate
deciding / every pass forced, 256 conversations:

| the gate's loss | all tasks | `recall` | `sum` | `order` | passes a token (fed, said) | stories |
|---|---|---|---|---|---|---|
| as it was | 96.3 / 96.9% | 89.7 / 94.4% | 86.5 / 94.4% | 91.6 / 93.7% | 1.04 (1.02, 1.11) | 0.590 bits at 1.09 passes |
| a stop that costs counts 1 + 4 x the nats; positions by their loss weight | 96.8 / 96.8% | 94.4 / 94.1% | 92.1 / 97.8% | 94.7 / 94.7% | 1.28 (1.32, 1.12) | 0.589 at 1.18 |
| 1 + 4 x the weighted nats; positions alike | 96.7 / 97.1% | 90.9 / 95.0% | 92.1 / 94.4% | 93.7 / 94.2% | 1.07 (1.05, 1.12) | 0.589 at 1.14 |
| 1 + 4 x the weighted nats; positions by their loss weight (`--halt-regret 4`) | 96.9 / 97.0% | 94.7 / 93.8% | 93.3 / 97.8% | 94.7 / 96.3% | 1.07 (1.06, 1.13) | 0.590 at 1.11 |

Both halves are needed. Counting the cost in plain nats pushes fed positions to go on, because
a later pass often predicts the next prompt token a little better: 0.3 passes a token for
nothing that is scored (`runs/diag/passes_where.py`). Counting positions alike lets the fed
tokens outvote the answers, and `recall` stays where it was. With both, the gate decides as
well as running every pass does (0.1 points apart over all tasks, 0.6 before) for 0.03 passes
a token more. The evidence is each model against itself; the differences between the rows on
other tasks are inside the spread between seeds. Running the memory's ingest eight sweeps over
a sheet, another item of the review, changed no score at scoring time.

**The model had learned its word lists, not its rules (16 November, evening).** Every task drew
its words from a short list of its own: 48 atoms for implications, 22 names for orders, 26
letters for variables, 28 people, 30 things, 19 animals and 20 places for passages. Asked the
same questions with other words of its own vocabulary, `v21` fails them
(`runs/diag/held_words.py`: the fixed test conversations three times, same seeds, 192
conversations a column, the gate deciding):

| | each task's short list | long lists | words held out of the long lists |
|---|---|---|---|
| `v21`, all tasks | 95.6% | 79.5% | 78.6% |
| logic | 92.2% | 63.6% | 62.3% |
| English (the passage tasks) | 97.6% | 58.0% | 58.0% |
| tools, memory | 97.5%, 95.3% | 94.8%, 96.3% | 95.0%, 94.3% |
| `chain` | 100.0% | 60.7% | 59.1% |
| `deref` | 100.0% | 38.5% | 39.1% |
| `order` (who is biggest) | 90.1% | 12.8% | 6.4% |
| `who` | 98.5% | 42.7% | 43.8% |
| `where` | 98.9% | 33.5% | 37.4% |

To an implication chain about other words it says "no" nearly every time: it does not follow
the rule, it knows the 48 words the rule was taught with. 600 task conversations use 1,481 of
the vocabulary's 3,798 words at all and 256 of them twenty times or more.

Now a question takes its words from its short list or, half the time, from a long one
(`World.open`): any word of the vocabulary that no rule is written with (atoms, the names an
order ranks, variables, the words of `if` and `cond`), or the names and things of the story
corpus (`slm/pools.txt`, read off the corpus by `make_pools.py`: 185 names that are capitalised
inside a sentence, 844 words that stand after "the" and before the end of a clause; a place is a
preposition and a thing). One word in eight of every long list is held out by a hash and never
drawn in training, so that a test can ask with words the tasks never used
(`slm.tasks.SPLIT = "held"`). `v21` carried on for 2,000 steps with the lists opened
(`exp-open`), against the same steps without (`exp-tasks`):

| | short lists | long lists | held-out words |
|---|---|---|---|
| control, all tasks | 95.7% | 78.4% | 77.5% |
| lists opened, all tasks | 94.9% | 93.2% | 85.9% |
| logic | 93.8 -> 92.6% | 61.2 -> 88.7% | 61.4 -> 81.9% |
| English | 97.2 -> 96.7% | 58.2 -> 93.4% | 55.7 -> 72.0% |
| `chain` | 100.0 -> 100.0% | 57.6 -> 97.9% | 56.6 -> 79.2% |
| `deref` | 99.1 -> 100.0% | 29.0 -> 97.0% | 32.7 -> 89.6% |
| `deref_alike` | 96.7 -> 98.4% | 36.3 -> 95.6% | 38.2 -> 94.7% |
| `where` | 99.4 -> 100.0% | 32.5 -> 97.6% | 38.3 -> 87.9% |
| `who` | 97.0 -> 95.9% | 41.2 -> 94.1% | 38.2 -> 50.3% |
| `order` | 90.1 -> 94.5% | 10.3 -> 62.8% | 7.7 -> 42.3% |
| `chain_and` | 82.1 -> 81.6% | 55.2 -> 68.0% | 56.7 -> 65.4% |

Most of it transfers to words never drawn: variable chains, places and plain implication
chains are answered about held-out words 80-95% of the time after 2,000 steps. What has to
*say* a held-out word as its answer lags (`who`, `order`), and of names there are only 185, 19
of them held out, so a quarter of the long-list people are now any word of the vocabulary.
Colours and foods are still short lists.

**Comparisons on long orders: the task `bigger` (16 November, evening).** "is a > c?" was asked
of orders of 3 to 5 names, which leaves almost no question that only the chain answers, and
models answered 94-98% while saying the data's steps a quarter to half of the time. On orders
of 4 to 9 names with hard "no"s `v21` is right 76% of the time and says 17% of the chains.
2,000 steps on the new task (`exp-tasks`) against the same steps on the old: chains said whole
17% -> 90%, answers 74% -> 90% (280 questions), the hard "no"s with three or more steps 45% ->
71%. One thing was wrong in that first version: a "yes" was a long walk and a "no" a short one
(10% of the one-step questions were a "yes", 87% of the five-step ones), and the model answered
12 of the 25 short "yes"s where the control answered 21: it went by the length. Both walks are
now 1 to n - 3 steps on orders of 4 to 10. The same lean, milder, is in the implication chains
(31% "yes" at one step, 75% at seven) and is not fixed.

**What `v22` cannot do yet, and why (16 November, night).** Tests of 2,000-3,000 steps on top
of `v22`, each from a frozen copy of the code (`runs/diag/code-v22-*`), against a control: `v22`
carried on for 2,000 steps of its own recipe (`runs/exp-v22-ctl`: 97.4 / 96.0 / 90.2% on short
lists / long lists / held-out words, 96.3% closed loop, so `v22` had not converged). The user's
rule for these: a test that fails is a diagnosis, not a verdict ("it's not a matter of adopting
these data or not, rather figuring out how to make them work"). So each failure was read at the
pass that fails: what the model says there, and with what probability. None of this code is in
the project's own files yet; `runs/diag/code-next/` holds all of it merged (53 tests pass).

- **The word before.** A lookup in a rule can ask for the word that stands after the word
  looked up (`if x then y`: y from x) or for the one before it. `v22` does the first and not
  the second (`runs/diag/steps_and.py`, every pass alone with the data's thoughts read back):

  | What a pass of a `chain_and` question has to say | `v22` | after `exp-v22-back` |
  | --- | --- | --- |
  | The second thing of a rule, written after the first (`if x and p then y`) | 89.7% of 185 | 86.7% of 1,007 |
  | The same, written before the first (`if p and x then y`) | 0.6% of 174 | 38.9% of 981 |
  | What a thing follows from (`if d then p`, from p) | 0.0% of 110 | 0.0% of 611 |

  A model can do it with a short list of words: the afternoon's `exp-and-n`, which trained on
  `chain_and` at 14% of its turns with 48 fixed words, names a second thing as well in one
  order as in the other, at later passes too (95.8% of 1,092). `v22` draws its words from
  the whole vocabulary, had the
  task at 3.5% of the turns of half its batches, and the adaptive mix never raised it, because
  the mix weighs a task by its answers and following the links without checking is right three
  times in four: `v22` answers 91% of these questions and says 46% of their chains whole.
  (The first of the three rows mixes two things: see "the key is a thought" below.)
  Two things follow. The lookups are now asked for alone (`slm.tasks.before`: the tasks `gives`,
  "what gives p?", and `with`, "what goes with x?", "nothing" three times in ten): after 3,000
  steps (`exp-v22-back`, with `chain_and` at four times its share) "what goes with x?" with
  the answer before x is 95.4% right and "what gives p?" 72.1% (`runs/diag/before_why.py`),
  and the chain pass that needs the first has moved from 0.6% to 38.9%. And the adaptive mix
  can count a turn as wrong when its chain is not said whole (`train.py --adapt-by chains`,
  `evaluate.teacher_forced(chains=True)`; written and tested, not yet run).
  That run cost the other tasks 1 to 3 points (96.0 / 94.3 / 87.5), with three rule tasks
  taking a large share of the mix.
- **A second thing that is worked out** (`if d then p. d is true`, where nothing says p). Three
  layouts so far. (1) After p's name: d; p again; the rule. 0 of 553 passes named d after
  2,000 steps (the probability of the right word went from 0.001 to 0.002: stuck, not slow),
  and the same thought read back (p) asked for two different things. (2) After p's name one
  pass says `d p`, the next takes the rule. After 3,000 steps with the lookups taught alone the
  pass said `no p`, 0 of 611 right: the second slot had learned to keep p, and the first said
  what a name that is not said had always meant there. (3) A name that is not said is always
  looked up: the pass says `d p` or `nothing p`, and "no" comes a pass later
  (`runs/diag/code-v22-back2`, `exp-v22-back2`, 3,000 steps on from `exp-v22-back`). The pass
  now says `nothing p` where nothing gives p (65.8% of 445) and never `d p` (0 of 628; the
  right word has probability 0.003), although the same model answers "what gives p?" 88.3%
  right as a question.
- **Why the question does not teach the chain: the key is a thought.** Split by pass, the
  lookups of a word before the key look like this (`steps_and.py`, `exp-v22-back2`):

  | The second thing of the next rule, named | at the first pass (the key is a word of the prompt) | at a later pass (the key is a thought read back) |
  | --- | --- | --- |
  | it stands after the first | 99.8% of 485 | 83.7% of 473 |
  | it stands before the first | 85.7% of 502 | 0.0% of 471 |

  With training the first pass went from 2% (`v22`) to 77% and 86%; the later pass stayed at
  0 in both runs, and "what the second thing follows from" is always a later pass. So a word
  before the key is read when the key stands in the prompt, where the key's own position can
  look back at its other mention (my reading of how; not measured), and not when the key is a
  thought. The pointer cannot hand the word over either, as built: what it reads back is the
  prelude's state at the place, and a linear read-out of those states gives the token itself
  100% of the time and the token two places before it 2% (`runs/diag/place_probe.py`).
  Whether this is the model or the fine-tune only a fresh training says:
  `runs/diag/exp-fresh-back.sh` trains one from scratch for 6,000 steps on the same code and
  mix.
- **Sums a column a pass.** First layout: a pass says a column's digit and carry and points at
  the two digits of that column. After 2,000 steps the place was right 84-90% of the time and
  the digit 42%; sums of three digits fell from 85% to 50% (`exp-v22-sums`). What a pass points
  at is read back by the next pass, so the pass had to find the digits for itself as well.
  Second layout (`runs/diag/code-v22-sums2`, `exp-v22-sums2`): a pass says the digit and carry
  of the column it has just read back, and points at the next one. Place 93-94%, digit and
  carry 55-59% (about 39% without the starting carry, which is always 0), chains whole 23%,
  sums of three digits 40%. It had a flaw the review found: where one number has no digit in a
  column, both ends of the pointer sat on the other number's digit, so 205 - 3 read back at
  its hundreds as 205 - 203 does. Third layout (`runs/diag/code-v22-sums3`): the missing end
  rests on the sign between the numbers.
- **`exists`.** Asked "is there a file X?", `v22` lists the files and answers in one pass
  (1.00 passes on the answer; one pass forced 80.7%, every pass 81.9%). Its worst kind is a
  missing file with a look-alike listed (`tmp2.txt` beside `tmp.txt`): 58% of 19, where the
  other kinds are 77-100% (`runs/v22/exists-why.txt`; 9-28 turns a kind, so this is a lead
  and not a measurement, and one wrong turn there has no look-alike). Answering by
  reading X scores 100% after 2,000 steps (`exp-v22-exists`), and nothing else moves. Through
  the listing it is two lookups, so the turn now thinks twice: a pass says the asked name's
  first word and what follows it and points at them in the question; a second finds exactly
  those in the listing, or the chain ends and the answer is no (`runs/diag/code-v22-find`).
  After 2,000 steps (`exp-v22-find`): 69.9% of 83 closed loop, against 80.7% for the turn that
  does not think. The first pass is always right; the second, "is exactly this name listed",
  is as hard in a pass of its own as it was inside the answer (of 46 listed files it found
  about 24). The pass points at the name's first token in the listing, and a position knows
  what stands before it, not after: every `tmp` looks alike, whichever file it starts (my
  reading). Side by side: reading the file 100%, the listing in one pass 81%, in two 70%.
  With the pointer's two additions of 17 November the failure changes sides
  (`exp-v22-find3`, `runs/diag/code-point5-find`: keys that hold what follows a name,
  `--ahead`; a place for "nowhere", `--nowhere`; the second pass always there, pointing at
  nothing where the name is not listed, FIND_ALWAYS; 2,000 steps on from `exp-v22-point5`):
  a missing file is answered no 100% of 45, with one or two look-alikes listed as without
  (the same model before, in one pass: 71.1%, and 54.5% with two look-alikes), and a file
  that is there is found 54.1% of 37 (one pass: 86.5%), and 3,000 more steps leave it there
  (51.4%). The pointer was not at fault: at that second pass the listed name's place is its
  best place and above "nowhere" in 10 of 10 turns, and no place is above it in 15 of 15
  missing files (`runs/diag/exists_scores.py`). The veto came from the `says` gate, which was
  still taught, from the pass's state alone, that a pass which should point at nothing does
  not point: the very judgement the layout takes away from it. With the gate taught that
  such a pass points like any other of its chain and the pointer left to say where, or
  nowhere (`runs/diag/code-point6`), 2,000 steps give **100% of 82 turns**: 45 of 45 missing
  files, 37 of 37 listed ones, whatever look-alikes are listed, and 100% on short lists,
  long lists and the words held out of training (`exp-v22-find5`, `exists-why.txt`,
  `held-words.txt`). Side by side now: the listing in one pass 78-81%, in two lookups 100%.
- **8,192 words.** `v22` taking 4,096 more words (`slm.model.grow`, `train.py --grow`; the
  next most common words of 200 MB of stories, 99.9% of whose words are then one token) and
  2,000 steps: stories 0.597 bits a character (control 0.598), 124k tokens a second (127k),
  7.5 GB of GPU memory (6.7), base weights unchanged. Questions asked with the new words that
  training draws 94.4%, with the words it had 94.1% (control 96.0%); with new words held out
  of the tasks 79.2% (answers that must say such a word: `if` 1%, `cond` 0%, `order` 0%):
  their vectors started nearly alike and only stories moved them. The names and things of
  passages (`slm/pools.txt`) are not yet rebuilt for the longer list. The cost is in the last
  step alone, which scores 8,464 tokens where it scored 4,368. How a trained model takes new
  words up matters little: the next model is trained from scratch on the longer list.
- **`--p-chain 1`** (every chain pass forced in training) changes nothing measurable: 97.4 /
  96.0 / 90.6 against the control's 97.4 / 96.0 / 90.2.

A review of this state by another model (Gemini 4 Carbon, read-only, asked for by the user:
`docs/reviews/2026-11-16-gemini-carbon-high.md`) found the split by pass on its own, the
flaw in the sums layout and the pools; it proposes, for a model trained from scratch, shared
keys and values (`--kv-heads 2`) with the weights spent on a mix of the three tokens before
into every position, a second attention step in the prelude and a projection on the thought
read back. None of it is adopted. What was tried the same night:

- In fine-tunes from `v22`: the projection on the thought read back (`--feed-rank 32`,
  3,000 steps: a later pass still reads no word before a thought, 0 of 471 and 0 of 628) and
  the same for the two states a pointer reads back (`--aim-rank 32`, sums: the digit of a
  column with both digits there 40.9% against 40.4%). No effect.
- From scratch, 6,000 steps of one recipe, mix and seed (`runs/diag/exp-fresh*.sh`, the code of
  `runs/diag/code-next2`; one seed each):

  | | `exp-fresh-a`: `v22`'s kind | `-b`: `--kv-heads 2` | `-c`: `--kv-heads 2 --near 64` |
  | --- | --- | --- | --- |
  | Base weights | 1,063,534 | 934,510 | 977,518 |
  | Evaluation turns right at step 5,000 / 6,000 | 67.1 / 71.0% | 67.2 / 67.8% | 68.6 / 68.3% |
  | Short lists / long lists / held-out words | 71.0 / 68.7 / 66.0 | 67.7 / 66.5 / 63.4 | 68.8 / 68.2 / 65.5 |
  | Stories, bits a character | 0.728 | 0.743 | 0.722 |
  | "What goes with x?", the answer after x / before x | 79.3 / 0.8% | 7.4 / 0.0% | 19.9 / 3.1% |
  | A chain's first pass: a plain rule | 87.6% | 12.0% | 14.8% |
  | A chain's later passes: a plain rule | 6.6% | 4.1% | 4.2% |
  | Tokens a second (median of 100-step laps) | 123k | 128k | 113k |
  | Peak GPU memory | 6.6 GB | 5.9 GB | 7.8 GB |

  Six thousand steps from scratch reach what a chain's first pass needs and nothing after it:
  chains and sums form later, so these runs cannot say whether a fresh model reads the word
  before a thought. They show that the word before a key is far behind the word after it
  from the start, the key in the prompt and the question the same. `a` and `b` are one curve
  up to step 5,000; the gap at 6,000 is the first-pass rule lookup, begun in `a` and not in
  `b` or `c`. That gap is the seed, not the model: a second seed of `a` (`exp-fresh-s1`) has
  no first-pass lookup at step 6,000 either (plain rule 7.6%) and scores 68.1%, as `b` and
  `c` do. Two seeds of one model differ here by 2.9 points overall and by 80 on that one row,
  so nothing at this length separates the three. The mix of the three tokens before
  (`--near`, first form) does nothing for the lookups it was built for at this length.
  Carried on to step 12,000 (`exp-fresh-a2`, a warm restart), `a` reaches 83.2% and its later
  passes work where the word to say stands after the key (plain rule 92.3%, second thing
  86.7%); the word before a key has not begun in a chain (first pass 2.2%, later 0.4%).

**The cause: a step of a chain counted an eighth of a token (17 November, early).** Asked by
the user, two models analysed the night's results independently (Gemini 4 Carbon and a Fable
sub-agent, read-only, on one brief: `docs/reviews/2026-11-16-night-brief.md`, their answers
beside it, the comparison with every claim checked in `2026-11-16-night-cross.md`). Both
pointed at the loss: `SLM.loss` gives each pass a token ran the same share, so a step of a
chain weighs 1/8 of a token that needs no thought, and the direct questions (`gives`,
`with`) never ask for a lookup whose key is a thought. Tested as fine-tunes of 3,000-4,000
steps from `exp-v22-back2`, the model whose later passes had never read a word before a
thought, each read at the same two rows of `steps_and.py`:

| Fine-tune | The second thing, written before the first, named at a later pass | What the second thing follows from (`d p`) | Whole questions, the model driving | Short / long / held-out words |
| --- | --- | --- | --- | --- |
| three runs before (`-back`, `-back2`, `-feed`) | 0.0% of 471 | 0.0% of 628 | 85.8% | 96.3 / 94.9 / 88.2 |
| `exp-v22-near`: the mix of the tokens before, first form, rank 32 | 0.0% | 0.0% | - | 95.4 / 93.0 / 86.5 |
| `exp-v22-cw`: `--chain-weight 1`, a step counts as a token | **82.2%** | 0.0% | 88.7% | 94.0 / 91.3 / 84.5 |
| `exp-v22-recipe`: the afternoon's recipe (no stories, lr 7e-4, `chain_and` at 30) | **96.8%** | 0.0% | 92.5% | 96.6 / 95.4 / 71.9 |
| `exp-v22-keyed`: the weight, and the direct questions keyed by a thought (`slm.tasks.keyed`) | 82.4% | 0.0% | 88.6% | 93.3 / 90.7 / 83.3 |
| `exp-v22-near2cw`: the weight, and the mix in its second form, rank 64 | 85.4% | 0.0% | 87.9% | 93.8 / 91.8 / 85.2 |
| `exp-v22-ask`: the weight, and a pass of its own before `d p` (`slm.tasks.ASKS`) | 81.7% of 409 | 0.0% of 544 | 89.5% | 93.3 / 90.5 / 84.5 |
| `exp-v22-point`: the weight, and the pointing layout (below; read with `steps_point.py`) | 92.1% | **65.4%** | 72.1% | 91.4 / 87.6 / 80.5 |

So the later pass was never short of a mechanism, only of signal. Two ways of giving it more
both work (the mix of the tokens before adds nothing to either: three tries, none adopted); dropping the stories costs the words held out of the tasks (and the stories: 3.4
bits a character), so for a model that keeps both the weight is the lever. What the reviews
got wrong was settled by checks: shared keys and values do not "collapse" the lookups (the
second seed above); the key standing twice in the prompt at a later pass is not the cause
(at the first pass a key with a second mention is read as well as one without, 88% and 86%);
nor is the diagnostic running every position eight passes deep (0 of 131 with the gate in
charge). `runs/diag/instead.py` shows what a failing pass said: y, the word two after the key
(61%), "no" (20%), or a word that is not in the prompt (19%).

The sums were the same block. In the column layout the digit is the first slot (1/8 of a
token) and the carry the second (`--slot-weight 8`: eight times the first), and `add` and
`sub` were 1/218 of the mix each. With `--chain-weight 1` and both at 12 times their share,
3,000 steps on from `exp-v22-sums3` (`exp-v22-sumscw`, `runs/diag/sums_why.py`):

| What the pass has just read back | before | with the weight |
| --- | --- | --- |
| A column, both digits there: the digit right | 40.4% | 87.6% |
| A column, one digit there | 56.8% | 92.6% |
| The digit written after the chain | 75.9% | 93.2% |
| a + b of three digits, the model driving | 46.7% | 85-87% |

What stayed at zero through all of these is `d p`: the pass that, having named a second
thing p that nothing says is true, should say what p follows from (`if d then p`). It is not
a matter of signal. The word is there to be read: a linear read-out of the state a rule's
position holds after one pass gives the word two places before it 92-93% of the time after
`then` and 76-80% after `and` (`runs/diag/back_probe.py`; the 2% of the earlier probe was of
the prelude's states alone). But the look takes this model two passes, even where the key is
a word of the question (`runs/diag/by_pass.py`: every pass run, the answer read at each):

| Asked directly, the answer right when read at | pass 1 | pass 2 |
| --- | --- | --- |
| "What goes with x?", the other thing before x (`if p and x then y`) | 80-90% | 84-93% |
| "What gives p?" (`if d then p`) | 3-7% | 65-87% |

So the read "two back from the end of a rule" is not one the answering position does in a
pass, and a thought has only that position. Asked as an answer after a thought it fails the
same way (`slm.tasks.keyed`, "what gives what goes with x?": 4.4% of 477, where "what goes
with what follows a?" is 92.0%), and a second pass for the step does not mend it either
(`slm.tasks.ASKS`, `runs/diag/code-ask`: the pass after p's name says `is p`, the next `d p`:
0.0% of 544). With the key in the question the positions from the key on have passes of
their own with the key in sight; no position of the prompt ever sees a thought. (The answer
itself is not at those positions after one pass, `runs/diag/relay_probe.py`; whether
something on the way to it is was not measured.)

What does move the row is to stop asking attention for it. In the pointing layout (the Fable
review's proposal; `runs/diag/code-point`, `slm.tasks.pointed`, `SLM.spots`) each pass of a
`chain_and` question says its step and POINTS at where its next step stands, and the next
pass reads that word back. A place's key for being pointed at holds what the prelude left
there and, new, what stands one and two places after it (`--ahead`, 10,752 weights,
1,074,286 in all; masked to what the pointing pass has already read), so d is found from p
by the `then p` that follows it. After 3,000 steps with the weight (`exp-v22-point`,
`runs/diag/steps_point.py`): `d p` 65.4% of 628, the second thing written before the first
92.1% at later passes, "no: the thing just named is nowhere said" 95.5% (38-54% before).
The model driving is behind, 72.1% of whole questions against 88.7% with the weight alone:
its own places are right 94-97% of the time at later passes and 57-82% at the first, where
the pass has to look its own step up and point as well, and a wrong place hands the next
pass a wrong word.

Three more fine-tunes of the same length took the layout further (`runs/diag/code-point2`,
`-point3`; each from `exp-v22-back2`, 3,000 steps, the weight and `--ahead`):

| The model driving | the weight alone (`-cw`) | `-point` | `-point2`: a first pass of its own | `-point3`: the direct questions point too | `-point4`: `-point3` and `--found` | `-point5`: `-point3` and `--nowhere` |
| --- | --- | --- | --- | --- | --- | --- |
| Whole `chain_and` questions | 88.7% | 72.1% | 83.6% | 84.7% | 81.9% | **93.8%** |
| ... answered yes | 80.9% | 71.2% | 85.9% | 86.4% | 90.1% | 89.4% |
| ... no: a rule on the way lacks its second thing | 92.2% | 57.4% | 67.7% | 70.3% | 55.1% | **95.6%** |
| `d p` said (the data's thoughts and places read back) | 0.0% | 65.4% | 51.5% | 51.0% | 49.5% | 52.1% |
| "What gives p?", a rule ends in p | 68.4% | 32.7% | 48.2% | 84.9% | 87.1% | 86.6% |
| "What gives p?", no rule does ("nothing") | 98.8% | 95.1% | 96.5% | 16.9% | 20.3% | **92.2%** |
| "What goes with x?", the other thing before x | 93.1% | 78.9% | 67.3% | 97.0% | 98.9% | 96.2% |
| "What goes with x?", the other thing after x | 99.3% | 98.2% | 95.3% | 77.8% | 77.5% | 78.5% |
| "What goes with x?", nothing does | 97.8% | 92.6% | 97.8% | 75.3% | 80.1% | 97.4% |

- **A first pass of its own** (`slm.tasks.laid`, AND_STARTS): the chain starts with a pass
  that says the thing the question gives and points at the first step, so no step of a chain
  is looked up by attention any more. First-pass places go from 57-82% to 88-99.6% and the
  whole questions to 83.6%; "yes" is now above the weight alone, because `d p` works.
- **The direct questions through the pointer** (`slm.tasks.answered`, BEFORE_POINTS): "what
  gives p?" and "what goes with x?" think one pass, which says the asked thing and points at
  the answer. Where there is an answer before the asked word, the pointer reads it better
  than attention did (84.9% and 97.0%).
- **Pointing at nothing has to be taught to the pointer.** Whether a pass points is read off its state
  (`says`), and the state does not know what the pointer will find: where no rule ends in p
  the pass points anyway, a word comes back and is given as the answer (16.9%); in a chain the
  same pass costs the "no" answers (67.7-70.3% against 92.2%). Giving that gate the score of
  the pointer's best place (`--found`, `exp-v22-point4`) changed nothing: a place's score is
  a sum of its own key and what the places after it add, so a place followed by `then` and
  another word scores nearly as high as the one followed by `then p` (best score 36 with an
  answer, 29 without), and the cross-entropy only ever asked that the right place wins.
  What works is a place of its own for "nowhere" (`--nowhere`, `SLM.nulls`, 32 weights,
  `runs/diag/code-point4`): a pass of a chain that points and should point at nothing is
  scored on choosing it, like any other place, and at use a pass points only where a place
  beats it. After 3,000 steps (`exp-v22-point5`) the "nothing" answers are back (92.2%,
  97.4%), a rule that lacks its second thing is answered no 95.6% of the time, and the whole
  `chain_and` questions reach 93.8% with the model driving, the best of any run here. The
  words the passes say are behind in that run (the question's thing 68.8%, 85.3% without):
  the answers follow the places, which carry the chain.
- **The gate that says whether a pass points must not second-guess the pointer.** With the
  place for "nowhere" it was still taught, from the pass's state, that a pass which should
  point at nothing does not point, and a pass points only where gate and pointer agree. In
  `exists` that veto hid a pointer that was right every time (see `exists` above). Taught
  instead that such a pass points like the others of its chain (`runs/diag/code-point6`),
  the same fine-tune (`exp-v22-point6`) finds the place of what a second thing follows from
  92.8% of the time (84.0%), answers "what gives p?" 93.5% (86.6%) and the whole questions
  95.0% (93.8%), with the "nothing" rows where they were.

**From scratch (17 November, 02:20-04:50).** Two new models on one seed, each the first
12,000 steps of a 36,000-step schedule (`--stop-at`; every token still runs every pass at
that point, so the stop gate has not been used yet): `exp-fresh-cw` is `v22`'s kind with the
weight (`runs/diag/code-next4`), `exp-fresh-point` adds the pointing layout
(`runs/diag/code-point3`: `--ahead`, the chains and the direct questions point; no
`--nowhere` yet).

| At step 12,000 | the weight | the weight and the pointing layout |
| --- | --- | --- |
| Every pass of a `chain_and` question says its step (the data's thoughts read back) | 44.8% | 85.2% |
| The second thing, written before the first, named | 45.5% | 99.0% |
| What the second thing follows from (`d p`) | 1.9% | 88.0% |
| "Nothing gives it", said | 59.6% | 98.0% |
| A rule whose second thing was worked out | 73.5% | 91.8% |
| Its own thoughts and places, every pass run (`runs/diag/hops_pass.py`): yes | 66.7% | 88.9% |
| ... chains of 3-4 steps | 56.7% | 85.7% |
| ... chains of 5-7 steps | 30.6% | 80.6% |
| ... no | 92.3% | 89.2% |
| The stop gate deciding: yes | 29.9% | 0.2% |
| "What gives p?", a rule ends in p | 10.2% | 72.0% |
| "What goes with x?", the other thing before x | 19.5% | 61.2% |
| A column of a sum, both digits there | 16.1% | 20.6% |
| Evaluation turns | 72.3% | 69.5% |
| Stories, bits a character | 0.721 | 0.721 |

Without the weight a model of `v22`'s kind had these lookups at 2.2% and 0.4% after 12,000
steps (`exp-fresh-a2`, another schedule), so the weight makes them form from scratch, and
the pointing layout makes them form fast: what was at zero all week is at 88-99% a third of
the way into the schedule. One seed each; the rows differ by 40 points and more, where two
seeds of one model differ by 10 or so on a task. What neither model can do at this point is
stop: the gate ends the chain after three passes and the answer is "no" (the pointing chain
is one pass longer, so it loses every "yes").

That is the point of the schedule, not the layout. Two thousand steps on from
`exp-fresh-point` with half the sequences obeying the gate and a low rate (3e-4), a stand-in
for the later part of the schedule (`exp-fresh-point-g0`; `-g1` is the same with
`--chain-runs`, a review's guard that never teaches the gate to stop at a pass that has a
step of a chain to say):

| A new model, 14,000 steps in all | at step 12,000 | `-g0` | `-g1`: `--chain-runs` |
| --- | --- | --- | --- |
| Whole `chain_and` questions, the gate deciding | 51.6% | 93.6% | 93.0% |
| ... yes | 0.2% | 95.4% | 93.5% |
| ... yes, chains of 4-7 steps | 0.0% | 91.6% | 87.5% |
| ... no: a rule on the way lacks its second thing | 92.4% | 87.6% | 88.5% |
| `d p` said | 88.0% | 99.7% | 99.2% |
| `chain_multi`, `deref_multi` chains whole | 82.6%, - | 96.9%, 94.1% | 95.7%, 95.3% |
| "What gives p?" / "what goes with x?", an answer is there | 72.0% / 54-61% | 89.4% / 98-99% | - |
| "What gives p?", no rule does | 3.5% | 25.1% | 27.3% |
| A column of a sum, both digits there | 20.6% | 58.6% | 56.0% |
| Evaluation turns; stories, bits a character | 69.5%; 0.721 | 85.2%; 0.685 | 84.8%; 0.685 |

The same 2,000 steps on from the model without pointing (`exp-fresh-cw-g0`) make the
comparison like for like, 14,000 steps each: whole `chain_and` questions 86.2% against
93.6%, yes 72.3% against 95.4% (chains of 4-7 steps 49.0% against 91.6%), `d p` 3.8% against
99.7%, "what gives p?" 7.1% against 89.4%, `chain_and` on the words held out of training
64.9% against 88.8%, a column of a sum 29.7% against 58.6%; evaluation turns 84.0% against
85.2% and stories 0.680 against 0.685 bits a character, which is level. Without pointing the
"nothing" answers are better (a rule lacks its second thing 95.6% against 87.6%, "what gives
p?" where no rule does 84.4% against 25.1%).

The gate lets the chains run once sequences obey it, and the guard adds nothing that two
runs do not differ by. `v22`, after 36,000 steps and its fine-tunes, answered these questions
85.8% and never said `d p`. What is still wrong here is the "nothing" answer of "what gives
p?", which this model has no way to point at (`--nowhere` was built after it started).

The same two stages with `--nowhere` from the start (`exp-fresh-full`, `-full-g0`,
`runs/diag/code-point5`, 1,074,318 base weights), beside the two above, 14,000 steps each:

| The gate deciding | the weight (`-cw-g0`) | and the pointing layout (`-point-g0`) | and `--nowhere` (`-full-g0`) |
| --- | --- | --- | --- |
| Whole `chain_and` questions | 86.2% | 93.6% | 95.8% |
| ... yes | 72.3% | 95.4% | 91.1% |
| ... no: a rule on the way lacks its second thing | 95.6% | 87.6% | 99.6% |
| `chain_and` chains said whole | 61.2% | 72.1% | 84.2% |
| `gives` and `with`, every question | 55.9% | 83.6% | 96.3% |
| ... "what gives p?", a rule ends in p / no rule does | 7.1% / 84.4% | 89.4% / 25.1% | 91.8% / 98.7% |
| `chain_and` on the words held out of training | 64.9% | 88.8% | 91.7% |
| `chain_multi`, `deref_multi` chains whole | 94.4%, 94.1% | 96.9%, 94.1% | 98.8%, 98.8% |
| A column of a sum, both digits there | 29.7% | 58.6% | 64.8% |
| `who`, `where`, `color` (short lists) | 98.0%, 100%, 90.1% | 86.5%, 96.7%, 91.0% | 37.0%, 43.1%, 70.4% |
| Evaluation turns; stories, bits a character | 84.0%; 0.680 | 85.2%; 0.685 | 79.4%; 0.679 |

With a place for "nowhere" both sides of every "is there one?" are right, and the chains
with them. At step 12,000, before the gate steps, the pointer still erred towards "nowhere"
where a place is hardest to find (the place of what a second thing follows from 28%, 62%
without `--nowhere`); the low rate brought the two sides together. What this run does not
have is the reading questions `who` and `where`, which have no pointing in them: in the
other two runs they formed at about step 9,000 (the `english` group in the training logs:
41, 40, 47, 54, 61, 72% and 46, 45, 48, 58, 63, 65% over steps 7,000-12,000), in this one
not by step 12,000 (45, 43, 44, 45, 44, 47%), and the low rate does not bring them on.
Carried on along its own schedule (`exp-fresh-full18`), the run has them form from about
step 14,000: 49, 51, 55, 60, 63, 70% over steps 13,000-18,000 (`who` 67.8%, `where` 63.5%,
still rising), with the whole `chain_and` questions at 91.5% and the direct ones at 91.7%,
the gate deciding, half-way through the schedule. So it was when, not whether; whether
`--nowhere` makes these tasks later, or onsets simply differ this much between runs (the
first-pass lookup differed by 80 points between two seeds at step 6,000), one run cannot
say.

**The candidate (17 November, 07:21-08:13).** Everything above in one run from scratch
(`exp-fresh-all`, `-all-g0`, `runs/diag/code-point6-find`: the pointing layout for
`chain_and`, `gives` and `with`, `exists` in two lookups, `--chain-weight 1 --ahead
--nowhere` and the gate that leaves "is there a place" to the pointer; 1,074,318 base
weights, the same seed and the same two stages, 119k tokens a second). After 14,000 steps,
the gate deciding, beside the three above:

| | the weight | and pointing | and `--nowhere` | the candidate |
| --- | --- | --- | --- | --- |
| Whole `chain_and` questions | 86.2% | 93.6% | 95.8% | **99.2%** |
| ... yes (chains of 4-7 steps) | 72.3% (49.0%) | 95.4% (91.6%) | 91.1% | 98.7% (99.5%) |
| `chain_and` chains said whole | 61.2% | 72.1% | 84.2% | 94.3% |
| `gives` and `with`, every question | 55.9% | 83.6% | 96.3% | 98.9% |
| `exists` through the listing, no / yes | | | | 100% of 45 / 100% of 37 |
| `chain_and` on the words held out of training | 64.9% | 88.8% | 91.7% | 96.1% |
| `chain_multi`, `deref_multi` chains whole | 94.4%, 94.1% | 96.9%, 94.1% | 98.8%, 98.8% | 88.8%, 96.4% |
| A column of a sum, both digits there | 29.7% | 58.6% | 64.8% | 66.4% |
| `who`, `where`, `color` (short lists) | 98.0%, 100%, 90.1% | 86.5%, 96.7%, 91.0% | 37.0%, 43.1%, 70.4% | 84.2%, 100%, 85.4% |
| Every task: short lists / long / held-out words | 85.2 / 83.4 / 74.5 | 85.0 / 83.6 / 75.8 | 79.9 / 79.7 / 71.7 | 86.3 / 85.0 / 77.7 |
| Evaluation turns; stories, bits a character | 84.0%; 0.680 | 85.2%; 0.685 | 79.4%; 0.679 | 85.9%; 0.677 |

What was fitted one piece at a time on `v22` holds together from scratch, and `exists`,
58-81% in every model before, is right in every turn measured, on held-out words too. In
this run the reading questions formed at about step 9,000 with `--nowhere` on, so the late
onset above was not `--nowhere` alone. One row is behind: `chain_multi` chains whole, 8-10
points under the other pointing runs, which is what one task can differ by between two
seeds. One seed; the sums and `sort` are not formed at this length in any of the four.

**Product keys for the overlay (16 November, tried and left out).** Coding a key from two small
projections (each half of the key keeps its 6 strongest of 64 directions, the 36 pairs are the
units on) costs a quarter of what the 4,096-row projection costs. `v20` + 3,000 steps with it
ran about a tenth faster (105k against 93k tokens a second, median lap) and scored the same on
the tasks (96.0% against 96.2%), but its overlay held less: 58% of 100 stated facts recalled
from outside the window against 75%, a sheet of 400 facts 73% against 83%, 32 loaded sets 77%
against 84%. Apart from any model, such a code is thrown further when the key at read time is
a little off. `runs/speed/product/RESULTS.md` has the numbers and the patch.

**Stories.** Half the batches from `v8` on are TinyStories. Held-out stories cost 0.604 bits a
character in `v15`; `tell.py` prints stories that are grammatical and loosely on topic. Story
training also made the tasks robust: with passage turns neither model had seen mixed into every
conversation, the tasks-only `v7c` fell from 96.4% to 65.7% and `v8` from 96.2% to 87.4%.

**What the tests of 15-16 November showed**

- **A model answers from whatever in the question pays.** `if a then b` chains were answered
  from the two ends of the question, which was right 79.6% of the time on the first chain
  questions; once most "no" questions had ends that look like a "yes" (the guess is then worth
  57.6%), models followed the links (99.8%). The passage questions above are the same thing.
- **A lookup that is new to the model needs a large share of the turns to start, and little
  to stay.** At 4-5% of the turns "who likes eggs?" did not move in 6,000 steps; with nearly
  half the turns, or with the adaptive mix giving the task five times its weight, it was
  learned in 1,000 to 2,000.
- **Weak tasks were short of examples, not of a mechanism.** 2,000 steps with arithmetic and
  strings boosted took them from 75.7% to 94.6% and 81.8% to 96.9%. A chain of thought for
  arithmetic (each digit thinking the digits after it) added nothing over the same boost
  without it (97.2% against 96.6%), and was taken out again.
- **Carrying a model on has stopped paying.** Another 10,000 steps (`v13` -> `v15`), or 5,000
  with hand-set boosts or with `--adapt`, all end at 96.6-96.8%.
- **Two runs of one recipe differ** by about 2 points overall and by 10 or more on a single
  task (two seeds, 8,000 steps from scratch), so smaller differences here mean nothing.

**Speed and memory (16 November).** A training step at eight passes, 16-bit, on an RTX 4080.
A first round, at 16,384 tokens a step:

| | Tokens a second | Peak GPU memory |
| --- | --- | --- |
| before | 96.1k | 8.5 GB |
| the overlay's writes prepared for all chunks at once; one log-softmax per pass | 109.6k | 5.5 GB |
| the same with `--lean` (the logits computed again for the backward pass, not kept) | 98.2k | 4.3 GB |

Both changes give the same loss and gradients as before to 2e-16 in 64-bit. Computing later
passes only at the positions still running, which saves a third of the arithmetic on paper,
was no faster on this card and was left out.

A second round, four changes proposed from counts of arithmetic on the CPU, each timed on the
GPU: the same 16 batches of 24,576 tokens (512 to 4,096 long, half stories) for 32 steps, twice
(`runs/speed/push21/bench_step.py`). The card is shared with other work, which shows in two of
the pairs:

| | Tokens a second, every position looping (the first 40% of a run from scratch) | Tokens a second, half the sequences obeying the stop gate | Peak GPU memory | Times a step waits for the GPU |
| --- | --- | --- | --- | --- |
| before, logits kept | 89.2k, 88.4k | 96.4k, 95.7k | 9.4 GB | 101 |
| before, `--lean`: what the runs used | 79.1k, 79.4k | 88.5k, 90.2k | 6.7 GB | 107 |
| 1. the loss head in one pass: the gradient of the logits is formed block by block in the forward pass, so no logits are kept and none computed twice | 86.1k, 85.4k | 98.4k, 98.7k | 6.2 GB | |
| 2. and the top units of a key expansion take their gradient from the 33 rows they chose, not from all 4,096 | 90.7k, 91.1k | 99.0k, 98.0k | 6.2 GB | |
| 3. and no waits: the rotary table kept on the GPU, sheets grouped while the batch is on the CPU, the batch copied without blocking, statistics read only when printed | 86.7k, 93.4k | 102.9k, 81.2k | 6.2 GB | 2 |
| 4. and the conversation pass compiled (`--compile`; once) | | 127.5k | 5.6 GB | 1 |

Runs of 1,000 steps of the real recipe (`v18` carried on, half stories) say the same for the
first three, in tokens a second over each 100 steps while the card was not shared: `--lean` 84
to 97k, the head 85 to 95k, with the top-k 95 to 100k, without waits 99 to 102k, at 6.1 GB
against 6.7. All five runs end at the same loss (1.523) and score (94.0 to 94.3%), and a test
holds the loss and every gradient to those of the plain computation in 64-bit.

- **The three together are about a tenth faster than `--lean` was, in 0.6 GB less**, and as
  fast as keeping the logits in 3 GB less. On paper the first two remove a quarter of a step's
  arithmetic: on this card a step is not bound by arithmetic alone.
- **The head had to be tightened to be worth having.** As first written it was slower than
  `--lean` where every position loops (75 to 82k). One log-softmax a block, its gradient made
  in place, and each row's weight applied to the 168-wide side of the two products, not the
  4,368-wide one, made the difference.
- **Removing the waits is worth about 3%** (98k -> 101k in the 1,000-step runs), not more.
- **Compiling is worth a quarter more, and costs ten minutes at the start of every run** (two
  and a half for each length of batch, with one compile worker). The compiler's default, a
  worker process for every core, ended with the kernel killing the run on a machine with 15 GB
  of memory. A 1,000-step run compiled was stopped after 15 minutes still compiling, when other
  work on the machine left under 1.2 GB free: it is an option for long runs on a quiet machine.
  It needs every batch of one length to have one shape, so batches now carry a fixed number of
  sheets per length, and the rotary turn is written with real numbers (complex ones are not
  fused).

`runs/speed/` has both studies; `runs/speed/push21/` the logs of the second.

**Speed, a third round (16 November, evening).** Seven changes a review of the code proposed
(by Gemini, passed on by the user), each built and measured on `v21`'s weights. A training step
on fixed batches, half of them stories, in thousands of tokens a second; the card is shared, so
runs were made in turn and the ones another job slowed to 40-80k are left out:

| | tokens a second | peak |
|---|---|---|
| before (push 22 and `chain_and`) | 100.2k, 102.3k | 6.4 GB |
| 2. attention without a mask tensor | 101.5k, 103.2k | 6.7 GB |
| 1. and story tokens not forced through every pass | 107.4k, 107.3k, 111.2k | 6.8 GB |
| and a batch of stories ended when every token has stopped | 124.4k, 136.4k | 6.8 GB |
| 3. one pass compiled (`--compile`), stories as before | 115.6k, 115.1k, 118.2k | 6.7 GB |
| all of it | 148.0k, 150.3k, 141.2k | 6.8 GB |
| the whole forward compiled (`--compile whole`), stories as before | 138.9k (one run) | 6.5 GB |

A training run of the recipe with all of it (not `whole`) logs 140 to 149k over 100 steps where
`v21` ran at 99k.

1. **Story tokens are not forced** (`--explore story=0`, the default). Half the sequences used
   to run every pass at every position, stories included, to teach the gate. A story token
   stops after one pass (92%) or two. Not forcing them saved only the output head at first:
   training computes every pass for every token, stopped or not. So a batch in which nothing
   is forced now ends once every token has stopped, which in a batch of stories is after four
   passes at most (`runs/speed/push23/active-by-pass.txt`). The same count for task batches
   says a pass that skipped the chunks with nothing running would do 3.5 passes' work in 8:
   not built.
2. **No mask tensor in attention.** A sequence's first chunk attends to itself alone, the
   others under PyTorch's lower-right causal mask, which its fused kernels apply themselves:
   one block's attention 1.65 -> 1.1 ms, and 1.60 -> 0.55 ms for one-chunk fact sheets. On a
   whole step that is 1 to 3%.
3. **One pass compiled** (`SLM.think`: the two blocks and the memory's query). The graph is
   small and the same for every pass and batch length: 53 s of compiling cold, 14 to 27 s once
   PyTorch has cached it, against ten to twenty minutes for the whole forward. It gives about
   half of what the whole forward compiled gives, which also fuses the chunk-by-chunk writes.
   Only training uses the compiled pass; scoring runs the code as written.
4. **Keys and values shared by groups of query heads** (`--kv-heads`): an option for a new
   model, timed on untrained weights only (92k -> 98-104k with 2 heads, every pass forced).
5. to 7. **Token-by-token inference** (`SLM.step`, used by `chat.py` and closed-loop scoring):
   the previous token's key stays sparse, so a chunk's write touches 32 rows of the overlay,
   not 4,096; the window of keys and values is one tensor a block, filled in place, where it
   was grown by concatenation 17 times a token; the passes a stopped token skips are filed as
   one batch; only the new token's pointing key is computed, where the whole window's was; and
   the output head is skipped while every stream is being fed a prompt or a tool's result.
   Whole-conversation scoring stops when every token has stopped.

| | before | after |
|---|---|---|
| `chat.py`, one conversation | 16.6, 8.7 ms a token | 4.9, 6.1 ms |
| closed-loop scoring, 32 conversations in lockstep | 23.7, 19.6 ms a step | 9.3, 8.5 ms |
| scoring with one pass only, share of the time of every pass | 1.0 | 0.28 to 0.39 |
| held-out stories, the same share | 0.41 | 0.21 |
| scoring with the gate deciding | | unchanged |

Every score is the same before and after, turn for turn (`runs/speed/push23/bench-infer.log`).
The gate-deciding column gains nothing because in every batch of task conversations some token
runs all eight passes. Scoring in 16-bit, the last part of the review's seventh item, is not
in: whole conversations score a tenth faster, the closed loop half as fast, and 4 to 6 answers
in 8,162 change.

What does not work yet:

- **`exists` from scratch.** "Is there a file notes1.txt?" beside `notes.txt`: `v17` is at 64%
  and `v18` at 70%, wrong both ways; the staged models have it at 93%. The whole name has to
  match. Four times its share of the turns for 10,000 steps did not teach it, and neither did
  a thought before the answer (what follows the name's first word in the listing): the model
  did not learn to say the thought in 2,000 steps. It reads the question's own name where it
  should read the listing ("log2.txt?" beside `log3.txt`: it thinks `2`).
- **Arithmetic.** Subtraction and addition miss by one borrow or carry in the leading digit
  (102 - 59 -> 63, 935 + 360 -> 1395): `arith` 81-92%, `sum` (two numbers read from files)
  79-95%.
- **`recall` in the from-scratch models**: 83-87% against 97% in the staged ones; 93% when
  every pass is forced, so part of it is the stop gate.
- **A turn that calls a tool could not think.** Chains of thought were dropped from turns with
  tool calls; a first change that kept them (`runs/diag/tasks.push19-candidate.py`, one token a
  pass, nothing read back) gave `exists` and `cond` nothing. From 16 November (evening) the
  answer that follows a tool's result can have a chain, and its passes can point into the
  result. `exists` was given one: a pass for every listed file that starts as the asked name
  does, saying its first word and what follows and pointing at the two tokens in the listing.
  In two tests of 2,000 steps models said half of these chains whole and answered 60% and 44%
  of the questions where the same steps without the chain answered 76%, so it is switched off
  (`slm.tasks.LIST_THINKS`). `exists` stays the weakest task: 75-78%, wrong at the yes / no in
  every miss, and forcing every pass does not help it.
- **`sum` still gains from every pass** (93 against 98% with the new gate loss): the one task
  where the gate is still short.
- **Second premises that have to be worked out.** `chain_and` asks only rules whose second
  thing is said outright or not at all. One that follows from something else (`if d then p. d
  is true`) needs a chain inside the chain: name it, find what it follows from, come back to
  the rule. Not built in the layout that works (above).
- **Names that start alike.** Given `if hill pen then sun. if moon then hill pen. if sun then
  cup door. if hill door then egg. moon is true. is cup door true?` a model that says two
  tokens a pass thinks `hill pen` and then `egg`: it goes on from the rule that starts with the
  same word. Pointing at the step fixed most of it: `v21` answers such chains 95.3% (`if a then
  b`) and 91.8% (variables) where `v20` answered 53.4% and 65.4%. Variable chains through
  look-alike names are still 4 to 7 points under the other variable chains.
- **`order` does not think its chain.** "is a > c?" is 94-98% right, but the steps the model
  says are the data's only 25-50% of the time: it answers some other way. The orders had 3 to
  5 names, which leaves almost no question that only the chain answers. From 16 November
  (evening) the comparisons are a task of their own (`bigger`) on long orders; 2,000 steps
  brought its chains from 17% to 90% said and its answers from 74% to 90% (above). The "no"s
  that take three or more steps are at 71%.
- **Sorting words and subtraction** were hidden in the rows `str` and `arith`: `v21` sorts 59%
  and subtracts about 60% (`runs/v21/by-prompt.txt`), where every other string question is at
  97-100% and sums and products at 88-100%. They have rows of their own now (`sort`, `add`,
  `sub`, `mul`), which the adaptive mix can weigh.
- **Spelling.** Words are atoms to the model.
- **Free-form English.** Prompts must look like the training data; real-fact sheets get 13-14
  of 18 questions right. Until 16 November (evening) that held for the words too: a question
  asked with words outside its task's short list was mostly failed (above). The long lists fix
  the words; the sentences are still the tasks' few templates, and colours and foods are short
  lists.
- **Saying a word the tasks never used.** With the lists opened, a question whose answer is
  itself a held-out word lags the others (`who` 50%, `order` 42% after 2,000 steps, against
  94% and 63% with words training draws).
- **One seed.** `v17` is the only finished run of the recipe from scratch at eight passes; the
  spread of the recipe is known only from 8,000-step runs (about 2 points overall, 10 or more
  on a task). A second seed (`runs/v19-s1`) stands at step 16,000 of 30,000 (91.6%); it was
  paused for the tests above and is on the layout before them, so carrying it on needs that
  code (`runs/diag/code-push18/slm`).
- **From scratch on the new layout** has not been run: every number for it starts from `v18`.

## Earlier results (15 November: four passes, the first task list)

Turns fully correct, with the model driving the real harness:

| Model | Logic | Tools | Memory | Far recall | Lookup | All |
| --- | --- | --- | --- | --- | --- | --- |
| bytes, `runs/v3-expand`, 64 conversations of 4,096 tokens | 94.3% | 99.3% | 99.4% | 99.3% | 99.5% | 98.2% |
| words, `runs/v4b`, 64 conversations of 1,024 tokens | 74.6% | 96.6% | 96.7% | 97.5% | 99.5% | 90.4% |
| words, `runs/v5` (`--in-proj`, thoughts), 128 of 1,024 tokens | 88.2% | 97.7% | 98.5% | 99.0% | 99.6% | 95.4% |
| words, `runs/v6` (v5 + heads 6x32, `--bf16`, `--boost chain=24`), 128 of 1,024 tokens | 85.8% | 96.2% | 96.2% | 98.5% | 99.6% | 93.7% |
| words, `runs/v6-fp32` (v6 with steps 4,000-8,000 in 32-bit) | 85.8% | 96.4% | 96.2% | 99.5% | 98.9% | 93.7% |

The byte row is not on the same data: the word models were trained and tested on harder logic
tasks (chains of up to 10 atoms with a second, unrelated chain mixed in). Far recall and lookup
are answers only the overlay can supply. Without `--expand` the byte model drops to 87.5% far
recall and 77.4% lookup. `runs/v4b` and `runs/v5` differ in how they were trained, not in size
of training: v5 reads words through its own projection and was given thoughts.

`runs/v5` is still the best word model. `runs/v6` changed three things at once and came out
1.7 points behind (variable chains 84.8% against 95.7%); which change cost it is not yet known.

Training in 16-bit (`--bf16`) against 32-bit, from the same step-4,000 checkpoint: the two
finished models tie closed-loop (93.7%). On chains 32-bit was ahead by 1.3 and 0.6 points at
step 8,000, but a repeat with a second seed reversed the order (16-bit ahead by 1.3 and 0.5 at
step 5,000), and two seeds of the same precision differ by up to 2.1. 16-bit trained 11-30%
faster (120-140k tokens a second against 108k on an RTX 4080); given the 450-900 extra steps
that buys, it matched 32-bit on chains and reached 94.0-94.2% closed-loop. The step is not 2x
faster because the GPU is waiting on thousands of small kernel launches for about a third of it.

The loop (`hops.py`), turns right after each forced pass and with the gate deciding:

| | 1 | 2 | 3 | 4 | Gate |
| --- | --- | --- | --- | --- | --- |
| `runs/v5`, variable chains (`x=5. y=x. y?`) | 30.3% | 56.8% | 79.0% | 95.3% | 95.7% |
| `runs/v5`, `if a then b` chains, up to 10 atoms | 50.7% | 72.0% | 79.9% | 79.8% | 79.9% |
| `runs/exp-combo`, `if a then b` chains, 3-4 atoms | 32.6% | 79.3% | 94.9% | 100.0% | 99.9% |
| `runs/v4b`, either kind | no change from pass to pass; every chain question answered "no" | | | | |

In v5 a variable three links from its number is right 0 / 0 / 0.2 / 92.6% of the time after
passes 1-4, and the gate takes exactly those passes: it follows one link per pass and stops by
itself. With one pass only, v5's logic falls from 88% to 69%. `runs/exp-combo` is a focused
test (2,000 steps on chain questions alone) showing the same for implication chains.

One memory set, written with 8 sweeps, then asked for up to 100 of its facts (`probe.py`):

| Facts in the set | 100 | 200 | 400 | 800 | 1,600 |
| --- | --- | --- | --- | --- | --- |
| bytes, `runs/v3-expand` | 99.6% | 99.2% | 98.6% | 73.7% | 17.4% |
| words, `runs/v5` | 99.5% | 99.2% | 96.9% | 68.5% | 16.2% |

Chains over names of several tokens. `v5` followed links only between things named by one
token: with names that are two words or a string spelled in bytes it got 38% of variable chains
and 52% of implication chains. The tasks `chain_multi` and `deref_multi` train this (at the
time a longer name was thought of by its first token only). After 2,000 steps from `v5`
with those tasks boosted: 95.4% and 78.1%, with the one-token chains unchanged (95.9%, 80.1%).
`hops.py` prints both kinds.

What did not work at that point (all four have been worked on since, see above):

- **Implication chains in the full model.** `runs/v5` gets 79.9%, and 63.8% on questions
  between atoms that no rules connect: it has learned to follow links for variables but only
  partly for `if a then b` rules in long prompts. The focused test shows it can be learned.
- **Depth.** An answer can have three thoughts, so questions are at most three links deep.
  More needs more passes (`max_loops`), which cost training time in proportion. Given 12 passes
  with no further training, the focused model still followed 5 links 93% of the time.
- **Arithmetic and strings** are the weakest tasks left (75% and 85% in v5).
- **English.** Story training has not been run; most of the word list has never been trained,
  which is also why real-fact sheets with untrained words fail (13 of 18 questions right).

## Setup

`.venv` borrows PyTorch from another project through
`.venv/lib/python3.10/site-packages/borrowed_torch.pth`. To make it standalone, delete that file
and run `.venv/bin/pip install torch numpy`.
