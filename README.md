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
`train.py` now builds 1,063,534 with word tokens, `--in-proj`, eight passes, thoughts that are
read back and the pointer (1,046,901 without the pointer, as `v20` is; `runs/v5`, with narrower
attention heads and four passes, has 997,171). Overlays, memory sets and the vocabulary table (4,096 words x 64
numbers) are memory.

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
context. `train.py --in-proj` gives a new model a second projection, used only to read words
(10,752 more base weights); the table itself stays one vector per word.

## Use

    source .venv/bin/activate
    python -m pytest                      # includes: parallel training == token-by-token inference
    python -m slm.tasks --n 2 --words slm/words.txt   # print two training conversations
    python -m slm.tasks --n 1000 --dump data/sample.jsonl
    python train.py --out runs/v4 --words slm/words.txt --expand 4096
    python train.py --out runs/v5 --resume runs/v4/model.pt --expand 4096 \
        --stories data/tinystories/TinyStoriesV2-GPT4-train.txt
    python evaluate.py runs/v4/model.pt   # per-task scores; gate, overlay and loop ablations
    python probe.py runs/v4/model.pt      # memory capacity
    python hops.py runs/v4/model.pt       # chain questions by number of steps, after each loop pass
    python tell.py runs/v8/model.pt       # sample stories (after story training)
    python chat.py runs/v4/model.pt --dir sandbox

Task data is generated on the fly and never stored; `--dump` writes a sample to look at. Stories
come from a text file of stories separated by `<|endoftext|>` lines (TinyStories).

`train.py --gpu-gb` (default 11) caps the GPU memory a run may hold. Batches differ a lot in
shape, and a run that grows past the card's own memory slows more than tenfold instead of failing.
At eight passes a step of 24,576 tokens peaks at 6.2 GB, measured on an RTX 4080.

Other `train.py` options:

| Option | What it does |
| --- | --- |
| `--in-proj` | A second projection for reading words (see Vocabulary) |
| `--head 32` | Width of one attention head (default 32; six heads make attention 192 wide on a 168-wide residual). `runs/v5` used 28 |
| `--bf16` | Runs the forward and backward pass in 16-bit. Weights and the optimizer stay 32-bit. The fast attention kernel needs a head width divisible by 8 |
| `--boost chain=24` | Trains on more of one task than the standard mix (weight 24 where chain normally has 8). Evaluation keeps the standard mix |
| `--adapt` | Shifts the task mix after every evaluation towards the tasks the model gets wrong: a task's weight is multiplied by its error over the mean error, between 0.3 and 5 (`--adapt-max`). Needs no hand-set boosts and scored level with them |
| `--compile whole`, `--no-compile` | On a GPU one loop pass's blocks are compiled (`torch.compile`) unless `--no-compile` says not to: about a minute of compiling the first time and 15 seconds after (PyTorch keeps the compiled graphs between runs), for about a seventh more tokens a second. The default since 16 November (evening); every run before `v22` ran uncompiled. `--compile whole` compiles the whole conversation pass instead: about 139k tokens a second where the uncompiled step ran 101k, after ten to twenty minutes of compiling at the start of every run (one compile worker; the default of one per core ran a 15 GB machine out of memory) and some 3 GB of host memory on top of the run's own. For a long pre-training run |
| `--explore story=0` | The share of its forced passes a task keeps (the default: stories keep none). A story token then runs only the passes its gate lets it, a batch of stories ends when every token has stopped, and the gate learns nothing from stories. `--explore` alone forces stories like everything else |
| `--halt-regret 4` | The stop gate's loss counts a stop that costs by 1 + this times what it costs the token loss (the nats, times the token's weight), and a position by that weight. 0 (the default): every explored position alike, stopping too soon and thinking too long cost the same. With 4 the gate decides as well as running every pass does, at 1.07 passes a token where it spent 1.04 (see "The stop gate stopped too soon") |
| `--kv-heads 2` | A new model with 2 heads of keys and values shared by the 6 query heads (3 works too): 129,024 base weights fewer (934,510), a tenth less memory and 7-9% more tokens a second untrained. Its effect on what the model learns is not tested. Default: a head of keys and values for every query head |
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
