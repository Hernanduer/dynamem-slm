# A pass points at its step (16 November 2026)

The user's direction of 11:08: more than two tokens a pass, by a pointer of any size. Built on push 21 as `pointer.diff`
(with `points.py`, `hops_point.py`, the run script `exp-point.sh`); not in the project. 1,063,534 base weights with
`--point 32` (16,633 more).

What it does: in chains through names of several tokens (`chain_multi`, `deref_multi`, part of `deref_alike`) a step is
one pass whatever its length. The pass says the step's first two tokens and points at where the whole step stands in
the prompt (the first and last token of its mention in the statement that leads to it); the next pass reads back the
states the prelude left at those two tokens. The data has names of up to 8 tokens, and half the long ones start as
another name does for two tokens.

Two runs, v20 + 4,000 steps on tasks alone, the same questions: `runs/exp-point` (pointing) and `runs/exp-point-ctl`
(`--point 0`: the pass says the first two tokens and does not point). One run each.

How well it points (`points.txt`, the data's thoughts read back): first token 98.3%, last 98.1%, both 97.8%, gate
98.9% of 361 steps; steps of 1 / 2 / 3-4 / 5-8 tokens: both ends right 100 / 97.7 / 97.9 / 90.9% (33 steps of 5-8).

Answers with the model driving (`hops-point.txt`), pointing against not:

| | `if a then b` chains | variable chains |
| --- | --- | --- |
| a name on the path starts like another | 93.2% against 73.9% (234) | 96.1% against 87.3% (306) |
| names of 1-2 tokens | 98.6% against 96.8% (505) | 97.6% against 99.0% (625) |
| names of 3-4 tokens | 99.4% against 96.1% (334) | 95.5% against 98.2% (379) |
| names of 5-8 tokens | 98.8% against 96.4% (84) | 95.0% against 98.3% (121) |

Every task, model driving: 97.1% against 96.7%. Stories were not in these runs.

Reading: the pointer is learned in 4,000 steps and a chain is answered through names of 5 to 8 tokens at a pass a step.
What it adds over saying a step's first two tokens is where those two tokens do not tell the step apart: 74% -> 93% on
`if a then b`, 87% -> 96% on variables. Elsewhere the two are within what one run each can show (single tasks differ by
10 points or more between runs), with variable chains 1 to 3 points lower when pointing, which is worth watching.
