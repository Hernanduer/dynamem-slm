# Product keys for the overlay (16 November 2026)

The idea: code a key from two small projections instead of one of 4,096 rows, to save the arithmetic of the key
expansion. All runs from `v20`; the GPU was shared with other work, so rates are given per lap or per repeat.
The code is `product-keys.diff` against push 21 (`Config.product`, `train.py --product 6`); it is not in the project.

## Two versions

- **Exact**: unit (i, j) of a 64 x 64 grid scores half one's projection i plus half two's projection j, and the 32
  strongest units of the whole grid are found (from each half's 33 strongest: 123 candidate pairs).
- **Pairs** (`--product 6`): each half keeps its 6 strongest directions; the 36 pairs are on, each weighted by its two
  heights added. No second top-k.

## Cost of coding one training step's keys (196,608), forward and backward (`pk_micro.py`)

flat 61-71 ms, exact 47-50 ms, the whole grid then one top-k 81-86 ms, pairs 15-17 ms.

## Whole training step, fixed batches, thousands of tokens a second (p_seq 1.0 / 0.5)

- exact: 90.3, 80.3 / 93.3, 93.1 against flat 90.8, 88.8 / 98.3, 97.8 (`bench-flat.log`, `bench-product.log`)
- pairs: 91.0, 98.8 / 92.6, 109.7 against flat 82.3, 92.6 / 96.2, 101.3, run in turn (`bench-pairs.log`)

## 3,000 steps of v20's recipe (half stories), pairs against the same run with the keys as they are

| | keys as they are (`runs/exp-pk-ctl`) | pairs (`runs/exp-pk6`) |
| --- | --- | --- |
| tokens a second: median lap / mean of the 10 best laps | 93k / 99.4k | 105k / 109.7k |
| turns right, model driving: all | 96.2% | 96.0% |
| logic / english / tools | 97.5 / 96.1 / 95.6% | 97.2 / 95.6 / 95.3% |
| memory / memory far / lookup | 94.2 / 97.4 / 97.6% | 94.7 / 96.5 / 97.2% |
| stories, bits a character | 0.608 | 0.609 |
| facts recalled from outside the window, 100 / 400 / 1,600 stated | 75.2 / 30.4 / 2.3% | 58.0 / 21.1 / 1.8% |
| sets of 3 facts, 8 / 32 / 64 loaded | 99.5 / 84.4 / 61.4% | 96.9 / 76.7 / 52.8% |
| one sheet of 100 / 400 / 1,600 facts | 97.9 / 83.3 / 7.1% | 94.4 / 72.6 / 6.9% |

Before any training with them (`probe-v20*.txt`): v20 itself 76.8 / 28.4 / 2.3, 99.0 / 85.3 / 61.6, 97.8 / 83.8 / 5.8;
with the exact code 29.1 / 8.2 / 0.7, 90.6 / 54.0 / 27.9, 92.8 / 49.8 / 3.0; with pairs 25.7 / 7.1 / 0.9,
91.1 / 57.4 / 28.7, 90.1 / 44.4 / 2.4. Two models with the keys as they are (v20, the control) differ by up to 2 points
on these probes.

## The codes apart from any model (`pk_capacity*.py`)

N random keys bound to random values with the overlay's delta rule; a read is right when its own value is the nearest.
Share right at 400 / 1,600 / 6,400 keys:

| | flat | exact | 6 x 6 pairs |
| --- | --- | --- | --- |
| random keys | 100 / 100 / 74.6 | 100 / 99.3 / 65.6 | 100 / 99.9 / 73.4 |
| keys in groups of 8 look-alikes | 87.5 / 86.9 / 67.9 | 90.5 / 81.2 / 55.6 | 94.0 / 88.7 / 63.7 |
| keys read back 0.3 off | 100 / 99.8 / 59.8 | 99.3 / 95.9 / 46.3 | 99.5 / 97.3 / 44.7 |

Other weightings of the pairs (heights multiplied, the smaller, the root of the product) and other sizes (4, 8, 10, 12
a side) were no better: 8 x 8 reads 97.8 / 47.2 when 0.3 off.

## Reading

Pairs make a real run about a tenth faster and leave the task scores where they were. They hold less: after 3,000
steps the overlay recalls 58% of 100 stated facts where it recalled 75%, and a sheet of 400 facts 73% where it gave 83%.
The untrained halves show part of that is the model not yet being used to the code; the model-free test shows part of it
stays: a pair code is thrown further than the flat one when the key at read time is a little off, because each half picks
6 of 64 directions and one changed pick changes 6 of the 36 units. The exact version has the cost of pairs in capacity
and almost none of the saving. Not adopted: my recommendation, and the user agreed (16 November, 14:15).
