# Project brief

slm is a language model with about 1M base weights that takes text prompts, reasons in a loop, and reads and writes text files through a harness it is trained inside of. It tests four ideas: looped thinking with a learned stop (a pass can say a step of up to two tokens or point at a span of the prompt, and the next pass reads it back), memory as weight offsets written by the model, knowledge as loadable memory sets, and the vocabulary as memory. The target is simple English first. [README.md](../README.md) has the design and every result; the project records hold the decisions, rules, plan and runs (`tools/pm.sh resume`).

## Stack

- Python 3.10 with PyTorch 2.14.1 and numpy, in `.venv`. The venv borrows PyTorch from another project through `.venv/lib/python3.10/site-packages/borrowed_torch.pth` (see the README's "Setup"). pytest for the tests.
- Training runs on Google Colab while a runtime is connected (RTX PRO 6000 Blackwell, 95 GB) and otherwise on the local RTX 4080 (16 GB, shared). `tools/pm.sh show colab` and `tools/pm.sh show environment` have the procedures.
- The records tooling, the gate and their tests (`tools/`, `tests/base/`) come from the project-base starter and need only the Python standard library, Bash and Git.

## Module map

| Path | What it holds |
| --- | --- |
| `slm/model.py` | The model: prelude block, looped core, halt gate, thought slots and pointer, overlay memory, vocabulary table |
| `slm/tasks.py` | Training data: generators for logic, tool use, passage, memory and lookup tasks, with their chains of thought |
| `slm/data.py`, `slm/stories.py` | Streaming of generated conversations and TinyStories into training; fixed evaluation sets |
| `slm/harness.py` | File tools, memory sets, the tool-call parser, and the loop that drives the model |
| `slm/tok.py`, `slm/words.txt` | Bytes, protocol tokens and word tokens; the 4,096-word list |
| `slm/pools.txt` | The long lists of names and things the tasks draw from; one word in eight is held out of training (`slm.tasks.held`) |
| `train.py`, `evaluate.py`, `chat.py` | Training, scoring, an interactive session |
| `hops.py`, `probe.py`, `tell.py`, `make_words.py`, `make_pools.py` | Chains by number of steps, memory capacity, sampled stories, the word list, the long lists |
| `tests/test_core.py` | The project's tests (parallel training equals token-by-token inference, chains cannot be answered from their two ends, and more) |

## Invariants

- Only base weights count toward the budget; overlays, memory sets and the vocabulary table are memory. The tree builds 1,074,318 base weights (17 November: the pointer's keys hold what follows a place, and it has a place for "nowhere"; 1,063,534 before, push 22).
- `forward` (whole conversations, banded attention) and `step` (token by token with a KV cache) are tested equal.
- One word in eight of every long list (`slm.tasks.held`, a hash of the word) is never drawn by a task in training; `runs/diag/held_words.py` asks with those words alone. Changing `held`, or drawing held-out words in a new task, ends the comparison with every model trained before (from `v22` on).
- `model.pt`, `vocab.pt` and `optim.pt` of one checkpoint belong together. Old checkpoints rely on config defaults, so a new `Config` field must default to the old behaviour.
- The task generator changes with each code push, so scores compare only on one version of the questions; result files name the version they were scored on (`eval-1024-push22.txt`). A memory set belongs to the model and vocabulary that wrote it.

## Tests and validation

- `OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests`: the project's tests, CPU only, about 10 seconds. `tests/base/conftest.py` keeps pytest away from the tooling tests.
- `tools/ci.sh quick`: the tooling checks and tests, then the project's tests above. This is the completion gate.
- Model quality is measured by runs, not by the gate: `evaluate.py` (closed-loop turns fully correct, 128 conversations of 1,024 tokens, by task group), `hops.py`, `probe.py`, and the diagnostics in `runs/diag/`.

## Where results live (none of it in Git)

- `runs/<name>/`: a run's checkpoints and its scores (`eval-1024*.txt`, `hops*.txt`, `said.txt`, `slots.txt`, ...); `runs/<name>.log` and `runs/<name>.sh` beside it.
- `runs/colab/`: runs trained on Colab, pulled from Drive, and the code bundles (`slm_code_push*.tar.gz`).
- `runs/diag/`: diagnostic scripts, frozen copies of earlier code (`code-push18/`, `code-push20/`, `code-push21/`, `tasks.push*.py`), and `pointer/RESULTS.md`.
- `runs/speed/`: the speed studies (`REPORT.md`, `push21/`, `product/RESULTS.md`).
- `data/`: TinyStories and other corpora. `sets/`, `sandbox/`: memory sets and files for `chat.py`.
- `tools/pm.sh ls exp --fields path,all,stories,verdict` lists the recorded runs and where their results are.

## Integration

Local Git repository with no remote, used for the records backup and the tooling. Whether the project's own code is committed is open (a `question` note in the records). Nothing is published.
